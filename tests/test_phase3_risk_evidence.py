"""Unit and integration tests for Fix 3.1a / 3.1a.1: read-only CyclistRiskEvidence interface & audit."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.networks import ActorCriticPolicy
from marl_decision.algos.ppo import CheckpointPolicy
from marl_decision.algos.shield.shield import PreSamplingShield
from marl_decision.envs.actuator import SpeedCommand
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import ObservationBuilder, ObservationConfig, SimSnapshot, VehicleState
from marl_decision.envs.preview import Candidate
from marl_decision.envs.risk_evidence import (
    CyclistRiskEvidence,
    build_cyclist_risk_evidence,
    build_cyclist_risk_evidence_for_slot,
    validate_slot_evidence,
)
from marl_decision.envs.row_features import RowContext
from marl_decision.envs.vec_env import SubprocAVCyclistVecEnv
from marl_decision.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
SOUTH_NET = ROOT / "maps/utbm_south.net.xml"


def _dummy_policy() -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(use_action_mask=True), m2_mode=None)


def _make_shield(max_cyclists: int = 6, max_vehicles: int = 5) -> PreSamplingShield:
    cfg = AlgoConfig(
        use_shield=True,
        use_belief=False,
        shield_motor_vehicle_gating=True,
        shield_early_smooth_yield=True,
        shield_hysteresis_steps=1,
    )
    obs_dim = 11 + (max_cyclists + max_vehicles) * 9
    return PreSamplingShield(
        algo_cfg=cfg,
        obs_dim=obs_dim,
        num_actions=9,
        ego_dim=11,
        max_cyclists=max_cyclists,
        max_vehicles=max_vehicles,
        max_speed=13.89,
    )


def _dummy_cand() -> Candidate:
    cmd = SpeedCommand(speed=2.0, raw_speed=2.0, hard_cap=13.89, min_reachable=0.0, max_reachable=13.89, residual=0.0)
    return Candidate((cmd, cmd), "disjoint", None, None, False)


def _obs_builder_v2(ctx: RowContext, slot_order: str = "nearest") -> ObservationBuilder:
    return ObservationBuilder(
        ObservationConfig(
            max_cyclists=6,
            max_vehicles=5,
            include_turn_intent=True,
            include_tls_features=True,
            include_neighbor_heading_accel=True,
            cyclist_slot_order=slot_order,
            shield_cyclist_slot_order=slot_order,
            row_features=False,
        ),
        row_context=ctx,
    )


def _veh_on_lane(
    ctx: RowContext,
    veh_id: str,
    lane_id: str,
    lane_pos: float,
    *,
    speed: float,
    accel: float,
    vclass: str,
    is_av: bool,
    route: tuple[str, ...] = (),
    route_index: int = 0,
) -> VehicleState:
    lane = ctx.topology.lanes[lane_id]
    shape = lane.shape
    seg_lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(shape, shape[1:])]
    tot = max(sum(seg_lens), 1e-6)
    target = max(0.0, min(tot, lane_pos * (tot / max(lane.length, 1e-6))))
    cum = 0.0
    x, y = shape[0]
    ux, uy = 0.0, 1.0
    for (a, b), sl in zip(zip(shape, shape[1:]), seg_lens):
        if sl <= 1e-9:
            continue
        if cum + sl >= target - 1e-9:
            frac = max(0.0, min(1.0, (target - cum) / sl))
            x = a[0] + frac * (b[0] - a[0])
            y = a[1] + frac * (b[1] - a[1])
            ux = (b[0] - a[0]) / sl
            uy = (b[1] - a[1]) / sl
            break
        cum += sl
    angle_deg = math.degrees(math.atan2(ux, uy)) % 360.0
    return VehicleState(
        veh_id=veh_id,
        x=x,
        y=y,
        speed=speed,
        angle_deg=angle_deg,
        vx=speed * ux,
        vy=speed * uy,
        accel=accel,
        vclass=vclass,
        is_av=is_av,
        road_id=lane.edge_id,
        lane_id=lane_id,
        lane_index=lane.index,
        num_lanes=1,
        lane_pos=lane_pos,
        lane_length=lane.length,
        is_in_junction=lane_id.startswith(":"),
        length=5.0 if is_av else 1.6,
        width=1.8 if is_av else 0.65,
        route=route,
        route_index=route_index,
    )


class TestCyclistRiskEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = RowContext.from_net_file(SOUTH_NET)

    def test_immutability_json_safety_and_no_future_route_leakage(self) -> None:
        av = _veh_on_lane(
            self.ctx, "av_7", ":401529236_5_0", 1.0,
            speed=0.6, accel=0.0, vclass="passenger", is_av=True,
            route=("30765041#0", "30765041#1"), route_index=0,
        )
        lane_b6 = self.ctx.topology.lanes["30747223#14_0"]
        pos_b6 = max(0.0, lane_b6.length - 4.8)
        bike_route_a = _veh_on_lane(
            self.ctx, "bike_6", "30747223#14_0", pos_b6,
            speed=4.9, accel=-3.0, vclass="bicycle", is_av=False,
            route=("30747223#14", "30747223#15"), route_index=0,
        )
        bike_route_poison = _veh_on_lane(
            self.ctx, "bike_6", "30747223#14_0", pos_b6,
            speed=4.9, accel=-3.0, vclass="bicycle", is_av=False,
            route=("NONEXISTENT_FUTURE_EDGE", "ANOTHER_FAKE"), route_index=99,
        )
        tls = {"401529236": "GGrrrG"}  # [0,1]=G, [2,3,4]=r, [5]=G

        ev_a = build_cyclist_risk_evidence_for_slot(
            self.ctx, av, bike_route_a, tls, slot_idx=1, snapshot_time=31.5
        )
        ev_b = build_cyclist_risk_evidence_for_slot(
            self.ctx, av, bike_route_poison, tls, slot_idx=1, snapshot_time=31.5
        )
        self.assertEqual(ev_a, ev_b)
        self.assertTrue(ev_a.site_valid)
        self.assertTrue(ev_a.topology_valid)
        self.assertTrue(ev_a.conflict_relevant)
        self.assertTrue(ev_a.ego_inside_zone)
        self.assertFalse(ev_a.inside_zone)
        self.assertTrue(ev_a.priority_valid)
        self.assertFalse(ev_a.has_priority)
        self.assertEqual(ev_a.tls_state, "r")
        self.assertTrue(ev_a.tls_valid)
        self.assertAlmostEqual(ev_a.dist_stopline_m, 4.8, places=2)
        self.assertAlmostEqual(ev_a.dist_entry_m, 4.8, places=2)
        self.assertAlmostEqual(ev_a.speed_mps, 4.9, places=3)
        self.assertAlmostEqual(ev_a.accel_mps2, -3.0, places=3)
        self.assertTrue(ev_a.motion_valid)
        # Multiple possible turns exist, yet all 3 agree on conflict + non-priority + red TLS.
        self.assertTrue(ev_a.route_ambiguous)
        self.assertTrue(ev_a.topology_unambiguous)
        self.assertFalse(ev_a.risk_ambiguous)
        self.assertTrue(ev_a.evidence_valid)

        with self.assertRaises(FrozenInstanceError):
            ev_a.tls_state = "G"  # type: ignore[misc]

        dumped = json.dumps(ev_a.to_dict(), allow_nan=False)
        self.assertIn('"cyclist_id": "bike_6"', dumped)

    def test_distinguishes_missing_map_no_site_non_conflict_and_ambiguous_tls(self) -> None:
        av = _veh_on_lane(
            self.ctx, "av_7", ":401529236_5_0", 1.9,
            speed=1.6, accel=0.5, vclass="passenger", is_av=True,
            route=("30765041#0", "30765041#1"), route_index=0,
        )
        bike_1 = _veh_on_lane(
            self.ctx, "bike_1", "-30765041#1_0", 0.5,
            speed=1.66, accel=0.73, vclass="bicycle", is_av=False,
        )
        lane_b6 = self.ctx.topology.lanes["30747223#14_0"]
        bike_6 = _veh_on_lane(
            self.ctx, "bike_6", "30747223#14_0", max(0.0, lane_b6.length - 4.8),
            speed=4.9, accel=-3.0, vclass="bicycle", is_av=False,
        )

        # 1. Missing map context -> topology_valid=False, site_valid=False, risk_ambiguous=True, evidence_valid=False.
        ev_nomap = build_cyclist_risk_evidence_for_slot(
            None, av, bike_1, {"401529236": "GGrrrG"}, slot_idx=0, snapshot_time=34.3
        )
        self.assertFalse(ev_nomap.topology_valid)
        self.assertFalse(ev_nomap.site_valid)
        self.assertTrue(ev_nomap.risk_ambiguous)
        self.assertFalse(ev_nomap.conflict_relevant)
        self.assertFalse(ev_nomap.evidence_valid)

        # 2. Valid map, opposing non-conflicting lane with valid ego site:
        #    - unanimous green TLS -> topology_unambiguous=True, tls_valid=True, risk_ambiguous=False
        #    - mixed green/red TLS -> topology_unambiguous=True, tls_valid=False, risk_ambiguous=True
        #    - missing TLS         -> topology_unambiguous=True, tls_valid=False, risk_ambiguous=True
        ev_nonconf = build_cyclist_risk_evidence_for_slot(
            self.ctx, av, bike_1, {"401529236": "GGrrrG"}, slot_idx=2, snapshot_time=34.3
        )
        self.assertTrue(ev_nonconf.site_valid)
        self.assertTrue(ev_nonconf.topology_valid)
        self.assertFalse(ev_nonconf.conflict_relevant)
        self.assertEqual(ev_nonconf.site_id, "401529236:av_r5")
        self.assertTrue(ev_nonconf.ego_inside_zone)
        self.assertEqual(ev_nonconf.tls_state, "G")
        self.assertTrue(ev_nonconf.tls_valid)
        self.assertTrue(ev_nonconf.route_ambiguous)
        self.assertTrue(ev_nonconf.topology_unambiguous)
        self.assertFalse(ev_nonconf.risk_ambiguous)
        self.assertTrue(ev_nonconf.evidence_valid)

        ev_nonconf_mixed = build_cyclist_risk_evidence_for_slot(
            self.ctx, av, bike_1, {"401529236": "GrrrrG"}, slot_idx=2, snapshot_time=34.3
        )
        self.assertFalse(ev_nonconf_mixed.conflict_relevant)
        self.assertTrue(ev_nonconf_mixed.topology_unambiguous)
        self.assertIsNone(ev_nonconf_mixed.tls_state)
        self.assertFalse(ev_nonconf_mixed.tls_valid)
        self.assertTrue(ev_nonconf_mixed.risk_ambiguous)

        ev_nonconf_missing_tls = build_cyclist_risk_evidence_for_slot(
            self.ctx, av, bike_1, None, slot_idx=2, snapshot_time=34.3
        )
        self.assertFalse(ev_nonconf_missing_tls.conflict_relevant)
        self.assertTrue(ev_nonconf_missing_tls.topology_unambiguous)
        self.assertIsNone(ev_nonconf_missing_tls.tls_state)
        self.assertFalse(ev_nonconf_missing_tls.tls_valid)
        self.assertTrue(ev_nonconf_missing_tls.risk_ambiguous)

        # 3. Ego past all conflict sites (site_id=None) -> site_valid=False, topology_unambiguous=False, risk_ambiguous=True.
        av_exit = _veh_on_lane(
            self.ctx, "av_7", "30765041#1_0", 2.0,
            speed=4.0, accel=0.0, vclass="passenger", is_av=True,
            route=("30765041#1", "30765041#2"), route_index=0,
        )
        ev_nosite = build_cyclist_risk_evidence_for_slot(
            self.ctx, av_exit, bike_1, {"401529236": "GGrrrG"}, slot_idx=0, snapshot_time=36.0
        )
        self.assertIsNone(ev_nosite.site_id)
        self.assertFalse(ev_nosite.site_valid)
        self.assertFalse(ev_nosite.topology_unambiguous)
        self.assertTrue(ev_nosite.risk_ambiguous)

        # 4. Ambiguous outgoing TLS (right turn G, straight/left r) -> topology_unambiguous=True, tls_valid=False, risk_ambiguous=True.
        ev_mixed_tls = build_cyclist_risk_evidence_for_slot(
            self.ctx, av, bike_6, {"401529236": "GGGrrG"}, slot_idx=1, snapshot_time=31.5
        )
        self.assertTrue(ev_mixed_tls.conflict_relevant)
        self.assertTrue(ev_mixed_tls.topology_unambiguous)
        self.assertIsNone(ev_mixed_tls.tls_state)
        self.assertFalse(ev_mixed_tls.tls_valid)
        self.assertTrue(ev_mixed_tls.risk_ambiguous)

        # 5. Invalid cyclist lane -> topology_valid=False, evidence_valid=False.
        bad_lane_bike = replace(bike_1, lane_id="unknown_lane_0")
        ev_bad_lane = build_cyclist_risk_evidence_for_slot(
            self.ctx, av, bad_lane_bike, {"401529236": "GGrrrG"}, slot_idx=0, snapshot_time=34.3
        )
        self.assertFalse(ev_bad_lane.topology_valid)
        self.assertFalse(ev_bad_lane.evidence_valid)

    def test_slot_alignment_under_nearest_and_relevance_reordering_and_zero_behavior_change(self) -> None:
        av = _veh_on_lane(
            self.ctx, "av_7", ":401529236_5_0", 1.0,
            speed=0.6, accel=0.0, vclass="passenger", is_av=True,
            route=("30765041#0", "30765041#1"), route_index=0,
        )
        lane_b1 = self.ctx.topology.lanes["-30765041#1_0"]
        lane_b6 = self.ctx.topology.lanes["30747223#14_0"]
        bike_1 = _veh_on_lane(
            self.ctx, "bike_1", "-30765041#1_0", max(0.0, lane_b1.length - 0.5),
            speed=1.5, accel=0.0, vclass="bicycle", is_av=False,
        )
        bike_6 = _veh_on_lane(
            self.ctx, "bike_6", "30747223#14_0", max(0.0, lane_b6.length - 9.0),
            speed=4.5, accel=-2.0, vclass="bicycle", is_av=False,
        )
        snap = SimSnapshot(
            sim_time=31.5,
            vehicles={"av_7": av, "bike_1": bike_1, "bike_6": bike_6},
            tls_link_states={"401529236": "GGrrrG"},
        )

        orders_seen = {}
        for slot_order in ("nearest", "relevance"):
            ob = _obs_builder_v2(self.ctx, slot_order=slot_order)
            fake_env = SimpleNamespace(obs_builder=ob, _row_context=self.ctx)
            sh_obs = ob.build_shield_obs(snap, "av_7")
            ev_tuple = build_cyclist_risk_evidence(fake_env, snap, "av_7")
            self.assertEqual(len(ev_tuple), 6)
            ids = [e.cyclist_id for e in ev_tuple if e is not None]
            orders_seen[slot_order] = ids
            self.assertEqual(set(ids), {"bike_1", "bike_6"})

            env_mask = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
            cands = tuple(_dummy_cand() if env_mask[a] else None for a in range(9))
            sh_base = _make_shield()
            sh_base.m2.configure("enforce", _dummy_policy(), True)
            sh_ev = _make_shield()
            sh_ev.m2.configure("enforce", _dummy_policy(), True)

            m_base, v_base, b_base = sh_base.evaluate_masks(
                sh_obs[None, :], env_mask[None, :], candidates=[cands], agent_ids=["av_7"],
            )
            m_ev, v_ev, b_ev = sh_ev.evaluate_masks(
                sh_obs[None, :], env_mask[None, :],
                candidates=[cands], cyclist_evidence=[ev_tuple], snapshot_times=[31.5], agent_ids=["av_7"],
            )
            np.testing.assert_array_equal(m_base, m_ev)
            np.testing.assert_array_equal(v_base, v_ev)
            np.testing.assert_array_equal(b_base, b_ev)
            np.testing.assert_array_equal(sh_base.last_safety_mask, sh_ev.last_safety_mask)

            sh_ev.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
            self.assertEqual(sh_ev.m2.counts["evidence_slots_seen"], 2)
            self.assertEqual(sh_ev.m2.counts["evidence_slots_aligned"], 2)
            self.assertEqual(sh_ev.m2.counts["evidence_slots_rejected"], 0)
            tr = list(sh_ev.m2.trace())
            json.dumps(tr[0], allow_nan=False)
            self.assertEqual(len(tr[0]["cyclist_evidence_audit"]), 2)
            self.assertTrue(all(item["aligned"] for item in tr[0]["cyclist_evidence_audit"]))

        self.assertEqual(orders_seen["nearest"], ["bike_1", "bike_6"])
        self.assertEqual(orders_seen["relevance"], ["bike_6", "bike_1"])

    def test_rejects_whole_row_stale_stationary_reuse_missing_row_and_batch_mismatch(self) -> None:
        # Codex Fix 3.1a.1 core checklist:
        # 1. Whole-row uniformly stale timestamp (31.3 vs expected 31.5) -> ALL populated slots rejected.
        # 2. Stationary cyclist reusing previous frame's evidence with IDENTICAL position -> rejected as stale!
        # 3. Whole-row cyclist_evidence=None -> counts exact populated obs slots as missing_evidence (empty slots excluded).
        # 4. Batch length mismatch (cyclist_evidence & snapshot_times) -> explicitly rejected and counted.
        # 5. Missing snapshot_time -> rejected fail-closed as missing_snapshot_time.
        av = _veh_on_lane(
            self.ctx, "av_7", ":401529236_5_0", 1.0,
            speed=0.0, accel=0.0, vclass="passenger", is_av=True,
            route=("30765041#0", "30765041#1"), route_index=0,
        )
        lane_b6 = self.ctx.topology.lanes["30747223#14_0"]
        lane_b1 = self.ctx.topology.lanes["-30765041#1_0"]
        # Both cyclists stationary (v=0) so frame t=31.9 and t=32.1 have bit-identical positions!
        bike_6_stat = _veh_on_lane(
            self.ctx, "bike_6", "30747223#14_0", max(0.0, lane_b6.length - 1.0),
            speed=0.0, accel=0.0, vclass="bicycle", is_av=False,
        )
        bike_1_stat = _veh_on_lane(
            self.ctx, "bike_1", "-30765041#1_0", max(0.0, lane_b1.length - 1.0),
            speed=0.0, accel=0.0, vclass="bicycle", is_av=False,
        )
        snap_prev = SimSnapshot(
            sim_time=31.9,
            vehicles={"av_7": av, "bike_6": bike_6_stat, "bike_1": bike_1_stat},
            tls_link_states={"401529236": "GGrrrG"},
        )
        snap_curr = SimSnapshot(
            sim_time=32.1,
            vehicles={"av_7": av, "bike_6": bike_6_stat, "bike_1": bike_1_stat},
            tls_link_states={"401529236": "GGrrrG"},
        )
        ob = _obs_builder_v2(self.ctx)
        fake_env = SimpleNamespace(obs_builder=ob, _row_context=self.ctx)
        sh_obs_curr = ob.build_shield_obs(snap_curr, "av_7")
        ev_prev = build_cyclist_risk_evidence(fake_env, snap_prev, "av_7")
        ev_curr = build_cyclist_risk_evidence(fake_env, snap_curr, "av_7")
        ev0 = ev_curr[0]
        assert ev0 is not None

        env_mask = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        cands = tuple(_dummy_cand() if env_mask[a] else None for a in range(9))
        sh_ref = _make_shield()
        sh_ref.m2.configure("enforce", _dummy_policy(), True)
        m_ref, _, _ = sh_ref.evaluate_masks(
            sh_obs_curr[None, :], env_mask[None, :],
            candidates=[cands], cyclist_evidence=[ev_curr], snapshot_times=[32.1], agent_ids=["av_7"],
        )
        sh_ref.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertEqual(sh_ref.m2.counts["evidence_slots_seen"], 2)
        self.assertEqual(sh_ref.m2.counts["evidence_slots_aligned"], 2)
        self.assertEqual(sh_ref.m2.counts["evidence_slots_rejected"], 0)

        # (1)+(2) Whole-row stale timestamp & stationary reuse (identical rel_long/rel_lat, t=31.9 vs expected 32.1)
        sh_stale = _make_shield()
        sh_stale.m2.configure("enforce", _dummy_policy(), True)
        m_stale, _, _ = sh_stale.evaluate_masks(
            sh_obs_curr[None, :], env_mask[None, :],
            candidates=[cands], cyclist_evidence=[ev_prev], snapshot_times=[32.1], agent_ids=["av_7"],
        )
        np.testing.assert_array_equal(m_ref, m_stale)
        sh_stale.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertEqual(sh_stale.m2.counts["evidence_slots_seen"], 2)
        self.assertEqual(sh_stale.m2.counts["evidence_slots_aligned"], 0)
        self.assertEqual(sh_stale.m2.counts["evidence_slots_rejected"], 2)
        self.assertEqual(
            [item["reject_reason"] for item in sh_stale.m2.last[0]["cyclist_evidence_audit"]],
            ["stale_snapshot_time", "stale_snapshot_time"],
        )

        # (3) Whole-row cyclist_evidence=None (both [None] and None) -> exact 2 populated slots rejected, 4 empty slots skipped
        for whole_none in ([None], None):
            sh_miss = _make_shield()
            sh_miss.m2.configure("enforce", _dummy_policy(), True)
            m_miss, _, _ = sh_miss.evaluate_masks(
                sh_obs_curr[None, :], env_mask[None, :],
                candidates=[cands], cyclist_evidence=whole_none, snapshot_times=[32.1], agent_ids=["av_7"],
            )
            np.testing.assert_array_equal(m_ref, m_miss)
            sh_miss.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
            self.assertEqual(sh_miss.m2.counts["evidence_slots_seen"], 2)
            self.assertEqual(sh_miss.m2.counts["evidence_slots_aligned"], 0)
            self.assertEqual(sh_miss.m2.counts["evidence_slots_rejected"], 2)
            self.assertEqual(
                [item["reject_reason"] for item in sh_miss.m2.last[0]["cyclist_evidence_audit"]],
                ["missing_evidence", "missing_evidence"],
            )

        # (4) Batch length mismatch for cyclist_evidence & snapshot_times (2 rows for 1 agent)
        sh_blen = _make_shield()
        sh_blen.m2.configure("enforce", _dummy_policy(), True)
        m_blen, _, _ = sh_blen.evaluate_masks(
            sh_obs_curr[None, :], env_mask[None, :],
            candidates=[cands], cyclist_evidence=[ev_curr, ev_curr], snapshot_times=[32.1], agent_ids=["av_7"],
        )
        np.testing.assert_array_equal(m_ref, m_blen)
        sh_blen.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertEqual(sh_blen.m2.counts["evidence_slots_seen"], 2)
        self.assertEqual(sh_blen.m2.counts["evidence_slots_rejected"], 2)
        self.assertEqual(
            [item["reject_reason"] for item in sh_blen.m2.last[0]["cyclist_evidence_audit"]],
            ["batch_length_mismatch", "batch_length_mismatch"],
        )

        sh_stlen = _make_shield()
        sh_stlen.m2.configure("enforce", _dummy_policy(), True)
        sh_stlen.evaluate_masks(
            sh_obs_curr[None, :], env_mask[None, :],
            candidates=[cands], cyclist_evidence=[ev_curr], snapshot_times=[32.1, 32.1], agent_ids=["av_7"],
        )
        sh_stlen.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertEqual(sh_stlen.m2.counts["evidence_slots_rejected"], 2)
        self.assertEqual(
            [item["reject_reason"] for item in sh_stlen.m2.last[0]["cyclist_evidence_audit"]],
            ["snapshot_time_batch_mismatch", "snapshot_time_batch_mismatch"],
        )

        # (5) Missing snapshot_time under M2 enforce/shadow -> fail-closed missing_snapshot_time
        for bad_st in (None, [None]):
            sh_nost = _make_shield()
            sh_nost.m2.configure("enforce", _dummy_policy(), True)
            sh_nost.evaluate_masks(
                sh_obs_curr[None, :], env_mask[None, :],
                candidates=[cands], cyclist_evidence=[ev_curr], snapshot_times=bad_st, agent_ids=["av_7"],
            )
            sh_nost.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
            self.assertEqual(sh_nost.m2.counts["evidence_slots_rejected"], 2)
            self.assertEqual(
                [item["reject_reason"] for item in sh_nost.m2.last[0]["cyclist_evidence_audit"]],
                ["missing_snapshot_time", "missing_snapshot_time"],
            )

        # (6) Per-slot fault matrix (all masks remain bit-exact identical)
        bad_cases = [
            ("missing_evidence", (None, ev_curr[1], None, None, None, None)),
            ("slot_idx_mismatch", (replace(ev0, slot_idx=2), ev_curr[1], None, None, None, None)),
            ("obs_pos_mismatch", (replace(ev0, rel_long_m=ev0.rel_long_m + 3.0), ev_curr[1], None, None, None, None)),
            ("evidence_invalid", (replace(ev0, evidence_valid=False), ev_curr[1], None, None, None, None)),
            ("empty_obs_slot", (ev0, ev_curr[1], replace(ev0, slot_idx=2), None, None, None)),
            ("slot_count_mismatch", (ev0,)),
            ("mixed_snapshot_time", (ev0, replace(ev_curr[1], snapshot_time=31.9), None, None, None, None)),
        ]
        for expected_reason, bad_ev in bad_cases:
            sh = _make_shield()
            sh.m2.configure("enforce", _dummy_policy(), True)
            m_bad, _, _ = sh.evaluate_masks(
                sh_obs_curr[None, :], env_mask[None, :],
                candidates=[cands], cyclist_evidence=[bad_ev], snapshot_times=[32.1], agent_ids=["av_7"],
            )
            np.testing.assert_array_equal(m_ref, m_bad, err_msg=f"case={expected_reason}")
            sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
            self.assertGreaterEqual(sh.m2.counts["evidence_slots_rejected"], 1, msg=expected_reason)
            reasons = [item["reject_reason"] for item in sh.m2.last[0]["cyclist_evidence_audit"]]
            self.assertIn(expected_reason, reasons)

    def test_dual_worker_independent_clocks_and_auto_reset_stale_rejection(self) -> None:
        # Part A: Batched shield validation with two workers at DIFFERENT sim_times (31.5 vs 12.3).
        av = _veh_on_lane(
            self.ctx, "av_7", ":401529236_5_0", 1.0,
            speed=0.6, accel=0.0, vclass="passenger", is_av=True,
            route=("30765041#0", "30765041#1"), route_index=0,
        )
        lane_b6 = self.ctx.topology.lanes["30747223#14_0"]
        bike_6 = _veh_on_lane(
            self.ctx, "bike_6", "30747223#14_0", max(0.0, lane_b6.length - 4.8),
            speed=4.9, accel=-3.0, vclass="bicycle", is_av=False,
        )
        snap_w0 = SimSnapshot(sim_time=31.5, vehicles={"av_7": av, "bike_6": bike_6}, tls_link_states={"401529236": "GGrrrG"})
        snap_w1 = SimSnapshot(sim_time=12.3, vehicles={"av_7": av, "bike_6": bike_6}, tls_link_states={"401529236": "GGrrrG"})
        ob = _obs_builder_v2(self.ctx)
        fake_env = SimpleNamespace(obs_builder=ob, _row_context=self.ctx)
        obs_w0 = ob.build_shield_obs(snap_w0, "av_7")
        obs_w1 = ob.build_shield_obs(snap_w1, "av_7")
        ev_w0 = build_cyclist_risk_evidence(fake_env, snap_w0, "av_7")
        ev_w1 = build_cyclist_risk_evidence(fake_env, snap_w1, "av_7")

        env_mask = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        cands = tuple(_dummy_cand() if env_mask[a] else None for a in range(9))
        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True)

        # Matching per-worker timestamps -> both workers align cleanly despite different clocks!
        sh.evaluate_masks(
            np.stack([obs_w0, obs_w1], axis=0),
            np.stack([env_mask, env_mask], axis=0),
            candidates=[cands, cands],
            cyclist_evidence=[ev_w0, ev_w1],
            snapshot_times=[31.5, 12.3],
            agent_ids=["w0_av_7", "w1_av_7"],
        )
        sh.m2.record(torch.zeros((2, 9)), [0, 0], stochastic=False)
        self.assertEqual(sh.m2.counts["evidence_slots_seen"], 2)
        self.assertEqual(sh.m2.counts["evidence_slots_aligned"], 2)
        self.assertEqual(sh.m2.counts["evidence_slots_rejected"], 0)

        # Cross-injecting worker 0's evidence (31.5) into worker 1 (12.3) -> worker 0 aligns, worker 1 rejects as stale!
        sh.m2.reset_stats()
        sh.evaluate_masks(
            np.stack([obs_w0, obs_w1], axis=0),
            np.stack([env_mask, env_mask], axis=0),
            candidates=[cands, cands],
            cyclist_evidence=[ev_w0, ev_w0],
            snapshot_times=[31.5, 12.3],
            agent_ids=["w0_av_7", "w1_av_7"],
        )
        sh.m2.record(torch.zeros((2, 9)), [0, 0], stochastic=False)
        self.assertEqual(sh.m2.counts["evidence_slots_aligned"], 1)
        self.assertEqual(sh.m2.counts["evidence_slots_rejected"], 1)
        self.assertEqual(sh.m2.last[1]["cyclist_evidence_audit"][0]["reject_reason"], "stale_snapshot_time")

        # Part B: Real SubprocAVCyclistVecEnv auto-reset with short max_steps:
        # Verify post-reset snapshot_times resets cleanly and rejects real pre-reset evidence!
        cfg = load_config(ROOT / "configs/env/south_9a_m2.yaml")
        cfg["action"]["m2"]["mode"] = "enforce"
        cfg["scenario"]["max_steps"] = 18
        vec = SubprocAVCyclistVecEnv(cfg, num_envs=2, backend="libsumo", repo_root=ROOT)
        try:
            vec.reset([2001, 2000])
            self.assertEqual(len(vec.last_snapshot_times), 2 * vec.num_agents)
            reset_t = list(vec.last_snapshot_times)
            self.assertTrue(all(t is not None and math.isfinite(t) and t >= 0.0 for t in reset_t))
            zero_acts = np.zeros((2, vec.num_agents), dtype=np.int64)
            pre_reset_ev = None
            pre_reset_t = None
            reset_happened = False
            checked_stale_count = 0
            for _ in range(25):
                out = vec.step(zero_acts, [2002, 2003])
                if not out["ep_done"].any():
                    pre_reset_ev = list(vec.last_cyclist_evidence)
                    pre_reset_t = list(vec.last_snapshot_times)
                else:
                    reset_happened = True
                    post_reset_t = list(vec.last_snapshot_times)
                    self.assertIsNotNone(pre_reset_t)
                    for w_idx, done_flag in enumerate(out["ep_done"]):
                        lo = w_idx * vec.num_agents
                        hi = lo + vec.num_agents
                        if done_flag:
                            self.assertTrue(
                                all(
                                    post_reset_t[j] is not None
                                    and pre_reset_t[j] is not None
                                    and post_reset_t[j] < pre_reset_t[j]
                                    for j in range(lo, hi)
                                )
                            )
                            for j in range(lo, hi):
                                ev_row = (pre_reset_ev or [])[j]
                                if ev_row is not None:
                                    for ev in ev_row:
                                        if ev is not None:
                                            ok, reason = validate_slot_evidence(
                                                ev,
                                                slot_idx=ev.slot_idx,
                                                obs_present=True,
                                                obs_long_m=ev.rel_long_m,
                                                obs_lat_m=ev.rel_lat_m,
                                                expected_snapshot_time=post_reset_t[j],
                                                require_snapshot_time=True,
                                            )
                                            self.assertFalse(ok)
                                            self.assertEqual(reason, "stale_snapshot_time")
                                            checked_stale_count += 1
                    break
            self.assertTrue(reset_happened)
            self.assertGreater(checked_stale_count, 0)
        finally:
            vec.close()

    def test_off_shadow_enforce_modes_and_non_m2_preserve_historical_behavior(self) -> None:
        for mode, expect_ev in (("off", False), ("shadow", True), ("enforce", True)):
            cfg = load_config(ROOT / "configs/env/south_9a_m2.yaml")
            cfg["action"]["m2"]["mode"] = mode
            env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=ROOT)
            try:
                _, infos = env.reset(seed=2001)
                for _ in range(15):
                    acts = {a: 0 for a in env.agents}
                    _, _, _, _, infos = env.step(acts)
                    if any(infos[a]["active"] for a in env.agents):
                        break
                active_infos = [infos[a] for a in env.agents if infos[a]["active"]]
                self.assertTrue(active_infos)
                for inf in active_infos:
                    self.assertIn("snapshot_time", inf)
                    if expect_ev:
                        self.assertIn("cyclist_evidence", inf)
                        self.assertEqual(len(inf["cyclist_evidence"]), env.obs_builder.shield_max_cyclists)
                    else:
                        self.assertNotIn("cyclist_evidence", inf)
            finally:
                env.close()

        # Non-M2 mode (m2.mode is None) and M2 off mode do not mutate historical evidence counts.
        env_mask = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        obs = np.zeros((1, 110), dtype=np.float32)
        obs[0, 11] = 1.0  # populated cyclist slot 0
        sh_non_m2 = _make_shield()
        sh_non_m2.evaluate_masks(obs, env_mask[None, :], agent_ids=["av_0"])
        self.assertEqual(sh_non_m2.m2.counts["evidence_slots_seen"], 0)
        self.assertEqual(sh_non_m2.m2.counts["evidence_slots_rejected"], 0)

        sh_off = _make_shield()
        sh_off.m2.configure("off", _dummy_policy(), True)
        sh_off.evaluate_masks(obs, env_mask[None, :], agent_ids=["av_0"])
        sh_off.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertEqual(sh_off.m2.counts["evidence_slots_seen"], 0)
        self.assertEqual(sh_off.m2.counts["evidence_slots_rejected"], 0)

    def test_checkpoint_policy_explain_step_and_select_action_propagate_evidence(self) -> None:
        # Verify single-agent CheckpointPolicy entry points (used by XAI & GIF scripts) align
        # cyclist_evidence + snapshot_time identically to batched select_actions().
        av = _veh_on_lane(
            self.ctx, "av_7", ":401529236_5_0", 1.0,
            speed=0.6, accel=0.0, vclass="passenger", is_av=True,
            route=("30765041#0", "30765041#1"), route_index=0,
        )
        lane_b6 = self.ctx.topology.lanes["30747223#14_0"]
        bike_6 = _veh_on_lane(
            self.ctx, "bike_6", "30747223#14_0", max(0.0, lane_b6.length - 4.8),
            speed=4.9, accel=-3.0, vclass="bicycle", is_av=False,
        )
        snap = SimSnapshot(
            sim_time=31.5,
            vehicles={"av_7": av, "bike_6": bike_6},
            tls_link_states={"401529236": "GGrrrG"},
        )
        ob = _obs_builder_v2(self.ctx)
        fake_env = SimpleNamespace(obs_builder=ob, _row_context=self.ctx)
        obs_vec = ob.build_shield_obs(snap, "av_7")
        ev_tuple = build_cyclist_risk_evidence(fake_env, snap, "av_7")
        env_mask = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        cands = tuple(_dummy_cand() if env_mask[a] else None for a in range(9))

        algo_cfg = AlgoConfig(
            use_shield=True,
            use_belief=False,
            use_action_mask=True,
            shield_motor_vehicle_gating=True,
            shield_early_smooth_yield=True,
        )
        net = ActorCriticPolicy(
            obs_dim=110,
            state_dim=16,
            num_actions=9,
            algo_cfg=algo_cfg,
            ego_dim=11,
            max_cyclists=6,
            max_vehicles=5,
        )
        policy = CheckpointPolicy(
            policy=net,
            algo_cfg=algo_cfg,
            obs_dim=110,
            state_dim=16,
            num_actions=9,
            ego_dim=11,
            max_cyclists=6,
            max_vehicles=5,
        )
        policy.shield.m2.configure("enforce", policy.policy, True)

        # explain_step with evidence + snapshot_time -> 1/1 aligned, 0 rejected
        policy.shield.m2.reset_stats()
        rec = policy.explain_step(
            obs_vec, env_mask,
            shield_obs=obs_vec, m2=cands,
            cyclist_evidence=ev_tuple, snapshot_time=31.5,
            agent_id="av_7", active=True,
        )
        self.assertEqual(policy.shield.m2.counts["evidence_slots_aligned"], 1)
        self.assertEqual(policy.shield.m2.counts["evidence_slots_rejected"], 0)
        self.assertIn("m2_trace", rec)
        self.assertEqual(rec["m2_trace"]["cyclist_evidence_audit"][0]["aligned"], True)

        # select_action with evidence + snapshot_time -> 1/1 aligned, 0 rejected
        policy.shield.m2.reset_stats()
        policy.select_action(
            obs_vec, env_mask,
            shield_obs=obs_vec, m2=cands,
            cyclist_evidence=ev_tuple, snapshot_time=31.5,
            agent_id="av_7", active=True,
        )
        self.assertEqual(policy.shield.m2.counts["evidence_slots_aligned"], 1)
        self.assertEqual(policy.shield.m2.counts["evidence_slots_rejected"], 0)

        # Omitting evidence -> 0 aligned, 1 rejected (missing_evidence)
        policy.shield.m2.reset_stats()
        policy.select_action(
            obs_vec, env_mask,
            shield_obs=obs_vec, m2=cands,
            agent_id="av_7", active=True,
        )
        self.assertEqual(policy.shield.m2.counts["evidence_slots_aligned"], 0)
        self.assertEqual(policy.shield.m2.counts["evidence_slots_rejected"], 1)


if __name__ == "__main__":
    unittest.main()
