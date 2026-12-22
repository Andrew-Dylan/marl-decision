"""Unit and integration tests for Fix 3.1b: red-light braking longitudinal risk coordination."""
from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.ppo import CheckpointPolicy
from marl_decision.algos.shield.shield import PreSamplingShield
from marl_decision.envs.actuator import SpeedCommand
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.preview import Candidate
from marl_decision.envs.risk_evidence import CyclistRiskEvidence
from marl_decision.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "outputs/runs/south_av_cyc10_smooth9/ours_s0/best_model.pt"


def _dummy_policy() -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(use_action_mask=True), m2_mode=None)


def _make_shield(num_actions: int = 9, max_cyclists: int = 6, max_vehicles: int = 5) -> PreSamplingShield:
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
        num_actions=num_actions,
        ego_dim=11,
        max_cyclists=max_cyclists,
        max_vehicles=max_vehicles,
        max_speed=13.89,
    )


def _cand(
    *,
    status: str = "disjoint",
    blocked: bool = False,
    following_margin_m: float | None = None,
    zone_id: str | None = "401529236:av_r5",
    zone_inside: bool = True,
    speed: float = 0.6,
    leave_s: float | None = None,
) -> Candidate:
    cmd = SpeedCommand(
        speed=speed, raw_speed=speed, hard_cap=13.89,
        min_reachable=0.0, max_reachable=13.89, residual=0.0,
    )
    return Candidate(
        (cmd, cmd),
        status,
        None,
        None,
        blocked,
        following_margin_m=following_margin_m,
        leave_s=leave_s,
        zone_id=zone_id,
        zone_inside=zone_inside,
    )


def _make_obs_row(
    *,
    ego_speed: float = 1.2,
    in_junc: bool = True,
    dist_junc: float = 0.0,
    cyclists: list[dict[str, float]] | None = None,
    vehicles: list[dict[str, float]] | None = None,
    max_cyclists: int = 6,
    max_vehicles: int = 5,
    max_speed: float = 13.89,
    perception_range: float = 60.0,
    ttc_horizon: float = 5.0,
) -> np.ndarray:
    """Build a synthetic 110-dim shield observation row (ego=11, 6 cyclists, 5 vehicles)."""
    obs = np.zeros(11 + (max_cyclists + max_vehicles) * 9, dtype=np.float32)
    obs[0] = ego_speed / max_speed
    obs[4] = dist_junc / perception_range
    obs[5] = 1.0 if in_junc else 0.0
    obs[9] = 1.0
    obs[10] = 1.0  # ego TLS green

    for idx, c in enumerate(cyclists or ()):
        base = 11 + idx * 9
        obs[base] = 1.0
        obs[base + 1] = c["long_m"] / perception_range
        obs[base + 2] = c["lat_m"] / perception_range
        obs[base + 3] = c["dv_long"] / 15.0
        obs[base + 4] = c["dv_lat"] / 15.0
        obs[base + 5] = c["ttc_s"] / ttc_horizon
        obs[base + 6] = c.get("cos_dt", 0.0)
        obs[base + 7] = c.get("sin_dt", 1.0)
        obs[base + 8] = 1.0

    veh_start = 11 + max_cyclists * 9
    for idx, v in enumerate(vehicles or ()):
        base = veh_start + idx * 9
        obs[base] = 1.0
        obs[base + 1] = v["long_m"] / perception_range
        obs[base + 2] = v["lat_m"] / perception_range
        obs[base + 3] = v["dv_long"] / 15.0
        obs[base + 4] = v["dv_lat"] / 15.0
        obs[base + 5] = v["ttc_s"] / ttc_horizon
        obs[base + 6] = v.get("cos_dt", 1.0)
        obs[base + 7] = v.get("sin_dt", 0.0)
        obs[base + 8] = 1.0
    return obs


def _make_red_braking_evidence(
    *,
    cyclist_id: str = "bike_6",
    slot_idx: int = 0,
    snapshot_time: float = 31.5,
    rel_long_m: float = 5.0,
    rel_lat_m: float = 6.0,
    speed_mps: float = 4.9,
    accel_mps2: float = -3.0,
    dist_stopline_m: float | None = 4.8,
    dist_zone_entry_m: float | None = 6.0,
    ego_inside_zone: bool = True,
    inside_zone: bool = False,
    tls_state: str | None = "r",
    tls_valid: bool = True,
    has_priority: bool = False,
    priority_valid: bool = True,
    conflict_relevant: bool = True,
    site_id: str | None = "401529236:av_r5",
    site_valid: bool = True,
    topology_valid: bool = True,
    topology_unambiguous: bool = True,
    risk_ambiguous: bool = False,
    motion_valid: bool = True,
    evidence_valid: bool = True,
) -> CyclistRiskEvidence:
    return CyclistRiskEvidence(
        cyclist_id=cyclist_id,
        slot_idx=slot_idx,
        snapshot_time=snapshot_time,
        rel_long_m=rel_long_m,
        rel_lat_m=rel_lat_m,
        site_id=site_id,
        site_valid=site_valid,
        ego_inside_zone=ego_inside_zone,
        conflict_relevant=conflict_relevant,
        topology_valid=topology_valid,
        priority_valid=priority_valid,
        has_priority=has_priority,
        tls_state=tls_state,
        tls_valid=tls_valid,
        inside_zone=inside_zone,
        dist_entry_m=dist_stopline_m,
        dist_exit_m=(dist_stopline_m + 6.0) if dist_stopline_m is not None else None,
        dist_stopline_m=dist_stopline_m,
        speed_mps=speed_mps,
        accel_mps2=accel_mps2,
        heading=270.0,
        motion_valid=motion_valid,
        route_ambiguous=True,
        topology_unambiguous=topology_unambiguous,
        risk_ambiguous=risk_ambiguous,
        evidence_valid=evidence_valid,
        dist_zone_entry_m=dist_zone_entry_m,
    )


def _pad_ev(ev_by_slot: dict[int, CyclistRiskEvidence], max_cyclists: int = 6) -> tuple[CyclistRiskEvidence | None, ...]:
    out: list[CyclistRiskEvidence | None] = [None] * max_cyclists
    for k, ev in ev_by_slot.items():
        out[k] = ev
    return tuple(out)


def _crossing_bike_obs(long_m: float = 5.0, lat_m: float = 6.0, ttc_s: float = 1.2, c_spd: float = 4.9) -> dict[str, float]:
    # Crossing from left (+lat) toward ego path (dv_lat < 0), d_obb ~ 5.5 m, ttc_c = 1.2 < t_hard(1.8)
    return {
        "long_m": long_m,
        "lat_m": lat_m,
        "dv_long": -1.2,
        "dv_lat": -c_spd,
        "ttc_s": ttc_s,
        "cos_dt": 0.0,
        "sin_dt": 1.0,
    }


def _prime_and_eval(
    *,
    num_actions: int = 9,
    env_mask: np.ndarray | None = None,
    cands_step2: tuple[Candidate | None, ...] | None = None,
    obs_step2: np.ndarray | None = None,
    ev1_kwargs: dict | None = None,
    ev2_kwargs: dict | None = None,
    extra_ev2: dict[int, CyclistRiskEvidence] | None = None,
    snap_t1: float = 31.3,
    snap_t2: float = 31.5,
    expected_t2: float | None = 31.5,
    skip_step1: bool = False,
    pass_ev2_none: bool = False,
    mode: str = "enforce",
):
    sh = _make_shield(num_actions=num_actions)
    sh.m2.configure(mode, _dummy_policy(), True)
    if env_mask is None:
        env_mask = np.ones(num_actions, dtype=bool)
    cands1 = tuple(_cand() if env_mask[a] else None for a in range(num_actions))
    cands2 = cands1 if cands_step2 is None else cands_step2

    # Step 1: non-triggering prior braking observation (ttc_s=4.5) so hysteresis stays clean
    e1_kw = dict(
        cyclist_id="bike_6", slot_idx=0, snapshot_time=snap_t1,
        rel_long_m=5.0, rel_lat_m=7.0, speed_mps=5.5, accel_mps2=-1.4,
        dist_stopline_m=5.8, dist_zone_entry_m=7.0,
    )
    if ev1_kwargs:
        e1_kw.update(ev1_kwargs)
    if not skip_step1:
        obs1 = _make_obs_row(
            ego_speed=1.2, in_junc=True,
            cyclists=[_crossing_bike_obs(long_m=e1_kw["rel_long_m"], lat_m=e1_kw["rel_lat_m"], ttc_s=4.5, c_spd=e1_kw["speed_mps"])],
        )
        ev1 = _pad_ev({e1_kw["slot_idx"]: _make_red_braking_evidence(**e1_kw)})
        sh.evaluate_masks(
            obs1[None, :], env_mask[None, :],
            candidates=[cands1], cyclist_evidence=[ev1], snapshot_times=[snap_t1], agent_ids=["av_7"],
        )
        sh.m2.record(torch.zeros((1, num_actions)), [0], stochastic=False)

    # Step 2: triggering ttc_c=1.2 < t_hard(1.8)
    e2_kw = dict(
        cyclist_id="bike_6", slot_idx=0, snapshot_time=snap_t2,
        rel_long_m=5.0, rel_lat_m=6.0, speed_mps=4.9, accel_mps2=-3.0,
        dist_stopline_m=4.8, dist_zone_entry_m=6.0,
    )
    if ev2_kwargs:
        e2_kw.update(ev2_kwargs)
    if obs_step2 is None:
        obs2 = _make_obs_row(
            ego_speed=1.2, in_junc=True,
            cyclists=[_crossing_bike_obs(long_m=e2_kw["rel_long_m"], lat_m=e2_kw["rel_lat_m"], ttc_s=1.2, c_spd=max(0.1, e2_kw["speed_mps"]))],
        )
    else:
        obs2 = obs_step2
    if pass_ev2_none:
        ev2_arg = [None]
    else:
        ev_map = {e2_kw["slot_idx"]: _make_red_braking_evidence(**e2_kw)}
        if extra_ev2:
            ev_map.update(extra_ev2)
        ev2_arg = [_pad_ev(ev_map)]

    sh.m2.reset_stats()
    mask, vis, _ = sh.evaluate_masks(
        obs2[None, :], env_mask[None, :],
        candidates=[cands2], cyclist_evidence=ev2_arg,
        snapshot_times=[expected_t2] if expected_t2 is not None else None,
        agent_ids=["av_7"],
    )
    sh.m2.record(torch.zeros((1, num_actions)), [4], stochastic=False)
    allowed = [int(a) for a in np.flatnonzero(mask[0])]
    vis_allowed = [int(a) for a in np.flatnonzero(vis[0])]
    return sh, allowed, vis_allowed


class TestFix31bRedBrakingCoordination(unittest.TestCase):
    def test_sustained_braking_tiers_slot_reorder_and_instant_revert(self) -> None:
        # 1. Stable clear: ego inside zone, all env actions (including lane changes 5, 6) enabled.
        #    Must allow strictly [0, 3, 4, 8] — NEVER unlocking accel (1, 2, 7) or lane changes (5, 6)!
        sh, allowed, _ = _prime_and_eval()
        self.assertEqual(allowed, [0, 3, 4, 8])
        self.assertEqual(sh.m2.counts["coord_red_braking_clear"], 1)
        self.assertEqual(sh.m2.counts["coord_red_braking_soft"], 0)
        tr = list(sh.m2.trace())
        json.dumps(tr[0], allow_nan=False)
        self.assertEqual(len(tr[0]["cyclist_coordination"]), 1)
        self.assertEqual(tr[0]["cyclist_coordination"][0]["tier"], "stable_clear")
        self.assertEqual(tr[0]["cyclist_coordination"][0]["braking_streak"], 2)
        self.assertEqual(tr[0]["cyclist_coordination"][0]["m2_preview_basis"], "no_active_priority_window")
        self.assertEqual(
            tr[0]["cyclist_coordination"][0]["target_cyclist_safety_basis"],
            "dual_stopping_margin_red_braking",
        )
        self.assertIsNone(tr[0]["cyclist_coordination"][0]["m2_keep_leave_s"])

        # 1b. When M2 verifies clearance against active priority windows (inside_clear + finite leave_s),
        #     m2_preview_basis explicitly reports priority_windows_cleared.
        sh_pw, allowed_pw, _ = _prime_and_eval(
            cands_step2=tuple(_cand(status="inside_clear", leave_s=2.4) for _ in range(9)),
        )
        self.assertEqual(allowed_pw, [0, 3, 4, 8])
        self.assertEqual(sh_pw.m2.last[0]["cyclist_coordination"][0]["m2_preview_basis"], "priority_windows_cleared")
        self.assertAlmostEqual(sh_pw.m2.last[0]["cyclist_coordination"][0]["m2_keep_leave_s"], 2.4, places=6)

        # 1c. Candidate zone_inside=False or stalled keep (speed=0.0) must NOT upgrade to stable_clear
        #     even when ev.ego_inside_zone=True and zone_id matches; must stay soft_decel [3, 4, 8].
        sh_no_zi, allowed_no_zi, _ = _prime_and_eval(
            cands_step2=tuple(_cand(zone_inside=False) for _ in range(9)),
        )
        self.assertEqual(allowed_no_zi, [3, 4, 8])
        self.assertEqual(sh_no_zi.m2.counts["coord_red_braking_soft"], 1)
        self.assertEqual(sh_no_zi.m2.counts["coord_red_braking_clear"], 0)

        sh_stall, allowed_stall, _ = _prime_and_eval(
            cands_step2=tuple(_cand(speed=0.0) if a == 0 else _cand() for a in range(9)),
        )
        self.assertEqual(allowed_stall, [3, 4, 8])
        self.assertEqual(sh_stall.m2.counts["coord_red_braking_soft"], 1)
        self.assertEqual(sh_stall.m2.counts["coord_red_braking_clear"], 0)

        # 2. Step 3: bike_6 shifts from slot 0 to slot 1 -> tracked by cyclist_id seamlessly!
        env_mask = np.ones(9, dtype=bool)
        cands = tuple(_cand() for _ in range(9))
        obs3 = _make_obs_row(
            ego_speed=1.2, in_junc=True,
            cyclists=[
                {"long_m": -10.0, "lat_m": -10.0, "dv_long": 0.0, "dv_lat": 0.0, "ttc_s": 5.0},
                _crossing_bike_obs(long_m=5.0, lat_m=5.2, ttc_s=1.2, c_spd=4.3),
            ],
        )
        ev3 = _pad_ev({
            0: _make_red_braking_evidence(
                cyclist_id="bike_other", slot_idx=0, snapshot_time=31.7,
                rel_long_m=-10.0, rel_lat_m=-10.0, speed_mps=0.0, accel_mps2=0.0,
                conflict_relevant=False,
            ),
            1: _make_red_braking_evidence(
                cyclist_id="bike_6", slot_idx=1, snapshot_time=31.7,
                rel_long_m=5.0, rel_lat_m=5.2, speed_mps=4.3, accel_mps2=-3.0,
                dist_stopline_m=3.9, dist_zone_entry_m=5.1,
            ),
        })
        sh.m2.reset_stats()
        m3, _, _ = sh.evaluate_masks(
            obs3[None, :], env_mask[None, :],
            candidates=[cands], cyclist_evidence=[ev3], snapshot_times=[31.7], agent_ids=["av_7"],
        )
        sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertEqual([int(a) for a in np.flatnonzero(m3[0])], [0, 3, 4, 8])
        self.assertEqual(sh.m2.last[0]["cyclist_coordination"][0]["braking_streak"], 3)

        # 3. Step 4: bike_6 stops braking (a=+0.5) -> immediately snaps back to HARD [4]!
        ev4 = _pad_ev({
            0: _make_red_braking_evidence(
                cyclist_id="bike_other", slot_idx=0, snapshot_time=31.9,
                rel_long_m=-10.0, rel_lat_m=-10.0, speed_mps=0.0, accel_mps2=0.0,
                conflict_relevant=False,
            ),
            1: _make_red_braking_evidence(
                cyclist_id="bike_6", slot_idx=1, snapshot_time=31.9,
                rel_long_m=5.0, rel_lat_m=5.2, speed_mps=4.4, accel_mps2=0.5,
                dist_stopline_m=3.1, dist_zone_entry_m=4.3,
            ),
        })
        sh.m2.reset_stats()
        m4, _, _ = sh.evaluate_masks(
            obs3[None, :], env_mask[None, :],
            candidates=[cands], cyclist_evidence=[ev4], snapshot_times=[31.9], agent_ids=["av_7"],
        )
        sh.m2.record(torch.zeros((1, 9)), [4], stochastic=False)
        self.assertEqual([int(a) for a in np.flatnonzero(m4[0])], [4])
        self.assertEqual(sh.m2.counts["coord_red_braking_clear"], 0)
        self.assertEqual(sh.m2.counts["coord_red_braking_soft"], 0)

        # 4. Soft decel tier: ego outside zone (ego_inside_zone=False) -> strictly [3, 4, 8]!
        sh_soft, allowed_soft, _ = _prime_and_eval(
            ev2_kwargs={"ego_inside_zone": False},
            cands_step2=tuple(_cand(zone_inside=False) for _ in range(9)),
        )
        self.assertEqual(allowed_soft, [3, 4, 8])
        self.assertEqual(sh_soft.m2.counts["coord_red_braking_soft"], 1)
        self.assertEqual(sh_soft.m2.counts["coord_red_braking_clear"], 0)

        # 5. Soft decel tier when keep(0) is blocked by M2 preview while decel(3)/mild_decel(8) are clear:
        cands_keep_blk = tuple(
            _cand(status="inside_overlap", blocked=True) if a == 0 else _cand()
            for a in range(9)
        )
        sh_kb, allowed_kb, _ = _prime_and_eval(cands_step2=cands_keep_blk)
        self.assertEqual(allowed_kb, [3, 4, 8])
        self.assertEqual(sh_kb.m2.counts["coord_red_braking_soft"], 1)

        # 6. Soft decel tier when margins are positive (>=0) but below stable_clear bonus (m_stop=0.10):
        #    v=4.9, b_obs=3.0 => v^2/(2*b)=4.0017; d_stop=4.40 => m_stop=0.098 >= 0 but < 0.20
        sh_marg, allowed_marg, _ = _prime_and_eval(
            ev2_kwargs={"dist_stopline_m": 4.40, "dist_zone_entry_m": 5.80},
        )
        self.assertEqual(allowed_marg, [3, 4, 8])
        self.assertEqual(sh_marg.m2.counts["coord_red_braking_soft"], 1)

        # 7. Truly stopped behind red light (v=0.0, a=0.0, d_stop=1.0, d_zone=2.1) after braking -> stable_clear:
        sh_stop, allowed_stop, _ = _prime_and_eval(
            ev1_kwargs={"speed_mps": 0.12, "accel_mps2": -2.0, "dist_stopline_m": 1.02, "dist_zone_entry_m": 2.20},
            ev2_kwargs={"speed_mps": 0.0, "accel_mps2": 0.0, "dist_stopline_m": 1.00, "dist_zone_entry_m": 2.18},
        )
        self.assertEqual(allowed_stop, [0, 3, 4, 8])

    def test_fail_closed_matrix_every_precondition_individually(self) -> None:
        # Every single violation MUST revert to HARD [4] with zero coordination!
        cases: list[tuple[str, dict]] = [
            ("single_step_only", {"skip_step1": True}),
            ("duplicate_timestamp", {"snap_t1": 31.5, "snap_t2": 31.5, "expected_t2": 31.5}),
            ("dt_gap_too_large", {"snap_t1": 31.1, "snap_t2": 31.5, "expected_t2": 31.5}),
            ("fake_accel_spike_no_dv", {"ev1_kwargs": {"speed_mps": 5.0, "accel_mps2": -1.0}, "ev2_kwargs": {"speed_mps": 4.9, "accel_mps2": -3.0}}),
            ("insufficient_m_stop", {"ev2_kwargs": {"dist_stopline_m": 4.10, "dist_zone_entry_m": 6.50}}),
            ("insufficient_m_zone", {"ev2_kwargs": {"dist_stopline_m": 4.80, "dist_zone_entry_m": 5.00}}),
            ("missing_dist_stopline", {"ev2_kwargs": {"dist_stopline_m": None}}),
            ("missing_dist_zone_entry", {"ev2_kwargs": {"dist_zone_entry_m": None}}),
            ("cyclist_inside_zone", {"ev2_kwargs": {"inside_zone": True, "dist_stopline_m": 0.0, "dist_zone_entry_m": 0.0}}),
            ("tls_green", {"ev2_kwargs": {"tls_state": "G"}}),
            ("tls_yellow", {"ev2_kwargs": {"tls_state": "y"}}),
            ("tls_yield_green", {"ev2_kwargs": {"tls_state": "g"}}),
            ("tls_invalid", {"ev2_kwargs": {"tls_valid": False}}),
            ("has_priority", {"ev2_kwargs": {"has_priority": True}}),
            ("priority_invalid", {"ev2_kwargs": {"priority_valid": False}}),
            ("risk_ambiguous", {"ev2_kwargs": {"risk_ambiguous": True}}),
            ("topology_ambiguous", {"ev2_kwargs": {"topology_unambiguous": False}}),
            ("site_invalid", {"ev2_kwargs": {"site_valid": False}}),
            ("not_conflict_relevant", {"ev2_kwargs": {"conflict_relevant": False}}),
            ("motion_invalid", {"ev2_kwargs": {"motion_valid": False}}),
            ("evidence_invalid", {"ev2_kwargs": {"evidence_valid": False}}),
            ("stale_snapshot_time", {"snap_t2": 31.3, "expected_t2": 31.5}),
            ("missing_snapshot_time", {"expected_t2": None}),
            ("missing_evidence_row", {"pass_ev2_none": True}),
            (
                "obs_pos_mismatch",
                {
                    "obs_step2": _make_obs_row(
                        ego_speed=1.2, in_junc=True,
                        cyclists=[_crossing_bike_obs(long_m=5.0, lat_m=6.0, ttc_s=1.2, c_spd=4.9)],
                    ),
                    "ev2_kwargs": {"rel_long_m": 8.0},
                },
            ),
            ("creeping_forward_at_low_speed", {"ev1_kwargs": {"speed_mps": 0.10, "accel_mps2": 0.0}, "ev2_kwargs": {"speed_mps": 0.14, "accel_mps2": 0.02, "dist_stopline_m": 1.0, "dist_zone_entry_m": 2.0}}),
            (
                "close_obb_lt_1_8",
                {
                    "obs_step2": _make_obs_row(
                        ego_speed=1.2, in_junc=True,
                        cyclists=[_crossing_bike_obs(long_m=2.0, lat_m=1.5, ttc_s=1.2, c_spd=4.9)],
                    ),
                    "ev2_kwargs": {"rel_long_m": 2.0, "rel_lat_m": 1.5},
                },
            ),
            (
                "standstill_blocked_front_cone",
                {
                    "obs_step2": _make_obs_row(
                        ego_speed=1.2, in_junc=True,
                        cyclists=[_crossing_bike_obs(long_m=4.0, lat_m=1.0, ttc_s=1.2, c_spd=4.9)],
                    ),
                    "ev2_kwargs": {"rel_long_m": 4.0, "rel_lat_m": 1.0},
                },
            ),
            (
                "m2_mild_decel_blocked",
                {"cands_step2": tuple(_cand(status="inside_overlap", blocked=True) if a == 8 else _cand() for a in range(9))},
            ),
            (
                "m2_following_margin_negative",
                {"cands_step2": tuple(_cand(status="following", blocked=False, following_margin_m=-0.05) if a == 3 else _cand() for a in range(9))},
            ),
            (
                "m2_zone_id_mismatch",
                {"cands_step2": tuple(_cand(zone_id="OTHER_SITE") for _ in range(9))},
            ),
            (
                "m2_zone_id_none",
                {"cands_step2": tuple(_cand(zone_id=None) for _ in range(9))},
            ),
            (
                "m2_zone_id_empty",
                {"cands_step2": tuple(_cand(zone_id="") for _ in range(9))},
            ),
            (
                "ev_site_id_empty",
                {"ev2_kwargs": {"site_id": ""}},
            ),
            (
                "m2_inside_clear_missing_leave_s",
                {"cands_step2": tuple(_cand(status="inside_clear", leave_s=None) for _ in range(9))},
            ),
        ]
        for name, kwargs in cases:
            with self.subTest(case=name):
                sh, allowed, _ = _prime_and_eval(**kwargs)
                self.assertEqual(allowed, [4], msg=f"Case {name} failed to stay HARD [4]")
                self.assertEqual(sh.m2.counts["coord_red_braking_soft"], 0, msg=name)
                self.assertEqual(sh.m2.counts["coord_red_braking_clear"], 0, msg=name)

    def test_multi_object_isolation_never_restores_other_object_hard_block(self) -> None:
        # Subcase A: Slot 0 qualifies for stable_clear, Slot 1 (green-light non-braking bike) forces HARD [4].
        obs_two_bikes = _make_obs_row(
            ego_speed=1.2, in_junc=True,
            cyclists=[
                _crossing_bike_obs(long_m=5.0, lat_m=6.0, ttc_s=1.2, c_spd=4.9),
                _crossing_bike_obs(long_m=4.5, lat_m=-5.5, ttc_s=1.1, c_spd=4.5),
            ],
        )
        bike_green = _make_red_braking_evidence(
            cyclist_id="bike_green", slot_idx=1, snapshot_time=31.5,
            rel_long_m=4.5, rel_lat_m=-5.5, speed_mps=4.5, accel_mps2=0.0,
            tls_state="G", has_priority=True,
        )
        sh_a, allowed_a, _ = _prime_and_eval(
            obs_step2=obs_two_bikes,
            extra_ev2={1: bike_green},
        )
        # Slot 0 coordinated, but Slot 1's hard block MUST dominate -> final support strictly [4]!
        self.assertEqual(allowed_a, [4])
        self.assertEqual(sh_a.m2.counts["coord_red_braking_clear"], 1)

        # Subcase B: Slot 0 qualifies for stable_clear, while a motor vehicle directly ahead forces HARD [4].
        obs_bike_and_veh = _make_obs_row(
            ego_speed=3.0, in_junc=True,
            cyclists=[_crossing_bike_obs(long_m=5.0, lat_m=6.0, ttc_s=1.2, c_spd=4.9)],
            vehicles=[{"long_m": 4.0, "lat_m": 0.0, "dv_long": -3.0, "dv_lat": 0.0, "ttc_s": 0.8}],
        )
        sh_b, allowed_b, _ = _prime_and_eval(obs_step2=obs_bike_and_veh)
        self.assertEqual(allowed_b, [4])

    def test_mode_isolation_reset_clock_rollback_and_7a_behavior(self) -> None:
        # 1. Shadow mode must NEVER mutate execution brake_history or execution mask!
        sh_s, allowed_s, _ = _prime_and_eval(mode="shadow")
        self.assertEqual(allowed_s, list(range(9)))  # shadow returns all-True mask
        self.assertEqual(sh_s.m2.cyc_brake_hist, {})
        self.assertIn("av_7", sh_s.m2.shadow_cyc_brake_hist)
        self.assertEqual(sh_s.m2.counts["coord_red_braking_clear"], 1)

        # 2. Non-M2 and M2 off never coordinate or populate history.
        env_mask = np.ones(9, dtype=bool)
        obs2 = _make_obs_row(
            ego_speed=1.2, in_junc=True,
            cyclists=[_crossing_bike_obs(long_m=5.0, lat_m=6.0, ttc_s=1.2, c_spd=4.9)],
        )
        ev2 = _pad_ev({0: _make_red_braking_evidence(snapshot_time=31.5)})
        sh_non = _make_shield()
        m_non, _, _ = sh_non.evaluate_masks(
            obs2[None, :], env_mask[None, :], cyclist_evidence=[ev2], snapshot_times=[31.5], agent_ids=["av_7"],
        )
        self.assertEqual([int(a) for a in np.flatnonzero(m_non[0])], [4])
        self.assertEqual(sh_non.m2.cyc_brake_hist, {})

        # 3. reset_hysteresis(["av_7"]) clears braking history -> next step cannot claim streak >= 2.
        sh_r, allowed_r, _ = _prime_and_eval()
        self.assertEqual(allowed_r, [0, 3, 4, 8])
        sh_r.reset_hysteresis(["av_7"])
        self.assertNotIn("av_7", sh_r.m2.cyc_brake_hist)
        cands = tuple(_cand() for _ in range(9))
        sh_r.m2.reset_stats()
        m_post, _, _ = sh_r.evaluate_masks(
            obs2[None, :], env_mask[None, :],
            candidates=[cands], cyclist_evidence=[ev2], snapshot_times=[31.5], agent_ids=["av_7"],
        )
        self.assertEqual([int(a) for a in np.flatnonzero(m_post[0])], [4])

        # 4. Backward clock jump (new episode without explicit reset) clears history -> fails closed!
        sh_back, allowed_back, _ = _prime_and_eval(snap_t1=31.3, snap_t2=1.0, expected_t2=1.0)
        self.assertEqual(allowed_back, [4])

        # 5. 7-action space: stable_clear allows [0, 3, 4]; soft_decel on hard allows [3, 4].
        _, allowed_7c, _ = _prime_and_eval(num_actions=7)
        self.assertEqual(allowed_7c, [0, 3, 4])
        _, allowed_7s, _ = _prime_and_eval(
            num_actions=7,
            ev2_kwargs={"ego_inside_zone": False},
            cands_step2=tuple(_cand(zone_inside=False) for _ in range(7)),
        )
        self.assertEqual(allowed_7s, [3, 4])

    @unittest.skipIf(os.environ.get("MARL_FAST_UNIT_ONLY") == "1", "Live SUMO integration test")
    def test_real_south_2001_av7_coordination_and_xai_parity(self) -> None:
        if not CKPT.exists():
            self.skipTest(f"Frozen checkpoint not found: {CKPT}")

        # Run batched select_actions() vs single-agent explain_step() (XAI/GIF path) on seed 2001.
        cfg = load_config(ROOT / "configs/env/south_9a_m2.yaml")
        cfg["action"]["m2"]["mode"] = "enforce"

        def _run(use_explain: bool):
            policy = CheckpointPolicy.from_path(CKPT, device="cpu")
            env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=ROOT)
            policy.configure_env(env)
            policy.reset(seed=2001)
            obs, infos = env.reset(seed=2001)
            seq: list[tuple[int, dict[str, int]]] = []
            av7_157_163: dict[int, int] = {}
            step = 0
            try:
                while env.agents:
                    if use_explain:
                        actions = {}
                        for aid, a_obs in obs.items():
                            inf = infos.get(aid, {})
                            rec = policy.explain_step(
                                a_obs,
                                inf.get("action_mask"),
                                shield_obs=inf.get("shield_obs"),
                                m2=inf.get("m2"),
                                cyclist_evidence=inf.get("cyclist_evidence"),
                                snapshot_time=inf.get("snapshot_time"),
                                agent_id=aid,
                                active=bool(inf.get("active", True)),
                                action_names=env.action_names,
                            )
                            actions[aid] = int(rec["action"])
                    else:
                        actions = policy.select_actions(obs, infos)
                    if 157 <= step <= 163 and "av_7" in actions:
                        av7_157_163[step] = int(actions["av_7"])
                    seq.append((step, {a: int(v) for a, v in actions.items()}))
                    obs, _, _, _, infos = env.step(actions)
                    step += 1
                m = env.get_episode_metrics()
                return seq, av7_157_163, m, dict(policy.shield.m2.counts), dict(env.m2_stats)
            finally:
                env.close()

        seq_batch, av7_batch, m_batch, cnt_batch, m2_batch = _run(use_explain=False)
        seq_xai, av7_xai, _, cnt_xai, _ = _run(use_explain=True)

        self.assertEqual(seq_batch, seq_xai)
        self.assertEqual(av7_batch, {st: 0 for st in range(157, 164)})
        self.assertEqual(av7_xai, av7_batch)
        self.assertEqual(m_batch.total_collisions, 0)
        self.assertAlmostEqual(m_batch.av_passing_rate, 1.0, places=6)
        self.assertEqual(cnt_batch.get("emergency", 0), 0)
        self.assertEqual(m2_batch["infeasible"], 0)
        self.assertEqual(m2_batch["reserve_infeasible"], 0)
        self.assertEqual(cnt_batch.get("coord_red_braking_clear", 0), 7)
        self.assertEqual(cnt_xai.get("coord_red_braking_clear", 0), 7)


if __name__ == "__main__":
    unittest.main()
