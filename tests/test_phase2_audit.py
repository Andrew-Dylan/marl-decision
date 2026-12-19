"""Offline headless unit tests for scripts/analysis/phase2_m1_audit.py (no SUMO)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marl_decision.envs.conflicts import (
    extract_conflicts,
    parse_net_topology_from_string,
    validate_snapshot,
)
from marl_decision.envs.events import TTCConfig
from marl_decision.envs.metrics import EpisodeMetrics
from marl_decision.envs.observation import (
    ObservationBuilder,
    ObservationConfig,
    SimSnapshot,
    VehicleState,
)
from scripts.analysis.phase1_sidechannel_audit import (
    EpisodeRolloutTrace,
    RealSubstepSnapshot,
    compute_selected_cyclist_ids,
    write_audit_json,
)
from scripts.analysis.phase2_m1_audit import (
    AUDIT_SCHEMA_VERSION,
    DEFAULT_CYC_ROW_DIM,
    DEFAULT_EGO_ROW_DIM,
    DEFAULT_TLS_CATEGORIES,
    INTERPRETATION_NOTICE,
    RouteAuditBackendProxy,
    RouteLeakageTracker,
    RowFeatureValidityTracker,
    TTCMissedObservation,
    build_shadow_m1_snapshot,
    check_route_mutation_invariance,
    compare_against_phase1_baseline,
    compute_shadow_selected_cyclists_ordered,
    run_phase2_m1_audit,
    summarize_ttc_missed_selection,
)


def _synthetic_crossing_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8"?>
<net version="1.20">
    <edge id=":J_0" function="internal">
        <lane id=":J_0_0" index="0" disallow="tram" speed="13.89" length="10.00" width="3.20" shape="10,5 10,15"/>
    </edge>
    <edge id=":J_1" function="internal">
        <lane id=":J_1_0" index="0" allow="bicycle" speed="5.56" length="10.00" width="1.00" shape="5,10 15,10"/>
    </edge>
    <edge id="A_pre" from="N0" to="J">
        <lane id="A_pre_0" index="0" disallow="tram" speed="13.89" length="40.00" width="3.20" shape="10,-35 10,5"/>
    </edge>
    <edge id="A_out" from="J" to="N2">
        <lane id="A_out_0" index="0" disallow="tram" speed="13.89" length="30.00" width="3.20" shape="10,15 10,45"/>
    </edge>
    <edge id="B_pre" from="M0" to="J">
        <lane id="B_pre_0" index="0" allow="bicycle" speed="5.56" length="40.00" width="1.00" shape="-35,10 5,10"/>
    </edge>
    <edge id="B_out" from="J" to="M2">
        <lane id="B_out_0" index="0" allow="bicycle" speed="5.56" length="20.00" width="1.00" shape="15,10 35,10"/>
    </edge>
    <tlLogic id="TL_J" type="static" programID="0" offset="0">
        <phase duration="22" state="gG"/>
        <phase duration="3" state="gy"/>
        <phase duration="29" state="rr"/>
    </tlLogic>
    <junction id="J" type="traffic_light" x="10" y="10" incLanes="A_pre_0 B_pre_0" intLanes=":J_0_0 :J_1_0">
        <request index="0" response="00" foes="10" cont="0"/>
        <request index="1" response="01" foes="01" cont="0"/>
    </junction>
    <connection from="A_pre" to="A_out" fromLane="0" toLane="0" via=":J_0_0" tl="TL_J" linkIndex="0" dir="s" state="o"/>
    <connection from=":J_0" to="A_out" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="B_pre" to="B_out" fromLane="0" toLane="0" via=":J_1_0" tl="TL_J" linkIndex="1" dir="s" state="O"/>
    <connection from=":J_1" to="B_out" fromLane="0" toLane="0" dir="s" state="M"/>
</net>
"""


def _south_style_obs_cfg(**overrides: Any) -> ObservationConfig:
    params: dict[str, Any] = {
        "perception_range": 60.0,
        "max_cyclists": 6,
        "max_vehicles": 5,
        "include_turn_intent": True,
        "include_tls_features": True,
        "include_neighbor_heading_accel": True,
        "cyclist_vclass": "bicycle",
        "cyclist_los_occlusion": False,
        "ttc_horizon": 5.0,
    }
    params.update(overrides)
    return ObservationConfig(**params)


def _mock_relevance_key(
    ctx: Any,
    ego: VehicleState,
    cyc: VehicleState,
    tls_link_states: Any,
    *,
    euclid_dist: float,
    horizon_s: float,
) -> tuple[Any, ...]:
    del ctx, ego, tls_link_states, horizon_s
    # Synthetic rule: cyclists currently on B_pre_0 are conflict-relevant (tier 0).
    if cyc.lane_id == "B_pre_0":
        return (0, 0.2, float(euclid_dist), str(cyc.veh_id))
    return (1, float(euclid_dist), str(cyc.veh_id))


class _SyntheticShadowM1Builder:
    """Minimal builder emitting [legacy ego 11 | RoW 15 | 6*(legacy cyc 9 | RoW 9) | 5*18]."""

    def __init__(
        self,
        base_cfg: ObservationConfig,
        *,
        cyclist_slot_order: str,
        leak_cyclist_route: bool = False,
        tls_category: str = "g",
        next_zone_valid: float = 1.0,
        interval_valid_by_id: dict[str, float] | None = None,
    ) -> None:
        self.base_builder = ObservationBuilder(base_cfg)
        self.config = base_cfg
        self.cyclist_slot_order = cyclist_slot_order
        self.obs_version = "m1_row_rel" if cyclist_slot_order == "relevance" else "m1_row"
        self.leak_cyclist_route = leak_cyclist_route
        self.tls_category = tls_category
        self.next_zone_valid = next_zone_valid
        self.interval_valid_by_id = dict(interval_valid_by_id or {})

    @property
    def ego_dim(self) -> int:
        return self.base_builder.ego_dim + DEFAULT_EGO_ROW_DIM

    @property
    def cyclist_slot_dim(self) -> int:
        return self.base_builder.cyclist_slot_dim + DEFAULT_CYC_ROW_DIM

    @property
    def vehicle_slot_dim(self) -> int:
        return self.base_builder.vehicle_slot_dim + DEFAULT_CYC_ROW_DIM

    @property
    def obs_dim(self) -> int:
        return (
            self.ego_dim
            + self.config.max_cyclists * self.cyclist_slot_dim
            + self.config.max_vehicles * self.vehicle_slot_dim
        )

    def build_shield_obs(self, snapshot: SimSnapshot, agent_id: str) -> np.ndarray:
        return self.base_builder.build_shield_obs(snapshot, agent_id)

    def build_obs(self, snapshot: SimSnapshot, agent_id: str) -> np.ndarray:
        out = np.zeros(self.obs_dim, dtype=np.float32)
        ego = snapshot.vehicles.get(agent_id)
        if ego is None:
            return out
        legacy = self.base_builder.build_obs(snapshot, agent_id)
        leg_ego = self.base_builder.ego_dim
        leg_cyc = self.base_builder.cyclist_slot_dim
        out[:leg_ego] = legacy[:leg_ego]

        # Ego RoW block (15 dims)
        tls_idx = DEFAULT_TLS_CATEGORIES.index(self.tls_category)
        out[leg_ego + tls_idx] = 1.0
        out[leg_ego + 7] = self.next_zone_valid
        if self.next_zone_valid > 0.5:
            out[leg_ego + 8] = 1.0  # crossing
            out[leg_ego + 10] = 1.0  # ego must yield
            out[leg_ego + 11] = 0.25
            out[leg_ego + 12] = 0.40
            out[leg_ego + 14] = 1.0

        selected = compute_shadow_selected_cyclists_ordered(
            snapshot,
            agent_id,
            self.config,
            cyclist_slot_order=self.cyclist_slot_order,
            row_context=None,
            relevance_key_fn=_mock_relevance_key,
        )
        cyc_off = self.ego_dim
        cyc_stride = self.cyclist_slot_dim
        for slot_idx, cid in enumerate(selected):
            cyc = snapshot.vehicles[cid]
            base = cyc_off + slot_idx * cyc_stride
            out[base + 0] = 1.0  # visible
            out[base + 1] = float(cyc.x - ego.x) / self.config.perception_range
            out[base + 2] = float(cyc.y - ego.y) / self.config.perception_range
            row = base + leg_cyc
            is_rel = 1.0 if cyc.lane_id == "B_pre_0" else 0.0
            iv_valid = self.interval_valid_by_id.get(cid, 0.0 if cyc.speed < 0.3 else 1.0)
            out[row + 0] = is_rel
            out[row + 1] = is_rel
            out[row + 2] = 0.3 if is_rel else 1.0
            out[row + 3] = 0.0
            out[row + 4] = 0.2 if iv_valid > 0.5 else 0.0
            out[row + 5] = 0.5 if iv_valid > 0.5 else 1.0
            out[row + 6] = iv_valid
            out[row + 7] = is_rel
            out[row + 8] = is_rel
            if self.leak_cyclist_route:
                out[row + 4] = float(len(cyc.route) + cyc.route_index) * 0.1
        return out


class TestRouteLeakageInstrumentation(unittest.TestCase):
    def test_tracker_passes_with_zero_cyclist_calls_and_fails_on_leak(self) -> None:
        tracker = RouteLeakageTracker()
        tracker.record("env_legacy_obs_or_step", "getRoute", "av_0")
        tracker.record("env_legacy_obs_or_step", "getRouteIndex", "av_0")
        ok_summary = tracker.summarize(av_ids={"av_0"}, cyclist_ids={"cyc_0"})
        self.assertTrue(ok_summary["passed"])
        self.assertEqual(ok_summary["overall"]["cyclist_total_route_calls"], 0)
        self.assertEqual(ok_summary["overall"]["by_role"]["av"]["getRoute"], 1)
        self.assertEqual(ok_summary["overall"]["by_role"]["av"]["getRouteIndex"], 1)

        tracker.record("env_legacy_obs_or_step", "getRouteIndex", "cyc_0")
        bad_summary = tracker.summarize(av_ids={"av_0"}, cyclist_ids={"cyc_0"})
        self.assertFalse(bad_summary["passed"])
        self.assertEqual(bad_summary["overall"]["cyclist_get_route_calls"], 0)
        self.assertEqual(bad_summary["overall"]["cyclist_get_route_index_calls"], 1)
        self.assertEqual(bad_summary["overall"]["cyclist_ids_queried"], ["cyc_0"])

    def test_proxy_separates_env_conn_from_sidechannel_raw_conn(self) -> None:
        speed_events: list[tuple[str, float, bool]] = []
        raw_veh = SimpleNamespace(
            getRoute=lambda vid: ("e0", "e1"),
            getRouteIndex=lambda vid: 0,
            setSpeed=lambda vid, spd: None,
        )
        raw_conn = SimpleNamespace(vehicle=raw_veh)

        class _Backend:
            @property
            def conn(self) -> Any:
                return raw_conn

            def start(self, *args: Any, **kwargs: Any) -> Any:
                del args, kwargs
                return raw_conn

            def step(self, step: float = 0.0) -> None:
                del step

        seen_raw: list[bool] = []

        def _after_step(conn_arg: Any) -> None:
            # Side-channel reads raw conn directly — must NOT be counted as env leakage.
            seen_raw.append(conn_arg is raw_conn)
            conn_arg.vehicle.getRoute("cyc_0")
            conn_arg.vehicle.getRouteIndex("cyc_0")

        tracker = RouteLeakageTracker()
        proxy = RouteAuditBackendProxy(
            _Backend(),
            _after_step,
            on_set_speed=lambda vid, spd, ok, err: speed_events.append((vid, spd, ok)),
            route_tracker=tracker,
            context="env_test",
        )
        # Env calls through proxy.conn ARE counted.
        proxy.conn.vehicle.getRoute("av_0")
        proxy.conn.vehicle.setSpeed("av_0", 4.5)
        proxy.step()

        self.assertEqual(seen_raw, [True])
        self.assertEqual(speed_events, [("av_0", 4.5, True)])
        summary = tracker.summarize(av_ids={"av_0"}, cyclist_ids={"cyc_0"})
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["overall"]["by_role"]["av"]["getRoute"], 1)
        self.assertEqual(summary["overall"]["cyclist_total_route_calls"], 0)


class TestTTCMissedSelection(unittest.TestCase):
    def test_strict_lt_3s_and_three_level_aggregation(self) -> None:
        obs = [
            TTCMissedObservation("r", "e0", "ep1", 0, 0, "av_0", "cyc_0", 2.9, 10.0, True, False),
            TTCMissedObservation("r", "e0", "ep1", 0, 0, "av_0", "cyc_1", 1.5, 8.0, True, True),
            # Exact 3.0 s boundary must NOT qualify under strict TTC < 3.0 s.
            TTCMissedObservation("r", "e0", "ep1", 0, 0, "av_0", "cyc_2", 3.0, 12.0, True, False),
            # Out-of-range qualifying cyclist in a second episode.
            TTCMissedObservation("r", "e0", "ep2", 1, 2, "av_1", "cyc_3", 2.1, 75.0, False, False),
        ]
        res = summarize_ttc_missed_selection(obs, lt_threshold_s=3.0)
        self.assertEqual(res["qualifying_instances"], 3)
        self.assertEqual(res["missed_instances"], 2)
        self.assertAlmostEqual(res["instance_missed_rate"], 2.0 / 3.0)
        self.assertEqual(res["qualifying_decisions"], 2)
        self.assertEqual(res["missed_decisions"], 2)
        self.assertEqual(res["qualifying_episodes"], 2)
        self.assertEqual(res["missed_episodes"], 2)
        self.assertEqual(res["in_range_qualifying_instances"], 2)
        self.assertEqual(res["in_range_missed_instances"], 1)
        self.assertEqual(res["out_of_range_instances"], 1)

        empty = summarize_ttc_missed_selection([], lt_threshold_s=3.0)
        self.assertIsNone(empty["instance_missed_rate"])
        self.assertIsNone(empty["decision_missed_rate"])
        self.assertIsNone(empty["episode_missed_rate"])


class TestRowFeatureValidityTracker(unittest.TestCase):
    def test_counts_tls_categories_zone_and_interval_valid_rates(self) -> None:
        vt = RowFeatureValidityTracker(
            legacy_ego_dim=11, legacy_cyc_dim=9, max_cyclists=6
        )
        # Empty tracker yields None rates.
        d0 = vt.to_dict()
        self.assertIsNone(d0["query_failed_rate"])
        self.assertIsNone(d0["next_zone_valid_rate"])
        self.assertIsNone(d0["interval_valid_0_rate"])

        # Obs 1: query_failed, next_zone_valid=0, 1 relevant cyclist with interval_valid=0
        o1 = np.zeros(224, dtype=np.float32)
        o1[11 + 6] = 1.0  # query_failed
        o1[26 + 0] = 1.0  # slot 0 visible
        o1[26 + 9 + 0] = 1.0  # conflict_relevant
        o1[26 + 9 + 6] = 0.0  # interval_valid=0
        o1[26 + 9 + 7] = 1.0  # cyclist_has_priority
        vt.record(o1)

        # Obs 2: no_light, next_zone_valid=1 (crossing, must_yield), 1 irrelevant cyclist iv=1
        o2 = np.zeros(224, dtype=np.float32)
        o2[11 + 5] = 1.0  # no_light
        o2[11 + 7] = 1.0  # next_zone_valid
        o2[11 + 8] = 1.0  # crossing
        o2[11 + 10] = 1.0  # ego_must_yield
        o2[26 + 0] = 1.0  # slot 0 visible
        o2[26 + 9 + 0] = 0.0  # irrelevant
        o2[26 + 9 + 6] = 1.0  # interval_valid=1
        vt.record(o2)

        d = vt.to_dict()
        self.assertEqual(d["ego_decisions"], 2)
        self.assertEqual(d["query_failed_count"], 1)
        self.assertAlmostEqual(d["query_failed_rate"], 0.5)
        self.assertEqual(d["no_light_count"], 1)
        self.assertAlmostEqual(d["no_light_rate"], 0.5)
        self.assertEqual(d["next_zone_valid_count"], 1)
        self.assertAlmostEqual(d["next_zone_valid_rate"], 0.5)
        self.assertEqual(d["populated_cyclist_slots"], 2)
        self.assertEqual(d["conflict_relevant_slots"], 1)
        self.assertEqual(d["interval_valid_0_count"], 1)
        self.assertAlmostEqual(d["interval_valid_0_rate"], 0.5)
        self.assertEqual(d["interval_valid_0_given_relevant_count"], 1)
        self.assertAlmostEqual(d["interval_valid_0_given_relevant_rate"], 1.0)
        self.assertEqual(d["invalid_tls_onehot_count"], 0)


class TestShadowSnapshotAndMutationInvariance(unittest.TestCase):
    def test_shadow_snapshot_fills_real_cyclist_lane_and_strips_routes(self) -> None:
        topo = parse_net_topology_from_string(_synthetic_crossing_xml())
        av = VehicleState(
            "av_0", 10.0, -5.0, 5.0, 0.0, vclass="passenger", is_av=True,
            lane_id="A_pre_0", lane_pos=30.0, lane_length=40.0, route=("A_pre", "A_out"), route_index=0,
        )
        # Placeholder cyclist (mirrors observation.py legacy only_av_allowed_speed=True).
        cyc_obs = VehicleState(
            "cyc_0", -5.0, 10.0, 3.0, 90.0, vclass="bicycle", is_av=False,
            lane_id="B_pre_0", lane_pos=0.0, lane_length=1.0, route=("B_pre", "B_out"), route_index=0,
        )
        cyc_missing = VehicleState(
            "cyc_1", -8.0, 10.0, 2.0, 90.0, vclass="bicycle", is_av=False,
            lane_id="B_pre_0", lane_pos=0.0, lane_length=1.0, route=("B_pre", "B_out"), route_index=0,
        )
        obs_snap = SimSnapshot(sim_time=1.0, vehicles={"av_0": av, "cyc_0": cyc_obs, "cyc_1": cyc_missing})
        real_cyc_vs = validate_snapshot(
            "cyc_0", lane_id="B_pre_0", lane_pos=30.0, lane_length=40.0,
            route=("B_pre", "B_out"), route_index=0, x=-5.0, y=10.0, heading_rad=0.0,
            length=1.8, width=0.6, speed=3.0, role="cyclist", vclass="bicycle", topology=topo,
        )
        real_snap = RealSubstepSnapshot(
            sim_time=1.0, phase="main", decision_step=0, substep=0,
            vehicles={"cyc_0": real_cyc_vs}, live_tls_states={"TL_J": "gG"},
            departed_ids=(), arrived_ids=(), collisions=(),
            active_av_ids=("av_0",), active_cyclist_ids=("cyc_0",),
        )

        with patch("scripts.analysis.phase2_m1_audit._snapshot_supports_tls_link_states", return_value=True):
            # Support tls_link_states kwarg if observation.py hasn't added it yet.
            orig_init = SimSnapshot.__init__
            has_tls_field = hasattr(SimSnapshot, "tls_link_states")
            if not has_tls_field:
                class _FakeSnap(SimSnapshot):
                    def __init__(self, *args: Any, tls_link_states: Any = None, **kwargs: Any) -> None:
                        super().__init__(*args, **kwargs)
                        self.tls_link_states = tls_link_states
                target_cls: Any = _FakeSnap
            else:
                target_cls = SimSnapshot

            with patch("scripts.analysis.phase2_m1_audit.SimSnapshot", target_cls):
                shadow = build_shadow_m1_snapshot(obs_snap, real_snap, cyclist_vclass="bicycle")
        del orig_init

        self.assertEqual(shadow.vehicles["av_0"].route, ("A_pre", "A_out"))
        self.assertEqual(shadow.vehicles["cyc_0"].lane_id, "B_pre_0")
        self.assertAlmostEqual(shadow.vehicles["cyc_0"].lane_pos, 30.0)
        self.assertAlmostEqual(shadow.vehicles["cyc_0"].lane_length, 40.0)
        self.assertEqual(shadow.vehicles["cyc_0"].route, ())
        self.assertEqual(shadow.vehicles["cyc_0"].route_index, 0)
        # Missing cyclist in real_snap must NOT keep placeholder lane_length=1.0.
        self.assertEqual(shadow.vehicles["cyc_1"].lane_id, "")
        self.assertEqual(shadow.vehicles["cyc_1"].lane_length, 0.0)
        self.assertEqual(shadow.tls_link_states, {"TL_J": "gG"})
        # Original snapshot unmutated.
        self.assertAlmostEqual(obs_snap.vehicles["cyc_0"].lane_length, 1.0)
        self.assertEqual(obs_snap.vehicles["cyc_0"].route, ("B_pre", "B_out"))

    def test_route_mutation_invariance_passes_clean_and_catches_leak(self) -> None:
        cfg = _south_style_obs_cfg()
        av = VehicleState("av_0", 10.0, 0.0, 4.0, 0.0, is_av=True, vclass="passenger", lane_id="A_pre_0")
        cyc = VehicleState("cyc_0", 0.0, 10.0, 3.0, 90.0, is_av=False, vclass="bicycle", lane_id="B_pre_0")
        snap = SimSnapshot(sim_time=1.0, vehicles={"av_0": av, "cyc_0": cyc})

        clean = _SyntheticShadowM1Builder(cfg, cyclist_slot_order="relevance", leak_cyclist_route=False)
        ok, reason = check_route_mutation_invariance(
            clean, snap, "av_0", real_cyclist_routes={"cyc_0": (("B_pre", "B_out"), 0)}
        )
        self.assertTrue(ok)
        self.assertIsNone(reason)

        leaky = _SyntheticShadowM1Builder(cfg, cyclist_slot_order="relevance", leak_cyclist_route=True)
        ok_bad, reason_bad = check_route_mutation_invariance(
            leaky, snap, "av_0", real_cyclist_routes={"cyc_0": (("B_pre", "B_out"), 0)}
        )
        self.assertFalse(ok_bad)
        self.assertIsNotNone(reason_bad)

    def test_relevance_ordering_prioritizes_farther_conflict_relevant_cyclist(self) -> None:
        cfg = _south_style_obs_cfg(max_cyclists=6)
        vehicles: dict[str, VehicleState] = {
            "av_0": VehicleState("av_0", 10.0, -5.0, 5.0, 0.0, is_av=True, vclass="passenger", lane_id="A_pre_0")
        }
        # 6 nearer irrelevant cyclists (distances 3..8 m).
        for i in range(6):
            vehicles[f"cyc_irr_{i}"] = VehicleState(
                f"cyc_irr_{i}", 10.0 + (3.0 + i), -5.0, 2.0, 90.0, vclass="bicycle", lane_id="OTHER_0"
            )
        # 1 farther conflict-relevant cyclist (distance 20 m).
        vehicles["cyc_rel"] = VehicleState(
            "cyc_rel", -5.0, 8.0, 3.0, 90.0, vclass="bicycle", lane_id="B_pre_0"
        )
        snap = SimSnapshot(sim_time=1.0, vehicles=vehicles)

        p1_sel = compute_selected_cyclist_ids(snap, "av_0", cfg)
        near_ord = compute_shadow_selected_cyclists_ordered(
            snap, "av_0", cfg, cyclist_slot_order="nearest"
        )
        rel_ord = compute_shadow_selected_cyclists_ordered(
            snap, "av_0", cfg, cyclist_slot_order="relevance", relevance_key_fn=_mock_relevance_key
        )
        self.assertEqual(frozenset(near_ord), p1_sel)
        self.assertNotIn("cyc_rel", near_ord)
        self.assertEqual(len(rel_ord), 6)
        self.assertEqual(rel_ord[0], "cyc_rel")


class TestCompareAgainstPhase1Baseline(unittest.TestCase):
    def test_matches_and_flags_regression(self) -> None:
        trace = EpisodeRolloutTrace(
            seed=2000,
            episode_id="ep_1_seed_2000",
            rl_steps=2,
            step_actions=[{"av_0": 1, "av_1": 0}, {"av_0": 2}],
            step_rewards=[{"av_0": 0.5, "av_1": 0.2}, {"av_0": 0.3}],
            episode_returns={"av_0": 0.8, "av_1": 0.2},
            mean_av_return=0.5,
            legacy_metrics={
                "total_collisions": 0,
                "cyclist_collisions": 0,
                "collision_pair_counts": {"av_av": 0, "av_cyclist": 0},
                "av_passing_rate": 1.0,
                "cyclist_passing_rate": 1.0,
                "av_arrived_safely": 2,
                "cyclist_arrived_safely": 1,
            },
        )
        exp_ok = {
            "approaching": {"overall": {"qualifying_instances": 2, "missed_instances": 1, "qualifying_decisions": 2, "missed_decisions": 1, "qualifying_episodes": 1, "missed_episodes": 1}},
            "approaching_or_inside": {"overall": {"qualifying_instances": 3, "missed_instances": 1, "qualifying_decisions": 2, "missed_decisions": 1, "qualifying_episodes": 1, "missed_episodes": 1}},
        }
        baseline = {
            "metadata": {"git_commit": "abc123", "seeds": [2000]},
            "legacy_eval_summary": {"per_episode": [trace.to_summary_dict()]},
            "parity_verification": {
                "summary": {"total_action_decisions_compared": 3},
                "per_seed": [{"seed": 2000, "actions": {"decisions_compared": 3}}],
            },
            "exposure_summary": {"overall": exp_ok},
        }
        ok = compare_against_phase1_baseline(
            baseline_payload=baseline,
            on_traces=[trace],
            exposure_nearest_overall=exp_ok,
        )
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["summary"]["current_total_decisions"], 3)

        bad_trace = EpisodeRolloutTrace(
            seed=2000,
            episode_id="ep_1_seed_2000",
            rl_steps=2,
            step_actions=[{"av_0": 1, "av_1": 0}, {"av_0": 2}],
            step_rewards=[{"av_0": 0.5, "av_1": 0.2}, {"av_0": 0.3}],
            episode_returns={"av_0": 0.9, "av_1": 0.2},
            mean_av_return=0.55,
            legacy_metrics=trace.legacy_metrics,
        )
        bad = compare_against_phase1_baseline(
            baseline_payload=baseline,
            on_traces=[bad_trace],
            exposure_nearest_overall=exp_ok,
        )
        self.assertFalse(bad["passed"])
        self.assertTrue(any("episode_returns" in m for m in bad["mismatches"]))


class TestEndToEndShadowM1AuditSynthetic(unittest.TestCase):
    def _run_synthetic(self, *, env_leaks_cyc_route: bool) -> tuple[dict[str, Any], list[int]]:
        topo = parse_net_topology_from_string(_synthetic_crossing_xml())
        extraction = extract_conflicts(
            topo,
            [("A_pre", "A_out")],
            [("B_pre", "B_out")],
            tls_phase_buckets=("g/G",),
        )
        env_cfg = {
            "sim": {"backend": "traci", "net_file": "dummy.net.xml", "sim_step_length": 0.1},
            "scenario": {"name": "synth_m1", "max_steps": 5},
            "observation": {
                "perception_range": 60.0,
                "max_cyclists": 6,
                "max_vehicles": 5,
                "include_turn_intent": True,
                "include_tls_features": True,
                "include_neighbor_heading_accel": True,
                "cyclist_vclass": "bicycle",
                "cyclist_los_occlusion": False,
                "ttc_horizon": 5.0,
            },
            "action": {"max_speed": 13.89},
        }
        base_obs_cfg = ObservationConfig.from_dict(env_cfg["observation"], max_speed=13.89)
        policy_obs_dims: list[int] = []

        # AV at (10, -5) heading north at 5 m/s -> reaches (10, 10) in 3.0 s.
        # Conflict-relevant cyclist on B_pre_0 at (-1.5, 10) heading east at 4 m/s -> TTC < 3 s!
        # Six nearer irrelevant cyclists sit on OTHER_0 at distances 2..7 m so nearest misses cyc_rel!
        frame_vehs_raw: dict[str, dict[str, Any]] = {
            "av_0": {
                "vclass": "passenger", "is_av": True, "front_xy": (10.0, -2.75), "x": 10.0, "y": -5.0,
                "speed": 5.0, "angle_deg": 0.0, "length": 4.5, "width": 1.8,
                "lane_id": "A_pre_0", "lane_pos": 30.0, "lane_length": 40.0,
                "route": ("A_pre", "A_out"), "route_index": 0,
            },
            "cyc_rel": {
                "vclass": "bicycle", "is_av": False, "front_xy": (-0.6, 10.0), "x": -1.5, "y": 10.0,
                "speed": 4.0, "angle_deg": 90.0, "length": 1.8, "width": 0.6,
                "lane_id": "B_pre_0", "lane_pos": 33.5, "lane_length": 40.0,
                "route": ("B_pre", "B_out"), "route_index": 0,
            },
        }
        for i in range(6):
            cx = 10.0 + (2.0 + i)
            frame_vehs_raw[f"cyc_irr_{i}"] = {
                "vclass": "bicycle", "is_av": False, "front_xy": (cx + 0.9, -5.0), "x": cx, "y": -5.0,
                "speed": 0.0, "angle_deg": 90.0, "length": 1.8, "width": 0.6,
                "lane_id": "OTHER_0", "lane_pos": 1.0, "lane_length": 20.0,
                "route": ("OTHER",), "route_index": 0,
            }

        class _Conn:
            def __init__(self) -> None:
                self.simulation = SimpleNamespace(
                    getTime=lambda: 1.0,
                    getDepartedIDList=lambda: (),
                    getArrivedIDList=lambda: (),
                    getCollisions=lambda: (),
                )
                self.vehicle = SimpleNamespace(
                    getIDList=lambda: tuple(frame_vehs_raw.keys()),
                    getVehicleClass=lambda vid: frame_vehs_raw[vid]["vclass"],
                    getPosition=lambda vid: frame_vehs_raw[vid]["front_xy"],
                    getSpeed=lambda vid: frame_vehs_raw[vid]["speed"],
                    getAngle=lambda vid: frame_vehs_raw[vid]["angle_deg"],
                    getLength=lambda vid: frame_vehs_raw[vid]["length"],
                    getWidth=lambda vid: frame_vehs_raw[vid]["width"],
                    getLaneID=lambda vid: frame_vehs_raw[vid]["lane_id"],
                    getLanePosition=lambda vid: frame_vehs_raw[vid]["lane_pos"],
                    getRoute=lambda vid: frame_vehs_raw[vid]["route"],
                    getRouteIndex=lambda vid: frame_vehs_raw[vid]["route_index"],
                    getDecel=lambda vid: 4.5,
                    getAccel=lambda vid: 2.5,
                    setSpeed=lambda vid, spd: None,
                )
                self.lane = SimpleNamespace(getLength=lambda lid: 40.0)
                self.trafficlight = SimpleNamespace(getRedYellowGreenState=lambda tid: "gG")

        class _Backend:
            def __init__(self) -> None:
                self._conn = _Conn()
                self.is_running = True

            @property
            def conn(self) -> Any:
                return self._conn

            def start(self, *args: Any, **kwargs: Any) -> Any:
                del args, kwargs
                self.is_running = True
                return self._conn

            def step(self, step: float = 0.0) -> None:
                del step

            def close(self) -> None:
                self.is_running = False

        class _FakeEnv:
            def __init__(self, _cfg: dict[str, Any]) -> None:
                self.obs_config = base_obs_cfg
                self.obs_builder = ObservationBuilder(base_obs_cfg)
                self.possible_agents = ["av_0"]
                self.agents = ["av_0"]
                self.control_mode = "rl"
                self.sim_step_length = 0.1
                self.enforce_red_light_stop = True
                self.smooth_red_light = False
                self.yield_decel = -3.5
                self._backend = _Backend()
                self._last_snapshot: SimSnapshot | None = None
                self._expected_cyclists = {k for k in frame_vehs_raw if k.startswith("cyc_")}
                self._speed_cmd_failures = 0

            def _make_snap(self) -> SimSnapshot:
                vehs = {
                    vid: VehicleState(
                        vid, v["x"], v["y"], v["speed"], v["angle_deg"],
                        vclass=v["vclass"], is_av=v["is_av"],
                        lane_id=v["lane_id"], lane_pos=0.0 if v["vclass"] == "bicycle" else v["lane_pos"],
                        lane_length=1.0 if v["vclass"] == "bicycle" else v["lane_length"],
                        length=v["length"], width=v["width"],
                        route=v["route"] if v["is_av"] else (),
                        route_index=0,
                    )
                    for vid, v in frame_vehs_raw.items()
                }
                return SimSnapshot(sim_time=1.0, vehicles=vehs)

            def reset(self, seed: int = 0) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
                del seed
                self.agents = ["av_0"]
                # Match AVCyclistParallelEnv.reset(): advance initial physics step so observer captures real_snap.
                self._backend.step()
                # Touch env._backend.conn to exercise TraCI route instrumentation.
                self._backend.conn.vehicle.getRoute("av_0")
                if env_leaks_cyc_route:
                    self._backend.conn.vehicle.getRoute("cyc_rel")
                self._last_snapshot = self._make_snap()
                return (
                    {"av_0": self.obs_builder.build_obs(self._last_snapshot, "av_0")},
                    {"av_0": {"active": True}},
                )

            def step(self, actions: dict[str, int]) -> tuple[Any, ...]:
                del actions
                self._backend.conn.vehicle.setSpeed("av_0", 5.0)
                self._backend.step()
                self._last_snapshot = self._make_snap()
                self.agents = []
                m = EpisodeMetrics(
                    total_collisions=0, cyclist_collisions=0,
                    av_passing_rate=1.0, cyclist_passing_rate=1.0,
                    av_arrived_safely=1, cyclist_arrived_safely=7,
                )
                return (
                    {"av_0": self.obs_builder.build_obs(self._last_snapshot, "av_0")},
                    {"av_0": 1.0},
                    {"av_0": True},
                    {"av_0": False},
                    {"av_0": {"active": True, "episode_metrics": m.to_dict()}},
                )

            def drain_remaining_cyclists(self) -> EpisodeMetrics:
                return EpisodeMetrics(
                    total_collisions=0, cyclist_collisions=0,
                    av_passing_rate=1.0, cyclist_passing_rate=1.0,
                    av_arrived_safely=1, cyclist_arrived_safely=7,
                )

            def close(self) -> None:
                self._backend.close()

        class _ConstPolicy:
            def reset(self, seed: int = 0) -> None:
                del seed

            def select_actions(self, obs: dict[str, np.ndarray], infos: Any) -> dict[str, int]:
                del infos
                policy_obs_dims.append(int(obs["av_0"].shape[0]))
                return {"av_0": 1}

        builder_n = _SyntheticShadowM1Builder(base_obs_cfg, cyclist_slot_order="nearest", tls_category="g")
        builder_r = _SyntheticShadowM1Builder(base_obs_cfg, cyclist_slot_order="relevance", tls_category="g")

        has_tls_field = hasattr(SimSnapshot, "tls_link_states")
        if not has_tls_field:
            class _FakeSnap(SimSnapshot):
                def __init__(self, *args: Any, tls_link_states: Any = None, **kwargs: Any) -> None:
                    super().__init__(*args, **kwargs)
                    self.tls_link_states = tls_link_states
            snap_cls: Any = _FakeSnap
        else:
            snap_cls = SimSnapshot

        with (
            patch("scripts.analysis.phase2_m1_audit._snapshot_supports_tls_link_states", return_value=True),
            patch("scripts.analysis.phase2_m1_audit.SimSnapshot", snap_cls),
        ):
            payload = run_phase2_m1_audit(
                env_config=env_cfg,
                seeds=[2000],
                env_config_path=None,
                baseline_json_path=None,
                verify_parity=True,
                probe_m1_collect_snapshot=False,
                topology=topo,
                extraction=extraction,
                row_context=object(),
                shadow_builder_nearest=builder_n,
                shadow_builder_relevance=builder_r,
                relevance_key_fn=_mock_relevance_key,
                ttc_config=TTCConfig(),
                env_factory=_FakeEnv,
                policy_factory=lambda _e, _s: _ConstPolicy(),
                verbose=False,
            )
        return payload, policy_obs_dims

    def test_shadow_metrics_parity_and_leak_detection(self) -> None:
        payload, policy_dims = self._run_synthetic(env_leaks_cyc_route=False)
        self.assertEqual(payload["audit_schema_version"], AUDIT_SCHEMA_VERSION)
        self.assertEqual(payload["interpretation_notice"], INTERPRETATION_NOTICE)
        self.assertTrue(all(d == 110 for d in policy_dims))
        self.assertTrue(payload["parity_verification"]["verified"])
        self.assertEqual(payload["parity_verification"]["summary"]["total_action_mismatches"], 0)

        # Nearest misses the farther conflict-relevant cyclist; relevance captures it.
        e_near = payload["shadow_m1_exposure_35m"]["nearest"]["approaching"]["overall"]
        e_rel = payload["shadow_m1_exposure_35m"]["relevance"]["approaching"]["overall"]
        self.assertEqual(e_near["missed_instances"], 1)
        self.assertEqual(e_near["qualifying_instances"], 1)
        self.assertEqual(e_rel["missed_instances"], 0)
        self.assertEqual(e_rel["qualifying_instances"], 1)

        # TTC < 3 s cyclist missed under nearest, captured under relevance.
        t_near = payload["shadow_m1_ttc_lt_3s"]["nearest"]
        t_rel = payload["shadow_m1_ttc_lt_3s"]["relevance"]
        self.assertEqual(t_near["qualifying_instances"], 1)
        self.assertEqual(t_near["missed_instances"], 1)
        self.assertEqual(t_rel["qualifying_instances"], 1)
        self.assertEqual(t_rel["missed_instances"], 0)

        # Feature validity reports exact counts.
        vn = payload["shadow_m1_feature_validity"]["nearest"]
        self.assertEqual(vn["ego_decisions"], 1)
        self.assertEqual(vn["query_failed_count"], 0)
        self.assertEqual(vn["no_light_count"], 0)
        self.assertEqual(vn["next_zone_valid_count"], 1)
        self.assertEqual(vn["populated_cyclist_slots"], 6)
        self.assertEqual(vn["interval_valid_0_count"], 6)

        # Leakage audit passes and JSON serializes strictly.
        self.assertTrue(payload["leakage_audit"]["passed"])
        self.assertEqual(payload["leakage_audit"]["traci_route_calls"]["overall"]["cyclist_total_route_calls"], 0)
        self.assertTrue(payload["leakage_audit"]["route_mutation_invariance"]["passed"])
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "p2.json"
            write_audit_json(payload, out_path)
            parsed = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["audit_schema_version"], AUDIT_SCHEMA_VERSION)

        # Leaky env MUST fail leakage_audit.
        leaky_payload, _ = self._run_synthetic(env_leaks_cyc_route=True)
        self.assertFalse(leaky_payload["leakage_audit"]["passed"])
        self.assertFalse(leaky_payload["leakage_audit"]["traci_route_calls"]["passed"])
        self.assertEqual(
            leaky_payload["leakage_audit"]["traci_route_calls"]["overall"]["cyclist_get_route_calls"], 1
        )


if __name__ == "__main__":
    unittest.main()
