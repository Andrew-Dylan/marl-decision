"""Unit tests for Step 3 (_yield_brake guard) and Step 4 (target-lane cyclist following)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from marl_decision.envs.actuator import SpeedCommand
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import SimSnapshot
from marl_decision.envs.preview import (
    _project_ego_to_lane,
    _yield_brake,
    cyclist_leaders,
    following_margin,
    lane_sweep_clear,
    planned_links,
    preview_actions,
)
from marl_decision.utils.config import load_config
from tests.test_fix_occ_corridor_stationary_ttc import _make_ego, _make_other
from tests.test_row_features import _RouteTrapCyclist

CFG = Path(__file__).resolve().parents[1] / "configs/env/south_9a_m2.yaml"


def _cmd(speed: float) -> SpeedCommand:
    return SpeedCommand(speed, speed, 14.0, 0.0, 14.0, 0.0)


class TestPhase3YieldBrakeGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.env = AVCyclistParallelEnv(load_config(CFG), backend="libsumo")
        self.addCleanup(self.env.close)
        self.env.motorized_row_guard = False
        self.cfg = self.env.m2

    def test_yield_brake_matches_south_when_alpha_is_one(self) -> None:
        self.assertEqual(self.env.actuator.smooth_yield_alpha, 1.0)
        self.assertEqual(self.env.actuator.yield_decel, -3.5)
        self.assertAlmostEqual(_yield_brake(self.env.actuator), 3.5, places=12)

    def test_yield_brake_and_m2_reject_alpha_not_one(self) -> None:
        ego = replace(
            _make_ego(speed=10.0),
            road_id="929173018#6",
            lane_id="929173018#6_0",
            lane_index=0,
            lane_length=197.66,
            lane_pos=50.0,
            route=("929173018#6", "929173018#7"),
        )
        legal = np.zeros(len(self.env.action_names), dtype=bool)
        legal[self.env.action_names.index("keep")] = True
        snap = SimSnapshot(0.0, {ego.veh_id: ego})

        for bad_alpha in (0.5, 0.1):
            bad_kernel = replace(self.env.actuator, smooth_yield_alpha=bad_alpha)
            with self.assertRaises(ValueError):
                _yield_brake(bad_kernel)
            with self.assertRaises(ValueError):
                following_margin(self.cfg, bad_kernel, (_cmd(10.0), _cmd(10.0)), 10.0, 5.0)
            old_alpha = self.env.smooth_yield_alpha
            try:
                self.env.smooth_yield_alpha = bad_alpha
                with self.assertRaises(ValueError):
                    preview_actions(self.env, snap, ego.veh_id, legal)
            finally:
                self.env.smooth_yield_alpha = old_alpha


class TestPhase3TargetLaneFollowing(unittest.TestCase):
    def setUp(self) -> None:
        self.env = AVCyclistParallelEnv(load_config(CFG), backend="libsumo")
        self.addCleanup(self.env.close)
        self.env.motorized_row_guard = False
        self.topo = self.env._row_context.topology
        self.cfg = self.env.m2

    def _stub_continuation(self, mapping: dict[str, bool]) -> None:
        self.env._get_best_lane_continuation_map = lambda aid, ego, snap: dict(mapping)

    def _legal_all(self) -> np.ndarray:
        return np.ones(len(self.env.action_names), dtype=bool)

    def test_counterexample_12_vs_6_at_19m_blocks_lane_change_not_current_lane(self) -> None:
        """Exact counterexample: AV 12 m/s (L=5.0), bike 6 m/s (L=1.8), c2c=19 m -> -4.13 m.

        Formula with South defaults (dt=0.1 s, action_repeat=2, reaction_s=0.1 s,
        yield_decel=-3.5 m/s^2, smooth_yield_alpha=1.0, cyclist_brake_mps2=3.5 m/s^2,
        following_gap_m=1.0 m):
          bumper_gap_0 = 19.0 - (5.0 + 1.8) / 2 = 15.60 m
          worst_gap = -3.13 m at t=3.7 s
          margin = worst_gap - 1.0 = -4.13 m.
        """
        lane0 = self.topo.lanes["929173018#6_0"]
        lane1 = self.topo.lanes["929173018#6_1"]
        av_len, bike_len = 5.0, 1.8
        av_center_y, bike_center_y = 50.0, 69.0  # center-to-center = 19.0 m
        av_front = av_center_y + av_len / 2.0
        bike_front = bike_center_y + bike_len / 2.0
        bumper_gap = (bike_center_y - av_center_y) - (av_len + bike_len) / 2.0
        self.assertAlmostEqual(bumper_gap, 15.60, places=9)

        expected_margin = following_margin(
            self.cfg, self.env.actuator, (_cmd(12.0), _cmd(12.0)), bumper_gap, 6.0
        )
        self.assertAlmostEqual(expected_margin, -4.13, places=6)

        for action, ego_lane, target_lane in (
            ("lane_left", lane0, lane1),
            ("lane_right", lane1, lane0),
        ):
            ego = replace(
                _make_ego(speed=12.0),
                x=0.0,
                y=av_center_y,
                length=av_len,
                road_id=ego_lane.edge_id,
                lane_id=ego_lane.lane_id,
                lane_index=ego_lane.index,
                lane_length=ego_lane.length,
                lane_pos=av_front,
                route=(ego_lane.edge_id, "929173018#7"),
            )
            bike = replace(
                _make_other(x=3.2 if action == "lane_left" else -3.2, y=bike_center_y, speed=6.0, angle_deg=0.0),
                is_av=False,
                vclass="bicycle",
                length=bike_len,
                road_id=target_lane.edge_id,
                lane_id=target_lane.lane_id,
                lane_index=target_lane.index,
                lane_length=target_lane.length,
                lane_pos=bike_front,
            )
            trapped = _RouteTrapCyclist(bike)
            self.assertTrue(
                lane_sweep_clear(ego, [trapped], target_lane.lane_id,
                                 self.env.LANE_CHANGE_DURATION_S, self.cfg.lane_gap_m),
                "lane_sweep_clear misses the rear-end hazard in this counterexample",
            )
            self._stub_continuation({ego_lane.lane_id: True, target_lane.lane_id: True})
            snap = SimSnapshot(0.0, {ego.veh_id: ego, bike.veh_id: trapped})
            cands = preview_actions(self.env, snap, ego.veh_id, self._legal_all())

            lc_cand = cands[self.env.action_names.index(action)]
            self.assertIsNotNone(lc_cand)
            self.assertTrue(lc_cand.blocked)
            self.assertEqual(lc_cand.status, "following")
            self.assertAlmostEqual(lc_cand.following_margin_m, -4.13, places=6)

            for stay_action in ("keep", "accel", "strong_accel", "decel", "yield_stop", "mild_accel", "mild_decel"):
                stay_cand = cands[self.env.action_names.index(stay_action)]
                self.assertIsNotNone(stay_cand)
                self.assertIsNone(stay_cand.following_margin_m, f"{stay_action} leaked adjacent cyclist")
                self.assertFalse(stay_cand.blocked, f"{stay_action} falsely blocked by adjacent cyclist")

    def test_downstream_connected_target_lane_cyclist_blocks_lane_change(self) -> None:
        lane0 = self.topo.lanes["93656334#4_0"]
        lane1 = self.topo.lanes["93656334#4_1"]
        ego = replace(
            _make_ego(speed=12.0),
            x=0.0,
            y=22.0,
            length=5.0,
            road_id=lane0.edge_id,
            lane_id=lane0.lane_id,
            lane_index=lane0.index,
            lane_length=lane0.length,
            lane_pos=22.0,  # 22 + 12*2 = 46.0 < 46.87 so lane_sweep_clear passes
            route=("93656334#4", "93656334#5", "93656334#6"),
        )
        # Verify planned_links on the projected target ego follows target lane 1's continuation.
        target_ego = _project_ego_to_lane(self.topo, ego, lane1.lane_id)
        self.assertIsNotNone(target_ego)
        offsets: dict[str, float] = {}
        planned_links(self.topo, target_ego, self.env.obs_config.perception_range, lane_offsets=offsets)
        self.assertIn(":2164489622_0_1", offsets)
        self.assertIn("93656334#5_1", offsets)
        self.assertNotIn("93656334#5_0", offsets)
        expected_offset = (lane1.length - 22.0) + self.topo.lane_lengths[":2164489622_0_1"]
        self.assertAlmostEqual(offsets["93656334#5_1"], expected_offset, places=9)

        # Stopped cyclist on downstream target-connected lane 93656334#5_1.
        bike = replace(
            _make_other(x=3.2, y=49.0, speed=0.0, angle_deg=0.0),
            is_av=False,
            vclass="bicycle",
            length=1.8,
            road_id="93656334#5",
            lane_id="93656334#5_1",
            lane_index=1,
            lane_length=self.topo.lanes["93656334#5_1"].length,
            lane_pos=1.0,
        )
        trapped = _RouteTrapCyclist(bike)
        self._stub_continuation({lane0.lane_id: True, lane1.lane_id: True})
        snap = SimSnapshot(0.0, {ego.veh_id: ego, bike.veh_id: trapped})
        cands = preview_actions(self.env, snap, ego.veh_id, self._legal_all())

        # Current lane has no cyclist leader, so keep stays clear.
        keep_cand = cands[self.env.action_names.index("keep")]
        self.assertIsNone(keep_cand.following_margin_m)
        self.assertFalse(keep_cand.blocked)

        # Target lane continuation reaches 93656334#5_1 and blocks lane_left.
        gap = expected_offset + 1.0 - 1.8
        expected_margin = following_margin(
            self.cfg, self.env.actuator, (_cmd(12.0), _cmd(12.0)), gap, 0.0
        )
        self.assertLess(expected_margin, 0.0)
        lc_cand = cands[self.env.action_names.index("lane_left")]
        self.assertTrue(lc_cand.blocked)
        self.assertEqual(lc_cand.status, "following")
        self.assertAlmostEqual(lc_cand.following_margin_m, expected_margin, places=6)

    def test_current_lane_cyclist_still_blocks_lane_change_and_takes_min_margin(self) -> None:
        lane0 = self.topo.lanes["929173018#6_0"]
        lane1 = self.topo.lanes["929173018#6_1"]
        ego = replace(
            _make_ego(speed=12.0),
            x=0.0,
            y=50.0,
            length=5.0,
            road_id=lane0.edge_id,
            lane_id=lane0.lane_id,
            lane_index=0,
            lane_length=lane0.length,
            lane_pos=52.5,
            route=(lane0.edge_id, "929173018#7"),
        )
        cur_bike = replace(
            _make_other(x=0.0, y=70.0, speed=5.0, angle_deg=0.0),  # s=20, finish=6.0 > 5.4 (sweep clear)
            veh_id="bike_cur",
            is_av=False,
            vclass="bicycle",
            length=1.8,
            road_id=lane0.edge_id,
            lane_id=lane0.lane_id,
            lane_index=0,
            lane_length=lane0.length,
            lane_pos=70.9,
        )
        tgt_bike = replace(
            _make_other(x=3.2, y=69.0, speed=6.0, angle_deg=0.0),  # target lane margin = -4.13 m
            veh_id="bike_tgt",
            is_av=False,
            vclass="bicycle",
            length=1.8,
            road_id=lane1.edge_id,
            lane_id=lane1.lane_id,
            lane_index=1,
            lane_length=lane1.length,
            lane_pos=69.9,
        )
        self._stub_continuation({lane0.lane_id: True, lane1.lane_id: True})
        self.assertTrue(
            lane_sweep_clear(ego, [_RouteTrapCyclist(cur_bike), _RouteTrapCyclist(tgt_bike)],
                             lane1.lane_id, self.env.LANE_CHANGE_DURATION_S, self.cfg.lane_gap_m)
        )

        # Current-lane cyclist alone still blocks lane_left with status="following".
        snap_cur = SimSnapshot(0.0, {ego.veh_id: ego, cur_bike.veh_id: _RouteTrapCyclist(cur_bike)})
        cands_cur = preview_actions(self.env, snap_cur, ego.veh_id, self._legal_all())
        cur_gap = 70.9 - 52.5 - 1.8
        cur_margin = following_margin(
            self.cfg, self.env.actuator, (_cmd(12.0), _cmd(12.0)), cur_gap, 5.0
        )
        self.assertLess(cur_margin, -4.13)
        lc_cur = cands_cur[self.env.action_names.index("lane_left")]
        self.assertTrue(lc_cur.blocked)
        self.assertEqual(lc_cur.status, "following")
        self.assertAlmostEqual(lc_cur.following_margin_m, cur_margin, places=6)

        # With both current and target cyclists, min margin across both wins.
        snap_both = SimSnapshot(
            0.0,
            {
                ego.veh_id: ego,
                cur_bike.veh_id: _RouteTrapCyclist(cur_bike),
                tgt_bike.veh_id: _RouteTrapCyclist(tgt_bike),
            },
        )
        cands_both = preview_actions(self.env, snap_both, ego.veh_id, self._legal_all())
        lc_both = cands_both[self.env.action_names.index("lane_left")]
        self.assertTrue(lc_both.blocked)
        self.assertEqual(lc_both.status, "following")
        self.assertAlmostEqual(lc_both.following_margin_m, cur_margin, places=6)

        # Conversely, keep sees only the current-lane cyclist (still cur_margin).
        keep_both = cands_both[self.env.action_names.index("keep")]
        self.assertAlmostEqual(keep_both.following_margin_m, cur_margin, places=6)

        # With a far current-lane cyclist and the -4.13 m target cyclist, target margin wins.
        far_cur = replace(cur_bike, y=95.0, lane_pos=95.9, speed=10.0)
        snap_tgt_worse = SimSnapshot(
            0.0,
            {
                ego.veh_id: ego,
                far_cur.veh_id: _RouteTrapCyclist(far_cur),
                tgt_bike.veh_id: _RouteTrapCyclist(tgt_bike),
            },
        )
        cands_tgt_worse = preview_actions(self.env, snap_tgt_worse, ego.veh_id, self._legal_all())
        self.assertGreater(cands_tgt_worse[self.env.action_names.index("keep")].following_margin_m, 0.0)
        lc_tgt_worse = cands_tgt_worse[self.env.action_names.index("lane_left")]
        self.assertTrue(lc_tgt_worse.blocked)
        self.assertEqual(lc_tgt_worse.status, "following")
        self.assertAlmostEqual(lc_tgt_worse.following_margin_m, -4.13, places=6)

    def test_lane_sweep_still_blocks_faster_rear_vehicle_and_keeps_lateral_status(self) -> None:
        lane0 = self.topo.lanes["929173018#6_0"]
        lane1 = self.topo.lanes["929173018#6_1"]
        ego = replace(
            _make_ego(speed=5.0),
            x=0.0,
            y=50.0,
            length=5.0,
            road_id=lane0.edge_id,
            lane_id=lane0.lane_id,
            lane_index=0,
            lane_length=lane0.length,
            lane_pos=52.5,
            route=(lane0.edge_id, "929173018#7"),
        )
        rear = replace(
            _make_other(x=3.2, y=40.0, speed=18.0, angle_deg=0.0),
            veh_id="rear_car",
            road_id=lane1.edge_id,
            lane_id=lane1.lane_id,
            lane_index=1,
            lane_length=lane1.length,
            lane_pos=42.5,
        )
        ahead_bike = replace(
            _make_other(x=3.2, y=60.0, speed=2.0, angle_deg=0.0),
            veh_id="bike_ahead",
            is_av=False,
            vclass="bicycle",
            length=1.8,
            road_id=lane1.edge_id,
            lane_id=lane1.lane_id,
            lane_index=1,
            lane_length=lane1.length,
            lane_pos=60.9,
        )
        self._stub_continuation({lane0.lane_id: True, lane1.lane_id: True})
        snap = SimSnapshot(
            0.0,
            {ego.veh_id: ego, rear.veh_id: rear, ahead_bike.veh_id: _RouteTrapCyclist(ahead_bike)},
        )
        cands = preview_actions(self.env, snap, ego.veh_id, self._legal_all())
        lc = cands[self.env.action_names.index("lane_left")]
        self.assertTrue(lc.blocked)
        self.assertEqual(lc.status, "lateral")
        self.assertIsNotNone(lc.following_margin_m)
        self.assertGreater(lc.following_margin_m, 0.0)

    def test_project_ego_to_lane_handles_end_of_lane_junction_and_missing_lane(self) -> None:
        lane0 = self.topo.lanes["93656334#4_0"]
        lane1 = self.topo.lanes["93656334#4_1"]
        past_end = replace(
            _make_ego(speed=5.0),
            road_id=lane0.edge_id,
            lane_id=lane0.lane_id,
            lane_index=0,
            lane_length=lane0.length,
            lane_pos=lane0.length + 3.0,
            route=("93656334#4", "93656334#5"),
        )
        proj = _project_ego_to_lane(self.topo, past_end, lane1.lane_id)
        self.assertIsNotNone(proj)
        self.assertEqual(proj.lane_id, lane1.lane_id)
        self.assertEqual(proj.lane_index, lane1.index)
        self.assertEqual(proj.lane_length, lane1.length)
        self.assertEqual(proj.lane_pos, lane1.length)
        self.assertGreaterEqual(proj.lane_length - proj.lane_pos, 0.0)

        # Downstream leader is still found with zero remaining distance (never negative).
        bike = replace(
            _make_other(speed=0.0),
            is_av=False,
            vclass="bicycle",
            length=1.8,
            lane_id=":2164489622_0_1",
            lane_pos=0.1,
        )
        leaders = cyclist_leaders(
            self.topo, proj, [_RouteTrapCyclist(bike)], self.env.obs_config.perception_range
        )
        self.assertEqual(len(leaders), 1)
        self.assertAlmostEqual(leaders[0][0], 0.1 - 1.8, places=9)

        # In-junction ego cannot project laterally.
        in_junc = replace(past_end, is_in_junction=True)
        self.assertIsNone(_project_ego_to_lane(self.topo, in_junc, lane1.lane_id))

        # Missing target lane falls back safely without raising.
        fallback = _project_ego_to_lane(self.topo, replace(past_end, lane_pos=10.0), "missing_lane_1")
        self.assertIsNotNone(fallback)
        self.assertEqual(fallback.lane_id, "missing_lane_1")


if __name__ == "__main__":
    unittest.main()
