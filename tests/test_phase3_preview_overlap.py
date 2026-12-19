"""Unit tests for Round 4 P1-B/P1-C: inside-zone status split and blocking window evidence."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from marl_decision.envs.actuator import SpeedCommand
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import SimSnapshot
from marl_decision.envs.preview import Window, Zone, _zone, assess
from marl_decision.utils.config import load_config
from tests.test_fix_occ_corridor_stationary_ttc import _make_ego, _make_other
from tests.test_row_features import _RouteTrapCyclist

CFG = Path(__file__).resolve().parents[1] / "configs/env/south_9a_m2.yaml"


def _cmd(speed: float, *, feasible: bool = True) -> SpeedCommand:
    return SpeedCommand(speed, speed, 14.0, 0.0, 14.0, 0.0 if feasible else 1.0)


def _dump_strict(obj: object) -> str:
    return json.dumps(obj, allow_nan=False)


class TestPhase3PreviewOverlap(unittest.TestCase):
    def setUp(self) -> None:
        self.env = AVCyclistParallelEnv(load_config(CFG), backend="libsumo")
        self.addCleanup(self.env.close)
        self.cfg = self.env.m2

    def test_inside_overlap_reports_exact_window_and_blocks(self) -> None:
        w = Window(2.0, 4.0, cyclist_id="bike_2", dist_entry_m=8.0, dist_exit_m=14.8, interval_valid=True)
        zone = Zone(0.0, 10.0, True, (w,))
        cand = assess(self.cfg, 0.1, (_cmd(2.0), _cmd(2.0)), zone)  # leave = 5.0
        self.assertEqual(cand.status, "inside_overlap")
        self.assertTrue(cand.blocked)
        self.assertEqual(cand.block_reason, "inside_overlap")
        self.assertAlmostEqual(cand.leave_s, 5.0, places=9)
        self.assertEqual(len(cand.blocking_windows), 1)
        bw = cand.blocking_windows[0]
        self.assertEqual(bw["cyclist_id"], "bike_2")
        self.assertEqual(bw["reason"], "inside_overlap")
        self.assertAlmostEqual(bw["start_s"], 2.0, places=9)
        self.assertAlmostEqual(bw["end_s"], 4.0, places=9)
        self.assertAlmostEqual(bw["leave_s"], 5.0, places=9)
        self.assertAlmostEqual(bw["clearance_s"], self.cfg.clearance_s, places=9)
        _dump_strict(asdict(cand))

    def test_inside_unknown_exit_blocks_with_evidence(self) -> None:
        w = Window(1.5, None, cyclist_id="bike_u", dist_entry_m=2.25, dist_exit_m=None, interval_valid=False)
        zone = Zone(0.0, 10.0, True, (w,))
        cand = assess(self.cfg, 0.1, (_cmd(2.0), _cmd(2.0)), zone)  # leave = 5.0
        self.assertEqual(cand.status, "inside_unknown_exit")
        self.assertTrue(cand.blocked)
        self.assertEqual(cand.block_reason, "inside_unknown_exit")
        self.assertAlmostEqual(cand.leave_s, 5.0, places=9)
        self.assertEqual(len(cand.blocking_windows), 1)
        self.assertEqual(cand.blocking_windows[0]["cyclist_id"], "bike_u")
        self.assertIsNone(cand.blocking_windows[0]["end_s"])
        self.assertEqual(cand.blocking_windows[0]["reason"], "inside_unknown_exit")
        _dump_strict(asdict(cand))

    def test_inside_beyond_preview_unblocked_when_clearing_before_window_and_stopped_still_blocks(self) -> None:
        # leave = 5.093 s > preview_s (5.0), but 5.093 + 0.5 = 5.593 <= 9.536
        w = Window(9.536, 10.5, cyclist_id="bike_6", dist_entry_m=55.505, dist_exit_m=60.0, interval_valid=True)
        exit_m = 5.093 * 2.0  # constant 2.0 m/s -> leave = 5.093 s
        zone = Zone(0.0, exit_m, True, (w,))
        moving = assess(self.cfg, 0.1, (_cmd(2.0), _cmd(2.0)), zone)
        self.assertEqual(moving.status, "inside_beyond_preview")
        self.assertFalse(moving.blocked)
        self.assertIsNone(moving.block_reason)
        self.assertAlmostEqual(moving.leave_s, 5.093, places=6)
        self.assertEqual(len(moving.blocking_windows), 1)
        self.assertEqual(moving.blocking_windows[0]["cyclist_id"], "bike_6")
        self.assertEqual(moving.blocking_windows[0]["reason"], "inside_clear_beyond_preview")
        _dump_strict(asdict(moving))

        # Stopped AV (leave = inf) must stay blocked with JSON-safe leave_s=None
        stopped = assess(self.cfg, 0.1, (_cmd(0.0), _cmd(0.0)), zone)
        self.assertEqual(stopped.status, "inside_overlap")
        self.assertTrue(stopped.blocked)
        self.assertEqual(stopped.block_reason, "inside_overlap")
        self.assertIsNone(stopped.leave_s)
        self.assertIsNone(stopped.blocking_windows[0]["leave_s"])
        _dump_strict(asdict(stopped))

    def test_inside_clear_when_within_preview_and_no_overlap(self) -> None:
        w = Window(9.0, 11.0, cyclist_id="bike_far", dist_entry_m=45.0, dist_exit_m=55.0, interval_valid=True)
        zone = Zone(0.0, 6.0, True, (w,))
        cand = assess(self.cfg, 0.1, (_cmd(2.0), _cmd(2.0)), zone)  # leave = 3.0 <= 5.0
        self.assertEqual(cand.status, "inside_clear")
        self.assertFalse(cand.blocked)
        self.assertIsNone(cand.block_reason)
        self.assertAlmostEqual(cand.leave_s, 3.0, places=9)
        self.assertEqual(cand.blocking_windows, ())
        _dump_strict(asdict(cand))

    def test_seed2001_av3_step112_repro_identifies_bike6_not_bike8_and_uses_no_routes(self) -> None:
        from dataclasses import replace as dc_replace
        ego = _make_ego(speed=2.0, is_in_junction=True)
        b6_raw = dc_replace(_make_other(x=0.0, y=59.06, speed=5.643, is_in_junction=False),
                            veh_id="bike_6", is_av=False, vclass="bicycle", length=1.8)
        b8_raw = dc_replace(_make_other(x=4.0, y=8.0, speed=0.0, is_in_junction=False),
                            veh_id="bike_8", is_av=False, vclass="bicycle", length=1.8)
        bikes = [_RouteTrapCyclist(b6_raw), _RouteTrapCyclist(b8_raw)]
        snap = SimSnapshot(0.0, {ego.veh_id: ego, "bike_6": bikes[0], "bike_8": bikes[1]})

        def _fake_eval(_ctx, _ego, bike, _tls, horizon_s):
            if bike.veh_id == "bike_6":
                # (55.505 / 5.643) - 0.3 = 9.536 s
                return SimpleNamespace(
                    conflict_relevant=True,
                    priority_valid=True,
                    has_priority=True,
                    inside_zone=False,
                    interval_valid=True,
                    min_dist_entry_m=55.505,
                    max_dist_exit_m=60.505,
                )
            # Stopped bike_8 is non-relevant (must not appear in zone windows)
            return SimpleNamespace(
                conflict_relevant=False,
                priority_valid=True,
                has_priority=False,
                inside_zone=False,
                interval_valid=False,
                min_dist_entry_m=0.0,
                max_dist_exit_m=0.0,
            )

        leave_dist = 5.093 * 2.0 - ego.length  # _zone adds ego.length -> exit_m = 10.186 -> leave = 5.093
        with (
            patch("marl_decision.envs.preview._find_ego_next_site", return_value=("j", 0.0, leave_dist, True)),
            patch("marl_decision.envs.preview._evaluate_cyclist_row", side_effect=_fake_eval),
        ):
            zone = _zone(self.env, snap, ego, self.cfg, bikes)

        self.assertIsNotNone(zone)
        self.assertEqual([w.cyclist_id for w in zone.windows], ["bike_6"])
        self.assertAlmostEqual(zone.windows[0].start, 9.536, places=2)
        cand = assess(self.cfg, 0.1, (_cmd(2.0), _cmd(2.0)), zone)
        self.assertEqual(cand.status, "inside_beyond_preview")
        self.assertFalse(cand.blocked)
        self.assertEqual([bw["cyclist_id"] for bw in cand.blocking_windows], ["bike_6"])
        self.assertNotIn("bike_8", [bw["cyclist_id"] for bw in cand.blocking_windows])
        _dump_strict(asdict(cand))

    def test_outside_and_guard_block_reasons_are_json_safe(self) -> None:
        w = Window(0.2, 2.0, cyclist_id="bike_1", dist_entry_m=1.0, dist_exit_m=9.0, interval_valid=True)
        # entry within hold (0.15 s <= 0.2 s)
        c_hold = assess(self.cfg, 0.1, (_cmd(5.0), _cmd(5.0)), Zone(0.75, 5.0, False, (w,)))
        self.assertTrue(c_hold.blocked)
        self.assertEqual(c_hold.block_reason, "entry_within_hold")
        self.assertEqual(c_hold.blocking_windows[0]["cyclist_id"], "bike_1")
        _dump_strict(asdict(c_hold))

        # lateral / infeasible
        self.assertEqual(assess(self.cfg, 0.1, (_cmd(5.0),), None, lateral_ok=False).block_reason, "lateral")
        self.assertEqual(assess(self.cfg, 0.1, (_cmd(5.0, feasible=False),), None).block_reason, "infeasible")


if __name__ == "__main__":
    unittest.main()
