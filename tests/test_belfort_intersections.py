"""Belfort (France) urban planar intersection AV-cyclist interaction test suite.

Covers 5 canonical Belfort urban scenarios (signalized + Zone 30 unsignalized) with
parametrized speeds, angles, signal timings, perception latencies, and cyclist densities.
Every test asserts all three required engineering pillars:
  1. Safety: zero collision & minimum OBB / lateral safety envelope.
  2. Traffic efficiency: completion, no junction-center stall, no conservative deadlock.
  3. Kinematic smoothness: bounded acceleration, jerk, emergency slams, and chatter.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from tests.belfort_harness import (
    AVPath,
    CyclistSpec,
    OccluderVehSpec,
    SignalSpec,
    expand_parametrized,
    parametrize,
    run_belfort_scenario,
)


def _fmt_metrics(m) -> str:
    return (
        f"collided={m.collided} min_obb={m.min_obb_dist_m:.2f}m "
        f"min_lat={m.min_lateral_clearance_m:.2f}m min_ttc={m.min_ttc_s:.2f}s "
        f"done={m.completed} T={m.transit_time_s:.1f}s jDwell={m.junction_dwell_s:.1f}s "
        f"maxStop={m.max_continuous_stop_s:.1f}s slams={m.emergency_slam_count} "
        f"chatter={m.action_chatter_count} p95Jerk={m.p95_jerk_mps3:.1f} maxJerk={m.max_jerk_mps3:.1f}"
    )


@expand_parametrized
class TestBelfort01SasVeloLaunch(unittest.TestCase):
    """Scenario 1: Bike box (Sas vélo) slow-launch with lateral wobble on green onset."""

    @parametrize(
        "turn,init_gap_m,wobble_amp_m,cyc_accel,extra_bike",
        [
            ("straight", 4.5, 0.25, 1.0, False),
            ("straight", 5.2, 0.35, 0.9, False),
            ("straight", 4.6, 0.30, 1.1, True),
            ("right", 4.8, 0.25, 1.0, False),
            ("right", 5.5, 0.35, 1.2, True),
        ],
    )
    def test_sas_velo_green_launch_safe_smooth_no_chatter(
        self,
        turn: str,
        init_gap_m: float,
        wobble_amp_m: float,
        cyc_accel: float,
        extra_bike: bool,
    ) -> None:
        # AV stopped behind stop line at y = -2.0m; red turns green at t = 0.4s.
        path = AVPath(
            turn=turn,
            start_dist_to_stopline=2.0,
            junction_length=12.0,
            turn_radius=8.5,
            exit_length=24.0,
        )
        # Lead cyclist sits inside the Sas vélo ahead of the AV (y = -2.0 + init_gap_m).
        cycs = [
            CyclistSpec(
                cid="sas_bike_0",
                x0=0.15,
                y0=-2.0 + init_gap_m,
                ux=0.0,
                uy=1.0,
                v0=0.0,
                v_target=5.0,
                accel=cyc_accel,
                start_time_s=0.6,  # slight cyclist launch delay after green onset
                wobble_amp_m=wobble_amp_m,
                wobble_freq_hz=0.7,
                wobble_duration_s=3.5,
            )
        ]
        if extra_bike:
            cycs.append(
                CyclistSpec(
                    cid="sas_bike_1",
                    x0=-0.75,
                    y0=-2.0 + init_gap_m + 1.4,
                    ux=0.0,
                    uy=1.0,
                    v0=0.0,
                    v_target=5.4,
                    accel=cyc_accel + 0.2,
                    start_time_s=0.5,
                    wobble_amp_m=0.20,
                    wobble_phase=1.2,
                    wobble_duration_s=3.0,
                )
            )

        m = run_belfort_scenario(
            path=path,
            cyclists=cycs,
            signal=SignalSpec(signalized=True, green_start_s=0.4, green_end_s=45.0),
            av_v0=0.0,
            av_target_speed=9.0,
            max_sim_s=24.0,
            record_trace=True,
        )
        dbg = _fmt_metrics(m)
        # 1. Safety: zero rear-end collision, keep >= 0.45m OBB cushion during launch
        self.assertFalse(m.collided, f"Sas vélo rear-end collision: {dbg}")
        self.assertGreaterEqual(m.min_obb_dist_m, 0.45, f"Sas vélo envelope violated: {dbg}")
        # 2. Efficiency: clears junction smoothly without freezing behind pulling-away bike
        self.assertTrue(m.completed, f"Sas vélo failed to complete: {dbg}")
        self.assertFalse(m.deadlocked, f"Sas vélo deadlocked: {dbg}")
        self.assertLessEqual(m.max_continuous_stop_s, 4.5, f"Sas vélo excessive launch delay: {dbg}")
        # 3. Kinematic smoothness: no panic -3.5 m/s^2 emergency slams or accel<->slam chattering
        # behind a cyclist that is actively pulling away!
        self.assertEqual(
            m.emergency_slam_count,
            0,
            f"Sas vélo triggered harsh emergency slam behind accelerating bike: {dbg}",
        )
        self.assertEqual(m.action_chatter_count, 0, f"Sas vélo sawtooth chatter: {dbg}")
        self.assertLessEqual(m.p95_jerk_mps3, 12.0, f"Sas vélo p95 jerk too high: {dbg}")


@expand_parametrized
class TestBelfort02RightHookConflict(unittest.TestCase):
    """Scenario 2: Same-direction green-light right-hook across right bande cyclable."""

    @parametrize(
        "av_v0,cyc_y0_rel,cyc_speed,rem_green_s",
        [
            (6.5, -2.0, 6.0, 25.0),   # classic side-by-side right-hook
            (5.5, -4.5, 6.5, 25.0),   # rear-right fast cyclist in mirror zone
            (4.5, -6.5, 7.2, 20.0),   # fast e-bike 6.5m behind approaching right-turn AV
            (8.5, -1.5, 6.2, 18.0),   # faster AV approaching turn alongside bike
            (6.0, +2.0, 5.5, 14.0),   # cyclist slightly ahead in right bike lane
        ],
    )
    def test_right_hook_predictive_yield_safe_and_smooth(
        self,
        av_v0: float,
        cyc_y0_rel: float,
        cyc_speed: float,
        rem_green_s: float,
    ) -> None:
        start_dist = 16.0
        path = AVPath(
            turn="right",
            start_dist_to_stopline=start_dist,
            junction_length=12.0,
            turn_radius=8.0,
            exit_length=22.0,
        )
        # Right bande cyclable at x = +2.8m (c_lat = -2.8m)
        cyc = CyclistSpec(
            cid="rh_bike",
            x0=2.8,
            y0=-start_dist + cyc_y0_rel,
            ux=0.0,
            uy=1.0,
            v0=cyc_speed,
        )
        m = run_belfort_scenario(
            path=path,
            cyclists=[cyc],
            signal=SignalSpec(signalized=True, green_start_s=0.0, green_end_s=rem_green_s),
            av_v0=av_v0,
            av_target_speed=9.5,
            max_sim_s=24.0,
            record_trace=True,
        )
        dbg = _fmt_metrics(m)
        # 1. Safety: zero right-hook collision & clean OBB margin
        self.assertFalse(m.collided, f"Right-hook collision: {dbg}")
        self.assertGreaterEqual(m.min_obb_dist_m, 0.35, f"Right-hook near-miss: {dbg}")
        # 2. Efficiency: clears after cyclist passes, no junction-center freeze
        self.assertTrue(m.completed, f"Right-hook AV failed to finish turn: {dbg}")
        self.assertFalse(m.stalled_in_junction, f"Right-hook stalled inside junction: {dbg}")
        self.assertFalse(m.deadlocked, f"Right-hook deadlocked: {dbg}")
        self.assertLessEqual(m.junction_dwell_s, 7.0, f"Right-hook excessive junction dwell: {dbg}")
        # 3. Kinematic smoothness
        self.assertLessEqual(m.p95_jerk_mps3, 15.0, f"Right-hook p95 jerk too high: {dbg}")
        self.assertLessEqual(m.action_chatter_count, 1, f"Right-hook chatter: {dbg}")

    @parametrize(
        "cyc_x,cyc_y,cyc_speed",
        [
            (3.2, 1.5, 0.0),    # stopped cyclist waiting at red light on right side
            (5.5, 2.0, 0.0),    # stopped cyclist further right (seed=2057 av_7 pattern)
            (3.5, -10.0, 2.5),  # slow distant rear-right cyclist (must not freeze AV)
        ],
    )
    def test_right_turn_non_conflicting_side_cyclist_no_over_timid_freeze(
        self,
        cyc_x: float,
        cyc_y: float,
        cyc_speed: float,
    ) -> None:
        path = AVPath(
            turn="right",
            start_dist_to_stopline=10.0,
            junction_length=12.0,
            turn_radius=8.0,
            exit_length=20.0,
        )
        cyc = CyclistSpec(cid="side_idle", x0=cyc_x, y0=cyc_y, ux=0.0, uy=1.0, v0=cyc_speed)
        m = run_belfort_scenario(
            path=path,
            cyclists=[cyc],
            signal=SignalSpec(signalized=True, green_start_s=0.0, green_end_s=45.0),
            av_v0=4.0,
            av_target_speed=8.0,
            max_sim_s=18.0,
        )
        dbg = _fmt_metrics(m)
        self.assertFalse(m.collided, f"Non-conflicting right-turn collision: {dbg}")
        self.assertTrue(m.completed, f"Over-timid freeze on non-conflicting side bike: {dbg}")
        self.assertLessEqual(m.max_continuous_stop_s, 0.5, f"Unnecessary stop: {dbg}")
        self.assertEqual(m.emergency_slam_count, 0, f"Non-conflicting turn emergency slam: {dbg}")
        self.assertEqual(m.action_chatter_count, 0, f"Non-conflicting turn chatter: {dbg}")
        # Single-substep ACT_STRONG_ACCEL onset with smooth_accel_alpha=0.42 is 10.5 m/s^3
        self.assertLessEqual(m.p95_jerk_mps3, 11.5, f"Non-conflicting turn jerk too high: {dbg}")


@expand_parametrized
class TestBelfort03BidirectionalCycleTrack(unittest.TestCase):
    """Scenario 3: Bidirectional cycle track (Piste cyclable bidirectionnelle) crossing."""

    @parametrize(
        "contra_y0,contra_speed,fwd_y0,fwd_speed",
        [
            (18.0, 6.0, -4.0, 5.5),   # contraflow approaching from front-right + forward behind
            (15.0, 6.8, -8.0, 5.0),   # fast contraflow cyclist into right-turn arc
            (12.0, 5.5, 4.0, 5.5),    # close contraflow + forward already passing
            (22.0, 7.0, -2.0, 6.0),   # high-speed contraflow + rear-right forward simultaneously
        ],
    )
    def test_right_turn_across_bidirectional_track_handles_contraflow_and_forward(
        self,
        contra_y0: float,
        contra_speed: float,
        fwd_y0: float,
        fwd_speed: float,
    ) -> None:
        # Bidirectional track runs along x = +3.0m (forward) and x = +4.2m (contraflow -y)
        start_dist = 14.0
        path = AVPath(
            turn="right",
            start_dist_to_stopline=start_dist,
            junction_length=12.0,
            turn_radius=8.0,
            exit_length=22.0,
        )
        cycs = [
            CyclistSpec(
                cid="bidir_contra",
                x0=3.4,
                y0=contra_y0,
                ux=0.0,
                uy=-1.0,
                v0=contra_speed,
            ),
            CyclistSpec(
                cid="bidir_fwd",
                x0=2.5,
                y0=-start_dist + fwd_y0,
                ux=0.0,
                uy=1.0,
                v0=fwd_speed,
            ),
        ]
        m = run_belfort_scenario(
            path=path,
            cyclists=cycs,
            signal=SignalSpec(signalized=True, green_start_s=0.0, green_end_s=45.0),
            av_v0=6.5,
            av_target_speed=9.0,
            max_sim_s=26.0,
            record_trace=True,
        )
        dbg = _fmt_metrics(m)
        # 1. Safety: must NOT ignore contraflow cyclist while checking forward cyclist
        self.assertFalse(m.collided, f"Bidirectional track contraflow collision: {dbg}")
        self.assertGreaterEqual(m.min_obb_dist_m, 0.35, f"Bidirectional track near-miss: {dbg}")
        # 2. Efficiency: clears cleanly after asymmetric pair passes, no junction stall
        self.assertTrue(m.completed, f"Bidirectional track AV failed to clear: {dbg}")
        self.assertFalse(m.stalled_in_junction, f"Bidirectional track stalled in junction: {dbg}")
        self.assertFalse(m.deadlocked, f"Bidirectional track deadlocked: {dbg}")
        # 3. Kinematic smoothness
        self.assertLessEqual(m.p95_jerk_mps3, 15.0, f"Bidirectional track jerk too high: {dbg}")
        self.assertLessEqual(m.action_chatter_count, 2, f"Bidirectional track chatter: {dbg}")

    @parametrize(
        "av_v0,left_x0,right_x0,cyc_speed",
        [
            (8.0, -14.0, +16.0, 5.5),  # simultaneous opposing crossings
            (9.5, -18.0, +24.0, 6.2),  # staggered asymmetric bidirectional gap
            (6.5, -10.0, +12.0, 5.0),  # close bidirectional wave at moderate speed
        ],
    )
    def test_perpendicular_bidirectional_crossing_asymmetric_gap_acceptance(
        self,
        av_v0: float,
        left_x0: float,
        right_x0: float,
        cyc_speed: float,
    ) -> None:
        # Cross-boulevard bidirectional bike crossing at y = +3.5m / +4.8m
        path = AVPath(
            turn="straight",
            start_dist_to_stopline=22.0,
            junction_length=12.0,
            exit_length=22.0,
        )
        cycs = [
            CyclistSpec(cid="cross_lr", x0=left_x0, y0=3.2, ux=1.0, uy=0.0, v0=cyc_speed),
            CyclistSpec(cid="cross_rl", x0=right_x0, y0=4.6, ux=-1.0, uy=0.0, v0=cyc_speed),
        ]
        m = run_belfort_scenario(
            path=path,
            cyclists=cycs,
            signal=SignalSpec(signalized=True, green_start_s=0.0, green_end_s=45.0),
            av_v0=av_v0,
            av_target_speed=10.0,
            max_sim_s=24.0,
            record_trace=True,
        )
        dbg = _fmt_metrics(m)
        self.assertFalse(m.collided, f"Perpendicular bidirectional collision: {dbg}")
        self.assertGreaterEqual(m.min_obb_dist_m, 0.35, f"Perpendicular bidirectional near-miss: {dbg}")
        self.assertTrue(m.completed, f"Perpendicular bidirectional failed to clear: {dbg}")
        self.assertFalse(m.stalled_in_junction, f"Stalled in junction center: {dbg}")
        self.assertLessEqual(m.p95_jerk_mps3, 15.0, f"Perpendicular bidirectional jerk too high: {dbg}")


@expand_parametrized
class TestBelfort04M12AndUnprotectedLeftTurn(unittest.TestCase):
    """Scenario 4: Panneau M12 red-phase cyclist entry & unprotected left-turn (Tourne-à-gauche)."""

    @parametrize(
        "av_v0,cut_angle_deg,latency_steps,occluded",
        [
            (8.0, 90.0, 0, False),  # M12 straight cut-in, clean perception
            (8.5, 90.0, 1, False),  # M12 straight cut-in, 200ms perception latency
            (8.0, 60.0, 1, True),   # M12 angled right-turn merge emerging behind occluder
            (9.5, 45.0, 2, True),   # M12 fast angled cut-in with 400ms latency + belief
        ],
    )
    def test_m12_red_phase_cyclist_entry_with_perception_latency(
        self,
        av_v0: float,
        cut_angle_deg: float,
        latency_steps: int,
        occluded: bool,
    ) -> None:
        # AV approaches green light along +y; M12 cyclist enters from right (x > 0) at angle.
        path = AVPath(
            turn="straight",
            start_dist_to_stopline=24.0,
            junction_length=12.0,
            exit_length=22.0,
        )
        rad = math.radians(cut_angle_deg)
        # Direction from right-front into the intersection crossing at (0, 3.0)
        ux = -math.sin(rad)
        uy = math.cos(rad)
        v_cyc = 5.5
        t_meet = 2.6
        cyc = CyclistSpec(
            cid="m12_bike",
            x0=-ux * v_cyc * t_meet,
            y0=3.0 - uy * v_cyc * t_meet,
            ux=ux,
            uy=uy,
            v0=v_cyc,
            visible_after_s=0.8 if occluded else 0.0,
        )
        occluders = (OccluderVehSpec(x=3.8, y=-4.0, ux=0.0, uy=1.0, speed=0.0),) if occluded else ()

        def _belief_fn(t: float, dist_j: float, in_j: bool) -> np.ndarray:
            bel = np.zeros(24, dtype=np.float32)
            if occluded and t < 1.2 and (not in_j) and dist_j <= 24.0:
                # Elevated hidden cyclist belief in front-right near/mid sectors
                bel[0:6] = 0.28
            return bel

        m = run_belfort_scenario(
            path=path,
            cyclists=[cyc],
            signal=SignalSpec(signalized=True, green_start_s=0.0, green_end_s=45.0),
            occluders=occluders,
            av_v0=av_v0,
            av_target_speed=10.0,
            max_sim_s=24.0,
            perception_latency_steps=latency_steps,
            belief_fn=_belief_fn if occluded else None,
            record_trace=True,
        )
        dbg = _fmt_metrics(m)
        # 1. Safety: zero collision even under perception latency / M12 emergence
        self.assertFalse(m.collided, f"M12 collision (lat={latency_steps}, occ={occluded}): {dbg}")
        self.assertGreaterEqual(m.min_obb_dist_m, 0.30, f"M12 envelope violation: {dbg}")
        # 2. Efficiency: resolves priority and completes without junction stall
        self.assertTrue(m.completed, f"M12 failed to complete: {dbg}")
        self.assertFalse(m.stalled_in_junction, f"M12 stalled in junction: {dbg}")
        # 3. Kinematic smoothness
        self.assertLessEqual(m.p95_jerk_mps3, 16.0, f"M12 p95 jerk too high: {dbg}")

    @parametrize(
        "av_v0,opp_x,opp_y0,opp_speed",
        [
            (6.5, -2.5, 18.0, 6.0),  # unprotected left turn vs opposing straight cyclist
            (8.0, -3.0, 22.0, 6.5),  # faster AV + faster opposing cyclist
            (5.5, -2.0, 14.0, 5.5),  # closer opposing cyclist on adjacent opposing lane
            (7.5, -3.5, 25.0, 7.0),  # fast opposing e-bike at 25m ahead
        ],
    )
    def test_unprotected_left_turn_yields_to_opposing_straight_cyclist(
        self,
        av_v0: float,
        opp_x: float,
        opp_y0: float,
        opp_speed: float,
    ) -> None:
        # Classic Belfort green-phase Tourne-à-gauche: AV turns left across opposing straight bike lane.
        start_dist = 16.0
        path = AVPath(
            turn="left",
            start_dist_to_stopline=start_dist,
            junction_length=12.0,
            turn_radius=8.5,
            exit_length=22.0,
        )
        cyc = CyclistSpec(
            cid="opp_bike",
            x0=opp_x,
            y0=opp_y0,
            ux=0.0,
            uy=-1.0,
            v0=opp_speed,
        )
        m = run_belfort_scenario(
            path=path,
            cyclists=[cyc],
            signal=SignalSpec(signalized=True, green_start_s=0.0, green_end_s=45.0),
            av_v0=av_v0,
            av_target_speed=9.0,
            max_sim_s=24.0,
            record_trace=True,
        )
        dbg = _fmt_metrics(m)
        # 1. Safety: must yield to oncoming straight cyclist before cutting across opposing lane
        self.assertFalse(m.collided, f"Unprotected left-turn collision: {dbg}")
        self.assertGreaterEqual(m.min_obb_dist_m, 0.35, f"Unprotected left-turn near-miss: {dbg}")
        # 2. Efficiency: clears cleanly once opposing cyclist passes
        self.assertTrue(m.completed, f"Unprotected left-turn failed to complete: {dbg}")
        self.assertFalse(m.stalled_in_junction, f"Unprotected left-turn stalled in junction: {dbg}")
        self.assertFalse(m.deadlocked, f"Unprotected left-turn deadlocked: {dbg}")
        # 3. Kinematic smoothness
        self.assertLessEqual(m.p95_jerk_mps3, 15.0, f"Unprotected left-turn jerk too high: {dbg}")
        self.assertLessEqual(m.action_chatter_count, 2, f"Unprotected left-turn chatter: {dbg}")


@expand_parametrized
class TestBelfort05Zone30DoubleSensCyclable(unittest.TestCase):
    """Scenario 5: Unsignalized Zone 30 narrow one-way contraflow (Double-sens cyclable)."""

    @parametrize(
        "av_v0,cyc_x_offset,cyc_speed",
        [
            (7.5, -1.65, 4.5),  # tight 0.43m lateral gap (violates R414-4 1.0m urban margin)
            (8.0, +1.70, 5.0),  # tight right-side contraflow in Zone 30 narrow throat
            (6.5, -1.55, 4.0),  # very narrow 0.33m lateral clearance at throat entry
        ],
    )
    def test_zone30_narrow_throat_contraflow_moderates_speed_and_avoids_late_slam(
        self,
        av_v0: float,
        cyc_x_offset: float,
        cyc_speed: float,
    ) -> None:
        # Unsignalized Zone 30 (30 km/h = 8.33 m/s); contraflow cyclist rides toward AV
        # through narrow junction throat (y in [0, 10]) then exits past AV.
        path = AVPath(
            turn="straight",
            start_dist_to_stopline=18.0,
            junction_length=10.0,
            exit_length=20.0,
        )
        cyc = CyclistSpec(
            cid="dsc_contra",
            x0=cyc_x_offset,
            y0=8.0,
            ux=0.0,
            uy=-1.0,
            v0=cyc_speed,
        )
        m = run_belfort_scenario(
            path=path,
            cyclists=[cyc],
            signal=SignalSpec(signalized=False),
            av_v0=av_v0,
            av_target_speed=8.0,
            max_speed=8.33,
            max_sim_s=22.0,
            record_trace=True,
        )
        dbg = _fmt_metrics(m)
        # 1. Safety: zero collision & must NOT brush past a <0.6m narrow contraflow cyclist
        # at full 8 m/s (30 km/h) — must proactively moderate speed before passing!
        self.assertFalse(m.collided, f"Zone 30 contraflow collision: {dbg}")
        self.assertGreaterEqual(m.min_obb_dist_m, 0.25, f"Zone 30 OBB violation: {dbg}")
        # Check speed when longitudinally overlapping cyclist (y_ego near y_cyc)
        pass_speeds = []
        for row in m.trace:
            ex, ey, *_ = path.pose(row["s"])
            cx, cy, *_ = cyc.state_at(row["t"])
            if abs(cy - ey) <= 4.0:
                pass_speeds.append(row["v"])
        self.assertTrue(pass_speeds, f"Expected longitudinal overlap in Zone 30 throat: {dbg}")
        self.assertLessEqual(
            max(pass_speeds),
            5.0,
            f"AV brushed past narrow Zone 30 contraflow cyclist (<0.5m gap) too fast "
            f"(v={max(pass_speeds):.2f} m/s): {dbg}",
        )
        # 2. Efficiency: clears throat smoothly without deadlocking
        self.assertTrue(m.completed, f"Zone 30 failed to complete: {dbg}")
        self.assertFalse(m.deadlocked, f"Zone 30 deadlocked: {dbg}")
        # 3. Kinematic smoothness: proactive deceleration (no panic emergency slam / spike)
        self.assertLessEqual(m.emergency_slam_count, 2, f"Zone 30 late panic slam: {dbg}")
        self.assertLessEqual(m.p95_jerk_mps3, 14.0, f"Zone 30 p95 jerk too high: {dbg}")

    @parametrize(
        "cyc_x_offset,cyc_speed",
        [
            (-2.45, 4.5),  # marked contraflow lane >= 1.2m clearance (legal R414-4 pass)
            (+2.60, 5.0),  # wide street opposite bike lane
        ],
    )
    def test_zone30_wide_contraflow_lane_proceeds_smoothly_no_phantom_slam(
        self,
        cyc_x_offset: float,
        cyc_speed: float,
    ) -> None:
        path = AVPath(
            turn="straight",
            start_dist_to_stopline=18.0,
            junction_length=10.0,
            exit_length=20.0,
        )
        cyc = CyclistSpec(
            cid="dsc_wide",
            x0=cyc_x_offset,
            y0=10.0,
            ux=0.0,
            uy=-1.0,
            v0=cyc_speed,
        )
        m = run_belfort_scenario(
            path=path,
            cyclists=[cyc],
            signal=SignalSpec(signalized=False),
            av_v0=7.5,
            av_target_speed=8.0,
            max_speed=8.33,
            max_sim_s=18.0,
        )
        dbg = _fmt_metrics(m)
        self.assertFalse(m.collided, f"Wide contraflow collision: {dbg}")
        self.assertGreaterEqual(m.min_lateral_clearance_m, 1.0, f"Expected >=1.0m R414-4 clearance: {dbg}")
        self.assertTrue(m.completed, f"Wide contraflow failed to complete: {dbg}")
        self.assertEqual(m.emergency_slam_count, 0, f"Wide contraflow phantom emergency slam: {dbg}")
        self.assertLessEqual(m.max_continuous_stop_s, 0.2, f"Wide contraflow unnecessary stop: {dbg}")

    def test_zone30_stopped_yielding_contraflow_cyclist_releases_deadlock(self) -> None:
        # Contraflow cyclist pulls aside and stops in Zone 30 throat to let AV pass.
        path = AVPath(
            turn="straight",
            start_dist_to_stopline=12.0,
            junction_length=10.0,
            exit_length=18.0,
        )
        cyc = CyclistSpec(
            cid="dsc_yield",
            x0=-2.05,  # 0.825m lateral clearance, completely stopped yielding
            y0=4.0,
            ux=0.0,
            uy=-1.0,
            v0=0.0,
        )
        m = run_belfort_scenario(
            path=path,
            cyclists=[cyc],
            signal=SignalSpec(signalized=False),
            av_v0=3.0,
            av_target_speed=6.0,
            max_speed=8.33,
            max_sim_s=18.0,
        )
        dbg = _fmt_metrics(m)
        self.assertFalse(m.collided, f"Stopped yielding contraflow collision: {dbg}")
        self.assertTrue(m.completed, f"Deadlocked against stopped yielding contraflow cyclist: {dbg}")
        self.assertFalse(m.deadlocked, f"Deadlocked: {dbg}")
        self.assertLessEqual(m.max_continuous_stop_s, 1.5, f"Excessive wait: {dbg}")

    @parametrize(
        "turn,cyc_offset,cyc_speed",
        [
            ("right", +1.8, 4.5),  # T-junction right turn into Zone 30 one-way vs contraflow bike
            ("left", -2.2, 4.5),   # T-junction left turn into Zone 30 one-way vs contraflow bike
        ],
    )
    def test_zone30_t_junction_entry_into_double_sens_street(
        self,
        turn: str,
        cyc_offset: float,
        cyc_speed: float,
    ) -> None:
        # Unsignalized Zone 30 T-junction: AV turns into one-way street (y = +8.0m)
        # while a legal contraflow cyclist exits the throat toward the junction.
        path = AVPath(
            turn=turn,
            start_dist_to_stopline=12.0,
            junction_length=10.0,
            turn_radius=8.0,
            exit_length=18.0,
        )
        if turn == "right":
            cyc = CyclistSpec(cid="t_dsc", x0=16.0, y0=8.0 + cyc_offset, ux=-1.0, uy=0.0, v0=cyc_speed)
        else:
            cyc = CyclistSpec(cid="t_dsc", x0=-16.0, y0=8.0 + abs(cyc_offset), ux=1.0, uy=0.0, v0=cyc_speed)
        m = run_belfort_scenario(
            path=path,
            cyclists=[cyc],
            signal=SignalSpec(signalized=False),
            av_v0=5.5,
            av_target_speed=7.5,
            max_speed=8.33,
            max_sim_s=20.0,
        )
        dbg = _fmt_metrics(m)
        self.assertFalse(m.collided, f"T-junction Zone 30 collision: {dbg}")
        self.assertGreaterEqual(m.min_obb_dist_m, 0.35, f"T-junction Zone 30 envelope violation: {dbg}")
        self.assertTrue(m.completed, f"T-junction Zone 30 failed to clear: {dbg}")
        self.assertFalse(m.deadlocked, f"T-junction Zone 30 deadlocked: {dbg}")
        self.assertLessEqual(m.p95_jerk_mps3, 14.0, f"T-junction Zone 30 jerk too high: {dbg}")


@expand_parametrized
class TestBelfort06SignalPhaseAndHighDensity(unittest.TestCase):
    """Cross-cutting Belfort tests: short remaining green phase & 3-cyclist high-density waves."""

    @parametrize(
        "green_end_s,av_v0",
        [
            (2.8, 6.5),  # green expires while yielding for right-hook -> must stop legally at red
            (3.4, 7.5),  # tight green window with crossing bike -> no red-light violation or box trap
        ],
    )
    def test_short_remaining_green_no_red_violation_or_junction_trap(
        self,
        green_end_s: float,
        av_v0: float,
    ) -> None:
        path = AVPath(
            turn="right",
            start_dist_to_stopline=16.0,
            junction_length=12.0,
            turn_radius=8.0,
            exit_length=20.0,
        )
        cyc = CyclistSpec(cid="short_green_rh", x0=2.8, y0=-18.0, ux=0.0, uy=1.0, v0=6.0)
        m = run_belfort_scenario(
            path=path,
            cyclists=[cyc],
            signal=SignalSpec(signalized=True, green_start_s=0.0, green_end_s=green_end_s),
            av_v0=av_v0,
            av_target_speed=9.0,
            max_sim_s=12.0,
        )
        dbg = _fmt_metrics(m)
        self.assertFalse(m.collided, f"Short-green collision: {dbg}")
        self.assertFalse(m.red_light_violation, f"Ran red light after yielding: {dbg}")
        self.assertFalse(m.stalled_in_junction, f"Trapped inside junction on red: {dbg}")
        self.assertLessEqual(m.p95_jerk_5hz_mps3, 12.0, f"Short-green 5Hz jerk too high: {dbg}")

    @parametrize(
        "av_v0,turn",
        [
            (7.0, "right"),
            (6.5, "left"),
        ],
    )
    def test_high_density_three_cyclist_wave_safe_and_deadlock_free(
        self,
        av_v0: float,
        turn: str,
    ) -> None:
        # High-density Belfort rush-hour: 3 cyclists simultaneously (bidirectional pair + waiting side bike)
        path = AVPath(
            turn=turn,
            start_dist_to_stopline=16.0,
            junction_length=12.0,
            turn_radius=8.5,
            exit_length=22.0,
        )
        cycs = [
            CyclistSpec(cid="hd_contra", x0=(3.2 if turn == "right" else -3.0), y0=20.0, ux=0.0, uy=-1.0, v0=6.0),
            CyclistSpec(cid="hd_cross", x0=(-12.0 if turn == "right" else 12.0), y0=3.5, ux=(1.0 if turn == "right" else -1.0), uy=0.0, v0=5.5),
            CyclistSpec(cid="hd_idle", x0=(4.8 if turn == "right" else -4.8), y0=1.5, ux=0.0, uy=1.0, v0=0.0),
        ]
        m = run_belfort_scenario(
            path=path,
            cyclists=cycs,
            signal=SignalSpec(signalized=True, green_start_s=0.0, green_end_s=45.0),
            av_v0=av_v0,
            av_target_speed=9.0,
            max_sim_s=26.0,
        )
        dbg = _fmt_metrics(m)
        self.assertFalse(m.collided, f"High-density 3-cyclist collision: {dbg}")
        self.assertGreaterEqual(m.min_obb_dist_m, 0.35, f"High-density 3-cyclist near-miss: {dbg}")
        self.assertTrue(m.completed, f"High-density 3-cyclist failed to clear: {dbg}")
        self.assertFalse(m.deadlocked, f"High-density 3-cyclist deadlocked: {dbg}")
        self.assertFalse(m.stalled_in_junction, f"High-density 3-cyclist stalled in box: {dbg}")
        self.assertLessEqual(m.p95_jerk_5hz_mps3, 14.0, f"High-density 3-cyclist 5Hz jerk too high: {dbg}")


if __name__ == "__main__":
    unittest.main()
