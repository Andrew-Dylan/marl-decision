"""Unit tests for Phase 3 Step 2 (3-layer actuator decoupling) and Step 3 (smooth_yield_alpha)."""

from __future__ import annotations

import copy
from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from marl_decision.envs.actuator import (
    FOLLOW_COMFORT_DECEL,
    Actuator,
    MotorLimits,
    stopping_cap,
)
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.static_row import build_static_junction_row_table
from marl_decision.utils.config import load_config
from tests.test_fix_occ_corridor_stationary_ttc import _make_ego, _make_other

SOUTH_BASE_CFG = Path(__file__).resolve().parents[1] / "configs/env/south_base.yaml"
SOUTH_9A_CFG = Path(__file__).resolve().parents[1] / "configs/env/south_9a.yaml"
SOUTH_M2_CFG = Path(__file__).resolve().parents[1] / "configs/env/south_9a_m2.yaml"
SOUTH_NET = Path(__file__).resolve().parents[1] / "maps/utbm_south.net.xml"


def _make_kernel(**overrides) -> Actuator:
    base = dict(
        dt=0.1,
        mild_accel_delta=0.65,
        accel_delta=1.5,
        strong_accel_delta=2.3,
        mild_decel_delta=-0.65,
        decel_delta=-1.4,
        yield_decel=-3.5,
        smooth_accel_alpha=0.45,
        smooth_yield_alpha=1.0,
        max_jerk_mps3=1.3,
        brake_release_jerk_mps3=1.75,
        smooth_red_light=True,
        enforce_red_light_stop=True,
        bounds=(2.5, 4.5),
    )
    base.update(overrides)
    return Actuator(**base)


def _legacy_reference_speed(
    kernel: Actuator, veh, action: str, prev_accel: float | None,
    lane_cap: float, motor_cap: float | MotorLimits | None = None,
) -> tuple[float, float, float]:
    """Original pre-decoupling Actuator.step math for bounds=None parity checks."""
    dt = kernel.dt
    v0 = max(0.0, float(veh.speed))
    max_v = max(lane_cap, v0 - 2.2 * dt) if kernel.smooth_red_light else lane_cap
    stop_for_red = kernel.needs_red_light_stop(veh)
    yielding = action == "yield_stop"
    gentle = action in ("mild_decel", "decel")
    braking = yielding or gentle
    if action in ("strong_accel", "accel", "mild_accel"):
        a_cmd = getattr(kernel, action + "_delta")
        taper_band = 3.0 if kernel.smooth_red_light else 1.5
        if kernel.smooth_accel_alpha < 1.0 - 1e-9 and 0.0 < (max_v - v0) < taper_band:
            a_cmd *= max(0.15, (max_v - v0) / taper_band)
        target_speed = min(max_v, v0 + a_cmd * dt)
    elif braking:
        a_cmd = kernel.yield_decel if yielding else getattr(kernel, action + "_delta")
        target_speed = max(0.0, v0 + a_cmd * dt)
    else:
        target_speed = min(max_v, v0)

    raw_target_speed = float(target_speed)
    if (
        not stop_for_red
        and dt > 1e-6
        and (
            (kernel.smooth_accel_alpha < 1.0 - 1e-9 and not yielding)
            or (kernel.smooth_yield_alpha < 1.0 - 1e-9 and yielding)
            or kernel.max_jerk_mps3 > 0.0
        )
    ):
        a_raw = (raw_target_speed - v0) / dt
        prev_a = a_raw if prev_accel is None else prev_accel
        if yielding:
            prev_brake = min(0.0, prev_a)
            alpha_y = kernel.smooth_yield_alpha
            a_eff = alpha_y * a_raw + (1.0 - alpha_y) * prev_brake
            a_eff = min(a_eff, prev_brake)
        else:
            if a_raw > 0.0 and prev_a < 0.0:
                prev_a = 0.0
            a_smooth = kernel.smooth_accel_alpha * a_raw + (1.0 - kernel.smooth_accel_alpha) * prev_a
            if braking:
                a_eff = max(a_raw, a_smooth) if (kernel.smooth_red_light and gentle) else min(a_raw, a_smooth)
            elif a_raw > 0.0:
                a_eff = min(a_raw, max(0.0, a_smooth))
            else:
                a_eff = min(0.0, a_smooth)
        target_speed = (
            max(0.0, min(max_v, v0 + a_eff * dt))
            if (kernel.smooth_red_light and gentle)
            else min(raw_target_speed, max(0.0, v0 + a_eff * dt))
        )

    request_cap: float | None = float(max_v) if kernel.smooth_red_light else None
    motor = motor_cap if isinstance(motor_cap, MotorLimits) else None
    if motor is not None:
        m_cap = motor.hard
        if motor.comfort is not None:
            m_cap = min(m_cap, motor.comfort)
    else:
        m_cap = motor_cap
    if m_cap is not None:
        target_speed = min(target_speed, m_cap)
        request_cap = m_cap if request_cap is None else min(request_cap, m_cap)
    if stop_for_red or (
        kernel.smooth_red_light
        and kernel.enforce_red_light_stop
        and not veh.is_in_junction
        and veh.tls_state in ("r", "R")
        and 0.0 <= float(veh.tls_dist) <= 45.0
    ):
        safe_stop_v = kernel.red_light_safe_speed(veh)
        request_cap = safe_stop_v if request_cap is None else min(request_cap, safe_stop_v)
        target_speed = min(target_speed, safe_stop_v)
    if stop_for_red and not braking:
        if kernel.smooth_red_light:
            target_speed = min(target_speed, max(0.0, v0 + min(kernel.decel_delta, -1.2) * dt))
        else:
            target_speed = min(target_speed, max(0.0, v0 + kernel.yield_decel * dt))
    if kernel.max_jerk_mps3 > 0.0 and dt > 1e-6:
        a_post = (float(target_speed) - v0) / dt
        prev_a_post = a_post if prev_accel is None else prev_accel
        if prev_a_post < 0.0 and a_post > prev_a_post:
            a_lim_up = min(a_post, prev_a_post + kernel.brake_release_jerk_mps3 * dt)
            if prev_a_post < 0.0 < a_lim_up:
                a_lim_up = min(a_lim_up, kernel.max_jerk_mps3 * dt)
            target_speed = min(float(target_speed), max(0.0, v0 + a_lim_up * dt))
            a_post = (float(target_speed) - v0) / dt
        elif a_post > prev_a_post:
            up_jerk = 1.6 if (v0 < 3.5 and a_post > 0.0) else kernel.max_jerk_mps3
            max_up_da = up_jerk * dt
            if a_post > prev_a_post + max_up_da:
                target_speed = min(float(target_speed), max(0.0, v0 + (prev_a_post + max_up_da) * dt))
                a_post = (float(target_speed) - v0) / dt
        max_post_da = (1.15 * kernel.max_jerk_mps3) * dt
        if not yielding and a_post < prev_a_post - max_post_da and a_post > -3.4:
            a_lim = max(-2.8, prev_a_post - max_post_da)
            smoothed_v = max(float(target_speed), max(0.0, v0 + a_lim * dt))
            cap_up = request_cap if request_cap is not None else max(max_v, float(target_speed))
            target_speed = min(cap_up, smoothed_v)
    if request_cap is not None:
        target_speed = min(target_speed, request_cap)
    return max(0.0, float(target_speed)), raw_target_speed, math.inf if request_cap is None else request_cap


class TestActuatorLayers(unittest.TestCase):
    def test_follow_comfort_is_smoothed_never_exceeds_v0_and_converges(self):
        # max_post_da = 1.15 * 1.3 * 0.1 = 0.1495 m/s^2 per 0.1 s substep.
        kernel = _make_kernel()
        max_post_da = 1.15 * kernel.max_jerk_mps3 * kernel.dt
        for prev_a in (0.0, 0.4, 2.3):
            with self.subTest(prev_a=prev_a):
                v = 12.0
                comfort = 10.5
                limits = MotorLimits(13.89, "follow", "lead", comfort=comfort)
                prev = prev_a
                accels = []
                jerks = []
                for step_idx in range(30):
                    car = _make_ego(speed=v)
                    cmd = kernel.step(car, "keep", prev, 13.89, limits)
                    self.assertTrue(cmd.feasible)
                    a = (cmd.speed - v) / kernel.dt
                    j = (a - prev) / kernel.dt
                    accels.append(a)
                    jerks.append(j)
                    # Comfort decel request must never allow continued acceleration above v0.
                    self.assertLessEqual(cmd.speed, v + 1e-12)
                    if step_idx == 0:
                        # Does NOT snap straight to -FOLLOW_COMFORT_DECEL (-1.8) in 0.1 s.
                        self.assertGreater(a, -FOLLOW_COMFORT_DECEL + 0.5)
                        if prev_a == 0.0:
                            self.assertAlmostEqual(a, -max_post_da, places=9)
                            self.assertAlmostEqual(j, -1.495, places=9)
                        else:
                            # <= v0 guard caps substep 0 at a=0.0 instead of accelerating for
                            # 2 substeps (prev_a=0.4) or 15 substeps/+1.656 m/s (prev_a=2.3).
                            self.assertAlmostEqual(a, 0.0, places=9)
                            self.assertAlmostEqual(j, -prev_a / kernel.dt, places=9)
                    else:
                        # Once at or below 0.0, downward jerk stays bounded by 1.15 * max_jerk.
                        self.assertGreaterEqual(j, -(1.15 * kernel.max_jerk_mps3) - 1e-9)
                    prev = a
                    v = cmd.speed
                # Settles cleanly below the comfort cap at a -> 0.0 (undershoot from 10.5 to ~9.79
                # is solely from brake_release_jerk_mps3=1.75 releasing from -1.8 under "keep").
                self.assertLessEqual(v, comfort + 1e-6)
                self.assertAlmostEqual(prev, 0.0, delta=0.05)
                self.assertGreaterEqual(min(accels), -FOLLOW_COMFORT_DECEL - 1e-9)

    def test_follow_comfort_with_strong_accel_action_still_guards_v0(self):
        kernel = _make_kernel()
        car = _make_ego(speed=12.0)
        limits = MotorLimits(13.89, "follow", "lead", comfort=10.5)
        cmd = kernel.step(car, "strong_accel", 2.3, 13.89, limits)
        self.assertTrue(cmd.feasible)
        self.assertAlmostEqual(cmd.speed, 12.0, places=9)
        self.assertAlmostEqual(cmd.profile_cap, 10.5)
        self.assertEqual(cmd.profile_source, "follow_comfort")
        self.assertAlmostEqual(cmd.profile_shortfall, 1.5, places=9)

    def test_soft_cap_above_v0_is_not_overshot_upward(self):
        kernel = _make_kernel()
        car = _make_ego(speed=10.0)
        limits = MotorLimits(13.89, "follow", "lead", comfort=10.05)
        cmd = kernel.step(car, "strong_accel", 2.3, 13.89, limits)
        self.assertTrue(cmd.feasible)
        self.assertAlmostEqual(cmd.speed, 10.05, places=9)
        self.assertEqual(cmd.profile_shortfall, 0.0)

    def test_signal_glide_is_smoothed_and_never_exceeds_v0(self):
        kernel = _make_kernel()
        # Red signal stop where signal_glide binds below v0 while reserve_cap has headroom
        # (smooth_red_light triggers stop_for_red whenever speed >= safe_v - 0.15).
        car_r = replace(_make_ego(speed=8.0), tls_state="r", tls_dist=14.0, tls_is_green_or_none=False)
        self.assertTrue(kernel.needs_red_light_stop(car_r))
        dr = car_r.tls_dist - kernel.stop_margin
        b = min(abs(kernel.yield_decel), kernel.bounds[1])
        self.assertGreater(math.sqrt(2.0 * b * dr + (b * kernel.dt) ** 2) - b * kernel.dt, 8.0)
        c0 = kernel.step(car_r, "keep", 2.3, 13.89)
        self.assertTrue(c0.feasible)
        self.assertAlmostEqual(c0.speed, 8.0, places=9)
        self.assertEqual(c0.profile_source, "signal_glide")
        self.assertAlmostEqual(c0.profile_cap, kernel.red_light_safe_speed(car_r))
        self.assertAlmostEqual(c0.profile_shortfall, c0.speed - c0.profile_cap)
        c1 = kernel.step(car_r, "keep", 0.0, 13.89)
        self.assertAlmostEqual(c1.speed, 8.0 - 0.1495 * 0.1, places=9)

        # Active yellow stop where signal_glide binds but reserve_cap has headroom.
        car_y = replace(_make_ego(speed=8.0), tls_state="y", tls_dist=15.0, tls_is_green_or_none=False)
        self.assertTrue(kernel.needs_red_light_stop(car_y))
        d = car_y.tls_dist - kernel.stop_margin
        reserve = math.sqrt(2.0 * b * d + (b * kernel.dt) ** 2) - b * kernel.dt
        self.assertGreater(reserve, 8.0)
        cy0 = kernel.step(car_y, "keep", 1.5, 13.89)
        self.assertTrue(cy0.feasible)
        self.assertAlmostEqual(cy0.speed, 8.0, places=9)
        cy1 = kernel.step(car_y, "keep", 0.0, 13.89)
        self.assertAlmostEqual(cy1.speed, 8.0 - 0.1495 * 0.1, places=9)

        # stop_for_red=True with accel action while signal_glide >= v0: gentle_v still blocks > v0.
        car_far = replace(_make_ego(speed=6.0), tls_state="r", tls_dist=9.86, tls_is_green_or_none=False)
        self.assertTrue(kernel.needs_red_light_stop(car_far))
        self.assertGreater(stopping_cap(car_far.tls_dist - kernel.stop_margin, kernel.signal_decel, kernel.dt), 6.0)
        cf = kernel.step(car_far, "accel", 2.3, 13.89)
        self.assertAlmostEqual(cf.speed, 6.0, places=9)

    def test_yellow_reserve_and_discrete_signal_cap_override_jerk_smoothing(self):
        kernel = _make_kernel()
        # Choose yellow distance so reserve_cap binds around v0 - 0.28 (-2.8 m/s^2),
        # well below jerk-smoothed v0, while physical -4.5 stop_cap is looser.
        v0 = 9.0
        target_reserve = v0 - 0.28
        b = min(abs(kernel.yield_decel), kernel.bounds[1])
        d = target_reserve * kernel.dt + target_reserve * target_reserve / (2.0 * b)
        car = replace(
            _make_ego(speed=v0), tls_state="y", tls_dist=d + kernel.stop_margin, tls_is_green_or_none=False
        )
        self.assertTrue(kernel.needs_red_light_stop(car))
        cmd = kernel.step(car, "strong_accel", 2.3, 13.89)
        self.assertTrue(cmd.feasible)
        self.assertAlmostEqual(cmd.speed, target_reserve, places=8)
        self.assertEqual(cmd.profile_source, "signal_glide")
        self.assertGreater(cmd.profile_shortfall, 0.0)

        # Physical signal stopping_cap tighter than jerk smoothing (feasible at -3.0 m/s^2).
        # Set yield_decel=-4.5 here so reserve_cap matches physical stop_cap instead of shadowing it.
        kernel_phys = _make_kernel(yield_decel=-4.5)
        phys_target = v0 - 0.30
        d_phys = phys_target * kernel_phys.dt + phys_target * phys_target / (2.0 * kernel_phys.bounds[1])
        car_phys = replace(
            _make_ego(speed=v0), tls_state="r", tls_dist=d_phys + kernel_phys.stop_margin,
            tls_is_green_or_none=False,
        )
        cmd_phys = kernel_phys.step(car_phys, "strong_accel", 2.3, 13.89)
        self.assertTrue(cmd_phys.feasible)
        self.assertAlmostEqual(cmd_phys.speed, phys_target, places=8)
        self.assertLessEqual(cmd_phys.speed, cmd_phys.hard_cap + 1e-12)

        # Infeasible signal stopping_cap clamps to lo=-4.5*dt and reports residual.
        car_inf = replace(_make_ego(speed=v0), tls_state="r", tls_dist=2.0, tls_is_green_or_none=False)
        expected_cap = stopping_cap(car_inf.tls_dist - kernel.stop_margin, kernel.bounds[1], kernel.dt)
        cmd_inf = kernel.step(car_inf, "strong_accel", 2.3, 13.89)
        self.assertFalse(cmd_inf.feasible)
        self.assertEqual(cmd_inf.source, "signal")
        self.assertAlmostEqual(cmd_inf.speed, v0 - 0.45, places=9)
        self.assertAlmostEqual(cmd_inf.hard_cap, expected_cap, places=9)
        self.assertAlmostEqual(cmd_inf.residual, cmd_inf.speed - expected_cap, places=9)

    def test_motor_hard_and_lane_cap_always_override_jerk_smoothing(self):
        kernel = _make_kernel()
        car = _make_ego(speed=10.0)
        # Feasible hard cap overrides jerk smoothing immediately even from prev_a=+2.3.
        limits = MotorLimits(9.75, "occupied", "foe_1", comfort=9.90)
        cmd = kernel.step(car, "strong_accel", 2.3, 13.89, limits)
        self.assertTrue(cmd.feasible)
        self.assertAlmostEqual(cmd.speed, 9.75, places=9)
        self.assertEqual(cmd.source, "occupied")
        self.assertEqual(cmd.other_id, "foe_1")
        self.assertEqual(cmd.profile_shortfall, 0.0)

        # Infeasible hard cap clamps to lo and reports exact residual & source.
        hard_inf = MotorLimits(8.0, "yield", "foe_2", comfort=9.5)
        cmd_inf = kernel.step(car, "keep", 2.3, 13.89, hard_inf)
        self.assertFalse(cmd_inf.feasible)
        self.assertAlmostEqual(cmd_inf.speed, 9.55, places=9)
        self.assertAlmostEqual(cmd_inf.residual, 1.55, places=9)
        self.assertEqual(cmd_inf.source, "yield")
        self.assertEqual(cmd_inf.other_id, "foe_2")
        self.assertAlmostEqual(cmd_inf.profile_cap, 9.5, places=9)
        self.assertAlmostEqual(cmd_inf.profile_shortfall, 0.05, places=9)

        # Raw float motor_cap also overrides jerk smoothing.
        cmd_raw = kernel.step(car, "strong_accel", 2.3, 13.89, 9.80)
        self.assertTrue(cmd_raw.feasible)
        self.assertAlmostEqual(cmd_raw.speed, 9.80, places=9)
        self.assertEqual(cmd_raw.source, "motor")

        # True lane_cap overrides softened max_v and jerk smoothing.
        cmd_lane = kernel.step(car, "strong_accel", 2.3, 9.90, None)
        self.assertTrue(cmd_lane.feasible)
        self.assertAlmostEqual(cmd_lane.speed, 9.90, places=9)
        self.assertEqual(cmd_lane.source, "lane")

    def test_non_smooth_red_light_override_stays_hard(self):
        kernel = _make_kernel(smooth_red_light=False)
        car = replace(_make_ego(speed=10.0), tls_state="r", tls_dist=20.0, tls_is_green_or_none=False)
        self.assertTrue(kernel.needs_red_light_stop(car))
        cmd = kernel.step(car, "strong_accel", 2.3, 13.89)
        self.assertTrue(cmd.feasible)
        self.assertAlmostEqual(cmd.speed, 10.0 + kernel.yield_decel * kernel.dt, places=9)

    def test_legacy_bounds_none_is_bit_identical(self):
        cases = [
            (True, 1.0, _make_ego(speed=12.0), MotorLimits(13.89, "follow", "lead", comfort=10.5)),
            (True, 0.5, _make_ego(speed=10.0), None),
            (True, 0.1, _make_ego(speed=10.0), 9.6),
            (True, 1.0, replace(_make_ego(speed=8.0), tls_state="r", tls_dist=14.0, tls_is_green_or_none=False), None),
            (False, 0.5, replace(_make_ego(speed=8.0), tls_state="y", tls_dist=18.0, tls_is_green_or_none=False), None),
        ]
        for smooth_red, alpha_y, car, motor in cases:
            legacy = _make_kernel(smooth_red_light=smooth_red, smooth_yield_alpha=alpha_y, bounds=None)
            for action in ("keep", "accel", "strong_accel", "mild_decel", "decel", "yield_stop"):
                for prev in (None, -4.0, -1.0, 0.0, 0.4, 2.3):
                    with self.subTest(smooth_red=smooth_red, alpha_y=alpha_y, action=action, prev=prev):
                        cmd = legacy.step(car, action, prev, 13.0, motor)
                        exp_v, exp_raw, exp_cap = _legacy_reference_speed(legacy, car, action, prev, 13.0, motor)
                        self.assertEqual(cmd.speed, exp_v)
                        self.assertEqual(cmd.raw_speed, exp_raw)
                        self.assertEqual(cmd.hard_cap, exp_cap)
                        self.assertEqual(cmd.min_reachable, 0.0)
                        self.assertEqual(cmd.max_reachable, math.inf)
                        self.assertEqual(cmd.residual, 0.0)
                        self.assertIsNone(cmd.reserve_cap)
                        self.assertFalse(cmd.reserve_infeasible)
                        self.assertEqual(cmd.reserve_shortfall, 0.0)

    def test_braking_and_stop_for_red_never_exceed_v0_under_m2(self):
        kernel = _make_kernel()
        # (a) no comfort curve, (b) comfort cap above v0, (c) stop_for_red=True
        scenarios = [
            ("no_comfort", _make_ego(speed=6.0), None),
            ("comfort_above_v0", _make_ego(speed=6.0), MotorLimits(13.89, "follow", "lead", comfort=7.0)),
            (
                "stop_for_red",
                replace(_make_ego(speed=6.0), tls_state="r", tls_dist=9.5, tls_is_green_or_none=False),
                None,
            ),
            (
                "av11_substep_462_463",
                replace(_make_ego(speed=0.880), tls_state="r", tls_dist=1.065, tls_is_green_or_none=False),
                MotorLimits(1.1295, "follow", "av_2"),
            ),
        ]
        for name, car, motor in scenarios:
            if name in ("stop_for_red", "av11_substep_462_463"):
                self.assertTrue(kernel.needs_red_light_stop(car))
            for action in ("decel", "mild_decel", "yield_stop"):
                for prev_a in (1.5, 1.6, 2.3):
                    with self.subTest(name=name, action=action, prev_a=prev_a):
                        c0 = kernel.step(car, action, prev_a, 13.89, motor)
                        self.assertLessEqual(c0.speed, car.speed + 1e-12)
                        a0 = (c0.speed - car.speed) / kernel.dt
                        car1 = replace(
                            car,
                            speed=c0.speed,
                            tls_dist=max(0.0, car.tls_dist - c0.speed * kernel.dt)
                            if not car.tls_is_green_or_none
                            else car.tls_dist,
                        )
                        c1 = kernel.step(car1, action, a0, 13.89, motor)
                        self.assertLessEqual(c1.speed, car1.speed + 1e-12)
                        if action == "yield_stop":
                            self.assertAlmostEqual(a0, kernel.yield_decel, places=9)
            if name in ("stop_for_red", "av11_substep_462_463"):
                for action in ("keep", "accel", "strong_accel"):
                    with self.subTest(name=name, action=action):
                        c = kernel.step(car, action, 1.6, 13.89, motor)
                        self.assertLessEqual(c.speed, car.speed + 1e-12)

    def test_reserve_infeasible_stats_are_separate_from_hard_feasible(self):
        kernel = _make_kernel()
        # Independent review case: v0=6.0 m/s, red light tls_dist=4.5 m (stop_margin=0.5 m).
        car = replace(_make_ego(speed=6.0), tls_state="r", tls_dist=4.5, tls_is_green_or_none=False)
        self.assertTrue(kernel.needs_red_light_stop(car))
        cmd = kernel.step(car, "keep", 0.0, 13.89)
        expected_hard = stopping_cap(4.0, 4.5, 0.1)
        b = 3.5
        expected_reserve = math.sqrt(2.0 * b * 4.0 + (b * 0.1) ** 2) - b * 0.1
        self.assertAlmostEqual(cmd.hard_cap, expected_hard, places=9)
        self.assertAlmostEqual(cmd.hard_cap, 5.776923077, places=6)
        self.assertAlmostEqual(cmd.reserve_cap, expected_reserve, places=9)
        self.assertAlmostEqual(cmd.reserve_cap, 4.953065125, places=6)
        self.assertAlmostEqual(cmd.min_reachable, 5.55, places=9)
        self.assertAlmostEqual(cmd.speed, 5.55, places=9)
        self.assertTrue(cmd.feasible)
        self.assertEqual(cmd.residual, 0.0)
        self.assertTrue(cmd.reserve_infeasible)
        self.assertAlmostEqual(cmd.reserve_shortfall, 5.55 - expected_reserve, places=9)
        self.assertGreater(cmd.reserve_shortfall, 0.59)

        # Outside stop_for_red, reserve_cap is None and reserve stats stay clear.
        clear = kernel.step(_make_ego(speed=6.0), "keep", 0.0, 13.89)
        self.assertIsNone(clear.reserve_cap)
        self.assertFalse(clear.reserve_infeasible)
        self.assertEqual(clear.reserve_shortfall, 0.0)

        # m2_stats initializes new reserve counters.
        env = AVCyclistParallelEnv(load_config(SOUTH_M2_CFG), backend="libsumo")
        self.addCleanup(env.close)
        self.assertEqual(env.m2_stats["reserve_infeasible"], 0)
        self.assertEqual(env.m2_stats["max_reserve_shortfall_mps"], 0.0)

    def test_box_exit_distinguishes_same_spillback_buffered_and_unrelated_junctions(self):
        env = AVCyclistParallelEnv(load_config(SOUTH_M2_CFG), backend="libsumo")
        self.addCleanup(env.close)
        sr = build_static_junction_row_table(SOUTH_NET)
        env._static_row = sr

        # Exact South geometry: -711422949#1_0 -> 401529235 (:401529235_6_0, 3.9m)
        # -> -711422949#0 (0.2m) -> 321625750 (:321625750_7_0) -> 93392008#0.
        ego = replace(
            _make_ego(speed=0.4529),
            road_id="-711422949#1",
            lane_id="-711422949#1_0",
            lane_index=0,
            lane_length=3.03,
            lane_pos=1.613,
            length=5.0,
            dist_to_junction=1.417,
            tls_state="r",
            tls_dist=1.417,
            tls_is_green_or_none=False,
            route=("-711422949#1", "-711422949#0", "93392008#0", "93392008#1"),
        )
        ego_links = sr.upcoming_links(ego, max_dist=35.0)
        ego_link_dist = {jid: float(d) for jid, _lidx, d, _inb in ego_links}
        self.assertEqual(ego_links[0][0], "401529235")
        self.assertIn("321625750", ego_link_dist)

        # Default box_exit_stop_margin_m is decoupled at 1.5 m, independent of TLS stop_margin (0.5 m).
        self.assertEqual(env.box_exit_stop_margin_m, 1.5)
        self.assertEqual(env.actuator.stop_margin, 0.5)

        # (a) Same immediate junction occupied: respects explicit box_margin (1.5 default vs 0.5).
        lv_same = replace(_make_other(speed=0.5, is_in_junction=True), lane_id=":401529235_6_0", road_id=":401529235_6")
        self.assertEqual(
            env._box_exit_stop_distance(ego, lv_same, sr, ego_links, ego_link_dist),
            0.0,
        )
        self.assertAlmostEqual(
            env._box_exit_stop_distance(ego, lv_same, sr, ego_links, ego_link_dist, box_margin=0.5),
            1.417 - 0.5,
            places=3,
        )
        ego_3 = replace(ego, lane_pos=0.03, dist_to_junction=3.0, tls_dist=3.0)
        links_3 = sr.upcoming_links(ego_3, max_dist=35.0)
        dist_3 = {jid: float(d) for jid, _lidx, d, _inb in links_3}
        self.assertAlmostEqual(
            env._box_exit_stop_distance(ego_3, lv_same, sr, links_3, dist_3),
            1.5,
            places=3,
        )

        # (b) Genuine downstream spillback (exit link 0.2m < 5.0 + 1.0m):
        # 2x2 isolation: with explicit box_margin=1.5 both topo=False/True hold at 0.0 (past 1.5m),
        # while with box_margin=0.5 both give continuous 0.917m (>2.0 m/s) regardless of topology.
        lv_spill = replace(_make_other(speed=1.056, is_in_junction=True), lane_id=":321625750_1_0", road_id=":321625750_1")
        for topo in (False, True):
            self.assertEqual(
                env._box_exit_stop_distance(ego, lv_spill, sr, ego_links, ego_link_dist, box_margin=1.5, topology_check=topo),
                0.0,
            )
            d_spill_05 = env._box_exit_stop_distance(ego, lv_spill, sr, ego_links, ego_link_dist, box_margin=0.5, topology_check=topo)
            self.assertAlmostEqual(d_spill_05, 1.417 - 0.5, places=3)
            limits = MotorLimits(13.89, dt=0.1, brake=4.5)
            limits.stop(d_spill_05, 2.4, "box_exit", "av_2")
            self.assertGreater(limits.hard, 2.0)

        # (c) Downstream junction with sufficient exit buffer (>= veh.length + 1.0m):
        # topology check ON stops smoothly before downstream entry even at box_margin=1.5;
        # topology check OFF wrongly stops at 0.0 upstream.
        buffered_dist = dict(ego_link_dist)
        buffered_dist["321625750"] = ego_links[0][2] + 3.9 + 12.0
        self.assertEqual(
            env._box_exit_stop_distance(ego, lv_spill, sr, ego_links, buffered_dist, box_margin=1.5, topology_check=False),
            0.0,
        )
        d_buf = env._box_exit_stop_distance(ego, lv_spill, sr, ego_links, buffered_dist, box_margin=1.5, topology_check=True)
        self.assertAlmostEqual(d_buf, buffered_dist["321625750"] - 1.5, places=3)
        self.assertGreater(d_buf, 15.0)

        # (d) Unrelated sub-junction not on ego's upcoming route:
        # topology check ON ignores it (None); topology check OFF wrongly stops at 0.0.
        lv_other = replace(_make_other(speed=0.5, is_in_junction=True), lane_id=":321625749_0_0", road_id=":321625749_0")
        self.assertEqual(sr.junction_id_for_internal(lv_other.lane_id), "321625749")
        self.assertNotIn("321625749", ego_link_dist)
        self.assertEqual(
            env._box_exit_stop_distance(ego, lv_other, sr, ego_links, ego_link_dist, box_margin=1.5, topology_check=False),
            0.0,
        )
        self.assertIsNone(
            env._box_exit_stop_distance(ego, lv_other, sr, ego_links, ego_link_dist, box_margin=1.5, topology_check=True)
        )

        # (e) TLS stop_margin remains 0.5 m independent of box_exit_stop_margin_m.
        car_tls = replace(_make_ego(speed=6.0), tls_state="r", tls_dist=4.5, tls_is_green_or_none=False)
        env.box_exit_stop_margin_m = 1.5
        c15 = env.actuator.step(car_tls, "keep", 0.0, 13.89)
        env.box_exit_stop_margin_m = 0.5
        c05 = env.actuator.step(car_tls, "keep", 0.0, 13.89)
        self.assertEqual(c15.hard_cap, c05.hard_cap)
        self.assertEqual(c15.reserve_cap, c05.reserve_cap)
        self.assertEqual(env.actuator.stop_margin, 0.5)

        # (f) Legacy env (m2=None) preserves the exact historical 1.5 m staging margin.
        legacy_env = AVCyclistParallelEnv(load_config(SOUTH_9A_CFG), backend="libsumo")
        self.addCleanup(legacy_env.close)
        legacy_ego = replace(ego, dist_to_junction=1.5)
        self.assertEqual(legacy_env._box_exit_stop_distance(legacy_ego, lv_same, sr, ego_links, ego_link_dist), 0.0)

    def test_moving_nonconflicting_occupied_requires_swept_obb_clearance(self):
        env = AVCyclistParallelEnv(load_config(SOUTH_M2_CFG), backend="libsumo")
        self.addCleanup(env.close)
        env._static_row = build_static_junction_row_table(SOUTH_NET)
        conn = SimpleNamespace(vehicle=SimpleNamespace())

        # Exact seed=2000 st=140.0 av_3 vs av_0 pose (non-conflicting right turns in 321625750).
        av3 = replace(
            _make_ego(speed=2.847973565470849),
            veh_id="av_3",
            x=1059.7867140583942,
            y=5045.326847536662,
            angle_deg=322.12885198611775,
            vx=-1.7483361392776668,
            vy=2.24817129545691,
            road_id=":321625750_0",
            lane_id=":321625750_0_0",
            lane_pos=8.814846542016186,
            lane_length=8.91,
            is_in_junction=True,
            route=("929173018#6", "929173018#7", "929173018#8", "711422949#0", "711422949#1", "711422949#2"),
            route_index=2,
        )
        av0 = replace(
            _make_other(speed=3.49923494430148, is_in_junction=True),
            veh_id="av_0",
            x=1054.6536831723254,
            y=5049.1343880871445,
            angle_deg=170.35312223756577,
            vx=0.5863857111203348,
            vy=-3.4497531785932862,
            road_id=":321625750_7",
            lane_id=":321625750_7_0",
            lane_pos=0.14037022635326907,
            lane_length=8.41,
            route=("-711422949#2", "-711422949#1", "-711422949#0", "93392008#0", "93392008#1"),
            route_index=2,
        )
        lim = env._motorized_speed_limits(conn, "av_3", av3, {"av_3": av3, "av_0": av0})
        self.assertEqual(lim.source, "creep")
        self.assertEqual(lim.other_id, "av_0")
        self.assertAlmostEqual(lim.hard, 3.0, places=6)
        cmd = env.actuator.step(av3, "yield_stop", 0.0, 13.89, lim)
        self.assertTrue(cmd.feasible)
        self.assertEqual(cmd.residual, 0.0)

        # Non-conflicting topology BUT physically closing/encroaching (d_obb > 0.65, paths collide):
        # MUST fail swept-OBB check and keep occupied stop.
        av0_close = replace(
            av0,
            x=1057.3,
            y=5048.5,
            angle_deg=140.0,
            vx=2.25,
            vy=-2.68,
            speed=3.5,
            lane_pos=1.0,
        )
        lim_close = env._motorized_speed_limits(conn, "av_3", av3, {"av_3": av3, "av_0": av0_close})
        self.assertEqual(lim_close.source, "occupied")
        self.assertLess(lim_close.hard, 3.0)

        # d_obb <= 0.65 even on non-conflicting topology: MUST keep occupied stop.
        av0_near = replace(av0, x=1058.1, y=5047.0)
        lim_near = env._motorized_speed_limits(conn, "av_3", av3, {"av_3": av3, "av_0": av0_near})
        self.assertEqual(lim_near.source, "occupied")
        self.assertEqual(lim_near.hard, 0.0)

        # Conflicting topology (foe=True, link 4 in link 0's foes): MUST keep occupied stop.
        foe_link = env._static_row.junction_links["321625750"][4]
        av_foe = replace(
            av0,
            veh_id="av_foe",
            road_id=foe_link.via_lane.rsplit("_", 1)[0],
            lane_id=foe_link.via_lane,
        )
        lim_foe = env._motorized_speed_limits(conn, "av_3", av3, {"av_3": av3, "av_foe": av_foe})
        self.assertEqual(lim_foe.source, "occupied")
        self.assertEqual(lim_foe.hard, 0.0)

        # Legacy env (m2=None): MUST keep historical occupied stop bit-identically.
        legacy_env = AVCyclistParallelEnv(load_config(SOUTH_9A_CFG), backend="libsumo")
        self.addCleanup(legacy_env.close)
        legacy_env._static_row = env._static_row
        legacy_lim = legacy_env._motorized_speed_limits(conn, "av_3", av3, {"av_3": av3, "av_0": av0})
        self.assertEqual(legacy_lim.source, "occupied")
        self.assertEqual(legacy_lim.hard, 0.0)

    def test_motor_lane_segments_lane_propagation_and_continuity_fail_closed(self):
        env = AVCyclistParallelEnv(load_config(SOUTH_M2_CFG), backend="libsumo")
        self.addCleanup(env.close)
        topo = env._row_context.topology

        # (1) Real South multi-lane path on lane index 1 (must NOT collapse to lane 0).
        l1_via = ":321625750_1_1"
        l1_spec = topo.lanes[l1_via]
        l1_out = topo.lanes["93392008#0_1"]
        l0_out = topo.lanes["93392008#0_0"]
        veh_l1 = replace(
            _make_ego(speed=4.0),
            veh_id="av_l1",
            x=float(l1_spec.shape[0][0]),
            y=float(l1_spec.shape[0][1]),
            road_id=":321625750_1",
            lane_id=l1_via,
            lane_index=1,
            lane_pos=0.5,
            lane_length=float(l1_spec.length),
            is_in_junction=True,
            route=("929173018#8", "93392008#0", "93392008#1"),
            route_index=0,
        )
        segs_l1 = env._motor_lane_segments(veh_l1, topo)
        self.assertTrue(segs_l1)
        out_start = (float(l1_out.shape[0][0]), float(l1_out.shape[0][1]))
        out_end = (float(l1_out.shape[1][0]), float(l1_out.shape[1][1]))
        l0_end = (float(l0_out.shape[1][0]), float(l0_out.shape[1][1]))
        self.assertTrue(
            any(
                abs(x0 - out_start[0]) < 1e-4 and abs(y0 - out_start[1]) < 1e-4
                and abs(x1 - out_end[0]) < 1e-4 and abs(y1 - out_end[1]) < 1e-4
                for x0, y0, x1, y1, _ in segs_l1
            ),
            "Downstream lane must follow real to_lane=1, not hardcoded lane 0",
        )
        self.assertFalse(
            any(abs(x1 - l0_end[0]) < 1e-4 and abs(y1 - l0_end[1]) < 1e-4 for _, _, x1, y1, _ in segs_l1)
        )

        # (2) Synthetic counterexample: lane 1 -> lane 2 collides with other vehicle at y=0,
        # whereas hardcoded lane 0 stays far away at y=10 (would falsely return True!).
        def _lane(lid: str, eid: str, idx: int, sh: tuple[tuple[float, float], ...], length: float):
            return SimpleNamespace(lane_id=lid, edge_id=eid, index=idx, shape=sh, length=length)

        def _conn(fe: str, fl: int, te: str, tl: int, via: str = ""):
            return SimpleNamespace(from_edge=fe, from_lane=fl, to_edge=te, to_lane=tl, via=via)

        def _make_fake_topo(
            *,
            gap_m: float = 0.0,
            bad_shape: bool = False,
            missing_lane: bool = False,
            ambig_fwd: bool = False,
            ambig_back: bool = False,
            missing_link: bool = False,
            short_out: bool = False,
        ):
            out_len = 2.0 if short_out else 30.0
            lanes = {
                "e_prev_0": _lane("e_prev_0", "e_prev", 0, ((-10.0, 10.0), (0.0, 10.0)), 10.0),
                "e_prev_1": _lane("e_prev_1", "e_prev", 1, ((-10.0, 3.0), (0.0, 3.0)), 10.0),
                ":j1_0": _lane(":j1_0", ":j1", 0, ((0.0, 10.0), (4.0, 10.0)), 4.0),
                ":j1_1": _lane(":j1_1", ":j1", 1, ((0.0, 3.0), (4.0, 3.0)), 4.0),
                "e_mid_0": _lane("e_mid_0", "e_mid", 0, ((4.0, 10.0), (10.0, 10.0)), 6.0),
                "e_mid_2": _lane(
                    "e_mid_2", "e_mid", 2,
                    ((4.0 + gap_m, 3.0),) if bad_shape else ((4.0 + gap_m, 3.0), (10.0 + gap_m, 3.0)),
                    6.0,
                ),
                ":j2_2": _lane(":j2_2", ":j2", 2, ((10.0 + gap_m, 3.0), (14.0 + gap_m, 0.0)), 5.0),
                "e_out_0": _lane("e_out_0", "e_out", 0, ((10.0, 10.0), (40.0, 10.0)), 30.0),
                "e_out_2": _lane("e_out_2", "e_out", 2, ((14.0 + gap_m, 0.0), (14.0 + gap_m + out_len, 0.0)), out_len),
                "e_oth_0": _lane("e_oth_0", "e_oth", 0, ((14.0, -4.0), (14.0, 20.0)), 24.0),
            }
            if missing_lane:
                lanes.pop("e_mid_2")
            normal_conns = [
                _conn("e_prev", 0, "e_mid", 0, ":j1_0"),
                _conn("e_prev", 1, "e_mid", 2, ":j1_1"),
                _conn("e_mid", 2, "e_out", 2, ":j2_2"),
                _conn("e_mid", 0, "e_out", 0, ""),
            ]
            if ambig_fwd:
                normal_conns.append(_conn("e_mid", 2, "e_out", 1, ":j2_2"))
            if ambig_back:
                normal_conns.append(_conn("e_prev", 0, "e_mid", 2, ":j1_1"))
            int_chain = {":j1_0": (":j1_0",), ":j1_1": (":j1_1",), ":j2_2": (":j2_2",)}
            int_to_edge = {":j1_0": "e_mid", ":j1_1": "e_mid", ":j2_2": "e_out"}
            int_from_edge = {":j1_0": "e_prev", ":j1_1": "e_prev", ":j2_2": "e_mid"}
            req_map = {} if missing_link else {
                ":j1_1": SimpleNamespace(
                    from_edge="e_prev", from_lane=1, to_edge="e_mid", to_lane=2, via_chain=(":j1_1",)
                ),
                ":j2_2": SimpleNamespace(
                    from_edge="e_mid", from_lane=2, to_edge="e_out", to_lane=2, via_chain=(":j2_2",)
                ),
            }
            return SimpleNamespace(
                lanes=lanes,
                normal_connections=tuple(normal_conns),
                internal_lane_to_chain=int_chain,
                internal_lane_to_to_edge=int_to_edge,
                internal_lane_to_from_edge=int_from_edge,
                get_request_by_via=lambda via_id: req_map.get(via_id),
            )

        ego_syn = replace(
            _make_ego(speed=5.0),
            veh_id="ego_syn",
            x=2.0,
            y=3.0,
            angle_deg=90.0,
            vx=5.0,
            vy=0.0,
            road_id=":j1",
            lane_id=":j1_1",
            lane_index=1,
            lane_pos=2.0,
            lane_length=4.0,
            is_in_junction=True,
            route=("e_prev", "e_mid", "e_out"),
            route_index=0,
        )
        # Other crosses e_out_2 (y=0) at x=16 (straight-line ego stays at y=3, missing it!).
        oth_syn = replace(
            _make_other(speed=1.0, is_in_junction=False),
            veh_id="oth_syn",
            x=16.0,
            y=-1.5,
            angle_deg=0.0,
            vx=0.0,
            vy=1.0,
            road_id="e_oth",
            lane_id="e_oth_0",
            lane_pos=2.5,
            lane_length=24.0,
            route=("e_oth",),
            route_index=0,
        )
        valid_topo = _make_fake_topo()
        segs_syn = env._motor_lane_segments(ego_syn, valid_topo)
        self.assertTrue(segs_syn)
        # Must propagate backward to e_prev_1 (y=3.0) and forward to e_out_2 (y=0.0), never y=10.0.
        self.assertTrue(all(abs(y0 - 10.0) > 1e-3 and abs(y1 - 10.0) > 1e-3 for _, y0, _, y1, _ in segs_syn))
        self.assertTrue(any(abs(x0 - (-10.0)) < 1e-3 and abs(y0 - 3.0) < 1e-3 for x0, y0, _, _, _ in segs_syn))
        self.assertTrue(any(abs(x1 - 44.0) < 1e-3 and abs(y1 - 0.0) < 1e-3 for _, _, x1, y1, _ in segs_syn))
        # Path check MUST fail (returns False) because real lane 1->2 bends into oth_syn at (16, 0).
        self.assertFalse(env._moving_nonconflicting_path_clear(ego_syn, oth_syn, 5.0, valid_topo))

        # (3) Continuity and connection-uncertainty fail-closed checks: all must return [] / False.
        for label, bad_topo in (
            ("gap_0.6m", _make_fake_topo(gap_m=0.6)),
            ("bad_shape", _make_fake_topo(bad_shape=True)),
            ("missing_lane", _make_fake_topo(missing_lane=True)),
            ("ambig_fwd", _make_fake_topo(ambig_fwd=True)),
            ("missing_link", _make_fake_topo(missing_link=True)),
        ):
            with self.subTest(case=label):
                self.assertEqual(env._motor_lane_segments(ego_syn, bad_topo), [])
                self.assertFalse(env._moving_nonconflicting_path_clear(ego_syn, oth_syn, 5.0, bad_topo))

        # Ambiguous backward connection into (e_prev, e_mid, to_lane=2) -> [] / False.
        ego_mid = replace(
            ego_syn,
            x=5.0,
            y=3.0,
            road_id="e_mid",
            lane_id="e_mid_2",
            lane_index=2,
            lane_pos=1.0,
            lane_length=6.0,
            is_in_junction=False,
            route_index=1,
        )
        ambig_back_topo = _make_fake_topo(ambig_back=True)
        self.assertEqual(env._motor_lane_segments(ego_mid, ambig_back_topo), [])
        self.assertFalse(env._moving_nonconflicting_path_clear(ego_mid, oth_syn, 5.0, ambig_back_topo))

        # Route pair mismatch -> [].
        ego_bad_route = replace(ego_syn, route=("e_prev", "e_wrong", "e_out"))
        self.assertEqual(env._motor_lane_segments(ego_bad_route, valid_topo), [])
        self.assertFalse(env._moving_nonconflicting_path_clear(ego_bad_route, oth_syn, 5.0, valid_topo))

        # Truncated polyline shorter than horizon p + v * 2.5 -> False (fails closed).
        short_topo = _make_fake_topo(short_out=True)
        oth_tangent = replace(oth_syn, x=16.0, y=3.0, vx=0.0, vy=0.0, speed=0.0)
        self.assertFalse(env._moving_nonconflicting_path_clear(ego_syn, oth_tangent, 8.0, short_topo))

    def test_smooth_yield_alpha_m2_validation_and_immediate_brake(self):
        # M2 rejects smooth_yield_alpha != 1.0 across all modes (off / shadow / enforce).
        for mode in ("off", "shadow", "enforce"):
            for bad_alpha in (0.5, 0.1, 0.05, 1.2):
                cfg = load_config(SOUTH_M2_CFG)
                cfg["action"]["m2"]["mode"] = mode
                cfg["action"]["smooth_yield_alpha"] = bad_alpha
                with self.subTest(mode=mode, bad_alpha=bad_alpha):
                    with self.assertRaisesRegex(ValueError, "smooth_yield_alpha"):
                        AVCyclistParallelEnv(cfg, backend="libsumo")

        # M2 accepts smooth_yield_alpha == 1.0.
        ok_cfg = load_config(SOUTH_M2_CFG)
        ok_cfg["action"]["smooth_yield_alpha"] = 1.0
        env = AVCyclistParallelEnv(ok_cfg, backend="libsumo")
        self.addCleanup(env.close)
        self.assertEqual(env.smooth_yield_alpha, 1.0)

        # Legacy configs without m2 still allow smooth_yield_alpha < 1.0.
        for base_path in (SOUTH_BASE_CFG, SOUTH_9A_CFG):
            for alpha in (0.5, 0.1):
                cfg = copy.deepcopy(load_config(base_path))
                cfg["action"]["smooth_yield_alpha"] = alpha
                legacy_env = AVCyclistParallelEnv(cfg, backend="libsumo")
                try:
                    self.assertAlmostEqual(legacy_env.smooth_yield_alpha, alpha)
                    # Documented legacy math: min(raw_target_speed, ...) cancels alpha < 1.0 from +2.3.
                    car = _make_ego(speed=10.0)
                    cmd = legacy_env.actuator.step(car, "yield_stop", 2.3, 13.89)
                    self.assertAlmostEqual(cmd.speed, 10.0 - 3.5 * legacy_env.sim_step_length, places=9)
                finally:
                    legacy_env.close()

        # smooth_yield_alpha == 1.0 gives immediate -3.5 m/s^2 yield_stop from +2.3 m/s^2.
        car = _make_ego(speed=10.0)
        cmd = env.actuator.step(car, "yield_stop", 2.3, 13.89)
        self.assertTrue(cmd.feasible)
        self.assertAlmostEqual((cmd.speed - car.speed) / env.sim_step_length, -3.5, places=9)


if __name__ == "__main__":
    unittest.main()
