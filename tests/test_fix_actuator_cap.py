"""Regression tests ensuring post-cap jerk smoothing never exceeds active safety speed caps."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import (
    _GREEN_OR_OFF_TLS_STATES,
    SimSnapshot,
    VehicleState,
)
from marl_decision.utils.config import load_config

EGO = "av_0"


def _make_conn(sent: list[float]) -> SimpleNamespace:
    api = SimpleNamespace(
        getIDList=lambda: [EGO],
        getLeader=lambda *_: None,
        getJunctionFoes=lambda *_: (),
        setSpeed=lambda _aid, speed: sent.append(float(speed)),
    )
    return SimpleNamespace(vehicle=api)


def _make_snapshot(
    signal: str,
    *,
    speed: float = 5.0,
    accel: float = 0.0,
    tls_dist: float = 6.26,
    dist_to_junction: float = 6.26,
    allowed_speed: float = 13.89,
    is_in_junction: bool = False,
) -> SimSnapshot:
    car = VehicleState(
        EGO,
        0.0,
        0.0,
        speed=speed,
        is_av=True,
        accel=accel,
        tls_state=signal,
        tls_is_green_or_none=signal in _GREEN_OR_OFF_TLS_STATES,
        tls_dist=tls_dist,
        dist_to_junction=dist_to_junction,
        allowed_speed=allowed_speed,
        is_in_junction=is_in_junction,
    )
    return SimSnapshot(sim_time=0.0, vehicles={EGO: car})


class TestFixActuatorCap(unittest.TestCase):
    def test_red_light_cap_not_exceeded_across_configs_and_prev_accels(self) -> None:
        # Mirrors scripts/analysis/inspect_south_contracts.py: cap = sqrt(2 * 2.0 * (6.26 - 0.5)) = 4.8
        for cfg_name in ("south_7a.yaml", "south_9a.yaml"):
            cfg = load_config(REPO_ROOT / "configs/env" / cfg_name)
            env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)
            try:
                for prev_accel in (0.0, 1.0, 2.0):
                    snap = _make_snapshot("r", speed=5.0, accel=prev_accel, tls_dist=6.26)
                    car = snap.vehicles[EGO]
                    mask = env.get_action_mask(EGO, snap)
                    self.assertTrue(env._needs_red_light_stop(car))
                    cap = env._red_light_safe_speed(car)
                    self.assertAlmostEqual(cap, 4.8, places=9)

                    actions_to_check = [env._decel_idx]
                    if env._mild_decel_idx is not None:
                        actions_to_check.append(env._mild_decel_idx)
                    for action in actions_to_check:
                        self.assertTrue(bool(mask[action]))
                        sent: list[float] = []
                        env._prev_cmd_accel[EGO] = prev_accel
                        env._apply_rl_substep_actions(
                            _make_conn(sent), [EGO], {EGO: action}, snap.vehicles, {EGO: mask}, 0
                        )
                        self.assertEqual(len(sent), 1)
                        self.assertGreaterEqual(sent[0], 0.0)
                        self.assertLessEqual(
                            sent[0],
                            cap + 1e-12,
                            f"{cfg_name} prev_a={prev_accel} act={action}: sent {sent[0]} > cap {cap}",
                        )
                        self.assertAlmostEqual(sent[0], cap, places=9)
                        expected_accel = (sent[0] - 5.0) / float(env.sim_step_length)
                        self.assertAlmostEqual(env._prev_cmd_accel[EGO], expected_accel, places=9)
            finally:
                env.close()

    def test_red_light_creep_envelope_not_exceeded(self) -> None:
        cfg = load_config(REPO_ROOT / "configs/env/south_9a.yaml")
        env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)
        try:
            # speed=4.64 < safe_v - 0.15 = 4.65 so _needs_red_light_stop is False,
            # exercising the continuous red-light creep envelope branch.
            snap = _make_snapshot("r", speed=4.64, accel=2.5, tls_dist=6.26)
            car = snap.vehicles[EGO]
            self.assertFalse(env._needs_red_light_stop(car))
            cap = env._red_light_safe_speed(car)
            self.assertAlmostEqual(cap, 4.8, places=9)

            mask = env.get_action_mask(EGO, snap)
            sent: list[float] = []
            env._prev_cmd_accel[EGO] = 2.5
            env._apply_rl_substep_actions(
                _make_conn(sent), [EGO], {EGO: env._accel_idx}, snap.vehicles, {EGO: mask}, 0
            )
            self.assertEqual(len(sent), 1)
            self.assertLessEqual(sent[0], cap + 1e-12)
            self.assertAlmostEqual(sent[0], cap, places=9)
            self.assertAlmostEqual(
                env._prev_cmd_accel[EGO],
                (sent[0] - 4.64) / float(env.sim_step_length),
                places=9,
            )
        finally:
            env.close()

    def test_motor_cap_not_exceeded_with_high_prev_accel(self) -> None:
        for cfg_name in ("south_7a.yaml", "south_9a.yaml"):
            cfg = load_config(REPO_ROOT / "configs/env" / cfg_name)
            env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)
            try:
                snap = _make_snapshot("G", speed=5.0, accel=1.5, tls_dist=30.0)
                mask = env.get_action_mask(EGO, snap)
                motor_cap = 4.8
                with patch.object(env, "_motorized_safe_speed_cap", return_value=motor_cap):
                    for action in (env._keep_idx, env._decel_idx, env._accel_idx):
                        sent: list[float] = []
                        env._prev_cmd_accel[EGO] = 1.5
                        env._apply_rl_substep_actions(
                            _make_conn(sent), [EGO], {EGO: action}, snap.vehicles, {EGO: mask}, 0
                        )
                        self.assertEqual(len(sent), 1)
                        self.assertLessEqual(sent[0], motor_cap + 1e-12)
                        self.assertAlmostEqual(sent[0], motor_cap, places=9)
                        self.assertAlmostEqual(
                            env._prev_cmd_accel[EGO],
                            (sent[0] - 5.0) / float(env.sim_step_length),
                            places=9,
                        )
            finally:
                env.close()

    def test_combined_motor_and_red_caps_bind_to_minimum(self) -> None:
        for smooth_red_light in (True, False):
            cfg = load_config(REPO_ROOT / "configs/env/south_9a.yaml")
            cfg["action"]["smooth_red_light"] = smooth_red_light
            env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)
            try:
                snap = _make_snapshot("r", speed=5.0, accel=1.0, tls_dist=6.26)
                car = snap.vehicles[EGO]
                red_cap = env._red_light_safe_speed(car)
                mask = env.get_action_mask(EGO, snap)
                self.assertTrue(env._needs_red_light_stop(car))

                for motor_cap in (red_cap - 0.15, red_cap + 0.15):
                    expected_cap = min(motor_cap, red_cap)
                    with patch.object(env, "_motorized_safe_speed_cap", return_value=motor_cap):
                        # Check both braking (decel) and unmasked non-braking (keep) actions
                        for action in (env._decel_idx, env._keep_idx):
                            sent: list[float] = []
                            env._prev_cmd_accel[EGO] = 1.0
                            env._apply_rl_substep_actions(
                                _make_conn(sent), [EGO], {EGO: action}, snap.vehicles, {EGO: mask}, 0
                            )
                            self.assertEqual(len(sent), 1)
                            self.assertGreaterEqual(sent[0], 0.0)
                            self.assertLessEqual(
                                sent[0],
                                expected_cap + 1e-12,
                                f"smooth={smooth_red_light} motor={motor_cap} red={red_cap} act={action}",
                            )
                            self.assertAlmostEqual(
                                env._prev_cmd_accel[EGO],
                                (sent[0] - 5.0) / float(env.sim_step_length),
                                places=9,
                            )
            finally:
                env.close()

    def test_yield_action_and_open_road_smooth_decel(self) -> None:
        for cfg_name in ("south_7a.yaml", "south_9a.yaml"):
            cfg = load_config(REPO_ROOT / "configs/env" / cfg_name)
            env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)
            try:
                dt = float(env.sim_step_length)
                snap = _make_snapshot("G", speed=5.0, accel=1.0, tls_dist=30.0)
                mask = env.get_action_mask(EGO, snap)

                # yield_stop on open road executes full yield_decel without upward jerk smoothing
                sent_y: list[float] = []
                env._prev_cmd_accel[EGO] = 1.0
                env._apply_rl_substep_actions(
                    _make_conn(sent_y), [EGO], {EGO: env._yield_idx}, snap.vehicles, {EGO: mask}, 0
                )
                expected_y = max(0.0, 5.0 + float(env.yield_decel) * dt)
                self.assertAlmostEqual(sent_y[0], expected_y, places=9)
                self.assertAlmostEqual(env._prev_cmd_accel[EGO], (expected_y - 5.0) / dt, places=9)

                # yield_stop under tighter motor_cap obeys motor_cap
                sent_yc: list[float] = []
                env._prev_cmd_accel[EGO] = 1.0
                with patch.object(env, "_motorized_safe_speed_cap", return_value=4.5):
                    env._apply_rl_substep_actions(
                        _make_conn(sent_yc), [EGO], {EGO: env._yield_idx}, snap.vehicles, {EGO: mask}, 0
                    )
                self.assertAlmostEqual(sent_yc[0], 4.5, places=9)

                # Open-road decel with no binding hard cap still applies post-cap jerk smoothing
                sent_d: list[float] = []
                env._prev_cmd_accel[EGO] = 1.0
                env._apply_rl_substep_actions(
                    _make_conn(sent_d), [EGO], {EGO: env._decel_idx}, snap.vehicles, {EGO: mask}, 0
                )
                expected_d = 5.0 + (1.0 - 1.15 * float(env.max_jerk_mps3) * dt) * dt
                self.assertGreater(sent_d[0], 5.0)
                self.assertAlmostEqual(sent_d[0], expected_d, places=9)
                self.assertAlmostEqual(env._prev_cmd_accel[EGO], (expected_d - 5.0) / dt, places=9)
            finally:
                env.close()

    def test_edge_cases_high_v0_zero_cap_zero_dt_and_speed_limit_ramp(self) -> None:
        cfg = load_config(REPO_ROOT / "configs/env/south_9a.yaml")
        env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)
        try:
            # 1) v0 far above hard_cap with large dt (so raw a_post = -1.6 > -3.4)
            snap_fast = _make_snapshot("G", speed=10.0, accel=1.0, tls_dist=30.0)
            mask = env.get_action_mask(EGO, snap_fast)
            env.sim_step_length = 5.0
            env._prev_cmd_accel[EGO] = 1.0
            sent_big_dt: list[float] = []
            with patch.object(env, "_motorized_safe_speed_cap", return_value=2.0):
                env._apply_rl_substep_actions(
                    _make_conn(sent_big_dt), [EGO], {EGO: env._decel_idx}, snap_fast.vehicles, {EGO: mask}, 0
                )
            self.assertAlmostEqual(sent_big_dt[0], 2.0, places=9)
            self.assertAlmostEqual(env._prev_cmd_accel[EGO], -1.6, places=9)

            # 2) zero hard_cap always commands 0.0
            env.sim_step_length = 0.1
            env._prev_cmd_accel[EGO] = 2.0
            sent_zero: list[float] = []
            with patch.object(env, "_motorized_safe_speed_cap", return_value=0.0):
                env._apply_rl_substep_actions(
                    _make_conn(sent_zero), [EGO], {EGO: env._keep_idx}, snap_fast.vehicles, {EGO: mask}, 0
                )
            self.assertEqual(sent_zero[0], 0.0)
            self.assertAlmostEqual(env._prev_cmd_accel[EGO], -100.0, places=9)

            # 3) dt <= 1e-6 still enforces hard_cap and avoids division by zero
            env.sim_step_length = 0.0
            env._prev_cmd_accel[EGO] = 1.23
            sent_dt0: list[float] = []
            with patch.object(env, "_motorized_safe_speed_cap", return_value=3.0):
                env._apply_rl_substep_actions(
                    _make_conn(sent_dt0), [EGO], {EGO: env._keep_idx}, snap_fast.vehicles, {EGO: mask}, 0
                )
            self.assertAlmostEqual(sent_dt0[0], 3.0, places=9)
            self.assertAlmostEqual(env._prev_cmd_accel[EGO], 1.23, places=9)

            # 4) Smooth internal-lane ramp when v0 > raw_max_v must not creep above v0 - 2.2 * dt
            env.sim_step_length = 0.1
            env.motorized_row_guard = False
            snap_junc = _make_snapshot("G", speed=10.0, accel=1.0, allowed_speed=6.0, is_in_junction=True)
            env._prev_cmd_accel[EGO] = 1.0
            sent_ramp: list[float] = []
            env._apply_rl_substep_actions(
                _make_conn(sent_ramp), [EGO], {EGO: env._keep_idx}, snap_junc.vehicles, {EGO: mask}, 0
            )
            self.assertAlmostEqual(sent_ramp[0], 9.78, places=9)

            # 5) Open-road decel near max_v must not creep above max_v
            snap_lim = _make_snapshot("G", speed=13.85, accel=1.0, allowed_speed=13.89)
            env._prev_cmd_accel[EGO] = 1.0
            sent_lim: list[float] = []
            env._apply_rl_substep_actions(
                _make_conn(sent_lim), [EGO], {EGO: env._decel_idx}, snap_lim.vehicles, {EGO: mask}, 0
            )
            self.assertLessEqual(sent_lim[0], 13.89 + 1e-12)
            self.assertAlmostEqual(sent_lim[0], 13.89, places=9)

            # 6) Non-smooth mode with motorized_row_guard=False neither slams decel nor creeps up
            env.smooth_red_light = False
            env._prev_cmd_accel[EGO] = 1.0
            sent_ns: list[float] = []
            env._apply_rl_substep_actions(
                _make_conn(sent_ns), [EGO], {EGO: env._decel_idx}, snap_junc.vehicles, {EGO: mask}, 0
            )
            self.assertAlmostEqual(sent_ns[0], 9.86, places=9)
        finally:
            env.close()

    def test_setspeed_failure_preserves_prev_cmd_accel_and_next_green_keep(self) -> None:
        cfg = load_config(REPO_ROOT / "configs/env/south_9a.yaml")
        env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)
        try:
            dt = float(env.sim_step_length)
            red_snap = _make_snapshot("r", speed=5.0, accel=1.0, tls_dist=6.26)
            red_mask = env.get_action_mask(EGO, red_snap)
            green_snap = _make_snapshot("G", speed=5.0, accel=1.0, tls_dist=30.0)
            green_mask = env.get_action_mask(EGO, green_snap)

            def _raise_speed(_aid: str, _speed: float) -> None:
                raise RuntimeError("TraCI command failed")

            fail_conn = SimpleNamespace(
                vehicle=SimpleNamespace(
                    getIDList=lambda: [EGO],
                    getLeader=lambda *_: None,
                    getJunctionFoes=lambda *_: (),
                    setSpeed=_raise_speed,
                )
            )
            env._prev_cmd_accel[EGO] = 1.0
            env._apply_rl_substep_actions(
                fail_conn, [EGO], {EGO: env._decel_idx}, red_snap.vehicles, {EGO: red_mask}, 0
            )
            self.assertAlmostEqual(env._prev_cmd_accel[EGO], 1.0, places=9)
            self.assertEqual(env._speed_cmd_failures, 1)
            expected_reason = "RuntimeError: TraCI command failed"
            self.assertEqual(env._speed_cmd_failure_reasons, {expected_reason: 1})
            self.assertEqual(env._last_speed_cmd_error, expected_reason)

            # Next green keep substep must match a clean control env with prev_cmd_accel=1.0
            sent_after: list[float] = []
            env._apply_rl_substep_actions(
                _make_conn(sent_after), [EGO], {EGO: env._keep_idx}, green_snap.vehicles, {EGO: green_mask}, 0
            )
            ctrl_env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)
            try:
                sent_ctrl: list[float] = []
                ctrl_env._prev_cmd_accel[EGO] = 1.0
                ctrl_env._apply_rl_substep_actions(
                    _make_conn(sent_ctrl), [EGO], {EGO: ctrl_env._keep_idx}, green_snap.vehicles, {EGO: green_mask}, 0
                )
                self.assertEqual(ctrl_env._speed_cmd_failures, 0)
                self.assertEqual(ctrl_env._speed_cmd_failure_reasons, {})
                self.assertIsNone(ctrl_env._last_speed_cmd_error)
            finally:
                ctrl_env.close()

            self.assertEqual(len(sent_after), 1)
            self.assertAlmostEqual(sent_after[0], 5.08505, places=9)
            self.assertAlmostEqual(sent_after[0], sent_ctrl[0], places=12)
            self.assertAlmostEqual(env._prev_cmd_accel[EGO], (sent_after[0] - 5.0) / dt, places=9)
            # Succeeding command leaves failure counters unchanged
            self.assertEqual(env._speed_cmd_failures, 1)
            self.assertEqual(env._speed_cmd_failure_reasons, {expected_reason: 1})
        finally:
            env.close()

    def test_setspeed_first_command_failure_leaves_prev_cmd_accel_absent(self) -> None:
        cfg = load_config(REPO_ROOT / "configs/env/south_9a.yaml")
        env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)
        try:
            snap = _make_snapshot("r", speed=5.0, accel=1.0, tls_dist=6.26)
            mask = env.get_action_mask(EGO, snap)
            self.assertNotIn(EGO, env._prev_cmd_accel)

            def _raise_empty(_aid: str, _speed: float) -> None:
                raise ValueError()

            fail_conn = SimpleNamespace(
                vehicle=SimpleNamespace(
                    getIDList=lambda: [EGO],
                    getLeader=lambda *_: None,
                    getJunctionFoes=lambda *_: (),
                    setSpeed=_raise_empty,
                )
            )
            env._apply_rl_substep_actions(
                fail_conn, [EGO], {EGO: env._decel_idx}, snap.vehicles, {EGO: mask}, 0
            )
            self.assertNotIn(EGO, env._prev_cmd_accel)
            self.assertEqual(env._speed_cmd_failures, 1)
            self.assertEqual(env._speed_cmd_failure_reasons, {"ValueError": 1})
            self.assertEqual(env._last_speed_cmd_error, "ValueError")
        finally:
            env.close()

    def test_setspeed_failure_counters_cleared_on_reset_and_zero_on_success(self) -> None:
        cfg = load_config(REPO_ROOT / "configs/env/south_9a.yaml")
        env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)
        try:
            # Normal succeeding command keeps failure count at zero and updates _prev_cmd_accel
            snap = _make_snapshot("G", speed=5.0, accel=1.0, tls_dist=30.0)
            mask = env.get_action_mask(EGO, snap)
            sent: list[float] = []
            env._apply_rl_substep_actions(
                _make_conn(sent), [EGO], {EGO: env._accel_idx}, snap.vehicles, {EGO: mask}, 0
            )
            self.assertEqual(len(sent), 1)
            self.assertEqual(env._speed_cmd_failures, 0)
            self.assertEqual(env._speed_cmd_failure_reasons, {})
            self.assertIsNone(env._last_speed_cmd_error)
            self.assertAlmostEqual(
                env._prev_cmd_accel[EGO], (sent[0] - 5.0) / float(env.sim_step_length), places=9
            )

            # Inject failure state and confirm reset() clears counters, reasons, and _prev_cmd_accel
            env._speed_cmd_failures = 3
            env._speed_cmd_failure_reasons = {"RuntimeError: boom": 2, "ValueError": 1}
            env._last_speed_cmd_error = "ValueError"
            env.mode = "online"
            env._route_path = None
            fake_conn = SimpleNamespace(
                simulation=SimpleNamespace(getDepartedIDList=lambda: ()),
                vehicle=SimpleNamespace(getIDList=lambda: ()),
            )
            with (
                patch.object(env, "_ensure_network_loaded"),
                patch.object(env._backend, "close"),
                patch.object(env._backend, "start", return_value=fake_conn),
                patch.object(env._backend, "randomize_tls_phases"),
                patch.object(env._backend, "step"),
                patch(
                    "marl_decision.envs.av_cyclist_env.collect_snapshot",
                    return_value=SimSnapshot(sim_time=0.0, vehicles={}),
                ),
            ):
                env.reset(seed=7)

            self.assertEqual(env._speed_cmd_failures, 0)
            self.assertEqual(env._speed_cmd_failure_reasons, {})
            self.assertIsNone(env._last_speed_cmd_error)
            self.assertEqual(env._prev_cmd_accel, {})
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
