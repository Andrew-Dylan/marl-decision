"""Unit tests for Option 1: stationary-obstacle OBB TTC check in Section 5 occ corridor."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import (
    VehicleState,
    _obb_ttc_raw,
    compute_obb_distance,
    compute_obb_ttc,
)
from marl_decision.utils.config import load_config

EGO = "av_ego"
OTHER = "av_other"


def _make_stub_conn() -> SimpleNamespace:
    api = SimpleNamespace(
        getLeader=lambda *_: None,
        getJunctionFoes=lambda *_: (),
    )
    return SimpleNamespace(vehicle=api)


def _make_env(
    cfg_name: str = "south_9a.yaml",
    *,
    occ_stationary_ttc_speed_mps: float | None = None,
) -> AVCyclistParallelEnv:
    cfg = load_config(REPO_ROOT / "configs/env" / cfg_name)
    if occ_stationary_ttc_speed_mps is not None:
        cfg.setdefault("action", {})["occ_stationary_ttc_speed_mps"] = occ_stationary_ttc_speed_mps
    return AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=REPO_ROOT)


def _make_ego(
    *,
    speed: float = 12.0,
    allowed_speed: float = 13.02,
    dist_to_junction: float = 12.0,
    is_in_junction: bool = False,
) -> VehicleState:
    return VehicleState(
        EGO,
        0.0,
        0.0,
        speed=speed,
        angle_deg=0.0,
        is_av=True,
        length=5.0,
        width=1.8,
        allowed_speed=allowed_speed,
        max_speed=allowed_speed,
        dist_to_junction=dist_to_junction,
        is_in_junction=is_in_junction,
    )


def _make_other(
    *,
    x: float = 2.85,
    y: float = 18.0,
    speed: float = 1.5,
    angle_deg: float = 45.0,
    is_in_junction: bool = True,
) -> VehicleState:
    return VehicleState(
        OTHER,
        x,
        y,
        speed=speed,
        angle_deg=angle_deg,
        is_av=True,
        length=5.0,
        width=1.8,
        is_in_junction=is_in_junction,
    )


def _stationary_ttc(ego: VehicleState, other: VehicleState) -> float:
    return _obb_ttc_raw(
        ego.x,
        ego.y,
        ego.vx if ego.vx is not None else ego.speed * ego._ux,
        ego.vy if ego.vy is not None else ego.speed * ego._uy,
        ego._ux,
        ego._uy,
        ego._hl,
        ego._hw,
        ego._radius,
        other.x,
        other.y,
        0.0,
        0.0,
        other._ux,
        other._uy,
        other._hl,
        other._hw,
        other._radius,
        0.175,
        3.2,
    )


def _motor_cap(
    env: AVCyclistParallelEnv,
    ego: VehicleState,
    other: VehicleState,
) -> float:
    return env._motorized_safe_speed_cap(
        _make_stub_conn(),
        EGO,
        ego,
        {EGO: ego, OTHER: other},
    )


class TestFixOccCorridorStationaryTtc(unittest.TestCase):
    def test_yaml_configs_default_to_2_5_mps(self) -> None:
        for cfg_name in ("south_7a.yaml", "south_9a.yaml"):
            env = _make_env(cfg_name)
            try:
                self.assertEqual(env.occ_stationary_ttc_speed_mps, 2.5)
            finally:
                env.close()

    def test_a_slow_and_stationary_angled_diverging_vehicle_triggers_cap(self) -> None:
        env = _make_env()
        try:
            ego = _make_ego()
            # Slow angled diverging foe in outer corridor (rel_lat = -2.85 m, |rel_lat| in (2.2, 3.6]):
            # constant-velocity TTC misses its overhanging rear-left corner, stationary TTC hits it.
            other_slow = _make_other(x=2.85, y=18.0, speed=1.5, angle_deg=45.0)
            self.assertGreaterEqual(compute_obb_distance(ego, other_slow), 2.2)
            self.assertGreaterEqual(compute_obb_ttc(ego, other_slow, margin=0.35, horizon=3.2), 3.0)
            self.assertLess(_stationary_ttc(ego, other_slow), 3.0)

            cap_slow = _motor_cap(env, ego, other_slow)
            self.assertLess(cap_slow, ego.allowed_speed)

            # Stationary angled diverging foe in the same pose also caps speed below free speed.
            other_stat = _make_other(x=2.85, y=18.0, speed=0.0, angle_deg=45.0)
            self.assertLess(_stationary_ttc(ego, other_stat), 3.0)
            cap_stat = _motor_cap(env, ego, other_stat)
            self.assertLess(cap_stat, ego.allowed_speed)
            self.assertAlmostEqual(cap_slow, cap_stat, places=9)
        finally:
            env.close()

    def test_b_continuing_through_vehicle_keeps_free_speed(self) -> None:
        env = _make_env()
        try:
            ego = _make_ego()
            # Fast diverging foe (speed >= 2.5) clears ego's swept path under constant velocity.
            other_fast_div = _make_other(x=2.85, y=18.0, speed=3.5, angle_deg=45.0)
            self.assertGreaterEqual(
                compute_obb_ttc(ego, other_fast_div, margin=0.35, horizon=3.2), 3.0
            )
            self.assertLess(_stationary_ttc(ego, other_fast_div), 3.0)
            self.assertAlmostEqual(_motor_cap(env, ego, other_fast_div), ego.allowed_speed, places=9)

            # Fast continuing-through cross vehicle moving out of ego's swept path (speed >= 2.5).
            other_cross_clear = _make_other(x=2.85, y=18.0, speed=8.0, angle_deg=90.0)
            self.assertGreaterEqual(
                compute_obb_ttc(ego, other_cross_clear, margin=0.35, horizon=3.2), 3.0
            )
            self.assertLess(_stationary_ttc(ego, other_cross_clear), 3.0)
            self.assertAlmostEqual(
                _motor_cap(env, ego, other_cross_clear), ego.allowed_speed, places=9
            )
        finally:
            env.close()

    def test_c_parallel_adjacent_lane_no_conflict_keeps_free_speed(self) -> None:
        env = _make_env()
        try:
            ego = _make_ego()
            # Truly parallel slow vehicle in adjacent lane (rel_lat = -3.5 m, heading = 0 deg).
            other_parallel = _make_other(x=3.5, y=18.0, speed=1.0, angle_deg=0.0)
            self.assertGreaterEqual(_stationary_ttc(ego, other_parallel), 3.0)
            self.assertAlmostEqual(_motor_cap(env, ego, other_parallel), ego.allowed_speed, places=9)

            # Mildly angled non-overlapping adjacent lane (cos_dt <= 0.94 so it reaches the
            # in_occ_corridor stationary OBB check, where TTC stays >= 3.0).
            other_angled_clear = _make_other(x=3.5, y=18.0, speed=1.0, angle_deg=25.0)
            self.assertLessEqual(other_angled_clear._uy, 0.94)
            self.assertGreaterEqual(compute_obb_distance(ego, other_angled_clear), 2.2)
            self.assertGreaterEqual(_stationary_ttc(ego, other_angled_clear), 3.0)
            self.assertAlmostEqual(
                _motor_cap(env, ego, other_angled_clear), ego.allowed_speed, places=9
            )
        finally:
            env.close()

    def test_d_deadlock_and_recovery_release_cleanly(self) -> None:
        env = _make_env()
        try:
            ego_moving = _make_ego()
            # Obstacle first hangs into ego's swept path -> capped.
            blocked = _make_other(x=2.85, y=18.0, speed=0.5, angle_deg=45.0)
            self.assertLess(_motor_cap(env, ego_moving, blocked), ego_moving.allowed_speed)

            # Once obstacle moves out of the swept path (still inside junction, still slow),
            # motor_cap releases back to free speed.
            cleared_laterally = _make_other(x=3.55, y=18.0, speed=0.5, angle_deg=25.0)
            self.assertGreaterEqual(_stationary_ttc(ego_moving, cleared_laterally), 3.0)
            self.assertAlmostEqual(
                _motor_cap(env, ego_moving, cleared_laterally), ego_moving.allowed_speed, places=9
            )

            # Once obstacle exits the junction, motor_cap also releases cleanly.
            exited_junction = _make_other(
                x=2.85, y=18.0, speed=0.5, angle_deg=45.0, is_in_junction=False
            )
            self.assertAlmostEqual(
                _motor_cap(env, ego_moving, exited_junction), ego_moving.allowed_speed, places=9
            )

            # Stopped upstream obstacle behind ego is ignored.
            upstream_stopped = _make_other(
                x=0.0, y=-10.0, speed=0.0, angle_deg=0.0, is_in_junction=False
            )
            self.assertAlmostEqual(
                _motor_cap(env, ego_moving, upstream_stopped), ego_moving.allowed_speed, places=9
            )

            # Stopped ego with a stopped vehicle outside its swept path stays uncapped.
            ego_stopped = _make_ego(speed=0.0, is_in_junction=True)
            other_stopped_clear = _make_other(x=3.55, y=18.0, speed=0.0, angle_deg=25.0)
            self.assertAlmostEqual(
                _motor_cap(env, ego_stopped, other_stopped_clear), ego_stopped.allowed_speed, places=9
            )
        finally:
            env.close()

    def test_e_threshold_boundary_and_parameterization(self) -> None:
        ego = _make_ego()

        env_default = _make_env()
        try:
            other_below = _make_other(x=2.85, y=18.0, speed=2.49, angle_deg=45.0)
            other_at = _make_other(x=2.85, y=18.0, speed=2.50, angle_deg=45.0)
            self.assertGreaterEqual(compute_obb_ttc(ego, other_below, margin=0.35, horizon=3.2), 3.0)
            self.assertGreaterEqual(compute_obb_ttc(ego, other_at, margin=0.35, horizon=3.2), 3.0)
            self.assertLess(_motor_cap(env_default, ego, other_below), ego.allowed_speed)
            self.assertAlmostEqual(_motor_cap(env_default, ego, other_at), ego.allowed_speed, places=9)
        finally:
            env_default.close()

        # Disabled via 0.0 (and negative clamped to 0.0).
        for disabled_val in (0.0, -1.0):
            env_off = _make_env(occ_stationary_ttc_speed_mps=disabled_val)
            try:
                self.assertEqual(env_off.occ_stationary_ttc_speed_mps, 0.0)
                other_slow = _make_other(x=3.25, y=24.0, speed=0.5, angle_deg=45.0)
                self.assertGreaterEqual(compute_obb_distance(ego, other_slow), 2.2)
                self.assertGreaterEqual(
                    compute_obb_ttc(ego, other_slow, margin=0.35, horizon=3.2), 3.0
                )
                self.assertLess(_stationary_ttc(ego, other_slow), 3.0)
                self.assertAlmostEqual(
                    _motor_cap(env_off, ego, other_slow), ego.allowed_speed, places=9
                )

                # Existing d_obb < 2.2 proximity trigger remains active when stationary check is off.
                other_close = _make_other(x=2.85, y=6.0, speed=0.5, angle_deg=45.0)
                self.assertLess(compute_obb_distance(ego, other_close), 2.2)
                self.assertLess(_motor_cap(env_off, ego, other_close), ego.allowed_speed)
            finally:
                env_off.close()

        # Custom threshold 4.0 m/s.
        env_custom = _make_env(occ_stationary_ttc_speed_mps=4.0)
        try:
            self.assertEqual(env_custom.occ_stationary_ttc_speed_mps, 4.0)
            other_3_5 = _make_other(x=2.85, y=18.0, speed=3.5, angle_deg=45.0)
            other_4_0 = _make_other(x=2.85, y=18.0, speed=4.0, angle_deg=45.0)
            self.assertGreaterEqual(compute_obb_ttc(ego, other_3_5, margin=0.35, horizon=3.2), 3.0)
            self.assertGreaterEqual(compute_obb_ttc(ego, other_4_0, margin=0.35, horizon=3.2), 3.0)
            self.assertLess(_motor_cap(env_custom, ego, other_3_5), ego.allowed_speed)
            self.assertAlmostEqual(_motor_cap(env_custom, ego, other_4_0), ego.allowed_speed, places=9)
        finally:
            env_custom.close()


if __name__ == "__main__":
    unittest.main()
