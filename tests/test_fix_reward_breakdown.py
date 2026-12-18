"""Unit tests ensuring RewardBreakdown exposes the smooth penalty term."""

from __future__ import annotations

from pathlib import Path
import unittest

from marl_decision.envs.observation import (
    CollisionRecord,
    SimSnapshot,
    VehicleState,
)
from marl_decision.envs.reward import RewardBreakdown, RewardCalculator, RewardConfig
from marl_decision.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
EGO = "av_0"
SUM_FIELDS = (
    "collision",
    "ttc",
    "efficiency",
    "progress",
    "goal",
    "idle",
    "cyclist_comfort",
    "smooth",
)


def _assert_breakdown_exact(
    test: unittest.TestCase,
    bd: RewardBreakdown,
    reward_scale: float,
) -> None:
    d = bd.to_dict()
    test.assertIn("smooth", d)
    test.assertEqual(d["smooth"], bd.smooth)
    expected_keys = set(SUM_FIELDS) | {"min_ttc", "total"}
    test.assertEqual(set(d.keys()), expected_keys)
    raw_from_attrs = (
        bd.collision
        + bd.ttc
        + bd.efficiency
        + bd.progress
        + bd.goal
        + bd.idle
        + bd.cyclist_comfort
        + bd.smooth
    )
    raw_from_dict = sum(d[k] for k in SUM_FIELDS)
    test.assertAlmostEqual(bd.total, reward_scale * raw_from_attrs, delta=1e-12)
    test.assertAlmostEqual(d["total"], reward_scale * raw_from_dict, delta=1e-12)


class TestRewardBreakdownSmooth(unittest.TestCase):
    def _south_reward_config(self) -> RewardConfig:
        cfg = load_config(REPO_ROOT / "configs/env/south_9a.yaml")
        return RewardConfig.from_dict(
            cfg["reward"],
            max_speed=float(cfg["action"]["max_speed"]),
            cyclist_vclass=str(cfg["observation"]["cyclist_vclass"]),
        )

    def test_zero_penalty_default_has_zero_smooth(self) -> None:
        empty = RewardBreakdown()
        self.assertEqual(empty.smooth, 0.0)
        self.assertEqual(empty.to_dict()["smooth"], 0.0)

        default_cfg = RewardConfig()
        rc = RewardCalculator(default_cfg)

        # Empty substeps
        rewards, breakdowns = rc.compute_step_rewards([EGO], [])
        self.assertEqual(rewards[EGO], 0.0)
        self.assertEqual(breakdowns[EGO].smooth, 0.0)
        _assert_breakdown_exact(self, breakdowns[EGO], default_cfg.reward_scale)

        # Waiting-to-spawn dummy state
        waiting = rc.compute_agent_reward(EGO, SimSnapshot(sim_time=0.0, vehicles={}))
        self.assertEqual(waiting.smooth, 0.0)
        _assert_breakdown_exact(self, waiting, default_cfg.reward_scale)

        # Active step with harsh accel/brake/stop under default zero smoothness weights
        ego_a = VehicleState(EGO, 0.0, 0.0, speed=0.2, accel=0.0, is_av=True, is_in_junction=True)
        ego_b = VehicleState(EGO, 0.0, 0.0, speed=0.2, accel=-4.0, is_av=True, is_in_junction=True)
        rc.compute_step_rewards([EGO], [SimSnapshot(sim_time=0.0, vehicles={EGO: ego_a})])
        _, bds = rc.compute_step_rewards([EGO], [SimSnapshot(sim_time=0.2, vehicles={EGO: ego_b})])
        self.assertEqual(bds[EGO].smooth, 0.0)
        _assert_breakdown_exact(self, bds[EGO], default_cfg.reward_scale)

    def test_inspect_south_contracts_jerk_scenario(self) -> None:
        cfg = self._south_reward_config()
        rc = RewardCalculator(cfg)
        for t, accel in ((0.0, 0.0), (0.2, 1.5)):
            ego = VehicleState(
                EGO,
                0.0,
                0.0,
                speed=5.0,
                is_av=True,
                accel=accel,
                tls_state="G",
                tls_is_green_or_none=True,
                tls_dist=6.26,
                dist_to_junction=6.26,
            )
            _, bds = rc.compute_step_rewards([EGO], [SimSnapshot(sim_time=t, vehicles={EGO: ego})])
        bd = bds[EGO]
        self.assertAlmostEqual(bd.smooth, -0.24, delta=1e-12)
        parts = bd.to_dict()
        total = parts.pop("total")
        parts.pop("min_ttc")
        residual = total - cfg.reward_scale * sum(parts.values())
        self.assertAlmostEqual(residual, 0.0, delta=1e-12)
        _assert_breakdown_exact(self, bd, cfg.reward_scale)

    def test_each_smooth_penalty_captured_individually(self) -> None:
        # 1. Hard brake penalty only
        hb_cfg = RewardConfig(w_hard_brake_penalty=-1.5, hard_brake_threshold=-2.4)
        hb_rc = RewardCalculator(hb_cfg)
        hb_ego = VehicleState(
            EGO, 0.0, 0.0, speed=6.0, accel=-3.0, is_av=True,
            tls_is_green_or_none=True, dist_to_junction=30.0,
        )
        hb_bd = hb_rc.compute_agent_reward(EGO, SimSnapshot(sim_time=0.2, vehicles={EGO: hb_ego}))
        self.assertAlmostEqual(hb_bd.smooth, -0.9, delta=1e-12)
        _assert_breakdown_exact(self, hb_bd, hb_cfg.reward_scale)

        # 2. Jerk penalty only
        j_cfg = RewardConfig(w_jerk_penalty=-0.4, jerk_threshold=0.9)
        j_rc = RewardCalculator(j_cfg)
        j_prev = VehicleState(EGO, 0.0, 0.0, speed=5.0, accel=0.0, is_av=True)
        j_curr = VehicleState(EGO, 0.0, 0.0, speed=5.3, accel=1.5, is_av=True)
        j_rc.compute_step_rewards([EGO], [SimSnapshot(sim_time=0.0, vehicles={EGO: j_prev})])
        _, j_bds = j_rc.compute_step_rewards([EGO], [SimSnapshot(sim_time=0.2, vehicles={EGO: j_curr})])
        self.assertAlmostEqual(j_bds[EGO].smooth, -0.24, delta=1e-12)
        _assert_breakdown_exact(self, j_bds[EGO], j_cfg.reward_scale)

        # 3. In-junction stop penalty only
        ijs_cfg = RewardConfig(w_in_junction_stop_penalty=-4.0)
        ijs_rc = RewardCalculator(ijs_cfg)
        ijs_ego = VehicleState(
            EGO, 0.0, 0.0, speed=0.2, accel=0.0, is_av=True, is_in_junction=True,
            tls_is_green_or_none=True,
        )
        ijs_bd = ijs_rc.compute_agent_reward(EGO, SimSnapshot(sim_time=0.2, vehicles={EGO: ijs_ego}))
        self.assertAlmostEqual(ijs_bd.smooth, -4.0, delta=1e-12)
        _assert_breakdown_exact(self, ijs_bd, ijs_cfg.reward_scale)

        # 4. Unnecessary brake penalty only
        ub_cfg = RewardConfig(w_unnecessary_brake_penalty=-3.0, max_speed=13.89)
        ub_rc = RewardCalculator(ub_cfg)
        ub_ego = VehicleState(
            EGO, 0.0, 0.0, speed=8.0, accel=-1.5, is_av=True, is_in_junction=False,
            tls_is_green_or_none=True, dist_to_junction=30.0,
            next_turn_intent=(0.0, 1.0, 0.0), leader_gap=50.0,
        )
        ub_bd = ub_rc.compute_agent_reward(EGO, SimSnapshot(sim_time=0.2, vehicles={EGO: ub_ego}))
        self.assertAlmostEqual(ub_bd.smooth, -3.0, delta=1e-12)
        _assert_breakdown_exact(self, ub_bd, ub_cfg.reward_scale)

    def test_combined_smooth_penalties_and_other_terms_reconcile(self) -> None:
        cfg = self._south_reward_config()
        rc = RewardCalculator(cfg)

        # In-junction stop + hard brake + jerk + progress + efficiency + idle + cyclist comfort
        ego0 = VehicleState(
            EGO, 0.0, 0.0, speed=2.0, accel=0.0, is_av=True, is_in_junction=True,
            distance_traveled=10.0, tls_is_green_or_none=True,
        )
        rc.compute_step_rewards([EGO], [SimSnapshot(sim_time=0.0, vehicles={EGO: ego0})])

        ego1 = VehicleState(
            EGO, 0.0, 0.0, speed=0.2, accel=-3.4, is_av=True, is_in_junction=True,
            distance_traveled=10.4, tls_is_green_or_none=True, leader_gap=50.0,
        )
        # Cyclist outside in-junction exemption box (rl=10.0 > 8.0) so in_junction_stop still fires,
        # heading South toward ego so ego is in cyclist's forward conflict cone and cyclist comfort fires.
        cyc_close = VehicleState(
            "bike_0", 0.0, 10.0, speed=4.0, accel=-3.0, angle_deg=180.0,
            vclass="bicycle", length=1.8, width=0.65,
        )
        snap1 = SimSnapshot(
            sim_time=0.2,
            vehicles={EGO: ego1, "bike_0": cyc_close},
            cyclist_ids=("bike_0",),
            collisions=(CollisionRecord(collider=EGO, victim="hdv_0", victim_vclass="passenger"),),
        )
        _, bds1 = rc.compute_step_rewards([EGO], [snap1])
        bd1 = bds1[EGO]
        expected_hb = -1.5 * (-2.4 - (-3.4))  # -1.5
        expected_jerk = -0.4 * (3.4 - 0.9)  # -1.0
        expected_ijs = -4.0
        self.assertAlmostEqual(bd1.smooth, expected_hb + expected_jerk + expected_ijs, delta=1e-12)
        self.assertLess(bd1.collision, 0.0)
        self.assertLess(bd1.ttc, 0.0)
        self.assertLess(bd1.cyclist_comfort, 0.0)
        self.assertGreater(bd1.efficiency, 0.0)
        self.assertGreater(bd1.progress, 0.0)
        _assert_breakdown_exact(self, bd1, cfg.reward_scale)

        # Open-road idle + smooth check (no leader, no cyclist, green light)
        rc.reset()
        ego_idle = VehicleState(
            EGO, 0.0, 0.0, speed=0.1, accel=0.0, is_av=True, is_in_junction=False,
            tls_is_green_or_none=True, dist_to_junction=30.0,
            next_turn_intent=(0.0, 1.0, 0.0), leader_gap=50.0,
        )
        bd_idle = rc.compute_agent_reward(EGO, SimSnapshot(sim_time=0.2, vehicles={EGO: ego_idle}))
        self.assertEqual(bd_idle.idle, cfg.w_idle_penalty)
        self.assertEqual(bd_idle.smooth, 0.0)
        _assert_breakdown_exact(self, bd_idle, cfg.reward_scale)

        # Open-road unnecessary brake + hard brake + jerk + goal bonus
        rc.reset()
        ego_a = VehicleState(
            EGO, 0.0, 0.0, speed=10.0, accel=0.0, is_av=True, is_in_junction=False,
            tls_is_green_or_none=True, dist_to_junction=30.0,
            next_turn_intent=(0.0, 1.0, 0.0), leader_gap=50.0,
        )
        rc.compute_step_rewards([EGO], [SimSnapshot(sim_time=0.0, vehicles={EGO: ego_a})])

        ego_b = VehicleState(
            EGO, 0.0, 2.0, speed=8.0, accel=-3.0, is_av=True, is_in_junction=False,
            distance_traveled=2.0, tls_is_green_or_none=True, dist_to_junction=30.0,
            next_turn_intent=(0.0, 1.0, 0.0), leader_gap=50.0,
        )
        snap_b = SimSnapshot(sim_time=0.2, vehicles={EGO: ego_b}, arrived_ids=(EGO,))
        _, bds_b = rc.compute_step_rewards([EGO], [snap_b])
        bd_b = bds_b[EGO]
        expected_smooth_b = (
            -1.5 * (-2.4 - (-3.0))  # -0.9
            + -0.4 * (3.0 - 0.9)  # -0.84
            + -3.0 * min(2.0, 3.0 / 1.5)  # -6.0
        )
        self.assertAlmostEqual(bd_b.smooth, expected_smooth_b, delta=1e-12)
        self.assertEqual(bd_b.goal, cfg.w_goal_bonus)
        _assert_breakdown_exact(self, bd_b, cfg.reward_scale)


if __name__ == "__main__":
    unittest.main()
