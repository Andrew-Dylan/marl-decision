"""Mechanically enforced experiment protocol guards (YAML-only RewardConfig, --split, 8-gate check)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import unittest

from marl_decision.envs.reward import RewardConfig
from marl_decision.protocol import (
    ExperimentSplit,
    check_stage3_gates,
    validate_eval_split,
    validate_train_split,
)

# Frozen baseline defaults of RewardConfig() — routine tuning MUST go through YAML presets.
FROZEN_REWARD_CONFIG_DEFAULTS = {
    "reward_scale": 0.1,
    "w_collision": -100.0,
    "w_cyclist_collision": -200.0,
    "w_ttc": -10.0,
    "ttc_threshold": 3.0,
    "w_efficiency": 1.0,
    "w_progress": 0.5,
    "w_goal_bonus": 20.0,
    "w_idle_penalty": -0.2,
    "w_cyclist_comfort": -3.0,
    "safe_clearance_m": 2.5,
    "cyclist_vclass": "bicycle",
    "max_speed": 13.89,
    "idle_speed_threshold": 0.3,
    "yield_cyclist_range_m": 15.0,
    "red_light_stop_dist_m": 15.0,
    "cyclist_harsh_decel_threshold": -2.0,
    "ttc_decay_rate": 1.5,
    "ttc_horizon": 5.0,
    "ttc_margin": 0.30,
    "leader_queue_gap_m": 8.0,
    "idle_yield_cyclist_range_m": 15.0,
    "idle_red_light_exempt_in_junction": True,
    "yield_cyclist_min_long_m": -1.0,
    "yield_cyclist_max_lat_m": 4.5,
    "cyclist_conflict_min_long_m": -1.0,
    "cyclist_conflict_max_lat_m": 6.0,
}


class ExperimentProtocolGuardsTest(unittest.TestCase):
    def test_reward_config_defaults_are_frozen_for_yaml_only_tuning(self) -> None:
        """Reject accidental direct edits to RewardConfig() defaults; use configs/env/*.yaml instead."""
        self.assertEqual(asdict(RewardConfig()), FROZEN_REWARD_CONFIG_DEFAULTS)

    def test_train_split_enforces_seed_separation_and_blocks_ood(self) -> None:
        validate_train_split(
            ExperimentSplit.SCREENING, seed=1000, env_config_path="configs/env/utbm_hard_v2.yaml"
        )
        validate_train_split(
            ExperimentSplit.CONFIRM, seed=0, env_config_path="configs/env/utbm_hard_v2.yaml"
        )
        validate_train_split(None, seed=42, env_config_path="configs/env/utbm_hard_v2.yaml")

        with self.assertRaisesRegex(ValueError, "screening"):
            validate_train_split("screening", seed=0, env_config_path="configs/env/utbm_hard_v2.yaml")
        with self.assertRaisesRegex(ValueError, "confirm"):
            validate_train_split("confirm", seed=1000, env_config_path="configs/env/utbm_hard_v2.yaml")
        with self.assertRaisesRegex(ValueError, "OOD"):
            validate_train_split("confirm", seed=0, env_config_path="configs/env/utbm_trimmed_v2.yaml")

    def test_eval_split_prevents_confirmation_and_ood_leakage(self) -> None:
        validate_eval_split(
            "screening", seed=2000, env_config_path="configs/env/utbm_hard_v2.yaml", episodes=50
        )
        validate_eval_split(
            "confirm", seed=0, env_config_path="configs/env/utbm_trimmed_v2.yaml", episodes=100
        )
        validate_eval_split(
            "confirm", seed=2000, env_config_path="configs/env/utbm_hard_v2.yaml", episodes=100
        )

        # Screening cannot touch Confirmation seed=0 or OOD utbm_trimmed_v2
        with self.assertRaisesRegex(ValueError, "screening"):
            validate_eval_split(
                "screening", seed=0, env_config_path="configs/env/utbm_hard_v2.yaml", episodes=100
            )
        with self.assertRaisesRegex(ValueError, "OOD"):
            validate_eval_split(
                "screening", seed=2000, env_config_path="configs/env/utbm_trimmed_v2.yaml", episodes=100
            )
        # Confirmation requires exactly 100 episodes
        with self.assertRaisesRegex(ValueError, "100"):
            validate_eval_split(
                "confirm", seed=0, env_config_path="configs/env/utbm_hard_v2.yaml", episodes=20
            )

    def test_check_stage3_gates_pass_and_fail_closed(self) -> None:
        passing_summary = {
            "cyclist_collision_rate_pct": {"mean": 0.0},
            "collision_pair_totals": {"av_av": 1, "av_hdv": 0, "av_cyclist": 0, "hdv_hdv": 2},
            "gridlock_rate_pct": {"mean": 0.0},
            "av_passing_rate_pct": {"mean": 91.09, "count": 100},
            "av_timeout_rate_pct": {"mean": 30.0},
            "av_in_junction_stop_time_s": {"mean": 3.49},
            "av_cyclist_ttc_risk_rate_pct": {"mean": 6.73},
            "av_cyclist_max_drac_mps2": {"mean": 3.24, "p95": 7.45},
        }
        rep = check_stage3_gates(passing_summary)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.passed_count, 8)
        self.assertEqual(rep.failed_reasons, ())

        bad_summary = dict(passing_summary)
        bad_summary["collision_pair_totals"] = {"av_av": 2, "av_hdv": 1}
        bad_summary["av_cyclist_ttc_risk_rate_pct"] = {"mean": 7.01}
        bad_rep = check_stage3_gates(bad_summary)
        self.assertFalse(bad_rep.passed)
        self.assertEqual(bad_rep.passed_count, 6)
        self.assertTrue(any("AVMotor" in r for r in bad_rep.failed_reasons))
        self.assertTrue(any("CycTTC3" in r for r in bad_rep.failed_reasons))

    def test_check_stage3_gates_on_frozen_verify_s1000_if_present(self) -> None:
        p = Path("outputs/runs/verify_s1000/eval_hard_s2000_100ep.json")
        if not p.exists():
            self.skipTest("Archived verify_s1000 eval JSON not present")
        payload = json.loads(p.read_text(encoding="utf-8"))
        rep = check_stage3_gates(payload["summary"])
        self.assertTrue(rep.passed)
        self.assertEqual(rep.passed_count, 8)


if __name__ == "__main__":
    unittest.main()
