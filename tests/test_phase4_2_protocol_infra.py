"""Phase 4.2 regression tests: protocol seed isolation, YAML presets, M3 divergence & sidechannel."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marl_decision.algos.buffer import RolloutBuffer
from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.networks import ActorCriticPolicy
from marl_decision.algos.ppo import (
    CheckpointPolicy,
    MAPPOTrainer,
    _compute_m3_target_divergence_metrics,
    _compute_step_m3_target_divergence,
)
from marl_decision.envs.observation import ObservationLayout
from marl_decision.protocol import (
    CONFIRM_EVAL_SEEDS,
    CONFIRM_TRAIN_SEEDS,
    CYC_TTC3_GATE_PCT,
    CYC_TTC_RISK_GATE_PCT,
    DEV_REGRESSION_EVAL_SEEDS,
    FORMAL_CONFIRM_EPISODES,
    FORMAL_NUM_ENVS,
    FORMAL_ROLLOUT_STEPS,
    FORMAL_TOTAL_TIMESTEPS,
    FORMAL_VALIDATION_EPISODES,
    FORMAL_VALIDATION_SEED,
    RESERVED_EVAL_SEED_RANGES,
    VALIDATION_EVAL_SEEDS,
    GateStatus,
    check_stage3_gates,
    is_reserved_eval_seed,
    sample_isolated_training_seed,
    validate_eval_split,
    validate_train_split,
)
from marl_decision.provenance import resolve_train_experiment_configs
from marl_decision.utils.config import load_config
from scripts import run_baseline as rb_mod
from scripts import train as train_mod

SKIP_LIVE_SUMO = os.environ.get("MARL_FAST_UNIT_ONLY") == "1"


def _minimal_ep_record(
    *,
    episode: int = 1,
    seed: int = 2000,
    include_m3: bool = False,
    include_m3_div: bool = False,
    include_phase: bool = False,
    **overrides,
) -> dict:
    rec: dict = {
        "episode": episode,
        "seed": seed,
        "rl_steps": 100,
        "num_avs": 15,
        "av_spawned": 15,
        "av_spawn_rate": 1.0,
        "collision_occurred": False,
        "cyclist_collision_occurred": False,
        "total_collisions": 0,
        "cyclist_collisions": 0,
        "collision_pair_counts": {
            "av_av": 0,
            "av_hdv": 0,
            "av_cyclist": 0,
            "hdv_hdv": 0,
            "hdv_cyclist": 0,
            "cyclist_cyclist": 0,
            "other": 0,
        },
        "min_ttc": 4.0,
        "ttc_risk_rate": 0.01,
        "av_cyclist_min_ttc": 3.5,
        "av_cyclist_ttc_risk_rate": 0.01,
        "max_drac": 2.0,
        "av_cyclist_max_drac": 1.5,
        "drac_risk_rate": 0.0,
        "av_passing_rate": 1.0,
        "cyclist_passing_rate": 1.0,
        "av_mean_speed": 6.0,
        "cyclist_mean_speed": 4.0,
        "av_mean_stop_time": 1.0,
        "av_in_junction_stop_time": 0.1,
        "av_stopline_stop_time": 0.9,
        "av_timeout": False,
        "cyclist_drain_censored": False,
        "gridlock": False,
        "mean_inference_ms": 1.0,
        "max_connector_queue": 0,
        "mean_av_return": 20.0,
        "shield_intervention_rate": 0.0,
        "nominal_action_blocked_rate": 0.0,
        "deterministic_action_changed_rate": 0.0,
        "admissible_action_changed_rate": 0.0,
        "active_decision_count": 100,
        "nominal_blocked_count": 0,
        "decision_changed_count": 0,
        "admissible_changed_count": 0,
    }
    if include_m3:
        rec.update(
            {
                "safety_diag_available": True,
                "raw_unsafe_prob_mass": 0.10,
                "autonomous_safe_selection_rate": 0.90,
                "safety_nonempty_decision_count": 100,
                "safety_empty_decision_count": 0,
            }
        )
    if include_m3_div:
        rec.update(
            {
                "m3_target_divergence_count": 2,
                "m3_target_divergence_rate": 0.02,
                "recovery_excluded_prob_mass": 0.01,
                "recovery_excluded_prob_mass_on_divergent": 0.50,
            }
        )
    if include_phase:
        rec.update(
            {
                "drain_enabled": True,
                "main_total_substeps": 200,
                "drain_substeps": 40,
                "main_total_collisions": 0,
                "main_cyclist_collisions": 0,
                "drain_only_collisions": 0,
                "main_gridlock": False,
                "drain_gridlock": False,
                "main_cyclist_passing_rate": 0.8,
                "legacy_ttc_threshold_s": 2.0,
            }
        )
    rec.update(overrides)
    return rec


class TestProtocolSeedIsolationAndNaming(unittest.TestCase):
    def test_seed_constants_and_split_guards(self) -> None:
        self.assertEqual(CONFIRM_TRAIN_SEEDS, frozenset({0, 1, 2}))
        self.assertEqual(CONFIRM_EVAL_SEEDS, frozenset({3000}))
        self.assertEqual(DEV_REGRESSION_EVAL_SEEDS, frozenset({2000}))
        self.assertEqual(VALIDATION_EVAL_SEEDS, frozenset({10000}))
        self.assertEqual(FORMAL_TOTAL_TIMESTEPS, 614_400)
        self.assertEqual(FORMAL_ROLLOUT_STEPS, 2048)
        self.assertEqual(FORMAL_NUM_ENVS, 8)
        self.assertEqual(FORMAL_VALIDATION_EPISODES, 20)
        self.assertEqual(FORMAL_VALIDATION_SEED, 10000)
        self.assertEqual(FORMAL_CONFIRM_EPISODES, 100)

        env_p = "configs/env/south_9a_m1_m2_enforce.yaml"
        # Confirm eval requires seed=3000 & episodes=100; 2000 and 0 must be rejected.
        validate_eval_split("confirm", seed=3000, env_config_path=env_p, episodes=100)
        with self.assertRaises(ValueError):
            validate_eval_split("confirm", seed=2000, env_config_path=env_p, episodes=100)
        with self.assertRaises(ValueError):
            validate_eval_split("confirm", seed=0, env_config_path=env_p, episodes=100)
        with self.assertRaises(ValueError):
            validate_eval_split("confirm", seed=3000, env_config_path=env_p, episodes=20)

        # Regression split guards 2000..2099 and blocks 3000.
        validate_eval_split("regression", seed=2000, env_config_path=env_p, episodes=3)
        validate_eval_split("regression", seed=2000, env_config_path=env_p, episodes=100)
        with self.assertRaises(ValueError):
            validate_eval_split("regression", seed=3000, env_config_path=env_p, episodes=3)

        # Screening blocks untouched confirm seed 3000.
        with self.assertRaises(ValueError):
            validate_eval_split("screening", seed=3000, env_config_path=env_p, episodes=20)

        # Train split guards.
        validate_train_split("confirm", seed=0, env_config_path=env_p)
        validate_train_split("confirm", seed=2, env_config_path=env_p)
        with self.assertRaises(ValueError):
            validate_train_split("confirm", seed=1000, env_config_path=env_p)
        with self.assertRaises(ValueError):
            validate_train_split("regression", seed=0, env_config_path=env_p)

    def test_reserved_seed_exclusion_and_isolated_sampler(self) -> None:
        for lo, hi in RESERVED_EVAL_SEED_RANGES:
            self.assertTrue(is_reserved_eval_seed(lo))
            self.assertTrue(is_reserved_eval_seed(hi))
            self.assertTrue(is_reserved_eval_seed((lo + hi) // 2))
        for safe_s in (100, 999, 1100, 1999, 2100, 2999, 3100, 9999, 10100, 1234567):
            self.assertFalse(is_reserved_eval_seed(safe_s))

        class _MockRNG:
            def __init__(self, seq: list[int]) -> None:
                self._seq = list(seq)
                self._idx = 0

            def integers(self, low: int, high: int) -> int:
                val = self._seq[self._idx]
                self._idx += 1
                return val

        mock_rng = _MockRNG([0, 42, 1000, 2001, 2034, 3000, 3099, 10000, 10019, 55555])
        self.assertEqual(sample_isolated_training_seed(mock_rng), 55555)

        rng = np.random.default_rng(12345)
        for _ in range(5000):
            s = sample_isolated_training_seed(rng)
            self.assertFalse(is_reserved_eval_seed(s))

    def test_ttc_risk_gate_naming_and_compat_alias(self) -> None:
        self.assertEqual(CYC_TTC_RISK_GATE_PCT, 7.0)
        self.assertEqual(CYC_TTC3_GATE_PCT, CYC_TTC_RISK_GATE_PCT)
        agg = rb_mod.aggregate_metrics(
            [_minimal_ep_record(av_cyclist_ttc_risk_rate=0.09)]  # 9.0% > 7.0%
        )
        rep = check_stage3_gates(agg, expected_episodes=1)
        self.assertEqual(rep.status, GateStatus.VALID_FAIL)
        self.assertAlmostEqual(rep.metrics["cyc_ttc_risk"], 9.0, places=6)
        self.assertTrue(any(r.startswith("CycTTCRisk=") for r in rep.failed_reasons))
        self.assertFalse(any("CycTTC3=" in r for r in rep.failed_reasons))


class TestVersionedExperimentPresets(unittest.TestCase):
    def test_all_7_rl_arms_and_shadow_presets_parse_and_align(self) -> None:
        arms = {
            "B2_mappo": ("configs/env/south_9a_legacy_explicit.yaml", "configs/algo/solid_mappo.yaml"),
            "B3_egru_legacy": (
                "configs/env/south_9a_legacy_explicit.yaml",
                "configs/algo/solid_egru_legacy_shield.yaml",
            ),
            "S0_solid_full": (
                "configs/env/south_9a_m1_m2_enforce.yaml",
                "configs/algo/solid_m3_safety_only.yaml",
            ),
            "A1_none": (
                "configs/env/south_9a_m2_enforce.yaml",
                "configs/algo/solid_m3_safety_only.yaml",
            ),
            "A2_legacy": (
                "configs/env/south_9a_m1_legacy_explicit.yaml",
                "configs/algo/solid_m3_safety_only.yaml",
            ),
            "A3_off": (
                "configs/env/south_9a_m1_m2_enforce.yaml",
                "configs/algo/solid_m3_off.yaml",
            ),
            "A3_legacy": (
                "configs/env/south_9a_m1_m2_enforce.yaml",
                "configs/algo/solid_m3_legacy.yaml",
            ),
        }

        resolved = {}
        for name, (epath, apath) in arms.items():
            env_cfg, algo_cfg, _ = resolve_train_experiment_configs(
                REPO_ROOT / epath,
                REPO_ROOT / apath,
            )
            resolved[name] = (env_cfg, algo_cfg)

            # Shared frozen budget & optimization contract across all 7 RL arms.
            self.assertEqual(algo_cfg.total_timesteps, FORMAL_TOTAL_TIMESTEPS, name)
            self.assertEqual(algo_cfg.rollout_steps, FORMAL_ROLLOUT_STEPS, name)
            self.assertEqual(algo_cfg.rollout_steps % FORMAL_NUM_ENVS, 0, name)
            self.assertEqual(algo_cfg.eval_interval_updates, 30, name)
            self.assertEqual(algo_cfg.eval_episodes, FORMAL_VALIDATION_EPISODES, name)
            self.assertEqual(algo_cfg.eval_seed, FORMAL_VALIDATION_SEED, name)
            self.assertEqual(algo_cfg.eval_min_steps, 40000, name)
            self.assertEqual(algo_cfg.num_minibatches, 8, name)
            self.assertEqual(algo_cfg.update_epochs, 8, name)
            self.assertAlmostEqual(algo_cfg.lr, 3.0e-4, places=10, msg=name)
            self.assertTrue(algo_cfg.lr_anneal, name)
            self.assertAlmostEqual(float(algo_cfg.target_kl), 0.025, places=10, msg=name)
            self.assertTrue(algo_cfg.use_action_mask, name)
            self.assertFalse(algo_cfg.use_lagrangian, name)
            self.assertFalse(algo_cfg.use_belief, name)
            self.assertAlmostEqual(algo_cfg.belief_loss_coef, 0.0, places=10, msg=name)
            self.assertEqual(env_cfg["action"]["occ_stationary_ttc_speed_mps"], 2.5, name)
            self.assertEqual(len(env_cfg["action"]["actions"]), 9, name)

        # Identical reward dict across all 7 RL arms.
        ref_reward = resolved["S0_solid_full"][0]["reward"]
        for name, (env_cfg, _) in resolved.items():
            self.assertEqual(env_cfg["reward"], ref_reward, name)

        # Arm-specific controlled variables.
        b2_env, b2_algo = resolved["B2_mappo"]
        self.assertFalse(b2_algo.use_shield)
        self.assertFalse(b2_algo.use_recurrent)
        self.assertFalse(b2_algo.use_entity_attn)
        self.assertEqual(b2_algo.shield_imitation_mode, "off")
        self.assertEqual(b2_algo.shield_imitation_coef, 0.0)
        self.assertNotIn("m2", b2_env["action"])

        b3_env, b3_algo = resolved["B3_egru_legacy"]
        self.assertTrue(b3_algo.use_shield)
        self.assertTrue(b3_algo.use_recurrent)
        self.assertTrue(b3_algo.use_entity_attn)
        self.assertEqual(b3_algo.shield_imitation_mode, "legacy")
        self.assertAlmostEqual(b3_algo.shield_imitation_coef, 0.008)
        self.assertFalse(b3_env["observation"]["row_features"])
        self.assertNotIn("m2", b3_env["action"])

        s0_env, s0_algo = resolved["S0_solid_full"]
        self.assertTrue(s0_env["observation"]["row_features"])
        self.assertEqual(s0_env["observation"]["cyclist_slot_order"], "relevance")
        self.assertEqual(s0_env["action"]["m2"]["mode"], "enforce")
        self.assertEqual(s0_algo.shield_imitation_mode, "safety_only")
        self.assertAlmostEqual(s0_algo.shield_imitation_coef, 0.008)

        # A1-none differs from S0 ONLY in M1 observation flags.
        a1_env, a1_algo = resolved["A1_none"]
        self.assertEqual(a1_algo, s0_algo)
        self.assertFalse(a1_env["observation"]["row_features"])
        self.assertEqual(a1_env["observation"]["cyclist_slot_order"], "nearest")
        self.assertEqual(a1_env["action"], s0_env["action"])

        # A2-legacy differs from S0 ONLY in absence of M2 safety system.
        a2_env, a2_algo = resolved["A2_legacy"]
        self.assertEqual(a2_algo, s0_algo)
        self.assertEqual(a2_env["observation"], s0_env["observation"])
        self.assertNotIn("m2", a2_env["action"])

        # A3-off / A3-legacy differ from S0 ONLY in shield_imitation_mode (+ coef=0 for off).
        a3_off_env, a3_off_algo = resolved["A3_off"]
        a3_leg_env, a3_leg_algo = resolved["A3_legacy"]
        self.assertEqual(a3_off_env, s0_env)
        self.assertEqual(a3_leg_env, s0_env)
        self.assertEqual(a3_off_algo.shield_imitation_mode, "off")
        self.assertEqual(a3_off_algo.shield_imitation_coef, 0.0)
        self.assertEqual(a3_leg_algo.shield_imitation_mode, "legacy")
        self.assertAlmostEqual(a3_leg_algo.shield_imitation_coef, 0.008)

        # Table 3 shadow env differs from S0 env ONLY in action.m2.mode == "shadow".
        shadow_env = load_config(REPO_ROOT / "configs/env/south_9a_m1_m2_shadow.yaml")
        self.assertEqual(shadow_env["observation"], s0_env["observation"])
        self.assertEqual(shadow_env["action"]["m2"]["mode"], "shadow")
        s0_m2_copy = dict(s0_env["action"]["m2"])
        s0_m2_copy["mode"] = "shadow"
        self.assertEqual(shadow_env["action"]["m2"], s0_m2_copy)

    def test_train_confirm_split_enforces_fixed_num_envs_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "--num-envs 8"):
                train_mod.train(
                    [
                        "--env-config",
                        str(REPO_ROOT / "configs/env/south_9a_m1_m2_enforce.yaml"),
                        "--algo-config",
                        str(REPO_ROOT / "configs/algo/solid_m3_safety_only.yaml"),
                        "--seed",
                        "0",
                        "--split",
                        "confirm",
                        "--num-envs",
                        "4",
                        "--run-dir",
                        td,
                    ]
                )


class TestM3TargetDivergenceMetrics(unittest.TestCase):
    def test_exact_hand_computed_step_and_batch_divergence(self) -> None:
        # 3 samples x 9 actions:
        # Step 0: 7 env-legal uniform (p=1/7), F_safe = all 7, F_eff = 3 actions -> diverged=True, M_R = 4/7
        # Step 1: 7 env-legal uniform, F_safe = F_eff = 5 actions -> diverged=False, M_R = 0.0
        # Step 2: 7 env-legal uniform, F_safe = empty (emergency) -> excluded, diverged=False, M_R = NaN
        env_m = torch.zeros((3, 9), dtype=torch.bool)
        env_m[:, :7] = True
        logits = torch.full((3, 9), -1e9, dtype=torch.float32)
        logits[:, :7] = 0.0

        safe_m = torch.zeros((3, 9), dtype=torch.bool)
        safe_m[0, :7] = True
        safe_m[1, :5] = True
        # safe_m[2] stays all False (empty)

        eff_m = torch.zeros((3, 9), dtype=torch.bool)
        eff_m[0, :3] = True
        eff_m[1, :5] = True
        eff_m[2, 4] = True  # emergency yield_stop fallback

        div_np, mr_np, ne_np = _compute_step_m3_target_divergence(
            logits, safe_m, eff_m, env_masks=env_m
        )
        self.assertEqual(ne_np.tolist(), [True, True, False])
        self.assertEqual(div_np.tolist(), [True, False, False])
        self.assertAlmostEqual(float(mr_np[0]), 4.0 / 7.0, places=6)
        self.assertAlmostEqual(float(mr_np[1]), 0.0, places=6)
        self.assertTrue(np.isnan(mr_np[2]))

        div_cnt, mr_sum, ne_cnt = _compute_m3_target_divergence_metrics(
            logits, safe_m, eff_m, env_masks=env_m
        )
        self.assertEqual(ne_cnt, 2)
        self.assertEqual(div_cnt, 1)
        self.assertAlmostEqual(mr_sum, 4.0 / 7.0, places=6)

    def test_update_reports_divergence_in_both_stored_and_fallback_paths(self) -> None:
        for use_recurrent in (False, True):
            for prestore in (True, False):
                cfg = AlgoConfig(
                    algo="mappo",
                    use_recurrent=use_recurrent,
                    use_entity_attn=False,
                    use_belief=False,
                    use_shield=True,
                    use_lagrangian=False,
                    shield_imitation_mode="safety_only",
                    shield_imitation_coef=0.008,
                    rollout_steps=4,
                    seq_len=2,
                    burn_in=0,
                    num_minibatches=2,
                    update_epochs=2,
                    rnn_hidden_dim=16,
                    actor_hidden_dims=(16,),
                    critic_hidden_dims=(16,),
                )
                layout = ObservationLayout.legacy(obs_dim=38, ego_dim=11, max_cyclists=2, max_vehicles=1)
                obs_dim = layout.obs_dim
                state_dim = 16
                num_actions = 9
                trainer = MAPPOTrainer(
                    algo_cfg=cfg,
                    obs_dim=obs_dim,
                    state_dim=state_dim,
                    num_actions=num_actions,
                    agent_ids=["av_0"],
                    ego_dim=11,
                    max_cyclists=2,
                    max_vehicles=1,
                    obs_layout=layout,
                    seed=0,
                )
                # Force zero actor logits so env-masked p is exact uniform over 7 actions.
                with torch.no_grad():
                    for p in trainer.policy.actor_head.parameters():
                        p.zero_()
                buf = RolloutBuffer(
                    rollout_steps=4,
                    num_agents=1,
                    obs_dim=obs_dim,
                    state_dim=state_dim,
                    num_actions=num_actions,
                    rnn_hidden_dim=16,
                    use_belief=False,
                )
                env_m = np.array([[True] * 7 + [False, False]], dtype=bool)
                for step in range(4):
                    if step == 0:
                        # Recovery narrows 7 -> 3
                        saf_m = env_m.copy()
                        eff_m = np.array([[True, True, True] + [False] * 6], dtype=bool)
                        du_s, as_s, div_s, mr_s = np.array([0.0], np.float32), np.array([True]), np.array([True]), np.array([4.0 / 7.0], np.float32)
                    elif step == 3:
                        # Empty safe set (emergency)
                        saf_m = np.zeros((1, 9), dtype=bool)
                        eff_m = np.array([[False, False, False, False, True, False, False, False, False]], dtype=bool)
                        du_s, as_s, div_s, mr_s = np.array([np.nan], np.float32), np.array([False]), np.array([False]), np.array([np.nan], np.float32)
                    else:
                        # F_safe == F_eff (5 actions)
                        saf_m = np.array([[True] * 5 + [False] * 4], dtype=bool)
                        eff_m = saf_m.copy()
                        du_s, as_s, div_s, mr_s = np.array([2.0 / 7.0], np.float32), np.array([True]), np.array([False]), np.array([0.0], np.float32)
                    buf.add(
                        obs=np.zeros((1, obs_dim), dtype=np.float32),
                        next_obs=np.zeros((1, obs_dim), dtype=np.float32),
                        global_state=np.zeros((state_dim,), dtype=np.float32),
                        next_global_state=np.zeros((state_dim,), dtype=np.float32),
                        actions=np.array([0], dtype=np.int64),
                        logprobs=np.array([-1.0], dtype=np.float32),
                        rewards=np.array([0.0], dtype=np.float32),
                        costs=np.array([0.0], dtype=np.float32),
                        reward_values=np.array([0.0], dtype=np.float32),
                        cost_values=np.array([0.0], dtype=np.float32),
                        terminated=np.array([False]),
                        truncated=np.array([False]),
                        pre_step_active=np.array([True]),
                        trunc_bootstrap_values=np.array([0.0], dtype=np.float32),
                        env_action_mask=env_m,
                        shield_mask=eff_m,
                        safety_mask=saf_m,
                        diag_safety_mask=saf_m,
                        safety_diag_available=np.array([True]),
                        raw_unsafe_prob_mass=du_s if prestore else None,
                        autonomous_safe_selected=as_s if prestore else None,
                        m3_target_diverged=div_s if prestore else None,
                        recovery_excluded_prob_mass=mr_s if prestore else None,
                        effective_mask=eff_m,
                        shield_intervened=np.array([False]),
                        rnn_states=np.zeros((1, 16), dtype=np.float32),
                        episode_id=1,
                        step_id=step,
                    )
                buf.compute_returns_and_advantages(np.zeros((1,), dtype=np.float32))
                stats = trainer.update(buf)
                self.assertTrue(stats["safety_diag_available"])
                self.assertEqual(stats["safety_nonempty_decision_count"], 3)
                self.assertEqual(stats["safety_empty_decision_count"], 1)
                self.assertEqual(stats["m3_target_divergence_count"], 1)
                self.assertAlmostEqual(stats["m3_target_divergence_rate"], 1.0 / 3.0, places=5)
                self.assertAlmostEqual(stats["recovery_excluded_prob_mass"], (4.0 / 7.0) / 3.0, places=5)
                self.assertAlmostEqual(
                    stats["recovery_excluded_prob_mass_on_divergent"], 4.0 / 7.0, places=5
                )

    def test_checkpoint_policy_shadow_mode_uses_m2_support_for_divergence(self) -> None:
        # Verify shadow mode compares F_safe against shadow m2.support (NOT unshielded env_mask).
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=False,
            use_entity_attn=False,
            use_belief=False,
            use_shield=True,
            use_lagrangian=False,
            actor_hidden_dims=(16,),
            critic_hidden_dims=(16,),
        )
        layout = ObservationLayout.legacy(obs_dim=38, ego_dim=11, max_cyclists=2, max_vehicles=1)
        net = ActorCriticPolicy(
            obs_dim=layout.obs_dim,
            state_dim=16,
            num_actions=9,
            algo_cfg=cfg,
            ego_dim=11,
            max_cyclists=2,
            max_vehicles=1,
        )
        with torch.no_grad():
            for p in net.actor_head.parameters():
                p.zero_()
        pol = CheckpointPolicy(
            policy=net,
            algo_cfg=cfg,
            obs_dim=layout.obs_dim,
            state_dim=16,
            num_actions=9,
            ego_dim=11,
            max_cyclists=2,
            max_vehicles=1,
            obs_layout=layout,
        )
        pol.shield.m2.configure("shadow", pol.policy, True)

        # Stub evaluate_masks_detailed to simulate two shadow steps:
        # Step 1: safety blocks 2 actions, no recovery narrowing (m2.support == safety) -> div=False, M_R=0
        # Step 2: safety blocks 2 actions, recovery narrows 2 more actions -> div=True, M_R=2/7
        env_m = np.array([True] * 7 + [False, False], dtype=bool)
        saf_m = np.array([True] * 5 + [False] * 4, dtype=bool)
        sup_step1 = saf_m.copy()
        sup_step2 = np.array([True] * 3 + [False] * 6, dtype=bool)
        call_idx = {"n": 0}

        def _fake_eval(obs, env_mask, **kwargs):
            idx = call_idx["n"]
            call_idx["n"] += 1
            pol.shield.m2.support = (sup_step1 if idx == 0 else sup_step2)[None, :]
            pol.shield.m2.safety = saf_m[None, :]
            pol.shield.m2.active = np.array([True])
            pol.shield.m2.environment = env_m[None, :]
            pol.shield.m2.pending = []
            ones = np.ones((9,), dtype=bool)
            return {
                "shield_mask": ones,
                "visible_shield_mask": ones,
                "belief_shield_mask": ones,
                "safety_mask": ones,
                "recovery_mask": ones,
                "recovery_blocked_mask": ~ones,
                "diag_safety_mask": saf_m.copy(),
                "safety_diag_available": True,
            }

        pol.shield.evaluate_masks_detailed = _fake_eval  # type: ignore[method-assign]
        pol.reset(seed=0)
        obs = np.zeros((layout.obs_dim,), dtype=np.float32)
        x1 = pol.explain_step(obs, env_m, agent_id="av_0")
        x2 = pol.explain_step(obs, env_m, agent_id="av_0")
        assert x1 is not None and x2 is not None
        self.assertFalse(x1["m3_target_diverged"])
        self.assertAlmostEqual(x1["recovery_excluded_prob_mass"], 0.0, places=6)
        self.assertTrue(x2["m3_target_diverged"])
        self.assertAlmostEqual(x2["recovery_excluded_prob_mass"], 2.0 / 7.0, places=6)

        st = pol.get_episode_shield_stats()
        self.assertTrue(st["safety_diag_available"])
        self.assertEqual(st["safety_nonempty_decision_count"], 2)
        self.assertEqual(st["m3_target_divergence_count"], 1)
        self.assertAlmostEqual(st["m3_target_divergence_rate"], 0.5, places=6)
        self.assertAlmostEqual(st["recovery_excluded_prob_mass"], (2.0 / 7.0) / 2.0, places=6)
        self.assertAlmostEqual(st["recovery_excluded_prob_mass_on_divergent"], 2.0 / 7.0, places=6)

    def test_emergency_fallback_matching_raw_argmax_preserves_blocked_partition(self) -> None:
        # Phase 4.2.2 regression: when M2 emergency fallback sets shield_mask={4} while
        # pre-emergency safety_mask is all-False AND raw_argmax==4, nominal_blocked==0 must
        # match safety_blocked + recovery_blocked == 0 + 0 in both single-step & batch paths,
        # while safety_empty_decision_count still records the empty safe set.
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=False,
            use_entity_attn=False,
            use_belief=False,
            use_shield=True,
            use_lagrangian=False,
            actor_hidden_dims=(16,),
            critic_hidden_dims=(16,),
        )
        layout = ObservationLayout.legacy(obs_dim=38, ego_dim=11, max_cyclists=2, max_vehicles=1)
        net = ActorCriticPolicy(
            obs_dim=layout.obs_dim,
            state_dim=16,
            num_actions=9,
            algo_cfg=cfg,
            ego_dim=11,
            max_cyclists=2,
            max_vehicles=1,
        )
        with torch.no_grad():
            for p in net.actor_head.parameters():
                p.zero_()
            # Make action 4 (yield_stop) the strict raw argmax.
            net.actor_head.bias[4] = 3.0

        env_m = np.array([True] * 7 + [False, False], dtype=bool)
        shield_m = np.zeros((9,), dtype=bool)
        shield_m[4] = True  # emergency single-action support
        safety_m = np.zeros((9,), dtype=bool)  # pre-emergency empty safe set
        rec_blk_m = np.zeros((9,), dtype=bool)
        ones = np.ones((9,), dtype=bool)

        def _make_pol() -> CheckpointPolicy:
            pol = CheckpointPolicy(
                policy=net,
                algo_cfg=cfg,
                obs_dim=layout.obs_dim,
                state_dim=16,
                num_actions=9,
                ego_dim=11,
                max_cyclists=2,
                max_vehicles=1,
                obs_layout=layout,
            )
            pol.shield.m2.configure("enforce", pol.policy, True)

            def _fake_eval(obs, env_mask, **kwargs):
                is_batch = np.asarray(env_mask).ndim == 2
                bsz = int(np.asarray(env_mask).shape[0]) if is_batch else 1
                pol.shield.m2.support = np.broadcast_to(shield_m, (bsz, 9)).copy()
                pol.shield.m2.safety = np.broadcast_to(safety_m, (bsz, 9)).copy()
                pol.shield.m2.active = np.ones((bsz,), dtype=bool)
                pol.shield.m2.environment = np.broadcast_to(env_m, (bsz, 9)).copy()
                pol.shield.m2.pending = []
                if is_batch:
                    return {
                        "shield_mask": np.broadcast_to(shield_m, (bsz, 9)).copy(),
                        "visible_shield_mask": np.broadcast_to(safety_m, (bsz, 9)).copy(),
                        "belief_shield_mask": np.broadcast_to(ones, (bsz, 9)).copy(),
                        "safety_mask": np.broadcast_to(safety_m, (bsz, 9)).copy(),
                        "recovery_mask": np.broadcast_to(ones, (bsz, 9)).copy(),
                        "recovery_blocked_mask": np.broadcast_to(rec_blk_m, (bsz, 9)).copy(),
                        "diag_safety_mask": np.broadcast_to(safety_m, (bsz, 9)).copy(),
                        "safety_diag_available": True,
                    }
                return {
                    "shield_mask": shield_m.copy(),
                    "visible_shield_mask": safety_m.copy(),
                    "belief_shield_mask": ones.copy(),
                    "safety_mask": safety_m.copy(),
                    "recovery_mask": ones.copy(),
                    "recovery_blocked_mask": rec_blk_m.copy(),
                    "diag_safety_mask": safety_m.copy(),
                    "safety_diag_available": True,
                }

            pol.shield.evaluate_masks_detailed = _fake_eval  # type: ignore[method-assign]
            pol.reset(seed=0)
            return pol

        obs = np.zeros((layout.obs_dim,), dtype=np.float32)

        # Single-step path
        p_single = _make_pol()
        xai = p_single.explain_step(obs, env_m, agent_id="av_0")
        st_single = p_single.get_episode_shield_stats()
        self.assertFalse(xai["nominal_action_blocked"])
        self.assertFalse(xai["safety_blocked"])
        self.assertFalse(xai["recovery_blocked"])

        # Batched path (official evaluation path)
        p_batch = _make_pol()
        p_batch.select_actions({"av_0": obs}, {"av_0": {"action_mask": env_m, "active": True}})
        st_batch = p_batch.get_episode_shield_stats()

        for st in (st_single, st_batch):
            self.assertEqual(st["nominal_blocked_count"], 0)
            self.assertEqual(st["safety_blocked_count"], 0)
            self.assertEqual(st["recovery_blocked_count"], 0)
            self.assertEqual(st["safety_nonempty_decision_count"], 0)
            self.assertEqual(st["safety_empty_decision_count"], 1)
            self.assertTrue(st["safety_diag_available"])
            self.assertIsNone(st["raw_unsafe_prob_mass"])
            # Must pass aggregate_metrics strict blocked/changed partition invariants.
            ep_rec = _minimal_ep_record(include_m3=True, include_m3_div=True)
            ep_rec.update(st)
            agg = rb_mod.aggregate_metrics([ep_rec])
            self.assertEqual(agg["nominal_blocked_count"], 0)
            self.assertEqual(agg["safety_blocked_count"], 0)
            self.assertEqual(agg["safety_empty_decision_count"], 1)

    def test_checkpoint_policy_explain_step_vs_select_actions_divergence_parity(self) -> None:
        # P1-1: Exact 7-legal-action Codex synthetic parity (F_safe=7, F_eff=3, uniform p ->
        # rho_diff=1.0, M_R=4/7) + mixed 3-agent batch with empty safe set across Shadow,
        # Enforce, and Legacy modes (including use_action_mask=True and False).
        from marl_decision.envs.actuator import SpeedCommand
        from marl_decision.envs.preview import Candidate

        def _make_cp(*, mode: str | None, use_action_mask: bool, obs_dim: int = 110, max_cyc: int = 6, max_veh: int = 5) -> CheckpointPolicy:
            cfg = AlgoConfig(
                algo="mappo",
                use_recurrent=False,
                use_entity_attn=False,
                use_belief=False,
                use_action_mask=use_action_mask,
                use_shield=True,
                use_lagrangian=False,
                shield_ordered_projection=True,
                shield_early_smooth_yield=True,
                actor_hidden_dims=(16,),
                critic_hidden_dims=(16,),
            )
            layout = ObservationLayout.legacy(
                obs_dim=obs_dim, ego_dim=11, max_cyclists=max_cyc, max_vehicles=max_veh
            )
            net = ActorCriticPolicy(
                obs_dim=layout.obs_dim,
                state_dim=16,
                num_actions=9,
                algo_cfg=cfg,
                ego_dim=11,
                max_cyclists=max_cyc,
                max_vehicles=max_veh,
            )
            with torch.no_grad():
                for p in net.actor_head.parameters():
                    p.zero_()
            pol = CheckpointPolicy(
                policy=net,
                algo_cfg=cfg,
                obs_dim=layout.obs_dim,
                state_dim=16,
                num_actions=9,
                ego_dim=11,
                max_cyclists=max_cyc,
                max_vehicles=max_veh,
                obs_layout=layout,
            )
            if mode is not None:
                pol.shield.m2.configure(mode, pol.policy, True)
            return pol

        env_7 = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        obs_zero = np.zeros((110,), dtype=np.float32)

        # (1) Exact 7-legal-action synthetic case (F_safe=7, F_eff=3, uniform p -> div=1, M_R=4/7)
        #     plus real unstubbed PreSamplingShield/M2Runtime mid-block stall parity across
        #     Shadow, Enforce, and Legacy.
        cmd_ok = SpeedCommand(
            speed=2.0, raw_speed=2.0, hard_cap=13.89,
            min_reachable=0.0, max_reachable=13.89, residual=0.0,
        )
        cand_ok = Candidate((cmd_ok, cmd_ok), "disjoint", None, None, False)
        cands_ok = tuple(cand_ok if env_7[a] else None for a in range(9))
        obs_stall = np.zeros((110,), dtype=np.float32)
        obs_stall[0] = 0.0           # stopped
        obs_stall[4] = 35.0 / 60.0   # far from junction
        obs_stall[5] = 0.0
        obs_stall[9] = 35.0 / 60.0
        obs_stall[10] = 1.0          # green

        for mode in ("shadow", "enforce", None):
            with self.subTest(part="real_stall_7_to_3", mode=mode):
                cp_single = _make_cp(mode=mode, use_action_mask=True)
                cp_act = _make_cp(mode=mode, use_action_mask=True)
                cp_batch = _make_cp(mode=mode, use_action_mask=True)
                cp_single.reset(seed=0)
                cp_act.reset(seed=0)
                cp_batch.reset(seed=0)

                xai = cp_single.explain_step(
                    obs_stall, env_7, shield_obs=obs_stall, m2=cands_ok, agent_id="av_0", active=True
                )
                cp_act.select_action(
                    obs_stall, env_7, shield_obs=obs_stall, m2=cands_ok, agent_id="av_0", active=True
                )
                cp_batch.select_actions(
                    {"av_0": obs_stall},
                    {"av_0": {"action_mask": env_7, "active": True, "shield_obs": obs_stall, "m2": cands_ok}},
                )

                self.assertTrue(xai["m3_target_diverged"])
                self.assertAlmostEqual(xai["recovery_excluded_prob_mass"], 4.0 / 7.0, places=6)
                st_single = cp_single.get_episode_shield_stats()
                st_act = cp_act.get_episode_shield_stats()
                st_batch = cp_batch.get_episode_shield_stats()
                for st in (st_single, st_act, st_batch):
                    self.assertTrue(st["safety_diag_available"])
                    self.assertEqual(st["safety_nonempty_decision_count"], 1)
                    self.assertEqual(st["safety_empty_decision_count"], 0)
                    self.assertEqual(st["m3_target_divergence_count"], 1)
                    self.assertAlmostEqual(st["m3_target_divergence_rate"], 1.0, places=6)
                    self.assertAlmostEqual(st["recovery_excluded_prob_mass"], 4.0 / 7.0, places=6)
                    self.assertAlmostEqual(
                        st["recovery_excluded_prob_mass_on_divergent"], 4.0 / 7.0, places=6
                    )
                    self.assertAlmostEqual(st["raw_unsafe_prob_mass"], 0.0, places=6)
                    self.assertAlmostEqual(st["autonomous_safe_selection_rate"], 1.0, places=6)

        # (2) Multi-agent batch with mixed divergent (7->3), aligned (5->5), and empty safe set
        #     across Shadow, Enforce, Legacy(use_action_mask=True), and Legacy(use_action_mask=False).
        saf_rows = np.array(
            [
                env_7,                                                       # |F_safe|=7, |F_eff|=3 -> div, M_R=4/7 (or 4/9)
                [True, True, True, True, True, False, False, False, False],  # |F_safe|=5, |F_eff|=5 -> aligned, M_R=0
                [False] * 9,                                                 # empty safe set -> emergency, excluded
            ],
            dtype=bool,
        )
        eff_rows = np.array(
            [
                [False, True, True, False, False, False, False, True, False],  # 3 actions
                [True, True, True, True, True, False, False, False, False],    # 5 actions
                [False, False, False, False, True, False, False, False, False],  # emergency yield_stop
            ],
            dtype=bool,
        )

        configs = [
            ("shadow", True, 4.0 / 7.0, (2.0 / 7.0) / 2.0),
            ("enforce", True, 4.0 / 7.0, (2.0 / 7.0) / 2.0),
            (None, True, 4.0 / 7.0, (2.0 / 7.0) / 2.0),
            (None, False, 4.0 / 9.0, (2.0 / 9.0 + 4.0 / 9.0) / 2.0),
        ]
        for mode, use_action_mask, exp_mr_div, exp_du_mean in configs:
            with self.subTest(part="mixed_3_agents", mode=mode, use_action_mask=use_action_mask):
                cp_single = _make_cp(mode=mode, use_action_mask=use_action_mask)
                cp_batch = _make_cp(mode=mode, use_action_mask=use_action_mask)

                def _install_stub(cp: CheckpointPolicy) -> None:
                    def _fake_eval(obs, env_mask, **kwargs):
                        aids = list(kwargs.get("agent_ids") or ())
                        idxs = [int(a.split("_")[-1]) for a in aids]
                        is_1d = np.asarray(obs).ndim == 1
                        saf_sel = saf_rows[idxs]
                        eff_sel = eff_rows[idxs]
                        env_sel = np.broadcast_to(env_7[None, :], (len(idxs), 9)).copy()
                        if mode == "shadow":
                            cp.shield.m2.support = eff_sel.copy()
                            cp.shield.m2.safety = saf_sel.copy()
                            cp.shield.m2.active = np.ones((len(idxs),), dtype=bool)
                            cp.shield.m2.environment = env_sel
                            cp.shield.m2.pending = []
                            shd_out = np.ones_like(eff_sel, dtype=bool)
                            saf_out = np.ones_like(eff_sel, dtype=bool)
                        else:
                            if mode == "enforce":
                                cp.shield.m2.support = eff_sel.copy()
                                cp.shield.m2.safety = saf_sel.copy()
                                cp.shield.m2.active = np.ones((len(idxs),), dtype=bool)
                                cp.shield.m2.environment = env_sel
                                cp.shield.m2.pending = []
                            shd_out = eff_sel.copy()
                            saf_out = saf_sel.copy()
                        if is_1d:
                            shd_out = shd_out[0]
                            saf_out = saf_out[0]
                            saf_diag = saf_sel[0].copy()
                        else:
                            saf_diag = saf_sel.copy()
                        ones = np.ones_like(shd_out, dtype=bool)
                        return {
                            "shield_mask": shd_out,
                            "visible_shield_mask": ones,
                            "belief_shield_mask": ones,
                            "safety_mask": saf_out,
                            "recovery_mask": ones,
                            "recovery_blocked_mask": ~ones,
                            "diag_safety_mask": saf_diag,
                            "safety_diag_available": True,
                        }

                    cp.shield.evaluate_masks_detailed = _fake_eval  # type: ignore[method-assign]

                _install_stub(cp_single)
                _install_stub(cp_batch)
                cp_single.reset(seed=0)
                cp_batch.reset(seed=0)

                for i in range(3):
                    cp_single.explain_step(obs_zero, env_7, agent_id=f"av_{i}", active=True)
                cp_batch.select_actions(
                    {f"av_{i}": obs_zero for i in range(3)},
                    {f"av_{i}": {"action_mask": env_7, "active": True} for i in range(3)},
                )

                st_s = cp_single.get_episode_shield_stats()
                st_b = cp_batch.get_episode_shield_stats()
                for key in (
                    "safety_diag_available",
                    "safety_nonempty_decision_count",
                    "safety_empty_decision_count",
                    "m3_target_divergence_count",
                ):
                    self.assertEqual(st_s[key], st_b[key], key)
                for key in (
                    "raw_unsafe_prob_mass",
                    "autonomous_safe_selection_rate",
                    "m3_target_divergence_rate",
                    "recovery_excluded_prob_mass",
                    "recovery_excluded_prob_mass_on_divergent",
                ):
                    self.assertAlmostEqual(float(st_s[key]), float(st_b[key]), places=6, msg=key)
                self.assertEqual(st_b["safety_nonempty_decision_count"], 2)
                self.assertEqual(st_b["safety_empty_decision_count"], 1)
                self.assertEqual(st_b["m3_target_divergence_count"], 1)
                self.assertAlmostEqual(st_b["m3_target_divergence_rate"], 0.5, places=6)
                self.assertAlmostEqual(st_b["recovery_excluded_prob_mass"], exp_mr_div / 2.0, places=6)
                self.assertAlmostEqual(
                    st_b["recovery_excluded_prob_mass_on_divergent"], exp_mr_div, places=6
                )
                self.assertAlmostEqual(st_b["raw_unsafe_prob_mass"], exp_du_mean, places=6)
                self.assertAlmostEqual(st_b["autonomous_safe_selection_rate"], 1.0, places=6)

    def test_shadow_manual_buffer_fallback_mlp_and_gru(self) -> None:
        # P2-2: In M2 shadow mode, execution effective_mask is unshielded E.
        # (a) Explicit diag_effective_mask == F_safe -> zero false divergence (count=0, rate=0.0, M_R=0.0).
        # (a2) Explicit diag_effective_mask strictly narrower than F_safe -> exact real divergence.
        # (b) Omitted diag_effective_mask -> divergence metrics MUST be None (never infer fake
        #     divergence from E), while raw_unsafe_prob_mass & autonomous_safe_selection_rate
        #     remain exact. Tested for both MLP (use_recurrent=False) and GRU (use_recurrent=True).
        env_m = np.array([[True] * 7 + [False, False]], dtype=bool)
        saf_m = np.array([[True] * 5 + [False] * 4], dtype=bool)
        narrow_eff = np.array([[True] * 3 + [False] * 6], dtype=bool)
        empty_saf = np.zeros((1, 9), dtype=bool)
        ones_m = np.ones((1, 9), dtype=bool)
        layout = ObservationLayout.legacy(obs_dim=38, ego_dim=11, max_cyclists=2, max_vehicles=1)
        obs_dim = layout.obs_dim
        state_dim = 16
        num_actions = 9

        for use_recurrent in (False, True):
            for case in ("explicit_aligned", "explicit_narrowed", "omitted"):
                with self.subTest(use_recurrent=use_recurrent, case=case):
                    cfg = AlgoConfig(
                        algo="mappo",
                        use_recurrent=use_recurrent,
                        use_entity_attn=False,
                        use_belief=False,
                        use_action_mask=True,
                        use_shield=True,
                        use_lagrangian=False,
                        shield_imitation_mode="safety_only",
                        shield_imitation_coef=0.008,
                        rollout_steps=4,
                        seq_len=2,
                        burn_in=0,
                        num_minibatches=2,
                        update_epochs=2,
                        rnn_hidden_dim=16,
                        actor_hidden_dims=(16,),
                        critic_hidden_dims=(16,),
                    )
                    trainer = MAPPOTrainer(
                        algo_cfg=cfg,
                        obs_dim=obs_dim,
                        state_dim=state_dim,
                        num_actions=num_actions,
                        agent_ids=["av_0"],
                        ego_dim=11,
                        max_cyclists=2,
                        max_vehicles=1,
                        obs_layout=layout,
                        seed=0,
                    )
                    trainer.shield.m2.configure("shadow", trainer.policy, True)
                    with torch.no_grad():
                        for p in trainer.policy.actor_head.parameters():
                            p.zero_()

                    buf = RolloutBuffer(
                        rollout_steps=4,
                        num_agents=1,
                        obs_dim=obs_dim,
                        state_dim=state_dim,
                        num_actions=num_actions,
                        rnn_hidden_dim=16,
                        use_belief=False,
                    )
                    for step in range(4):
                        is_empty = step == 3
                        step_diag_saf = empty_saf if is_empty else saf_m
                        if case == "explicit_aligned":
                            step_diag_eff: np.ndarray | None = (
                                np.array([[False, False, False, False, True, False, False, False, False]], dtype=bool)
                                if is_empty
                                else saf_m
                            )
                        elif case == "explicit_narrowed":
                            step_diag_eff = (
                                np.array([[False, False, False, False, True, False, False, False, False]], dtype=bool)
                                if is_empty
                                else narrow_eff
                            )
                        else:
                            step_diag_eff = None

                        buf.add(
                            obs=np.zeros((1, obs_dim), dtype=np.float32),
                            next_obs=np.zeros((1, obs_dim), dtype=np.float32),
                            global_state=np.zeros((state_dim,), dtype=np.float32),
                            next_global_state=np.zeros((state_dim,), dtype=np.float32),
                            actions=np.array([0], dtype=np.int64),
                            logprobs=np.array([-math.log(7.0)], dtype=np.float32),
                            rewards=np.array([0.0], dtype=np.float32),
                            costs=np.array([0.0], dtype=np.float32),
                            reward_values=np.array([0.0], dtype=np.float32),
                            cost_values=np.array([0.0], dtype=np.float32),
                            terminated=np.array([step == 3], dtype=bool),
                            truncated=np.array([False], dtype=bool),
                            pre_step_active=np.array([True], dtype=bool),
                            trunc_bootstrap_values=np.array([0.0], dtype=np.float32),
                            env_action_mask=env_m,
                            shield_mask=ones_m,
                            safety_mask=ones_m,
                            diag_safety_mask=step_diag_saf,
                            diag_effective_mask=step_diag_eff,
                            safety_diag_available=np.array([True], dtype=bool),
                            effective_mask=env_m,  # Shadow execution mask is unshielded E != F_safe!
                            shield_intervened=np.array([False], dtype=bool),
                            rnn_states=np.zeros((1, 16), dtype=np.float32),
                            episode_id=1,
                            step_id=step,
                        )

                    # Verify RolloutBuffer flag and minibatch exposure
                    if case == "omitted":
                        self.assertFalse(bool(buf.has_diag_effective_mask[:4].any()))
                    else:
                        self.assertTrue(bool(buf.has_diag_effective_mask[:4].all()))
                        mb_flat = next(buf.iter_flat_minibatches(1, None))
                        assert mb_flat.diag_eff_masks is not None
                        exp_row = saf_m[0] if case == "explicit_aligned" else narrow_eff[0]
                        self.assertTrue(torch.equal(mb_flat.diag_eff_masks[0], torch.as_tensor(exp_row)))
                        mb_seq = next(buf.iter_sequence_minibatches(seq_len=2, num_minibatches=1, rng=None))
                        self.assertTrue(torch.equal(mb_seq["diag_eff_masks"][0, 0], torch.as_tensor(exp_row)))

                    buf.compute_returns_and_advantages(np.zeros((1,), dtype=np.float32))
                    stats = trainer.update(buf)
                    self.assertTrue(stats["safety_diag_available"])
                    self.assertEqual(stats["safety_nonempty_decision_count"], 3)
                    self.assertEqual(stats["safety_empty_decision_count"], 1)
                    self.assertAlmostEqual(stats["raw_unsafe_prob_mass"], 2.0 / 7.0, places=5)
                    self.assertAlmostEqual(stats["autonomous_safe_selection_rate"], 1.0, places=6)

                    if case == "explicit_aligned":
                        self.assertEqual(stats["m3_target_divergence_count"], 0)
                        self.assertAlmostEqual(stats["m3_target_divergence_rate"], 0.0, places=6)
                        self.assertAlmostEqual(stats["recovery_excluded_prob_mass"], 0.0, places=6)
                        self.assertIsNone(stats["recovery_excluded_prob_mass_on_divergent"])
                    elif case == "explicit_narrowed":
                        self.assertEqual(stats["m3_target_divergence_count"], 3)
                        self.assertAlmostEqual(stats["m3_target_divergence_rate"], 1.0, places=6)
                        self.assertAlmostEqual(stats["recovery_excluded_prob_mass"], 2.0 / 7.0, places=5)
                        self.assertAlmostEqual(
                            stats["recovery_excluded_prob_mass_on_divergent"], 2.0 / 7.0, places=5
                        )
                    else:
                        self.assertEqual(stats["m3_target_divergence_count"], 0)
                        self.assertIsNone(stats["m3_target_divergence_rate"])
                        self.assertIsNone(stats["recovery_excluded_prob_mass"])
                        self.assertIsNone(stats["recovery_excluded_prob_mass_on_divergent"])

        # Verify collect_rollout() and collect_rollout_vec() in Shadow mode persist real
        # diag_effective_mask (and has_diag_effective_mask=True) so clearing stored M_R
        # still reproduces exact shadow divergence instead of comparing against execution E.
        from types import SimpleNamespace
        from marl_decision.envs.actuator import SpeedCommand
        from marl_decision.envs.preview import Candidate

        obs_dim_s = 110
        layout_s = ObservationLayout.legacy(obs_dim=obs_dim_s, ego_dim=11, max_cyclists=6, max_vehicles=5)
        env_7 = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        obs_stall = np.zeros(obs_dim_s, dtype=np.float32)
        obs_stall[0] = 0.0
        obs_stall[4] = 35.0 / 60.0
        obs_stall[5] = 0.0
        obs_stall[9] = 35.0 / 60.0
        obs_stall[10] = 1.0
        cmd_ok = SpeedCommand(
            speed=2.0, raw_speed=2.0, hard_cap=13.89,
            min_reachable=0.0, max_reachable=13.89, residual=0.0,
        )
        cands_ok = tuple(
            Candidate((cmd_ok, cmd_ok), "disjoint", None, None, False) if env_7[a] else None
            for a in range(9)
        )

        class _ShadowSingleEnv:
            m2_mode = "shadow"
            m2 = None
            max_speed = 13.89
            obs_config = SimpleNamespace(perception_range=60.0, ttc_horizon=5.0)
            obs_builder = SimpleNamespace(obs_layout=layout_s)

            def __init__(self) -> None:
                self.agents = ["av_0"]

            def _infos(self):
                return {
                    "av_0": {
                        "active": True,
                        "action_mask": env_7.copy(),
                        "m2": cands_ok,
                        "cyclist_evidence": (None,) * 6,
                        "snapshot_time": 0.0,
                        "collided": False,
                    }
                }

            def reset(self, seed=None):
                self.agents = ["av_0"]
                return {"av_0": obs_stall.copy()}, self._infos()

            def state(self):
                return np.zeros(state_dim, dtype=np.float32)

            def step(self, actions):
                return (
                    {"av_0": obs_stall.copy()},
                    {"av_0": 0.1},
                    {"av_0": False},
                    {"av_0": False},
                    self._infos(),
                )

        class _ShadowVecEnv:
            is_vector_env = True
            num_envs = 2
            m2_mode = "shadow"
            m2 = None
            max_speed = 13.89
            perception_range = 60.0
            ttc_horizon = 5.0
            obs_layout = layout_s

            def __init__(self) -> None:
                self.last_m2 = [cands_ok, cands_ok]
                self.last_cyclist_evidence = [(None,) * 6, (None,) * 6]
                self.last_snapshot_times = [0.0, 0.0]

            def reset(self, seeds):
                return (
                    np.broadcast_to(obs_stall[None, None, :], (2, 1, obs_dim_s)).copy(),
                    np.zeros((2, state_dim), dtype=np.float32),
                    np.broadcast_to(env_7[None, None, :], (2, 1, 9)).copy(),
                    np.ones((2, 1), dtype=bool),
                    np.zeros((2, 1, 18), dtype=np.float32),
                )

            def step(self, actions, next_seeds):
                obs_cur = np.broadcast_to(obs_stall[None, None, :], (2, 1, obs_dim_s)).copy()
                gs_cur = np.zeros((2, state_dim), dtype=np.float32)
                em_cur = np.broadcast_to(env_7[None, None, :], (2, 1, 9)).copy()
                return {
                    "next_obs": obs_cur,
                    "next_global_states": gs_cur,
                    "rewards": np.full((2, 1), 0.1, dtype=np.float32),
                    "costs": np.zeros((2, 1), dtype=np.float32),
                    "collided": np.zeros((2, 1), dtype=bool),
                    "terminated": np.zeros((2, 1), dtype=bool),
                    "truncated": np.zeros((2, 1), dtype=bool),
                    "post_active": np.ones((2, 1), dtype=bool),
                    "ep_done": np.zeros((2,), dtype=bool),
                    "episode_metrics": [None, None],
                    "cur_obs": obs_cur,
                    "cur_global_states": gs_cur,
                    "cur_env_masks": em_cur,
                    "cur_active": np.ones((2, 1), dtype=bool),
                    "cur_belief_targets": np.zeros((2, 1, 18), dtype=np.float32),
                }

        for use_vec in (False, True):
            with self.subTest(shadow_collector_vec=use_vec):
                cfg_s = AlgoConfig(
                    algo="mappo",
                    use_recurrent=True,
                    use_entity_attn=False,
                    use_belief=False,
                    use_action_mask=True,
                    use_shield=True,
                    use_lagrangian=False,
                    shield_ordered_projection=True,
                    shield_early_smooth_yield=True,
                    shield_imitation_mode="safety_only",
                    shield_imitation_coef=0.008,
                    rollout_steps=4 if use_vec else 2,
                    seq_len=2,
                    burn_in=0,
                    num_minibatches=1,
                    update_epochs=1,
                    rnn_hidden_dim=16,
                    actor_hidden_dims=(16,),
                    critic_hidden_dims=(16,),
                )
                tr_s = MAPPOTrainer(
                    algo_cfg=cfg_s,
                    obs_dim=obs_dim_s,
                    state_dim=state_dim,
                    num_actions=9,
                    agent_ids=("av_0",),
                    ego_dim=11,
                    max_cyclists=6,
                    max_vehicles=5,
                    obs_layout=layout_s,
                    seed=3,
                )
                with torch.no_grad():
                    for p in tr_s.policy.actor_head.parameters():
                        p.zero_()
                buf_s = tr_s.collect_rollout(_ShadowVecEnv() if use_vec else _ShadowSingleEnv())
                t_n = buf_s.ptr
                self.assertTrue(bool(buf_s.has_diag_effective_mask[:t_n].all()))
                # Execution mask stayed unshielded E (7 actions) while diag_effective_mask narrowed to 3.
                self.assertEqual(int(buf_s.effective_mask[0, 0].sum()), 7)
                self.assertEqual(int(buf_s.diag_effective_mask[0, 0].sum()), 3)
                # Force fallback path by clearing stored M_R -> must still recover exact 4/7!
                buf_s.recovery_excluded_prob_mass[:t_n].fill(np.nan)
                buf_s.m3_target_diverged[:t_n].fill(False)
                upd_s = tr_s.update(buf_s)
                self.assertEqual(upd_s["m3_target_divergence_count"], t_n)
                self.assertAlmostEqual(upd_s["m3_target_divergence_rate"], 1.0, places=6)
                self.assertAlmostEqual(upd_s["recovery_excluded_prob_mass"], 4.0 / 7.0, places=5)
                self.assertAlmostEqual(
                    upd_s["recovery_excluded_prob_mass_on_divergent"], 4.0 / 7.0, places=5
                )


class TestRunBaselineAggregationM3AndBoundaries(unittest.TestCase):
    def test_weighted_pooling_for_m3_and_divergence(self) -> None:
        ep1 = _minimal_ep_record(
            episode=1,
            seed=2000,
            include_m3=True,
            include_m3_div=True,
            include_phase=True,
            safety_nonempty_decision_count=100,
            safety_empty_decision_count=2,
            raw_unsafe_prob_mass=0.10,
            autonomous_safe_selection_rate=0.90,
            m3_target_divergence_count=2,
            m3_target_divergence_rate=0.02,
            recovery_excluded_prob_mass=0.01,
            recovery_excluded_prob_mass_on_divergent=0.50,
            main_total_substeps=200,
            drain_substeps=30,
            main_total_collisions=0,
            drain_only_collisions=0,
            main_gridlock=False,
            drain_gridlock=True,
            main_cyclist_passing_rate=0.75,
        )
        ep2 = _minimal_ep_record(
            episode=2,
            seed=2001,
            include_m3=True,
            include_m3_div=True,
            include_phase=True,
            safety_nonempty_decision_count=300,
            safety_empty_decision_count=3,
            raw_unsafe_prob_mass=0.30,
            autonomous_safe_selection_rate=0.70,
            m3_target_divergence_count=6,
            m3_target_divergence_rate=0.02,
            recovery_excluded_prob_mass=0.005,
            recovery_excluded_prob_mass_on_divergent=0.25,
            main_total_substeps=250,
            drain_substeps=50,
            main_total_collisions=1,
            drain_only_collisions=1,
            main_gridlock=False,
            drain_gridlock=False,
            main_cyclist_passing_rate=0.95,
        )
        agg = rb_mod.aggregate_metrics([ep1, ep2])
        self.assertTrue(agg["safety_diag_available"])
        self.assertEqual(agg["safety_nonempty_decision_count"], 400)
        self.assertEqual(agg["safety_empty_decision_count"], 5)
        # Weighted pooled (NOT unweighted 0.20 / 0.80):
        self.assertAlmostEqual(agg["pooled_raw_unsafe_prob_mass"], 0.25, places=6)
        self.assertAlmostEqual(agg["pooled_autonomous_safe_selection_rate"], 0.75, places=6)
        self.assertAlmostEqual(agg["raw_unsafe_prob_mass"]["mean"], 0.20, places=6)
        self.assertEqual(agg["m3_target_divergence_count"], 8)
        self.assertAlmostEqual(agg["pooled_m3_target_divergence_rate"], 8.0 / 400.0, places=6)
        self.assertAlmostEqual(
            agg["pooled_recovery_excluded_prob_mass"], (1.0 + 1.5) / 400.0, places=6
        )
        self.assertAlmostEqual(
            agg["pooled_recovery_excluded_prob_mass_on_divergent"], (1.0 + 1.5) / 8.0, places=6
        )
        # Phase boundary fields
        self.assertEqual(agg["main_total_substeps_total"], 450)
        self.assertEqual(agg["drain_substeps_total"], 80)
        self.assertEqual(agg["main_total_collisions_total"], 1)
        self.assertEqual(agg["drain_only_collisions_total"], 1)
        self.assertAlmostEqual(agg["main_gridlock_rate_pct"]["mean"], 0.0, places=6)
        self.assertAlmostEqual(agg["drain_gridlock_rate_pct"]["mean"], 50.0, places=6)
        self.assertAlmostEqual(agg["main_cyclist_passing_rate_pct"]["mean"], 85.0, places=6)
        self.assertEqual(agg["legacy_ttc_threshold_s"], 2.0)

    def test_unavailable_and_all_empty_and_legacy_return_none_never_zero(self) -> None:
        # Legacy JSON (no M3 keys, no phase keys)
        agg_legacy = rb_mod.aggregate_metrics([_minimal_ep_record()])
        self.assertIsNone(agg_legacy["safety_diag_available"])
        self.assertIsNone(agg_legacy["safety_nonempty_decision_count"])
        self.assertIsNone(agg_legacy["pooled_raw_unsafe_prob_mass"])
        self.assertIsNone(agg_legacy["pooled_m3_target_divergence_rate"])
        self.assertIsNone(agg_legacy["main_total_substeps_total"])

        # Unavailable (e.g. IDM or M2 off)
        ep_off = _minimal_ep_record(
            include_m3=True,
            include_m3_div=True,
            safety_diag_available=False,
            raw_unsafe_prob_mass=None,
            autonomous_safe_selection_rate=None,
            safety_nonempty_decision_count=0,
            safety_empty_decision_count=0,
            m3_target_divergence_count=0,
            m3_target_divergence_rate=None,
            recovery_excluded_prob_mass=None,
            recovery_excluded_prob_mass_on_divergent=None,
        )
        agg_off = rb_mod.aggregate_metrics([ep_off])
        self.assertFalse(agg_off["safety_diag_available"])
        self.assertEqual(agg_off["safety_nonempty_decision_count"], 0)
        self.assertIsNone(agg_off["pooled_raw_unsafe_prob_mass"])
        self.assertIsNone(agg_off["pooled_autonomous_safe_selection_rate"])
        self.assertIsNone(agg_off["pooled_m3_target_divergence_rate"])
        self.assertIsNone(agg_off["pooled_recovery_excluded_prob_mass"])

        # All-empty safe sets (available=True, nonempty=0, empty=4)
        ep_empty = _minimal_ep_record(
            include_m3=True,
            include_m3_div=True,
            safety_diag_available=True,
            raw_unsafe_prob_mass=None,
            autonomous_safe_selection_rate=None,
            safety_nonempty_decision_count=0,
            safety_empty_decision_count=4,
            m3_target_divergence_count=0,
            m3_target_divergence_rate=None,
            recovery_excluded_prob_mass=None,
            recovery_excluded_prob_mass_on_divergent=None,
        )
        agg_empty = rb_mod.aggregate_metrics([ep_empty])
        self.assertTrue(agg_empty["safety_diag_available"])
        self.assertEqual(agg_empty["safety_nonempty_decision_count"], 0)
        self.assertEqual(agg_empty["safety_empty_decision_count"], 4)
        self.assertIsNone(agg_empty["pooled_raw_unsafe_prob_mass"])
        self.assertIsNone(agg_empty["pooled_autonomous_safe_selection_rate"])
        self.assertIsNone(agg_empty["pooled_m3_target_divergence_rate"])

    def test_mixed_and_corrupt_m3_schemas_raise_value_error(self) -> None:
        ep_new = _minimal_ep_record(include_m3=True, include_m3_div=True)
        ep_leg = _minimal_ep_record(include_m3=False)
        with self.assertRaises(ValueError):
            rb_mod.aggregate_metrics([ep_new, ep_leg])

        # Unavailable with positive count
        ep_bad_avail = _minimal_ep_record(
            include_m3=True,
            safety_diag_available=False,
            safety_nonempty_decision_count=1,
        )
        with self.assertRaises(ValueError):
            rb_mod.aggregate_metrics([ep_bad_avail])

        # Zero nonempty with non-None rate
        ep_bad_zero = _minimal_ep_record(
            include_m3=True,
            safety_diag_available=True,
            safety_nonempty_decision_count=0,
            raw_unsafe_prob_mass=0.0,
            autonomous_safe_selection_rate=1.0,
        )
        with self.assertRaises(ValueError):
            rb_mod.aggregate_metrics([ep_bad_zero])

        # Divergence count > nonempty count
        ep_bad_div = _minimal_ep_record(
            include_m3=True,
            include_m3_div=True,
            safety_nonempty_decision_count=10,
            m3_target_divergence_count=11,
            m3_target_divergence_rate=1.0,
        )
        with self.assertRaises(ValueError):
            rb_mod.aggregate_metrics([ep_bad_div])

        # Positive recovery_excluded_prob_mass when div_cnt == 0
        ep_bad_mr0 = _minimal_ep_record(
            include_m3=True,
            include_m3_div=True,
            safety_nonempty_decision_count=10,
            m3_target_divergence_count=0,
            m3_target_divergence_rate=0.0,
            recovery_excluded_prob_mass=0.1,
            recovery_excluded_prob_mass_on_divergent=None,
        )
        with self.assertRaises(ValueError):
            rb_mod.aggregate_metrics([ep_bad_mr0])

        # Inconsistent recovery_excluded_prob_mass vs on_divergent identity
        ep_bad_mr_id = _minimal_ep_record(
            include_m3=True,
            include_m3_div=True,
            safety_nonempty_decision_count=100,
            m3_target_divergence_count=2,
            m3_target_divergence_rate=0.02,
            recovery_excluded_prob_mass=0.05,
            recovery_excluded_prob_mass_on_divergent=0.50,
        )
        with self.assertRaises(ValueError):
            rb_mod.aggregate_metrics([ep_bad_mr_id])


@unittest.skipIf(SKIP_LIVE_SUMO, "Live-SUMO integration test skipped in --fast mode")
class TestPhase42LiveSumoSmokeAndParity(unittest.TestCase):
    def test_phase1_events_off_vs_on_and_single_vs_parallel_parity_on_dev_seeds(self) -> None:
        # Strictly use dev-regression seeds (2000..2001) with short horizon; NEVER touch 3000..3099.
        env_cfg_enf = load_config(REPO_ROOT / "configs/env/south_9a_m1_m2_enforce.yaml")
        env_cfg_shd = load_config(REPO_ROOT / "configs/env/south_9a_m1_m2_shadow.yaml")
        _, algo_cfg, _ = resolve_train_experiment_configs(
            REPO_ROOT / "configs/env/south_9a_m1_m2_enforce.yaml",
            REPO_ROOT / "configs/algo/solid_m3_safety_only.yaml",
        )

        # Build a temporary untrained S0 checkpoint to test the exact M1+M2+M3 evaluation dataflow
        # without launching any training.
        from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "smoke_s0.pt"
            tmp_env = AVCyclistParallelEnv(env_cfg_enf, backend="libsumo", control_mode="rl")
            try:
                trainer = MAPPOTrainer(
                    algo_cfg=algo_cfg,
                    obs_dim=int(tmp_env.obs_builder.obs_dim),
                    state_dim=int(tmp_env.obs_builder.state_dim),
                    num_actions=int(tmp_env.num_actions),
                    agent_ids=list(tmp_env.possible_agents),
                    ego_dim=int(tmp_env.obs_builder.ego_dim),
                    max_cyclists=int(tmp_env.obs_config.max_cyclists),
                    max_vehicles=int(tmp_env.obs_config.max_vehicles),
                    obs_layout=tmp_env.obs_builder.obs_layout,
                    seed=0,
                )
                trainer.save_checkpoint(ckpt_path)
            finally:
                tmp_env.close()

            # 1) Single-process OFF vs ON parity on dev seed 2001 (short 40-step smoke).
            recs_off, sum_off = rb_mod.evaluate_baseline(
                env_config=env_cfg_enf,
                policy_name="checkpoint",
                episodes=1,
                seed=2001,
                backend="libsumo",
                max_steps=40,
                drain_cyclists=True,
                checkpoint_path=ckpt_path,
                verbose=False,
                show_progress=False,
                num_workers=1,
                phase1_events=False,
            )
            recs_on, sum_on = rb_mod.evaluate_baseline(
                env_config=env_cfg_enf,
                policy_name="checkpoint",
                episodes=1,
                seed=2001,
                backend="libsumo",
                max_steps=40,
                drain_cyclists=True,
                checkpoint_path=ckpt_path,
                verbose=False,
                show_progress=False,
                num_workers=1,
                phase1_events=True,
            )
            self.assertNotIn("phase1_events", sum_off)
            self.assertIn("phase1_events", sum_on)
            self.assertIn("phase1_events", recs_on[0])

            for key in (
                "rl_steps",
                "total_collisions",
                "cyclist_collisions",
                "av_passing_rate",
                "cyclist_passing_rate",
                "main_total_substeps",
                "drain_substeps",
                "safety_diag_available",
                "safety_nonempty_decision_count",
                "safety_empty_decision_count",
                "m3_target_divergence_count",
            ):
                self.assertEqual(recs_off[0][key], recs_on[0][key], f"OFF vs ON mismatch on {key}")
            for fkey in ("mean_av_return", "raw_unsafe_prob_mass", "autonomous_safe_selection_rate"):
                self.assertAlmostEqual(
                    float(recs_off[0][fkey]),
                    float(recs_on[0][fkey]),
                    places=6,
                    msg=f"OFF vs ON float mismatch on {fkey}",
                )
            self.assertTrue(sum_on["safety_diag_available"])
            self.assertGreater(sum_on["safety_nonempty_decision_count"], 0)
            # Strict RFC-8259 JSON check (zero NaN/Inf in phase1_events summary)
            json.dumps(sum_on["phase1_events"], allow_nan=False)

            # 2) Table 3 shadow eval on the EXACT same checkpoint produces valid M3 & divergence stats.
            recs_shd, sum_shd = rb_mod.evaluate_baseline(
                env_config=env_cfg_shd,
                policy_name="checkpoint",
                episodes=1,
                seed=2001,
                backend="libsumo",
                max_steps=40,
                drain_cyclists=True,
                checkpoint_path=ckpt_path,
                verbose=False,
                show_progress=False,
                num_workers=1,
                phase1_events=True,
            )
            self.assertTrue(sum_shd["safety_diag_available"])
            self.assertGreater(sum_shd["safety_nonempty_decision_count"], 0)
            self.assertIsNotNone(sum_shd["pooled_raw_unsafe_prob_mass"])
            self.assertIsNotNone(sum_shd["pooled_m3_target_divergence_rate"])
            self.assertIn("phase1_events", sum_shd)
            self.assertIn("phase1_events", recs_shd[0])

            # 3) Single-process (num_workers=1) vs Parallel (num_workers=2) exact parity with --phase1-events.
            recs_sp, sum_sp = rb_mod.evaluate_baseline(
                env_config=env_cfg_enf,
                policy_name="checkpoint",
                episodes=2,
                seed=2000,
                backend="libsumo",
                max_steps=30,
                drain_cyclists=True,
                checkpoint_path=ckpt_path,
                verbose=False,
                show_progress=False,
                num_workers=1,
                phase1_events=True,
            )
            recs_mp, sum_mp = rb_mod.evaluate_baseline(
                env_config=env_cfg_enf,
                policy_name="checkpoint",
                episodes=2,
                seed=2000,
                backend="libsumo",
                max_steps=30,
                drain_cyclists=True,
                checkpoint_path=ckpt_path,
                verbose=False,
                show_progress=False,
                num_workers=2,
                phase1_events=True,
            )
            self.assertEqual(len(recs_sp), 2)
            self.assertEqual(len(recs_mp), 2)
            for idx in range(2):
                for key in (
                    "episode",
                    "seed",
                    "rl_steps",
                    "total_collisions",
                    "safety_nonempty_decision_count",
                    "safety_empty_decision_count",
                    "m3_target_divergence_count",
                    "main_total_substeps",
                    "drain_substeps",
                ):
                    self.assertEqual(recs_sp[idx][key], recs_mp[idx][key], f"ep {idx} {key}")
                self.assertEqual(recs_sp[idx]["phase1_events"], recs_mp[idx]["phase1_events"])
            self.assertEqual(sum_sp["phase1_events"], sum_mp["phase1_events"])
            self.assertAlmostEqual(
                float(sum_sp["pooled_raw_unsafe_prob_mass"]),
                float(sum_mp["pooled_raw_unsafe_prob_mass"]),
                places=7,
            )
            self.assertAlmostEqual(
                float(sum_sp["pooled_autonomous_safe_selection_rate"]),
                float(sum_mp["pooled_autonomous_safe_selection_rate"]),
                places=7,
            )

            # 4) IDM baseline with --phase1-events reports safety_diag_available=False & None M3 rates.
            env_cfg_leg = load_config(REPO_ROOT / "configs/env/south_9a_legacy_explicit.yaml")
            recs_idm, sum_idm = rb_mod.evaluate_baseline(
                env_config=env_cfg_leg,
                policy_name="idm",
                episodes=1,
                seed=2001,
                backend="libsumo",
                max_steps=30,
                drain_cyclists=True,
                verbose=False,
                show_progress=False,
                num_workers=1,
                phase1_events=True,
            )
            self.assertFalse(sum_idm["safety_diag_available"])
            self.assertIsNone(sum_idm["pooled_raw_unsafe_prob_mass"])
            self.assertIsNone(sum_idm["pooled_m3_target_divergence_rate"])
            self.assertIn("phase1_events", sum_idm)
            json.dumps(sum_idm["phase1_events"], allow_nan=False)

            # 5) A2-legacy (M1 224-dim + legacy shield + safety_only) runs cleanly with --phase1-events.
            env_cfg_a2 = load_config(REPO_ROOT / "configs/env/south_9a_m1_legacy_explicit.yaml")
            recs_a2, sum_a2 = rb_mod.evaluate_baseline(
                env_config=env_cfg_a2,
                policy_name="checkpoint",
                episodes=1,
                seed=2001,
                backend="libsumo",
                max_steps=30,
                drain_cyclists=True,
                checkpoint_path=ckpt_path,
                verbose=False,
                show_progress=False,
                num_workers=1,
                phase1_events=True,
            )
            self.assertTrue(sum_a2["safety_diag_available"])
            self.assertGreater(sum_a2["safety_nonempty_decision_count"], 0)
            self.assertIsNotNone(sum_a2["pooled_raw_unsafe_prob_mass"])
            self.assertIn("phase1_events", sum_a2)
            self.assertIn("phase1_events", recs_a2[0])


if __name__ == "__main__":
    unittest.main()
