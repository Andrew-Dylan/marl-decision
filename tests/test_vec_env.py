"""Unit & integration tests for SubprocAVCyclistVecEnv (--num-envs) and parallel evaluation (--num-workers)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from marl_decision.algos import AlgoConfig, MAPPOTrainer, RolloutBuffer
from marl_decision.algos.shield import PreSamplingShield
from marl_decision.envs.vec_env import SubprocAVCyclistVecEnv
from marl_decision.utils.config import load_config
from scripts.run_baseline import evaluate_baseline
from scripts.train import train
from tests.test_utils import sumo_integration

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestVecEnvAndParallelEval(unittest.TestCase):
    def test_segmented_gae_and_chunk_isolation(self) -> None:
        """Verify RolloutBuffer segment bootstraps compute exact per-env GAE with zero cross-env leakage."""
        buf = RolloutBuffer(
            rollout_steps=6,
            num_agents=1,
            obs_dim=4,
            state_dim=6,
            num_actions=7,
            rnn_hidden_dim=8,
            belief_dim=18,
        )
        # Two segments of length 3 (env 0: slots 0..2, ep_id=1; env 1: slots 3..5, ep_id=2)
        rewards = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]
        values = [0.5, 0.5, 0.5, 5.0, 5.0, 5.0]
        ep_ids = [1, 1, 1, 2, 2, 2]
        for idx in range(6):
            buf.set_at(
                idx,
                obs=np.full((1, 4), float(idx), dtype=np.float32),
                next_obs=np.full((1, 4), float(idx + 1), dtype=np.float32),
                global_state=np.zeros((6,), dtype=np.float32),
                next_global_state=np.zeros((6,), dtype=np.float32),
                actions=np.zeros((1,), dtype=np.int64),
                logprobs=np.zeros((1,), dtype=np.float32),
                rewards=np.array([rewards[idx]], dtype=np.float32),
                costs=np.zeros((1,), dtype=np.float32),
                reward_values=np.array([values[idx]], dtype=np.float32),
                cost_values=np.zeros((1,), dtype=np.float32),
                terminated=np.array([False]),
                truncated=np.array([False]),
                pre_step_active=np.array([True]),
                trunc_bootstrap_values=np.zeros((1,), dtype=np.float32),
                env_action_mask=np.ones((1, 7), dtype=bool),
                shield_mask=np.ones((1, 7), dtype=bool),
                effective_mask=np.ones((1, 7), dtype=bool),
                shield_intervened=np.array([False]),
                rnn_states=np.zeros((1, 8), dtype=np.float32),
                episode_id=ep_ids[idx],
                step_id=idx % 3,
            )
        buf.set_size(6)

        gamma = 1.0
        gae_lambda = 1.0
        seg_boot = {
            2: np.array([4.0], dtype=np.float32),
            5: np.array([40.0], dtype=np.float32),
        }
        buf.compute_returns_and_advantages(
            seg_boot[5],
            gamma=gamma,
            gae_lambda=gae_lambda,
            segment_bootstrap_values=seg_boot,
        )

        # With gamma=1, gae_lambda=1: return[t] = sum(rewards to segment end) + seg_boot
        expected_returns = np.array([10.0, 9.0, 7.0, 100.0, 90.0, 70.0], dtype=np.float32)
        np.testing.assert_allclose(buf.returns[:, 0], expected_returns, atol=1e-5)

        # Sequence chunks must NEVER bridge slot 2 -> slot 3 across env segments
        chunks = buf.extract_active_chunks(seq_len=4)
        self.assertEqual(chunks, [(0, 0, 0, 3), (0, 3, 3, 6)])

    def test_shield_per_agent_hysteresis_reset(self) -> None:
        """Verify selective reset_hysteresis clears only the specified worker's agents."""
        cfg = AlgoConfig(use_shield=True, shield_hysteresis_steps=2)
        shield = PreSamplingShield(cfg, obs_dim=92, num_actions=7)
        shield._hyst_state["e0:av_0"] = (2, 2)
        shield._hyst_state["e0:av_1"] = (1, 1)
        shield._hyst_state["e1:av_0"] = (2, 2)

        shield.reset_hysteresis(["e0:av_0", "e0:av_1"])
        self.assertNotIn("e0:av_0", shield._hyst_state)
        self.assertNotIn("e0:av_1", shield._hyst_state)
        self.assertEqual(shield._hyst_state["e1:av_0"], (2, 2))

        shield.reset_hysteresis()
        self.assertEqual(shield._hyst_state, {})

    @sumo_integration
    def test_subproc_vec_env_rollout_and_train_cli_smoke(self) -> None:
        """End-to-end live SUMO smoke test for SubprocAVCyclistVecEnv + train.py --num-envs 2 --eval-workers 2."""
        env_cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml")
        env_cfg["scenario"]["max_steps"] = 20

        with SubprocAVCyclistVecEnv(
            env_cfg,
            num_envs=2,
            backend="libsumo",
            use_belief=True,
            belief_dim=18,
        ) as vec_env:
            self.assertEqual(vec_env.num_envs, 2)
            self.assertEqual(vec_env.obs_dim, 92)
            self.assertEqual(vec_env.state_dim, 228)

            algo_cfg = AlgoConfig.from_dict(
                load_config(REPO_ROOT / "configs" / "algo" / "mappo_belief_shield.yaml")
            )
            algo_cfg.rollout_steps = 16
            algo_cfg.update_epochs = 1
            algo_cfg.num_minibatches = 2
            algo_cfg.seq_len = 4
            algo_cfg.burn_in = 1
            algo_cfg.device = "cpu"

            trainer = MAPPOTrainer(
                obs_dim=vec_env.obs_dim,
                state_dim=vec_env.state_dim,
                num_actions=vec_env.num_actions,
                agent_ids=vec_env.possible_agents,
                algo_cfg=algo_cfg,
                ego_dim=vec_env.ego_dim,
                max_cyclists=vec_env.max_cyclists,
                max_vehicles=vec_env.max_vehicles,
                seed=7,
            )
            buf = trainer.collect_rollout(vec_env)
            self.assertEqual(buf.ptr, 16)
            self.assertEqual(trainer.total_env_steps, 16)
            stats = trainer.update(buf)
            self.assertIn("policy_loss", stats)
            self.assertIn("belief_loss", stats)
            self.assertTrue(np.isfinite(stats["policy_loss"]))

        # End-to-end CLI smoke test with --num-envs 2 and --eval-workers 2
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "vec_smoke"
            ckpt_path = train(
                [
                    "--env-config",
                    str(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"),
                    "--algo-config",
                    str(REPO_ROOT / "configs" / "algo" / "mappo_belief_shield.yaml"),
                    "--backend",
                    "libsumo",
                    "--device",
                    "cpu",
                    "--threads",
                    "1",
                    "--num-envs",
                    "2",
                    "--eval-workers",
                    "2",
                    "--rollout-steps",
                    "16",
                    "--total-timesteps",
                    "16",
                    "--eval-interval",
                    "1",
                    "--eval-episodes",
                    "2",
                    "--seed",
                    "7",
                    "--run-dir",
                    str(run_dir),
                    "--no-progress",
                    "--log-lines",
                ]
            )
            self.assertTrue(ckpt_path.exists())
            self.assertTrue((run_dir / "best_model.pt").exists())

            # Verify exact parity between num_workers=1 and num_workers=2 on checkpoint policy
            recs_1, sum_1 = evaluate_baseline(
                env_config=load_config(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"),
                policy_name="checkpoint",
                episodes=4,
                seed=100,
                backend="libsumo",
                max_steps=40,
                drain_cyclists=False,
                checkpoint_path=ckpt_path,
                verbose=False,
                show_progress=False,
                num_workers=1,
            )
            recs_2, sum_2 = evaluate_baseline(
                env_config=load_config(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"),
                policy_name="checkpoint",
                episodes=4,
                seed=100,
                backend="libsumo",
                max_steps=40,
                drain_cyclists=False,
                checkpoint_path=ckpt_path,
                verbose=False,
                show_progress=False,
                num_workers=2,
            )
            self.assertEqual(len(recs_1), 4)
            self.assertEqual(len(recs_2), 4)
            for r1, r2 in zip(recs_1, recs_2):
                self.assertEqual(r1["episode"], r2["episode"])
                self.assertEqual(r1["seed"], r2["seed"])
                self.assertEqual(r1["rl_steps"], r2["rl_steps"])
                self.assertEqual(r1["total_collisions"], r2["total_collisions"])
                self.assertAlmostEqual(r1["av_passing_rate"], r2["av_passing_rate"], places=6)
                self.assertAlmostEqual(r1["mean_av_return"], r2["mean_av_return"], places=5)
            self.assertAlmostEqual(
                float(sum_1["av_passing_rate_pct"]["mean"]),
                float(sum_2["av_passing_rate_pct"]["mean"]),
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
