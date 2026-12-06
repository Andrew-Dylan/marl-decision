"""Unit tests for M2 Oracle-IDM BC warm-start, seed isolation, and freeze_actor_updates."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from tests.test_utils import sumo_integration

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marl_decision.algos.buffer import RolloutBuffer
from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.ppo import CheckpointPolicy, MAPPOTrainer
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.utils.config import load_config
from scripts.bc_warmstart import (
    collect_idm_dataset,
    discretize_idm_step,
    train_bc_warmstart,
    validate_collect_seed_range,
)


class TestM2BCWarmstart(unittest.TestCase):
    def test_seed_isolation_rejects_eval_ranges(self) -> None:
        with self.assertRaises(ValueError):
            validate_collect_seed_range(0, 10)
        with self.assertRaises(ValueError):
            validate_collect_seed_range(1950, 60)
        with self.assertRaises(ValueError):
            validate_collect_seed_range(2000, 100)
        validate_collect_seed_range(3000, 200)
        validate_collect_seed_range(0, 10, allow_overlap=True)

    def test_discretize_idm_step_respects_thresholds_and_mask_fallback(self) -> None:
        names = AVCyclistParallelEnv.DEFAULT_ACTIONS
        full_mask = np.ones((len(names),), dtype=bool)

        self.assertEqual(
            discretize_idm_step(prev_speed=5.0, next_speed=5.5, dt=0.2, prev_lane=0, next_lane=0, env_mask=full_mask, action_names=names),
            names.index("strong_accel"),
        )
        self.assertEqual(
            discretize_idm_step(prev_speed=5.0, next_speed=5.35, dt=0.2, prev_lane=0, next_lane=0, env_mask=full_mask, action_names=names),
            names.index("accel"),
        )
        self.assertEqual(
            discretize_idm_step(prev_speed=5.0, next_speed=5.0, dt=0.2, prev_lane=0, next_lane=0, env_mask=full_mask, action_names=names),
            names.index("keep"),
        )
        self.assertEqual(
            discretize_idm_step(prev_speed=5.0, next_speed=4.75, dt=0.2, prev_lane=0, next_lane=0, env_mask=full_mask, action_names=names),
            names.index("decel"),
        )
        self.assertEqual(
            discretize_idm_step(prev_speed=5.0, next_speed=4.2, dt=0.2, prev_lane=0, next_lane=0, env_mask=full_mask, action_names=names),
            names.index("yield_stop"),
        )
        self.assertEqual(
            discretize_idm_step(prev_speed=5.0, next_speed=5.0, dt=0.2, prev_lane=0, next_lane=1, env_mask=full_mask, action_names=names),
            names.index("lane_left"),
        )

        # Red-light mask blocks accel/strong_accel/keep -> must fall back to decel (valid!)
        red_mask = full_mask.copy()
        red_mask[names.index("accel")] = False
        red_mask[names.index("strong_accel")] = False
        red_mask[names.index("keep")] = False
        chosen = discretize_idm_step(
            prev_speed=0.0,
            next_speed=0.4,
            dt=0.2,
            prev_lane=0,
            next_lane=0,
            env_mask=red_mask,
            action_names=names,
        )
        self.assertTrue(red_mask[chosen])
        self.assertEqual(chosen, names.index("decel"))

    def test_freeze_actor_updates_locks_actor_while_updating_critic(self) -> None:
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=True,
            use_entity_attn=False,
            use_belief=True,
            use_shield=False,
            use_lagrangian=False,
            rollout_steps=8,
            seq_len=4,
            num_minibatches=2,
            update_epochs=2,
            freeze_actor_updates=1,
            total_timesteps=32,
        )
        trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            ego_dim=11,
            max_cyclists=4,
            max_vehicles=5,
            agent_ids=["av_0", "av_1"],
            algo_cfg=cfg,
            seed=7,
        )
        buf = RolloutBuffer(
            rollout_steps=8,
            num_agents=2,
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            rnn_hidden_dim=cfg.rnn_hidden_dim,
            belief_dim=cfg.belief_dim,
        )
        rng = np.random.default_rng(7)
        for step_idx in range(8):
            buf.add(
                obs=rng.normal(size=(2, 92)).astype(np.float32),
                next_obs=rng.normal(size=(2, 92)).astype(np.float32),
                global_state=rng.normal(size=(228,)).astype(np.float32),
                next_global_state=rng.normal(size=(228,)).astype(np.float32),
                actions=rng.integers(0, 7, size=(2,)),
                raw_actions=rng.integers(0, 7, size=(2,)),
                logprobs=np.full((2,), -1.5, dtype=np.float32),
                rewards=rng.normal(size=(2,)).astype(np.float32),
                costs=np.zeros((2,), dtype=np.float32),
                reward_values=rng.normal(size=(2,)).astype(np.float32),
                cost_values=np.zeros((2,), dtype=np.float32),
                terminated=np.zeros((2,), dtype=bool),
                truncated=np.zeros((2,), dtype=bool),
                pre_step_active=np.ones((2,), dtype=bool),
                trunc_bootstrap_values=np.zeros((2,), dtype=np.float32),
                env_action_mask=np.ones((2, 7), dtype=bool),
                shield_mask=np.ones((2, 7), dtype=bool),
                effective_mask=np.ones((2, 7), dtype=bool),
                shield_intervened=np.zeros((2,), dtype=bool),
                rnn_states=np.zeros((2, cfg.rnn_hidden_dim), dtype=np.float32),
                episode_id=0,
                step_id=step_idx,
                belief_targets=np.zeros((2, cfg.belief_dim), dtype=np.float32),
            )
        buf.compute_returns_and_advantages(
            np.zeros((2,), dtype=np.float32),
            gamma=0.99,
            gae_lambda=0.95,
            last_cost_bootstrap_values=np.zeros((2,), dtype=np.float32),
        )

        actor_before = [p.detach().clone() for p in trainer._actor_params]
        critic_before = [p.detach().clone() for p in trainer._critic_params]

        # Update 0 (< freeze_actor_updates=1): actor stays bit-identical, critic updates
        trainer.update(buf)
        for b, p in zip(actor_before, trainer._actor_params):
            self.assertTrue(torch.equal(b, p.detach()))
        self.assertTrue(any(not torch.equal(b, p.detach()) for b, p in zip(critic_before, trainer._critic_params)))

        # Update 1 (>= freeze_actor_updates=1): actor updates normally
        trainer.update(buf)
        self.assertTrue(any(not torch.equal(b, p.detach()) for b, p in zip(actor_before, trainer._actor_params)))

    @sumo_integration
    def test_mini_bc_collect_train_and_load_checkpoint(self) -> None:
        env_cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml")
        env_cfg["scenario"]["max_steps"] = 20
        algo_cfg = AlgoConfig.from_dict(load_config(REPO_ROOT / "configs" / "algo" / "mappo_belief_shield.yaml"))
        ds = collect_idm_dataset(
            env_cfg,
            episodes=1,
            start_seed=3000,
            backend="libsumo",
            gamma=algo_cfg.gamma,
            belief_dim=algo_cfg.belief_dim,
        )
        self.assertEqual(ds["obs"].shape[2], 92)
        self.assertGreater(int(ds["valid"].sum()), 0)
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "bc_test.pt"
            summary = train_bc_warmstart(
                ds,
                env_cfg=env_cfg,
                algo_cfg=algo_cfg,
                epochs=2,
                batch_trajs=4,
                lr=1e-3,
                seed=0,
                output_ckpt=ckpt_path,
            )
            self.assertTrue(ckpt_path.exists())
            self.assertIn("train_acc", summary)
            pol_no_shd = CheckpointPolicy.from_path(ckpt_path, use_shield=False)
            self.assertFalse(pol_no_shd.shield.enabled)
            pol_shd = CheckpointPolicy.from_path(ckpt_path, use_shield=True)
            self.assertTrue(pol_shd.shield.enabled)


if __name__ == "__main__":
    unittest.main()
