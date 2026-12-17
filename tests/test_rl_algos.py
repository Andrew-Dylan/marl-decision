"""Fast unit tests for Milestone M1+M2 MARL stack (GAE masks, GRU chunks, EntityAttn, M3/M4 stubs, checkpoint, SUMO smoke)."""

from __future__ import annotations

from pathlib import Path
import contextlib
import io
import tempfile
import unittest

import numpy as np
import torch
from tests.test_utils import sumo_integration

from marl_decision.algos import (
    SCHEMA_VERSION,
    ActorCriticPolicy,
    AlgoConfig,
    CheckpointPolicy,
    MAPPOTrainer,
    RolloutBuffer,
    compute_step_safety_cost,
    ensure_feasible_mask_np,
    ensure_feasible_mask_torch,
)
from marl_decision.algos.stubs import (
    BeliefModuleStub,
    LagrangianMultiplierStub,
    PreSamplingShieldStub,
)
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.utils.config import load_config
from scripts.run_baseline import evaluate_baseline
from scripts.train import train

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRLAlgosM1M2(unittest.TestCase):
    def test_active_mask_and_truncation_bootstrap_gae(self) -> None:
        buf = RolloutBuffer(
            rollout_steps=4,
            num_agents=2,
            obs_dim=8,
            state_dim=12,
            num_actions=7,
            rnn_hidden_dim=16,
            belief_dim=24,
        )
        # Step 0: agent 0 unspawned (fake huge negative reward must be ignored), agent 1 active
        # Step 1: agent 0 spawned+active, agent 1 active
        # Step 2: agent 0 terminated (arrival reward 10.0), agent 1 truncated (bootstrap=5.0)
        # Step 3: both inactive after termination/truncation (fake rewards must be ignored)
        rewards = [
            np.array([-999.0, 1.0], dtype=np.float32),
            np.array([1.0, 2.0], dtype=np.float32),
            np.array([10.0, 1.0], dtype=np.float32),
            np.array([-500.0, -500.0], dtype=np.float32),
        ]
        vals = [
            np.array([99.0, 0.5], dtype=np.float32),
            np.array([1.0, 1.0], dtype=np.float32),
            np.array([2.0, 0.5], dtype=np.float32),
            np.array([88.0, 88.0], dtype=np.float32),
        ]
        actives = [
            np.array([False, True]),
            np.array([True, True]),
            np.array([True, True]),
            np.array([False, False]),
        ]
        terms = [
            np.array([False, False]),
            np.array([False, False]),
            np.array([True, False]),
            np.array([False, False]),
        ]
        truncs = [
            np.array([False, False]),
            np.array([False, False]),
            np.array([False, True]),
            np.array([False, False]),
        ]
        boots = [
            np.zeros(2, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.array([0.0, 5.0], dtype=np.float32),
            np.zeros(2, dtype=np.float32),
        ]

        for t in range(4):
            buf.add(
                obs=np.zeros((2, 8), dtype=np.float32),
                next_obs=np.zeros((2, 8), dtype=np.float32),
                global_state=np.zeros(12, dtype=np.float32),
                next_global_state=np.zeros(12, dtype=np.float32),
                actions=np.zeros(2, dtype=np.int64),
                logprobs=np.zeros(2, dtype=np.float32),
                rewards=rewards[t],
                costs=np.zeros(2, dtype=np.float32),
                reward_values=vals[t],
                cost_values=np.zeros(2, dtype=np.float32),
                terminated=terms[t],
                truncated=truncs[t],
                pre_step_active=actives[t],
                trunc_bootstrap_values=boots[t],
                env_action_mask=np.ones((2, 7), dtype=bool),
                shield_mask=np.ones((2, 7), dtype=bool),
                effective_mask=np.ones((2, 7), dtype=bool),
                shield_intervened=np.zeros(2, dtype=bool),
                rnn_states=np.zeros((2, 16), dtype=np.float32),
                episode_id=1,
                step_id=t,
            )

        buf.compute_returns_and_advantages(
            np.array([999.0, 999.0], dtype=np.float32),
            gamma=0.99,
            gae_lambda=0.95,
        )

        # Inactive steps stay strictly 0.0
        self.assertEqual(float(buf.advantages[0, 0]), 0.0)
        self.assertEqual(float(buf.returns[0, 0]), 0.0)
        self.assertEqual(float(buf.advantages[3, 0]), 0.0)
        self.assertEqual(float(buf.advantages[3, 1]), 0.0)

        # Terminal step gets 0 bootstrap: return == 10.0
        self.assertAlmostEqual(float(buf.returns[2, 0]), 10.0, places=5)
        # Truncated step gets 0.99 * 5.0 bootstrap: return == 1.0 + 4.95 == 5.95
        self.assertAlmostEqual(float(buf.returns[2, 1]), 5.95, places=5)

        # Normalized strictly over the 5 active steps
        act_mask = buf.pre_step_active[:4]
        act_adv = buf.advantages[:4][act_mask]
        self.assertEqual(len(act_adv), 5)
        self.assertLess(abs(float(np.mean(act_adv))), 1e-6)
        self.assertAlmostEqual(float(np.std(act_adv)), 1.0, places=5)

    def test_sequence_chunk_sampler_and_burn_in(self) -> None:
        buf = RolloutBuffer(
            rollout_steps=22,
            num_agents=2,
            obs_dim=4,
            state_dim=6,
            num_actions=7,
            rnn_hidden_dim=8,
        )
        for t in range(22):
            ep_id = 1 if t < 20 else 2
            # Agent 0 active [0..19) in ep 1 and [20..22) in ep 2; terminated at t=18
            ag0_act = (t < 19) or (t >= 20)
            ag0_term = t == 18
            # Agent 1 active [2..22) across ep 1 -> ep 2 boundary (must split at t=20!)
            ag1_act = t >= 2
            buf.add(
                obs=np.full((2, 4), float(t), dtype=np.float32),
                next_obs=np.zeros((2, 4), dtype=np.float32),
                global_state=np.zeros(6, dtype=np.float32),
                next_global_state=np.zeros(6, dtype=np.float32),
                actions=np.zeros(2, dtype=np.int64),
                logprobs=np.zeros(2, dtype=np.float32),
                rewards=np.ones(2, dtype=np.float32),
                costs=np.zeros(2, dtype=np.float32),
                reward_values=np.zeros(2, dtype=np.float32),
                cost_values=np.zeros(2, dtype=np.float32),
                terminated=np.array([ag0_term, False]),
                truncated=np.zeros(2, dtype=bool),
                pre_step_active=np.array([ag0_act, ag1_act]),
                trunc_bootstrap_values=np.zeros(2, dtype=np.float32),
                env_action_mask=np.ones((2, 7), dtype=bool),
                shield_mask=np.ones((2, 7), dtype=bool),
                effective_mask=np.ones((2, 7), dtype=bool),
                shield_intervened=np.zeros(2, dtype=bool),
                rnn_states=np.full((2, 8), float(t + 1), dtype=np.float32),
                episode_id=ep_id,
                step_id=t,
            )

        chunks = buf.extract_active_chunks(seq_len=16)
        # Expected: Ag0 -> (0,0,0,16), (0,0,16,19), (0,20,20,22); Ag1 -> (1,2,2,18), (1,2,18,20), (1,20,20,22)
        self.assertEqual(
            chunks,
            [
                (0, 0, 0, 16),
                (0, 0, 16, 19),
                (0, 20, 20, 22),
                (1, 2, 2, 18),
                (1, 2, 18, 20),
                (1, 20, 20, 22),
            ],
        )

        mbs = list(
            buf.iter_sequence_minibatches(
                seq_len=16,
                burn_in=4,
                num_minibatches=1,
                rng=np.random.default_rng(0),
            )
        )
        self.assertEqual(len(mbs), 1)
        mb = mbs[0]
        self.assertEqual(tuple(mb["obs"].shape), (6, 16, 4))
        self.assertEqual(tuple(mb["burn_in_obs"].shape), (6, 4, 4))
        self.assertEqual(int(mb["valid_mask"].sum().item()), 16 + 3 + 2 + 16 + 2 + 2)
        # Exactly 2 continuation chunks ((0,0,16,19) & (1,2,18,20)) should have all 4 burn-in slots active
        full_burn_rows = (mb["burn_in_valid"].sum(dim=1) == 4).sum().item()
        self.assertEqual(full_burn_rows, 2)

    def test_entity_attn_vis_ratio_threshold_and_feasible_mask_guard(self) -> None:
        cfg = AlgoConfig(algo="mappo", use_recurrent=True, use_entity_attn=True)
        net = ActorCriticPolicy(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            algo_cfg=cfg,
            ego_dim=11,
            max_cyclists=4,
            max_vehicles=5,
        )
        net.eval()

        obs_empty = torch.zeros((2, 92), dtype=torch.float32)
        obs_empty[:, 0] = 0.5
        obs_vis04 = obs_empty.clone()
        obs_vis04[:, 11] = 0.4   # 2/5 visible rays -> MUST be treated as present (> 0.05)
        obs_vis04[:, 12] = 0.25  # rel_long

        logits_a, _, _, _ = net.forward_actor_step(obs_empty)
        logits_b, _, _, _ = net.forward_actor_step(obs_vis04)
        self.assertTrue(torch.isfinite(logits_a).all())
        self.assertTrue(torch.isfinite(logits_b).all())
        self.assertFalse(torch.allclose(logits_a, logits_b, atol=1e-6))

        # Non-empty mask feasibility guard:
        # Row 0: empty env mask -> falls back to idx=4 (yield_stop)
        # Row 1: disjoint env(only 0) & shield(blocks 0) -> falls back to env-legal idx=0
        # Row 2: non-empty intersection [0] -> preserved cleanly
        np_env = np.array(
            [
                [False] * 7,
                [True, False, False, False, False, False, False],
                [True, False, False, False, True, False, False],
            ]
        )
        np_shd = np.array(
            [
                [True] * 7,
                [False, True, True, True, True, True, True],
                [True, False, False, False, False, False, False],
            ]
        )
        eff_np = ensure_feasible_mask_np(np_env, np_shd)
        self.assertTrue(bool(eff_np[0, 4]))
        self.assertTrue(bool(eff_np[1, 0]))
        self.assertTrue(bool(eff_np[2, 0]))
        self.assertFalse(bool(eff_np[2, 4]))

        t_mask = ensure_feasible_mask_torch(torch.zeros((2, 7), dtype=torch.bool))
        self.assertTrue(bool(t_mask.all(dim=-1) is not None))
        acts, logp, _, _, _, interv = net.act_and_value(
            obs_vis04,
            torch.zeros((2, 228), dtype=torch.float32),
            net.init_rnn_state(2),
            env_mask=torch.zeros((2, 7), dtype=torch.bool),
            shield_mask=torch.zeros((2, 7), dtype=torch.bool),
            deterministic=True,
        )
        self.assertTrue(torch.isfinite(logp).all())
        self.assertTrue(torch.equal(acts, torch.tensor([4, 4])))
        self.assertTrue(bool(interv.all()))

    def test_m3_m4_stubs_and_safety_cost(self) -> None:
        self.assertEqual(AlgoConfig().belief_dim, 18)
        self.assertEqual(BeliefModuleStub().belief_dim, 18)
        self.assertEqual(load_config(REPO_ROOT / "configs" / "algo" / "mappo.yaml")["belief_dim"], 18)
        self.assertEqual(load_config(REPO_ROOT / "configs" / "algo" / "ippo.yaml")["belief_dim"], 18)
        self.assertAlmostEqual(
            compute_step_safety_cost({"collided": False, "reward_breakdown": {"min_ttc": 1.0}}),
            0.05,
            places=6,
        )
        self.assertAlmostEqual(
            compute_step_safety_cost({"collided": True, "reward_breakdown": {"min_ttc": 5.0}}),
            1.0,
            places=6,
        )
        self.assertAlmostEqual(
            compute_step_safety_cost({"collided": False, "reward_breakdown": {"min_ttc": 3.0}}),
            0.0,
            places=6,
        )
        for stub_cls in (BeliefModuleStub, PreSamplingShieldStub, LagrangianMultiplierStub):
            with self.assertRaises(NotImplementedError):
                stub_cls(enabled=True)

        for flag in ("use_belief", "use_shield", "use_lagrangian"):
            cfg = AlgoConfig(**{flag: True})
            trainer = MAPPOTrainer(
                obs_dim=92,
                state_dim=228,
                num_actions=7,
                agent_ids=["av_0"],
                algo_cfg=cfg,
            )
            self.assertEqual(getattr(trainer.config, flag), True)

    def test_checkpoint_roundtrip_and_schema_validation(self) -> None:
        cfg = AlgoConfig(algo="mappo", use_recurrent=True, use_entity_attn=True)
        trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            agent_ids=["av_0", "av_1"],
            algo_cfg=cfg,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "test.pt"
            trainer.save_checkpoint(ckpt_path)

            loaded = CheckpointPolicy.from_path(ckpt_path, stochastic=False)
            self.assertEqual(loaded.schema_version, SCHEMA_VERSION)
            loaded.reset(seed=0)

            rnn = trainer.policy.init_rnn_state(1)
            mask = np.ones((7,), dtype=bool)
            mask[5] = False
            rng = np.random.default_rng(123)
            for _ in range(5):
                obs_step = rng.normal(0.0, 0.3, size=(92,)).astype(np.float32)
                obs_step[11] = 0.4
                obs_t = torch.from_numpy(obs_step).unsqueeze(0)
                mask_t = torch.from_numpy(mask).unsqueeze(0)
                with torch.no_grad():
                    logits, rnn, _, _ = trainer.policy.forward_actor_step(
                        obs_t, rnn, env_mask=mask_t
                    )
                    ref_act = int(logits.argmax(dim=-1).item())
                got_act = loaded.select_action(obs_step, mask, agent_id="av_0", active=True)
                self.assertEqual(got_act, ref_act)

            # Corrupt schema version -> must fail cleanly
            bad_path = Path(tmp) / "bad_schema.pt"
            raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            raw["schema_version"] = "wrong_v0"
            torch.save(raw, str(bad_path))
            with self.assertRaises(ValueError):
                CheckpointPolicy.from_path(bad_path)

            # Dimension mismatch (mismatched obs_dim env vs checkpoint) -> configure_env must raise
            cfg_mismatch = load_config(REPO_ROOT / "configs" / "env" / "south_7a.yaml")
            cfg_mismatch["observation"]["max_cyclists"] = 2
            env_mismatch = AVCyclistParallelEnv(
                cfg_mismatch, backend="libsumo", control_mode="rl", gui=False, repo_root=REPO_ROOT
            )
            try:
                with self.assertRaises(ValueError):
                    loaded.configure_env(env_mismatch)
            finally:
                env_mismatch.close()

    @sumo_integration
    def test_live_sumo_smoke_ippo_mlp_and_mappo_entity_gru_plus_eval(self) -> None:
        cfg_env = load_config(REPO_ROOT / "configs" / "env" / "south_7a.yaml")
        cfg_ippo = AlgoConfig.from_dict(
            {
                **load_config(REPO_ROOT / "configs" / "algo" / "ippo.yaml"),
                "rollout_steps": 16,
                "num_minibatches": 2,
                "update_epochs": 2,
            }
        )
        env = AVCyclistParallelEnv(cfg_env, backend="libsumo", control_mode="rl", gui=False, repo_root=REPO_ROOT)
        try:
            trainer = MAPPOTrainer(
                obs_dim=env.obs_builder.obs_dim,
                state_dim=env.obs_builder.state_dim,
                num_actions=env.num_actions,
                agent_ids=env.possible_agents,
                algo_cfg=cfg_ippo,
                ego_dim=env.obs_builder.ego_dim,
                max_cyclists=env.obs_config.max_cyclists,
                max_vehicles=env.obs_config.max_vehicles,
                seed=7,
            )
            buf = trainer.collect_rollout(env)
            stats = trainer.update(buf)
            self.assertGreater(stats["active_steps"], 0.0)
            self.assertTrue(np.isfinite(stats["policy_loss"]))
            for p in trainer.policy.parameters():
                self.assertTrue(torch.isfinite(p).all())
        finally:
            env.close()

        # Full end-to-end train.py + periodic checkpoint eval + standalone run_baseline checkpoint eval
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "mappo_entity_gru_smoke"
            train_args = [
                "--env-config",
                str(REPO_ROOT / "configs" / "env" / "south_7a.yaml"),
                "--algo-config",
                str(REPO_ROOT / "configs" / "algo" / "mappo_south_av_cyc.yaml"),
                "--total-timesteps",
                "24",
                "--rollout-steps",
                "12",
                "--eval-interval",
                "2",
                "--eval-episodes",
                "1",
                "--run-dir",
                str(run_dir),
                "--seed",
                "9",
                "--threads",
                "2",
                "--no-progress",
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                ckpt = train(train_args)
            self.assertTrue(ckpt.exists())
            self.assertTrue((run_dir / "best_model.pt").exists())
            self.assertTrue((run_dir / "metrics.jsonl").exists())
            self.assertTrue((run_dir / "resolved_config.json").exists())

            recs, summary = evaluate_baseline(
                env_config=cfg_env,
                policy_name="checkpoint",
                episodes=1,
                seed=99,
                backend="libsumo",
                max_steps=40,
                drain_cyclists=False,
                checkpoint_path=ckpt,
                verbose=False,
            )
            self.assertEqual(len(recs), 1)
            self.assertIn("mean_av_return", summary)


if __name__ == "__main__":
    unittest.main()
