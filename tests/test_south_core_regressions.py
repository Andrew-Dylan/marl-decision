"""Core South regression tests (P4):
- South 7-action / 9-action env & algo YAML contracts
- 7a and 9a ordered_shield_project_logits cascades & admissible rank-reversal
- Early smooth yield shield & admissible_action_changed_rate accounting
- PPO atomic non-finite cost rollback (params, optimizer, update_count, lambda)
- Truncation vs termination GAE bootstrapping
- Checkpoint SHA-256 & provenance validation
- South route generation sidepath legality & live 9-action SUMO smoke test
"""
from __future__ import annotations

import copy
import glob
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from marl_decision.algos.buffer import RolloutBuffer
from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.networks import ordered_shield_project_logits
from marl_decision.algos.ppo import MAPPOTrainer
from marl_decision.algos.shield import PreSamplingShield
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.metrics import MetricsTracker
from marl_decision.envs.route_generator import RouteGenerator
from marl_decision.provenance import compute_file_sha256, extract_algo_signature
from marl_decision.utils.config import load_config
from tests.test_utils import sumo_integration

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_buffer(
    *,
    rollout_steps: int,
    num_agents: int,
    obs_dim: int,
    state_dim: int,
    num_actions: int,
    rnn_hidden_dim: int,
    belief_dim: int = 18,
    seed: int = 123,
) -> RolloutBuffer:
    buf = RolloutBuffer(
        rollout_steps=rollout_steps,
        num_agents=num_agents,
        obs_dim=obs_dim,
        state_dim=state_dim,
        num_actions=num_actions,
        rnn_hidden_dim=rnn_hidden_dim,
        belief_dim=belief_dim,
    )
    rng = np.random.default_rng(seed)
    for t in range(rollout_steps):
        obs = rng.normal(size=(num_agents, obs_dim)).astype(np.float32)
        g_state = rng.normal(size=(state_dim,)).astype(np.float32)
        mask = np.ones((num_agents, num_actions), dtype=bool)
        buf.add(
            obs=obs,
            next_obs=obs,
            global_state=g_state,
            next_global_state=g_state,
            actions=rng.integers(0, num_actions, size=(num_agents,), dtype=np.int64),
            logprobs=np.full((num_agents,), -1.5, dtype=np.float32),
            rewards=np.full((num_agents,), 0.2, dtype=np.float32),
            costs=np.zeros((num_agents,), dtype=np.float32),
            reward_values=np.full((num_agents,), 0.1, dtype=np.float32),
            cost_values=np.zeros((num_agents,), dtype=np.float32),
            terminated=np.zeros((num_agents,), dtype=bool),
            truncated=np.zeros((num_agents,), dtype=bool),
            pre_step_active=np.ones((num_agents,), dtype=bool),
            trunc_bootstrap_values=np.zeros((num_agents,), dtype=np.float32),
            env_action_mask=mask,
            shield_mask=mask,
            effective_mask=mask,
            shield_intervened=np.zeros((num_agents,), dtype=bool),
            rnn_states=np.zeros((num_agents, rnn_hidden_dim), dtype=np.float32),
            episode_id=0,
            step_id=t,
            admissible_action_changed=np.array([t % 2 == 0] + [False] * (num_agents - 1), dtype=bool),
        )
    return buf


class TestSouthCoreRegressions(unittest.TestCase):
    def test_south_env_and_algo_configs_load_cleanly(self) -> None:
        cfg_7a = load_config(REPO_ROOT / "configs/env/south_7a.yaml")
        cfg_9a = load_config(REPO_ROOT / "configs/env/south_9a.yaml")

        self.assertEqual(cfg_7a["sim"]["net_file"], "maps/utbm_south.net.xml")
        self.assertEqual(cfg_9a["sim"]["net_file"], "maps/utbm_south.net.xml")
        self.assertTrue((REPO_ROOT / cfg_9a["sim"]["net_file"]).exists())

        self.assertEqual(len(cfg_7a["action"]["actions"]), 7)
        self.assertEqual(len(cfg_9a["action"]["actions"]), 9)
        self.assertIn("mild_accel", cfg_9a["action"]["actions"])
        self.assertIn("mild_decel", cfg_9a["action"]["actions"])
        self.assertAlmostEqual(float(cfg_9a["action"]["mild_accel_delta"]), 0.65)
        self.assertAlmostEqual(float(cfg_9a["action"]["mild_decel_delta"]), -0.65)
        self.assertAlmostEqual(float(cfg_9a["action"]["brake_release_jerk_mps3"]), 1.75)

        algo_files = sorted(glob.glob(str(REPO_ROOT / "configs/algo/**/*.yaml"), recursive=True))
        self.assertEqual(len(algo_files), 15)
        for path in algo_files:
            ac = AlgoConfig.from_dict(load_config(path))
            self.assertFalse(ac.use_belief)

        ours = AlgoConfig.from_dict(load_config(REPO_ROOT / "configs/algo/mappo_south_av_cyc.yaml"))
        self.assertTrue(ours.use_entity_attn and ours.use_recurrent and ours.use_shield and ours.use_lagrangian)
        self.assertTrue(ours.shield_early_smooth_yield)
        self.assertTrue(ours.shield_ordered_projection)

        nolag = AlgoConfig.from_dict(load_config(REPO_ROOT / "configs/algo/ours_south_nolag.yaml"))
        self.assertTrue(nolag.use_entity_attn and nolag.use_recurrent and nolag.use_shield)
        self.assertTrue(nolag.shield_early_smooth_yield and nolag.shield_ordered_projection)
        self.assertFalse(nolag.use_lagrangian)
        self.assertFalse(nolag.use_belief)
        self.assertEqual(nolag.total_timesteps, 614400)
        self.assertEqual(nolag.eval_interval_updates, 30)

    def test_ordered_shield_projection_7a_rank_reversal_and_9a_cascade(self) -> None:
        # 7-action rank-reversal when nominal argmax (keep=0) remains admissible
        probs_7 = torch.tensor([[0.40, 0.35, 0.25, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        logits_7 = torch.log(probs_7.clamp_min(1e-9)).requires_grad_(True)
        mask_7 = torch.tensor([[True, True, False, True, True, False, False]], dtype=torch.bool)
        proj_7 = ordered_shield_project_logits(logits_7, mask_7)
        p7 = torch.softmax(proj_7, dim=-1)
        self.assertEqual(int(p7.argmax(dim=-1).item()), 1)  # accel receives strong_accel mass -> 0.60 > 0.40
        self.assertAlmostEqual(float(p7[0, 1].item()), 0.60, places=4)
        self.assertAlmostEqual(float(p7[0, 2].item()), 0.0, places=6)
        p7[0, 1].backward()
        self.assertTrue(torch.isfinite(logits_7.grad).all())

        # 9-action cascade: strong_accel(2) -> accel(1) -> mild_accel(7) -> keep(0) -> mild_decel(8) -> decel(3) -> yield(4)
        probs_9 = torch.tensor(
            [[0.15, 0.30, 0.25, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]], dtype=torch.float32
        )
        logits_9 = torch.log(probs_9.clamp_min(1e-9))
        mask_9 = torch.tensor(
            [[True, False, False, True, True, False, False, True, True]], dtype=torch.bool
        )
        p9 = torch.softmax(ordered_shield_project_logits(logits_9, mask_9), dim=-1)
        self.assertEqual(int(p9.argmax(dim=-1).item()), 7)  # mild_accel receives 0.25+0.30+0.05 = 0.60
        self.assertAlmostEqual(float(p9[0, 7].item()), 0.60, places=4)
        self.assertAlmostEqual(float(p9[0, 0].item()), 0.25, places=4)
        self.assertAlmostEqual(float(p9[0, 1].item()), 0.0, places=6)
        self.assertAlmostEqual(float(p9[0, 2].item()), 0.0, places=6)

        # When keep(0) is also blocked, mass cascades to mild_decel(8) before decel(3)
        mask_9_brake = torch.tensor(
            [[False, False, False, True, True, False, False, False, True]], dtype=torch.bool
        )
        p9_brake = torch.softmax(ordered_shield_project_logits(logits_9, mask_9_brake), dim=-1)
        self.assertEqual(int(p9_brake.argmax(dim=-1).item()), 8)  # mild_decel
        self.assertAlmostEqual(float(p9_brake[0, 8].item()), 0.90, places=4)

    def test_ppo_atomic_rollback_on_nonfinite_episode_costs(self) -> None:
        # obs_dim = 11 ego + 1 cyclist * 9 + 1 vehicle * 9 = 29
        obs_dim, state_dim, n_act, n_ag = 29, 64, 9, 2
        for use_rec in (False, True):
            algo_cfg = AlgoConfig.from_dict(
                {
                    **load_config(REPO_ROOT / "configs/algo/mappo_south_av_cyc.yaml"),
                    "use_recurrent": use_rec,
                    "use_entity_attn": use_rec,
                    "burn_in": 2 if use_rec else 0,
                    "rollout_steps": 8,
                    "seq_len": 4,
                    "num_minibatches": 2,
                    "update_epochs": 2,
                    "device": "cpu",
                }
            )
            trainer = MAPPOTrainer(
                obs_dim=obs_dim,
                state_dim=state_dim,
                num_actions=n_act,
                agent_ids=[f"av_{i}" for i in range(n_ag)],
                algo_cfg=algo_cfg,
                ego_dim=11,
                max_cyclists=1,
                max_vehicles=1,
                seed=7,
            )
            buf = _make_dummy_buffer(
                rollout_steps=8,
                num_agents=n_ag,
                obs_dim=obs_dim,
                state_dim=state_dim,
                num_actions=n_act,
                rnn_hidden_dim=algo_cfg.rnn_hidden_dim,
                belief_dim=algo_cfg.belief_dim,
            )
            buf.compute_returns_and_advantages(
                np.zeros((n_ag,), dtype=np.float32),
                gamma=algo_cfg.gamma,
                gae_lambda=algo_cfg.gae_lambda,
                last_cost_bootstrap_values=np.zeros((n_ag,), dtype=np.float32),
            )

            params_before = [p.detach().clone() for p in trainer.policy.parameters()]
            opt_state_before = copy.deepcopy(trainer.optimizer.state_dict())
            upd_before = trainer.update_count
            lam_before = float(trainer.lagrangian.value)

            for bad_val in (float("nan"), float("inf")):
                with self.assertRaises(FloatingPointError):
                    trainer.update(buf, completed_episode_costs=[bad_val])
                for p0, p1 in zip(params_before, trainer.policy.parameters()):
                    self.assertTrue(torch.equal(p0, p1.detach()))
                self.assertEqual(trainer.update_count, upd_before)
                self.assertEqual(float(trainer.lagrangian.value), lam_before)
                self.assertEqual(
                    len(trainer.optimizer.state_dict()["state"]),
                    len(opt_state_before["state"]),
                )

            stats = trainer.update(buf, completed_episode_costs=[0.05])
            self.assertTrue(np.isfinite(stats["policy_loss"]))
            self.assertAlmostEqual(float(stats["admissible_action_changed_rate"]), 0.25, places=6)
            self.assertEqual(int(stats["admissible_changed_count"]), 4)

    def test_truncation_vs_termination_gae_and_provenance_helpers(self) -> None:
        buf_term = RolloutBuffer(
            rollout_steps=2, num_agents=1, obs_dim=4, state_dim=4, num_actions=7, rnn_hidden_dim=8
        )
        buf_trunc = RolloutBuffer(
            rollout_steps=2, num_agents=1, obs_dim=4, state_dim=4, num_actions=7, rnn_hidden_dim=8
        )
        for b, is_term, is_trunc in ((buf_term, True, False), (buf_trunc, False, True)):
            for t in range(2):
                mask = np.ones((1, 7), dtype=bool)
                b.add(
                    obs=np.zeros((1, 4), dtype=np.float32),
                    next_obs=np.zeros((1, 4), dtype=np.float32),
                    global_state=np.zeros((4,), dtype=np.float32),
                    next_global_state=np.zeros((4,), dtype=np.float32),
                    actions=np.zeros((1,), dtype=np.int64),
                    logprobs=np.zeros((1,), dtype=np.float32),
                    rewards=np.ones((1,), dtype=np.float32),
                    costs=np.zeros((1,), dtype=np.float32),
                    reward_values=np.full((1,), 2.0, dtype=np.float32),
                    cost_values=np.zeros((1,), dtype=np.float32),
                    terminated=np.array([t == 1 and is_term], dtype=bool),
                    truncated=np.array([t == 1 and is_trunc], dtype=bool),
                    pre_step_active=np.ones((1,), dtype=bool),
                    trunc_bootstrap_values=np.full((1,), 10.0 if (t == 1 and is_trunc) else 0.0, dtype=np.float32),
                    env_action_mask=mask,
                    shield_mask=mask,
                    effective_mask=mask,
                    shield_intervened=np.zeros((1,), dtype=bool),
                    rnn_states=np.zeros((1, 8), dtype=np.float32),
                    episode_id=0,
                    step_id=t,
                )
            b.compute_returns_and_advantages(
                np.zeros((1,), dtype=np.float32),
                gamma=0.9,
                gae_lambda=0.95,
            )
        self.assertAlmostEqual(float(buf_trunc.returns[1, 0] - buf_term.returns[1, 0]), 9.0, places=5)

        ac = AlgoConfig.from_dict(load_config(REPO_ROOT / "configs/algo/mappo_south_av_cyc.yaml"))
        sig = extract_algo_signature(ac)
        self.assertTrue(sig["use_shield"])
        self.assertFalse(sig["use_belief"])
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"south-checkpoint-test")
            tmp_path = Path(tf.name)
        try:
            h1 = compute_file_sha256(tmp_path)
            h2 = compute_file_sha256(tmp_path)
            self.assertEqual(h1, h2)
            self.assertEqual(len(h1), 64)
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_south_route_generator_sidepath_and_early_smooth_shield_init(self) -> None:
        cfg_9a = load_config(REPO_ROOT / "configs/env/south_9a.yaml")
        rg = RouteGenerator.from_env_config(cfg_9a, repo_root=REPO_ROOT)
        with tempfile.TemporaryDirectory() as td:
            plan = rg.write_episode_routes(Path(td) / "ep.rou.xml", seed=2000)
            self.assertEqual(len(plan.av_ids), 15)
            self.assertEqual(len(plan.cyclist_ids), 10)
            self.assertEqual(len(plan.hdv_ids), 0)
            self.assertTrue(plan.route_file.exists())
            self.assertGreater(len(rg.sidepath_bicycle_routes), 0)

        ac = AlgoConfig.from_dict(load_config(REPO_ROOT / "configs/algo/mappo_south_av_cyc.yaml"))
        shield = PreSamplingShield(ac)
        self.assertTrue(shield.early_smooth_yield)
        self.assertFalse(shield.belief_gate_initialized)

        tracker = MetricsTracker(ttc_threshold=2.0)
        tracker.reset(expected_av_ids=["av_0"], expected_cyclist_ids=["bike_0"])
        summary = tracker.compute()
        self.assertEqual(summary.cyclist_collisions, 0)
        self.assertEqual(summary.total_collisions, 0)

    def test_p5_lazy_belief_isolation_and_p6_step_vs_seq_projection_parity(self) -> None:
        from marl_decision.algos.networks import ActorCriticPolicy

        # P5: RolloutBuffer skips belief arrays when use_belief=False
        buf_nobel = RolloutBuffer(
            rollout_steps=4,
            num_agents=2,
            obs_dim=29,
            state_dim=32,
            num_actions=9,
            rnn_hidden_dim=32,
            belief_dim=18,
            use_belief=False,
        )
        self.assertIsNone(buf_nobel.belief_targets)
        self.assertIsNone(buf_nobel.belief_preds)

        # P5: PreSamplingShield skips polar-grid init when use_belief=False and belief_probs=None
        nolag_cfg = AlgoConfig.from_dict(
            {
                **load_config(REPO_ROOT / "configs/algo/ours_south_nolag.yaml"),
                "rollout_steps": 4,
                "seq_len": 4,
                "burn_in": 0,
                "num_minibatches": 1,
                "update_epochs": 1,
                "device": "cpu",
            }
        )
        shield = PreSamplingShield(nolag_cfg, obs_dim=29, num_actions=9, ego_dim=11, max_cyclists=1, max_vehicles=1)
        self.assertFalse(shield.belief_gate_initialized)
        shield.load_state_dict({"tau0_by_region": {"front_near": 0.27}, "recalib_count": 0})
        self.assertFalse(shield.belief_gate_initialized)
        shield.evaluate_masks(np.zeros((2, 29), dtype=np.float32), np.ones((2, 9), dtype=bool))
        self.assertFalse(shield.belief_gate_initialized)

        # P6.1: Single-step vs sequence actor projection parity under ordered shield projection
        torch.manual_seed(42)
        pol = ActorCriticPolicy(
            obs_dim=29,
            state_dim=32,
            num_actions=9,
            algo_cfg=nolag_cfg,
            ego_dim=11,
            max_cyclists=1,
            max_vehicles=1,
        )
        pol.eval()
        obs_seq = torch.randn(2, 4, 29)
        env_mask_seq = torch.ones(2, 4, 9, dtype=torch.bool)
        env_mask_seq[:, :, 5:7] = False
        shield_mask_seq = torch.ones(2, 4, 9, dtype=torch.bool)
        shield_mask_seq[0, 1, 2] = False  # triggers ordered projection on step 1
        shield_mask_seq[1, 2, 1:3] = False  # triggers ordered projection to mild_accel on step 2
        eff_mask_seq = env_mask_seq & shield_mask_seq

        h0 = pol.init_rnn_state(2)
        with torch.no_grad():
            seq_logits, seq_h = pol.forward_actor_seq(
                obs_seq, h0, eff_mask_seq=eff_mask_seq, env_mask_seq=env_mask_seq
            )
            step_logits_list = []
            h_cur = h0
            for t in range(4):
                l_t, h_cur, _, _ = pol.forward_actor_step(
                    obs_seq[:, t, :],
                    h_cur,
                    env_mask=env_mask_seq[:, t, :],
                    shield_mask=shield_mask_seq[:, t, :],
                )
                step_logits_list.append(l_t)
            step_logits = torch.stack(step_logits_list, dim=1)

        seq_probs = torch.softmax(seq_logits, dim=-1)
        step_probs = torch.softmax(step_logits, dim=-1)
        self.assertTrue(torch.allclose(seq_probs, step_probs, atol=1e-6))
        self.assertTrue(torch.allclose(seq_h, h_cur, atol=1e-6))

        # P7: No-Lagrangian trainer runs clean update with zero belief buffers
        trainer = MAPPOTrainer(
            obs_dim=29,
            state_dim=32,
            num_actions=9,
            agent_ids=["av_0", "av_1"],
            algo_cfg=nolag_cfg,
            ego_dim=11,
            max_cyclists=1,
            max_vehicles=1,
            seed=7,
        )
        self.assertIsNone(trainer.buffer.belief_targets)
        self.assertFalse(trainer.lagrangian.enabled)
        buf = _make_dummy_buffer(
            rollout_steps=4,
            num_agents=2,
            obs_dim=29,
            state_dim=32,
            num_actions=9,
            rnn_hidden_dim=nolag_cfg.rnn_hidden_dim,
            belief_dim=nolag_cfg.belief_dim,
        )
        buf.belief_targets = None
        buf.belief_preds = None
        buf.compute_returns_and_advantages(
            np.zeros((2,), dtype=np.float32), gamma=nolag_cfg.gamma, gae_lambda=nolag_cfg.gae_lambda
        )
        stats = trainer.update(buf)
        self.assertTrue(np.isfinite(stats["policy_loss"]))
        self.assertEqual(float(stats["lagrangian_lambda"]), 0.0)

    @sumo_integration
    def test_live_south_9a_env_rollout_smoke(self) -> None:
        cfg_9a = load_config(REPO_ROOT / "configs/env/south_9a.yaml")
        cfg_9a["scenario"]["max_steps"] = 20
        env = AVCyclistParallelEnv(cfg_9a, backend="libsumo", control_mode="rl", gui=False, repo_root=REPO_ROOT)
        try:
            obs, infos = env.reset(seed=2000)
            self.assertEqual(env.num_actions, 9)
            self.assertEqual(len(obs), 15)
            for step_idx in range(10):
                actions = {}
                for aid in env.agents:
                    mask = infos[aid]["action_mask"]
                    pref = (7, 8, 0)[step_idx % 3]
                    actions[aid] = pref if mask[pref] else int(np.flatnonzero(mask)[0])
                obs, rews, terms, truncs, infos = env.step(actions)
                for r in rews.values():
                    self.assertTrue(np.isfinite(r))
                if not env.agents:
                    break
            ep = env.get_episode_metrics()
            self.assertGreaterEqual(ep.av_mean_abs_jerk, 0.0)
            self.assertGreaterEqual(ep.av_p95_abs_jerk, 0.0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
