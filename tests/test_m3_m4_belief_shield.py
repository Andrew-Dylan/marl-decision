"""Unit tests for Phase 2 (M3 Online 18d Belief, M4 Conformal Shield, Lagrangian, DRAC, XAI, train --resume/--init-weights)."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from tests.test_utils import sumo_integration

from marl_decision.algos import (
    ActorCriticPolicy,
    AlgoConfig,
    BeliefModule,
    CheckpointPolicy,
    LagrangianMultiplier,
    MAPPOTrainer,
    PreSamplingShield,
    RolloutBuffer,
    compute_masked_belief_loss,
    ordered_shield_project_logits,
)
from marl_decision.envs.metrics import MetricsTracker
from marl_decision.envs.observation import SimSnapshot, VehicleState
from marl_decision.envs.visibility import get_polar_region_masks
from marl_decision.utils.config import load_config
from scripts.run_baseline import evaluate_baseline
from scripts.train import train

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestM3M4BeliefShield(unittest.TestCase):
    def test_m3_belief_module_and_entity_attn_weights(self) -> None:
        # Sparse negative-bias initialization (~0.047)
        bm = BeliefModule(128, 18)
        logits0 = bm(torch.zeros((4, 128), dtype=torch.float32))
        self.assertEqual(tuple(logits0.shape), (4, 18))
        self.assertLess(float(torch.sigmoid(logits0).mean().item()), 0.10)

        # Turnkey CALM-27 YAML presets load with expected flags
        cfg_ours = AlgoConfig.from_dict(load_config(REPO_ROOT / "configs" / "algo" / "mappo_belief_shield.yaml"))
        cfg_nobel = AlgoConfig.from_dict(load_config(REPO_ROOT / "configs" / "algo" / "mappo_wo_belief.yaml"))
        cfg_noshd = AlgoConfig.from_dict(load_config(REPO_ROOT / "configs" / "algo" / "mappo_wo_shield.yaml"))
        cfg_static = AlgoConfig.from_dict(load_config(REPO_ROOT / "configs" / "algo" / "mappo_static_calib.yaml"))
        self.assertTrue(cfg_ours.use_belief and cfg_ours.use_shield and cfg_ours.use_lagrangian)
        self.assertFalse(cfg_ours.shield_static_calib)
        self.assertFalse(cfg_nobel.use_belief)
        self.assertTrue(cfg_nobel.use_shield)
        self.assertTrue(cfg_noshd.use_belief)
        self.assertFalse(cfg_noshd.use_shield)
        self.assertTrue(cfg_noshd.use_lagrangian)
        self.assertTrue(cfg_static.shield_static_calib)

        # MDP v2 presets inherit calibrated crash-avoidance reward while v1 stays backward-compatible
        for preset in ("utbm_easy_v2", "utbm_medium_v2", "utbm_hard_v2"):
            v2_rew = load_config(REPO_ROOT / "configs" / "env" / f"{preset}.yaml")["reward"]
            self.assertEqual(float(v2_rew["w_collision"]), -180.0)
            self.assertEqual(float(v2_rew["w_cyclist_collision"]), -300.0)
            self.assertEqual(float(v2_rew["w_efficiency"]), 0.45)
            self.assertEqual(float(v2_rew["w_goal_bonus"]), 30.0)
        v1_rew = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")["reward"]
        self.assertEqual(float(v1_rew["w_collision"]), -100.0)
        self.assertEqual(float(v1_rew["w_efficiency"]), 1.0)

        # ActorCriticPolicy with EntityAttn + GRU + Belief
        net = ActorCriticPolicy(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            algo_cfg=cfg_ours,
            ego_dim=11,
            max_cyclists=4,
            max_vehicles=5,
        )
        obs_empty = torch.zeros((2, 92), dtype=torch.float32)
        obs_empty[:, 0] = 0.5
        _, attn_empty = net.actor_encoder(obs_empty, return_attn=True)
        self.assertEqual(tuple(attn_empty.shape), (2, 9))
        self.assertTrue(torch.allclose(attn_empty, torch.zeros_like(attn_empty)))

        obs_ent = obs_empty.clone()
        obs_ent[:, 11] = 0.6  # visible cyclist
        obs_ent[:, 47] = 1.0  # visible vehicle
        _, attn_ent = net.actor_encoder(obs_ent, return_attn=True)
        self.assertTrue(torch.allclose(attn_ent.sum(dim=-1), torch.ones(2), atol=1e-5))

        step_default = net.forward_actor_step(obs_ent)
        self.assertEqual(len(step_default), 4)
        logits, _, _, _, aux = net.forward_actor_step(obs_ent, return_aux=True)
        self.assertEqual(tuple(logits.shape), (2, 7))
        self.assertEqual(tuple(aux["belief_probs"].shape), (2, 18))
        self.assertEqual(tuple(aux["attn_weights"].shape), (2, 9))

        # Gradient flow through sequence forward + masked BCE
        obs_seq = obs_ent.unsqueeze(1).repeat(1, 3, 1)
        init_rnn = net.init_rnn_state(2)
        logits_seq, _, b_logits_seq = net.forward_actor_seq(obs_seq, init_rnn, return_belief=True)
        self.assertEqual(tuple(logits_seq.shape), (2, 3, 7))
        self.assertEqual(tuple(b_logits_seq.shape), (2, 3, 18))
        targets = torch.zeros((2, 3, 18), dtype=torch.float32)
        targets[:, :, 0] = 1.0
        valid = torch.tensor([[True, True, False], [True, True, True]])
        b_loss = compute_masked_belief_loss(b_logits_seq, targets, valid_mask=valid, pos_weight=4.0)
        b_loss.backward()
        self.assertIsNotNone(net.belief_module.fc2.weight.grad)
        self.assertTrue(torch.isfinite(net.belief_module.fc2.weight.grad).all())

    def test_m4_presampling_shield_layers_and_creep_no_freeze(self) -> None:
        # Zero test-time ground-truth leakage across shield & CheckpointPolicy inference signatures
        for fn in (
            PreSamplingShield.evaluate_masks,
            CheckpointPolicy.select_action,
            CheckpointPolicy.select_actions,
            CheckpointPolicy.explain_step,
        ):
            params = inspect.signature(fn).parameters
            self.assertNotIn("snapshot", params)
            self.assertNotIn("env", params)

        cfg = AlgoConfig(
            use_belief=True,
            belief_dim=18,
            use_shield=True,
            shield_ttc_threshold=3.0,
            shield_hard_ttc_threshold=1.8,
            shield_default_tau0=0.25,
            shield_creep_speed_mps=4.5,
        )
        shield = PreSamplingShield(cfg, obs_dim=92, num_actions=7, ego_dim=11, max_cyclists=4, max_vehicles=5)
        env_mask = np.ones((7,), dtype=bool)

        # 1. Layer 1: moderate visible cyclist TTC (2.6s) blocks accel(1) & strong_accel(2), preserves keep(0)/decel(3)/yield(4)
        obs_vis_warn = np.zeros((92,), dtype=np.float32)
        obs_vis_warn[0] = 8.0 / 13.89
        obs_vis_warn[4] = 15.0 / 60.0
        obs_vis_warn[11] = 1.0            # visible cyclist
        obs_vis_warn[12] = 22.0 / 60.0    # rel_long = 22m
        obs_vis_warn[13] = 2.0 / 60.0
        obs_vis_warn[16] = 2.6 / 5.0      # ttc = 2.6s
        shd_w, vis_w, bel_w = shield.evaluate_masks(obs_vis_warn, env_mask)
        self.assertTrue(bool(shd_w[0]))
        self.assertFalse(bool(shd_w[1]))
        self.assertFalse(bool(shd_w[2]))
        self.assertTrue(bool(shd_w[3] and shd_w[4]))
        self.assertFalse(bool(vis_w[1]))
        self.assertTrue(bool(bel_w.all()))

        # 2. Layer 1: imminent visible cyclist TTC (0.8s) enforces emergency yield_stop(4) by blocking decel(3) too
        obs_vis_hard = obs_vis_warn.copy()
        obs_vis_hard[12] = 6.0 / 60.0
        obs_vis_hard[16] = 0.8 / 5.0
        shd_h, _, _ = shield.evaluate_masks(obs_vis_hard, env_mask)
        self.assertFalse(bool(shd_h[0] or shd_h[1] or shd_h[2] or shd_h[3] or shd_h[5] or shd_h[6]))
        self.assertTrue(bool(shd_h[4]))

        # 2b. Adjacent-lane motorized side-swipe guard blocks lane_left(5) when vehicle alongside at rel_lat=+3m
        obs_adj = np.zeros((92,), dtype=np.float32)
        obs_adj[0] = 6.0 / 13.89
        obs_adj[4] = 30.0 / 60.0
        obs_adj[47] = 1.0
        obs_adj[48] = 2.0 / 60.0
        obs_adj[49] = 3.0 / 60.0
        shd_adj, vis_adj, _ = shield.evaluate_masks(obs_adj, env_mask)
        self.assertFalse(bool(vis_adj[5]))
        self.assertTrue(bool(shd_adj[0]))

        # 2c. Low-speed standstill completion (0.5 m/s) behind stopped cyclist / leader must block keep(0)
        obs_stop_cyc = np.zeros((92,), dtype=np.float32)
        obs_stop_cyc[0] = 0.5 / 13.89
        obs_stop_cyc[4] = 15.0 / 60.0
        obs_stop_cyc[11] = 1.0
        obs_stop_cyc[12] = 3.4 / 60.0
        obs_stop_cyc[14] = -0.5 / 15.0
        obs_stop_cyc[16] = 5.0 / 5.0
        obs_stop_cyc[17] = 1.0
        shd_scyc, _, _ = shield.evaluate_masks(obs_stop_cyc, env_mask)
        self.assertFalse(bool(shd_scyc[0] or shd_scyc[1] or shd_scyc[2]))
        self.assertTrue(bool(shd_scyc[4]))

        obs_stop_ldr = np.zeros((92,), dtype=np.float32)
        obs_stop_ldr[0] = 0.5 / 13.89
        obs_stop_ldr[4] = 15.0 / 60.0
        obs_stop_ldr[47] = 1.0
        obs_stop_ldr[48] = 5.1 / 60.0
        obs_stop_ldr[50] = -0.5 / 15.0
        obs_stop_ldr[53] = 1.0
        shd_sldr, _, _ = shield.evaluate_masks(obs_stop_ldr, env_mask)
        self.assertFalse(bool(shd_sldr[0] or shd_sldr[1] or shd_sldr[2]))
        self.assertTrue(bool(shd_sldr[4]))

        obs_zero_ldr = obs_stop_ldr.copy()
        obs_zero_ldr[0] = 0.0
        obs_zero_ldr[50] = 0.0
        shd_zldr, _, _ = shield.evaluate_masks(obs_zero_ldr, env_mask)
        self.assertTrue(bool(shd_zldr[0]))
        self.assertFalse(bool(shd_zldr[1] or shd_zldr[2]))

        # 2d. Opposite-lane oncoming vehicle (rel_lat=3.2m, cos_dtheta=-1) must NOT false-alarm OBB TTC
        obs_opp = np.zeros((92,), dtype=np.float32)
        obs_opp[0] = 8.0 / 13.89
        obs_opp[4] = 20.0 / 60.0
        obs_opp[47] = 1.0
        obs_opp[48] = 6.0 / 60.0
        obs_opp[49] = 3.2 / 60.0
        obs_opp[50] = -16.0 / 15.0
        obs_opp[53] = -1.0
        shd_opp, _, _ = shield.evaluate_masks(obs_opp, env_mask)
        self.assertTrue(bool(shd_opp[0] and shd_opp[1] and shd_opp[2]))
        self.assertFalse(bool(shd_opp[5]))

        # 3. Layer 2: Occlusion conformal belief gate blocks keep & slow-decel above high speed (8.0 m/s),
        #    allows decel(3) around medium speed (6.0 m/s), and UNBLOCKS keep(0) at creep_speed (4.0 m/s)!
        obs_occ = np.zeros((92,), dtype=np.float32)
        obs_occ[0] = 8.0 / 13.89
        obs_occ[4] = 10.0 / 60.0   # near junction
        obs_occ[47] = 1.0          # occluder vehicle present within 35m
        obs_occ[48] = 12.0 / 60.0
        obs_occ[49] = -3.0 / 60.0  # lateral adjacent lane
        obs_occ[50] = 0.0
        obs_occ[51] = 0.0

        b_probs = np.zeros((18,), dtype=np.float32)
        reg_masks = get_polar_region_masks(18)
        b_probs[reg_masks["front_near"]] = 0.65

        shd_fast, vis_fast, bel_fast = shield.evaluate_masks(obs_occ, env_mask, belief_probs=b_probs)
        self.assertTrue(bool(vis_fast[0] and vis_fast[3]))
        self.assertFalse(bool(bel_fast[0] or bel_fast[1] or bel_fast[2] or bel_fast[3] or bel_fast[5] or bel_fast[6]))
        self.assertTrue(bool(shd_fast[4]))

        obs_med = obs_occ.copy()
        obs_med[0] = 6.0 / 13.89
        shd_med, _, bel_med = shield.evaluate_masks(obs_med, env_mask, belief_probs=b_probs)
        self.assertFalse(bool(bel_med[0]))
        self.assertTrue(bool(bel_med[3] and shd_med[3] and shd_med[4]))

        obs_creep = obs_occ.copy()
        obs_creep[0] = 4.0 / 13.89
        shd_creep, _, bel_creep = shield.evaluate_masks(obs_creep, env_mask, belief_probs=b_probs)
        self.assertTrue(bool(bel_creep[0]))  # keep allowed at creep speed -> no freezing!
        self.assertFalse(bool(bel_creep[1] or bel_creep[2] or bel_creep[5] or bel_creep[6]))
        self.assertTrue(bool(shd_creep[0]))

        # 2e. Turn-aware right_hook_lateral gate: straight only blocks lane_right(6), right-turn blocks speed
        obs_turn_hook = np.zeros((92,), dtype=np.float32)
        obs_turn_hook[0] = 8.0 / 13.89
        obs_turn_hook[4] = 20.0 / 60.0
        obs_turn_hook[6:9] = np.array([0.0, 1.0, 0.0], dtype=np.float32)  # straight
        obs_turn_hook[47] = 1.0
        obs_turn_hook[48] = 12.0 / 60.0
        obs_turn_hook[49] = 3.0 / 60.0
        obs_turn_hook[53] = 1.0
        b_right = np.zeros((18,), dtype=np.float32)
        b_right[shield.right_lateral_mask] = 0.70

        shd_st, _, bel_st = shield.evaluate_masks(obs_turn_hook, env_mask, belief_probs=b_right)
        self.assertTrue(bool(bel_st[0] and bel_st[1] and shd_st[0] and shd_st[1]))
        self.assertFalse(bool(bel_st[6] or shd_st[6]))

        obs_turn_r = obs_turn_hook.copy()
        obs_turn_r[6:9] = np.array([0.0, 0.0, 1.0], dtype=np.float32)  # right turn
        shd_rt, _, bel_rt = shield.evaluate_masks(obs_turn_r, env_mask, belief_probs=b_right)
        self.assertFalse(bool(bel_rt[0] or bel_rt[1] or bel_rt[2]))
        self.assertFalse(bool(shd_rt[0] or shd_rt[1] or shd_rt[2]))

        # 2f. Strong-accel (+3.0 m/s^2) surge guard blocks strong_accel(2) before accel(1)/keep(0)
        obs_sa = np.zeros((92,), dtype=np.float32)
        obs_sa[0] = 4.0 / 13.89
        obs_sa[4] = 20.0 / 60.0
        obs_sa[11] = 1.0
        obs_sa[12] = 21.0 / 60.0
        obs_sa[14] = -4.0 / 15.0
        obs_sa[16] = 4.35 / 5.0
        obs_sa[17] = 1.0
        shd_sa, _, _ = shield.evaluate_masks(obs_sa, env_mask)
        self.assertTrue(bool(shd_sa[0] and shd_sa[1]))
        self.assertFalse(bool(shd_sa[2]))

        # 2g. Contested junction speed cap (11 m/s -> yield_stop, 5 m/s -> keep allowed) & stationary zero-deadlock
        obs_junc_fast = np.zeros((92,), dtype=np.float32)
        obs_junc_fast[0] = 11.0 / 13.89
        obs_junc_fast[4] = 12.0 / 60.0
        obs_junc_fast[47] = 1.0
        obs_junc_fast[48] = 10.0 / 60.0
        obs_junc_fast[49] = -6.0 / 60.0
        obs_junc_fast[50] = (6.0 * 0.4359 - 11.0) / 15.0
        obs_junc_fast[51] = 5.4 / 15.0
        obs_junc_fast[53] = 0.4359
        obs_junc_fast[54] = 0.9
        shd_jf, _, _ = shield.evaluate_masks(obs_junc_fast, env_mask)
        self.assertFalse(bool(shd_jf[0] or shd_jf[1] or shd_jf[2] or shd_jf[3]))
        self.assertTrue(bool(shd_jf[4]))

        obs_junc_slow = obs_junc_fast.copy()
        obs_junc_slow[0] = 5.0 / 13.89
        obs_junc_slow[50] = (6.0 * 0.4359 - 5.0) / 15.0
        shd_js, _, _ = shield.evaluate_masks(obs_junc_slow, env_mask)
        self.assertTrue(bool(shd_js[0]))

        obs_junc_stat = np.zeros((92,), dtype=np.float32)
        obs_junc_stat[0] = 0.0
        obs_junc_stat[5] = 1.0
        obs_junc_stat[47] = 1.0
        obs_junc_stat[48] = 2.0 / 60.0
        obs_junc_stat[49] = 4.0 / 60.0
        obs_junc_stat[53] = 0.0
        obs_junc_stat[54] = 1.0
        shd_jstat, _, _ = shield.evaluate_masks(obs_junc_stat, env_mask)
        self.assertTrue(bool(shd_jstat[1]))

    def test_closed_loop_mondrian_recalibration_vs_static_calib(self) -> None:
        cfg_dyn = AlgoConfig(
            use_recurrent=True,
            use_entity_attn=True,
            use_belief=True,
            use_shield=True,
            use_lagrangian=True,
            shield_min_calib_episodes=6,
            shield_static_calib=False,
        )
        cfg_stat = AlgoConfig.from_dict({**cfg_dyn.to_dict(), "shield_static_calib": True})
        dyn_shd = PreSamplingShield(cfg_dyn)
        stat_shd = PreSamplingShield(cfg_stat)
        init_tau0 = dict(stat_shd.tau0_by_region)

        # Feed 10 episodes with strong well-calibrated signals
        for ep in range(10):
            probs = np.full((20, 18), 0.04, dtype=np.float32)
            targs = np.zeros((20, 18), dtype=np.float32)
            if ep % 2 == 0:
                probs[:6, :] = 0.85
                targs[:6, :] = 1.0
            dyn_shd.record_episode(probs, targs)
            stat_shd.record_episode(probs, targs)

        dyn_shd.recalibrate(np.random.default_rng(1))
        stat_shd.recalibrate(np.random.default_rng(1))

        self.assertEqual(dyn_shd.recalib_count, 1)
        self.assertEqual(stat_shd.recalib_count, 0)
        self.assertEqual(stat_shd.tau0_by_region, init_tau0)
        self.assertNotEqual(dyn_shd.tau0_by_region["front_near"], init_tau0["front_near"])
        for r_name in dyn_shd.region_masks:
            self.assertGreater(dyn_shd.tau0_by_region[r_name], dyn_shd.tau1_by_region[r_name])

        # Verify conformal floors hold (>=0.14 / >=0.24) even under noisy low positive probabilities (0.05)
        noisy_shd = PreSamplingShield(cfg_dyn)
        for _ in range(10):
            noisy_shd.record_episode(
                np.full((20, 18), 0.05, dtype=np.float32),
                np.ones((20, 18), dtype=np.float32),
            )
        noisy_shd.recalibrate(np.random.default_rng(2))
        self.assertGreaterEqual(noisy_shd.tau1_by_region["front_near"], 0.14)
        self.assertGreaterEqual(noisy_shd.tau0_by_region["front_near"], 0.24)

        # Checkpoint roundtrip preserves recalibrated tau0_by_region & recalib_count
        trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            agent_ids=["av_0"],
            algo_cfg=cfg_dyn,
        )
        trainer.shield.load_state_dict(dyn_shd.state_dict())
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = trainer.save_checkpoint(Path(tmp) / "calib.pt")
            loaded = CheckpointPolicy.from_path(ckpt)
            self.assertEqual(loaded.shield.recalib_count, 1)
            self.assertAlmostEqual(
                loaded.shield.tau0_by_region["front_near"],
                dyn_shd.tau0_by_region["front_near"],
                places=6,
            )

            # Schema compatibility: v1.0 legacy non-belief succeeds; v1.0 with use_belief fails cleanly
            raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)
            raw["schema_version"] = "mdp_v2_1.0"
            v1_bad_path = Path(tmp) / "legacy_bad.pt"
            torch.save(raw, str(v1_bad_path))
            with self.assertRaises(ValueError):
                CheckpointPolicy.from_path(v1_bad_path)

            legacy_trainer = MAPPOTrainer(
                obs_dim=92,
                state_dim=228,
                num_actions=7,
                agent_ids=["av_0"],
                algo_cfg=AlgoConfig(use_recurrent=True, use_entity_attn=True),
            )
            v1_ok_path = legacy_trainer.save_checkpoint(Path(tmp) / "legacy_ok.pt")
            v1_raw = torch.load(str(v1_ok_path), map_location="cpu", weights_only=False)
            v1_raw["schema_version"] = "mdp_v2_1.0"
            torch.save(v1_raw, str(v1_ok_path))
            loaded_v1 = CheckpointPolicy.from_path(v1_ok_path)
            self.assertEqual(loaded_v1.schema_version, "mdp_v2_1.0")

    def test_lagrangian_cost_critic_kl_early_stop_and_lr_anneal(self) -> None:
        lam = LagrangianMultiplier(
            enabled=True, lambda_init=0.0, lr=0.5, cost_limit=0.05, lambda_max=2.0
        )
        self.assertAlmostEqual(lam.update(0.25), 0.1, places=6)
        self.assertAlmostEqual(lam.update(2.0), 0.1 + 0.5 * 1.95, places=6)
        rew_adv = torch.tensor([1.0, 1.0])
        cost_adv = torch.tensor([0.0, 2.0])
        comb = lam.combine_advantages(rew_adv, cost_adv)
        self.assertGreater(float(comb[0].item()), float(comb[1].item()))

        cfg = AlgoConfig(
            use_recurrent=False,
            use_entity_attn=False,
            use_belief=True,
            use_shield=True,
            use_lagrangian=True,
            lr=1.0e-2,
            lr_anneal=True,
            target_kl=1e-7,
            rollout_steps=8,
            num_minibatches=2,
            update_epochs=6,
            total_timesteps=100,
        )
        trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            agent_ids=["av_0"],
            algo_cfg=cfg,
        )
        trainer.total_env_steps = 50
        rng = np.random.default_rng(0)
        buf = RolloutBuffer(
            rollout_steps=8,
            num_agents=1,
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            rnn_hidden_dim=128,
            belief_dim=18,
        )
        for t in range(8):
            bt = np.zeros((1, 18), dtype=np.float32)
            bt[0, t % 6] = 1.0
            shd_m = np.ones((1, 7), dtype=bool)
            if t % 2 == 0:
                shd_m[0, 2] = False
            buf.add(
                obs=rng.normal(0.0, 0.5, size=(1, 92)).astype(np.float32),
                next_obs=np.zeros((1, 92), dtype=np.float32),
                global_state=np.zeros(228, dtype=np.float32),
                next_global_state=np.zeros(228, dtype=np.float32),
                actions=np.array([t % 2], dtype=np.int64),
                logprobs=np.array([-1.9], dtype=np.float32),
                rewards=np.array([float(t) * 0.2], dtype=np.float32),
                costs=np.array([0.25], dtype=np.float32),
                reward_values=np.array([0.0], dtype=np.float32),
                cost_values=np.array([0.0], dtype=np.float32),
                terminated=np.array([t == 7]),
                truncated=np.array([False]),
                pre_step_active=np.array([True]),
                trunc_bootstrap_values=np.array([0.0], dtype=np.float32),
                env_action_mask=np.ones((1, 7), dtype=bool),
                shield_mask=shd_m,
                effective_mask=shd_m,
                shield_intervened=np.array([t % 2 == 0]),
                rnn_states=np.zeros((1, 128), dtype=np.float32),
                episode_id=1,
                step_id=t,
                belief_targets=bt,
            )
        buf.compute_returns_and_advantages(
            np.zeros(1, dtype=np.float32),
            last_cost_bootstrap_values=np.zeros(1, dtype=np.float32),
        )
        stats = trainer.update(buf, completed_episode_costs=[2.0])
        self.assertAlmostEqual(stats["lr"], 0.005, places=6)
        belief_grp = [pg for pg in trainer.optimizer.param_groups if pg.get("name") == "belief"]
        self.assertEqual(len(belief_grp), 1)
        self.assertAlmostEqual(float(belief_grp[0]["lr"]), 5e-4, places=6)
        self.assertLess(stats["epochs_ran"], 6.0)
        self.assertGreater(stats["belief_loss"], 0.0)
        self.assertGreaterEqual(stats["shield_imitation_loss"], 0.0)
        self.assertTrue(
            all(
                p.grad is not None and bool(torch.isfinite(p.grad).all().item())
                for p in trainer.policy.actor_head.parameters()
            )
        )
        self.assertGreaterEqual(stats["cost_value_loss"], 0.0)
        self.assertGreater(stats["lagrangian_lambda"], 0.0)

        # Warmup gate: recalibration must NOT fire until update_count >= shield_calib_warmup_updates
        warm_cfg = AlgoConfig(
            use_belief=True,
            use_shield=True,
            shield_calib_warmup_updates=3,
            shield_recalib_interval_updates=1,
            shield_min_calib_episodes=4,
            rollout_steps=8,
            num_minibatches=2,
            update_epochs=1,
        )
        warm_trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            agent_ids=["av_0"],
            algo_cfg=warm_cfg,
        )
        for _ in range(5):
            warm_trainer.shield.record_episode(
                np.full((6, 18), 0.7, dtype=np.float32),
                np.ones((6, 18), dtype=np.float32),
            )
        warm_trainer.update(buf)
        self.assertEqual(warm_trainer.shield.recalib_count, 0)
        warm_trainer.update(buf)
        self.assertEqual(warm_trainer.shield.recalib_count, 0)
        warm_trainer.update(buf)
        self.assertEqual(warm_trainer.shield.recalib_count, 1)

    def test_drac_metrics_computation(self) -> None:
        tracker = MetricsTracker(ttc_threshold=3.0, ttc_horizon=5.0, ttc_margin=0.30)
        tracker.reset(expected_av_ids=("av_0",), expected_cyclist_ids=("bike_0",))
        snap_closing = SimSnapshot(
            sim_time=0.1,
            vehicles={
                "av_0": VehicleState(
                    "av_0", 0.0, 0.0, speed=10.0, angle_deg=0.0, is_av=True, length=4.5, width=1.8
                ),
                "bike_0": VehicleState(
                    "bike_0", 0.0, 10.0, speed=0.0, angle_deg=90.0, vclass="bicycle", length=1.8, width=0.65
                ),
            },
            av_ids=("av_0",),
            cyclist_ids=("bike_0",),
        )
        tracker.update(snap_closing)
        m = tracker.compute()
        # d_clear = 10.0 - 2.25 - 0.5*0.65 = 7.425; DRAC = 10^2 / (2 * 7.425) = 6.734
        self.assertGreater(m.max_drac, 6.0)
        self.assertAlmostEqual(m.max_drac, m.av_cyclist_max_drac, places=6)
        self.assertEqual(m.drac_risk_rate, 1.0)

        tracker.reset(expected_av_ids=("av_0",), expected_cyclist_ids=("bike_0",))
        snap_div = SimSnapshot(
            sim_time=0.1,
            vehicles={
                "av_0": VehicleState("av_0", 0.0, 0.0, speed=5.0, angle_deg=0.0, is_av=True),
                "bike_0": VehicleState("bike_0", 0.0, 10.0, speed=10.0, angle_deg=0.0, vclass="bicycle"),
            },
            av_ids=("av_0",),
            cyclist_ids=("bike_0",),
        )
        tracker.update(snap_div)
        m_div = tracker.compute()
        self.assertEqual(m_div.max_drac, 0.0)
        self.assertEqual(m_div.av_cyclist_max_drac, 0.0)
        self.assertEqual(m_div.drac_risk_rate, 0.0)

    @sumo_integration
    def test_live_sumo_end_to_end_m3_m4_resume_init_weights_and_xai_export(self) -> None:
        cfg_env = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            run_dir = tmp_dir / "ours_smoke"
            with contextlib.redirect_stdout(io.StringIO()):
                ckpt = train(
                    [
                        "--env-config",
                        str(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"),
                        "--algo-config",
                        str(REPO_ROOT / "configs" / "algo" / "mappo_belief_shield.yaml"),
                        "--total-timesteps",
                        "24",
                        "--rollout-steps",
                        "12",
                        "--eval-interval",
                        "1",
                        "--eval-episodes",
                        "1",
                        "--run-dir",
                        str(run_dir),
                        "--seed",
                        "5",
                        "--threads",
                        "2",
                        "--no-progress",
                    ]
                )
            self.assertTrue(ckpt.exists())
            best_ckpt = run_dir / "best_model.pt"
            self.assertTrue(best_ckpt.exists())

            # Inject sentinel high best_eval_score to verify --resume preserves best_model.pt
            best_raw = torch.load(str(best_ckpt), map_location="cpu", weights_only=False)
            best_raw.setdefault("extra", {})["eval_score"] = 9999.0
            torch.save(best_raw, str(best_ckpt))

            with contextlib.redirect_stdout(io.StringIO()):
                ckpt_resumed = train(
                    [
                        "--env-config",
                        str(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"),
                        "--algo-config",
                        str(REPO_ROOT / "configs" / "algo" / "mappo_belief_shield.yaml"),
                        "--resume",
                        str(ckpt),
                        "--total-timesteps",
                        "36",
                        "--rollout-steps",
                        "12",
                        "--eval-interval",
                        "1",
                        "--eval-episodes",
                        "1",
                        "--run-dir",
                        str(run_dir),
                        "--seed",
                        "5",
                        "--threads",
                        "2",
                        "--no-progress",
                    ]
                )
            best_after = torch.load(str(best_ckpt), map_location="cpu", weights_only=False)
            self.assertEqual(float(best_after["extra"]["eval_score"]), 9999.0)
            resumed_raw = torch.load(str(ckpt_resumed), map_location="cpu", weights_only=False)
            self.assertGreaterEqual(int(resumed_raw["total_env_steps"]), 36)

            # --init-weights must reset step counter to 0 before training 12 new steps
            run_ft = tmp_dir / "ours_finetune"
            with contextlib.redirect_stdout(io.StringIO()):
                ckpt_ft = train(
                    [
                        "--env-config",
                        str(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"),
                        "--algo-config",
                        str(REPO_ROOT / "configs" / "algo" / "mappo_belief_shield.yaml"),
                        "--init-weights",
                        str(best_ckpt),
                        "--total-timesteps",
                        "12",
                        "--rollout-steps",
                        "12",
                        "--eval-episodes",
                        "0",
                        "--run-dir",
                        str(run_ft),
                        "--seed",
                        "6",
                        "--threads",
                        "2",
                        "--no-progress",
                    ]
                )
            ft_raw = torch.load(str(ckpt_ft), map_location="cpu", weights_only=False)
            self.assertEqual(int(ft_raw["total_env_steps"]), 12)
            self.assertEqual(int(ft_raw["update_count"]), 1)

            # Standalone evaluation with DRAC, shield_intervention_rate, and --export-xai-json + frame cap
            xai_path = tmp_dir / "xai_trace.json"
            recs, summary = evaluate_baseline(
                env_config=cfg_env,
                policy_name="checkpoint",
                episodes=1,
                seed=77,
                backend="libsumo",
                max_steps=30,
                drain_cyclists=False,
                checkpoint_path=ckpt_resumed,
                export_xai_path=xai_path,
                xai_max_frames=3,
                verbose=False,
            )
            self.assertEqual(len(recs), 1)
            self.assertIn("max_drac_mps2", summary)
            self.assertIn("av_cyclist_max_drac_mps2", summary)
            self.assertIn("shield_intervention_rate_pct", summary)
            self.assertTrue(xai_path.exists())
            xai_data = json.loads(xai_path.read_text(encoding="utf-8"))
            self.assertEqual(xai_data["xai_max_frames"], 3)
            self.assertLessEqual(len(xai_data["frames"]), 3)
            self.assertGreater(len(xai_data["frames"]), 0)
            self.assertTrue(xai_data["truncated"])
            frame0 = xai_data["frames"][0]
            self.assertEqual(len(frame0["attn_weights"]), 9)
            self.assertEqual(len(frame0["belief_probs"]), 18)
            self.assertEqual(len(frame0["shield_mask"]), 7)
            self.assertEqual(len(frame0["env_mask"]), 7)
            self.assertIn("trigger_reason", frame0)
            self.assertNotIn("belief_target", frame0)
            self.assertNotIn("nearby_occluded_cyclists", frame0)
            oracle_ref = frame0["posthoc_oracle_reference"]
            self.assertEqual(len(oracle_ref["oracle_belief_target"]), 18)
            self.assertIsInstance(oracle_ref["oracle_occluded_cyclists"], list)

    def test_ordered_shield_projection_and_rear_cyclist_no_deadlock(self) -> None:
        cfg_ours = AlgoConfig.from_dict(
            load_config(REPO_ROOT / "configs" / "algo" / "mappo_belief_shield.yaml")
        )
        cfg_noshd = AlgoConfig.from_dict(
            load_config(REPO_ROOT / "configs" / "algo" / "mappo_wo_shield.yaml")
        )
        self.assertTrue(cfg_ours.shield_ordered_projection)
        self.assertEqual(cfg_ours.shield_imitation_coef, 0.002)
        self.assertFalse(cfg_noshd.shield_ordered_projection)

        # 1. Empirical v5 tail-noise distribution: speed cap must project to keep(0), mod brake to decel(3)
        raw_logits = torch.log(
            torch.tensor([[1e-4, 0.773, 0.147, 0.030, 0.040, 0.005, 0.005]], dtype=torch.float32)
        )
        mask_cap = torch.tensor([[True, False, False, True, True, True, True]], dtype=torch.bool)
        p_cap = torch.softmax(ordered_shield_project_logits(raw_logits, mask_cap), dim=-1)
        self.assertEqual(int(p_cap.argmax(dim=-1).item()), 0)
        self.assertGreater(float(p_cap[0, 0].item()), 0.90)

        mask_mod = torch.tensor([[False, False, False, True, True, False, False]], dtype=torch.bool)
        p_mod = torch.softmax(ordered_shield_project_logits(raw_logits, mask_mod), dim=-1)
        self.assertEqual(int(p_mod.argmax(dim=-1).item()), 3)
        self.assertGreater(float(p_mod[0, 3].item()), 0.90)

        # 2. Step vs sequence projection equivalence and finite gradients
        net = ActorCriticPolicy(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            algo_cfg=cfg_ours,
            ego_dim=11,
            max_cyclists=4,
            max_vehicles=5,
        )
        obs_b = torch.zeros((2, 92), dtype=torch.float32)
        obs_b[:, 0] = 0.5
        env_m = torch.tensor(
            [[True, True, True, True, True, False, False], [True, True, True, True, True, True, False]],
            dtype=torch.bool,
        )
        shd_m = torch.tensor(
            [[True, False, False, True, True, True, True], [False, False, False, True, True, False, False]],
            dtype=torch.bool,
        )
        eff_m = env_m & shd_m
        init_rnn = net.init_rnn_state(2)
        step_logits, _, _, _ = net.forward_actor_step(
            obs_b,
            init_rnn,
            env_mask=env_m,
            shield_mask=shd_m,
        )
        seq_logits, _, _ = net.forward_actor_seq(
            obs_b.unsqueeze(1),
            init_rnn,
            eff_mask_seq=eff_m.unsqueeze(1),
            env_mask_seq=env_m.unsqueeze(1),
            return_belief=True,
        )
        max_diff = float((step_logits - seq_logits.squeeze(1)).abs().max().item())
        self.assertLess(max_diff, 1e-6)
        loss = -torch.distributions.Categorical(logits=seq_logits).log_prob(
            torch.zeros((2, 1), dtype=torch.long)
        ).mean()
        loss.backward()
        self.assertIsNotNone(net.actor_head.weight.grad)
        self.assertTrue(bool(torch.isfinite(net.actor_head.weight.grad).all().item()))

        # 3. Rear-bumper cyclist (c_long = -4.3m) must not deadlock ego at green light; front cyclist must block
        shield = PreSamplingShield(
            cfg_ours,
            obs_dim=92,
            num_actions=7,
            ego_dim=11,
            max_cyclists=4,
            max_vehicles=5,
        )
        env_mask = np.ones((7,), dtype=bool)
        obs_rear_cyc = np.zeros((92,), dtype=np.float32)
        obs_rear_cyc[0] = 0.0
        obs_rear_cyc[4] = 2.0 / 60.0
        obs_rear_cyc[11] = 1.0
        obs_rear_cyc[12] = -4.3 / 60.0
        obs_rear_cyc[13] = 0.0
        obs_rear_cyc[16] = 1.0
        obs_rear_cyc[17] = 1.0
        shd_rcyc, _, _ = shield.evaluate_masks(obs_rear_cyc, env_mask)
        self.assertTrue(bool(shd_rcyc[0] and shd_rcyc[1] and shd_rcyc[2]))

        obs_front_cyc = obs_rear_cyc.copy()
        obs_front_cyc[0] = 0.5 / 13.89
        obs_front_cyc[12] = 3.4 / 60.0
        obs_front_cyc[14] = -0.5 / 15.0
        shd_fcyc, _, _ = shield.evaluate_masks(obs_front_cyc, env_mask)
        self.assertFalse(bool(shd_fcyc[0] or shd_fcyc[1] or shd_fcyc[2]))
        self.assertTrue(bool(shd_fcyc[4]))

        # 4. Graded Layer 2 front_mid (15-35m): allows keep at 5.5 m/s, smooth decel at 7.0 m/s, unblocked >22m
        obs_mid = np.zeros((92,), dtype=np.float32)
        obs_mid[0] = 5.5 / 13.89
        obs_mid[4] = 20.0 / 60.0
        obs_mid[47] = 1.0
        obs_mid[48] = 12.0 / 60.0
        obs_mid[49] = -3.0 / 60.0
        b_mid = np.zeros((18,), dtype=np.float32)
        b_mid[shield.region_masks["front_mid"]] = 0.65

        shd_mid_ok, _, bel_mid_ok = shield.evaluate_masks(obs_mid, env_mask, belief_probs=b_mid)
        self.assertTrue(bool(bel_mid_ok[0] and shd_mid_ok[0]))

        obs_mid_fast = obs_mid.copy()
        obs_mid_fast[0] = 7.0 / 13.89
        shd_mid_dec, _, bel_mid_dec = shield.evaluate_masks(obs_mid_fast, env_mask, belief_probs=b_mid)
        self.assertFalse(bool(bel_mid_dec[0] or shd_mid_dec[0]))
        self.assertTrue(bool(bel_mid_dec[3] and shd_mid_dec[3]))

        obs_far = obs_mid_fast.copy()
        obs_far[4] = 25.0 / 60.0
        b_near = np.zeros((18,), dtype=np.float32)
        b_near[shield.region_masks["front_near"]] = 0.65
        _, _, bel_far = shield.evaluate_masks(obs_far, env_mask, belief_probs=b_near)
        self.assertTrue(bool(bel_far[0] and bel_far[1]))

    def test_episode_level_lagrangian_cost_and_raw_act_dist_logging(self) -> None:
        """Block 2: dual update uses per-AV episode-level cost (not diluted step mean), retains per-step cost GAE, and logs raw_act_dist."""
        from types import SimpleNamespace

        class _FakeEpEnv:
            def __init__(self) -> None:
                self.possible_agents = ["av_0", "av_1"]
                self.agents: list[str] = []
                self.max_speed = 13.89
                self.obs_config = SimpleNamespace(
                    perception_range=60.0,
                    ttc_horizon=5.0,
                    cyclist_vclass="bicycle",
                    los_min_vis_ratio=0.2,
                    los_num_rays=5,
                )
                self._last_snapshot = None
                self._step_i = 0

            def state(self) -> np.ndarray:
                return np.zeros((32,), dtype=np.float32)

            def reset(self, *, seed: int = 0) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
                self.agents = list(self.possible_agents)
                self._step_i = 0
                obs = {a: self._make_obs() for a in self.agents}
                infos = {
                    a: {"active": True, "action_mask": np.ones(7, dtype=bool)}
                    for a in self.agents
                }
                return obs, infos

            def _make_obs(self) -> np.ndarray:
                o = np.zeros((92,), dtype=np.float32)
                o[0] = 8.0 / 13.89
                o[4] = 10.0 / 60.0
                # Imminent visible cyclist ahead (ttc=0.8s) -> shield forces yield_stop(4)
                o[11] = 1.0
                o[12] = 6.0 / 60.0
                o[16] = 0.8 / 5.0
                return o

            def step(self, actions: dict[str, int]):
                self._step_i += 1
                done = self._step_i >= 4
                collided_av0 = self._step_i == 4
                obs = {a: self._make_obs() for a in self.possible_agents}
                rewards = {a: 0.1 for a in self.possible_agents}
                terms = {a: done for a in self.possible_agents}
                truncs = {a: False for a in self.possible_agents}
                infos = {
                    "av_0": {
                        "active": not done,
                        "collided": collided_av0,
                        "reward_breakdown": {"min_ttc": 5.0},
                        "action_mask": np.ones(7, dtype=bool),
                    },
                    "av_1": {
                        "active": not done,
                        "collided": False,
                        "reward_breakdown": {"min_ttc": 5.0},
                        "action_mask": np.ones(7, dtype=bool),
                    },
                }
                if done:
                    self.agents = []
                return obs, rewards, terms, truncs, infos

            def get_episode_metrics(self):
                return SimpleNamespace(
                    to_dict=lambda: {
                        "av_passing_rate": 1.0,
                        "collision_occurred": True,
                    }
                )

        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=False,
            use_belief=False,
            use_shield=True,
            use_lagrangian=True,
            cost_limit=0.12,
            lagrangian_lr=0.5,
            lambda_init=0.0,
            lambda_max=3.0,
            rollout_steps=8,
            num_minibatches=1,
            update_epochs=1,
            cost_ttc_weight=0.1,
            cost_ttc_threshold=2.0,
        )
        trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=32,
            num_actions=7,
            agent_ids=["av_0", "av_1"],
            algo_cfg=cfg,
            ego_dim=11,
            max_cyclists=4,
            max_vehicles=5,
            seed=0,
        )
        # Force actor's unshielded argmax to strong_accel(2) so shield must intervene
        with torch.no_grad():
            for name, p in trainer.policy.named_parameters():
                if "actor" in name and p.ndim == 2 and p.shape[0] == 7:
                    p.zero_()
                elif "actor" in name and p.ndim == 1 and p.shape[0] == 7:
                    p.zero_()
                    p[2] = 10.0

        env = _FakeEpEnv()
        buf = trainer.collect_rollout(env)
        # 2 completed episodes of 4 steps, 2 AVs each; av_0 collided once per episode ->
        # per-AV episode_cost = 1.0 / 2 = 0.50 (vs diluted step cost 1.0 / 8 = 0.125)
        self.assertEqual(len(trainer.completed_episodes), 2)
        self.assertAlmostEqual(trainer.completed_episodes[-1]["episode_cost"], 0.50, places=5)
        self.assertAlmostEqual(trainer.completed_episodes[-1]["episode_coll_cost"], 0.50, places=5)
        # Per-step cost GAE / returns remain populated for cost critic
        self.assertGreater(float(np.max(buf.cost_returns[: buf.ptr])), 0.0)

        stats = trainer.update(buf)
        self.assertAlmostEqual(stats["mean_episode_cost"], 0.50, places=5)
        self.assertAlmostEqual(stats["mean_step_cost"], 0.125, places=5)
        # lambda = 0 + 0.5 * (0.50 - 0.12) = 0.19 (not near zero!)
        self.assertAlmostEqual(stats["lagrangian_lambda"], 0.19, places=5)
        # raw_act_dist reflects strong_accel(2) while shield forced yield_stop(4) -> shd = 1.0
        self.assertAlmostEqual(stats["shield_intervention_rate"], 1.0, places=5)
        self.assertAlmostEqual(stats["raw_act_dist"][2], 1.0, places=5)
        self.assertAlmostEqual(stats["raw_act_accel_frac"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
