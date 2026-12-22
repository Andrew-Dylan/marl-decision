"""Unit and integration tests for Phase 4.0 (M3): safety-only constraint internalization."""
from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.distributions import Categorical

from marl_decision.algos.buffer import RolloutBuffer
from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.networks import ActorCriticPolicy
from marl_decision.algos.ppo import (
    CheckpointPolicy,
    MAPPOTrainer,
    _compute_safety_internalization_metrics,
    _compute_shield_imitation_loss,
)
from marl_decision.algos.shield.shield import PreSamplingShield
from marl_decision.envs.actuator import SpeedCommand
from marl_decision.envs.preview import Candidate
from marl_decision.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _cand(blocked: bool = False, status: str = "disjoint", speed: float = 2.0) -> Candidate:
    cmd = SpeedCommand(
        speed=speed, raw_speed=speed, hard_cap=13.89,
        min_reachable=0.0, max_reachable=13.89, residual=0.0,
    )
    return Candidate((cmd, cmd), status, None, None, blocked)


def _fill_synthetic_buffer(
    trainer: MAPPOTrainer,
    *,
    t_steps: int,
    env_masks_t: np.ndarray,
    safety_masks_t: np.ndarray,
    recovery_masks_t: np.ndarray,
    eff_masks_t: np.ndarray,
    rng: np.random.Generator,
) -> RolloutBuffer:
    """Populate a RolloutBuffer with exact collector-consistent logprobs & RNN states."""
    n_ag = trainer.num_agents
    obs_dim = trainer.obs_dim
    state_dim = trainer.state_dim
    num_actions = trainer.num_actions
    buf = RolloutBuffer(
        rollout_steps=t_steps,
        num_agents=n_ag,
        obs_dim=obs_dim,
        state_dim=state_dim,
        num_actions=num_actions,
        rnn_hidden_dim=trainer.config.rnn_hidden_dim,
        belief_dim=trainer.config.belief_dim,
        use_belief=trainer.config.use_belief,
    )
    rnn = np.zeros((n_ag, trainer.config.rnn_hidden_dim), dtype=np.float32)
    trainer.policy.eval()
    for t in range(t_steps):
        obs = rng.normal(0.0, 0.3, size=(n_ag, obs_dim)).astype(np.float32)
        next_obs = rng.normal(0.0, 0.3, size=(n_ag, obs_dim)).astype(np.float32)
        gs = rng.normal(0.0, 0.3, size=(state_dim,)).astype(np.float32)
        next_gs = rng.normal(0.0, 0.3, size=(state_dim,)).astype(np.float32)
        env_m = env_masks_t[t]
        saf_m = safety_masks_t[t]
        rec_m = recovery_masks_t[t]
        eff_m = eff_masks_t[t]
        shd_m = saf_m & rec_m

        with torch.no_grad():
            obs_th = torch.as_tensor(obs, dtype=torch.float32, device=trainer.device)
            rnn_th = torch.as_tensor(rnn, dtype=torch.float32, device=trainer.device)
            env_th = torch.as_tensor(env_m, dtype=torch.bool, device=trainer.device)
            eff_th = torch.as_tensor(eff_m, dtype=torch.bool, device=trainer.device)
            feat, next_rnn, b_logits, _ = trainer.policy.encode_actor_step(obs_th, rnn_th)
            logits, raw_argmax, resolved_eff, _ = trainer.policy.logits_from_features(
                feat, b_logits, env_mask=env_th, shield_mask=eff_th
            )
            dist = Categorical(logits=logits)
            acts = dist.sample()
            logp = dist.log_prob(acts)
            gs_rep = torch.as_tensor(
                np.broadcast_to(gs[None, :], (n_ag, state_dim)).copy(),
                dtype=torch.float32,
                device=trainer.device,
            )
            vals = trainer.policy.forward_value(
                obs_th, gs_rep if trainer.config.centralized_critic else None
            )

        buf.add(
            obs=obs,
            next_obs=next_obs,
            global_state=gs,
            next_global_state=next_gs,
            actions=acts.cpu().numpy(),
            raw_actions=raw_argmax.cpu().numpy(),
            logprobs=logp.cpu().numpy(),
            rewards=rng.normal(0.1, 0.05, size=(n_ag,)).astype(np.float32),
            costs=np.zeros((n_ag,), dtype=np.float32),
            reward_values=vals.cpu().numpy(),
            cost_values=np.zeros((n_ag,), dtype=np.float32),
            terminated=np.full((n_ag,), t == t_steps - 1, dtype=bool),
            truncated=np.zeros((n_ag,), dtype=bool),
            pre_step_active=np.ones((n_ag,), dtype=bool),
            trunc_bootstrap_values=np.zeros((n_ag,), dtype=np.float32),
            env_action_mask=env_m,
            shield_mask=shd_m,
            safety_mask=saf_m,
            recovery_mask=rec_m,
            effective_mask=resolved_eff.cpu().numpy(),
            shield_intervened=np.zeros((n_ag,), dtype=bool),
            rnn_states=rnn,
            episode_id=1,
            step_id=t,
        )
        rnn = next_rnn.cpu().numpy()

    buf.compute_returns_and_advantages(np.zeros((n_ag,), dtype=np.float32))
    trainer.policy.train()
    return buf


class TestPhase4M3Internalization(unittest.TestCase):
    def test_config_modes_validation_and_legacy_compatibility(self) -> None:
        default_cfg = AlgoConfig()
        self.assertEqual(default_cfg.shield_imitation_mode, "legacy")
        self.assertEqual(default_cfg.shield_imitation_coef, 0.0)

        for mode in ("off", "legacy", "safety_only", "  SAFETY_ONLY "):
            cfg = AlgoConfig(use_shield=True, shield_imitation_mode=mode, shield_imitation_coef=0.05)
            self.assertEqual(cfg.shield_imitation_mode, mode.strip().lower())

        # Legacy YAML configs without shield_imitation_mode load cleanly as "legacy".
        for rel in ("configs/algo/ours_south_nolag.yaml", "configs/algo/mappo_south_av_cyc.yaml"):
            raw = load_config(ROOT / rel)
            cfg = AlgoConfig.from_dict(raw)
            self.assertEqual(cfg.shield_imitation_mode, "legacy")
            self.assertAlmostEqual(cfg.shield_imitation_coef, 0.008, places=6)

        with self.assertRaises(ValueError):
            AlgoConfig(shield_imitation_mode="invalid_mode")
        with self.assertRaises(ValueError):
            AlgoConfig(shield_imitation_coef=-0.01)
        with self.assertRaises(ValueError):
            AlgoConfig(shield_imitation_coef=float("nan"))

    def test_loss_math_recovery_separation_empty_exclusion_and_autograd(self) -> None:
        # 1. Exact Codex numerical example: 7 legal actions (uniform), 2 illegal (-1e9).
        #    All 7 legal actions are safe (|F_safe|=7), Recovery keeps only 3 (|F_eff|=3).
        env_m = torch.tensor([[True, True, True, True, True, False, False, True, True]])
        safe_m = env_m.clone()
        eff_m = torch.tensor([[True, True, True, False, False, False, False, False, False]])

        raw_off = torch.zeros((1, 9), requires_grad=True)
        env_logits_off = raw_off.masked_fill(~env_m, -1e9)
        l_off = _compute_shield_imitation_loss(env_logits_off, safe_m, mode="off", env_masks=env_m)
        self.assertAlmostEqual(float(l_off.item()), 0.0, places=7)

        raw_leg = torch.zeros((1, 9), requires_grad=True)
        env_logits_leg = raw_leg.masked_fill(~env_m, -1e9)
        l_leg = _compute_shield_imitation_loss(env_logits_leg, eff_m, mode="legacy")
        self.assertAlmostEqual(float(l_leg.item()), math.log(7.0 / 3.0), places=5)
        l_leg.backward()
        self.assertGreater(float(raw_leg.grad.abs().sum().item()), 0.5)

        raw_saf = torch.zeros((1, 9), requires_grad=True)
        env_logits_saf = raw_saf.masked_fill(~env_m, -1e9)
        l_saf = _compute_shield_imitation_loss(env_logits_saf, safe_m, mode="safety_only", env_masks=env_m)
        self.assertAlmostEqual(float(l_saf.item()), 0.0, places=7)
        l_saf.backward()
        self.assertTrue(torch.allclose(raw_saf.grad, torch.zeros_like(raw_saf.grad), atol=1e-6))

        # 2. Genuine safety restriction (3 safe out of 7 legal): verify exact analytical gradient.
        raw_r = torch.tensor([[0.4, -0.2, 0.8, 0.1, -0.5, 2.0, -1.0, 0.3, 0.0]], requires_grad=True)
        safe_3 = torch.tensor([[True, False, False, True, True, False, False, False, False]])
        env_logits_r = raw_r.masked_fill(~env_m, -1e9)
        l_r = _compute_shield_imitation_loss(env_logits_r, safe_3, mode="safety_only", env_masks=env_m)
        l_r.backward()
        with torch.no_grad():
            p = torch.softmax(env_logits_r, dim=-1)
            p_safe_sum = (p * safe_3.float()).sum(dim=-1, keepdim=True)
            expected_nll = float(-torch.log(p_safe_sum).item())
            expected_grad = p - (p * safe_3.float()) / p_safe_sum
            expected_grad = expected_grad.masked_fill(~env_m, 0.0)
        self.assertAlmostEqual(float(l_r.item()), expected_nll, places=5)
        self.assertTrue(torch.allclose(raw_r.grad, expected_grad, atol=1e-6))
        # Env-illegal actions (5, 6) receive exact zero gradient.
        self.assertEqual(float(raw_r.grad[0, 5].item()), 0.0)
        self.assertEqual(float(raw_r.grad[0, 6].item()), 0.0)

        # 3. Emergency empty safe set mixed with nonempty row:
        #    empty row MUST NOT dilute denominator and MUST receive exact 0.0 gradient!
        raw_mix = torch.tensor(
            [
                [0.4, -0.2, 0.8, 0.1, -0.5, 2.0, -1.0, 0.3, 0.0],
                [1.5, -0.7, 0.9, 0.2, -0.3, 0.0, 0.0, 0.4, -0.1],
            ],
            requires_grad=True,
        )
        env_mix = env_m.repeat(2, 1)
        safe_mix = torch.cat([safe_3, torch.zeros((1, 9), dtype=torch.bool)], dim=0)
        l_mix = _compute_shield_imitation_loss(
            raw_mix.masked_fill(~env_mix, -1e9), safe_mix, mode="safety_only", env_masks=env_mix
        )
        l_mix.backward()
        self.assertAlmostEqual(float(l_mix.item()), expected_nll, places=5)
        self.assertTrue(torch.allclose(raw_mix.grad[0], expected_grad[0], atol=1e-6))
        self.assertTrue(torch.equal(raw_mix.grad[1], torch.zeros(9)))

        # 4. All-empty minibatch -> exact 0.0 finite loss and exact 0.0 finite grad.
        raw_empty = torch.randn((3, 9), requires_grad=True)
        l_empty = _compute_shield_imitation_loss(
            raw_empty, torch.zeros((3, 9), dtype=torch.bool), mode="safety_only"
        )
        self.assertEqual(float(l_empty.item()), 0.0)
        l_empty.backward()
        self.assertTrue(torch.isfinite(raw_empty.grad).all().item())
        self.assertTrue(torch.equal(raw_empty.grad, torch.zeros_like(raw_empty.grad)))

        # 5. Sequence (B, T, A) with padded valid_mask=False -> padded steps ignored completely.
        raw_seq = torch.randn((2, 3, 9), requires_grad=True)
        valid_seq = torch.tensor([[True, True, False], [True, False, False]])
        safe_seq = torch.zeros((2, 3, 9), dtype=torch.bool)
        safe_seq[0, 0, [0, 3, 4]] = True
        safe_seq[0, 1, [0, 3, 4]] = True
        safe_seq[1, 0, :] = False  # valid emergency step -> excluded!
        safe_seq[0, 2, :] = False  # padded
        l_seq = _compute_shield_imitation_loss(
            raw_seq, safe_seq, valid_mask=valid_seq, mode="safety_only"
        )
        l_seq.backward()
        self.assertTrue(torch.isfinite(l_seq).item())
        self.assertTrue(torch.isfinite(raw_seq.grad).all().item())
        # Emergency valid step (1, 0) and all padded steps have exact zero grad.
        self.assertTrue(torch.equal(raw_seq.grad[1, 0], torch.zeros(9)))
        self.assertTrue(torch.equal(raw_seq.grad[0, 2], torch.zeros(9)))
        self.assertTrue(torch.equal(raw_seq.grad[1, 1], torch.zeros(9)))
        self.assertTrue(torch.equal(raw_seq.grad[1, 2], torch.zeros(9)))

        # 6. Extreme negative logit gap (-50 vs 0): no log(0) underflow, finite loss & grad.
        raw_ext = torch.tensor([[-50.0, 0.0, 0.0, -50.0, -50.0, -1e9, -1e9, 0.0, -50.0]], requires_grad=True)
        l_ext = _compute_shield_imitation_loss(
            raw_ext.masked_fill(~env_m, -1e9), safe_3, mode="safety_only", env_masks=env_m
        )
        l_ext.backward()
        self.assertTrue(math.isfinite(float(l_ext.item())))
        self.assertGreater(float(l_ext.item()), 45.0)
        self.assertTrue(torch.isfinite(raw_ext.grad).all().item())

    def test_safety_internalization_metrics_d_unsafe_and_a_safe(self) -> None:
        # Reproduce exact 2001 av_7 st=157 raw probabilities:
        # keep(0)=1.01%, accel(1)=33.43%, strong_accel(2)=44.76%, decel(3)=0.54%,
        # yield_stop(4)=17.02%, lane_l/r(5,6)=0%, mild_accel(7)=2.72%, mild_decel(8)=0.52%
        probs_157 = torch.tensor([[0.0101, 0.3343, 0.4476, 0.0054, 0.1702, 0.0, 0.0, 0.0272, 0.0052]])
        env_m = torch.tensor([[True, True, True, True, True, False, False, True, True]])
        logits_157 = torch.where(env_m, torch.log(probs_157.clamp_min(1e-12)), torch.full_like(probs_157, -1e9))
        safe_157 = torch.tensor([[True, False, False, True, True, False, False, False, True]])  # {0, 3, 4, 8}

        # Row 1: safe argmax (keep=0.80, accel=0.20); Row 2: empty emergency safe set.
        probs_safe = torch.tensor([[0.80, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        logits_safe = torch.where(env_m, torch.log(probs_safe.clamp_min(1e-12)), torch.full_like(probs_safe, -1e9))
        logits_batch = torch.cat([logits_157, logits_safe, logits_157], dim=0)
        safe_batch = torch.cat([safe_157, safe_157, torch.zeros((1, 9), dtype=torch.bool)], dim=0)

        du_sum, as_sum, ne_cnt, em_cnt = _compute_safety_internalization_metrics(
            logits_batch, safe_batch, env_masks=env_m.repeat(3, 1)
        )
        self.assertEqual(ne_cnt, 2)
        self.assertEqual(em_cnt, 1)
        # Row 0: D_unsafe = 0.3343 + 0.4476 + 0.0272 = 0.8091, A_safe = 0
        # Row 1: D_unsafe = 0.2000, A_safe = 1
        self.assertAlmostEqual(du_sum / ne_cnt, (0.8091 + 0.20) / 2.0, places=4)
        self.assertAlmostEqual(as_sum / ne_cnt, 0.5, places=6)

    def test_rollout_buffer_4_mask_separation_flat_and_recurrent(self) -> None:
        buf = RolloutBuffer(
            rollout_steps=3,
            num_agents=1,
            obs_dim=4,
            state_dim=4,
            num_actions=9,
            rnn_hidden_dim=8,
            use_belief=False,
        )
        env0 = np.array([[True, True, True, True, True, False, False, True, True]], dtype=bool)
        # Step 0: Recovery narrowed (all 7 safe, recovery drops keep/decel/yield/mild_decel -> keeps [1, 2, 7])
        saf0 = np.ones((1, 9), dtype=bool)
        rec0 = np.array([[False, True, True, False, False, True, True, True, False]], dtype=bool)
        eff0 = env0 & saf0 & rec0
        # Step 1: Real safety block ([0, 3, 4, 8] safe)
        saf1 = np.array([[True, False, False, True, True, False, False, False, True]], dtype=bool)
        rec1 = np.ones((1, 9), dtype=bool)
        eff1 = env0 & saf1
        # Step 2: Emergency empty safe set (safety all False, eff fallback [4])
        saf2 = np.zeros((1, 9), dtype=bool)
        rec2 = np.ones((1, 9), dtype=bool)
        eff2 = np.array([[False, False, False, False, True, False, False, False, False]], dtype=bool)

        for t, (saf, rec, eff) in enumerate([(saf0, rec0, eff0), (saf1, rec1, eff1), (saf2, rec2, eff2)]):
            buf.add(
                obs=np.zeros((1, 4), dtype=np.float32),
                next_obs=np.zeros((1, 4), dtype=np.float32),
                global_state=np.zeros((4,), dtype=np.float32),
                next_global_state=np.zeros((4,), dtype=np.float32),
                actions=np.array([4], dtype=np.int64),
                logprobs=np.array([-1.0], dtype=np.float32),
                rewards=np.array([0.0], dtype=np.float32),
                costs=np.array([0.0], dtype=np.float32),
                reward_values=np.array([0.0], dtype=np.float32),
                cost_values=np.array([0.0], dtype=np.float32),
                terminated=np.array([t == 2], dtype=bool),
                truncated=np.array([False], dtype=bool),
                pre_step_active=np.array([True], dtype=bool),
                trunc_bootstrap_values=np.array([0.0], dtype=np.float32),
                env_action_mask=env0,
                shield_mask=eff,
                safety_mask=saf,
                recovery_mask=rec,
                effective_mask=eff,
                shield_intervened=np.array([False], dtype=bool),
                rnn_states=np.zeros((1, 8), dtype=np.float32),
                episode_id=1,
                step_id=t,
            )

        # Flat sampler preserves exact 4 masks
        mb_flat = next(buf.iter_flat_minibatches(1, None))
        assert mb_flat.safe_masks is not None
        assert mb_flat.recovery_masks is not None
        self.assertTrue(torch.equal(mb_flat.safe_masks[0], torch.as_tensor(env0[0])))
        self.assertTrue(torch.equal(mb_flat.eff_masks[0], torch.as_tensor(eff0[0])))
        self.assertTrue(torch.equal(mb_flat.safe_masks[1], torch.as_tensor(eff1[0])))
        self.assertFalse(bool(mb_flat.safe_masks[2].any().item()))  # empty safe set preserved!
        self.assertTrue(bool(mb_flat.eff_masks[2, 4].item()))  # emergency fallback preserved in eff_masks!

        # Sequence sampler preserves exact 4 masks with padding valid_mask=False
        mb_seq = next(buf.iter_sequence_minibatches(seq_len=5, num_minibatches=1, rng=None))
        self.assertTrue(torch.equal(mb_seq["safe_masks"][0, 0], torch.as_tensor(env0[0])))
        self.assertTrue(torch.equal(mb_seq["eff_masks"][0, 0], torch.as_tensor(eff0[0])))
        self.assertFalse(bool(mb_seq["safe_masks"][0, 2].any().item()))
        self.assertTrue(bool(mb_seq["eff_masks"][0, 2, 4].item()))
        self.assertEqual(mb_seq["valid_mask"][0].tolist(), [True, True, True, False, False])

    def test_mappo_trainer_update_off_legacy_safety_only_flat_and_recurrent(self) -> None:
        for use_recurrent in (False, True):
            with self.subTest(use_recurrent=use_recurrent):
                base_cfg = AlgoConfig(
                    algo="mappo",
                    use_recurrent=use_recurrent,
                    use_entity_attn=False,
                    use_belief=False,
                    use_shield=True,
                    use_lagrangian=False,
                    shield_ordered_projection=True,
                    shield_imitation_coef=0.5,
                    shield_imitation_mode="off",
                    actor_hidden_dims=(32,),
                    critic_hidden_dims=(32,),
                    rnn_hidden_dim=16,
                    rollout_steps=6,
                    seq_len=4,
                    burn_in=2 if use_recurrent else 0,
                    num_minibatches=1,
                    update_epochs=2,
                    target_kl=None,
                    lr_anneal=False,
                )

                def _make_trainer(mode: str, coef: float, init_sd: dict | None = None) -> MAPPOTrainer:
                    cfg = copy.deepcopy(base_cfg)
                    cfg.shield_imitation_mode = mode
                    cfg.shield_imitation_coef = coef
                    tr = MAPPOTrainer(
                        obs_dim=20,
                        state_dim=16,
                        num_actions=9,
                        agent_ids=("av_0", "av_1"),
                        algo_cfg=cfg,
                        ego_dim=11,
                        max_cyclists=1,
                        max_vehicles=0,
                        seed=42,
                    )
                    if init_sd is not None:
                        tr.policy.load_state_dict(copy.deepcopy(init_sd))
                    return tr

                t_ref = _make_trainer("off", 0.5)
                init_sd = copy.deepcopy(t_ref.policy.state_dict())

                # Scenario A: Recovery-narrowed steps (t=0..3) + Emergency empty-safe steps (t=4..5).
                # Under safety_only, NEITHER recovery NOR emergency should contribute gradient,
                # so safety_only MUST match off BIT-FOR-BIT while legacy MUST diverge!
                env_m = np.zeros((6, 2, 9), dtype=bool)
                env_m[:, :, [0, 1, 2, 3, 4, 7, 8]] = True
                saf_m = np.ones((6, 2, 9), dtype=bool)
                saf_m[4:, :, :] = False  # t=4,5: emergency empty safe set!
                rec_m = np.ones((6, 2, 9), dtype=bool)
                rec_m[:4, :, [0, 3, 4, 8]] = False  # t=0..3: recovery drops non-accel actions
                eff_m = env_m & saf_m & rec_m
                eff_m[4:, :, :] = False
                eff_m[4:, :, 4] = True  # emergency fallback pick=4

                buf_a = _fill_synthetic_buffer(
                    t_ref, t_steps=6,
                    env_masks_t=env_m, safety_masks_t=saf_m, recovery_masks_t=rec_m, eff_masks_t=eff_m,
                    rng=np.random.default_rng(101),
                )

                tr_off = _make_trainer("off", 0.5, init_sd)
                tr_zero = _make_trainer("safety_only", 0.0, init_sd)
                tr_saf = _make_trainer("safety_only", 0.5, init_sd)
                tr_leg = _make_trainer("legacy", 0.5, init_sd)

                res_off = tr_off.update(buf_a)
                res_zero = tr_zero.update(buf_a)
                res_saf = tr_saf.update(buf_a)
                res_leg = tr_leg.update(buf_a)

                self.assertEqual(res_off["shield_imitation_mode"], "off")
                self.assertEqual(res_off["shield_imitation_loss"], 0.0)
                self.assertEqual(res_saf["shield_imitation_mode"], "safety_only")
                self.assertAlmostEqual(res_saf["shield_imitation_loss"], 0.0, places=6)
                self.assertGreater(res_leg["shield_imitation_loss"], 0.1)
                self.assertEqual(res_saf["safety_nonempty_decision_count"], 8)  # 4 steps * 2 agents
                self.assertEqual(res_saf["safety_empty_decision_count"], 4)     # 2 steps * 2 agents
                self.assertAlmostEqual(res_saf["raw_unsafe_prob_mass"], 0.0, places=6)
                self.assertAlmostEqual(res_saf["autonomous_safe_selection_rate"], 1.0, places=6)

                for (k, p_off), (_, p_zero), (_, p_saf), (_, p_leg) in zip(
                    tr_off.policy.named_parameters(),
                    tr_zero.policy.named_parameters(),
                    tr_saf.policy.named_parameters(),
                    tr_leg.policy.named_parameters(),
                ):
                    self.assertTrue(torch.allclose(p_off, p_zero, atol=1e-7), msg=f"off vs zero: {k}")
                    self.assertTrue(torch.allclose(p_off, p_saf, atol=1e-6), msg=f"off vs safety_only: {k}")
                actor_diff_leg = max(
                    float((p_o - p_l).abs().max().item())
                    for p_o, p_l in zip(tr_off._actor_params, tr_leg._actor_params)
                )
                self.assertGreater(actor_diff_leg, 1e-4)

                # Scenario B: Genuine safety restriction (only [0, 3, 4, 8] safe) + emergency step.
                # safety_only MUST produce nonzero loss, finite grads, and reduce D_unsafe!
                saf_b = np.zeros((6, 2, 9), dtype=bool)
                saf_b[:5, :, [0, 3, 4, 8]] = True  # t=0..4 genuine safety block; t=5 emergency empty
                rec_b = np.ones((6, 2, 9), dtype=bool)
                eff_b = env_m & saf_b
                eff_b[5, :, 4] = True

                buf_b = _fill_synthetic_buffer(
                    t_ref, t_steps=6,
                    env_masks_t=env_m, safety_masks_t=saf_b, recovery_masks_t=rec_b, eff_masks_t=eff_b,
                    rng=np.random.default_rng(202),
                )
                tr_saf_b = _make_trainer("safety_only", 2.0, init_sd)
                tr_off_b = _make_trainer("off", 2.0, init_sd)
                res_b_off = tr_off_b.update(buf_b)
                res_b_saf = tr_saf_b.update(buf_b)

                self.assertEqual(res_b_saf["safety_nonempty_decision_count"], 10)
                self.assertEqual(res_b_saf["safety_empty_decision_count"], 2)
                self.assertGreater(res_b_saf["shield_imitation_loss"], 0.1)
                self.assertGreater(res_b_off["raw_unsafe_prob_mass"], 0.1)
                # P1: sampling-time metrics must be identical before optimizer updates regardless of mode.
                self.assertAlmostEqual(
                    res_b_saf["raw_unsafe_prob_mass"], res_b_off["raw_unsafe_prob_mass"], places=6
                )
                self.assertAlmostEqual(
                    res_b_saf["autonomous_safe_selection_rate"],
                    res_b_off["autonomous_safe_selection_rate"],
                    places=6,
                )
                actor_diff_saf = max(
                    float((p_o - p_s).abs().max().item())
                    for p_o, p_s in zip(tr_off_b._actor_params, tr_saf_b._actor_params)
                )
                self.assertGreater(actor_diff_saf, 1e-4)

    def test_m2_runtime_and_checkpoint_policy_4mask_metrics_recovery_and_emergency(self) -> None:
        algo_cfg = AlgoConfig(
            use_shield=True,
            use_belief=False,
            use_action_mask=True,
            shield_ordered_projection=True,
            shield_early_smooth_yield=True,
            shield_imitation_mode="safety_only",
            shield_imitation_coef=0.05,
        )
        net = ActorCriticPolicy(
            obs_dim=110, state_dim=16, num_actions=9,
            algo_cfg=algo_cfg, ego_dim=11, max_cyclists=6, max_vehicles=5,
        )
        policy = CheckpointPolicy(
            policy=net, algo_cfg=algo_cfg,
            obs_dim=110, state_dim=16, num_actions=9,
            ego_dim=11, max_cyclists=6, max_vehicles=5,
        )
        policy.shield.m2.configure("enforce", policy.policy, True)

        env_mask = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        # Step 1: Mid-block stall recovery (all 7 env-legal actions are SAFE, recovery narrows to accel).
        obs_stall = np.zeros(110, dtype=np.float32)
        obs_stall[0] = 0.0 / 13.89   # stopped
        obs_stall[4] = 35.0 / 60.0   # far from junction
        obs_stall[5] = 0.0
        obs_stall[9] = 35.0 / 60.0
        obs_stall[10] = 1.0          # green
        cands_ok = tuple(_cand(blocked=False) if env_mask[a] else None for a in range(9))

        policy.reset()
        rec1 = policy.explain_step(
            obs_stall, env_mask, shield_obs=obs_stall, m2=cands_ok, agent_id="av_0", active=True
        )
        self.assertTrue(all(rec1["safe_feasible_mask"][a] for a in (0, 1, 2, 3, 4, 7, 8)))
        self.assertFalse(rec1["recovery_mask"][0])  # recovery blocks keep(0)
        self.assertAlmostEqual(rec1["raw_unsafe_prob_mass"], 0.0, places=6)
        self.assertTrue(rec1["autonomous_safe_selected"])
        self.assertEqual(policy.shield.m2.counts["safety_nonempty_decisions"], 1)
        self.assertEqual(policy.shield.m2.counts["safety_empty_decisions"], 0)
        self.assertAlmostEqual(policy.shield.m2.last[0]["raw_unsafe_prob_mass"], 0.0, places=6)

        # Step 2: Emergency (ALL M2 candidates blocked -> F_safe is EMPTY, eff has fallback [4]).
        cands_em = tuple(_cand(blocked=True, status="inside_overlap") if env_mask[a] else None for a in range(9))
        rec2 = policy.explain_step(
            obs_stall, env_mask, shield_obs=obs_stall, m2=cands_em, agent_id="av_0", active=True
        )
        self.assertFalse(any(rec2["safe_feasible_mask"]))  # F_safe strictly empty!
        self.assertTrue(any(rec2["effective_mask"]))       # execution fallback nonempty!
        self.assertIsNone(rec2["raw_unsafe_prob_mass"])
        self.assertIsNone(rec2["autonomous_safe_selected"])
        self.assertEqual(policy.shield.m2.counts["safety_empty_decisions"], 1)
        self.assertIsNone(policy.shield.m2.last[0]["raw_unsafe_prob_mass"])

        stats = policy.get_episode_shield_stats()
        self.assertEqual(stats["active_decision_count"], 2)
        self.assertEqual(stats["safety_nonempty_decision_count"], 1)
        self.assertEqual(stats["safety_empty_decision_count"], 1)
        self.assertAlmostEqual(float(stats["raw_unsafe_prob_mass"]), 0.0, places=6)
        self.assertAlmostEqual(float(stats["autonomous_safe_selection_rate"]), 1.0, places=6)

    def test_collect_rollout_single_and_vec_capture_4_masks_and_preserve_ratio_parity(self) -> None:
        # Headless mock single-env and 2-worker vec-env exercising MAPPOTrainer.collect_rollout
        # and MAPPOTrainer.collect_rollout_vec with M2 enforce:
        #   step 0: mid-block stall (all 7 safe, recovery narrows to accel)
        #   step 1: emergency (all M2 candidates blocked -> F_safe empty, eff has fallback [4])
        from marl_decision.envs.observation import ObservationLayout

        obs_dim = 110
        state_dim = 16
        env_mask = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        obs_stall = np.zeros(obs_dim, dtype=np.float32)
        obs_stall[0] = 0.0
        obs_stall[4] = 35.0 / 60.0
        obs_stall[5] = 0.0
        obs_stall[9] = 35.0 / 60.0
        obs_stall[10] = 1.0
        cands_ok = tuple(_cand(blocked=False) if env_mask[a] else None for a in range(9))
        cands_em = tuple(_cand(blocked=True, status="inside_overlap") if env_mask[a] else None for a in range(9))
        layout = ObservationLayout.legacy(
            obs_dim=obs_dim,
            ego_dim=11,
            max_cyclists=6,
            max_vehicles=5,
        )

        class _MockSingleEnv:
            m2_mode = "enforce"
            m2 = None
            max_speed = 13.89
            obs_config = SimpleNamespace(perception_range=60.0, ttc_horizon=5.0)
            obs_builder = SimpleNamespace(obs_layout=layout)

            def __init__(self) -> None:
                self.agents = ["av_0"]
                self.t = 0

            def _infos(self):
                c = cands_ok if (self.t % 2 == 0) else cands_em
                return {
                    "av_0": {
                        "active": True,
                        "action_mask": env_mask.copy(),
                        "m2": c,
                        "cyclist_evidence": (None,) * 6,
                        "snapshot_time": float(self.t) * 0.2,
                        "collided": False,
                    }
                }

            def reset(self, seed=None):
                self.agents = ["av_0"]
                self.t = 0
                return {"av_0": obs_stall.copy()}, self._infos()

            def state(self):
                return np.zeros(state_dim, dtype=np.float32)

            def step(self, actions):
                self.t += 1
                return (
                    {"av_0": obs_stall.copy()},
                    {"av_0": 0.1},
                    {"av_0": False},
                    {"av_0": False},
                    self._infos(),
                )

        class _MockVecEnv:
            is_vector_env = True
            num_envs = 2
            m2_mode = "enforce"
            m2 = None
            max_speed = 13.89
            perception_range = 60.0
            ttc_horizon = 5.0
            obs_layout = layout

            def __init__(self) -> None:
                self.t = 0
                self.last_m2 = [cands_ok, cands_ok]
                self.last_cyclist_evidence = [(None,) * 6, (None,) * 6]
                self.last_snapshot_times = [0.0, 0.0]

            def reset(self, seeds):
                self.t = 0
                self.last_m2 = [cands_ok, cands_ok]
                self.last_snapshot_times = [0.0, 0.0]
                return (
                    np.broadcast_to(obs_stall[None, None, :], (2, 1, obs_dim)).copy(),
                    np.zeros((2, state_dim), dtype=np.float32),
                    np.broadcast_to(env_mask[None, None, :], (2, 1, 9)).copy(),
                    np.ones((2, 1), dtype=bool),
                    np.zeros((2, 1, 18), dtype=np.float32),
                )

            def step(self, actions, next_seeds):
                self.t += 1
                c = cands_ok if (self.t % 2 == 0) else cands_em
                self.last_m2 = [c, c]
                self.last_snapshot_times = [float(self.t) * 0.2, float(self.t) * 0.2]
                obs_cur = np.broadcast_to(obs_stall[None, None, :], (2, 1, obs_dim)).copy()
                gs_cur = np.zeros((2, state_dim), dtype=np.float32)
                em_cur = np.broadcast_to(env_mask[None, None, :], (2, 1, 9)).copy()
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

        for use_vec, rollout_steps in ((False, 2), (True, 4)):
            with self.subTest(use_vec=use_vec):
                cfg = AlgoConfig(
                    algo="mappo",
                    use_recurrent=True,
                    use_entity_attn=False,
                    use_belief=False,
                    use_shield=True,
                    use_lagrangian=False,
                    shield_ordered_projection=True,
                    shield_early_smooth_yield=True,
                    shield_imitation_mode="safety_only",
                    shield_imitation_coef=0.5,
                    actor_hidden_dims=(32,),
                    critic_hidden_dims=(32,),
                    rnn_hidden_dim=16,
                    rollout_steps=rollout_steps,
                    seq_len=2,
                    burn_in=0,
                    num_minibatches=1,
                    update_epochs=1,
                    target_kl=None,
                )
                trainer = MAPPOTrainer(
                    obs_dim=obs_dim,
                    state_dim=state_dim,
                    num_actions=9,
                    agent_ids=("av_0",),
                    algo_cfg=cfg,
                    ego_dim=11,
                    max_cyclists=6,
                    max_vehicles=5,
                    seed=7,
                )
                env = _MockVecEnv() if use_vec else _MockSingleEnv()
                buf = trainer.collect_rollout(env)
                # Step 0 (recovery narrowed) & Step 1 (emergency) per env worker:
                if use_vec:
                    rec_slots, em_slots = (0, 2), (1, 3)
                else:
                    rec_slots, em_slots = (0,), (1,)

                for s in rec_slots:
                    self.assertTrue(np.array_equal(buf.safe_feasible_mask[s, 0], env_mask))
                    self.assertFalse(bool(buf.recovery_mask[s, 0, 0]))
                    self.assertFalse(bool(buf.effective_mask[s, 0, 0]))
                for s in em_slots:
                    self.assertFalse(bool(buf.safe_feasible_mask[s, 0].any()))
                    self.assertTrue(bool(buf.effective_mask[s, 0].any()))

                ratio_chk = trainer.audit_rollout_ratio_consistency(buf)
                self.assertLess(ratio_chk["init_ratio_max_dev"], 1e-5)

                upd = trainer.update(buf)
                self.assertEqual(upd["shield_imitation_mode"], "safety_only")
                self.assertAlmostEqual(upd["shield_imitation_loss"], 0.0, places=6)
                self.assertTrue(upd["safety_diag_available"])
                self.assertEqual(upd["safety_nonempty_decision_count"], len(rec_slots))
                self.assertEqual(upd["safety_empty_decision_count"], len(em_slots))
                self.assertAlmostEqual(upd["raw_unsafe_prob_mass"], 0.0, places=6)
                self.assertAlmostEqual(upd["autonomous_safe_selection_rate"], 1.0, places=6)

    def test_p1_rollout_metrics_invariant_to_epochs_shuffle_and_kl_early_stop(self) -> None:
        # P1: raw_unsafe_prob_mass and autonomous_safe_selection_rate are computed ONCE per
        # active decision from sampling-time env_masked_logits, completely unaffected by
        # PPO update_epochs, minibatch count/order, or target_kl early stopping.
        for use_recurrent in (False, True):
            with self.subTest(use_recurrent=use_recurrent):
                base_cfg = AlgoConfig(
                    algo="mappo",
                    use_recurrent=use_recurrent,
                    use_entity_attn=False,
                    use_belief=False,
                    use_shield=True,
                    use_lagrangian=False,
                    shield_ordered_projection=True,
                    shield_imitation_mode="safety_only",
                    shield_imitation_coef=1.0,
                    actor_hidden_dims=(32,),
                    critic_hidden_dims=(32,),
                    rnn_hidden_dim=16,
                    rollout_steps=6,
                    seq_len=3,
                    burn_in=0,
                    num_minibatches=1,
                    update_epochs=1,
                    target_kl=None,
                    lr_anneal=False,
                )
                ref = MAPPOTrainer(
                    obs_dim=20, state_dim=16, num_actions=9,
                    agent_ids=("av_0", "av_1"), algo_cfg=base_cfg,
                    ego_dim=11, max_cyclists=1, max_vehicles=0, seed=11,
                )
                init_sd = copy.deepcopy(ref.policy.state_dict())

                env_m = np.zeros((6, 2, 9), dtype=bool)
                env_m[:, :, [0, 1, 2, 3, 4, 7, 8]] = True
                saf_m = np.zeros((6, 2, 9), dtype=bool)
                saf_m[:5, :, [0, 3, 4, 8]] = True  # 10 nonempty decisions
                # t=5: 2 empty emergency decisions
                rec_m = np.ones((6, 2, 9), dtype=bool)
                eff_m = env_m & saf_m
                eff_m[5, :, 4] = True

                # Populate sampling-time metrics explicitly just as collect_rollout(_vec) does.
                buf = _fill_synthetic_buffer(
                    ref, t_steps=6,
                    env_masks_t=env_m, safety_masks_t=saf_m,
                    recovery_masks_t=rec_m, eff_masks_t=eff_m,
                    rng=np.random.default_rng(77),
                )
                # Write deterministic exact sampling-time ground-truth values into buf
                gt_du = np.array(
                    [[0.20, 0.80], [0.40, 0.60], [0.10, 0.90], [0.30, 0.70], [0.50, 0.50], [np.nan, np.nan]],
                    dtype=np.float32,
                )
                gt_as = np.array(
                    [[True, False], [True, False], [True, False], [False, False], [True, True], [False, False]],
                    dtype=bool,
                )
                buf.raw_unsafe_prob_mass[:6] = gt_du
                buf.autonomous_safe_selected[:6] = gt_as
                buf.safety_diag_available[:6] = True

                variants = [
                    ("1ep_1mb_no_kl", 1, 1, None, 10),
                    ("5ep_3mb_no_kl", 5, 3, None, 99),
                    ("5ep_3mb_tight_kl", 5, 3, 1e-9, 123),
                ]
                results = {}
                for name, epochs, n_mb, t_kl, seed in variants:
                    cfg = copy.deepcopy(base_cfg)
                    cfg.update_epochs = epochs
                    cfg.num_minibatches = n_mb
                    cfg.target_kl = t_kl
                    tr = MAPPOTrainer(
                        obs_dim=20, state_dim=16, num_actions=9,
                        agent_ids=("av_0", "av_1"), algo_cfg=cfg,
                        ego_dim=11, max_cyclists=1, max_vehicles=0, seed=seed,
                    )
                    tr.policy.load_state_dict(copy.deepcopy(init_sd))
                    results[name] = tr.update(buf)

                for name, res in results.items():
                    self.assertTrue(res["safety_diag_available"], msg=name)
                    self.assertEqual(res["safety_nonempty_decision_count"], 10, msg=name)
                    self.assertEqual(res["safety_empty_decision_count"], 2, msg=name)
                    self.assertAlmostEqual(res["raw_unsafe_prob_mass"], 0.50, places=6, msg=name)
                    self.assertAlmostEqual(res["autonomous_safe_selection_rate"], 0.50, places=6, msg=name)

    def test_p2_shadow_diagnostic_consistency_and_unavailable_semantics(self) -> None:
        # P2: (A) Shadow mode uses real shadow safety set for diagnostics across single-step,
        #         batched, episode, M2 trace/counts, and rollout/update while keeping execution
        #         identical to off; (B) no-safety-criterion (use_shield=False, m2 off) and
        #         100%-empty-safe-set report None cleanly (never fake 0.0).
        from marl_decision.envs.observation import ObservationLayout

        obs_dim = 110
        state_dim = 16
        env_mask = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        obs_clear = np.zeros(obs_dim, dtype=np.float32)
        obs_clear[0] = 5.0 / 13.89
        obs_clear[4] = 20.0 / 60.0
        obs_clear[9] = 20.0 / 60.0
        obs_clear[10] = 1.0

        # M2 candidates where accel actions (1, 2, 7) are blocked by M2 preview -> shadow safety = [0, 3, 4, 8]
        cands_restricted = tuple(
            (_cand(blocked=(a in (1, 2, 7)), status="overlap" if a in (1, 2, 7) else "disjoint") if env_mask[a] else None)
            for a in range(9)
        )
        cands_all_em = tuple(
            (_cand(blocked=True, status="inside_overlap") if env_mask[a] else None)
            for a in range(9)
        )

        algo_sh = AlgoConfig(
            use_shield=True, use_belief=False, use_action_mask=True,
            shield_ordered_projection=True, shield_early_smooth_yield=True,
            shield_imitation_mode="safety_only", shield_imitation_coef=0.5,
        )
        torch.manual_seed(1234)
        net_base = ActorCriticPolicy(
            obs_dim=obs_dim, state_dim=state_dim, num_actions=9,
            algo_cfg=algo_sh, ego_dim=11, max_cyclists=6, max_vehicles=5,
        )
        # Force strong logit on accel(1) so shadow D_unsafe is large and A_safe is 0!
        with torch.no_grad():
            net_base.actor_head.weight.zero_()
            net_base.actor_head.bias.copy_(
                torch.tensor([0.0, 2.0, 1.0, -0.5, -0.5, 0.0, 0.0, 0.5, -0.5])
            )
        sd_base = copy.deepcopy(net_base.state_dict())

        def _make_cp(mode: str | None, use_shield: bool = True) -> CheckpointPolicy:
            cfg = copy.deepcopy(algo_sh)
            cfg.use_shield = use_shield
            net = ActorCriticPolicy(
                obs_dim=obs_dim, state_dim=state_dim, num_actions=9,
                algo_cfg=cfg, ego_dim=11, max_cyclists=6, max_vehicles=5,
            )
            net.load_state_dict(copy.deepcopy(sd_base))
            cp = CheckpointPolicy(
                policy=net, algo_cfg=cfg,
                obs_dim=obs_dim, state_dim=state_dim, num_actions=9,
                ego_dim=11, max_cyclists=6, max_vehicles=5,
            )
            if mode is not None:
                cp.shield.m2.configure(mode, cp.policy, cp.shield.enabled)
            return cp

        # (A1) Shadow vs Off execution parity + Shadow unified diagnostics across all entry points!
        cp_off = _make_cp("off", use_shield=True)
        cp_shadow_single = _make_cp("shadow", use_shield=True)
        cp_shadow_batch = _make_cp("shadow", use_shield=True)
        cp_noshield = _make_cp(None, use_shield=False)

        rec_off = cp_off.explain_step(
            obs_clear, env_mask, shield_obs=obs_clear, m2=cands_restricted, agent_id="av_0", active=True
        )
        rec_sh = cp_shadow_single.explain_step(
            obs_clear, env_mask, shield_obs=obs_clear, m2=cands_restricted, agent_id="av_0", active=True
        )
        act_sh_batch = cp_shadow_batch.select_actions(
            {"av_0": obs_clear},
            {"av_0": {"action_mask": env_mask, "active": True, "shield_obs": obs_clear, "m2": cands_restricted}},
        )

        # Execution identical between shadow and off (chooses accel=1!)
        self.assertEqual(rec_sh["action"], rec_off["action"])
        self.assertEqual(rec_sh["action"], 1)
        self.assertEqual(act_sh_batch["av_0"], 1)
        self.assertEqual(rec_sh["effective_mask"], env_mask.tolist())
        self.assertFalse(rec_sh["safety_blocked"])  # execution mask stayed all-True!

        # Shadow diagnostics use REAL shadow safety set [0, 3, 4, 8] -> high D_unsafe, A_safe=False!
        self.assertTrue(rec_sh["safety_diag_available"])
        self.assertEqual(rec_sh["diag_safe_feasible_mask"], [True, False, False, True, True, False, False, False, True])
        self.assertGreater(rec_sh["raw_unsafe_prob_mass"], 0.70)
        self.assertFalse(rec_sh["autonomous_safe_selected"])

        # Exact bit-for-bit agreement across single-step XAI, episode stats, batch episode stats, and M2 trace/counts!
        st_single = cp_shadow_single.get_episode_shield_stats()
        st_batch = cp_shadow_batch.get_episode_shield_stats()
        m2_tr = rec_sh["m2_trace"]
        self.assertAlmostEqual(st_single["raw_unsafe_prob_mass"], rec_sh["raw_unsafe_prob_mass"], places=6)
        self.assertAlmostEqual(st_batch["raw_unsafe_prob_mass"], rec_sh["raw_unsafe_prob_mass"], places=6)
        self.assertAlmostEqual(m2_tr["raw_unsafe_prob_mass"], rec_sh["raw_unsafe_prob_mass"], places=6)
        self.assertAlmostEqual(
            cp_shadow_single.shield.m2.counts["sum_raw_unsafe_prob_mass"]
            / cp_shadow_single.shield.m2.counts["safety_nonempty_decisions"],
            rec_sh["raw_unsafe_prob_mass"],
            places=6,
        )
        self.assertEqual(st_single["autonomous_safe_selection_rate"], 0.0)
        self.assertEqual(st_batch["autonomous_safe_selection_rate"], 0.0)
        self.assertFalse(m2_tr["autonomous_safe_selected"])
        self.assertEqual(st_single["safety_nonempty_decision_count"], 1)
        self.assertEqual(st_batch["safety_nonempty_decision_count"], 1)

        # (A2) Rollout + update under M2 shadow: reports exact same shadow D_unsafe / A_safe,
        #      while training L_int stays 0.0 (preserving shadow == off training parity!).
        layout = ObservationLayout.legacy(obs_dim=obs_dim, ego_dim=11, max_cyclists=6, max_vehicles=5)

        class _ShadowEnv:
            def __init__(self, mode: str, cands):
                self.m2_mode = mode
                self.m2 = None
                self.max_speed = 13.89
                self.obs_config = SimpleNamespace(perception_range=60.0, ttc_horizon=5.0)
                self.obs_builder = SimpleNamespace(obs_layout=layout)
                self.agents = ["av_0"]
                self._cands = cands
                self.t = 0

            def _infos(self):
                return {
                    "av_0": {
                        "active": True,
                        "action_mask": env_mask.copy(),
                        "m2": self._cands,
                        "cyclist_evidence": (None,) * 6,
                        "snapshot_time": float(self.t) * 0.2,
                        "collided": False,
                    }
                }

            def reset(self, seed=None):
                self.agents = ["av_0"]
                self.t = 0
                return {"av_0": obs_clear.copy()}, self._infos()

            def state(self):
                return np.zeros(state_dim, dtype=np.float32)

            def step(self, actions):
                self.t += 1
                return {"av_0": obs_clear.copy()}, {"av_0": 0.1}, {"av_0": False}, {"av_0": False}, self._infos()

        tr_cfg = copy.deepcopy(algo_sh)
        tr_cfg.rollout_steps = 2
        tr_cfg.num_minibatches = 1
        tr_cfg.update_epochs = 2
        tr_cfg.target_kl = None
        tr_sh = MAPPOTrainer(
            obs_dim=obs_dim, state_dim=state_dim, num_actions=9,
            agent_ids=("av_0",), algo_cfg=tr_cfg,
            ego_dim=11, max_cyclists=6, max_vehicles=5, seed=5,
        )
        tr_sh.policy.load_state_dict(copy.deepcopy(sd_base))
        buf_sh = tr_sh.collect_rollout(_ShadowEnv("shadow", cands_restricted))
        upd_sh = tr_sh.update(buf_sh)
        self.assertTrue(upd_sh["safety_diag_available"])
        self.assertEqual(upd_sh["safety_nonempty_decision_count"], 2)
        self.assertEqual(upd_sh["safety_empty_decision_count"], 0)
        self.assertAlmostEqual(upd_sh["raw_unsafe_prob_mass"], rec_sh["raw_unsafe_prob_mass"], places=6)
        self.assertEqual(upd_sh["autonomous_safe_selection_rate"], 0.0)
        self.assertAlmostEqual(upd_sh["shield_imitation_loss"], 0.0, places=6)  # shadow keeps zero L_int!

        # (B1) M2 off mode -> no safety criterion -> unavailable (None, NOT 0.0!)
        self.assertFalse(rec_off["safety_diag_available"])
        self.assertIsNone(rec_off["raw_unsafe_prob_mass"])
        self.assertIsNone(rec_off["autonomous_safe_selected"])
        st_off = cp_off.get_episode_shield_stats()
        self.assertFalse(st_off["safety_diag_available"])
        self.assertIsNone(st_off["raw_unsafe_prob_mass"])
        self.assertIsNone(st_off["autonomous_safe_selection_rate"])
        self.assertEqual(st_off["safety_nonempty_decision_count"], 0)
        self.assertEqual(st_off["safety_empty_decision_count"], 0)

        tr_off = MAPPOTrainer(
            obs_dim=obs_dim, state_dim=state_dim, num_actions=9,
            agent_ids=("av_0",), algo_cfg=tr_cfg,
            ego_dim=11, max_cyclists=6, max_vehicles=5, seed=5,
        )
        tr_off.policy.load_state_dict(copy.deepcopy(sd_base))
        buf_off = tr_off.collect_rollout(_ShadowEnv("off", cands_restricted))
        upd_off = tr_off.update(buf_off)
        self.assertFalse(upd_off["safety_diag_available"])
        self.assertIsNone(upd_off["raw_unsafe_prob_mass"])
        self.assertIsNone(upd_off["autonomous_safe_selection_rate"])
        self.assertEqual(upd_off["safety_nonempty_decision_count"], 0)
        self.assertEqual(upd_off["safety_empty_decision_count"], 0)

        # (B2) use_shield=False -> no safety criterion -> unavailable (None, NOT 0.0!)
        rec_ns = cp_noshield.explain_step(obs_clear, env_mask, agent_id="av_0", active=True)
        self.assertFalse(rec_ns["safety_diag_available"])
        self.assertIsNone(rec_ns["raw_unsafe_prob_mass"])
        self.assertIsNone(rec_ns["autonomous_safe_selected"])
        st_ns = cp_noshield.get_episode_shield_stats()
        self.assertFalse(st_ns["safety_diag_available"])
        self.assertIsNone(st_ns["raw_unsafe_prob_mass"])
        self.assertIsNone(st_ns["autonomous_safe_selection_rate"])

        # (B3) 100% emergency empty safe set -> diag available=True, nonempty=0, empty=2, metrics None!
        tr_em = MAPPOTrainer(
            obs_dim=obs_dim, state_dim=state_dim, num_actions=9,
            agent_ids=("av_0",), algo_cfg=tr_cfg,
            ego_dim=11, max_cyclists=6, max_vehicles=5, seed=5,
        )
        tr_em.policy.load_state_dict(copy.deepcopy(sd_base))
        buf_em = tr_em.collect_rollout(_ShadowEnv("enforce", cands_all_em))
        upd_em = tr_em.update(buf_em)
        self.assertTrue(upd_em["safety_diag_available"])
        self.assertEqual(upd_em["safety_nonempty_decision_count"], 0)
        self.assertEqual(upd_em["safety_empty_decision_count"], 2)
        self.assertIsNone(upd_em["raw_unsafe_prob_mass"])
        self.assertIsNone(upd_em["autonomous_safe_selection_rate"])

    def test_use_action_mask_false_legacy_shield_diag_and_loss_consistency(self) -> None:
        # Regression for use_action_mask=False + legacy shield (m2_mode=None):
        # env_mask[5]=False & actor_head.bias[5]=4.0 must stay consistent across
        # sampling-time diagnostics, update() nonempty/empty classification,
        # manual-buffer fallback (flat & recurrent), and safety_only auxiliary loss.
        from marl_decision.envs.observation import ObservationLayout

        obs_dim = 20
        state_dim = 16
        env_mask = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        # In-junction left-turn at 5.5 m/s with motor_vehicle_gating=True blocks accel (1,2,7)
        # in PreSamplingShield._legacy_masks, yielding diag_safety_mask=[T,F,F,T,T,T,T,F,T].
        obs_junc = np.zeros(obs_dim, dtype=np.float32)
        obs_junc[0] = 5.5 / 13.89
        obs_junc[5] = 1.0
        obs_junc[6] = 1.0
        obs_junc[10] = 1.0

        bias = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        raw_probs = torch.softmax(bias, dim=-1).numpy()
        diag_mask_1 = np.array([True, False, False, True, True, True, True, False, True], dtype=bool)
        diag_mask_2 = np.array([False, False, False, False, False, True, False, False, False], dtype=bool)
        exp_du1 = float(1.0 - raw_probs[diag_mask_1].sum())   # ~0.047925
        exp_nll1 = float(-math.log(float(raw_probs[diag_mask_1].sum())))
        exp_du2 = float(1.0 - raw_probs[5])                   # ~0.127799
        exp_nll2 = float(-math.log(float(raw_probs[5])))
        layout = ObservationLayout.legacy(obs_dim=obs_dim, ego_dim=11, max_cyclists=1, max_vehicles=0)

        class _LegacyEnv:
            m2_mode = None
            m2 = None
            max_speed = 13.89
            obs_config = SimpleNamespace(perception_range=60.0, ttc_horizon=5.0)
            obs_builder = SimpleNamespace(obs_layout=layout)

            def __init__(self) -> None:
                self.agents = ["av_0"]

            def _infos(self):
                return {"av_0": {"active": True, "action_mask": env_mask.copy(), "collided": False}}

            def reset(self, seed=None):
                self.agents = ["av_0"]
                return {"av_0": obs_junc.copy()}, self._infos()

            def state(self):
                return np.zeros(state_dim, dtype=np.float32)

            def step(self, actions):
                return (
                    {"av_0": obs_junc.copy()},
                    {"av_0": 0.1},
                    {"av_0": False},
                    {"av_0": False},
                    self._infos(),
                )

        def _make_manual_buf(
            trainer: MAPPOTrainer,
            safety_row: np.ndarray,
            *,
            stored_du: float | None,
            stored_as: bool,
        ) -> RolloutBuffer:
            buf = RolloutBuffer(
                rollout_steps=2,
                num_agents=1,
                obs_dim=obs_dim,
                state_dim=state_dim,
                num_actions=9,
                rnn_hidden_dim=trainer.config.rnn_hidden_dim,
                belief_dim=trainer.config.belief_dim,
                use_belief=False,
            )
            env_2d = env_mask[None, :]
            saf_2d = safety_row[None, :]
            eff_2d = safety_row[None, :]
            for t in range(2):
                buf.add(
                    obs=obs_junc[None, :].copy(),
                    next_obs=obs_junc[None, :].copy(),
                    global_state=np.zeros((state_dim,), dtype=np.float32),
                    next_global_state=np.zeros((state_dim,), dtype=np.float32),
                    actions=np.array([5], dtype=np.int64),
                    raw_actions=np.array([5], dtype=np.int64),
                    logprobs=np.array([float(math.log(float(raw_probs[5])))], dtype=np.float32),
                    rewards=np.array([0.1], dtype=np.float32),
                    costs=np.array([0.0], dtype=np.float32),
                    reward_values=np.array([0.0], dtype=np.float32),
                    cost_values=np.array([0.0], dtype=np.float32),
                    terminated=np.array([t == 1], dtype=bool),
                    truncated=np.array([False], dtype=bool),
                    pre_step_active=np.array([True], dtype=bool),
                    trunc_bootstrap_values=np.array([0.0], dtype=np.float32),
                    env_action_mask=env_2d,
                    shield_mask=saf_2d,
                    safety_mask=saf_2d,
                    recovery_mask=np.ones((1, 9), dtype=bool),
                    diag_safety_mask=saf_2d,
                    safety_diag_available=np.array([True], dtype=bool),
                    raw_unsafe_prob_mass=(
                        np.array([stored_du], dtype=np.float32) if stored_du is not None else None
                    ),
                    autonomous_safe_selected=(
                        np.array([stored_as], dtype=bool) if stored_du is not None else None
                    ),
                    effective_mask=eff_2d,
                    shield_intervened=np.array([False], dtype=bool),
                    rnn_states=np.zeros((1, trainer.config.rnn_hidden_dim), dtype=np.float32),
                    episode_id=1,
                    step_id=t,
                )
            buf.compute_returns_and_advantages(np.zeros((1,), dtype=np.float32))
            return buf

        for use_recurrent in (False, True):
            with self.subTest(use_recurrent=use_recurrent):
                base_cfg = AlgoConfig(
                    algo="mappo",
                    use_recurrent=use_recurrent,
                    use_entity_attn=False,
                    use_belief=False,
                    use_action_mask=False,
                    use_shield=True,
                    use_lagrangian=False,
                    shield_motor_vehicle_gating=True,
                    shield_hysteresis_steps=0,
                    shield_ordered_projection=True,
                    shield_imitation_mode="safety_only",
                    shield_imitation_coef=0.5,
                    actor_hidden_dims=(32,),
                    critic_hidden_dims=(32,),
                    rnn_hidden_dim=16,
                    rollout_steps=2,
                    seq_len=2,
                    burn_in=1 if use_recurrent else 0,
                    num_minibatches=1,
                    update_epochs=1,
                    target_kl=None,
                    lr_anneal=False,
                )

                def _make_trainer(mode: str = "safety_only", init_sd: dict | None = None) -> MAPPOTrainer:
                    cfg = copy.deepcopy(base_cfg)
                    cfg.shield_imitation_mode = mode
                    tr = MAPPOTrainer(
                        obs_dim=obs_dim,
                        state_dim=state_dim,
                        num_actions=9,
                        agent_ids=("av_0",),
                        algo_cfg=cfg,
                        ego_dim=11,
                        max_cyclists=1,
                        max_vehicles=0,
                        seed=17,
                    )
                    if init_sd is not None:
                        tr.policy.load_state_dict(copy.deepcopy(init_sd))
                    else:
                        with torch.no_grad():
                            tr.policy.actor_head.weight.zero_()
                            tr.policy.actor_head.bias.copy_(bias)
                    return tr

                tr_roll = _make_trainer()
                init_sd = copy.deepcopy(tr_roll.policy.state_dict())

                # (1) Sampling-time via collect_rollout + CheckpointPolicy + update()
                buf_roll = tr_roll.collect_rollout(_LegacyEnv())
                for t in range(2):
                    self.assertTrue(np.array_equal(buf_roll.diag_safety_mask[t, 0], diag_mask_1))
                    self.assertTrue(
                        np.array_equal(buf_roll.diag_safe_feasible_mask[t, 0], env_mask & diag_mask_1)
                    )
                    self.assertAlmostEqual(float(buf_roll.raw_unsafe_prob_mass[t, 0]), exp_du1, places=5)
                    self.assertTrue(bool(buf_roll.autonomous_safe_selected[t, 0]))

                # Buffer samplers expose unintersected diag_safety_masks alongside diag_safe_masks
                mb_flat = next(buf_roll.iter_flat_minibatches(1, None))
                assert mb_flat.diag_safety_masks is not None and mb_flat.diag_safe_masks is not None
                self.assertTrue(torch.equal(mb_flat.diag_safety_masks[0], torch.as_tensor(diag_mask_1)))
                self.assertTrue(
                    torch.equal(mb_flat.diag_safe_masks[0], torch.as_tensor(env_mask & diag_mask_1))
                )
                mb_seq = next(buf_roll.iter_sequence_minibatches(seq_len=2, num_minibatches=1, rng=None))
                self.assertTrue(
                    torch.equal(mb_seq["diag_safety_masks"][0, 0], torch.as_tensor(diag_mask_1))
                )
                self.assertTrue(
                    torch.equal(mb_seq["diag_safe_masks"][0, 0], torch.as_tensor(env_mask & diag_mask_1))
                )

                cp = CheckpointPolicy(
                    policy=copy.deepcopy(tr_roll.policy),
                    algo_cfg=copy.deepcopy(base_cfg),
                    obs_dim=obs_dim,
                    state_dim=state_dim,
                    num_actions=9,
                    ego_dim=11,
                    max_cyclists=1,
                    max_vehicles=0,
                )
                cp.reset()
                xai = cp.explain_step(obs_junc, env_mask, agent_id="av_0", active=True)
                self.assertAlmostEqual(float(xai["raw_unsafe_prob_mass"]), exp_du1, places=5)
                self.assertTrue(bool(xai["autonomous_safe_selected"]))

                upd_roll = tr_roll.update(buf_roll)
                self.assertTrue(upd_roll["safety_diag_available"])
                self.assertEqual(upd_roll["safety_nonempty_decision_count"], 2)
                self.assertEqual(upd_roll["safety_empty_decision_count"], 0)
                self.assertAlmostEqual(upd_roll["raw_unsafe_prob_mass"], exp_du1, places=5)
                self.assertAlmostEqual(upd_roll["autonomous_safe_selection_rate"], 1.0, places=6)
                self.assertAlmostEqual(upd_roll["shield_imitation_loss"], exp_nll1, places=5)

                # (2) Manual-buffer pre-update fallback (Case 1: diag_mask_1, stored_du=None)
                tr_fb1 = _make_trainer("safety_only", init_sd)
                buf_fb1 = _make_manual_buf(tr_fb1, diag_mask_1, stored_du=None, stored_as=False)
                upd_fb1 = tr_fb1.update(buf_fb1)
                self.assertTrue(upd_fb1["safety_diag_available"])
                self.assertEqual(upd_fb1["safety_nonempty_decision_count"], 2)
                self.assertEqual(upd_fb1["safety_empty_decision_count"], 0)
                self.assertAlmostEqual(upd_fb1["raw_unsafe_prob_mass"], exp_du1, places=5)
                self.assertAlmostEqual(upd_fb1["autonomous_safe_selection_rate"], 1.0, places=6)
                self.assertAlmostEqual(upd_fb1["shield_imitation_loss"], exp_nll1, places=5)

                # (3) Action-5-only safe set (Case 2: env_mask & diag_mask_2 is empty, diag_mask_2 nonempty)
                #     Covers both stored sampling-time path and manual-buffer fallback path + loss grads.
                for stored_du in (exp_du2, None):
                    tr_saf2 = _make_trainer("safety_only", init_sd)
                    tr_off2 = _make_trainer("off", init_sd)
                    buf_2 = _make_manual_buf(
                        tr_saf2, diag_mask_2, stored_du=stored_du, stored_as=True
                    )
                    self.assertFalse(bool(buf_2.diag_safe_feasible_mask[:2].any()))
                    upd_saf2 = tr_saf2.update(buf_2)
                    upd_off2 = tr_off2.update(buf_2)
                    self.assertTrue(upd_saf2["safety_diag_available"])
                    self.assertEqual(upd_saf2["safety_nonempty_decision_count"], 2)
                    self.assertEqual(upd_saf2["safety_empty_decision_count"], 0)
                    self.assertAlmostEqual(upd_saf2["raw_unsafe_prob_mass"], exp_du2, places=5)
                    self.assertAlmostEqual(upd_saf2["autonomous_safe_selection_rate"], 1.0, places=6)
                    self.assertAlmostEqual(upd_saf2["shield_imitation_loss"], exp_nll2, places=5)
                    actor_diff = max(
                        float((p_o - p_s).abs().max().item())
                        for p_o, p_s in zip(tr_off2._actor_params, tr_saf2._actor_params)
                    )
                    self.assertGreater(actor_diff, 1e-4)
                    self.assertEqual(upd_off2["shield_imitation_loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
