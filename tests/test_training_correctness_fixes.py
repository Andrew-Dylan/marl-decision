"""Regression tests for Phases 0-5 training correctness, validation, resume, and shield metrics."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from marl_decision.algos import AlgoConfig, CheckpointPolicy, MAPPOTrainer
from marl_decision.protocol import (
    GateStatus,
    check_stage3_gates,
    compute_composite_selection_score,
)
from marl_decision.provenance import (
    MANIFEST_FILENAME,
    build_experiment_manifest,
    compute_config_hash,
    validate_run_dir_reuse,
)
from scripts.exp1208_tables import aggregate_paths, extract_row
from scripts.run_baseline import aggregate_metrics
from scripts.train import (
    check_eval_hard_constraints,
    compute_eval_selection_key,
    compute_eval_selection_score,
)


def _valid_eval_summary() -> dict[str, object]:
    return {
        "mean_av_return": {"mean": 18.0, "count": 100},
        "av_passing_rate_pct": {"mean": 92.5, "count": 100},
        "collision_rate_pct": {"mean": 1.0, "count": 100},
        "cyclist_collision_rate_pct": {"mean": 0.0, "count": 100},
        "gridlock_rate_pct": {"mean": 0.0, "count": 100},
        "av_timeout_rate_pct": {"mean": 20.0, "count": 100},
        "av_in_junction_stop_time_s": {"mean": 2.5, "count": 100},
        "av_cyclist_ttc_risk_rate_pct": {"mean": 4.2, "count": 100},
        "av_cyclist_max_drac_mps2": {"mean": 3.1, "p50": 2.4, "p95": 6.8, "count": 100},
        "shield_intervention_rate_pct": {"mean": 5.0, "count": 100},
        "collision_pair_totals": {"av_av": 1, "av_hdv": 0, "av_cyclist": 0, "hdv_hdv": 2},
    }


class _LongEpisodeSingleEnv:
    """Deterministic multi-agent mock env whose episodes span multiple rollouts."""

    def __init__(self, *, obs_dim: int = 92, state_dim: int = 32, ep_len: int = 40) -> None:
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.num_actions = 7
        self.possible_agents = ["av_0", "av_1"]
        self.agents: list[str] = []
        self.max_speed = 13.89
        self.obs_config = SimpleNamespace(
            perception_range=50.0,
            ttc_horizon=5.0,
            cyclist_vclass="bicycle",
            los_min_vis_ratio=0.1,
            los_num_rays=5,
            max_cyclists=4,
            max_vehicles=5,
        )
        self._last_snapshot = None
        self._ep_len = ep_len
        self._step = 0
        self._rng = np.random.default_rng(0)

    def state(self) -> np.ndarray:
        return self._rng.normal(0.0, 0.3, size=(self.state_dim,)).astype(np.float32)

    def reset(self, seed: int | None = None):
        self._rng = np.random.default_rng(0 if seed is None else int(seed))
        self._step = 0
        self.agents = list(self.possible_agents)
        obs = {
            aid: self._rng.normal(0.0, 0.5, size=(self.obs_dim,)).astype(np.float32)
            for aid in self.possible_agents
        }
        infos = {
            aid: {"active": True, "action_mask": np.ones(self.num_actions, dtype=bool)}
            for aid in self.possible_agents
        }
        return obs, infos

    def step(self, action_dict):
        self._step += 1
        done = self._step >= self._ep_len
        obs = {
            aid: self._rng.normal(0.0, 0.5, size=(self.obs_dim,)).astype(np.float32)
            for aid in self.possible_agents
        }
        rewards = {aid: 0.1 for aid in self.possible_agents}
        terms = {aid: done for aid in self.possible_agents}
        truncs = {aid: False for aid in self.possible_agents}
        infos = {
            aid: {
                "active": not done,
                "collided": False,
                "reward_breakdown": {"min_ttc": 5.0},
                "action_mask": np.ones(self.num_actions, dtype=bool),
            }
            for aid in self.possible_agents
        }
        if done:
            self.agents = []
        return obs, rewards, terms, truncs, infos

    def get_episode_metrics(self):
        return SimpleNamespace(
            to_dict=lambda: {"av_passing_rate": 1.0, "collision_occurred": False}
        )


class _LongEpisodeVecEnv:
    """Mock vectorized env replicating cross-rollout episode continuations across parallel workers."""

    is_vector_env = True

    def __init__(
        self,
        *,
        num_envs: int = 4,
        obs_dim: int = 92,
        state_dim: int = 32,
        ep_lens: tuple[int, ...] = (55, 63, 71, 47),
    ) -> None:
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.num_actions = 7
        self.possible_agents = ["av_0", "av_1"]
        self.max_speed = 13.89
        self.perception_range = 50.0
        self.ttc_horizon = 5.0
        self._ep_lens = ep_lens
        self._steps = [0] * num_envs
        self._rngs = [np.random.default_rng(100 + e) for e in range(num_envs)]

    def _make_obs(self, e: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = self._rngs[e]
        obs = rng.normal(0.0, 0.5, size=(2, self.obs_dim)).astype(np.float32)
        # Keep ego speed positive and finite in slot 0
        obs[:, 0] = 0.4
        gs = rng.normal(0.0, 0.2, size=(self.state_dim,)).astype(np.float32)
        mask = np.ones((2, self.num_actions), dtype=bool)
        act = np.ones((2,), dtype=bool)
        bel = np.zeros((2, 18), dtype=np.float32)
        return obs, gs, mask, act, bel

    def reset(self, seeds):
        obs_l, gs_l, m_l, a_l, b_l = [], [], [], [], []
        for e, s in enumerate(seeds):
            self._rngs[e] = np.random.default_rng(int(s))
            self._steps[e] = 0
            o, g, m, a, b = self._make_obs(e)
            obs_l.append(o)
            gs_l.append(g)
            m_l.append(m)
            a_l.append(a)
            b_l.append(b)
        return (
            np.stack(obs_l, axis=0),
            np.stack(gs_l, axis=0),
            np.stack(m_l, axis=0),
            np.stack(a_l, axis=0),
            np.stack(b_l, axis=0),
        )

    def step(self, acts_e, next_reset_seeds):
        next_obs_l, next_gs_l = [], []
        cur_obs_l, cur_gs_l, cur_m_l, cur_a_l, cur_b_l = [], [], [], [], []
        rew_e = np.full((self.num_envs, 2), 0.1, dtype=np.float32)
        cost_e = np.zeros((self.num_envs, 2), dtype=np.float32)
        coll_e = np.zeros((self.num_envs, 2), dtype=bool)
        term_e = np.zeros((self.num_envs, 2), dtype=bool)
        trunc_e = np.zeros((self.num_envs, 2), dtype=bool)
        post_act_e = np.ones((self.num_envs, 2), dtype=bool)
        ep_done_e = np.zeros((self.num_envs,), dtype=bool)
        ep_metrics = [None] * self.num_envs

        for e in range(self.num_envs):
            self._steps[e] += 1
            done = self._steps[e] >= self._ep_lens[e]
            no, ng, nm, na, nb = self._make_obs(e)
            next_obs_l.append(no)
            next_gs_l.append(ng)
            if done:
                term_e[e] = True
                post_act_e[e] = False
                ep_done_e[e] = True
                ep_metrics[e] = {"av_passing_rate": 1.0, "collision_occurred": False}
                self._rngs[e] = np.random.default_rng(int(next_reset_seeds[e]))
                self._steps[e] = 0
                co, cg, cm, ca, cb = self._make_obs(e)
            else:
                co, cg, cm, ca, cb = no, ng, nm, na, nb
            cur_obs_l.append(co)
            cur_gs_l.append(cg)
            cur_m_l.append(cm)
            cur_a_l.append(ca)
            cur_b_l.append(cb)

        return {
            "next_obs": np.stack(next_obs_l, axis=0),
            "next_global_states": np.stack(next_gs_l, axis=0),
            "rewards": rew_e,
            "costs": cost_e,
            "collided": coll_e,
            "terminated": term_e,
            "truncated": trunc_e,
            "post_active": post_act_e,
            "ep_done": ep_done_e,
            "episode_metrics": ep_metrics,
            "cur_obs": np.stack(cur_obs_l, axis=0),
            "cur_global_states": np.stack(cur_gs_l, axis=0),
            "cur_env_masks": np.stack(cur_m_l, axis=0),
            "cur_active": np.stack(cur_a_l, axis=0),
            "cur_belief_targets": np.stack(cur_b_l, axis=0),
        }


class TestTrainingCorrectnessFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # Phase 0: Provenance & stale reuse prevention
    # ------------------------------------------------------------------
    def test_provenance_manifest_and_stale_reuse_rejection(self) -> None:
        cfg_a = {"env": {"name": "utbm_hard_v2"}, "algo": {"lr": 3e-4}}
        cfg_b = {"env": {"name": "utbm_hard_v2"}, "algo": {"lr": 1e-4}}
        hash_a = compute_config_hash(cfg_a)
        hash_b = compute_config_hash(cfg_b)
        self.assertNotEqual(hash_a, hash_b)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "ours_s1000"
            ok_fresh, reason_fresh = validate_run_dir_reuse(
                run_dir,
                expected_git_commit="abc1234",
                expected_config_hash=hash_a,
                expected_training_seed=1000,
            )
            self.assertTrue(ok_fresh, reason_fresh)

            # Legacy run with artifacts but NO manifest must be rejected!
            run_dir.mkdir(parents=True)
            (run_dir / "latest.pt").write_bytes(b"legacy")
            ok_legacy, reason_legacy = validate_run_dir_reuse(
                run_dir,
                expected_git_commit="abc1234",
                expected_config_hash=hash_a,
                expected_training_seed=1000,
            )
            self.assertFalse(ok_legacy)
            self.assertIn(MANIFEST_FILENAME, reason_legacy)

            # Matching manifest passes
            manifest = build_experiment_manifest(
                config_obj=cfg_a,
                training_seed=1000,
                evaluation_seed=2000,
                num_episodes=100,
            )
            manifest["git_commit"] = "abc1234"
            (run_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
            ok_match, _ = validate_run_dir_reuse(
                run_dir,
                expected_git_commit="abc1234",
                expected_config_hash=hash_a,
                expected_training_seed=1000,
            )
            self.assertTrue(ok_match)

            # Different git commit is rejected
            ok_diff_git, reason_git = validate_run_dir_reuse(
                run_dir,
                expected_git_commit="def5678",
                expected_config_hash=hash_a,
                expected_training_seed=1000,
            )
            self.assertFalse(ok_diff_git)
            self.assertIn("git_commit", reason_git)

            # Different config hash is rejected
            ok_diff_cfg, reason_cfg = validate_run_dir_reuse(
                run_dir,
                expected_git_commit="abc1234",
                expected_config_hash=hash_b,
                expected_training_seed=1000,
            )
            self.assertFalse(ok_diff_cfg)
            self.assertIn("config_hash", reason_cfg)

    # ------------------------------------------------------------------
    # Phase 1: GRU hidden state carryover + two-level ratio checks
    # ------------------------------------------------------------------
    def test_gru_cross_rollout_frozen_replay_single_env_and_zero_rng_side_effect(self) -> None:
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=True,
            use_entity_attn=True,
            use_belief=True,
            use_shield=True,
            shield_ordered_projection=True,
            use_lagrangian=False,
            rollout_steps=16,
            seq_len=8,
            burn_in=4,
            num_minibatches=2,
            update_epochs=2,
            ratio_check_tol=1e-5,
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
            seed=7,
        )
        env = _LongEpisodeSingleEnv(ep_len=50)

        for r_idx in range(3):
            buf = trainer.collect_rollout(env)
            if r_idx >= 1:
                # Episode continued across rollout boundary -> slot 0 RNN state must be non-zero!
                self.assertGreater(float(np.linalg.norm(buf.rnn_states[0])), 1e-4)

            rng_before = copy.deepcopy(trainer.rng.bit_generator.state)
            torch_rng_before = torch.get_rng_state().clone()
            audit = trainer.audit_rollout_ratio_consistency(buf)
            self.assertEqual(trainer.rng.bit_generator.state, rng_before)
            self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng_before))

            self.assertGreater(audit["valid_decisions"], 0.0)
            self.assertLess(audit["init_ratio_max_dev"], 1e-5, f"rollout {r_idx}: {audit}")
            self.assertEqual(audit["init_ratio_outlier_fraction"], 0.0)
            self.assertEqual(audit["outside_clip_count"], 0.0)

        # Online pre-update check passes on clean rollout, and rejects corrupted old_logprobs
        stats = trainer.update(buf)
        self.assertLess(stats["init_ratio_max_dev"], 1e-5)

        buf2 = trainer.collect_rollout(env)
        buf2.logprobs[: buf2.ptr] += 0.5
        with self.assertRaisesRegex(RuntimeError, "probability ratio mismatch"):
            trainer.update(buf2)

    def test_gru_cross_rollout_frozen_replay_vec_env(self) -> None:
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=True,
            use_entity_attn=True,
            use_belief=True,
            use_shield=True,
            shield_ordered_projection=True,
            use_lagrangian=False,
            rollout_steps=96,  # 4 envs x 24 steps each
            seq_len=16,
            burn_in=4,
            num_minibatches=4,
            update_epochs=1,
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
            seed=11,
        )
        vec_env = _LongEpisodeVecEnv(num_envs=4, ep_lens=(55, 63, 71, 47))

        non_zero_continuations = 0
        for r_idx in range(4):
            buf = trainer.collect_rollout(vec_env)
            if r_idx >= 1:
                for e in range(4):
                    if float(np.linalg.norm(buf.rnn_states[e * 24])) > 1e-4:
                        non_zero_continuations += 1
            audit = trainer.audit_rollout_ratio_consistency(buf)
            self.assertLess(audit["init_ratio_max_dev"], 1e-5, f"vec rollout {r_idx}: {audit}")
            self.assertEqual(audit["init_ratio_outlier_fraction"], 0.0)
            self.assertEqual(audit["outside_clip_count"], 0.0)
            self.assertGreaterEqual(audit["min_ratio"], 1.0 - 1e-5)
            self.assertLessEqual(audit["max_ratio"], 1.0 + 1e-5)
        self.assertGreater(non_zero_continuations, 0)

    # ------------------------------------------------------------------
    # Phase 2: Unified 8-Gate tri-state, lexicographic selection, multi-seed tables
    # ------------------------------------------------------------------
    def test_unified_gates_reject_missing_nan_empty_pairs_and_bad_counts(self) -> None:
        base = _valid_eval_summary()
        rep_ok = check_stage3_gates(base)
        self.assertIs(rep_ok.status, GateStatus.VALID_PASS)
        self.assertTrue(rep_ok.passed)

        # Valid fail (complete data, fails one gate)
        fail_s = copy.deepcopy(base)
        fail_s["av_timeout_rate_pct"] = {"mean": 45.0, "count": 100}
        rep_fail = check_stage3_gates(fail_s)
        self.assertIs(rep_fail.status, GateStatus.VALID_FAIL)
        self.assertFalse(rep_fail.passed)
        self.assertEqual(rep_fail.passed_count, 7)

        # Invalid cases: MUST be INVALID_DATA in protocol, train.py, AND exp1208_tables.py
        invalid_cases: list[tuple[str, dict[str, object]]] = []

        missing_cycc = copy.deepcopy(base)
        missing_cycc.pop("cyclist_collision_rate_pct")
        invalid_cases.append(("missing_cycc", missing_cycc))

        nan_cycc = copy.deepcopy(base)
        nan_cycc["cyclist_collision_rate_pct"] = {"mean": float("nan"), "count": 100}
        invalid_cases.append(("nan_cycc", nan_cycc))

        empty_pairs = copy.deepcopy(base)
        empty_pairs["collision_pair_totals"] = {}
        invalid_cases.append(("empty_pairs", empty_pairs))

        neg_pair = copy.deepcopy(base)
        neg_pair["collision_pair_totals"] = {"av_av": -1, "av_hdv": 0, "av_cyclist": 0}
        invalid_cases.append(("neg_pair", neg_pair))

        float_pair = copy.deepcopy(base)
        float_pair["collision_pair_totals"] = {"av_av": 0.5, "av_hdv": 0, "av_cyclist": 0}
        invalid_cases.append(("float_pair", float_pair))

        oob_pct = copy.deepcopy(base)
        oob_pct["av_passing_rate_pct"] = {"mean": 105.0, "count": 100}
        invalid_cases.append(("oob_pct", oob_pct))

        zero_cnt = copy.deepcopy(base)
        zero_cnt["av_passing_rate_pct"] = {"mean": 92.5, "count": 0}
        invalid_cases.append(("zero_cnt", zero_cnt))

        for name, bad in invalid_cases:
            with self.subTest(case=name):
                rep = check_stage3_gates(bad)
                self.assertIs(rep.status, GateStatus.INVALID_DATA)
                self.assertFalse(rep.passed)
                self.assertEqual(rep.passed_count, 0)
                ok_train, _ = check_eval_hard_constraints(bad)
                self.assertFalse(ok_train)
                key_train, _ = compute_eval_selection_key(bad)
                self.assertIsNone(key_train)
                self.assertEqual(compute_eval_selection_score(bad), -float("inf"))
                with self.assertRaises(ValueError):
                    extract_row({"episodes": 100, "summary": bad, "episode_records": []})

    def test_lexicographic_selection_always_prefers_feasible_and_excludes_invalid(self) -> None:
        # Model A: FEASIBLE with very low return (would fail naive +1000 additive bonus!)
        model_a = _valid_eval_summary()
        model_a["mean_av_return"] = {"mean": -1200.0, "count": 100}

        # Model B: INFEASIBLE with high return
        model_b = _valid_eval_summary()
        model_b["mean_av_return"] = {"mean": 200.0, "count": 100}
        model_b["av_passing_rate_pct"] = {"mean": 80.0, "count": 100}

        # Model C: INVALID_DATA (missing collision_pair_totals)
        model_c = _valid_eval_summary()
        model_c["collision_pair_totals"] = {}

        key_a, rep_a = compute_composite_selection_score(model_a)
        key_b, rep_b = compute_composite_selection_score(model_b)
        key_c, rep_c = compute_composite_selection_score(model_c)

        self.assertIs(rep_a.status, GateStatus.VALID_PASS)
        self.assertIs(rep_b.status, GateStatus.VALID_FAIL)
        self.assertIs(rep_c.status, GateStatus.INVALID_DATA)
        self.assertIsNotNone(key_a)
        self.assertIsNotNone(key_b)
        self.assertIsNone(key_c)
        assert key_a is not None and key_b is not None
        self.assertGreater(key_a, key_b)

    def test_exp1208_tables_rejects_nan_drop_and_duplicate_or_missing_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p0 = root / "ours_s1000" / "eval.json"
            p1 = root / "ours_s1001" / "eval.json"
            p2 = root / "ours_s1002" / "eval.json"
            for p in (p0, p1, p2):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(
                    json.dumps({"episodes": 100, "summary": _valid_eval_summary(), "episode_records": []}),
                    encoding="utf-8",
                )

            agg_ok = aggregate_paths([p0, p1, p2], expected_seeds={1000, 1001, 1002})
            self.assertIsNotNone(agg_ok)
            assert agg_ok is not None
            self.assertEqual(agg_ok["n_seeds"], 3)
            self.assertEqual(agg_ok["gates_passed_seeds"], 3)

            # Duplicate seed path rejected
            with self.assertRaisesRegex(ValueError, "Duplicate seed"):
                aggregate_paths([p0, p0])

            # Missing expected seed rejected
            with self.assertRaisesRegex(ValueError, "Seed set mismatch"):
                aggregate_paths([p0, p1], expected_seeds={1000, 1001, 1002})

            # NaN in one seed's optional metric rejected instead of silently dropping
            bad_s = _valid_eval_summary()
            bad_s["av_mean_abs_jerk_mps3"] = {"mean": float("nan"), "count": 100}
            p2.write_text(
                json.dumps({"episodes": 100, "summary": bad_s, "episode_records": []}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                aggregate_paths([p0, p1, p2])

    # ------------------------------------------------------------------
    # Phase 3: Complete-episode-only Lagrangian updates
    # ------------------------------------------------------------------
    def test_lagrangian_skips_incomplete_episodes_even_when_one_agent_terminates(self) -> None:
        class _PartialMultiAgentEnv:
            """av_0 finishes at step 4 while av_1 keeps running until step 12."""

            def __init__(self) -> None:
                self.num_actions = 7
                self.possible_agents = ["av_0", "av_1"]
                self.agents: list[str] = []
                self.max_speed = 13.89
                self.obs_config = SimpleNamespace(
                    perception_range=50.0,
                    ttc_horizon=5.0,
                    cyclist_vclass="bicycle",
                    los_min_vis_ratio=0.1,
                    los_num_rays=5,
                    max_cyclists=4,
                    max_vehicles=5,
                )
                self._last_snapshot = None
                self._step = 0

            def state(self) -> np.ndarray:
                return np.zeros(32, dtype=np.float32)

            def reset(self, seed=None):
                self._step = 0
                self.agents = ["av_0", "av_1"]
                obs = {aid: np.zeros(92, dtype=np.float32) for aid in self.possible_agents}
                infos = {
                    aid: {"active": True, "action_mask": np.ones(7, dtype=bool)}
                    for aid in self.possible_agents
                }
                return obs, infos

            def step(self, action_dict):
                self._step += 1
                av0_done = self._step >= 4
                ep_done = self._step >= 12
                obs = {aid: np.zeros(92, dtype=np.float32) for aid in self.possible_agents}
                rewards = {aid: 0.0 for aid in self.possible_agents}
                terms = {"av_0": self._step == 4, "av_1": ep_done}
                truncs = {"av_0": False, "av_1": False}
                infos = {
                    "av_0": {
                        "active": not av0_done,
                        "collided": self._step == 2,  # cost=1.0 early in episode
                        "reward_breakdown": {"min_ttc": 5.0},
                        "action_mask": np.ones(7, dtype=bool),
                    },
                    "av_1": {
                        "active": not ep_done,
                        "collided": False,
                        "reward_breakdown": {"min_ttc": 5.0},
                        "action_mask": np.ones(7, dtype=bool),
                    },
                }
                if ep_done:
                    self.agents = []
                elif av0_done:
                    self.agents = ["av_1"]
                return obs, rewards, terms, truncs, infos

            def get_episode_metrics(self):
                return SimpleNamespace(
                    to_dict=lambda: {"av_passing_rate": 1.0, "collision_occurred": True}
                )

        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=False,
            use_belief=False,
            use_shield=False,
            use_lagrangian=True,
            cost_limit=0.10,
            lagrangian_lr=0.5,
            lambda_init=0.25,
            lambda_max=3.0,
            rollout_steps=6,  # Rollout 1 ends at step 6 (av_0 done, episode NOT done!)
            num_minibatches=1,
            update_epochs=1,
        )
        trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=32,
            num_actions=7,
            agent_ids=["av_0", "av_1"],
            algo_cfg=cfg,
            seed=3,
        )
        env = _PartialMultiAgentEnv()

        # Rollout 1: av_0 terminated at step 4, but episode is still running -> lambda MUST NOT change!
        buf1 = trainer.collect_rollout(env)
        stats1 = trainer.update(buf1)
        self.assertEqual(stats1["rollout_completed_episodes"], 0.0)
        self.assertEqual(stats1["lagrangian_updated"], 0.0)
        self.assertIsNone(stats1["mean_episode_cost"])
        self.assertAlmostEqual(trainer.lagrangian.value, 0.25, places=6)

        # Rollout 2: episode completes at step 12 with total cost=1.0 across 2 AVs -> ep_cost=0.50
        buf2 = trainer.collect_rollout(env)
        stats2 = trainer.update(buf2)
        self.assertEqual(stats2["rollout_completed_episodes"], 1.0)
        self.assertEqual(stats2["lagrangian_updated"], 1.0)
        self.assertAlmostEqual(stats2["mean_episode_cost"], 0.50, places=5)
        # lambda = 0.25 + 0.5 * (0.50 - 0.10) = 0.45
        self.assertAlmostEqual(trainer.lagrangian.value, 0.45, places=5)

    # ------------------------------------------------------------------
    # Phase 4: Layered Checkpoint, calibration history, RNG & strict optimizer restore
    # ------------------------------------------------------------------
    def test_checkpoint_resume_restores_calibration_history_rng_and_strict_optimizer(self) -> None:
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=True,
            use_entity_attn=True,
            use_belief=True,
            use_shield=True,
            use_lagrangian=True,
            shield_calib_window_episodes=40,
            rollout_steps=8,
            num_minibatches=1,
            update_epochs=1,
        )
        src = MAPPOTrainer(
            obs_dim=92,
            state_dim=32,
            num_actions=7,
            agent_ids=["av_0", "av_1"],
            algo_cfg=cfg,
            seed=42,
        )
        # Populate 14 calibration episodes (mirroring audit report scenario)
        rng_data = np.random.default_rng(123)
        for _ in range(14):
            probs = rng_data.uniform(0.0, 1.0, size=(12, 18)).astype(np.float32)
            targs = (rng_data.uniform(0.0, 1.0, size=(12, 18)) > 0.8).astype(np.float32)
            src.shield.record_episode(probs, targs)
        src.total_env_steps = 2048
        src.update_count = 4
        src.lagrangian.value = 0.77
        # Advance RNGs before checkpointing
        _ = src.rng.random()
        _ = torch.rand(3)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "latest.pt"
            src.save_checkpoint(ckpt_path)

            raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            self.assertEqual(raw["checkpoint_schema_version"], 2)
            self.assertIn("git_commit", raw)
            self.assertIn("config_hash", raw)
            self.assertIn("numpy_rng_state", raw)
            self.assertIn("torch_rng_state", raw)
            self.assertEqual(len(raw["calibration_history"]), 14)

            expected_np_draw = float(src.rng.random())
            expected_torch_draw = torch.rand(4)

            # Level 2: Regular resume restores calibration history + RNG + steps + optimizer
            resumed = MAPPOTrainer(
                obs_dim=92,
                state_dim=32,
                num_actions=7,
                agent_ids=["av_0", "av_1"],
                algo_cfg=cfg,
                seed=999,
            )
            resumed.load_checkpoint(ckpt_path)
            self.assertEqual(len(resumed.shield._calib_episodes), 14)
            for (p_src, t_src), (p_res, t_res) in zip(
                src.shield._calib_episodes, resumed.shield._calib_episodes
            ):
                np.testing.assert_array_equal(p_src, p_res)
                np.testing.assert_array_equal(t_src, t_res)
            self.assertEqual(float(resumed.rng.random()), expected_np_draw)
            self.assertTrue(torch.equal(torch.rand(4), expected_torch_draw))
            self.assertEqual(resumed.total_env_steps, 2048)
            self.assertEqual(resumed.update_count, 4)

            # Level 1: Weight-only init does NOT restore calibration history or counters
            init_only = MAPPOTrainer(
                obs_dim=92,
                state_dim=32,
                num_actions=7,
                agent_ids=["av_0", "av_1"],
                algo_cfg=cfg,
                seed=999,
            )
            init_only.load_weights_only(ckpt_path)
            self.assertEqual(len(init_only.shield._calib_episodes), 0)
            self.assertEqual(init_only.update_count, 0)
            self.assertEqual(init_only.total_env_steps, 0)

            # Strict optimizer restore: corrupted/missing optimizer_state_dict MUST raise ValueError
            bad_opt_path = Path(tmp) / "bad_opt.pt"
            raw_bad = dict(raw)
            raw_bad["optimizer_state_dict"] = {"state": {}, "param_groups": []}
            torch.save(raw_bad, str(bad_opt_path))
            with self.assertRaises(ValueError):
                resumed.load_checkpoint(bad_opt_path)

            no_opt_path = Path(tmp) / "no_opt.pt"
            raw_no = dict(raw)
            raw_no.pop("optimizer_state_dict")
            torch.save(raw_no, str(no_opt_path))
            with self.assertRaises(ValueError):
                resumed.load_checkpoint(no_opt_path)

    # ------------------------------------------------------------------
    # Phase 5: Shield decision-change metrics & frozen-weight invariance
    # ------------------------------------------------------------------
    def test_shield_decision_change_metrics_capture_admissible_flip_and_preserve_behavior(self) -> None:
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=False,
            use_entity_attn=False,
            use_belief=True,
            use_shield=True,
            shield_ordered_projection=True,
            shield_static_calib=True,
            use_lagrangian=False,
        )
        trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=32,
            num_actions=7,
            agent_ids=["av_0"],
            algo_cfg=cfg,
            seed=0,
        )
        # Force actor logits to log([0.20, 0.22, 0.22, 0.36, 1e-6, 1e-6, 1e-6]):
        # - nominal argmax = 3 (decel, p=0.36) -> ADMISSIBLE when shield blocks {1, 2}
        # - ordered projection cascades 2 -> 1 -> 0 (keep), giving keep p=0.64 > 0.36!
        # - Result: nominal_action_blocked=False, deterministic_action_changed=True, admissible_action_changed=True!
        target_logits = torch.log(
            torch.tensor([0.20, 0.22, 0.22, 0.36, 1e-6, 1e-6, 1e-6], dtype=torch.float32)
        )
        with torch.no_grad():
            for name, p in trainer.policy.named_parameters():
                if "actor_head" in name and p.ndim == 2:
                    p.zero_()
                elif "actor_head" in name and p.ndim == 1:
                    p.copy_(target_logits)

        cp = CheckpointPolicy(
            policy=copy.deepcopy(trainer.policy),
            algo_cfg=cfg,
            obs_dim=92,
            state_dim=32,
            num_actions=7,
            ego_dim=11,
            max_cyclists=4,
            max_vehicles=5,
            stochastic=False,
            device="cpu",
            shield_state=trainer.shield.state_dict(),
        )
        # Stub shield.evaluate_masks to block strong_accel(2) and accel(1), keeping keep(0) & decel(3) admissible
        mask_block_accel = np.array([True, False, False, True, True, True, True], dtype=bool)
        cp.shield.evaluate_masks = lambda obs, env_mask, **kw: (  # type: ignore[method-assign]
            mask_block_accel.copy(),
            mask_block_accel.copy(),
            np.ones(7, dtype=bool),
        )

        obs = np.zeros(92, dtype=np.float32)
        env_mask = np.ones(7, dtype=bool)

        cp.reset(seed=0)
        act_fast = cp.select_action(obs, env_mask, agent_id="av_0", active=True)
        stats_fast = cp.get_episode_shield_stats()

        cp.reset(seed=0)
        xai = cp.explain_step(obs, env_mask, agent_id="av_0", active=True)
        stats_xai = cp.get_episode_shield_stats()

        # Zero behavioral difference between select_action and explain_step
        self.assertEqual(act_fast, xai["chosen_action"])
        self.assertEqual(act_fast, 0)  # keep(0) won via mass transfer from blocked {1, 2}
        self.assertEqual(xai["unshielded_argmax"], 3)  # decel(3) was nominal argmax & admissible
        self.assertFalse(xai["nominal_action_blocked"])
        self.assertTrue(xai["deterministic_action_changed"])
        self.assertTrue(xai["admissible_action_changed"])

        self.assertEqual(stats_fast, stats_xai)
        self.assertEqual(stats_fast["shield_intervention_rate"], 0.0)
        self.assertEqual(stats_fast["nominal_action_blocked_rate"], 0.0)
        self.assertEqual(stats_fast["deterministic_action_changed_rate"], 1.0)
        self.assertEqual(stats_fast["admissible_action_changed_rate"], 1.0)

        # Verify aggregate_metrics propagates all new fields cleanly
        agg = aggregate_metrics(
            [
                {
                    "av_spawned": 1,
                    "av_spawn_rate": 1.0,
                    "collision_occurred": False,
                    "cyclist_collision_occurred": False,
                    "total_collisions": 0,
                    "cyclist_collisions": 0,
                    "min_ttc": float("inf"),
                    "ttc_risk_rate": 0.0,
                    "av_cyclist_min_ttc": float("inf"),
                    "av_cyclist_ttc_risk_rate": 0.0,
                    "av_passing_rate": 1.0,
                    "cyclist_passing_rate": 1.0,
                    "av_mean_speed": 5.0,
                    "cyclist_mean_speed": 3.0,
                    "av_mean_stop_time": 0.0,
                    "av_timeout": False,
                    "cyclist_drain_censored": False,
                    "gridlock": False,
                    "mean_inference_ms": 0.5,
                    "max_connector_queue": 0,
                    "mean_av_return": 10.0,
                    "shield_intervention_rate": 0.0,
                    "nominal_action_blocked_rate": 0.0,
                    "deterministic_action_changed_rate": 1.0,
                    "admissible_action_changed_rate": 1.0,
                    "collision_pair_counts": {"av_av": 0, "av_hdv": 0, "av_cyclist": 0},
                }
            ]
        )
        self.assertAlmostEqual(agg["nominal_action_blocked_rate_pct"]["mean"], 0.0)
        self.assertAlmostEqual(agg["deterministic_action_changed_rate_pct"]["mean"], 100.0)
        self.assertAlmostEqual(agg["admissible_action_changed_rate_pct"]["mean"], 100.0)


if __name__ == "__main__":
    unittest.main()
