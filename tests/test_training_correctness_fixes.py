"""Regression tests for Phases 0-5 training correctness, validation, resume, and shield metrics."""

from __future__ import annotations

import copy
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest import mock

import numpy as np
import torch

from marl_decision.algos import AlgoConfig, CheckpointPolicy, MAPPOTrainer
from marl_decision.algos.shield import LagrangianMultiplier
from marl_decision.protocol import (
    GateStatus,
    check_stage3_gates,
    compute_composite_selection_score,
)
from marl_decision.provenance import (
    MANIFEST_FILENAME,
    METRICS_VERSION,
    build_experiment_manifest,
    compute_config_hash,
    compute_eval_config_hash,
    compute_file_sha256,
    extract_algo_signature,
    get_git_provenance,
    resolve_train_experiment_configs,
    validate_eval_json_artifact,
    validate_eval_payload_integrity,
    validate_run_dir_reuse,
)
from marl_decision.utils.config import load_config
from scripts.exp1208_tables import (
    DEFAULT_BASELINES_DIR,
    DEFAULT_RUNS_DIR,
    METHOD_FINGERPRINTS,
    aggregate_paths,
    build_specs,
    expected_eval_hashes_for_scenario,
    extract_row,
    render_latex,
    render_markdown,
)
from scripts.run_baseline import aggregate_metrics
from scripts.train import (
    check_eval_hard_constraints,
    compute_eval_selection_key,
    compute_eval_selection_score,
    train as run_train_cli,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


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


def _make_full_eval_payload(
    *,
    train_seed: int | None = 1000,
    eval_seed: int = 2000,
    episodes: int = 100,
    ret_offset: float = 0.0,
    av_cyc_crash_eps: int = 0,
    ckpt_sha: str | None = None,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for idx in range(episodes):
        has_cyc = idx < av_cyc_crash_eps
        has_av_av = idx == 0 and not has_cyc
        records.append(
            {
                "episode": idx + 1,
                "seed": eval_seed + idx,
                "av_spawned": 4,
                "av_spawn_rate": 1.0,
                "collision_occurred": bool(has_cyc or has_av_av),
                "cyclist_collision_occurred": bool(has_cyc),
                "total_collisions": 1 if (has_cyc or has_av_av) else 0,
                "cyclist_collisions": 1 if has_cyc else 0,
                "min_ttc": 2.2 if has_cyc else 4.5,
                "ttc_risk_rate": 0.05,
                "av_cyclist_min_ttc": 2.2 if has_cyc else 4.8,
                "av_cyclist_ttc_risk_rate": 0.04,
                "av_cyclist_max_drac": 9.5 if has_cyc else 3.1,
                "max_drac": 9.5 if has_cyc else 4.0,
                "av_passing_rate": 0.95,
                "cyclist_passing_rate": 0.98,
                "av_mean_speed": 6.2,
                "cyclist_mean_speed": 3.8,
                "av_mean_stop_time": 1.5,
                "av_in_junction_stop_time": 2.0,
                "av_stopline_stop_time": 0.8,
                "av_mean_abs_jerk": 1.2,
                "av_timeout": False,
                "cyclist_drain_censored": False,
                "gridlock": False,
                "mean_inference_ms": 0.4,
                "max_connector_queue": 1,
                "mean_av_return": 18.0 + ret_offset + 0.001 * idx,
                "shield_intervention_rate": 0.05,
                "collision_pair_counts": {
                    "av_av": 1 if has_av_av else 0,
                    "av_hdv": 0,
                    "av_cyclist": 1 if has_cyc else 0,
                    "hdv_hdv": 0,
                    "hdv_cyclist": 0,
                    "cyclist_cyclist": 0,
                    "other": 0,
                },
            }
        )
    summary = aggregate_metrics(records)
    git_info = get_git_provenance(REPO_ROOT)
    sha = ckpt_sha or f"sha256_seed_{train_seed}_{eval_seed}_{ret_offset}"
    return {
        "episodes": episodes,
        "seed": eval_seed,
        "training_seed": train_seed,
        "provenance": {
            "git_commit": git_info["git_commit"],
            "config_hash": f"cfg_{train_seed}",
            "checkpoint_sha256": sha,
            "training_seed": train_seed,
            "evaluation_seed": eval_seed,
            "num_episodes": episodes,
            "metrics_version": 2,
        },
        "summary": summary,
        "episode_records": records,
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
            for idx, (seed_i, p) in enumerate(((1000, p0), (1001, p1), (1002, p2))):
                p.parent.mkdir(parents=True, exist_ok=True)
                payload = _make_full_eval_payload(
                    train_seed=seed_i,
                    eval_seed=2000,
                    episodes=100,
                    ret_offset=float(idx),
                )
                p.write_text(json.dumps(payload), encoding="utf-8")

            agg_ok = aggregate_paths([p0, p1, p2], expected_seeds={1000, 1001, 1002})
            self.assertIsNotNone(agg_ok)
            assert agg_ok is not None
            self.assertEqual(agg_ok["n_seeds"], 3)
            self.assertEqual(agg_ok["gates_passed_seeds"], 3)

            # Duplicate seed path rejected
            with self.assertRaisesRegex(ValueError, "Duplicate seed"):
                aggregate_paths([p0, p0])

            # Missing expected seed rejected (even with default expected_seeds=None!)
            with self.assertRaisesRegex(ValueError, "Seed set mismatch"):
                aggregate_paths([p0, p1], expected_seeds={1000, 1001, 1002})
            with self.assertRaisesRegex(ValueError, "Incomplete or non-standard RL training seed set"):
                aggregate_paths([p0, p1])

            # NaN in one seed's optional metric rejected instead of silently dropping
            bad_payload = _make_full_eval_payload(
                train_seed=1002,
                eval_seed=2000,
                episodes=100,
                ret_offset=5.0,
            )
            bad_payload["summary"]["av_mean_abs_jerk_mps3"] = {"mean": float("nan"), "count": 100}
            p2.write_text(json.dumps(bad_payload), encoding="utf-8")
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
        self.assertEqual(stats_fast["active_decision_count"], 1)
        self.assertEqual(stats_fast["nominal_blocked_count"], 0)
        self.assertEqual(stats_fast["decision_changed_count"], 1)
        self.assertEqual(stats_fast["admissible_changed_count"], 1)

        # Verify aggregate_metrics propagates raw counts and exact pooled A/D vs A/N ratios
        base_ep = {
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
            "collision_pair_counts": {"av_av": 0, "av_hdv": 0, "av_cyclist": 0},
        }
        ep1 = dict(
            base_ep,
            shield_intervention_rate=0.0,
            nominal_action_blocked_rate=0.0,
            deterministic_action_changed_rate=0.5,
            admissible_action_changed_rate=0.5,
            active_decision_count=10,
            nominal_blocked_count=0,
            decision_changed_count=5,
            admissible_changed_count=5,
        )
        ep2 = dict(
            base_ep,
            shield_intervention_rate=0.5,
            nominal_action_blocked_rate=0.5,
            deterministic_action_changed_rate=0.5,
            admissible_action_changed_rate=0.0,
            active_decision_count=30,
            nominal_blocked_count=15,
            decision_changed_count=15,
            admissible_changed_count=0,
        )
        agg = aggregate_metrics([ep1, ep2])
        # Total N=40, B=15, D=20, A=5 -> pooled A/N = 12.5%, pooled A/D = 25.0%
        self.assertEqual(agg["active_decision_count"], 40)
        self.assertEqual(agg["nominal_blocked_count"], 15)
        self.assertEqual(agg["decision_changed_count"], 20)
        self.assertEqual(agg["admissible_changed_count"], 5)
        self.assertAlmostEqual(agg["pooled_admissible_action_changed_rate_pct"], 12.5)
        self.assertAlmostEqual(agg["pooled_admissible_among_changed_pct"], 25.0)

    # ------------------------------------------------------------------
    # Review Round 2 Adversarial End-to-End Regression Tests
    # ------------------------------------------------------------------
    def test_nan_injection_aborts_before_corrupting_policy_parameters(self) -> None:
        for use_rec in (True, False):
            with self.subTest(use_recurrent=use_rec):
                cfg = AlgoConfig(
                    algo="mappo",
                    use_recurrent=use_rec,
                    use_entity_attn=use_rec,
                    use_belief=True,
                    use_shield=True,
                    use_lagrangian=False,
                    rollout_steps=16,
                    seq_len=8,
                    burn_in=2,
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
                    seed=17,
                )
                env = _LongEpisodeSingleEnv(ep_len=30)
                buf = trainer.collect_rollout(env)
                before_params = {
                    k: v.detach().clone() for k, v in trainer.policy.named_parameters()
                }

                # 1) Inject NaN into a single valid sample's old_logprobs
                buf_nan_lp = copy.deepcopy(buf)
                buf_nan_lp.logprobs[0, 0] = float("nan")
                with self.assertRaises(FloatingPointError):
                    trainer.update(buf_nan_lp)
                for k, p in trainer.policy.named_parameters():
                    self.assertTrue(bool(torch.isfinite(p).all().item()), f"NaN polluted {k}")
                    self.assertTrue(torch.equal(p, before_params[k]), f"Param {k} mutated")

                # 2) Inject NaN into returns -> caught before optimizer.step()
                buf_nan_ret = copy.deepcopy(buf)
                buf_nan_ret.returns[0, 0] = float("nan")
                with self.assertRaises(FloatingPointError):
                    trainer.update(buf_nan_ret)
                for k, p in trainer.policy.named_parameters():
                    self.assertTrue(bool(torch.isfinite(p).all().item()), f"NaN polluted {k}")
                    self.assertTrue(torch.equal(p, before_params[k]), f"Param {k} mutated")

                # 3) Dynamic NaN gradient during backward() -> caught before optimizer.step()
                target_param = next(iter(trainer.policy.actor_head.parameters()))
                handle = target_param.register_hook(
                    lambda g: torch.full_like(g, float("nan"))
                )
                try:
                    with self.assertRaises(FloatingPointError):
                        trainer.update(copy.deepcopy(buf))
                finally:
                    handle.remove()
                for k, p in trainer.policy.named_parameters():
                    self.assertTrue(bool(torch.isfinite(p).all().item()), f"NaN polluted {k}")
                    self.assertTrue(torch.equal(p, before_params[k]), f"Param {k} mutated")

    def test_train_end_to_end_invalid_eval_never_writes_best_model_or_keyerrors(self) -> None:
        nan_summary = _valid_eval_summary()
        nan_summary["cyclist_collision_rate_pct"] = {"mean": float("nan"), "count": 2}
        nan_summary["av_passing_rate_pct"] = {"mean": 95.0, "count": 2}

        missing_key_summary = _valid_eval_summary()
        missing_key_summary.pop("cyclist_collision_rate_pct")
        missing_key_summary.pop("max_drac_mps2", None)
        missing_key_summary["av_passing_rate_pct"] = {"mean": 95.0, "count": 2}

        for case_name, bad_sum in (("nan_cycc", nan_summary), ("missing_cycc", missing_key_summary)):
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / case_name
                with (
                    mock.patch(
                        "scripts.train.evaluate_baseline",
                        return_value=([], copy.deepcopy(bad_sum)),
                    ),
                    mock.patch("sys.stdout", new_callable=io.StringIO),
                ):
                    with self.assertRaisesRegex(RuntimeError, "INVALID_DATA"):
                        run_train_cli(
                            [
                                "--env-config",
                                str(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"),
                                "--algo-config",
                                str(REPO_ROOT / "configs" / "algo" / "mappo.yaml"),
                                "--backend",
                                "libsumo",
                                "--rollout-steps",
                                "8",
                                "--total-timesteps",
                                "8",
                                "--eval-interval",
                                "1",
                                "--eval-episodes",
                                "2",
                                "--threads",
                                "1",
                                "--no-progress",
                                "--log-lines",
                                "--run-dir",
                                str(run_dir),
                            ]
                        )
                self.assertTrue((run_dir / "latest.pt").exists())
                self.assertFalse(
                    (run_dir / "best_model.pt").exists(),
                    f"best_model.pt must NOT exist when all evaluations are INVALID_DATA ({case_name})",
                )

    def test_exp1208_tables_adversarial_duplicate_copy_and_missing_episode_pair_counts(self) -> None:
        # Test A: Same 2-episode (or 100-episode) evaluation copied into 3 distinct seed dirs
        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td) / "runs"
            base_dir = Path(td) / "baselines"
            two_ep = _make_full_eval_payload(train_seed=None, eval_seed=2000, episodes=2)
            for s in (1000, 1001, 1002):
                d = runs_dir / f"ours_s{s}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "eval_hard_s2000_100ep.json").write_text(
                    json.dumps(two_ep), encoding="utf-8"
                )
            specs_2ep = build_specs(runs_dir, base_dir)
            with self.assertRaises(ValueError):
                render_markdown(specs_2ep)
            with self.assertRaises(ValueError):
                render_latex(specs_2ep)

            # Even with 100 episodes and stripped provenance, copying identical eval across seeds fails
            hundred_ep = _make_full_eval_payload(train_seed=None, eval_seed=2000, episodes=100)
            hundred_ep.pop("provenance", None)
            hundred_ep.pop("training_seed", None)
            for s in (1000, 1001, 1002):
                d = runs_dir / f"ours_s{s}"
                (d / "eval_hard_s2000_100ep.json").write_text(
                    json.dumps(hundred_ep), encoding="utf-8"
                )
            specs_dup = build_specs(runs_dir, base_dir)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                render_markdown(specs_dup)

        # Test B: 36 episodes with AV-cyclist collisions in summary, but collision_pair_counts deleted from records
        payload_b = _make_full_eval_payload(
            train_seed=1000,
            eval_seed=2000,
            episodes=100,
            av_cyc_crash_eps=36,
        )
        self.assertGreater(payload_b["summary"]["collision_pair_totals"]["av_cyclist"], 0)
        for rec in payload_b["episode_records"]:
            rec.pop("collision_pair_counts", None)
        with self.assertRaisesRegex(ValueError, "collision_pair_counts"):
            extract_row(payload_b, expected_episodes=100, expected_eval_seed=2000)

    def test_runner_cuda_config_hash_parity_and_tampered_eval_rejection(self) -> None:
        # 1) CPU vs CUDA config_hash parity through unified resolve_train_experiment_configs
        env_p = REPO_ROOT / "configs" / "env" / "utbm_hard_v2.yaml"
        algo_p = REPO_ROOT / "configs" / "algo" / "mappo_belief_shield_v2.yaml"
        _, cfg_cpu, hash_cpu = resolve_train_experiment_configs(
            env_p,
            algo_p,
            total_timesteps=204800,
            rollout_steps=2048,
            eval_episodes=100,
            device="cpu",
        )
        _, cfg_cuda, hash_cuda = resolve_train_experiment_configs(
            env_p,
            algo_p,
            total_timesteps=204800,
            rollout_steps=2048,
            eval_episodes=100,
            device="cuda",
        )
        self.assertEqual(cfg_cpu.device, "cpu")
        self.assertEqual(cfg_cuda.device, "cuda")
        self.assertNotEqual(hash_cpu, hash_cuda)

        # 2) Valid manifest + swapped best_model.pt + corrupt/empty eval JSONs MUST NOT [SKIP DONE]!
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td) / "exp_tampered"
            run_dir = out_root / "ours_s1000"
            run_dir.mkdir(parents=True)
            best_pt = run_dir / "best_model.pt"
            best_pt.write_bytes(b"original-weights")

            env_cfg, algo_cfg, _ = resolve_train_experiment_configs(
                env_p,
                algo_p,
                total_timesteps=204800,
                rollout_steps=2048,
                eval_episodes=100,
                device="cuda",
            )
            manifest = build_experiment_manifest(
                config_obj={"env": env_cfg, "algo": algo_cfg.to_dict()},
                training_seed=1000,
                evaluation_seed=2000,
                num_episodes=100,
                checkpoint_path=best_pt,
                repo_root=REPO_ROOT,
            )
            (run_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")

            # CUDA manifest check passes before tampering
            git_info = get_git_provenance(REPO_ROOT)
            ok_cuda, reason_cuda = validate_run_dir_reuse(
                run_dir,
                expected_git_commit=git_info["git_commit"],
                expected_config_hash=hash_cuda,
                expected_training_seed=1000,
            )
            self.assertTrue(ok_cuda, reason_cuda)

            # Tamper: replace weights, write broken JSON + empty dict JSON
            best_pt.write_bytes(b"swapped-weights")
            hard_j = run_dir / "eval_hard_s2000_100ep.json"
            ood_j = run_dir / "eval_trimmed_s0_100ep.json"
            hard_j.write_text('{"corrupt": ', encoding="utf-8")
            ood_j.write_text("{}", encoding="utf-8")

            ok_h, _ = validate_eval_json_artifact(
                hard_j,
                expected_checkpoint_path=best_pt,
                expected_git_commit=git_info["git_commit"],
                expected_eval_seed=2000,
                expected_episodes=100,
            )
            ok_o, _ = validate_eval_json_artifact(
                ood_j,
                expected_checkpoint_path=best_pt,
                expected_git_commit=git_info["git_commit"],
                expected_eval_seed=0,
                expected_episodes=100,
            )
            self.assertFalse(ok_h)
            self.assertFalse(ok_o)

            # End-to-end shell runner invocation with DEVICE=cuda must fail closed (not [SKIP DONE])
            env_vars = dict(os.environ)
            env_vars.update(
                {
                    "OUT_ROOT": str(out_root),
                    "DEVICE": "cuda",
                    "SEEDS": "1000",
                    "USE_CAFFEINATE": "0",
                    "PYTHON_BIN": sys.executable,
                }
            )
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "scripts" / "run_exp1208_3seed_local.sh")],
                cwd=str(REPO_ROOT),
                env=env_vars,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("[SKIP DONE]", proc.stdout)
            self.assertIn("[ERROR]", proc.stderr)

    # ------------------------------------------------------------------
    # Round-2 Review Fixes: P1-1, P1-2, P1-3, and P2
    # ------------------------------------------------------------------
    def test_p1_1_train_refuses_stale_run_dir_and_cleans_on_explicit_overwrite(self) -> None:
        env_p = str(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml")
        algo_p = str(REPO_ROOT / "configs" / "algo" / "mappo.yaml")
        git_info = get_git_provenance(REPO_ROOT)

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "reused_run"
            run_dir.mkdir(parents=True)
            best_pt = run_dir / "best_model.pt"
            latest_pt = run_dir / "latest.pt"
            best_pt.write_bytes(b"seed-1000-best-weights")
            latest_pt.write_bytes(b"seed-1000-latest-weights")

            env_cfg, algo_cfg, _ = resolve_train_experiment_configs(
                env_p,
                algo_p,
                total_timesteps=8,
                rollout_steps=8,
                eval_interval=1,
                eval_episodes=2,
                device="cpu",
            )
            orig_manifest = build_experiment_manifest(
                config_obj={"env": env_cfg, "algo": algo_cfg.to_dict()},
                training_seed=1000,
                evaluation_seed=11000,
                num_episodes=2,
                checkpoint_path=best_pt,
                repo_root=REPO_ROOT,
            )
            manifest_path = run_dir / MANIFEST_FILENAME
            manifest_path.write_text(json.dumps(orig_manifest), encoding="utf-8")

            # 1) Fresh run (no --resume) targeting existing directory MUST fail before touching manifest/weights
            with self.assertRaisesRegex(RuntimeError, "Refusing to start a fresh training run"):
                run_train_cli(
                    [
                        "--env-config",
                        env_p,
                        "--algo-config",
                        algo_p,
                        "--seed",
                        "1001",
                        "--total-timesteps",
                        "8",
                        "--rollout-steps",
                        "8",
                        "--eval-interval",
                        "1",
                        "--eval-episodes",
                        "2",
                        "--run-dir",
                        str(run_dir),
                        "--no-progress",
                    ]
                )
            self.assertEqual(best_pt.read_bytes(), b"seed-1000-best-weights")
            after_man = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(after_man["training_seed"], 1000)

            # 2) --resume with mismatched seed MUST fail closed before overwriting manifest
            with self.assertRaisesRegex(RuntimeError, "incompatible run_dir"):
                run_train_cli(
                    [
                        "--env-config",
                        env_p,
                        "--algo-config",
                        algo_p,
                        "--seed",
                        "1001",
                        "--resume",
                        str(latest_pt),
                        "--total-timesteps",
                        "8",
                        "--rollout-steps",
                        "8",
                        "--eval-interval",
                        "1",
                        "--eval-episodes",
                        "2",
                        "--run-dir",
                        str(run_dir),
                        "--no-progress",
                    ]
                )
            self.assertEqual(
                json.loads(manifest_path.read_text(encoding="utf-8"))["training_seed"],
                1000,
            )

            # 3) Explicit --overwrite-run-dir MUST remove old best_model.pt so INVALID_DATA never reuses it
            bad_sum = _valid_eval_summary()
            bad_sum["cyclist_collision_rate_pct"] = {"mean": float("nan"), "count": 2}
            with (
                mock.patch("scripts.train.evaluate_baseline", return_value=([], bad_sum)),
                mock.patch("sys.stdout", new_callable=io.StringIO),
            ):
                with self.assertRaisesRegex(RuntimeError, "INVALID_DATA"):
                    run_train_cli(
                        [
                            "--env-config",
                            env_p,
                            "--algo-config",
                            algo_p,
                            "--seed",
                            "1001",
                            "--total-timesteps",
                            "8",
                            "--rollout-steps",
                            "8",
                            "--eval-interval",
                            "1",
                            "--eval-episodes",
                            "2",
                            "--run-dir",
                            str(run_dir),
                            "--overwrite-run-dir",
                            "--no-progress",
                        ]
                    )
            self.assertFalse(best_pt.exists(), "Stale seed-1000 best_model.pt survived --overwrite-run-dir!")
            new_man = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(new_man["training_seed"], 1001)
            self.assertIsNone(new_man["checkpoint_sha256"])
            self.assertEqual(new_man["git_commit"], git_info["git_commit"])

    def test_p1_2_eval_artifact_enforces_seed_range_scenario_hash_version_and_training_seed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            ckpt = rdir / "best_model.pt"
            ckpt.write_bytes(b"valid-ckpt-bytes")
            ckpt_sha = compute_file_sha256(ckpt)
            env_hash = compute_config_hash({"scenario": {"name": "utbm_hard_v2"}})

            def _write_case(name: str, payload: dict[str, Any]) -> Path:
                p = rdir / f"{name}.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                return p

            base_payload = _make_full_eval_payload(train_seed=1000, eval_seed=2000, episodes=10)
            base_payload["policy"] = "checkpoint"
            base_payload["provenance"] = {
                "git_commit": "abc1234",
                "config_hash": "cfg_hash_1",
                "checkpoint_sha256": ckpt_sha,
                "training_seed": 1000,
                "evaluation_seed": 2000,
                "num_episodes": 10,
                "metrics_version": METRICS_VERSION,
                "scenario": "utbm_hard_v2",
                "env_config_hash": env_hash,
                "policy": "checkpoint",
            }

            # Valid baseline passes all strict checks
            p_ok = _write_case("ok", copy.deepcopy(base_payload))
            ok, reason = validate_eval_json_artifact(
                p_ok,
                expected_checkpoint_path=ckpt,
                expected_git_commit="abc1234",
                expected_eval_seed=2000,
                expected_episodes=10,
                expected_training_seed=1000,
                expected_scenario="utbm_hard_v2",
                expected_env_config_hash=env_hash,
                expected_policy="checkpoint",
            )
            self.assertTrue(ok, reason)

            # 1) Shifted unique episode seeds (9000..9009 instead of 2000..2009) MUST fail
            shifted = copy.deepcopy(base_payload)
            for idx, rec in enumerate(shifted["episode_records"]):
                rec["seed"] = 9000 + idx
            ok_pay, errs_pay = validate_eval_payload_integrity(
                shifted, expected_episodes=10, expected_eval_seed=2000
            )
            self.assertFalse(ok_pay)
            self.assertTrue(any("seed range mismatch" in e for e in errs_pay), errs_pay)
            p_shifted = _write_case("shifted", shifted)
            ok_s, reason_s = validate_eval_json_artifact(
                p_shifted, expected_eval_seed=2000, expected_episodes=10
            )
            self.assertFalse(ok_s)
            self.assertIn("seed range mismatch", reason_s)

            # 2) Missing provenance.training_seed when expected_training_seed is given MUST fail
            missing_ts = copy.deepcopy(base_payload)
            missing_ts["provenance"]["training_seed"] = None
            p_mts = _write_case("missing_ts", missing_ts)
            ok_mts, reason_mts = validate_eval_json_artifact(
                p_mts, expected_eval_seed=2000, expected_episodes=10, expected_training_seed=1000
            )
            self.assertFalse(ok_mts)
            self.assertIn("training_seed", reason_mts)

            # 3) Wrong scenario or env_config_hash MUST fail
            wrong_map = copy.deepcopy(base_payload)
            wrong_map["provenance"]["scenario"] = "utbm_trimmed_v2"
            p_wmap = _write_case("wrong_map", wrong_map)
            ok_wm, reason_wm = validate_eval_json_artifact(
                p_wmap, expected_eval_seed=2000, expected_episodes=10, expected_scenario="utbm_hard_v2"
            )
            self.assertFalse(ok_wm)
            self.assertIn("scenario mismatch", reason_wm)

            wrong_ehash = copy.deepcopy(base_payload)
            wrong_ehash["provenance"]["env_config_hash"] = "deadbeef"
            p_weh = _write_case("wrong_ehash", wrong_ehash)
            ok_we, reason_we = validate_eval_json_artifact(
                p_weh, expected_eval_seed=2000, expected_episodes=10, expected_env_config_hash=env_hash
            )
            self.assertFalse(ok_we)
            self.assertIn("env_config_hash mismatch", reason_we)

            # 4) Wrong metrics_version MUST fail
            wrong_ver = copy.deepcopy(base_payload)
            wrong_ver["provenance"]["metrics_version"] = 1
            p_wver = _write_case("wrong_ver", wrong_ver)
            ok_wv, reason_wv = validate_eval_json_artifact(
                p_wver, expected_eval_seed=2000, expected_episodes=10
            )
            self.assertFalse(ok_wv)
            self.assertIn("metrics_version mismatch", reason_wv)

    def test_p1_3_paper_mode_blocks_cross_arm_mixing_missing_methods_and_legacy_files(self) -> None:
        self.assertEqual(DEFAULT_RUNS_DIR, REPO_ROOT / "outputs/runs/exp1213_full_fix")
        self.assertEqual(DEFAULT_BASELINES_DIR, DEFAULT_RUNS_DIR / "baselines")

        arm_prefixes = [
            ("ours", "Ours (v2, Full)"),
            ("wo_belief", "w/o Belief (v2)"),
            ("wo_shield", "w/o Shield (v2)"),
            ("static_calib", "Static IDM Calib (v2)"),
            ("mappo_entity_gru", "MAPPO-EntityAttn-GRU"),
            ("ippo", "IPPO"),
        ]

        def _populate_complete_matrix(runs_dir: Path, base_dir: Path) -> None:
            base_dir.mkdir(parents=True, exist_ok=True)
            for b_fn, b_pol, scen, eseed, off in (
                ("oracle_idm_hard_s2000_100ep.json", "idm", "utbm_hard_v2", 2000, 0.1),
                ("occluded_idm_hard_s2000_100ep.json", "occluded_idm", "utbm_hard_v2", 2000, 0.2),
                ("oracle_idm_trimmed_s0_100ep.json", "idm", "utbm_trimmed_v2", 0, 0.3),
                ("occluded_idm_trimmed_s0_100ep.json", "occluded_idm", "utbm_trimmed_v2", 0, 0.4),
            ):
                env_hash, eval_cfg_hash = expected_eval_hashes_for_scenario(scen, policy=b_pol)
                p = _make_full_eval_payload(train_seed=None, eval_seed=eseed, episodes=10, ret_offset=off)
                p["policy"] = b_pol
                p["provenance"] = {
                    "git_commit": "deadbeef1234",
                    "config_hash": eval_cfg_hash,
                    "env_config_hash": env_hash,
                    "metrics_version": METRICS_VERSION,
                    "scenario": scen,
                    "policy": b_pol,
                }
                (base_dir / b_fn).write_text(json.dumps(p), encoding="utf-8")

            offset = 1.0
            for prefix, label in arm_prefixes:
                sig = {k: v for k, v in METHOD_FINGERPRINTS[label].items() if k != "policy"}
                for s in (1000, 1001, 1002):
                    rdir = runs_dir / f"{prefix}_s{s}"
                    rdir.mkdir(parents=True, exist_ok=True)
                    ckpt = rdir / "best_model.pt"
                    ckpt.write_bytes(f"{prefix}-seed-{s}-weights".encode("utf-8"))
                    ckpt_sha = compute_file_sha256(ckpt)
                    man = {
                        "git_commit": "deadbeef1234",
                        "config_hash": f"cfg-{prefix}",
                        "checkpoint_sha256": ckpt_sha,
                        "training_seed": s,
                        "metrics_version": METRICS_VERSION,
                        "algo_signature": sig,
                    }
                    (rdir / MANIFEST_FILENAME).write_text(json.dumps(man), encoding="utf-8")
                    for fn, scen, eseed in (
                        ("eval_hard_s2000_100ep.json", "utbm_hard_v2", 2000),
                        ("eval_trimmed_s0_100ep.json", "utbm_trimmed_v2", 0),
                    ):
                        env_hash, eval_cfg_hash = expected_eval_hashes_for_scenario(
                            scen, policy="checkpoint"
                        )
                        offset += 0.1
                        p = _make_full_eval_payload(
                            train_seed=s, eval_seed=eseed, episodes=10, ret_offset=offset
                        )
                        p["policy"] = "checkpoint"
                        p["provenance"] = {
                            "git_commit": "deadbeef1234",
                            "config_hash": eval_cfg_hash,
                            "env_config_hash": env_hash,
                            "checkpoint_sha256": ckpt_sha,
                            "training_seed": s,
                            "evaluation_seed": eseed,
                            "num_episodes": 10,
                            "metrics_version": METRICS_VERSION,
                            "scenario": scen,
                            "policy": "checkpoint",
                            "algo_signature": sig,
                        }
                        (rdir / fn).write_text(json.dumps(p), encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td) / "runs"
            base_dir = Path(td) / "baselines"
            _populate_complete_matrix(runs_dir, base_dir)
            specs = build_specs(runs_dir, base_dir)

            # 1) Complete valid matrix passes strict paper mode for both Markdown & LaTeX
            md = render_markdown(specs, expected_episodes=10, mode="paper")
            tex = render_latex(specs, expected_episodes=10, mode="paper")
            self.assertNotIn("TBD", md)
            self.assertNotIn("[DEV MODE]", md)
            self.assertIn("Ours (v2, Full)", tex)

            # 1b) Round-3 P1-2: --no-shield, --stochastic, and wrong env_config_hash on SAME ckpt MUST fail paper mode
            hard_env_cfg = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
            ours_2 = runs_dir / "ours_s1002" / "eval_hard_s2000_100ep.json"
            orig_ours_2 = json.loads(ours_2.read_text(encoding="utf-8"))

            for tamper_name, field_key, bad_val in (
                (
                    "no_shield_eval",
                    "config_hash",
                    compute_eval_config_hash(
                        hard_env_cfg, policy="checkpoint", use_shield_override=False
                    ),
                ),
                (
                    "stochastic_eval",
                    "config_hash",
                    compute_eval_config_hash(hard_env_cfg, policy="checkpoint", stochastic=True),
                ),
                ("wrong_env_hash", "env_config_hash", "0" * 64),
            ):
                with self.subTest(tamper=tamper_name):
                    tampered = copy.deepcopy(orig_ours_2)
                    tampered["provenance"][field_key] = bad_val
                    ours_2.write_text(json.dumps(tampered), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "hash mismatch"):
                        render_markdown(specs, expected_episodes=10, mode="paper")
            ours_2.write_text(json.dumps(orig_ours_2), encoding="utf-8")

            # 2) Cross-arm contamination: put wo_shield eval (even with matching seed/sha) into ours_s1002
            tampered_cross = json.loads(ours_2.read_text(encoding="utf-8"))
            tampered_cross["provenance"]["algo_signature"]["use_shield"] = False
            ours_2.write_text(json.dumps(tampered_cross), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "algo_signature|Method configuration mismatch"):
                render_markdown(specs, expected_episodes=10, mode="paper")
            with self.assertRaisesRegex(ValueError, "algo_signature|Method configuration mismatch"):
                render_markdown(specs, expected_episodes=10, mode="dev")

            # 3) Legacy eval without provenance placed into ours_s1002 -> rejected in paper mode
            legacy_copy = _make_full_eval_payload(train_seed=1002, eval_seed=2000, episodes=10, ret_offset=99.0)
            legacy_copy.pop("provenance", None)
            ours_2.write_text(json.dumps(legacy_copy), encoding="utf-8")
            (runs_dir / "ours_s1002" / MANIFEST_FILENAME).unlink()
            with self.assertRaisesRegex(ValueError, "provenance"):
                render_markdown(specs, expected_episodes=10, mode="paper")

            # 4) Missing entire method (e.g. IPPO) -> rejected in paper mode, allowed as TBD in dev mode
            runs_dir2 = Path(td) / "runs_missing"
            base_dir2 = Path(td) / "baselines_missing"
            _populate_complete_matrix(runs_dir2, base_dir2)
            for s in (1000, 1001, 1002):
                for fn in ("eval_hard_s2000_100ep.json", "eval_trimmed_s0_100ep.json"):
                    (runs_dir2 / f"ippo_s{s}" / fn).unlink()
            specs_missing = build_specs(runs_dir2, base_dir2)
            with self.assertRaisesRegex(ValueError, "Missing evaluation data for 'IPPO'"):
                render_markdown(specs_missing, expected_episodes=10, mode="paper")
            with self.assertRaisesRegex(ValueError, "Missing evaluation data for 'IPPO'"):
                render_latex(specs_missing, expected_episodes=10, mode="paper")
            md_dev = render_markdown(specs_missing, expected_episodes=10, mode="dev")
            self.assertIn("[DEV MODE]", md_dev)
            self.assertIn("TBD", md_dev)

    def test_p2_lagrangian_rejects_nonfinite_external_costs(self) -> None:
        # 1) Direct LagrangianMultiplier.update() rejects NaN / Inf without mutating value
        lam = LagrangianMultiplier(enabled=True, lambda_init=0.25, lr=0.4, cost_limit=0.14, lambda_max=1.5)
        for bad_cost in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(FloatingPointError):
                lam.update(bad_cost)
            self.assertEqual(lam.value, 0.25)

        # 2) Round-3 P2-1: MAPPOTrainer.update(buf, completed_episode_costs=[nan]) must be 100% atomic:
        #    raises BEFORE mutating policy params, optimizer state, update_count, OR lagrangian value.
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=False,
            use_entity_attn=False,
            use_belief=False,
            use_shield=False,
            use_lagrangian=True,
            lambda_init=0.1,
            lagrangian_lr=0.4,
            cost_limit=0.14,
            lambda_max=1.5,
            rollout_steps=8,
            num_minibatches=2,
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
            seed=7,
        )
        env = _LongEpisodeSingleEnv(ep_len=20)
        buf = trainer.collect_rollout(env)
        before_params = {k: v.detach().clone() for k, v in trainer.policy.named_parameters()}
        before_opt_len = len(trainer.optimizer.state)
        before_upd = trainer.update_count
        lam_before = trainer.lagrangian.value

        for kwargs in (
            {"completed_episode_costs": [float("nan")]},
            {"completed_episode_costs": [0.1], "completed_episode_coll_costs": [float("inf")]},
        ):
            with self.assertRaises(FloatingPointError):
                trainer.update(buf, **kwargs)
            self.assertEqual(trainer.lagrangian.value, lam_before)
            self.assertTrue(math.isfinite(trainer.lagrangian.value))
            self.assertEqual(trainer.update_count, before_upd)
            self.assertEqual(len(trainer.optimizer.state), before_opt_len)
            for k, p in trainer.policy.named_parameters():
                self.assertTrue(
                    torch.equal(p, before_params[k]),
                    f"Parameter {k} mutated despite FloatingPointError in cost check!",
                )

    def test_round3_p1_3_recomputes_core_metrics_and_enforces_seed_order(self) -> None:
        base = _make_full_eval_payload(train_seed=1000, eval_seed=2000, episodes=10, av_cyc_crash_eps=1)
        ok, errs = validate_eval_payload_integrity(base, expected_episodes=10, expected_eval_seed=2000)
        self.assertTrue(ok, errs)

        # 1) Tampering CycDRAC mean (3.74 -> 0.01) MUST be rejected
        tampered_drac = copy.deepcopy(base)
        tampered_drac["summary"]["av_cyclist_max_drac_mps2"]["mean"] = 0.01
        ok_d, errs_d = validate_eval_payload_integrity(
            tampered_drac, expected_episodes=10, expected_eval_seed=2000
        )
        self.assertFalse(ok_d)
        self.assertTrue(any("av_cyclist_max_drac_mps2.mean mismatch" in e for e in errs_d), errs_d)

        # 2) Tampering CycDRAC p95, TTC risk, jerk, or shield rate MUST be rejected
        for s_key, field, bad_v in (
            ("av_cyclist_max_drac_mps2", "p95", 0.5),
            ("av_cyclist_ttc_risk_rate_pct", "mean", 0.0),
            ("av_mean_abs_jerk_mps3", "mean", 9.9),
            ("shield_intervention_rate_pct", "mean", 42.0),
        ):
            with self.subTest(metric=f"{s_key}.{field}"):
                t = copy.deepcopy(base)
                t["summary"][s_key][field] = bad_v
                ok_m, errs_m = validate_eval_payload_integrity(
                    t, expected_episodes=10, expected_eval_seed=2000
                )
                self.assertFalse(ok_m)
                self.assertTrue(any(f"{s_key}.{field} mismatch" in e for e in errs_m), errs_m)

        # 3) Swapping seeds of two episodes (same set 2000..2009, wrong order) MUST be rejected
        swapped = copy.deepcopy(base)
        swapped["episode_records"][0]["seed"], swapped["episode_records"][1]["seed"] = (
            swapped["episode_records"][1]["seed"],
            swapped["episode_records"][0]["seed"],
        )
        ok_sw, errs_sw = validate_eval_payload_integrity(
            swapped, expected_episodes=10, expected_eval_seed=2000
        )
        self.assertFalse(ok_sw)
        self.assertTrue(any("seed order mismatch" in e for e in errs_sw), errs_sw)

    def test_round3_p1_1_runner_defaults_to_isolated_baselines_and_runs_them_first(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td) / "exp_dry"
            env_vars = dict(os.environ)
            env_vars.update(
                {
                    "OUT_ROOT": str(out_root),
                    "DRY_RUN": "1",
                    "SEEDS": "1000",
                    "USE_CAFFEINATE": "0",
                    "PYTHON_BIN": sys.executable,
                }
            )
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "scripts" / "run_exp1208_3seed_local.sh")],
                cwd=str(REPO_ROOT),
                env=env_vars,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(f"BASELINES_DIR: {out_root}/baselines", proc.stdout)
            self.assertNotIn("baselines_1206", proc.stdout)
            # All 4 IDM baselines must be scheduled BEFORE the first RL training invocation
            idx_base = proc.stdout.find("oracle_idm_hard_s2000_100ep.json")
            idx_base_ood = proc.stdout.find("occluded_idm_trimmed_s0_100ep.json")
            idx_train = proc.stdout.find("scripts/train.py")
            self.assertGreater(idx_base, -1)
            self.assertGreater(idx_base_ood, -1)
            self.assertGreater(idx_train, idx_base_ood)

    def test_round3_p2_2_cross_dir_and_wrong_algo_resume_rejected_before_dir_creation(self) -> None:
        env_p = str(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml")
        algo_mappo = str(REPO_ROOT / "configs" / "algo" / "mappo.yaml")
        algo_shield = str(REPO_ROOT / "configs" / "algo" / "mappo_belief_shield_v2.yaml")

        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src_s1000"
            src_dir.mkdir(parents=True)
            env_cfg, algo_cfg, _ = resolve_train_experiment_configs(
                env_p,
                algo_mappo,
                total_timesteps=8,
                rollout_steps=8,
                eval_interval=1,
                eval_episodes=2,
                device="cpu",
            )
            src_ckpt = src_dir / "latest.pt"
            torch.save({"algo_config": algo_cfg.to_dict(), "extra": {}}, str(src_ckpt))
            src_man = build_experiment_manifest(
                config_obj={"env": env_cfg, "algo": algo_cfg.to_dict()},
                training_seed=1000,
                evaluation_seed=11000,
                num_episodes=2,
                repo_root=REPO_ROOT,
            )
            (src_dir / MANIFEST_FILENAME).write_text(json.dumps(src_man), encoding="utf-8")

            # 1) Cross-directory --resume into a fresh target dir MUST fail BEFORE creating target dir
            fresh_target = Path(td) / "brand_new_s1001"
            with self.assertRaisesRegex(RuntimeError, "cross-directory --resume"):
                run_train_cli(
                    [
                        "--env-config",
                        env_p,
                        "--algo-config",
                        algo_mappo,
                        "--seed",
                        "1001",
                        "--resume",
                        str(src_ckpt),
                        "--total-timesteps",
                        "8",
                        "--rollout-steps",
                        "8",
                        "--eval-interval",
                        "1",
                        "--eval-episodes",
                        "2",
                        "--run-dir",
                        str(fresh_target),
                        "--no-progress",
                    ]
                )
            self.assertFalse(
                fresh_target.exists(),
                "Target directory must NOT be created when cross-directory --resume is rejected!",
            )

            # 2) Same-directory --resume where checkpoint internal algo_config disagrees MUST fail
            env_s, cfg_s, _ = resolve_train_experiment_configs(
                env_p,
                algo_shield,
                total_timesteps=8,
                rollout_steps=8,
                eval_interval=1,
                eval_episodes=2,
                device="cpu",
            )
            bad_dir = Path(td) / "tampered_algo_ckpt"
            bad_dir.mkdir(parents=True)
            # Manifest claims shield v2, but checkpoint inside has plain mappo (use_shield=False)
            bad_man = build_experiment_manifest(
                config_obj={"env": env_s, "algo": cfg_s.to_dict()},
                training_seed=1000,
                evaluation_seed=1000,
                num_episodes=2,
                repo_root=REPO_ROOT,
            )
            (bad_dir / MANIFEST_FILENAME).write_text(json.dumps(bad_man), encoding="utf-8")
            bad_ckpt = bad_dir / "latest.pt"
            torch.save({"algo_config": algo_cfg.to_dict(), "extra": {}}, str(bad_ckpt))
            with self.assertRaisesRegex(RuntimeError, "algo_signature"):
                run_train_cli(
                    [
                        "--env-config",
                        env_p,
                        "--algo-config",
                        algo_shield,
                        "--seed",
                        "1000",
                        "--resume",
                        str(bad_ckpt),
                        "--total-timesteps",
                        "8",
                        "--rollout-steps",
                        "8",
                        "--eval-interval",
                        "1",
                        "--eval-episodes",
                        "2",
                        "--run-dir",
                        str(bad_dir),
                        "--no-progress",
                    ]
                )

    def test_conditional_projection_preserves_admissible_nominal_and_projects_when_blocked(self) -> None:
        from scripts.calm27_decision_audit import (
            apply_conditional_projection_logits,
            intervene,
        )
        from scripts.calm27_projection import Measure, allocate

        # Row 0 (AV 10 @ 40.3s rank-reversal case): nominal=0 (0.3130) is admissible,
        # action 2 (0.1583) is blocked -> Pi(q) promotes action 1 (0.3179 > 0.3130),
        # while conditional_proj MUST keep nominal action 0!
        # Row 1 (blocked nominal case where Pi(q) != ordinary masking):
        # nominal=2 (0.45) is blocked; q[0]=0.22 > q[1]=0.15 so ordinary masking picks 0,
        # while ordered projection transfers 0.45 from 2 -> 1 (0.60 > 0.22), so BOTH
        # ordered projection AND conditional_proj MUST pick action 1!
        q = np.array(
            [
                [0.3130, 0.1597, 0.1583, 0.2501, 0.1189, 1e-9, 1e-9],
                [0.2200, 0.1500, 0.4500, 0.1300, 0.0500, 1e-9, 1e-9],
            ],
            dtype=np.float64,
        )
        q = q / q.sum(axis=1, keepdims=True)
        allowed = np.array(
            [
                [True, True, False, True, True, False, False],
                [True, True, False, True, True, False, False],
            ],
            dtype=bool,
        )
        inflow = allocate(q, allowed)
        proj_probs = q * allowed + inflow
        proj_probs = proj_probs / proj_probs.sum(axis=1, keepdims=True)

        masked_logits = torch.log(torch.tensor(q, dtype=torch.float32))
        proj_logits = torch.where(
            torch.tensor(allowed),
            torch.log(torch.tensor(np.clip(proj_probs, 1e-12, 1.0), dtype=torch.float32)),
            torch.tensor(-1e9, dtype=torch.float32),
        )
        raw = masked_logits.argmax(dim=-1)
        effective = torch.tensor(allowed, dtype=torch.bool)

        # Verify precondition: ordered projection flips row 0 to 1, ordinary masking keeps 0;
        # on row 1, ordinary masking picks 0 while ordered projection picks 1.
        self.assertEqual(raw.tolist(), [0, 2])
        self.assertEqual(proj_logits.argmax(dim=-1).tolist(), [1, 1])
        self.assertEqual(masked_logits.masked_fill(~effective, -1e9).argmax(dim=-1).tolist(), [0, 0])

        cond_logits = apply_conditional_projection_logits(proj_logits, raw, effective, masked_logits)
        self.assertEqual(cond_logits.argmax(dim=-1).tolist(), [0, 1])

        # End-to-end check via intervene(..., 'conditional_proj') + Measure(expect_zero_missed=True)
        dummy_policy = SimpleNamespace(
            policy=SimpleNamespace(
                config=SimpleNamespace(shield_ordered_projection=True),
                logits_from_features=lambda feat, b, *, env_mask, shield_mask: (
                    proj_logits,
                    raw,
                    effective,
                    masked_logits,
                ),
            )
        )
        intervene(dummy_policy, "conditional_proj")
        m = Measure(dummy_policy, expect_zero_missed=True)
        out_logits, _, _, _ = dummy_policy.policy.logits_from_features(
            None, None, env_mask=effective, shield_mask=effective
        )
        self.assertEqual(out_logits.argmax(dim=-1).tolist(), [0, 1])
        self.assertEqual(m.counter["active"], 2)
        self.assertEqual(m.counter["blocked"], 1)
        self.assertEqual(m.counter["changed"], 1)
        self.assertEqual(m.counter["missed"], 0)


if __name__ == "__main__":
    unittest.main()
