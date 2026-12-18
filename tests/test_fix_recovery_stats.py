"""Unit tests verifying Layer 3 midblock recovery separation from safety mask and stats."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.ppo import CheckpointPolicy
from marl_decision.algos.shield import PreSamplingShield, apply_action_mask_and_projection
from marl_decision.algos.shield.recovery import (
    apply_midblock_stall_recovery,
    is_midblock_stall_candidate,
)
from marl_decision.algos.shield.types import (
    ACT_ACCEL,
    ACT_DECEL,
    ACT_KEEP,
    ACT_LANE_LEFT,
    ACT_MILD_ACCEL,
    ACT_MILD_DECEL,
    ACT_STRONG_ACCEL,
    ACT_YIELD_STOP,
    EgoShieldContext,
    RiskFlags,
)


def _load_run_baseline_module():
    spec = importlib.util.spec_from_file_location(
        "run_baseline_mod", REPO_ROOT / "scripts" / "run_baseline.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_shield(
    *,
    num_actions: int = 7,
    enabled: bool = True,
    use_belief: bool = False,
    hysteresis_steps: int = 0,
) -> PreSamplingShield:
    cfg = AlgoConfig(
        use_belief=use_belief,
        belief_dim=18,
        use_shield=enabled,
        shield_motor_vehicle_gating=False,
        shield_hysteresis_steps=hysteresis_steps,
        shield_default_tau0=0.32,
        shield_default_tau1=0.16,
    )
    return PreSamplingShield(
        cfg,
        obs_dim=92,
        num_actions=num_actions,
        ego_dim=11,
        max_cyclists=4,
        max_vehicles=5,
    )


def _midblock_stall_obs(*, dist_junc: float = 47.7, tls_dist: float = 51.0, tls_green: float = 0.0) -> np.ndarray:
    obs = np.zeros((92,), dtype=np.float32)
    obs[0] = 0.0
    obs[4] = dist_junc / 60.0
    obs[9] = tls_dist / 60.0
    obs[10] = tls_green
    return obs


def _moving_clear_obs(speed_mps: float = 6.0) -> np.ndarray:
    obs = np.zeros((92,), dtype=np.float32)
    obs[0] = speed_mps / 13.89
    obs[4] = 40.0 / 60.0
    obs[9] = 50.0 / 60.0
    obs[10] = 1.0
    return obs


def _cyclist_threat_obs() -> np.ndarray:
    obs = np.zeros((92,), dtype=np.float32)
    obs[0] = 6.0 / 13.89
    obs[4] = 4.0 / 60.0
    obs[11] = 1.0
    obs[12] = 5.0 / 60.0
    obs[13] = 2.0 / 60.0
    obs[15] = -4.0 / 15.0
    obs[16] = 1.2 / 5.0
    return obs


def _make_context(**overrides) -> EgoShieldContext:
    base = dict(
        ego_speed=0.0,
        dist_junc=40.0,
        in_junc=False,
        near_junc=False,
        turn_l=False,
        turn_r=False,
        tls_dist=50.0,
        tls_green=False,
        v_surge=1.2,
        v_strong=2.2,
        t_warn=3.0,
        t_mod=2.0,
        t_hard=1.5,
        ttc_horizon=5.0,
    )
    base.update(overrides)
    return EgoShieldContext(**base)


class _StubActorCritic(torch.nn.Module):
    """Minimal policy stub returning caller-controlled fixed logits per row."""

    def __init__(self, num_actions: int, logits_queue: list[torch.Tensor]) -> None:
        super().__init__()
        self.num_actions = num_actions
        self._logits_queue = logits_queue

    def init_rnn_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((batch_size, 1), dtype=torch.float32, device=device)

    def encode_actor_step(
        self,
        obs: torch.Tensor,
        rnn_state: torch.Tensor,
        *,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        bsz = obs.shape[0]
        feat = self._logits_queue.pop(0).to(obs.device)
        assert feat.shape == (bsz, self.num_actions)
        return feat, rnn_state, None, None

    def logits_from_features(
        self,
        feat: torch.Tensor,
        b_logits: torch.Tensor | None,
        *,
        env_mask: torch.Tensor | None = None,
        shield_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del b_logits
        return apply_action_mask_and_projection(
            feat,
            use_action_mask=True,
            use_ordered_projection=False,
            env_mask=env_mask,
            shield_mask=shield_mask,
        )


def _one_hot_logits(batch_size: int, chosen: list[int], num_actions: int = 7) -> torch.Tensor:
    logits = torch.full((batch_size, num_actions), -5.0, dtype=torch.float32)
    for row, act in enumerate(chosen):
        logits[row, act] = 5.0
    return logits


class TestFixRecoveryStats(unittest.TestCase):
    def test_clear_midblock_stall_separates_safety_and_recovery_masks_7a_and_9a(self) -> None:
        for num_actions, expected_blocked in (
            (7, (ACT_KEEP, ACT_DECEL, ACT_YIELD_STOP)),
            (9, (ACT_KEEP, ACT_MILD_DECEL, ACT_DECEL, ACT_YIELD_STOP)),
        ):
            shield = _make_shield(num_actions=num_actions)
            obs = _midblock_stall_obs()
            env_mask = np.ones((num_actions,), dtype=bool)

            comb, vis, bel = shield.evaluate_masks(obs, env_mask, agent_ids=("av_0",))
            safety = shield.last_safety_mask
            rec = shield.last_recovery_mask
            rec_blk = shield.last_recovery_blocked_mask

            assert safety is not None and rec is not None and rec_blk is not None
            self.assertEqual(safety.shape, (num_actions,))
            self.assertEqual(rec.shape, (num_actions,))
            self.assertEqual(rec_blk.shape, (num_actions,))
            self.assertTrue(bool(safety[ACT_YIELD_STOP]))
            self.assertTrue(bool(vis[ACT_YIELD_STOP]))
            self.assertTrue(bool(bel[ACT_YIELD_STOP]))
            self.assertFalse(bool(comb[ACT_YIELD_STOP]))
            self.assertTrue(np.array_equal(rec, ~rec_blk))
            self.assertTrue(np.array_equal(comb, safety & ~rec_blk))

            expected_arr = np.zeros((num_actions,), dtype=bool)
            for idx in expected_blocked:
                expected_arr[idx] = True
            self.assertTrue(np.array_equal(rec_blk, expected_arr))

            detailed = shield.evaluate_masks_detailed(obs, env_mask, agent_ids=("av_0",))
            self.assertTrue(np.array_equal(detailed["shield_mask"], comb))
            self.assertTrue(np.array_equal(detailed["safety_mask"], safety))
            self.assertTrue(np.array_equal(detailed["recovery_mask"], rec))
            self.assertTrue(np.array_equal(detailed["recovery_blocked_mask"], rec_blk))

    def test_pure_helper_does_not_mutate_and_respects_longitudinal_safety(self) -> None:
        env_2d = np.ones((2, 9), dtype=bool)
        safety_2d = np.ones((2, 9), dtype=bool)
        # Row 0: clear midblock stall (lateral lane-left blocked should NOT suppress recovery).
        safety_2d[0, ACT_LANE_LEFT] = False
        # Row 1: safety mask restricts ACT_MILD_ACCEL while ACT_ACCEL remains True -> must NOT fire.
        safety_2d[1, ACT_MILD_ACCEL] = False
        safety_before = safety_2d.copy()

        rec_blk = apply_midblock_stall_recovery(safety_2d, env_2d, [True, True], 9)
        self.assertTrue(np.array_equal(safety_2d, safety_before))
        self.assertTrue(bool(rec_blk[0, ACT_YIELD_STOP]))
        self.assertTrue(bool(rec_blk[0, ACT_MILD_DECEL]))
        self.assertFalse(bool(rec_blk[0, ACT_LANE_LEFT]))
        self.assertFalse(bool(rec_blk[1].any()))

        for blocked_action in (
            ACT_KEEP,
            ACT_ACCEL,
            ACT_STRONG_ACCEL,
            ACT_DECEL,
            ACT_YIELD_STOP,
            ACT_MILD_ACCEL,
            ACT_MILD_DECEL,
        ):
            s_row = np.ones((1, 9), dtype=bool)
            s_row[0, blocked_action] = False
            rb = apply_midblock_stall_recovery(s_row, np.ones((1, 9), dtype=bool), [True], 9)
            self.assertFalse(bool(rb.any()), f"Recovery must not fire when {blocked_action} is restricted")

        # Disabled env accel suppresses recovery.
        env_no_accel = np.ones((1, 7), dtype=bool)
        env_no_accel[0, ACT_ACCEL] = False
        rb_env = apply_midblock_stall_recovery(
            np.ones((1, 7), dtype=bool), env_no_accel, [True], 7
        )
        self.assertFalse(bool(rb_env.any()))

    def test_risk_flags_and_junction_foe_block_recovery(self) -> None:
        ctx = _make_context()
        self.assertTrue(is_midblock_stall_candidate(ctx, RiskFlags()))
        for flag_name in (
            "has_close_ahead_veh",
            "has_close_ahead_cyc",
            "has_junc_foe",
            "has_tight_foe",
            "has_cyc_junc_foe",
            "has_cyc_tight_foe",
        ):
            flags = RiskFlags(**{flag_name: True})
            self.assertFalse(is_midblock_stall_candidate(ctx, flags), flag_name)

        # End-to-end: stopped ego 18m before junction (dist_junc > 15 and near_junc == True)
        # with a crossing cyclist foe -> recovery must NOT fire and YIELD_STOP must stay True.
        shield = _make_shield(num_actions=7)
        obs = _midblock_stall_obs(dist_junc=18.0, tls_dist=25.0, tls_green=1.0)
        obs[11] = 1.0
        obs[12] = 10.0 / 60.0
        obs[13] = 5.0 / 60.0
        obs[15] = -3.0 / 15.0
        obs[16] = 2.0 / 5.0
        env_mask = np.ones((7,), dtype=bool)
        comb, _, _ = shield.evaluate_masks(obs, env_mask, agent_ids=("av_0",))
        assert shield.last_safety_mask is not None
        assert shield.last_recovery_blocked_mask is not None
        self.assertFalse(bool(shield.last_recovery_blocked_mask.any()))
        self.assertTrue(bool(shield.last_safety_mask[ACT_YIELD_STOP]))
        self.assertTrue(bool(comb[ACT_YIELD_STOP]))

    def test_belief_restriction_prevents_recovery_override(self) -> None:
        shield = _make_shield(num_actions=7, use_belief=True, hysteresis_steps=0)
        # dist_junc=18m satisfies both dist_junc > 15m (midblock candidate) and dist_junc <= 22m (Layer 2 active).
        obs = _midblock_stall_obs(dist_junc=18.0, tls_dist=25.0, tls_green=0.0)
        # Place an occluder vehicle 20m ahead in adjacent lane (abs(lat) > 3.0 -> no close_ahead_veh).
        obs[47] = 1.0
        obs[48] = 20.0 / 60.0
        obs[49] = 4.0 / 60.0
        bel = np.zeros((18,), dtype=np.float32)
        bel[6] = 0.80  # front_mid high belief blocks STRONG_ACCEL while ACCEL stays allowed
        env_mask = np.ones((7,), dtype=bool)

        comb, _, bel_mask = shield.evaluate_masks(obs, env_mask, belief_probs=bel, agent_ids=("av_0",))
        assert shield.last_safety_mask is not None
        assert shield.last_recovery_blocked_mask is not None
        self.assertFalse(bool(bel_mask[ACT_STRONG_ACCEL]))
        self.assertTrue(bool(shield.last_safety_mask[ACT_ACCEL]))
        self.assertFalse(bool(shield.last_recovery_blocked_mask.any()))
        self.assertTrue(bool(comb[ACT_YIELD_STOP]))

    def test_disabled_shield_resets_last_masks(self) -> None:
        shield = _make_shield(num_actions=7, enabled=False)
        for obs, env_mask, expected_shape in (
            (_midblock_stall_obs(), np.ones((7,), dtype=bool), (7,)),
            (np.stack([_midblock_stall_obs(), _moving_clear_obs()], axis=0), np.ones((2, 7), dtype=bool), (2, 7)),
        ):
            comb, vis, bel = shield.evaluate_masks(obs, env_mask)
            self.assertTrue(comb.all() and vis.all() and bel.all())
            assert shield.last_safety_mask is not None
            assert shield.last_recovery_mask is not None
            assert shield.last_recovery_blocked_mask is not None
            self.assertEqual(shield.last_safety_mask.shape, expected_shape)
            self.assertTrue(shield.last_safety_mask.all())
            self.assertTrue(shield.last_recovery_mask.all())
            self.assertFalse(shield.last_recovery_blocked_mask.any())

    def test_checkpoint_policy_step_and_batch_separate_recovery_from_safety_stats(self) -> None:
        algo_cfg = AlgoConfig(
            use_belief=False,
            use_shield=True,
            shield_motor_vehicle_gating=False,
            shield_hysteresis_steps=0,
            shield_ordered_projection=False,
        )
        env_mask = np.ones((7,), dtype=bool)

        # Single-agent path (_step_internal via step):
        # 1) Clear midblock stall where nominal action is YIELD_STOP -> recovery only
        # 2) Cyclist threat where nominal action is ACCEL -> safety only
        stub_single = _StubActorCritic(
            7,
            [
                _one_hot_logits(1, [ACT_YIELD_STOP]),
                _one_hot_logits(1, [ACT_ACCEL]),
            ],
        )
        policy = CheckpointPolicy(
            policy=stub_single,  # type: ignore[arg-type]
            algo_cfg=algo_cfg,
            obs_dim=92,
            state_dim=64,
            num_actions=7,
            ego_dim=11,
            max_cyclists=4,
            max_vehicles=5,
        )
        _, xai1 = policy._step_internal(
            _midblock_stall_obs(), env_mask, agent_id="av_0", return_xai=True
        )
        assert xai1 is not None
        self.assertEqual(xai1["trigger_reason"], "midblock_recovery")
        self.assertTrue(xai1["recovery_blocked"])
        self.assertFalse(xai1["safety_blocked"])

        stats1 = policy.get_episode_shield_stats()
        self.assertEqual(stats1["active_decision_count"], 1)
        self.assertEqual(stats1["recovery_blocked_count"], 1)
        self.assertEqual(stats1["recovery_changed_count"], 1)
        self.assertEqual(stats1["safety_blocked_count"], 0)
        self.assertEqual(stats1["safety_changed_count"], 0)
        self.assertEqual(stats1["nominal_blocked_count"], 1)
        self.assertEqual(stats1["decision_changed_count"], 1)
        self.assertAlmostEqual(float(stats1["recovery_override_rate"]), 1.0)
        self.assertAlmostEqual(float(stats1["safety_intervention_rate"]), 0.0)

        _, xai2 = policy._step_internal(
            _cyclist_threat_obs(), env_mask, agent_id="av_0", return_xai=True
        )
        assert xai2 is not None
        self.assertTrue(xai2["safety_blocked"])
        self.assertFalse(xai2["recovery_blocked"])

        stats2 = policy.get_episode_shield_stats()
        self.assertEqual(stats2["active_decision_count"], 2)
        self.assertEqual(stats2["safety_blocked_count"], 1)
        self.assertEqual(stats2["recovery_blocked_count"], 1)
        self.assertEqual(
            stats2["nominal_blocked_count"],
            stats2["safety_blocked_count"] + stats2["recovery_blocked_count"],
        )
        self.assertEqual(
            stats2["decision_changed_count"],
            stats2["safety_changed_count"]
            + stats2["recovery_changed_count"]
            + stats2["admissible_changed_count"],
        )

        # Batched path (select_actions): row 0 recovery-only (KEEP), row 1 safety-only (ACCEL), row 2 clear (KEEP)
        stub_batch = _StubActorCritic(
            7,
            [_one_hot_logits(3, [ACT_KEEP, ACT_ACCEL, ACT_KEEP])],
        )
        policy_b = CheckpointPolicy(
            policy=stub_batch,  # type: ignore[arg-type]
            algo_cfg=algo_cfg,
            obs_dim=92,
            state_dim=64,
            num_actions=7,
            ego_dim=11,
            max_cyclists=4,
            max_vehicles=5,
        )
        policy_b.select_actions(
            {
                "av_0": _midblock_stall_obs(),
                "av_1": _cyclist_threat_obs(),
                "av_2": _moving_clear_obs(),
            },
            {
                "av_0": {"action_mask": env_mask, "active": True},
                "av_1": {"action_mask": env_mask, "active": True},
                "av_2": {"action_mask": env_mask, "active": True},
            },
        )
        sb = policy_b.get_episode_shield_stats()
        self.assertEqual(sb["active_decision_count"], 3)
        self.assertEqual(sb["safety_blocked_count"], 1)
        self.assertEqual(sb["recovery_blocked_count"], 1)
        self.assertEqual(sb["nominal_blocked_count"], 2)
        self.assertEqual(sb["safety_changed_count"], 1)
        self.assertEqual(sb["recovery_changed_count"], 1)
        self.assertEqual(sb["decision_changed_count"], 2)
        self.assertEqual(sb["admissible_changed_count"], 0)
        self.assertAlmostEqual(float(sb["safety_intervention_rate"]), 1.0 / 3.0)
        self.assertAlmostEqual(float(sb["recovery_override_rate"]), 1.0 / 3.0)

        # Verify run_baseline.aggregate_metrics preserves exact separation and totals.
        rb_mod = _load_run_baseline_module()
        ep_base = {
            "collision_occurred": False,
            "cyclist_collision_occurred": False,
            "min_ttc": float("inf"),
            "ttc_risk_rate": 0.0,
            "num_avs": 3,
            "max_connector_queue": 0,
            "total_collisions": 0,
            "cyclist_collisions": 0,
            "gridlock": False,
            "av_timeout": False,
            "av_passing_rate": 1.0,
            "cyclist_passing_rate": 1.0,
            "av_mean_speed": 5.0,
            "cyclist_mean_speed": 4.0,
            "mean_av_return": 1.0,
            "mean_inference_ms": 1.0,
            "active_decision_count": int(sb["active_decision_count"]),
            "nominal_blocked_count": int(sb["nominal_blocked_count"]),
            "safety_blocked_count": int(sb["safety_blocked_count"]),
            "recovery_blocked_count": int(sb["recovery_blocked_count"]),
            "decision_changed_count": int(sb["decision_changed_count"]),
            "safety_changed_count": int(sb["safety_changed_count"]),
            "recovery_changed_count": int(sb["recovery_changed_count"]),
            "admissible_changed_count": int(sb["admissible_changed_count"]),
            "shield_intervention_rate": float(sb["shield_intervention_rate"]),
            "nominal_action_blocked_rate": float(sb["nominal_action_blocked_rate"]),
            "safety_intervention_rate": float(sb["safety_intervention_rate"]),
            "recovery_override_rate": float(sb["recovery_override_rate"]),
            "deterministic_action_changed_rate": float(sb["deterministic_action_changed_rate"]),
            "safety_action_changed_rate": float(sb["safety_action_changed_rate"]),
            "recovery_action_changed_rate": float(sb["recovery_action_changed_rate"]),
            "admissible_action_changed_rate": float(sb["admissible_action_changed_rate"]),
        }
        agg = rb_mod.aggregate_metrics([ep_base, dict(ep_base)])
        self.assertEqual(agg["active_decision_count"], 6)
        self.assertEqual(agg["safety_blocked_count"], 2)
        self.assertEqual(agg["recovery_blocked_count"], 2)
        self.assertEqual(agg["nominal_blocked_count"], 4)
        self.assertEqual(agg["safety_changed_count"], 2)
        self.assertEqual(agg["recovery_changed_count"], 2)
        self.assertAlmostEqual(agg["safety_intervention_rate_pct"]["mean"], 100.0 / 3.0)
        self.assertAlmostEqual(agg["recovery_override_rate_pct"]["mean"], 100.0 / 3.0)
        self.assertAlmostEqual(agg["pooled_safety_intervention_rate_pct"], 100.0 / 3.0)
        self.assertAlmostEqual(agg["pooled_recovery_override_rate_pct"], 100.0 / 3.0)
        self.assertAlmostEqual(agg["pooled_nominal_action_blocked_rate_pct"], 200.0 / 3.0)

    @staticmethod
    def _minimal_ep_record(**overrides) -> dict:
        rec = {
            "episode": 1,
            "seed": 2000,
            "collision_occurred": False,
            "cyclist_collision_occurred": False,
            "min_ttc": float("inf"),
            "ttc_risk_rate": 0.0,
            "num_avs": 3,
            "av_spawn_rate": 1.0,
            "max_connector_queue": 0,
            "total_collisions": 0,
            "cyclist_collisions": 0,
            "gridlock": False,
            "av_timeout": False,
            "av_passing_rate": 1.0,
            "cyclist_passing_rate": 1.0,
            "av_mean_speed": 5.0,
            "cyclist_mean_speed": 4.0,
            "mean_av_return": 1.0,
            "mean_inference_ms": 1.0,
            "active_decision_count": 10,
            "nominal_blocked_count": 5,
            "decision_changed_count": 5,
            "admissible_changed_count": 1,
            "shield_intervention_rate": 0.5,
            "nominal_action_blocked_rate": 0.5,
            "deterministic_action_changed_rate": 0.5,
            "admissible_action_changed_rate": 0.1,
        }
        rec.update(overrides)
        return rec

    @staticmethod
    def _full_split_overrides(**overrides) -> dict:
        split = {
            "safety_blocked_count": 3,
            "recovery_blocked_count": 2,
            "safety_changed_count": 3,
            "recovery_changed_count": 1,
            "safety_intervention_rate": 0.3,
            "recovery_override_rate": 0.2,
            "safety_action_changed_rate": 0.3,
            "recovery_action_changed_rate": 0.1,
        }
        split.update(overrides)
        return split

    def test_aggregate_metrics_legacy_eval_json_returns_none_not_zero(self) -> None:
        legacy_path = (
            REPO_ROOT / "outputs" / "runs" / "south_av_cyc10_smooth9" / "ours_s0" / "eval_s2000_100ep.json"
        )
        if not legacy_path.is_file():
            self.skipTest(f"Legacy eval JSON not present: {legacy_path}")
        payload = json.loads(legacy_path.read_text(encoding="utf-8"))
        records = payload["episode_records"]
        rb_mod = _load_run_baseline_module()

        agg = rb_mod.aggregate_metrics(records)
        self.assertEqual(agg["active_decision_count"], 305419)
        self.assertEqual(agg["nominal_blocked_count"], 22012)
        for key in (
            "safety_blocked_count",
            "recovery_blocked_count",
            "safety_changed_count",
            "recovery_changed_count",
            "pooled_safety_intervention_rate_pct",
            "pooled_recovery_override_rate_pct",
        ):
            self.assertIsNone(agg[key], key)
        for key in (
            "safety_intervention_rate_pct",
            "recovery_override_rate_pct",
            "safety_action_changed_rate_pct",
            "recovery_action_changed_rate_pct",
        ):
            self.assertIsNone(agg[key]["mean"], key)
            self.assertIsNone(agg[key]["std"], key)
            self.assertEqual(agg[key]["count"], 0, key)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rb_mod._print_aggregated_summary(
                episode_records=records,
                summary=agg,
                policy_name=str(payload.get("policy", "checkpoint")),
                num_avs=int(records[0].get("num_avs", 0)),
            )
        self.assertIn("Aggregated Metrics", buf.getvalue())

    def test_aggregate_metrics_rejects_mixed_and_partial_split_schemas(self) -> None:
        rb_mod = _load_run_baseline_module()
        ep_new = self._minimal_ep_record(episode=1, seed=2000, **self._full_split_overrides())
        ep_legacy = self._minimal_ep_record(episode=2, seed=2001)
        with self.assertRaisesRegex(ValueError, "Mixed"):
            rb_mod.aggregate_metrics([ep_new, ep_legacy])

        ep_partial_none = self._minimal_ep_record(
            episode=1,
            seed=2000,
            **self._full_split_overrides(recovery_blocked_count=None),
        )
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            rb_mod.aggregate_metrics([ep_partial_none])

        ep_partial_rate = self._minimal_ep_record(
            episode=1,
            seed=2000,
            **self._full_split_overrides(recovery_override_rate=None),
        )
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            rb_mod.aggregate_metrics([ep_partial_rate])

        ep_rate_mixed_1 = self._minimal_ep_record(
            episode=1,
            seed=2000,
            safety_intervention_rate=0.3,
            recovery_override_rate=0.2,
            safety_action_changed_rate=0.3,
            recovery_action_changed_rate=0.1,
        )
        with self.assertRaisesRegex(ValueError, "Mixed"):
            rb_mod.aggregate_metrics([ep_rate_mixed_1, ep_legacy])

    def test_aggregate_metrics_rejects_inconsistent_split_counts(self) -> None:
        rb_mod = _load_run_baseline_module()
        ep_bad_blocked = self._minimal_ep_record(
            episode=3,
            seed=2002,
            nominal_blocked_count=5,
            **self._full_split_overrides(safety_blocked_count=2, recovery_blocked_count=2),
        )
        with self.assertRaisesRegex(ValueError, "Inconsistent blocked counts"):
            rb_mod.aggregate_metrics([ep_bad_blocked])

        ep_bad_changed = self._minimal_ep_record(
            episode=4,
            seed=2003,
            decision_changed_count=5,
            admissible_changed_count=0,
            **self._full_split_overrides(safety_changed_count=2, recovery_changed_count=2),
        )
        with self.assertRaisesRegex(ValueError, "Inconsistent changed counts"):
            rb_mod.aggregate_metrics([ep_bad_changed])

        ep_missing_parent = self._minimal_ep_record(
            episode=5,
            seed=2004,
            **self._full_split_overrides(),
        )
        del ep_missing_parent["nominal_blocked_count"]
        with self.assertRaisesRegex(ValueError, "Missing parent count keys"):
            rb_mod.aggregate_metrics([ep_missing_parent])

    def test_aggregate_metrics_valid_split_schema(self) -> None:
        rb_mod = _load_run_baseline_module()
        ep1 = self._minimal_ep_record(episode=1, seed=2000, **self._full_split_overrides())
        ep2 = self._minimal_ep_record(
            episode=2,
            seed=2001,
            active_decision_count=20,
            nominal_blocked_count=4,
            decision_changed_count=6,
            admissible_changed_count=2,
            safety_blocked_count=3,
            recovery_blocked_count=1,
            safety_changed_count=3,
            recovery_changed_count=1,
            safety_intervention_rate=0.15,
            recovery_override_rate=0.05,
            safety_action_changed_rate=0.15,
            recovery_action_changed_rate=0.05,
        )
        agg = rb_mod.aggregate_metrics([ep1, ep2])
        self.assertEqual(agg["active_decision_count"], 30)
        self.assertEqual(agg["nominal_blocked_count"], 9)
        self.assertEqual(agg["safety_blocked_count"], 6)
        self.assertEqual(agg["recovery_blocked_count"], 3)
        self.assertEqual(agg["safety_changed_count"], 6)
        self.assertEqual(agg["recovery_changed_count"], 2)
        self.assertAlmostEqual(agg["pooled_safety_intervention_rate_pct"], 20.0)
        self.assertAlmostEqual(agg["pooled_recovery_override_rate_pct"], 10.0)
        self.assertAlmostEqual(agg["safety_intervention_rate_pct"]["mean"], 22.5)
        self.assertAlmostEqual(agg["recovery_override_rate_pct"]["mean"], 12.5)
        self.assertAlmostEqual(agg["safety_action_changed_rate_pct"]["mean"], 22.5)
        self.assertAlmostEqual(agg["recovery_action_changed_rate_pct"]["mean"], 7.5)
        self.assertEqual(agg["safety_intervention_rate_pct"]["count"], 2)
        self.assertEqual(agg["recovery_override_rate_pct"]["count"], 2)
        self.assertEqual(agg["safety_action_changed_rate_pct"]["count"], 2)
        self.assertEqual(agg["recovery_action_changed_rate_pct"]["count"], 2)


if __name__ == "__main__":
    unittest.main()
