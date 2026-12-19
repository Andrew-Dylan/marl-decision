"""Unit tests for Step 1 layered shield audit and attribution (diagnostics only)."""
from __future__ import annotations

import json
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.shield.m2 import resolve_support
from marl_decision.algos.shield.shield import PreSamplingShield
from marl_decision.envs.actuator import SpeedCommand
from marl_decision.envs.preview import Candidate

OBS_DIM = 11 + (4 + 5) * 9
CYC_START = 11
VEH_START = 11 + 4 * 9
PERCEPTION_RANGE = 60.0
MAX_SPEED = 13.89
TTC_HORIZON = 5.0


def _dummy_policy() -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(use_action_mask=True), m2_mode=None)


def _cand(
    speed: float,
    *,
    status: str = "disjoint",
    margin_s: float | None = 1.0,
    stop_margin_m: float | None = 3.0,
    following_margin_m: float | None = 2.0,
    blocked: bool = False,
) -> Candidate:
    return Candidate(
        commands=(SpeedCommand(speed, speed, 14.0, 0.0, 14.0, 0.0),),
        status=status,
        margin_s=margin_s,
        stop_margin_m=stop_margin_m,
        blocked=blocked,
        following_margin_m=following_margin_m,
    )


def _make_obs(
    *,
    ego_speed: float = 6.0,
    dist_junc: float = 30.0,
    in_junc: bool = False,
    turn_l: bool = False,
    turn_r: bool = False,
    tls_dist: float = 40.0,
    tls_green: bool = True,
) -> np.ndarray:
    obs = np.zeros((1, OBS_DIM), dtype=np.float32)
    obs[0, 0] = ego_speed / MAX_SPEED
    obs[0, 4] = dist_junc / PERCEPTION_RANGE
    obs[0, 5] = 1.0 if in_junc else 0.0
    obs[0, 6] = 1.0 if turn_l else 0.0
    obs[0, 8] = 1.0 if turn_r else 0.0
    obs[0, 9] = tls_dist / PERCEPTION_RANGE
    obs[0, 10] = 1.0 if tls_green else 0.0
    return obs


def _put_cyclist(
    obs: np.ndarray,
    slot: int,
    *,
    c_long: float,
    c_lat: float,
    c_dvlong: float,
    c_dvlat: float,
    ttc_cyc: float,
    cos_dt: float = 0.0,
    sin_dt: float = 1.0,
) -> None:
    base = CYC_START + slot * 9
    obs[0, base] = 1.0
    obs[0, base + 1] = c_long / PERCEPTION_RANGE
    obs[0, base + 2] = c_lat / PERCEPTION_RANGE
    obs[0, base + 3] = c_dvlong / 15.0
    obs[0, base + 4] = c_dvlat / 15.0
    obs[0, base + 5] = ttc_cyc / TTC_HORIZON
    obs[0, base + 6] = cos_dt
    obs[0, base + 7] = sin_dt
    obs[0, base + 8] = 0.0


def _put_vehicle(
    obs: np.ndarray,
    slot: int,
    *,
    v_long: float,
    v_lat: float,
    v_dvlong: float,
    v_dvlat: float,
    ttc_v: float = 5.0,
    cos_dt: float = 1.0,
    sin_dt: float = 0.0,
    v_acc: float = 0.0,
) -> None:
    base = VEH_START + slot * 9
    obs[0, base] = 1.0
    obs[0, base + 1] = v_long / PERCEPTION_RANGE
    obs[0, base + 2] = v_lat / PERCEPTION_RANGE
    obs[0, base + 3] = v_dvlong / 15.0
    obs[0, base + 4] = v_dvlat / 15.0
    obs[0, base + 5] = ttc_v / TTC_HORIZON
    obs[0, base + 6] = cos_dt
    obs[0, base + 7] = sin_dt
    obs[0, base + 8] = v_acc / 5.0


def _make_shield(*, motor_vehicle_gating: bool = False, early_smooth_yield: bool = True,
                 hysteresis_steps: int = 1) -> PreSamplingShield:
    cfg = AlgoConfig(
        use_shield=True,
        use_belief=False,
        shield_motor_vehicle_gating=motor_vehicle_gating,
        shield_early_smooth_yield=early_smooth_yield,
        shield_hysteresis_steps=hysteresis_steps,
        shield_ttc_threshold=2.2,
        shield_hard_ttc_threshold=1.35,
    )
    return PreSamplingShield(
        cfg,
        obs_dim=OBS_DIM,
        num_actions=9,
        ego_dim=11,
        max_cyclists=4,
        max_vehicles=5,
        max_speed=MAX_SPEED,
        perception_range=PERCEPTION_RANGE,
        ttc_horizon=TTC_HORIZON,
    )


def _rows_for_env(env_mask: np.ndarray, blocked: set[int] = frozenset()) -> list[tuple]:
    speeds = [6.0, 7.0, 8.0, 4.5, 2.5, 6.0, 6.0, 6.5, 5.2]
    row = tuple(
        _cand(
            speeds[a],
            status="overlap" if a in blocked else "disjoint",
            margin_s=-0.3 if a in blocked else 1.2,
            stop_margin_m=-0.8 if a in blocked else 4.5,
            following_margin_m=-0.5 if a in blocked else 3.0,
            blocked=a in blocked,
        )
        if env_mask[0, a]
        else None
        for a in range(env_mask.shape[1])
    )
    return [row]


class TestPhase3ShieldAudit(unittest.TestCase):
    def test_all_layers_preserved_distinctly_without_overwrite(self) -> None:
        shield = _make_shield()
        shield.m2.configure("enforce", _dummy_policy(), True)

        # Cyclist close ahead triggers legacy forward_longitudinal_hard -> only yield_stop (4) left.
        obs = _make_obs(ego_speed=7.0, dist_junc=10.0, in_junc=False)
        _put_cyclist(obs, 0, c_long=6.0, c_lat=0.0, c_dvlong=-7.0, c_dvlat=0.0, ttc_cyc=0.8)
        env = np.array([[True, True, True, True, True, False, False, True, True]], dtype=bool)
        # M2 preview disagrees: allows 0, 2, 3, 4, 8 and blocks 1, 7.
        rows = _rows_for_env(env, blocked={1, 7})

        support, _, _ = shield.evaluate_masks(
            obs, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_0"]
        )
        logits = torch.tensor([[0.0, 0.0, 5.0, 0.0, 0.1, -9.0, -9.0, 0.0, 0.0]])
        shield.m2.record(logits, [4], stochastic=False)

        self.assertEqual(len(shield.m2.last), 1)
        rec = shield.m2.last[0]
        # Backwards-compatible keys remain present.
        for key in (
            "agent", "p", "q", "env", "safety", "support", "emergency",
            "recovery_blocked", "hold", "candidates", "action", "stochastic",
        ):
            self.assertIn(key, rec)

        expected_m2 = np.array([True, False, True, True, True, False, False, False, True])
        np.testing.assert_array_equal(rec["m2_preview_mask"], expected_m2)
        np.testing.assert_array_equal(rec["legacy_safety_mask"], np.array([a == 4 for a in range(9)]))
        np.testing.assert_array_equal(rec["safety"], rec["legacy_safety_mask"] & rec["m2_preview_mask"])
        np.testing.assert_array_equal(rec["support"], support[0])
        np.testing.assert_array_equal(rec["legacy_recovery_mask"], np.ones(9, dtype=bool))
        np.testing.assert_array_equal(rec["recovery_mask"], ~rec["recovery_blocked"])
        # Confirm distinct arrays (mutating one does not mutate another).
        self.assertIsNot(rec["legacy_safety_mask"], rec["safety"])
        self.assertIsNot(rec["m2_preview_mask"], rec["safety"])
        self.assertIsNot(rec["legacy_recovery_mask"], rec["recovery_mask"])

        # trace() preserves all keys and is strictly JSON-serializable.
        tr = list(shield.m2.trace())
        self.assertEqual(len(tr), 1)
        encoded = json.dumps(tr[0], allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["legacy_safety_mask"], rec["legacy_safety_mask"].tolist())
        self.assertEqual(decoded["m2_preview_mask"], rec["m2_preview_mask"].tolist())
        self.assertEqual(decoded["legacy_recovery_mask"], rec["legacy_recovery_mask"].tolist())
        self.assertEqual(decoded["recovery_mask"], rec["recovery_mask"].tolist())
        self.assertEqual(decoded["support"], rec["support"].tolist())

    def test_recovery_layer_before_and_after_support_resolution(self) -> None:
        shield = _make_shield()
        shield.m2.configure("enforce", _dummy_policy(), True)

        # Mid-block stopped ego with no foes -> legacy recovery blocks [0, 3, 4, 8].
        obs = _make_obs(ego_speed=0.4, dist_junc=35.0, in_junc=False, tls_dist=45.0, tls_green=True)
        env = np.ones((1, 9), dtype=bool)
        # Case 1: M2 blocks all preferred actions (1, 2, 7, 5, 6) -> permitted={0, 3, 4, 8},
        # preferred empty -> recovery is dropped in final support resolution!
        rows = _rows_for_env(env, blocked={1, 2, 5, 6, 7})
        support, _, _ = shield.evaluate_masks(
            obs, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_1"]
        )
        logits = torch.zeros((1, 9))
        shield.m2.record(logits, [0], stochastic=False)
        rec = shield.m2.last[0]
        # Before M2 resolution: recovery blocked {0, 3, 4, 8}.
        self.assertEqual(np.flatnonzero(~rec["legacy_recovery_mask"]).tolist(), [0, 3, 4, 8])
        # After M2 resolution: no preferred actions survived, so recovery_blocked is all False.
        self.assertEqual(np.flatnonzero(rec["recovery_blocked"]).tolist(), [])
        self.assertTrue(rec["recovery_mask"].all())
        self.assertEqual(np.flatnonzero(support[0]).tolist(), [0, 3, 4, 8])
        self.assertFalse(rec["emergency"])

        # Case 2: M2 leaves action 1 allowed -> preferred nonempty -> recovery blocks {0, 3, 4, 8}.
        rows2 = _rows_for_env(env, blocked={2, 5, 6, 7})
        support2, _, _ = shield.evaluate_masks(
            obs, env, candidates=rows2, active_mask=np.array([True]), agent_ids=["av_1"]
        )
        shield.m2.record(logits, [1], stochastic=False)
        rec2 = shield.m2.last[0]
        self.assertEqual(np.flatnonzero(~rec2["legacy_recovery_mask"]).tolist(), [0, 3, 4, 8])
        self.assertEqual(np.flatnonzero(rec2["recovery_blocked"]).tolist(), [0, 3, 4, 8])
        self.assertEqual(np.flatnonzero(~rec2["recovery_mask"]).tolist(), [0, 3, 4, 8])
        self.assertEqual(np.flatnonzero(support2[0]).tolist(), [1])

    def test_shadow_mode_never_mutates_exec_hysteresis_and_records_attribution(self) -> None:
        shield = _make_shield(hysteresis_steps=1)
        shield.m2.configure("shadow", _dummy_policy(), True)
        shield._hyst_state["av_9"] = (2, 1)

        env = np.ones((1, 9), dtype=bool)
        rows = _rows_for_env(env)
        obs_risk = _make_obs(ego_speed=7.0, dist_junc=10.0, in_junc=False)
        _put_cyclist(obs_risk, 0, c_long=6.0, c_lat=0.0, c_dvlong=-7.0, c_dvlat=0.0, ttc_cyc=0.8)

        shield.evaluate_masks(
            obs_risk, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_0"]
        )
        logits = torch.tensor([[0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        shield.m2.record(logits, [2], stochastic=False)

        self.assertEqual(shield._hyst_state, {"av_9": (2, 1)})
        self.assertEqual(shield.m2.shadow_hold["av_0"], (4, 1))
        attr = shield.m2.last[0]["attribution"]
        self.assertIsNotNone(attr)
        self.assertTrue(attr["is_shadow"])
        self.assertTrue(attr["proposed_yield_stop"])
        self.assertTrue(attr["shadow_hypothetical_forced_yield"])
        self.assertFalse(attr["executed_yield_stop"])
        self.assertFalse(attr["forced_yield_stop"])
        self.assertFalse(attr["sampled_yield_stop"])
        self.assertFalse(attr["emergency_fallback"])
        self.assertTrue(attr["support_only_yield"])
        self.assertTrue(attr["raw_blocked_yield_only"])
        self.assertTrue(attr["raw_m2_allowed_legacy_blocked"])
        self.assertEqual(shield.m2.counts["proposed_yield_stop"], 1)
        self.assertEqual(shield.m2.counts["shadow_hypothetical_forced_yield"], 1)
        self.assertEqual(shield.m2.counts["executed_yield_stop"], 0)
        self.assertEqual(shield.m2.counts["forced_yield_stop"], 0)
        self.assertIn("cyclist_risk.forward_longitudinal_hard", attr["trigger_rules"])
        self.assertEqual(attr["hysteresis"]["prev_tier"], 0)
        self.assertEqual(attr["hysteresis"]["pre_tier"], 4)
        self.assertEqual(attr["hysteresis"]["before_tier"], 4)
        self.assertEqual(attr["hysteresis"]["after_tier"], 4)

        # Next step: cyclist disappears -> shadow hysteresis holds release at tier 2.
        obs_clear = _make_obs(ego_speed=7.0, dist_junc=10.0, in_junc=False)
        shield.evaluate_masks(
            obs_clear, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_0"]
        )
        shield.m2.record(logits, [2], stochastic=False)
        self.assertEqual(shield._hyst_state, {"av_9": (2, 1)})
        self.assertEqual(shield.m2.shadow_hold["av_0"], (2, 0))
        rec2 = shield.m2.last[0]
        self.assertEqual(rec2["hyst_prev_tier"], 4)
        self.assertEqual(rec2["hyst_pre_tier"], 0)
        self.assertEqual(rec2["hyst_before_tier"], 0)
        self.assertEqual(rec2["hyst_after_tier"], 2)
        self.assertEqual(rec2["attribution"]["hysteresis"]["prev_tier"], 4)
        self.assertEqual(rec2["attribution"]["hysteresis"]["pre_tier"], 0)
        self.assertEqual(rec2["attribution"]["hysteresis"]["after_tier"], 2)
        self.assertIn("hysteresis.hysteresis_hold", rec2["attribution"]["trigger_rules"])

    def test_forced_yield_stop_attribution_captures_risk_object_and_margins(self) -> None:
        shield = _make_shield(motor_vehicle_gating=False, early_smooth_yield=True, hysteresis_steps=1)
        shield.m2.configure("enforce", _dummy_policy(), True)

        obs = _make_obs(ego_speed=8.0, dist_junc=10.0, in_junc=False)
        _put_cyclist(obs, 1, c_long=6.5, c_lat=0.1, c_dvlong=-8.0, c_dvlat=0.0, ttc_cyc=0.75)
        env = np.ones((1, 9), dtype=bool)
        rows = _rows_for_env(env)
        shield.evaluate_masks(
            obs, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_2"]
        )
        logits = torch.tensor([[0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        shield.m2.record(logits, [4], stochastic=False)

        rec = shield.m2.last[0]
        attr = rec["attribution"]
        self.assertIsNotNone(attr)
        self.assertEqual(attr["raw_action"], 2)
        self.assertEqual(attr["executed_action"], 4)
        self.assertTrue(attr["forced_yield_stop"])
        self.assertTrue(attr["support_only_yield"])
        self.assertTrue(attr["raw_m2_allowed_legacy_blocked"])
        self.assertEqual(attr["legacy_blocked_m2_allowed"], [0, 1, 2, 3, 5, 6, 7, 8])

        hard_events = [
            ev for ev in attr["trigger_events"]
            if ev["rule"] == "cyclist_risk.forward_longitudinal_hard"
        ]
        self.assertTrue(hard_events)
        ev = hard_events[0]
        self.assertEqual(ev["obj_type"], "cyclist")
        self.assertEqual(ev["slot"], "cyc_slot_1")
        self.assertEqual(ev["slot_idx"], 1)
        self.assertIsNotNone(ev["ttc_s"])
        self.assertLess(ev["ttc_s"], 1.5)
        self.assertAlmostEqual(ev["long_m"], 6.5, places=3)
        self.assertGreater(ev["dist_m"], 6.0)

        self.assertEqual(attr["raw_candidate"], {
            "stop_margin_m": 4.5,
            "following_margin_m": 3.0,
            "margin_s": 1.2,
            "status": "disjoint",
            "blocked": False,
            "leave_s": None,
            "block_reason": None,
            "blocking_windows": [],
        })
        self.assertEqual(attr["executed_candidate"]["status"], "disjoint")
        self.assertFalse(attr["executed_candidate"]["blocked"])

        # Clear scene with allowed greedy action -> attribution is None.
        obs_clear = _make_obs(ego_speed=5.0, dist_junc=40.0, in_junc=False)
        shield.reset_hysteresis()
        shield.evaluate_masks(
            obs_clear, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_2"]
        )
        shield.m2.record(logits, [2], stochastic=False)
        self.assertIsNone(shield.m2.last[0]["attribution"])
        # Pending and audit buffers are cleared each batch.
        self.assertEqual(shield.m2.pending, [])
        self.assertEqual(shield.m2.audit_rows, [])

    def test_zero_change_to_masks_and_hysteresis_with_audit_enabled(self) -> None:
        # Compare legacy _legacy_masks (no _audit_out) + resolve_support against M2 enforce with audit.
        for gating in (False, True):
            sh_ref = _make_shield(motor_vehicle_gating=gating, early_smooth_yield=True, hysteresis_steps=1)
            sh_m2 = _make_shield(motor_vehicle_gating=gating, early_smooth_yield=True, hysteresis_steps=1)
            sh_m2.m2.configure("enforce", _dummy_policy(), True)

            steps = [
                (_make_obs(ego_speed=8.0, dist_junc=8.0, turn_r=True), {"cyc": (0, 6.0, -1.5, -5.0, 0.2, 0.9)}),
                (_make_obs(ego_speed=5.0, dist_junc=2.0, in_junc=True, turn_r=True), {"veh": (0, 7.0, 0.5, -5.0, -1.0, 0.0, 1.0)}),
                (_make_obs(ego_speed=4.0, dist_junc=5.0, in_junc=False), {}),
                (_make_obs(ego_speed=0.5, dist_junc=35.0, in_junc=False), {}),
            ]
            env = np.ones((1, 9), dtype=bool)
            for idx, (obs, foe) in enumerate(steps):
                if "cyc" in foe:
                    s, lo, la, dlo, dla, ttc = foe["cyc"]
                    _put_cyclist(obs, s, c_long=lo, c_lat=la, c_dvlong=dlo, c_dvlat=dla, ttc_cyc=ttc)
                if "veh" in foe:
                    s, lo, la, dlo, dla, cdt, sdt = foe["veh"]
                    _put_vehicle(obs, s, v_long=lo, v_lat=la, v_dvlong=dlo, v_dvlat=dla, cos_dt=cdt, sin_dt=sdt)
                rows = _rows_for_env(env, blocked={2} if idx == 1 else set())

                _, vis_ref, bel_ref = sh_ref._legacy_masks(
                    obs, env, active_mask=np.array([True]), agent_ids=["av_0"]
                )
                sup_ref, saf_ref, blk_ref, em_ref = resolve_support(
                    env[0], sh_ref.last_safety_mask[0].copy(), sh_ref.last_recovery_mask[0], rows[0]
                )

                sup_m2, vis_m2, bel_m2 = sh_m2.evaluate_masks(
                    obs, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_0"]
                )
                sh_m2.m2.record(torch.zeros((1, 9)), [int(np.flatnonzero(sup_m2[0])[0])], stochastic=False)
                rec = sh_m2.m2.last[0]

                np.testing.assert_array_equal(vis_m2, vis_ref)
                np.testing.assert_array_equal(bel_m2, bel_ref)
                np.testing.assert_array_equal(sup_m2[0], sup_ref)
                np.testing.assert_array_equal(rec["safety"], saf_ref)
                np.testing.assert_array_equal(rec["recovery_blocked"], blk_ref)
                self.assertEqual(rec["emergency"], em_ref)
                self.assertEqual(sh_m2._hyst_state, sh_ref._hyst_state)

    def test_shadow_vs_enforce_stochastic_and_off_truth_table(self) -> None:
        env = np.ones((1, 9), dtype=bool)
        obs_hard = _make_obs(ego_speed=7.0, dist_junc=10.0, in_junc=False)
        _put_cyclist(obs_hard, 0, c_long=6.0, c_lat=0.0, c_dvlong=-7.0, c_dvlat=0.0, ttc_cyc=0.8)
        obs_clear = _make_obs(ego_speed=5.0, dist_junc=40.0, in_junc=False)
        rows = _rows_for_env(env)
        logits_raw2 = torch.tensor([[0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        logits_raw2_y4 = torch.tensor([[0.0, 0.0, 8.0, 0.0, 7.0, 0.0, 0.0, 0.0, 0.0]])

        # 1. enforce deterministic forced yield (support_only_yield)
        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True)
        sh.evaluate_masks(obs_hard, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_0"])
        sh.m2.record(logits_raw2, [4], stochastic=False)
        r = sh.m2.last[0]
        self.assertFalse(r["is_shadow"])
        self.assertTrue(r["forced_yield_stop"])
        self.assertTrue(r["executed_yield_stop"])
        self.assertTrue(r["proposed_yield_stop"])
        self.assertTrue(r["support_only_yield"])
        self.assertFalse(r["sampled_yield_stop"])
        self.assertFalse(r["shadow_hypothetical_forced_yield"])

        # 2. enforce deterministic forced yield from multi-action support [3, 4]
        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True)
        rows_34 = _rows_for_env(env, blocked={0, 1, 2, 5, 6, 7, 8})
        sh.evaluate_masks(obs_clear, env, candidates=rows_34, active_mask=np.array([True]), agent_ids=["av_0"])
        sh.m2.record(logits_raw2_y4, [4], stochastic=False)
        r = sh.m2.last[0]
        self.assertTrue(r["forced_yield_stop"])
        self.assertFalse(r["support_only_yield"])
        self.assertTrue(r["raw_blocked_by_support"])
        self.assertFalse(r["sampled_yield_stop"])

        # 3. enforce stochastic random yield sampling when raw IS allowed
        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True)
        sh.evaluate_masks(obs_clear, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_0"])
        sh.m2.record(logits_raw2, [4], stochastic=True)
        r = sh.m2.last[0]
        self.assertTrue(r["sampled_yield_stop"])
        self.assertFalse(r["forced_yield_stop"])
        self.assertTrue(r["executed_yield_stop"])
        self.assertFalse(r["proposed_yield_stop"])
        self.assertIsNotNone(r["attribution"])
        self.assertTrue(r["attribution"]["sampled_yield_stop"])

        # 4. enforce stochastic with support_only_yield -> forced_yield_stop=True
        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True)
        sh.evaluate_masks(obs_hard, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_0"])
        sh.m2.record(logits_raw2, [4], stochastic=True)
        r = sh.m2.last[0]
        self.assertTrue(r["forced_yield_stop"])
        self.assertFalse(r["sampled_yield_stop"])
        self.assertTrue(r["support_only_yield"])

        # 5. enforce stochastic blocked raw, multi-action support [3, 4] -> sampled (not forced)
        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True)
        sh.evaluate_masks(obs_clear, env, candidates=rows_34, active_mask=np.array([True]), agent_ids=["av_0"])
        sh.m2.record(logits_raw2, [4], stochastic=True)
        r = sh.m2.last[0]
        self.assertFalse(r["forced_yield_stop"])
        self.assertFalse(r["executed_forced_yield_stop"])
        self.assertTrue(r["sampled_yield_stop"])
        self.assertTrue(r["raw_blocked_by_support"])
        self.assertTrue(r["executed_yield_stop"])
        self.assertEqual(r["yield_bucket"], "yield_sampled_stochastic")

        # 6. enforce emergency fallback -> emergency_executed_yield_stop (NOT double-counted in forced)
        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True)
        rows_all_blk = _rows_for_env(env, blocked=set(range(9)))
        sh.evaluate_masks(obs_clear, env, candidates=rows_all_blk, active_mask=np.array([True]), agent_ids=["av_0"])
        sh.m2.record(logits_raw2, [4], stochastic=False)
        r = sh.m2.last[0]
        self.assertTrue(r["emergency_fallback"])
        self.assertTrue(r["emergency_executed_yield_stop"])
        self.assertFalse(r["forced_yield_stop"])
        self.assertTrue(r["support_only_yield"])
        self.assertEqual(r["yield_bucket"], "emergency_fallback")
        self.assertEqual(sh.m2.counts["emergency_fallback"], 1)
        self.assertEqual(sh.m2.counts["emergency_executed_yield_stop"], 1)

        # 7. shadow stochastic sampling 4 when raw=2 blocked -> STILL forced_yield_stop=False!
        sh = _make_shield()
        sh.m2.configure("shadow", _dummy_policy(), True)
        sh.evaluate_masks(obs_hard, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_0"])
        sh.m2.record(logits_raw2, [4], stochastic=True)
        r = sh.m2.last[0]
        self.assertTrue(r["is_shadow"])
        self.assertTrue(r["executed_yield_stop"])
        self.assertTrue(r["proposed_yield_stop"])
        self.assertTrue(r["shadow_proposed_yield_stop"])
        self.assertTrue(r["shadow_hypothetical_forced_yield"])
        self.assertFalse(r["forced_yield_stop"])
        self.assertFalse(r["executed_forced_yield_stop"])
        self.assertTrue(r["sampled_yield_stop"])
        self.assertEqual(r["yield_bucket"], "yield_sampled_stochastic")
        self.assertEqual(sh.m2.counts["forced_yield_stop"], 0)
        self.assertEqual(sh.m2.counts["executed_forced_yield_stop"], 0)
        self.assertEqual(sh.m2.counts["executed_yield_stop"], 1)
        self.assertEqual(sh.m2.counts["sampled_yield_stop"], 1)

        # 8. off mode -> empty last, zero yield intervention counts
        sh = _make_shield()
        sh.m2.configure("off", _dummy_policy(), True)
        sh.evaluate_masks(obs_hard, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_0"])
        sh.m2.record(logits_raw2, [2], stochastic=False)
        self.assertEqual(sh.m2.last, [])
        self.assertEqual(sh.m2.counts["forced_yield_stop"], 0)
        self.assertEqual(sh.m2.counts["executed_yield_stop"], 0)

    def test_yield_bucket_exclusivity_and_conservation_law(self) -> None:
        env = np.ones((1, 9), dtype=bool)
        obs_hard = _make_obs(ego_speed=7.0, dist_junc=10.0, in_junc=False)
        _put_cyclist(obs_hard, 0, c_long=6.0, c_lat=0.0, c_dvlong=-7.0, c_dvlat=0.0, ttc_cyc=0.8)
        obs_clear = _make_obs(ego_speed=5.0, dist_junc=40.0, in_junc=False)
        rows_open = _rows_for_env(env)
        rows_m2_only = _rows_for_env(env, blocked={0, 1, 2, 3, 5, 6, 7, 8})
        rows_all_blk = _rows_for_env(env, blocked=set(range(9)))
        logits_raw2 = torch.tensor([[0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        logits_raw4 = torch.tensor([[0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0]])

        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True)
        cases = [
            (obs_clear, rows_open, logits_raw2, 2, False, "non_yield_action"),
            (obs_clear, rows_open, logits_raw4, 4, False, "yield_voluntary"),
            (obs_hard, rows_open, logits_raw2, 4, False, "yield_forced_by_legacy_only"),
            (obs_clear, rows_m2_only, logits_raw2, 4, False, "yield_forced_by_m2_only"),
            (obs_hard, rows_m2_only, logits_raw2, 4, False, "yield_forced_by_both"),
            (obs_clear, rows_all_blk, logits_raw2, 4, False, "emergency_fallback"),
            (obs_clear, rows_open, logits_raw2, 4, True, "yield_sampled_stochastic"),
        ]
        seen = []
        for obs_c, rows_c, logits_c, act_c, stoch_c, expected_bucket in cases:
            sh.reset_hysteresis()
            sh.evaluate_masks(obs_c, env, candidates=rows_c, active_mask=np.array([True]), agent_ids=["av_0"])
            sh.m2.record(logits_c, [act_c], stochastic=stoch_c)
            rec = sh.m2.last[0]
            seen.append(rec["yield_bucket"])
            self.assertEqual(rec["yield_bucket"], expected_bucket)
            self.assertEqual(
                int(rec["executed_yield_stop"]),
                int(rec["voluntary_yield_stop"])
                + int(rec["forced_yield_stop"])
                + int(rec["sampled_yield_stop"])
                + int(rec["emergency_executed_yield_stop"]),
            )
        self.assertEqual(len(seen), 7)
        self.assertEqual(len(set(seen)), 7)
        c = sh.m2.counts
        self.assertEqual(
            c["executed_yield_stop"],
            c["voluntary_yield_stop"]
            + c["forced_yield_stop"]
            + c["sampled_yield_stop"]
            + c["emergency_executed_yield_stop"],
        )
        self.assertEqual(c["executed_yield_stop"], 6)
        self.assertEqual(c["forced_yield_stop"], 3)
        self.assertEqual(c["voluntary_yield_stop"], 1)
        self.assertEqual(c["sampled_yield_stop"], 1)
        self.assertEqual(c["emergency_executed_yield_stop"], 1)

    def test_prev_tier_distinct_from_pre_tier_and_after_tier(self) -> None:
        sh = _make_shield(hysteresis_steps=1)
        sh.m2.configure("enforce", _dummy_policy(), True)
        env = np.ones((1, 9), dtype=bool)
        rows = _rows_for_env(env)
        logits = torch.tensor([[0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

        # Step 1: tier 0 -> tier 3 (mod blocks keep/accel/mild_decel, leaves decel=3 and yield=4).
        obs_mod = _make_obs(ego_speed=5.0, dist_junc=10.0, in_junc=False)
        _put_cyclist(obs_mod, 0, c_long=12.0, c_lat=0.0, c_dvlong=-5.0, c_dvlat=0.0, ttc_cyc=2.1)
        sup1, _, _ = sh.evaluate_masks(obs_mod, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_7"])
        sh.m2.record(logits, [int(np.flatnonzero(sup1[0])[0])], stochastic=False)
        r1 = sh.m2.last[0]
        self.assertEqual(r1["hyst_prev_tier"], 0)
        self.assertEqual(r1["hyst_pre_tier"], 3)
        self.assertEqual(r1["hyst_after_tier"], 3)

        # Step 2: tier 3 -> tier 4 (prev_tier MUST be 3 while pre_tier and after_tier are 4!).
        obs_hard = _make_obs(ego_speed=7.0, dist_junc=10.0, in_junc=False)
        _put_cyclist(obs_hard, 0, c_long=6.0, c_lat=0.0, c_dvlong=-7.0, c_dvlat=0.0, ttc_cyc=0.8)
        sh.evaluate_masks(obs_hard, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_7"])
        sh.m2.record(logits, [4], stochastic=False)
        r2 = sh.m2.last[0]
        self.assertEqual(r2["hyst_prev_tier"], 3)
        self.assertEqual(r2["hyst_pre_tier"], 4)
        self.assertEqual(r2["hyst_after_tier"], 4)
        self.assertEqual(r2["attribution"]["hysteresis"]["prev_tier"], 3)
        self.assertEqual(r2["attribution"]["hysteresis"]["pre_tier"], 4)
        self.assertEqual(r2["attribution"]["hysteresis"]["after_tier"], 4)

        # Step 3: clear obs -> prev_tier=4, pre_tier=0, after_tier=2 (held).
        obs_clear = _make_obs(ego_speed=7.0, dist_junc=10.0, in_junc=False)
        sup3, _, _ = sh.evaluate_masks(obs_clear, env, candidates=rows, active_mask=np.array([True]), agent_ids=["av_7"])
        sh.m2.record(logits, [int(np.flatnonzero(sup3[0])[0])], stochastic=False)
        r3 = sh.m2.last[0]
        self.assertEqual(r3["hyst_prev_tier"], 4)
        self.assertEqual(r3["hyst_pre_tier"], 0)
        self.assertEqual(r3["hyst_after_tier"], 2)

    def test_round4_inside_status_split_and_blocking_windows_trace(self) -> None:
        env = np.ones((1, 9), dtype=bool)
        obs_clear = _make_obs(ego_speed=5.0, dist_junc=40.0, in_junc=False)
        logits_raw2 = torch.tensor([[0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        speeds = [5.0, 6.0, 7.0, 3.5, 1.5, 5.0, 5.0, 5.5, 4.2]
        win = {
            "cyclist_id": "bike_6",
            "start_s": 1.2,
            "end_s": None,
            "dist_entry_m": 6.0,
            "dist_exit_m": None,
            "interval_valid": True,
            "leave_s": 5.1,
            "clearance_s": 0.5,
            "reason": "inside_unknown_exit",
        }
        # 1. inside_unknown_exit triggers emergency clearing, respecting following_margin_m >= 0.0.
        rows_unk = tuple(
            Candidate(
                commands=(SpeedCommand(speeds[a], speeds[a], 14.0, 0.0, 14.0, 0.0),),
                status="inside_unknown_exit",
                margin_s=None,
                stop_margin_m=None,
                blocked=True,
                following_margin_m=-0.5 if a == 2 else 0.5,
                leave_s=5.1,
                block_reason="inside_unknown_exit",
                blocking_windows=(win,),
            )
            for a in range(9)
        )
        out, safe, _, emergency = resolve_support(env[0], env[0].copy(), env[0].copy(), rows_unk)
        self.assertTrue(emergency)
        self.assertFalse(safe.any())
        # Fastest allowed non-lane-change action with following_margin_m >= 0.0 is action 1 (6.0 m/s).
        self.assertEqual(np.flatnonzero(out).tolist(), [1])

        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True)
        sup, _, _ = sh.evaluate_masks(obs_clear, env, candidates=[rows_unk], active_mask=np.array([True]), agent_ids=["av_3"])
        sh.m2.record(logits_raw2, [int(np.flatnonzero(sup[0])[0])], stochastic=False)
        rec = sh.m2.last[0]
        self.assertTrue(rec["emergency_fallback"])
        ed = rec["attribution"]["emergency_detail"]
        self.assertEqual(len(ed), 9)
        self.assertEqual(ed[2]["blocking_windows"][0]["cyclist_id"], "bike_6")
        self.assertEqual(ed[2]["blocking_windows"][0]["reason"], "inside_unknown_exit")
        self.assertAlmostEqual(ed[2]["leave_s"], 5.1, places=6)
        tr = list(sh.m2.trace())
        encoded = json.dumps(tr[0], allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["attribution"]["emergency_detail"][2]["blocking_windows"][0]["cyclist_id"], "bike_6")
        self.assertEqual(decoded["candidates"][2]["blocking_windows"][0]["start_s"], 1.2)

        # 2. inside_beyond_preview (blocked=False) stays in normal safe set with emergency=False.
        win_bp = dict(win, start_s=9.536, end_s=11.0, leave_s=5.093, reason="inside_clear_beyond_preview")
        rows_bp = tuple(
            Candidate(
                commands=(SpeedCommand(speeds[a], speeds[a], 14.0, 0.0, 14.0, 0.0),),
                status="inside_beyond_preview",
                margin_s=3.943,
                stop_margin_m=None,
                blocked=False,
                following_margin_m=None,
                leave_s=5.093,
                block_reason=None,
                blocking_windows=(win_bp,),
            )
            for a in range(9)
        )
        sup_bp, _, _ = sh.evaluate_masks(obs_clear, env, candidates=[rows_bp], active_mask=np.array([True]), agent_ids=["av_3"])
        sh.m2.record(logits_raw2, [2], stochastic=False)
        rec_bp = sh.m2.last[0]
        self.assertFalse(rec_bp["emergency"])
        self.assertFalse(rec_bp["emergency_fallback"])
        self.assertTrue(sup_bp[0, 2])
        self.assertEqual(rec_bp["candidates"][2].status, "inside_beyond_preview")
        json.dumps(list(sh.m2.trace())[0], allow_nan=False)

        # 3. Non-finite leave_s is sanitized cleanly to None for strict JSON (allow_nan=False).
        rows_inf = tuple(
            Candidate(
                commands=(SpeedCommand(0.0, 0.0, 14.0, 0.0, 14.0, 0.0),),
                status="inside_unknown_exit",
                margin_s=None,
                stop_margin_m=None,
                blocked=True,
                following_margin_m=0.0,
                leave_s=float("inf"),
                block_reason="inside_unknown_exit",
                blocking_windows=(dict(win, leave_s=float("inf")),),
            )
            for _ in range(9)
        )
        sh.evaluate_masks(obs_clear, env, candidates=[rows_inf], active_mask=np.array([True]), agent_ids=["av_3"])
        sh.m2.record(logits_raw2, [0], stochastic=False)
        attr_inf = sh.m2.last[0]["attribution"]
        self.assertIsNone(attr_inf["raw_candidate"]["leave_s"])
        self.assertIsNone(attr_inf["emergency_detail"][2]["blocking_windows"][0]["leave_s"])
        json.dumps(attr_inf, allow_nan=False)


    def test_complete_project_lateral_block_preserves_longitudinal_ranking(self):
        # Exact 2001 av_2 step=108 distribution: blocking lane_left(5)/lane_right(6)
        # must NOT dump mass onto keep(0) and flip greedy strong_accel(2) -> keep(0).
        from marl_decision.algos.shield.projection import complete_project_logits

        p = torch.tensor([[0.080, 0.093, 0.324, 0.050, 0.0, 0.266, 0.0, 0.071, 0.115]])
        logits = p.clamp_min(1e-12).log()
        feas = torch.tensor([[True, True, True, True, True, False, False, True, True]])
        q = complete_project_logits(logits, feas).softmax(-1)
        self.assertEqual(int(q.argmax()), 2)
        self.assertAlmostEqual(float(q.sum()), 1.0, places=6)
        self.assertTrue((q[0, [5, 6]] == 0).all())
        self.assertTrue((q[feas] + 1e-6 >= p[feas]).all())
        # Proportional ratio strong_accel / keep must stay preserved.
        self.assertAlmostEqual(float(q[0, 2] / q[0, 0]), float(p[0, 2] / p[0, 0]), places=5)
        # All mass on blocked lane_left with only lane_right feasible stays inside support.
        feas_lr = torch.tensor([[False, False, False, False, False, False, True, False, False]])
        q_lr = complete_project_logits(torch.tensor([[-1e9] * 5 + [0.0] + [-1e9] * 3]), feas_lr).softmax(-1)
        self.assertAlmostEqual(float(q_lr[0, 6]), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
