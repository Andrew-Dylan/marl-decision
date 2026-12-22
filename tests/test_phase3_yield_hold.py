"""Unit tests for M2 Fix 1: continuous pre-entry yield-hold state machine."""
from __future__ import annotations

import json
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.shield.m2 import YieldHoldState, update_yield_hold
from marl_decision.algos.shield.shield import PreSamplingShield
from marl_decision.envs.actuator import SpeedCommand
from marl_decision.envs.preview import Candidate, M2Config, Window, Zone, assess


def _cmd(speed: float, feasible: bool = True) -> SpeedCommand:
    return SpeedCommand(speed=float(speed), raw_speed=float(speed), hard_cap=13.89,
                        min_reachable=0.0, max_reachable=13.89,
                        residual=0.0 if feasible else 0.5)


def _dummy_policy(use_action_mask: bool = True) -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(use_action_mask=use_action_mask), m2_mode=None)


def _make_shield() -> PreSamplingShield:
    cfg = AlgoConfig(
        use_shield=True,
        use_belief=False,
        shield_motor_vehicle_gating=True,
        shield_early_smooth_yield=True,
        shield_hysteresis_steps=1,
    )
    return PreSamplingShield(
        algo_cfg=cfg,
        obs_dim=92,
        num_actions=9,
        ego_dim=11,
        max_cyclists=6,
        max_vehicles=5,
        max_speed=13.89,
    )


def _make_obs(ego_speed: float = 0.0, max_speed: float = 13.89) -> np.ndarray:
    obs = np.zeros((1, 92), dtype=np.float32)
    obs[0, 0] = float(ego_speed) / float(max_speed)
    obs[0, 4] = 1.0  # dist_to_junction far so legacy shield stays open
    obs[0, 6] = 1.0  # green
    return obs


def _m2_cfg() -> M2Config:
    return M2Config(
        mode="enforce",
        max_accel_mps2=2.5,
        max_decel_mps2=4.5,
        preview_s=5.0,
        reaction_s=0.1,
        timing_error_s=0.3,
        clearance_s=0.5,
        cyclist_start_accel_mps2=2.0,
        cyclist_brake_mps2=3.5,
        following_gap_m=1.0,
        lane_gap_m=2.0,
    )


def _build_rows_from_zone(cfg: M2Config, env_mask: np.ndarray, zone: Zone | None,
                          speeds: dict[int, tuple[float, float]]) -> tuple[Candidate | None, ...]:
    out = []
    for a in range(len(env_mask)):
        if not env_mask[a]:
            out.append(None)
            continue
        if a in (5, 6):
            out.append(assess(cfg, 0.1, (_cmd(0.0), _cmd(0.0)), zone, lateral_ok=False))
            continue
        s0, s1 = speeds[a]
        out.append(assess(cfg, 0.1, (_cmd(s0), _cmd(s1)), zone, backup_brake=3.5))
    return tuple(out)


class TestM2YieldHold(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = _m2_cfg()
        self.env_long = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        self.leg_open = np.ones(9, dtype=bool)

    def test_enter_hold_suppresses_stop_start_and_releases_when_clear(self) -> None:
        # Step 1: Approaching at 0.83 m/s, entry=0.25 m -> stop_margin_neg blocks all except yield_stop(4).
        w1 = Window(4.3, 6.9, cyclist_id="bike_6", dist_entry_m=24.0, dist_exit_m=38.0, interval_valid=True)
        z1 = Zone(0.25, 7.5, False, (w1,), site_id="401529236:req5")
        rows1 = _build_rows_from_zone(
            self.cfg, self.env_long, z1,
            {0: (0.83, 0.83), 1: (0.88, 0.96), 2: (0.90, 1.00), 3: (0.76, 0.70),
             4: (0.48, 0.13), 7: (0.86, 0.90), 8: (0.79, 0.75)},
        )
        self.assertTrue(rows1[0].blocked and rows1[0].block_reason == "stop_margin_neg")
        self.assertFalse(rows1[4].blocked)

        hm1, st1, rel1 = update_yield_hold(self.env_long, self.leg_open, rows1, None, ego_speed_mps=0.83)
        self.assertIsNotNone(st1)
        self.assertEqual(st1.zone_id, "401529236:req5")
        self.assertEqual(st1.cyclist_ids, frozenset({"bike_6"}))
        self.assertIsNone(rel1)
        # Moving above 0.15 m/s -> accel(1,2,7) and keep(0) suppressed while decel(3,4,8) stay open.
        self.assertFalse(hm1[0] or hm1[1] or hm1[2] or hm1[7])
        self.assertTrue(hm1[3] and hm1[4] and hm1[8])

        # Step 2: AV is now stopped at entry=0.18 m, bike_6 still 3.9 s away.
        # Single-step assess leaves accel(1,2,7) unblocked (stop_margin > 0), but yield-hold suppresses them!
        w2 = Window(3.9, 6.5, cyclist_id="bike_6", dist_entry_m=22.0, dist_exit_m=36.0, interval_valid=True)
        z2 = Zone(0.18, 7.4, False, (w2,), site_id="401529236:req5")
        rows2 = _build_rows_from_zone(
            self.cfg, self.env_long, z2,
            {0: (0.0, 0.0), 1: (0.015, 0.05), 2: (0.02, 0.06), 3: (0.0, 0.0),
             4: (0.0, 0.0), 7: (0.01, 0.03), 8: (0.0, 0.0)},
        )
        self.assertFalse(rows2[2].blocked)
        hm2, st2, rel2 = update_yield_hold(self.env_long, self.leg_open, rows2, st1, ego_speed_mps=0.0)
        self.assertIsNotNone(st2)
        self.assertEqual(st2.steps_held, 2)
        self.assertIsNone(rel2)
        # At standstill, accel(1,2,7) blocked while keep(0)/decel(3,4,8) remain open for smooth hold.
        self.assertFalse(hm2[1] or hm2[2] or hm2[7])
        self.assertTrue(hm2[0] and hm2[3] and hm2[4] and hm2[8])

        # Step 3: Signal switches or cyclist clears -> empty windows -> immediate release.
        z3 = Zone(0.18, 7.4, False, (), site_id="401529236:req5")
        rows3 = _build_rows_from_zone(
            self.cfg, self.env_long, z3,
            {0: (0.0, 0.0), 1: (0.015, 0.05), 2: (0.02, 0.06), 3: (0.0, 0.0),
             4: (0.0, 0.0), 7: (0.01, 0.03), 8: (0.0, 0.0)},
        )
        hm3, st3, rel3 = update_yield_hold(self.env_long, self.leg_open, rows3, st2, ego_speed_mps=0.0)
        self.assertIsNone(st3)
        self.assertEqual(rel3, "no_active_windows")
        self.assertTrue(hm3.all())

    def test_release_on_distant_cyclist_and_inside_zone_and_verified_gap(self) -> None:
        st_prev = YieldHoldState("401529236:req5", frozenset({"bike_6"}), steps_held=2)
        # Distant bike_3 (start=8.0 s) well past launch clearance -> releases without deadlock.
        w_far = Window(8.0, 10.6, cyclist_id="bike_3", dist_entry_m=45.0, dist_exit_m=59.0, interval_valid=True)
        z_far = Zone(0.2, 7.4, False, (w_far,), site_id="401529236:req5")
        rows_far = _build_rows_from_zone(
            self.cfg, self.env_long, z_far,
            {0: (0.0, 0.0), 1: (0.02, 0.05), 2: (0.03, 0.08), 3: (0.0, 0.0),
             4: (0.0, 0.0), 7: (0.01, 0.03), 8: (0.0, 0.0)},
        )
        hm, st, rel = update_yield_hold(self.env_long, self.leg_open, rows_far, st_prev, ego_speed_mps=0.0)
        self.assertIsNone(st)
        self.assertEqual(rel, "conflict_cleared")
        self.assertTrue(hm.all())

        # Already inside conflict zone -> immediately releases to independent inside-zone clearing logic.
        w_close = Window(2.0, 4.0, cyclist_id="bike_6", dist_entry_m=11.0, dist_exit_m=22.0, interval_valid=True)
        z_in = Zone(0.0, 5.0, True, (w_close,), site_id="401529236:req5")
        rows_in = _build_rows_from_zone(
            self.cfg, self.env_long, z_in,
            {0: (2.0, 2.0), 1: (2.2, 2.4), 2: (2.3, 2.6), 3: (1.8, 1.6),
             4: (1.6, 1.2), 7: (2.1, 2.2), 8: (1.9, 1.8)},
        )
        hm_in, st_in, rel_in = update_yield_hold(self.env_long, self.leg_open, rows_in, st_prev, ego_speed_mps=2.0)
        self.assertIsNone(st_in)
        self.assertEqual(rel_in, "inside_zone")
        self.assertTrue(hm_in.all())

        # Verified yield_gap on all go-actions (AV arrives cleanly after cyclist exits) -> releases.
        w_pass = Window(0.0, 0.5, cyclist_id="bike_6", dist_entry_m=0.0, dist_exit_m=2.5, interval_valid=True)
        z_gap = Zone(8.0, 15.0, False, (w_pass,), site_id="401529236:req5")
        rows_gap = _build_rows_from_zone(
            self.cfg, self.env_long, z_gap,
            {0: (2.0, 2.0), 1: (2.1, 2.2), 2: (2.2, 2.4), 3: (1.8, 1.6),
             4: (1.6, 1.2), 7: (2.05, 2.1), 8: (1.9, 1.8)},
        )
        hm_g, st_g, rel_g = update_yield_hold(self.env_long, self.leg_open, rows_gap, st_prev, ego_speed_mps=2.0)
        self.assertIsNone(st_g)
        self.assertEqual(rel_g, "verified_clear_gap")
        self.assertTrue(hm_g.all())

    def test_stopped_outside_breaks_standoff_but_stopped_inside_stays_held(self) -> None:
        st_prev = YieldHoldState("9873830133:req2", frozenset({"bike_3"}), steps_held=3)
        # Cyclist stopped outside (>= 0.5 m) while AV is stopped -> releases to prevent deadlock.
        w_out = Window(0.7, None, cyclist_id="bike_3", dist_entry_m=1.0, dist_exit_m=5.0,
                       interval_valid=False, stopped_outside=True)
        z_out = Zone(0.55, 7.5, False, (w_out,), site_id="9873830133:req2")
        rows_out = _build_rows_from_zone(
            self.cfg, self.env_long, z_out,
            {0: (0.0, 0.0), 1: (0.02, 0.05), 2: (0.03, 0.08), 3: (0.0, 0.0),
             4: (0.0, 0.0), 7: (0.01, 0.03), 8: (0.0, 0.0)},
        )
        hm, st, rel = update_yield_hold(self.env_long, self.leg_open, rows_out, st_prev, ego_speed_mps=0.0)
        self.assertIsNone(st)
        self.assertEqual(rel, "cyclist_stopped_outside")
        self.assertTrue(hm.all())

        # Cyclist stopped INSIDE the conflict zone (stopped_outside=False) -> MUST stay held!
        w_in = Window(0.0, None, cyclist_id="bike_3", dist_entry_m=0.0, dist_exit_m=3.0,
                      interval_valid=False, stopped_outside=False)
        z_in = Zone(0.55, 7.5, False, (w_in,), site_id="9873830133:req2")
        rows_in = _build_rows_from_zone(
            self.cfg, self.env_long, z_in,
            {0: (0.0, 0.0), 1: (0.02, 0.05), 2: (0.03, 0.08), 3: (0.0, 0.0),
             4: (0.0, 0.0), 7: (0.01, 0.03), 8: (0.0, 0.0)},
        )
        hm2, st2, rel2 = update_yield_hold(self.env_long, self.leg_open, rows_in, st_prev, ego_speed_mps=0.0)
        self.assertIsNotNone(st2)
        self.assertIsNone(rel2)
        self.assertFalse(hm2[1] or hm2[2] or hm2[7])

    def test_never_empties_nonempty_safe_set_and_preserves_stop_margin_safety(self) -> None:
        st_prev = YieldHoldState("401529236:req5", frozenset({"bike_6"}), steps_held=1)
        w = Window(3.5, 6.0, cyclist_id="bike_6", dist_entry_m=20.0, dist_exit_m=34.0, interval_valid=True)
        z = Zone(0.2, 7.4, False, (w,), site_id="401529236:req5")
        rows = _build_rows_from_zone(
            self.cfg, self.env_long, z,
            {0: (0.0, 0.0), 1: (0.02, 0.05), 2: (0.03, 0.08), 3: (0.0, 0.0),
             4: (0.0, 0.0), 7: (0.01, 0.03), 8: (0.0, 0.0)},
        )
        # Pathological case: only accel(1) permitted by env -> hold_mask must NOT empty safe set.
        only_accel = np.zeros(9, dtype=bool)
        only_accel[1] = True
        hm, st, _ = update_yield_hold(only_accel, self.leg_open, rows, st_prev, ego_speed_mps=0.0)
        self.assertIsNotNone(st)
        self.assertTrue((only_accel & hm).any())

    def test_parallel_env_isolation_selective_reset_and_shadow_isolation(self) -> None:
        w1 = Window(4.3, 6.9, cyclist_id="bike_6", dist_entry_m=24.0, dist_exit_m=38.0, interval_valid=True)
        z1 = Zone(0.25, 7.5, False, (w1,), site_id="401529236:req5")
        rows_trig = _build_rows_from_zone(
            self.cfg, self.env_long, z1,
            {0: (0.83, 0.83), 1: (0.88, 0.96), 2: (0.90, 1.00), 3: (0.76, 0.70),
             4: (0.48, 0.13), 7: (0.86, 0.90), 8: (0.79, 0.75)},
        )
        rows_clear = _build_rows_from_zone(
            self.cfg, self.env_long, Zone(0.25, 7.5, False, (), site_id="401529236:req5"),
            {0: (0.83, 0.83), 1: (0.88, 0.96), 2: (0.90, 1.00), 3: (0.76, 0.70),
             4: (0.48, 0.13), 7: (0.86, 0.90), 8: (0.79, 0.75)},
        )

        # Shadow mode never mutates enforce yield_hold.
        sh_shadow = _make_shield()
        sh_shadow.m2.configure("shadow", _dummy_policy(), True, m2_config=self.cfg)
        obs2 = np.concatenate([_make_obs(0.83), _make_obs(0.83)], axis=0)
        env2 = np.stack([self.env_long, self.env_long], axis=0)
        sh_shadow.evaluate_masks(
            obs2, env2, candidates=[rows_trig, rows_clear],
            active_mask=np.array([True, True]), agent_ids=["e0:av_7", "e1:av_7"],
        )
        self.assertEqual(sh_shadow.m2.yield_hold, {})
        self.assertIn("e0:av_7", sh_shadow.m2.shadow_yield_hold)
        self.assertNotIn("e1:av_7", sh_shadow.m2.shadow_yield_hold)

        # Enforce mode isolates e0:av_7 vs e1:av_7 and supports selective worker reset + JSON trace.
        sh_enf = _make_shield()
        sh_enf.m2.configure("enforce", _dummy_policy(), True, m2_config=self.cfg)
        sup, _, _ = sh_enf.evaluate_masks(
            obs2, env2, candidates=[rows_trig, rows_trig],
            active_mask=np.array([True, True]), agent_ids=["e0:av_7", "e1:av_7"],
        )
        sh_enf.m2.record(torch.zeros((2, 9)), [4, 4], stochastic=False)
        for rec in sh_enf.m2.trace():
            json.dumps(rec, allow_nan=False)
        self.assertIn("e0:av_7", sh_enf.m2.yield_hold)
        self.assertIn("e1:av_7", sh_enf.m2.yield_hold)

        # Selective reset clears only e0:av_7.
        sh_enf.reset_hysteresis(["e0:av_7"])
        self.assertNotIn("e0:av_7", sh_enf.m2.yield_hold)
        self.assertIn("e1:av_7", sh_enf.m2.yield_hold)

        # Full reset clears all.
        sh_enf.reset_hysteresis()
        self.assertEqual(sh_enf.m2.yield_hold, {})

    def test_release_priority_verified_clear_first_beats_keep_trigger_and_does_not_relock(self) -> None:
        # Codex boundary case 1: ego v=2.0 m/s, entry=1.05 m, cyclist start=4.16 s.
        # keep(0) is blocked by stop_margin_neg while all 3 accel actions (1,2,7) are clear_first.
        st_prev = YieldHoldState("401529236:req5", frozenset({"bike_6"}), steps_held=2)
        w1 = Window(4.16, 6.80, cyclist_id="bike_6", dist_entry_m=23.0, dist_exit_m=38.0, interval_valid=True)
        z1 = Zone(1.05, 8.20, False, (w1,), site_id="401529236:req5")
        rows1 = _build_rows_from_zone(
            self.cfg, self.env_long, z1,
            {0: (2.00, 2.00), 1: (2.25, 2.50), 2: (2.30, 2.60), 3: (1.80, 1.60),
             4: (1.65, 1.30), 7: (2.15, 2.30), 8: (1.90, 1.80)},
        )
        self.assertTrue(rows1[0].blocked and rows1[0].block_reason == "stop_margin_neg")
        for a in (1, 2, 7):
            self.assertEqual(rows1[a].status, "clear_first")
            self.assertFalse(rows1[a].blocked)

        # Step k (was holding): releases via verified_clear_gap; single-step preview still blocks keep(0).
        hm1, st1, rel1 = update_yield_hold(self.env_long, self.leg_open, rows1, st_prev, ego_speed_mps=2.0)
        self.assertIsNone(st1)
        self.assertEqual(rel1, "verified_clear_gap")
        self.assertTrue(hm1.all())
        m2_ok1 = np.array([c is not None and not c.blocked for c in rows1], dtype=bool)
        eff1 = self.env_long & self.leg_open & m2_ok1 & hm1
        self.assertFalse(eff1[0])
        self.assertTrue(eff1[1] and eff1[2] and eff1[7])

        # Step k+1 (normal, prev_state=None): keep(0) still stop_margin_neg while accels remain clear_first ->
        # must NOT unconditionally re-lock!
        w2 = Window(3.96, 6.60, cyclist_id="bike_6", dist_entry_m=21.9, dist_exit_m=36.9, interval_valid=True)
        z2 = Zone(0.60, 7.75, False, (w2,), site_id="401529236:req5")
        rows2 = _build_rows_from_zone(
            self.cfg, self.env_long, z2,
            {0: (2.10, 2.10), 1: (2.40, 2.70), 2: (2.50, 2.85), 3: (1.90, 1.70),
             4: (1.75, 1.40), 7: (2.30, 2.50), 8: (2.00, 1.90)},
        )
        self.assertTrue(rows2[0].blocked and rows2[0].block_reason == "stop_margin_neg")
        for a in (1, 2, 7):
            self.assertEqual(rows2[a].status, "clear_first")
            self.assertFalse(rows2[a].blocked)
        hm2, st2, rel2 = update_yield_hold(self.env_long, self.leg_open, rows2, st1, ego_speed_mps=2.1)
        self.assertIsNone(st2)
        self.assertIsNone(rel2)
        self.assertTrue(hm2.all())

    def test_release_priority_stopped_outside_beats_strong_accel_trigger_and_does_not_relock(self) -> None:
        # Codex boundary case 2: both stopped, ego entry=0.015 m, cyclist stopped_outside at 1.0 m.
        # strong_accel(2) hits entry_within_hold while accel(1) & mild_accel(7) remain safe.
        st_prev = YieldHoldState("9873830133:req2", frozenset({"bike_3"}), steps_held=3)
        w = Window(0.70, None, cyclist_id="bike_3", dist_entry_m=1.0, dist_exit_m=5.0,
                   interval_valid=False, stopped_outside=True)
        z1 = Zone(0.015, 7.015, False, (w,), site_id="9873830133:req2")
        rows1 = _build_rows_from_zone(
            self.cfg, self.env_long, z1,
            {0: (0.0, 0.0), 1: (0.03, 0.06), 2: (0.08, 0.16), 3: (0.0, 0.0),
             4: (0.0, 0.0), 7: (0.02, 0.04), 8: (0.0, 0.0)},
        )
        self.assertTrue(rows1[2].blocked and rows1[2].block_reason in ("entry_within_hold", "stop_margin_neg"))
        self.assertFalse(rows1[1].blocked)
        self.assertFalse(rows1[7].blocked)

        # Step k (was holding): releases via cyclist_stopped_outside; single-step preview still blocks strong_accel(2).
        hm1, st1, rel1 = update_yield_hold(self.env_long, self.leg_open, rows1, st_prev, ego_speed_mps=0.0)
        self.assertIsNone(st1)
        self.assertEqual(rel1, "cyclist_stopped_outside")
        self.assertTrue(hm1.all())
        m2_ok1 = np.array([c is not None and not c.blocked for c in rows1], dtype=bool)
        eff1 = self.env_long & self.leg_open & m2_ok1 & hm1
        self.assertFalse(eff1[2])
        self.assertTrue(eff1[1] and eff1[7])

        # Step k+1 (normal, prev_state=None, creeping at v=0.02 <= 0.15, entry=0.012 m):
        # strong_accel(2) still blocked by single-step preview while mild_accel(7) stays safe
        # (remaining 0.007 m - stopping_dist 0.003 m = +0.004 m), cyclist still stopped_outside -> must NOT re-lock!
        z2 = Zone(0.012, 7.012, False, (w,), site_id="9873830133:req2")
        rows2 = _build_rows_from_zone(
            self.cfg, self.env_long, z2,
            {0: (0.02, 0.02), 1: (0.03, 0.05), 2: (0.08, 0.16), 3: (0.0, 0.0),
             4: (0.0, 0.0), 7: (0.02, 0.03), 8: (0.0, 0.0)},
        )
        self.assertTrue(rows2[2].blocked and rows2[2].block_reason in ("entry_within_hold", "stop_margin_neg"))
        self.assertFalse(rows2[7].blocked)
        hm2, st2, rel2 = update_yield_hold(self.env_long, self.leg_open, rows2, st1, ego_speed_mps=0.02)
        self.assertIsNone(st2)
        self.assertIsNone(rel2)
        self.assertTrue(hm2.all())
        m2_ok2 = np.array([c is not None and not c.blocked for c in rows2], dtype=bool)
        eff2 = self.env_long & self.leg_open & m2_ok2 & hm2
        self.assertFalse(eff2[2])
        self.assertTrue(eff2[7])


if __name__ == "__main__":
    unittest.main()
