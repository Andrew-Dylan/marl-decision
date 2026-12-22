"""Unit tests for M2 Fix 2: actuator-consistent proactive comfort-braking warning."""
from __future__ import annotations

import json
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.shield.m2 import YieldHoldState, compute_comfort_warning
from marl_decision.algos.shield.shield import PreSamplingShield
from marl_decision.envs.actuator import Actuator, SpeedCommand
from marl_decision.envs.observation import VehicleState
from marl_decision.envs.preview import ACTIONS, Candidate, M2Config, Window, Zone, assess, preview_commands


def _cmd(speed: float, feasible: bool = True) -> SpeedCommand:
    return SpeedCommand(speed=float(speed), raw_speed=float(speed), hard_cap=13.89,
                        min_reachable=0.0, max_reachable=13.89,
                        residual=0.0 if feasible else 0.5)


def _dummy_policy() -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(use_action_mask=True), m2_mode=None)


def _make_shield() -> PreSamplingShield:
    cfg = AlgoConfig(
        use_shield=True,
        use_belief=False,
        shield_motor_vehicle_gating=True,
        shield_early_smooth_yield=True,
        shield_hysteresis_steps=1,
    )
    return PreSamplingShield(
        algo_cfg=cfg, obs_dim=92, num_actions=9, ego_dim=11,
        max_cyclists=6, max_vehicles=5, max_speed=13.89,
    )


def _make_obs(ego_speed: float = 0.0, max_speed: float = 13.89) -> np.ndarray:
    obs = np.zeros((1, 92), dtype=np.float32)
    obs[0, 0] = float(ego_speed) / float(max_speed)
    obs[0, 4] = 1.0
    obs[0, 6] = 1.0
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


def _make_actuator() -> Actuator:
    return Actuator(
        dt=0.1,
        mild_accel_delta=0.65,
        accel_delta=1.5,
        strong_accel_delta=2.3,
        mild_decel_delta=-0.65,
        decel_delta=-1.4,
        yield_decel=-3.5,
        smooth_accel_alpha=0.35,
        smooth_yield_alpha=1.0,
        max_jerk_mps3=1.3,
        brake_release_jerk_mps3=1.75,
        smooth_red_light=True,
        enforce_red_light_stop=True,
        bounds=(2.5, 4.5),
    )


def _free_veh(speed: float) -> VehicleState:
    return VehicleState(
        veh_id="av_0", vclass="passenger", x=0.0, y=0.0, speed=float(speed),
        accel=0.0, angle_deg=0.0, lane_id="e0_0", road_id="e0", lane_index=0,
        lane_pos=0.0, lane_length=100.0, dist_to_junction=100.0,
        is_in_junction=False, tls_state="G", tls_dist=100.0, tls_is_green_or_none=True,
    )


def _rows_with_comfort(cfg: M2Config, actuator: Actuator, env_mask: np.ndarray,
                       zone: Zone | None, v0: float,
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
        out.append(assess(
            cfg, 0.1, (_cmd(s0), _cmd(s1)), zone,
            backup_brake=3.5,
            comfort_stop_fn=actuator.comfort_stopping_distance,
            initial_speed=v0,
        ))
    return tuple(out)


class TestM2ComfortWarning(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = _m2_cfg()
        self.actuator = _make_actuator()
        self.env_long = np.array([True, True, True, True, True, False, False, True, True], dtype=bool)
        self.leg_open = np.ones(9, dtype=bool)

    def test_comfort_stopping_distance_matches_free_road_actuator_rollout(self) -> None:
        for v0 in (0.0, 0.85, 2.9, 5.5, 10.0):
            for prev_a in (None, 1.5, 0.0, -0.7, -1.4):
                analytic = self.actuator.comfort_stopping_distance(v0, prev_a, reaction_s=0.1, action="decel")
                # Simulate exact free-road Actuator.step rollout after 1 coast substep (reaction_s=0.1)
                v = float(v0)
                dist = v * 0.1 if v > 1e-9 else 0.0
                pa = prev_a
                for _ in range(400):
                    if v <= 1e-9:
                        break
                    cmd = self.actuator.step(_free_veh(v), "decel", pa, 1e9, None)
                    pa = (cmd.speed - v) / 0.1
                    v = cmd.speed
                    dist += v * 0.1
                self.assertAlmostEqual(analytic, dist, places=9, msg=f"mismatch at v0={v0}, prev_a={prev_a}")

    def test_tiered_comfort_warning_guides_mild_decel_then_decel_never_yield_stop(self) -> None:
        w = Window(4.5, 7.1, cyclist_id="bike_6", dist_entry_m=25.0, dist_exit_m=39.0, interval_valid=True)
        # Tier 1: keep(0) breaches comfort margin while mild_decel(8) stays >= 0.
        z1 = Zone(0.60, 7.8, False, (w,), site_id="401529236:req5")
        rows1 = _rows_with_comfort(
            self.cfg, self.actuator, self.env_long, z1, v0=0.96,
            speeds={0: (0.96, 0.96), 1: (1.00, 1.05), 2: (1.02, 1.10), 3: (0.86, 0.76),
                    4: (0.61, 0.26), 7: (0.98, 1.01), 8: (0.90, 0.84)},
        )
        self.assertFalse(rows1[0].blocked)  # hard stop_margin still positive
        self.assertLess(rows1[0].comfort_stop_margin_m, 0.0)
        self.assertGreaterEqual(rows1[8].comfort_stop_margin_m, 0.0)
        cw1, act1, all_go1, cycs1 = compute_comfort_warning(self.env_long, self.leg_open, rows1, ego_speed_mps=0.96)
        self.assertTrue(act1 and all_go1)
        self.assertEqual(cycs1, frozenset({"bike_6"}))
        self.assertFalse(cw1[0] or cw1[1] or cw1[2] or cw1[7])
        self.assertTrue(cw1[8] and cw1[3] and cw1[4])

        # Tier 2: mild_decel(8) ALSO breaches comfort margin while decel(3) stays hard-safe -> guides to decel(3).
        z2 = Zone(0.40, 7.6, False, (w,), site_id="401529236:req5")
        rows2 = _rows_with_comfort(
            self.cfg, self.actuator, self.env_long, z2, v0=0.86,
            speeds={0: (0.86, 0.86), 1: (0.90, 0.96), 2: (0.92, 1.00), 3: (0.76, 0.64),
                    4: (0.51, 0.16), 7: (0.88, 0.91), 8: (0.82, 0.78)},
        )
        self.assertFalse(rows2[0].blocked)
        self.assertLess(rows2[8].comfort_stop_margin_m, 0.0)
        cw2, act2, all_go2, _ = compute_comfort_warning(self.env_long, self.leg_open, rows2, ego_speed_mps=0.86)
        self.assertTrue(act2 and all_go2)
        self.assertFalse(cw2[0] or cw2[1] or cw2[2] or cw2[7] or cw2[8])
        self.assertTrue(cw2[3] and cw2[4])

    def test_never_escalates_soft_warning_into_yield_stop_when_no_soft_decel_permitted(self) -> None:
        w = Window(4.5, 7.1, cyclist_id="bike_6", dist_entry_m=25.0, dist_exit_m=39.0, interval_valid=True)
        z = Zone(0.40, 7.6, False, (w,), site_id="401529236:req5")
        rows = _rows_with_comfort(
            self.cfg, self.actuator, self.env_long, z, v0=0.86,
            speeds={0: (0.86, 0.86), 1: (0.90, 0.96), 2: (0.92, 1.00), 3: (0.76, 0.64),
                    4: (0.51, 0.16), 7: (0.88, 0.91), 8: (0.82, 0.78)},
        )
        # Only keep(0) and yield_stop(4) permitted (no decel/mild_decel) -> soft warning must NOT force yield_stop(4).
        only_keep_yield = np.array([True, False, False, False, True, False, False, False, False], dtype=bool)
        cw, active, all_go, _ = compute_comfort_warning(self.env_long, only_keep_yield, rows, ego_speed_mps=0.86)
        self.assertFalse(active)
        self.assertFalse(all_go)
        self.assertTrue(cw.all())

    def test_respects_clear_first_and_stopped_outside_bypasses(self) -> None:
        # Codex Case 1: keep(0) blocked, accels clear_first -> comfort warning stays inactive.
        w1 = Window(4.16, 6.80, cyclist_id="bike_6", dist_entry_m=23.0, dist_exit_m=38.0, interval_valid=True)
        z1 = Zone(1.05, 8.20, False, (w1,), site_id="401529236:req5")
        rows1 = _rows_with_comfort(
            self.cfg, self.actuator, self.env_long, z1, v0=2.0,
            speeds={0: (2.00, 2.00), 1: (2.25, 2.50), 2: (2.30, 2.60), 3: (1.80, 1.60),
                    4: (1.65, 1.30), 7: (2.15, 2.30), 8: (1.90, 1.80)},
        )
        cw1, act1, _, _ = compute_comfort_warning(self.env_long, self.leg_open, rows1, ego_speed_mps=2.0)
        self.assertFalse(act1)
        self.assertTrue(cw1.all())

        # Codex Case 2: stopped_outside at v0=0 -> comfort warning stays inactive.
        w2 = Window(0.70, None, cyclist_id="bike_3", dist_entry_m=1.0, dist_exit_m=5.0,
                    interval_valid=False, stopped_outside=True)
        z2 = Zone(0.015, 7.015, False, (w2,), site_id="9873830133:req2")
        rows2 = _rows_with_comfort(
            self.cfg, self.actuator, self.env_long, z2, v0=0.0,
            speeds={0: (0.0, 0.0), 1: (0.03, 0.06), 2: (0.08, 0.16), 3: (0.0, 0.0),
                    4: (0.0, 0.0), 7: (0.02, 0.04), 8: (0.0, 0.0)},
        )
        cw2, act2, _, _ = compute_comfort_warning(self.env_long, self.leg_open, rows2, ego_speed_mps=0.0)
        self.assertFalse(act2)
        self.assertTrue(cw2.all())

    def test_comfort_warning_hands_off_to_yield_hold_and_isolates_shadow(self) -> None:
        w = Window(4.5, 7.1, cyclist_id="bike_6", dist_entry_m=25.0, dist_exit_m=39.0, interval_valid=True)
        z1 = Zone(0.60, 7.8, False, (w,), site_id="401529236:req5")
        rows1 = _rows_with_comfort(
            self.cfg, self.actuator, self.env_long, z1, v0=0.96,
            speeds={0: (0.96, 0.96), 1: (1.00, 1.05), 2: (1.02, 1.10), 3: (0.86, 0.76),
                    4: (0.61, 0.26), 7: (0.98, 1.01), 8: (0.90, 0.84)},
        )
        # Shadow mode does not mutate enforce yield_hold.
        sh_shd = _make_shield()
        sh_shd.m2.configure("shadow", _dummy_policy(), True, m2_config=self.cfg)
        sh_shd.evaluate_masks(
            _make_obs(0.96), self.env_long[None, :], candidates=[rows1],
            active_mask=np.array([True]), agent_ids=["av_7"],
        )
        self.assertEqual(sh_shd.m2.yield_hold, {})
        self.assertIn("av_7", sh_shd.m2.shadow_yield_hold)

        # Enforce mode enters YieldHoldState on comfort warning, holds after stopping, and releases when clear.
        sh_enf = _make_shield()
        sh_enf.m2.configure("enforce", _dummy_policy(), True, m2_config=self.cfg)
        sup1, _, _ = sh_enf.evaluate_masks(
            _make_obs(0.96), self.env_long[None, :], candidates=[rows1],
            active_mask=np.array([True]), agent_ids=["av_7"],
        )
        sh_enf.m2.record(torch.tensor([[0.0, 0.0, 5.0, 0.0, 0.0, -9.0, -9.0, 0.0, 0.0]]), [8], stochastic=False)
        self.assertFalse(sup1[0, 0] or sup1[0, 1] or sup1[0, 2] or sup1[0, 7])
        self.assertTrue(sup1[0, 8] and sup1[0, 3] and sup1[0, 4])
        self.assertIn("av_7", sh_enf.m2.yield_hold)
        for rec in sh_enf.m2.trace():
            json.dumps(rec, allow_nan=False)

        # Next step: AV reached v=0.00 before hard stop_margin_neg ever tripped -> YieldHoldState still holds!
        z2 = Zone(0.10, 7.3, False, (Window(3.8, 6.4, cyclist_id="bike_6", dist_entry_m=21.0, dist_exit_m=35.0, interval_valid=True),), site_id="401529236:req5")
        rows2 = _rows_with_comfort(
            self.cfg, self.actuator, self.env_long, z2, v0=0.0,
            speeds={0: (0.0, 0.0), 1: (0.02, 0.05), 2: (0.03, 0.06), 3: (0.0, 0.0),
                    4: (0.0, 0.0), 7: (0.01, 0.03), 8: (0.0, 0.0)},
        )
        sup2, _, _ = sh_enf.evaluate_masks(
            _make_obs(0.0), self.env_long[None, :], candidates=[rows2],
            active_mask=np.array([True]), agent_ids=["av_7"],
        )
        self.assertFalse(sup2[0, 1] or sup2[0, 2] or sup2[0, 7])
        self.assertTrue(sup2[0, 0] and sup2[0, 3] and sup2[0, 4] and sup2[0, 8])

        # Conflict clears -> releases immediately.
        z3 = Zone(0.10, 7.3, False, (), site_id="401529236:req5")
        rows3 = _rows_with_comfort(
            self.cfg, self.actuator, self.env_long, z3, v0=0.0,
            speeds={0: (0.0, 0.0), 1: (0.02, 0.05), 2: (0.03, 0.06), 3: (0.0, 0.0),
                    4: (0.0, 0.0), 7: (0.01, 0.03), 8: (0.0, 0.0)},
        )
        sup3, _, _ = sh_enf.evaluate_masks(
            _make_obs(0.0), self.env_long[None, :], candidates=[rows3],
            active_mask=np.array([True]), agent_ids=["av_7"],
        )
        self.assertTrue(sup3[0, 2])
        self.assertEqual(sh_enf.m2.yield_hold, {})

    def test_multi_window_near_yield_gap_plus_far_overlap_does_not_false_warn_or_bind_near(self) -> None:
        # Codex P2-1 exact counterexample: v=2.0 m/s, entry=2.3 m, exit=10.0 m.
        # near=[0.0, 0.4] s (yield_gap) + far=[5.2, 8.0] s (overlap beyond trig_cap=5.0 s).
        near = Window(0.0, 0.4, cyclist_id="near", dist_entry_m=0.0, dist_exit_m=2.0, interval_valid=True)
        far = Window(5.2, 8.0, cyclist_id="far", dist_entry_m=29.0, dist_exit_m=45.0, interval_valid=True)
        ego = _free_veh(2.0)

        def build_rows(windows: tuple[Window, ...]) -> tuple[Candidate | None, ...]:
            zone = Zone(2.3, 10.0, False, windows, site_id="401529236:req5")
            out = []
            for a, name in enumerate(ACTIONS):
                if not self.env_long[a]:
                    out.append(None)
                    continue
                cmds = preview_commands(self.actuator, ego, name, 0.0, 13.89, None, repeat=2)
                out.append(assess(
                    self.cfg, self.actuator.dt, cmds, zone,
                    backup_brake=3.5,
                    comfort_stop_fn=self.actuator.comfort_stopping_distance,
                    initial_speed=ego.speed,
                ))
            return tuple(out)

        # Near only -> yield_gap -> no comfort warning.
        rows_near = build_rows((near,))
        self.assertEqual(rows_near[0].status, "yield_gap")
        cw_n, act_n, _, cycs_n = compute_comfort_warning(self.env_long, self.leg_open, rows_near, ego_speed_mps=2.0)
        self.assertFalse(act_n)
        self.assertTrue(cw_n.all())
        self.assertEqual(cycs_n, frozenset())

        # Far only -> overlap beyond trig_cap -> no comfort warning.
        rows_far = build_rows((far,))
        self.assertEqual(rows_far[0].status, "overlap")
        cw_f, act_f, _, cycs_f = compute_comfort_warning(self.env_long, self.leg_open, rows_far, ego_speed_mps=2.0)
        self.assertFalse(act_f)
        self.assertTrue(cw_f.all())
        self.assertEqual(cycs_f, frozenset())

        # Both together -> must STILL not warn or falsely bind YieldHoldState to 'near'!
        rows_both = build_rows((near, far))
        self.assertEqual(rows_both[0].status, "overlap")
        self.assertEqual([w["cyclist_id"] for w in rows_both[0].conflict_windows], ["far"])
        cw_b, act_b, all_go_b, cycs_b = compute_comfort_warning(self.env_long, self.leg_open, rows_both, ego_speed_mps=2.0)
        self.assertFalse(act_b)
        self.assertFalse(all_go_b)
        self.assertTrue(cw_b.all())
        self.assertEqual(cycs_b, frozenset())

        # Control: if a near cyclist genuinely conflicts alongside far, warn and bind ONLY to the real conflict.
        near_conf = Window(0.0, 1.8, cyclist_id="near_conf", dist_entry_m=0.0, dist_exit_m=10.0, interval_valid=True)
        rows_real = build_rows((near_conf, far))
        cw_r, act_r, all_go_r, cycs_r = compute_comfort_warning(self.env_long, self.leg_open, rows_real, ego_speed_mps=2.0)
        self.assertTrue(act_r and all_go_r)
        self.assertEqual(cycs_r, frozenset({"near_conf"}))

    def test_multi_window_existing_hold_releases_when_near_becomes_yield_gap_and_far_out_of_horizon(self) -> None:
        # Codex Fix 2.2 exact multi-step reproduction via PreSamplingShield.evaluate_masks():
        # Step k:   near=[0, 1.8] + far=[5.2, 8.0] -> comfort warning binds YieldHoldState to 'near'.
        # Step k+1: near=[0, 0.4] (yield_gap) + far=[5.2, 8.0] (overlap > trig_cap) -> MUST release (not re-bind 'near').
        # Step k+2: same non-conflicting near + far -> MUST NOT re-lock.
        ego = _free_veh(2.0)
        far = Window(5.2, 8.0, cyclist_id="far", dist_entry_m=29.0, dist_exit_m=45.0, interval_valid=True)

        def build_rows(windows: tuple[Window, ...]) -> tuple[Candidate | None, ...]:
            zone = Zone(2.3, 10.0, False, windows, site_id="z")
            out = []
            for a, name in enumerate(ACTIONS):
                if not self.env_long[a]:
                    out.append(None)
                    continue
                cmds = preview_commands(self.actuator, ego, name, 0.0, 13.89, None, repeat=2)
                out.append(assess(
                    self.cfg, self.actuator.dt, cmds, zone,
                    backup_brake=3.5,
                    comfort_stop_fn=self.actuator.comfort_stopping_distance,
                    initial_speed=ego.speed,
                ))
            return tuple(out)

        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True, m2_config=self.cfg)
        obs = _make_obs(2.0)

        # Step k: near=[0, 1.8] genuinely conflicts -> locks YieldHoldState({'near'}).
        rows_k = build_rows((
            Window(0.0, 1.8, cyclist_id="near", dist_entry_m=0.0, dist_exit_m=10.0, interval_valid=True),
            far,
        ))
        sup_k, _, _ = sh.evaluate_masks(
            obs, self.env_long[None, :], candidates=[rows_k],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        sh.m2.record(torch.zeros((1, 9)), [3], stochastic=False)
        self.assertIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.yield_hold["av_0"].cyclist_ids, frozenset({"near"}))
        self.assertFalse(sup_k[0, 0] or sup_k[0, 1] or sup_k[0, 2] or sup_k[0, 7])

        # Step k+1: near=[0, 0.4] is now yield_gap (all conflict_windows contain ONLY far) -> releases!
        rows_k1 = build_rows((
            Window(0.0, 0.4, cyclist_id="near", dist_entry_m=0.0, dist_exit_m=2.0, interval_valid=True),
            far,
        ))
        self.assertEqual([w["cyclist_id"] for w in rows_k1[0].conflict_windows], ["far"])
        sup_k1, _, _ = sh.evaluate_masks(
            obs, self.env_long[None, :], candidates=[rows_k1],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertNotIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.last[0]["yield_hold"]["release_reason"], "conflict_cleared")
        self.assertTrue(sup_k1[0, 0] and sup_k1[0, 1] and sup_k1[0, 2] and sup_k1[0, 7])

        # Step k+2: same windows after release -> must NOT re-lock.
        sup_k2, _, _ = sh.evaluate_masks(
            obs, self.env_long[None, :], candidates=[rows_k1],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertNotIn("av_0", sh.m2.yield_hold)
        self.assertTrue(sup_k2[0, 0] and sup_k2[0, 1] and sup_k2[0, 2] and sup_k2[0, 7])

        # Control: if a different in-horizon cyclist ('mid') conflicts while 'near' clears,
        # hold continues bound ONLY to 'mid' (dropping cleared 'near').
        sh.evaluate_masks(
            obs, self.env_long[None, :], candidates=[rows_k],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        rows_mid = build_rows((
            Window(0.0, 0.4, cyclist_id="near", dist_entry_m=0.0, dist_exit_m=2.0, interval_valid=True),
            Window(2.0, 4.5, cyclist_id="mid", dist_entry_m=11.0, dist_exit_m=25.0, interval_valid=True),
            far,
        ))
        sup_mid, _, _ = sh.evaluate_masks(
            obs, self.env_long[None, :], candidates=[rows_mid],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        self.assertIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.yield_hold["av_0"].cyclist_ids, frozenset({"mid"}))
        self.assertFalse(sup_mid[0, 0] or sup_mid[0, 1] or sup_mid[0, 2] or sup_mid[0, 7])

        # Control: when all go-actions finish braking to standstill (status='beyond_preview',
        # entry=inf -> empty conflict_windows) while an in-horizon cyclist approaches, hold MUST stay locked.
        ego_braking = _free_veh(0.067)
        z_stop = Zone(0.02, 7.2, False, (
            Window(3.5, 6.1, cyclist_id="bike_6", dist_entry_m=19.0, dist_exit_m=34.0, interval_valid=True),
        ), site_id="z_stop")
        rows_stop = tuple(
            None if not self.env_long[a] else assess(
                self.cfg, self.actuator.dt,
                preview_commands(self.actuator, ego_braking, name, -0.65, 13.89, None, repeat=2),
                z_stop, backup_brake=3.5,
                comfort_stop_fn=self.actuator.comfort_stopping_distance,
                initial_speed=ego_braking.speed,
            )
            for a, name in enumerate(ACTIONS)
        )
        for a in (0, 1, 2, 7):
            self.assertEqual(rows_stop[a].status, "beyond_preview")
            self.assertEqual(rows_stop[a].conflict_windows, ())
        sh.reset_hysteresis()
        sh.m2.yield_hold["av_0"] = YieldHoldState("z_stop", frozenset({"bike_6"}), steps_held=5)
        sup_stop, _, _ = sh.evaluate_masks(
            _make_obs(0.067), self.env_long[None, :], candidates=[rows_stop],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        self.assertIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.yield_hold["av_0"].cyclist_ids, frozenset({"bike_6"}))
        self.assertFalse(sup_stop[0, 1] or sup_stop[0, 2] or sup_stop[0, 7])
        self.assertTrue(sup_stop[0, 0])

        # Control: at standstill far enough that 'near' already finishes before earliest launch
        # (z_entry=2.3 m, near=[0, 0.4] + far=[5.2, 8.0]), hold must still release cleanly.
        z_stop_clear = Zone(2.3, 10.0, False, (
            Window(0.0, 0.4, cyclist_id="near", dist_entry_m=0.0, dist_exit_m=2.0, interval_valid=True),
            far,
        ), site_id="z_stop_clear")
        rows_stop_clear = tuple(
            None if not self.env_long[a] else assess(
                self.cfg, self.actuator.dt,
                preview_commands(self.actuator, ego_braking, name, -0.65, 13.89, None, repeat=2),
                z_stop_clear, backup_brake=3.5,
                comfort_stop_fn=self.actuator.comfort_stopping_distance,
                initial_speed=ego_braking.speed,
            )
            for a, name in enumerate(ACTIONS)
        )
        sh.reset_hysteresis()
        sh.m2.yield_hold["av_0"] = YieldHoldState("z_stop_clear", frozenset({"near"}), steps_held=2)
        sup_sc, _, _ = sh.evaluate_masks(
            _make_obs(0.067), self.env_long[None, :], candidates=[rows_stop_clear],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertNotIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.last[0]["yield_hold"]["release_reason"], "conflict_cleared")
        self.assertTrue(sup_sc[0, 0] and sup_sc[0, 1] and sup_sc[0, 2] and sup_sc[0, 7])

        # Control: slow launch from standstill right before the crossing (z_entry=0.82 m, v0=0.0)
        # where accel reaches tiny v_end > 0 -> beyond_preview with empty conflict_windows,
        # while an imminent cyclist (bike_3=[0.70, 4.26]) has NOT cleared before t_min_entry -> MUST stay locked.
        ego_zero = _free_veh(0.0)
        z_launch = Zone(0.82, 8.0, False, (
            Window(0.70, 4.26, cyclist_id="bike_3", dist_entry_m=3.5, dist_exit_m=21.0, interval_valid=True),
            far,
        ), site_id="z_launch")
        rows_launch = tuple(
            None if not self.env_long[a] else assess(
                self.cfg, self.actuator.dt,
                preview_commands(self.actuator, ego_zero, name, -0.35, 13.89, None, repeat=2),
                z_launch, backup_brake=3.5,
                comfort_stop_fn=self.actuator.comfort_stopping_distance,
                initial_speed=ego_zero.speed,
            )
            for a, name in enumerate(ACTIONS)
        )
        for a in (0, 1, 2, 7):
            self.assertEqual(rows_launch[a].status, "beyond_preview")
            self.assertEqual(rows_launch[a].conflict_windows, ())
        self.assertGreater(rows_launch[1].commands[-1].speed, 0.0)
        sh.reset_hysteresis()
        sh.m2.yield_hold["av_0"] = YieldHoldState("z_launch", frozenset({"bike_3"}), steps_held=10)
        sup_launch, _, _ = sh.evaluate_masks(
            _make_obs(0.0), self.env_long[None, :], candidates=[rows_launch],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        self.assertIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.yield_hold["av_0"].cyclist_ids, frozenset({"bike_3"}))
        self.assertFalse(sup_launch[0, 1] or sup_launch[0, 2] or sup_launch[0, 7])
        self.assertTrue(sup_launch[0, 0])

        # Control: moving slowly far from zone (finite entry > preview_s -> beyond_preview with v_end > 0)
        # with near=[0, 0.4] (finished before t_min_entry) + out-of-horizon far=[10.0, 13.0] -> releases cleanly.
        ego_slow = _free_veh(0.5)
        far_out = Window(10.0, 13.0, cyclist_id="far_out", dist_entry_m=55.0, dist_exit_m=72.0, interval_valid=True)
        z_far_zone = Zone(12.0, 19.0, False, (
            Window(0.0, 0.4, cyclist_id="near", dist_entry_m=0.0, dist_exit_m=2.0, interval_valid=True),
            far_out,
        ), site_id="z_far_zone")
        rows_far_zone = tuple(
            None if not self.env_long[a] else assess(
                self.cfg, self.actuator.dt,
                preview_commands(self.actuator, ego_slow, name, 0.0, 13.89, None, repeat=2),
                z_far_zone, backup_brake=3.5,
                comfort_stop_fn=self.actuator.comfort_stopping_distance,
                initial_speed=ego_slow.speed,
            )
            for a, name in enumerate(ACTIONS)
        )
        for a in (0, 1, 2, 7):
            self.assertEqual(rows_far_zone[a].status, "beyond_preview")
            self.assertGreater(rows_far_zone[a].commands[-1].speed, 0.0)
        sh.reset_hysteresis()
        sh.m2.yield_hold["av_0"] = YieldHoldState("z_far_zone", frozenset({"near"}), steps_held=2)
        sup_fz, _, _ = sh.evaluate_masks(
            _make_obs(0.5), self.env_long[None, :], candidates=[rows_far_zone],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertNotIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.last[0]["yield_hold"]["release_reason"], "conflict_cleared")
        self.assertTrue(sup_fz[0, 0] and sup_fz[0, 1] and sup_fz[0, 2] and sup_fz[0, 7])

    def test_slow_launch_mixed_windows_hold_and_release(self) -> None:
        # Codex Fix 2.3 four-way regression matrix via PreSamplingShield.evaluate_masks():
        # Slow launch from standstill (v0=0.0, prev_a=-0.35, z_entry=0.82 m, z_exit=8.0 m)
        # where an extra unknown_exit / stopped_outside cyclist turns candidate.status into
        # 'unknown_exit' and makes conflict_windows non-empty.
        ego_zero = _free_veh(0.0)
        sh = _make_shield()
        sh.m2.configure("enforce", _dummy_policy(), True, m2_config=self.cfg)
        obs0 = _make_obs(0.0)

        def build_rows(entry_m: float, exit_m: float, windows: tuple[Window, ...], *,
                       ego=_free_veh(0.0), prev_a: float = -0.35, site_id: str = "z_mix") -> tuple[Candidate | None, ...]:
            zone = Zone(entry_m, exit_m, False, windows, site_id=site_id)
            return tuple(
                None if not self.env_long[a] else assess(
                    self.cfg, self.actuator.dt,
                    preview_commands(self.actuator, ego, name, prev_a, 13.89, None, repeat=2),
                    zone, backup_brake=3.5,
                    comfort_stop_fn=self.actuator.comfort_stopping_distance,
                    initial_speed=ego.speed,
                )
                for a, name in enumerate(ACTIONS)
            )

        bike_3 = Window(0.70, 4.26, cyclist_id="bike_3", dist_entry_m=3.5, dist_exit_m=21.0, interval_valid=True)
        bike_stop = Window(0.70, None, cyclist_id="bike_stop", dist_entry_m=1.0, dist_exit_m=8.0,
                           interval_valid=False, stopped_outside=True)
        bike_stop_2 = Window(1.20, None, cyclist_id="bike_stop_2", dist_entry_m=1.5, dist_exit_m=8.5,
                             interval_valid=False, stopped_outside=True)
        far_unk = Window(8.0, None, cyclist_id="far_unk", dist_entry_m=45.0, dist_exit_m=52.0,
                         interval_valid=False, stopped_outside=False)

        # 1. Dynamic approaching + stopped outside -> MUST keep holding on dynamic cyclist ('bike_3').
        rows_dyn_stop = build_rows(0.82, 8.0, (bike_3, bike_stop), ego=ego_zero)
        for a in (0, 1, 2, 7):
            self.assertEqual(rows_dyn_stop[a].status, "unknown_exit")
        sh.reset_hysteresis()
        sh.m2.yield_hold["av_0"] = YieldHoldState("z_mix", frozenset({"bike_3"}), steps_held=10)
        sup1, _, _ = sh.evaluate_masks(
            obs0, self.env_long[None, :], candidates=[rows_dyn_stop],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.yield_hold["av_0"].cyclist_ids, frozenset({"bike_3"}))
        self.assertEqual([i for i in range(9) if sup1[0, i]], [0, 3, 4, 8])

        # 2. Dynamic approaching + far unknown exit -> MUST keep holding on dynamic cyclist ('bike_3') only.
        rows_dyn_far = build_rows(0.82, 8.0, (bike_3, far_unk), ego=ego_zero)
        for a in (0, 1, 2, 7):
            self.assertEqual(rows_dyn_far[a].status, "unknown_exit")
        sh.reset_hysteresis()
        sh.m2.yield_hold["av_0"] = YieldHoldState("z_mix", frozenset({"bike_3"}), steps_held=10)
        sup2, _, _ = sh.evaluate_masks(
            obs0, self.env_long[None, :], candidates=[rows_dyn_far],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.yield_hold["av_0"].cyclist_ids, frozenset({"bike_3"}))
        self.assertEqual([i for i in range(9) if sup2[0, i]], [0, 3, 4, 8])

        # 3. Already-cleared before t_min_entry + stopped outside -> MUST release (and stay released next step).
        # Test both z_entry=0.82 m (t_min_entry=0.81 s, near=[0,0.2] ends+clearance=0.70<=0.81)
        # and z_entry=2.3 m (t_min_entry=1.36 s, near=[0,0.4] ends+clearance=0.90<=1.36).
        for entry_m, exit_m, near_end in ((0.82, 8.0, 0.2), (2.3, 10.0, 0.4)):
            near_clr = Window(0.0, near_end, cyclist_id="near", dist_entry_m=0.0, dist_exit_m=1.5, interval_valid=True)
            rows_clr_stop = build_rows(entry_m, exit_m, (near_clr, bike_stop), ego=ego_zero)
            sh.reset_hysteresis()
            sh.m2.yield_hold["av_0"] = YieldHoldState("z_mix", frozenset({"near"}), steps_held=4)
            sup3, _, _ = sh.evaluate_masks(
                obs0, self.env_long[None, :], candidates=[rows_clr_stop],
                active_mask=np.array([True]), agent_ids=["av_0"],
            )
            sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
            self.assertNotIn("av_0", sh.m2.yield_hold)
            self.assertEqual(sh.m2.last[0]["yield_hold"]["release_reason"], "cyclist_stopped_outside")
            self.assertEqual([i for i in range(9) if sup3[0, i]], [0, 1, 2, 3, 4, 7, 8])
            # Next step must not re-lock.
            sup3_next, _, _ = sh.evaluate_masks(
                obs0, self.env_long[None, :], candidates=[rows_clr_stop],
                active_mask=np.array([True]), agent_ids=["av_0"],
            )
            sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
            self.assertNotIn("av_0", sh.m2.yield_hold)
            self.assertEqual([i for i in range(9) if sup3_next[0, i]], [0, 1, 2, 3, 4, 7, 8])

        # 4. All cyclists stopped outside -> MUST release (and stay released next step).
        rows_all_stop = build_rows(0.82, 8.0, (bike_stop, bike_stop_2), ego=ego_zero)
        sh.reset_hysteresis()
        sh.m2.yield_hold["av_0"] = YieldHoldState("z_mix", frozenset({"bike_stop"}), steps_held=4)
        sup4, _, _ = sh.evaluate_masks(
            obs0, self.env_long[None, :], candidates=[rows_all_stop],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertNotIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.last[0]["yield_hold"]["release_reason"], "cyclist_stopped_outside")
        self.assertEqual([i for i in range(9) if sup4[0, i]], [0, 1, 2, 3, 4, 7, 8])
        sup4_next, _, _ = sh.evaluate_masks(
            obs0, self.env_long[None, :], candidates=[rows_all_stop],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertNotIn("av_0", sh.m2.yield_hold)
        self.assertEqual([i for i in range(9) if sup4_next[0, i]], [0, 1, 2, 3, 4, 7, 8])

        # 5. Control: moving ego with finite entry <= preview_s ('unknown_exit' from out-of-horizon far_unk_mov)
        # + yield_gap near must NOT invoke slow-launch merge or falsely re-bind 'near'.
        ego_mov = _free_veh(2.0)
        near_gap = Window(0.0, 0.4, cyclist_id="near", dist_entry_m=0.0, dist_exit_m=2.0, interval_valid=True)
        far_unk_mov = Window(5.2, None, cyclist_id="far_unk", dist_entry_m=29.0, dist_exit_m=36.0,
                             interval_valid=False, stopped_outside=False)
        rows_mov = build_rows(2.3, 10.0, (near_gap, far_unk_mov), ego=ego_mov, prev_a=0.0)
        self.assertEqual(rows_mov[0].status, "unknown_exit")
        for a in (0, 1, 2, 7):
            self.assertIsNotNone(rows_mov[a].entry_s)
            self.assertLessEqual(rows_mov[a].entry_s, self.cfg.preview_s)
        sh.reset_hysteresis()
        sh.m2.yield_hold["av_0"] = YieldHoldState("z_mix", frozenset({"near"}), steps_held=2)
        sup5, _, _ = sh.evaluate_masks(
            _make_obs(2.0), self.env_long[None, :], candidates=[rows_mov],
            active_mask=np.array([True]), agent_ids=["av_0"],
        )
        sh.m2.record(torch.zeros((1, 9)), [0], stochastic=False)
        self.assertNotIn("av_0", sh.m2.yield_hold)
        self.assertEqual(sh.m2.last[0]["yield_hold"]["release_reason"], "conflict_cleared")
        self.assertEqual([i for i in range(9) if sup5[0, i]], [0, 1, 2, 3, 4, 7, 8])

    def test_comfort_stopping_distance_has_no_400_substep_truncation_at_small_dt(self) -> None:
        # Codex P2-2 exact counterexample: dt=0.02 s, v0=13.89 m/s requires ~520 substeps (> 400).
        for dt in (0.10, 0.02, 0.01):
            act = Actuator(
                dt=dt,
                mild_accel_delta=0.65,
                accel_delta=1.5,
                strong_accel_delta=2.3,
                mild_decel_delta=-0.65,
                decel_delta=-1.4,
                yield_decel=-3.5,
                smooth_accel_alpha=0.35,
                smooth_yield_alpha=1.0,
                max_jerk_mps3=1.3,
                brake_release_jerk_mps3=1.75,
                smooth_red_light=True,
                enforce_red_light_stop=True,
                bounds=(2.5, 4.5),
            )
            for prev_a in (None, 0.0, 1.5):
                analytic = act.comfort_stopping_distance(13.89, prev_a, reaction_s=0.1, action="decel")
                v = 13.89
                delay = int(round(0.1 / dt))
                dist = v * dt * delay
                pa = prev_a
                steps = 0
                while v > 1e-9 and steps < 5000:
                    cmd = act.step(_free_veh(v), "decel", pa, 1e9, None)
                    pa = (cmd.speed - v) / dt
                    v = cmd.speed
                    dist += v * dt
                    steps += 1
                self.assertLessEqual(v, 1e-9)
                self.assertAlmostEqual(analytic, dist, places=8, msg=f"dt={dt}, prev_a={prev_a}, steps={steps}")


if __name__ == "__main__":
    unittest.main()
