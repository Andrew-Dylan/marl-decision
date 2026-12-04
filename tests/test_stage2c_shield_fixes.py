"""Stage 2C unit tests: shield motor-gating toggle, Layer 2 zero-speed unlock, cyclist stop-line, hysteresis."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.shield import PreSamplingShield
from marl_decision.envs.visibility import get_polar_region_masks


class TestStage2CShieldFixes(unittest.TestCase):
    def _make_shield(self, *, motor_gating: bool = False, hyst: int = 2) -> PreSamplingShield:
        cfg = AlgoConfig(
            use_belief=True,
            belief_dim=18,
            use_shield=True,
            shield_default_tau0=0.25,
            shield_default_tau1=0.14,
            shield_creep_speed_mps=4.5,
            shield_motor_vehicle_gating=motor_gating,
            shield_hysteresis_steps=hyst,
        )
        return PreSamplingShield(
            cfg, obs_dim=92, num_actions=7, ego_dim=11, max_cyclists=4, max_vehicles=5
        )

    def test_non_privileged_signature_and_yield_stop_invariant(self) -> None:
        for fn in (PreSamplingShield.evaluate_masks, PreSamplingShield.get_shield_mask):
            params = inspect.signature(fn).parameters
            self.assertNotIn("snapshot", params)
            self.assertNotIn("env", params)

        shield = self._make_shield(motor_gating=False)
        env_mask = np.ones((7,), dtype=bool)
        obs = np.zeros((92,), dtype=np.float32)
        obs[0] = 0.0
        obs[5] = 1.0  # in_junction
        b_probs = np.full((18,), 0.9, dtype=np.float32)
        shd, vis, bel = shield.evaluate_masks(obs, env_mask, belief_probs=b_probs, agent_ids=("av_0",))
        self.assertTrue(bool(shd[4] and vis[4] and bel[4]))

    def test_layer2_zero_speed_unlock_clear_vs_3m_conflict(self) -> None:
        shield = self._make_shield(motor_gating=False)
        env_mask = np.ones((7,), dtype=bool)
        reg_masks = get_polar_region_masks(18)
        b_high = np.zeros((18,), dtype=np.float32)
        b_high[reg_masks["front_near"]] = 0.70

        # Case 1: 0 m/s + high belief + occluder present + 20m clear -> accel(1) MUST be allowed!
        obs_clear = np.zeros((92,), dtype=np.float32)
        obs_clear[0] = 0.0
        obs_clear[4] = 8.0 / 60.0
        obs_clear[47] = 1.0
        obs_clear[48] = 20.0 / 60.0
        obs_clear[49] = -3.0 / 60.0
        shd_ok, vis_ok, bel_ok = shield.evaluate_masks(obs_clear, env_mask, belief_probs=b_high)
        self.assertTrue(bool(vis_ok[1] and bel_ok[1] and shd_ok[1]))
        self.assertFalse(bool(bel_ok[2]))  # strong_accel still blocked under high belief
        self.assertTrue(bool(shd_ok[4]))

        # Case 2: 0 m/s + high belief + 3m visible cyclist conflict -> accel(1) MUST remain blocked!
        obs_3m = obs_clear.copy()
        obs_3m[11] = 1.0
        obs_3m[12] = 3.0 / 60.0
        obs_3m[13] = 0.5 / 60.0
        obs_3m[16] = 1.0 / 5.0
        shd_blk, vis_blk, _ = shield.evaluate_masks(obs_3m, env_mask, belief_probs=b_high)
        self.assertFalse(bool(vis_blk[1] or shd_blk[1]))
        self.assertTrue(bool(shd_blk[4]))

    def test_hysteresis_prevents_frame_to_frame_flip_and_escalates_immediately(self) -> None:
        shield = self._make_shield(motor_gating=False, hyst=2)
        env_mask = np.ones((7,), dtype=bool)
        reg_masks = get_polar_region_masks(18)
        b_high = np.zeros((18,), dtype=np.float32)
        b_high[reg_masks["front_near"]] = 0.70
        b_low = np.zeros((18,), dtype=np.float32)

        obs_move = np.zeros((92,), dtype=np.float32)
        obs_move[0] = 4.2 / 13.89  # moving near creep threshold
        obs_move[4] = 10.0 / 60.0
        obs_move[47] = 1.0
        obs_move[48] = 12.0 / 60.0
        obs_move[49] = -3.0 / 60.0

        # Frame 1: high belief -> blocks accel(1) immediately (tier 2)
        m1 = shield.get_shield_mask(obs_move, env_mask, belief_probs=b_high, agent_ids=("av_0",))
        self.assertFalse(bool(m1[1]))
        self.assertTrue(bool(m1[0]))

        # Frame 2: belief dips just below tau0 -> hysteresis holds accel(1) blocked (no 1-frame chatter)
        m2 = shield.get_shield_mask(obs_move, env_mask, belief_probs=b_low, agent_ids=("av_0",))
        self.assertFalse(bool(m2[1]))

        # Frame 3 & 4: after hysteresis window elapses, accel(1) cleanly unlocks
        _ = shield.get_shield_mask(obs_move, env_mask, belief_probs=b_low, agent_ids=("av_0",))
        m4 = shield.get_shield_mask(obs_move, env_mask, belief_probs=b_low, agent_ids=("av_0",))
        self.assertTrue(bool(m4[1] and m4[2]))

        # Immediate escalation: sudden imminent cyclist hazard -> blocks keep/accel/decel with ZERO lag!
        obs_emerg = obs_move.copy()
        obs_emerg[11] = 1.0
        obs_emerg[12] = 4.0 / 60.0
        obs_emerg[16] = 0.6 / 5.0
        m_em = shield.get_shield_mask(obs_emerg, env_mask, belief_probs=b_low, agent_ids=("av_0",))
        self.assertFalse(bool(m_em[0] or m_em[1] or m_em[2] or m_em[3]))
        self.assertTrue(bool(m_em[4]))

    def test_motor_gating_off_removes_longitudinal_motor_double_braking_keeps_cyclist_and_lane_guards(self) -> None:
        shield_off = self._make_shield(motor_gating=False)
        env_mask = np.ones((7,), dtype=bool)

        # Close motorized leader ahead + adjacent-lane car on left:
        # motor_vehicle_gating=False skips longitudinal braking (handled by Stage 2A)
        # while STILL blocking unsafe lane_left(5)!
        obs_motor = np.zeros((92,), dtype=np.float32)
        obs_motor[0] = 6.0 / 13.89
        obs_motor[4] = 25.0 / 60.0
        obs_motor[47] = 1.0
        obs_motor[48] = 6.0 / 60.0
        obs_motor[49] = 0.0
        obs_motor[50] = -4.0 / 15.0
        obs_motor[53] = 1.0
        obs_motor[56] = 1.0
        obs_motor[57] = 1.0 / 60.0
        obs_motor[58] = 3.0 / 60.0
        shd_m, vis_m, _ = shield_off.evaluate_masks(obs_motor, env_mask)
        self.assertTrue(bool(vis_m[0] and vis_m[1] and shd_m[1]))
        self.assertFalse(bool(vis_m[5] or shd_m[5]))

        # Visible crossing cyclist approaching junction stop line -> MUST still gate behind stop line!
        obs_cyc = np.zeros((92,), dtype=np.float32)
        obs_cyc[0] = 6.0 / 13.89
        obs_cyc[4] = 4.0 / 60.0
        obs_cyc[5] = 0.0  # before stop line
        obs_cyc[11] = 1.0
        obs_cyc[12] = 5.0 / 60.0
        obs_cyc[13] = 4.0 / 60.0
        obs_cyc[15] = -4.0 / 15.0  # crossing right-to-left
        obs_cyc[16] = 2.0 / 5.0
        shd_c, vis_c, _ = shield_off.evaluate_masks(obs_cyc, env_mask)
        self.assertFalse(bool(vis_c[0] or vis_c[1] or vis_c[2] or shd_c[1]))
        self.assertTrue(bool(shd_c[4]))

    def test_layer1a_direction_filter_skips_receding_sidepath_cyclist_keeps_crossing_and_turn_hook(self) -> None:
        """Direction filter must avoid false braking for a sidepath cyclist moving away on straight-through,
        while strictly gating crossing cyclists and right-turn hook cyclists."""
        shield = self._make_shield(motor_gating=False, hyst=0)
        env_mask = np.ones((7,), dtype=bool)

        # Case 1: Ego going STRAIGHT at 9 m/s, 10m before junction; cyclist 6m to the right on sidepath
        # moving laterally AWAY (c_lat=-6.0, c_dvlat=-2.0 => c_lat*c_dvlat=+12.0 > 0) with ttc=5.0s -> NO block!
        obs_away = np.zeros((92,), dtype=np.float32)
        obs_away[0] = 9.0 / 13.89
        obs_away[4] = 10.0 / 60.0
        obs_away[5] = 0.0
        obs_away[7] = 1.0  # straight (ego indices: 6=turn_l, 7=straight, 8=turn_r)
        obs_away[11] = 1.0
        obs_away[12] = 12.0 / 60.0   # c_long = 12m
        obs_away[13] = -6.0 / 60.0   # c_lat = -6m (right side)
        obs_away[14] = -4.0 / 15.0   # c_dvlong = -4 m/s (cyc speed_y = 5 m/s)
        obs_away[15] = -2.0 / 15.0   # c_dvlat = -2 m/s (moving further right, away from ego)
        obs_away[16] = 1.0           # ttc = 5.0s (no collision)
        shd_away, vis_away, _ = shield.evaluate_masks(obs_away, env_mask)
        self.assertTrue(bool(vis_away[0] and vis_away[1] and shd_away[1]))

        # Case 2: Same position, but cyclist moving laterally TOWARD ego's path (c_dvlat=+2.5) -> MUST gate!
        obs_cross = obs_away.copy()
        obs_cross[15] = 2.5 / 15.0   # c_lat*c_dvlat = -15.0 < -0.20 (closing)
        shd_cross, vis_cross, _ = shield.evaluate_masks(obs_cross, env_mask)
        self.assertFalse(bool(vis_cross[1] and shd_cross[1]))
        self.assertTrue(bool(shd_cross[4]))

        # Case 3: Ego turning RIGHT with parallel right-sidepath cyclist (c_dvlat=0.0) -> MUST gate right-hook!
        obs_rh = obs_away.copy()
        obs_rh[7] = 0.0
        obs_rh[8] = 1.0              # turn_r = True
        obs_rh[15] = 0.0             # parallel along sidepath
        shd_rh, vis_rh, _ = shield.evaluate_masks(obs_rh, env_mask)
        self.assertFalse(bool(vis_rh[1] and shd_rh[1]))
        self.assertTrue(bool(shd_rh[4]))


if __name__ == "__main__":
    unittest.main()
