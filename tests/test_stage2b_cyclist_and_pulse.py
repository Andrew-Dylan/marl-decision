"""Stage 2B unit tests: visible right-hook cyclist envelope and safe clear-box pulse."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.shield import PreSamplingShield


def _make_obs(
    *,
    ego_speed: float = 6.5,
    dist_junc: float = 4.0,
    in_junc: bool = False,
    turn_l: bool = False,
    turn_s: bool = False,
    turn_r: bool = False,
    cyc: tuple[float, float, float, float, float, float, float, float] | None = None,
    veh: tuple[float, float, float, float, float, float, float, float] | None = None,
) -> np.ndarray:
    obs = np.zeros(92, dtype=np.float32)
    obs[0] = ego_speed / 13.89
    obs[4] = dist_junc / 60.0
    obs[5] = 1.0 if in_junc else 0.0
    obs[6] = 1.0 if turn_l else 0.0
    obs[7] = 1.0 if turn_s else 0.0
    obs[8] = 1.0 if turn_r else 0.0
    if cyc is not None:
        vis, c_long, c_lat, dv_long, dv_lat, ttc, cos_dt, sin_dt = cyc
        obs[11] = vis
        obs[12] = c_long / 60.0
        obs[13] = c_lat / 60.0
        obs[14] = dv_long / 15.0
        obs[15] = dv_lat / 15.0
        obs[16] = ttc / 5.0
        obs[17] = cos_dt
        obs[18] = sin_dt
    if veh is not None:
        b = 11 + 4 * 9
        pres, v_long, v_lat, dv_long, dv_lat, cos_dt, sin_dt, acc = veh
        obs[b] = pres
        obs[b + 1] = v_long / 60.0
        obs[b + 2] = v_lat / 60.0
        obs[b + 3] = dv_long / 15.0
        obs[b + 4] = dv_lat / 15.0
        obs[b + 6] = cos_dt
        obs[b + 7] = sin_dt
        obs[b + 8] = acc / 5.0
    return obs


class TestStage2BCyclistAndPulse(unittest.TestCase):
    def _make_shield(self) -> PreSamplingShield:
        cfg = AlgoConfig(
            use_shield=True,
            belief_dim=18,
            shield_motor_vehicle_gating=False,
            shield_hysteresis_steps=2,
        )
        return PreSamplingShield(cfg, obs_dim=92, num_actions=7)

    def test_visible_right_hook_cyclist_blocked_before_turn_not_on_straight(self) -> None:
        """Seed=39 regression guard: parallel visible cyclist slightly behind bumper on right sidepath MUST trigger yield on turn_r, never false-brake on turn_s."""
        sh = self._make_shield()
        env_mask = np.ones(7, dtype=bool)

        # Reproduce seed=39: turn_r=True, dist_junc=4.0m, ego_speed=6.5, visible cyclist at c_long=-1.8, c_lat=-5.5, vy=5.9 (dv_long=-0.6)
        obs_rh = _make_obs(
            ego_speed=6.5,
            dist_junc=4.0,
            in_junc=False,
            turn_r=True,
            cyc=(1.0, -1.8, -5.5, -0.6, 0.0, 5.0, 1.0, 0.0),
        )
        comb, vis, _ = sh.evaluate_masks(obs_rh, env_mask, agent_ids=["av_3"])
        self.assertFalse(bool(vis[sh.ACT_STRONG_ACCEL]))
        self.assertFalse(bool(vis[sh.ACT_ACCEL]))
        self.assertFalse(bool(vis[sh.ACT_KEEP]))
        self.assertTrue(bool(comb[sh.ACT_YIELD_STOP]))

        # Same exact cyclist when AV is going STRAIGHT (turn_s=True, turn_r=False): must NOT falsely brake!
        sh.reset_hysteresis()
        obs_str = _make_obs(
            ego_speed=6.5,
            dist_junc=4.0,
            in_junc=False,
            turn_s=True,
            cyc=(1.0, -1.8, -5.5, -0.6, 0.0, 5.0, 1.0, 0.0),
        )
        comb_s, vis_s, _ = sh.evaluate_masks(obs_str, env_mask, agent_ids=["av_3"])
        self.assertTrue(bool(vis_s[sh.ACT_STRONG_ACCEL]))
        self.assertTrue(bool(vis_s[sh.ACT_ACCEL]))
        self.assertTrue(bool(comb_s[sh.ACT_YIELD_STOP]))

    def test_clear_box_pulse_keeps_yield_stop_and_aborts_immediately_on_hidden_cyclist_emergence(
        self,
    ) -> None:
        """Safe clear-box pulse opens accel inside box when Layer 1a is clear, preserves yield_stop=True, and aborts in 0 steps when a hidden cyclist emerges."""
        sh = self._make_shield()
        env_mask = np.ones(7, dtype=bool)
        # Occluder vehicle 12m ahead + elevated belief in front_near
        high_belief = np.full(18, 0.60, dtype=np.float32)

        # Step 1: AV is inside junction box at low speed (1.2 m/s), Layer 1a sees NO visible cyclist ->
        # clear-box pulse opens ACT_ACCEL while keeping ACT_YIELD_STOP=True!
        obs_clear_box = _make_obs(
            ego_speed=1.2,
            dist_junc=0.0,
            in_junc=True,
            turn_s=True,
            veh=(1.0, 12.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        )
        comb1, _, _ = sh.evaluate_masks(
            obs_clear_box, env_mask, belief_probs=high_belief, agent_ids=["av_0"]
        )
        self.assertTrue(bool(comb1[sh.ACT_ACCEL]))
        self.assertTrue(bool(comb1[sh.ACT_YIELD_STOP]))

        # Step 2: Hidden cyclist suddenly emerges 5m ahead crossing ego's path (ttc=0.8s) ->
        # clear-box pulse MUST abort immediately with ZERO lag while keeping ACT_YIELD_STOP=True!
        obs_emerge = _make_obs(
            ego_speed=2.5,
            dist_junc=0.0,
            in_junc=True,
            turn_s=True,
            cyc=(1.0, 5.0, 0.5, -2.5, -2.0, 0.8, 0.0, 1.0),
            veh=(1.0, 12.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        )
        comb2, vis2, _ = sh.evaluate_masks(
            obs_emerge, env_mask, belief_probs=high_belief, agent_ids=["av_0"]
        )
        self.assertFalse(bool(vis2[sh.ACT_ACCEL]))
        self.assertFalse(bool(comb2[sh.ACT_ACCEL]))
        self.assertFalse(bool(comb2[sh.ACT_KEEP]))
        self.assertTrue(bool(comb2[sh.ACT_YIELD_STOP]))


if __name__ == "__main__":
    unittest.main()
