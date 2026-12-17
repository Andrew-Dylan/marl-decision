"""Regression tests for AV smoothness, deadlock/cyclist-freeze unlocks, and compute-cache parity."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.shield import PreSamplingShield
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.metrics import MetricsTracker
from marl_decision.envs.observation import (
    SimSnapshot,
    VehicleState,
    compute_obb_distance,
    compute_obb_ttc,
    is_forward_or_crossing_conflict,
)
from marl_decision.envs.reward import RewardCalculator, RewardConfig, _agent_min_ttc
from marl_decision.utils.config import load_config


def _reference_obb_ttc_bruteforce(
    v1: VehicleState, v2: VehicleState, *, margin: float = 0.30, horizon: float = 5.0
) -> float:
    """Reference unoptimized 4-axis SAT implementation for bit-level parity checks."""
    h = max(0.0, float(horizon))
    hm = 0.5 * max(0.0, float(margin))
    hl1, hw1 = 0.5 * max(0.0, float(v1.length)) + hm, 0.5 * max(0.0, float(v1.width)) + hm
    hl2, hw2 = 0.5 * max(0.0, float(v2.length)) + hm, 0.5 * max(0.0, float(v2.width)) + hm
    r1, r2 = math.radians(float(v1.angle_deg)), math.radians(float(v2.angle_deg))
    u1x, u1y = math.sin(r1), math.cos(r1)
    n1x, n1y = -u1y, u1x
    u2x, u2y = math.sin(r2), math.cos(r2)
    n2x, n2y = -u2y, u2x
    v1x = float(v1.vx) if v1.vx is not None else float(v1.speed) * u1x
    v1y = float(v1.vy) if v1.vy is not None else float(v1.speed) * u1y
    v2x = float(v2.vx) if v2.vx is not None else float(v2.speed) * u2x
    v2y = float(v2.vy) if v2.vy is not None else float(v2.speed) * u2y
    rx, ry = float(v2.x) - float(v1.x), float(v2.y) - float(v1.y)
    wx, wy = v2x - v1x, v2y - v1y
    c12 = abs(u1x * u2x + u1y * u2y)
    s12 = abs(u1x * n2x + u1y * n2y)
    t_enter, t_exit = 0.0, h
    for ax, ay, r in (
        (u1x, u1y, hl1 + hl2 * c12 + hw2 * s12),
        (n1x, n1y, hw1 + hl2 * s12 + hw2 * c12),
        (u2x, u2y, hl1 * c12 + hw1 * s12 + hl2),
        (n2x, n2y, hl1 * s12 + hw1 * c12 + hw2),
    ):
        d0 = rx * ax + ry * ay
        dv = wx * ax + wy * ay
        if abs(dv) <= 1e-12:
            if abs(d0) > r:
                return h
            continue
        t0, t1 = (-r - d0) / dv, (r - d0) / dv
        if t0 > t1:
            t0, t1 = t1, t0
        t_enter = max(t_enter, t0)
        t_exit = min(t_exit, t1)
        if t_enter > t_exit:
            return h
    if t_enter <= 0.0:
        if rx * rx + ry * ry <= 1e-12:
            return 0.0
        return 0.0 if (rx * wx + ry * wy) < 0.0 else h
    return float(t_enter)


class _SimpleVehApi:
    def __init__(self, *, foes: tuple = (), active_ids: list[str] | None = None) -> None:
        self.foes = foes
        self.active_ids = active_ids or ["av_0"]
        self.speed_cmds: list[tuple[str, float]] = []

    def getIDList(self) -> list[str]:
        return list(self.active_ids)

    def getLeader(self, veh_id: str, dist: float):
        return None

    def getFollowSpeed(self, *args):
        return 13.89

    def getJunctionFoes(self, veh_id: str, dist: float):
        return self.foes

    def setSpeed(self, veh_id: str, speed: float) -> None:
        self.speed_cmds.append((veh_id, float(speed)))


class _SimpleConn:
    def __init__(self, veh_api: _SimpleVehApi) -> None:
        self.vehicle = veh_api


class TestSmoothFlowAndPerfParity(unittest.TestCase):
    def test_obb_ttc_circumcircle_broadphase_exact_parity(self) -> None:
        rng = np.random.default_rng(12345)
        for idx in range(500):
            # Mix close grazing, crossing, overlapping, and distant pairs
            scale = 8.0 if idx < 300 else 60.0
            v1 = VehicleState(
                "v1",
                float(rng.uniform(-scale, scale)),
                float(rng.uniform(-scale, scale)),
                speed=float(rng.uniform(0.0, 14.0)),
                angle_deg=float(rng.uniform(0.0, 360.0)),
                length=float(rng.uniform(1.6, 5.2)),
                width=float(rng.uniform(0.6, 2.2)),
            )
            v2 = VehicleState(
                "v2",
                float(rng.uniform(-scale, scale)),
                float(rng.uniform(-scale, scale)),
                speed=float(rng.uniform(0.0, 14.0)),
                angle_deg=float(rng.uniform(0.0, 360.0)),
                length=float(rng.uniform(1.6, 5.2)),
                width=float(rng.uniform(0.6, 2.2)),
            )
            for margin, horizon in ((0.0, 5.0), (0.30, 5.0), (0.50, 3.0)):
                fast = compute_obb_ttc(v1, v2, margin=margin, horizon=horizon)
                ref = _reference_obb_ttc_bruteforce(v1, v2, margin=margin, horizon=horizon)
                self.assertAlmostEqual(
                    fast,
                    ref,
                    places=11,
                    msg=f"Mismatch at idx={idx}, margin={margin}, horizon={horizon}: {fast} vs {ref}",
                )

    def test_snapshot_av_ttc_cache_exact_parity(self) -> None:
        vehs = {
            "av_0": VehicleState("av_0", 0.0, 0.0, speed=8.0, angle_deg=0.0, is_av=True),
            "av_1": VehicleState("av_1", 10.0, 15.0, speed=6.0, angle_deg=270.0, is_av=True),
            "bike_0": VehicleState("bike_0", -6.0, 14.0, speed=4.0, angle_deg=90.0, vclass="bicycle", length=1.8, width=0.65),
            "hdv_0": VehicleState("hdv_0", 0.0, -20.0, speed=7.0, angle_deg=0.0, vclass="passenger"),
        }
        snap_cached = SimSnapshot(sim_time=1.0, vehicles=vehs, av_ids=("av_0", "av_1"), cyclist_ids=("bike_0",))
        snap_cold = SimSnapshot(sim_time=1.0, vehicles=vehs, av_ids=("av_0", "av_1"), cyclist_ids=("bike_0",))

        tracker = MetricsTracker(ttc_threshold=3.0, ttc_horizon=5.0, ttc_margin=0.30)
        tracker.reset(expected_av_ids=("av_0", "av_1"), expected_cyclist_ids=("bike_0",))
        tracker.update(snap_cached)
        self.assertIn((0.30, 5.0), snap_cached._av_ttc_cache)

        rc = RewardCalculator(RewardConfig())
        for aid in ("av_0", "av_1"):
            t_cached = _agent_min_ttc(vehs[aid], snap_cached, 5.0, margin=0.30)
            t_cold = _agent_min_ttc(vehs[aid], snap_cold, 5.0, margin=0.30)
            self.assertAlmostEqual(t_cached, t_cold, places=12)
            r_cached = rc.compute_agent_reward(aid, snap_cached, prev_distance=0.0, update_state=False)
            r_cold = rc.compute_agent_reward(aid, snap_cold, prev_distance=0.0, update_state=False)
            self.assertAlmostEqual(r_cached.total, r_cold.total, places=12)
            self.assertAlmostEqual(r_cached.min_ttc, r_cold.min_ttc, places=12)

    def test_turn_entry_smooth_46m_ramp_eliminates_16m_cliff(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs/env/south_7a.yaml")
        cfg_v2["action"]["smooth_red_light"] = False
        cfg_v2["action"]["max_jerk_mps3"] = 0.0
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}
            for dist in (30.0, 20.0, 5.0):
                ego = VehicleState(
                    "av_0", 0.0, 0.0, speed=13.5, is_av=True,
                    dist_to_junction=dist, next_turn_intent=(1.0, 0.0, 0.0), allowed_speed=13.89,
                )
                veh_api = _SimpleVehApi()
                env._prev_cmd_accel.clear()
                env._apply_rl_substep_actions(_SimpleConn(veh_api), ["av_0"], {"av_0": 2}, {"av_0": ego}, mask, 0)
                expected = min(13.89, math.sqrt(5.5 * 5.5 + 2.0 * 1.8 * max(0.0, dist - 1.0)))
                self.assertAlmostEqual(veh_api.speed_cmds[-1][1], expected, places=5)
        finally:
            env.close()

    def test_section3_inbox_foe_dist_near_zero_unlocks_when_clear_blocks_when_in_path(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs/env/south_7a.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, angle_deg=0.0, is_av=True,
                road_id=":322634672_1", lane_id=":322634672_1_0", is_in_junction=True,
                dist_to_junction=0.0, allowed_speed=13.89,
            )
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Case 1 (OOD seed=75): stopped in-box foe at foe_dist=0.10m, clearly off to the side/rear -> UNLOCK (>0, <=3.0)
            side_foe = VehicleState(
                "hdv_2", -7.1, -1.2, speed=0.0, angle_deg=90.0, vclass="passenger",
                road_id=":322634672_6", lane_id=":322634672_6_0", is_in_junction=True,
            )
            api_clear = _SimpleVehApi(
                foes=(("hdv_2", 1.49, 0.10, 4.69, 3.30, ":322634672_1_0", ":322634672_6_0", True, False),)
            )
            env._apply_rl_substep_actions(_SimpleConn(api_clear), ["av_0"], {"av_0": 2}, {"av_0": ego, "hdv_2": side_foe}, mask, 0)
            self.assertGreater(api_clear.speed_cmds[-1][1], 0.0)
            self.assertLessEqual(api_clear.speed_cmds[-1][1], 3.0)

            # Case 2 (Hard seed=2072 guard): stopped in-box foe at foe_dist=0.10m DIRECTLY AHEAD -> MUST BLOCK (0.0 m/s)!
            env._prev_cmd_accel.clear()
            front_foe = VehicleState(
                "hdv_front", 0.0, 7.0, speed=0.0, angle_deg=90.0, vclass="passenger",
                road_id=":322634672_6", lane_id=":322634672_6_0", is_in_junction=True,
            )
            api_blk = _SimpleVehApi(
                foes=(("hdv_front", 1.49, 0.10, 4.69, 3.30, ":322634672_1_0", ":322634672_6_0", True, False),)
            )
            env._apply_rl_substep_actions(_SimpleConn(api_blk), ["av_0"], {"av_0": 2}, {"av_0": ego, "hdv_front": front_foe}, mask, 0)
            self.assertAlmostEqual(api_blk.speed_cmds[-1][1], 0.0, places=6)
        finally:
            env.close()

    def test_shield_layer1a_stopped_side_yielding_cyclist_unlocks_while_moving_cyclist_blocks(self) -> None:
        cfg = AlgoConfig(
            use_belief=True, belief_dim=18, use_shield=True,
            shield_motor_vehicle_gating=False, shield_hysteresis_steps=0,
        )
        shield = PreSamplingShield(cfg, obs_dim=92, num_actions=7, ego_dim=11, max_cyclists=4, max_vehicles=5)
        env_mask = np.ones((7,), dtype=bool)

        # Case 1 (Hard 2019/2029): AV turning left at 0 m/s inside junction; stopped cyclist waiting at (long=3.4, lat=4.2)
        obs_wait = np.zeros((92,), dtype=np.float32)
        obs_wait[0] = 0.0
        obs_wait[5] = 1.0  # in_junc
        obs_wait[6] = 1.0  # turn_l
        obs_wait[11] = 1.0
        obs_wait[12] = 3.4 / 60.0
        obs_wait[13] = 4.2 / 60.0
        obs_wait[14] = 0.0
        obs_wait[15] = 0.0
        obs_wait[16] = 1.0  # ttc=5.0
        obs_wait[17] = -0.40
        obs_wait[18] = -0.92
        shd_w, vis_w, _ = shield.evaluate_masks(obs_wait, env_mask)
        self.assertTrue(bool(vis_w[1] and shd_w[1]), "Stopped side-yielding cyclist must allow gentle ACT_ACCEL")
        self.assertFalse(bool(vis_w[2]), "ACT_STRONG_ACCEL should remain capped while clearing past side cyclist")

        # Case 2: Same position, but cyclist is MOVING laterally toward ego (c_dvlat = -3.0) -> MUST block ACT_ACCEL!
        obs_mov = obs_wait.copy()
        obs_mov[15] = -3.0 / 15.0
        shd_m, vis_m, _ = shield.evaluate_masks(obs_mov, env_mask)
        self.assertFalse(bool(vis_m[1] or shd_m[1]), "Moving crossing cyclist must still block ACT_ACCEL")
        self.assertTrue(bool(shd_m[4]))

        # Case 3 (seed=2055 t=28.7s guard): Straight-going AV inside junction passing stopped side bike at (long=6.7, lat=-4.9) -> NO emergency brake!
        obs_str = np.zeros((92,), dtype=np.float32)
        obs_str[0] = 3.0 / 13.89
        obs_str[5] = 1.0  # in_junc
        obs_str[7] = 1.0  # straight
        obs_str[11] = 1.0
        obs_str[12] = 6.7 / 60.0
        obs_str[13] = -4.9 / 60.0
        obs_str[14] = -3.0 / 15.0  # bike speed_y = 0.0
        obs_str[15] = 0.0
        obs_str[16] = 1.0  # ttc = 5.0
        shd_s, vis_s, _ = shield.evaluate_masks(obs_str, env_mask)
        self.assertTrue(bool(vis_s[0] and vis_s[1] and shd_s[1]), "Straight AV passing stopped side bike must not slam brake")

    def test_section3_inbox_braking_to_stop_outside_foe_allows_smooth_clearance(self) -> None:
        """Seed=2055 t=24s regression guard: an in-box AV must not freeze waiting for an outside foe already braking to a full stop."""
        cfg_v2 = load_config(REPO_ROOT / "configs/env/south_7a.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego = VehicleState(
                "av_0", 0.0, 0.0, speed=0.2, angle_deg=0.0, is_av=True,
                road_id=":321625749_7", lane_id=":321625749_7_0", is_in_junction=True,
                dist_to_junction=0.0, allowed_speed=13.89,
            )
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Case 1: Outside foe at 14.8m moving at 7.7 m/s braking at -3.1 m/s^2 (d_stop=9.56m < 13.3m) -> UNLOCK!
            braking_foe = VehicleState(
                "av_5", 14.8, 1.5, speed=7.7, angle_deg=270.0, accel=-3.1, vclass="passenger",
                road_id="93656334#6", lane_id="93656334#6_0", is_in_junction=False,
            )
            api_brk = _SimpleVehApi(
                foes=(("av_5", 1.5, 14.8, 4.7, 18.0, ":321625749_7_0", ":321625749_4_0", True, False),)
            )
            env._apply_rl_substep_actions(_SimpleConn(api_brk), ["av_0"], {"av_0": 2}, {"av_0": ego, "av_5": braking_foe}, mask, 0)
            self.assertGreater(api_brk.speed_cmds[-1][1], 0.2, "In-box AV must smoothly clear when outside foe is braking to stop")

            # Case 2: Same foe NOT braking (accel=0.0, constant 7.7 m/s) -> MUST still yield (0.0 m/s)!
            env._prev_cmd_accel.clear()
            cruising_foe = VehicleState(
                "av_5", 14.8, 1.5, speed=7.7, angle_deg=270.0, accel=0.0, vclass="passenger",
                road_id="93656334#6", lane_id="93656334#6_0", is_in_junction=False,
            )
            api_cru = _SimpleVehApi(
                foes=(("av_5", 1.5, 14.8, 4.7, 18.0, ":321625749_7_0", ":321625749_4_0", True, False),)
            )
            env._apply_rl_substep_actions(_SimpleConn(api_cru), ["av_0"], {"av_0": 2}, {"av_0": ego, "av_5": cruising_foe}, mask, 0)
            self.assertAlmostEqual(api_cru.speed_cmds[-1][1], 0.0, places=6)
        finally:
            env.close()

    def test_section2b_dont_block_the_box_holds_at_stopline_when_red_leader_in_box(self) -> None:
        """Seed=2055 t=18s guard: hold behind stop line instead of blocking median when exit TLS is RED and motorized leader is stopped inside box."""
        cfg_v2 = load_config(REPO_ROOT / "configs/env/south_7a.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}
            ego_red = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, is_av=True,
                is_in_junction=False, dist_to_junction=1.5,
                tls_is_green_or_none=False, tls_dist=25.0,
                allowed_speed=13.89, leader_gap=16.0,
            )
            ego_red._leader_id = "hdv_13"
            ldr_box = VehicleState(
                "hdv_13", 0.0, 16.0, speed=0.1, vclass="passenger",
                road_id=":321625749_3", lane_id=":321625749_3_0", is_in_junction=True,
            )
            api_hold = _SimpleVehApi()
            env._apply_rl_substep_actions(_SimpleConn(api_hold), ["av_0"], {"av_0": 2}, {"av_0": ego_red, "hdv_13": ldr_box}, mask, 0)
            self.assertAlmostEqual(api_hold.speed_cmds[-1][1], 0.0, places=6, msg="Must hold at stop line when exit TLS is red and leader is stopped in box")

            # Once exit TLS turns GREEN, AV must release cleanly
            env._prev_cmd_accel.clear()
            ego_green = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, is_av=True,
                is_in_junction=False, dist_to_junction=1.5,
                tls_is_green_or_none=True, tls_dist=25.0,
                allowed_speed=13.89, leader_gap=16.0,
            )
            ego_green._leader_id = "hdv_13"
            api_go = _SimpleVehApi()
            env._apply_rl_substep_actions(_SimpleConn(api_go), ["av_0"], {"av_0": 2}, {"av_0": ego_green, "hdv_13": ldr_box}, mask, 0)
            self.assertGreater(api_go.speed_cmds[-1][1], 0.0, msg="Must release once exit TLS turns green")

            # Zero cyclist privilege: bicycle leader in box must NEVER trigger Section 2b
            env._prev_cmd_accel.clear()
            ego_bike_ldr = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, is_av=True,
                is_in_junction=False, dist_to_junction=1.5,
                tls_is_green_or_none=False, tls_dist=25.0,
                allowed_speed=13.89, leader_gap=16.0,
            )
            ego_bike_ldr._leader_id = "bike_0"
            bike_box = VehicleState(
                "bike_0", 0.0, 16.0, speed=0.1, vclass="bicycle",
                road_id=":321625749_3", lane_id=":321625749_3_0", is_in_junction=True,
            )
            api_bike = _SimpleVehApi()
            env._apply_rl_substep_actions(_SimpleConn(api_bike), ["av_0"], {"av_0": 2}, {"av_0": ego_bike_ldr, "bike_0": bike_box}, mask, 0)
            self.assertGreater(api_bike.speed_cmds[-1][1], 0.0, msg="Section 2b must strictly ignore bicycle leaders (zero cyclist privilege)")
        finally:
            env.close()

    def test_entity_attn_fast_forward_exact_parity(self) -> None:
        """Direct matmul EntityAttnEncoder.forward must match nn.MultiheadAttention to <1e-5."""
        import torch
        from marl_decision.algos.networks import EntityAttnEncoder

        torch.manual_seed(42)
        enc = EntityAttnEncoder(92, ego_dim=11, max_cyclists=4, max_vehicles=5, embed_dim=48, num_heads=4)
        enc.eval()
        x = torch.randn(12, 92)
        x[:, 11 + 2 * 9] = 0.0
        x[0, 11:] = 0.0  # all-empty row
        with torch.no_grad():
            out_fast, attn_fast = enc(x, return_attn=True)
            out_fast_no_attn = enc(x, return_attn=False)
            self.assertLess((out_fast - out_fast_no_attn).abs().max().item(), 1e-6)

            ego = x[:, :11]
            cyc = x[:, 11:47].reshape(12, 4, 9)
            veh = x[:, 47:92].reshape(12, 5, 9)
            kpm = torch.cat([cyc[:, :, 0] <= 0.05, veh[:, :, 0] <= 0.05], dim=1)
            ae = kpm.all(dim=1)
            kpm_ref = kpm.clone()
            kpm_ref[ae, 0] = False
            kv = torch.cat(
                [enc.cyc_proj(cyc) + enc.type_emb[0].view(1, 1, -1), enc.veh_proj(veh) + enc.type_emb[1].view(1, 1, -1)],
                dim=1,
            )
            q = enc.ego_proj(ego).unsqueeze(1)
            ctx, aw = enc.attn(q, kv, kv, key_padding_mask=kpm_ref, need_weights=True, average_attn_weights=True)
            ctx = torch.where(ae.unsqueeze(1), torch.zeros_like(ctx.squeeze(1)), ctx.squeeze(1))
            aw = torch.where(ae.unsqueeze(1), torch.zeros_like(aw.squeeze(1)), aw.squeeze(1))
            out_ref = enc.out_norm(torch.cat([q.squeeze(1), ctx], dim=-1))

            self.assertLess((out_fast - out_ref).abs().max().item(), 1e-5)
            self.assertLess((attn_fast - aw).abs().max().item(), 1e-5)

    def test_visibility_cache_belief_target_exact_parity(self) -> None:
        """SimSnapshot._cyc_vis_cache populated by build_all_obs must yield bit-exact belief targets."""
        from marl_decision.envs.observation import ObservationBuilder, ObservationConfig
        from marl_decision.envs.visibility import compute_polar_hidden_belief_target

        snap_cached = SimSnapshot(
            sim_time=10.0,
            vehicles={
                "av_0": VehicleState("av_0", 0.0, 0.0, speed=8.0, angle_deg=0.0, is_av=True),
                "hdv_0": VehicleState("hdv_0", 3.0, 10.0, speed=5.0, angle_deg=0.0, length=6.0, width=2.2, vclass="passenger"),
                "bike_hidden": VehicleState("bike_hidden", 5.5, 19.0, speed=4.0, angle_deg=270.0, length=1.8, width=0.65, vclass="bicycle"),
                "bike_vis": VehicleState("bike_vis", -6.0, 12.0, speed=4.0, angle_deg=90.0, length=1.8, width=0.65, vclass="bicycle"),
            },
        )
        snap_cold = SimSnapshot(sim_time=10.0, vehicles=dict(snap_cached.vehicles))
        builder = ObservationBuilder(ObservationConfig(cyclist_los_occlusion=True, perception_range=60.0))
        builder.build_all_obs(snap_cached, ["av_0"])
        self.assertTrue(bool(snap_cached._cyc_vis_cache))
        t_cached = compute_polar_hidden_belief_target(snap_cached, "av_0", perception_range=60.0)
        t_cold = compute_polar_hidden_belief_target(snap_cold, "av_0", perception_range=60.0)
        np.testing.assert_array_equal(t_cached, t_cold)
        self.assertGreater(float(t_cached.sum()), 0.0, "Hidden cyclist should populate a polar belief target cell")

    def test_shield_2d_cpa_perpendicular_cyclist_and_occlusion_hold(self) -> None:
        """2D CPA moderates speed for fast perpendicular cyclists (seed=2053) and occlusion hold prevents blind STRONG_ACCEL (seed=2086)."""
        cfg = AlgoConfig(
            use_belief=True, belief_dim=18, use_shield=True,
            shield_motor_vehicle_gating=False, shield_hysteresis_steps=1,
            shield_default_tau0=0.32, shield_default_tau1=0.16,
        )
        shield = PreSamplingShield(cfg, obs_dim=92, num_actions=7, ego_dim=11, max_cyclists=4, max_vehicles=5)
        env_mask = np.ones((7,), dtype=bool)

        # Case 1 (seed=2053): AV at 13.8 m/s, fast perpendicular cyclist 28m ahead & 18.5m right (dist=33.6m) closing left at 7.4 m/s
        obs_cpa = np.zeros((92,), dtype=np.float32)
        obs_cpa[0] = 13.8 / 13.89
        obs_cpa[4] = 15.0 / 60.0
        obs_cpa[11] = 1.0
        obs_cpa[12] = 28.0 / 60.0
        obs_cpa[13] = -18.5 / 60.0
        obs_cpa[14] = -13.8 / 15.0  # vy_c = 0.0
        obs_cpa[15] = 7.4 / 15.0    # closing laterally toward ego (+c_dvlat while c_lat < 0)
        obs_cpa[16] = 1.0           # constant-vel OBB ttc = 5.0
        shd_cpa, vis_cpa, _ = shield.evaluate_masks(obs_cpa, env_mask)
        self.assertFalse(bool(vis_cpa[2] or vis_cpa[1]), "2D CPA must proactively moderate speed for fast perpendicular cyclist")

        # Case 2: Same position, but cyclist moving AWAY laterally (c_dvlat = -7.4) -> must NOT trigger
        obs_away = obs_cpa.copy()
        obs_away[15] = -7.4 / 15.0
        shd_away, vis_away, _ = shield.evaluate_masks(obs_away, env_mask)
        self.assertTrue(bool(vis_away[2] and shd_away[2]), "Receding perpendicular cyclist must not trigger 2D CPA")

        # Case 3 (seed=2086): Visible cyclist threat disappears behind occluder while front_mid belief >= tau1
        shield.reset_hysteresis()
        obs_vis = np.zeros((92,), dtype=np.float32)
        obs_vis[0] = 5.0 / 13.89
        obs_vis[4] = 5.0 / 60.0
        obs_vis[11] = 1.0
        obs_vis[12] = 10.0 / 60.0
        obs_vis[13] = 2.0 / 60.0
        obs_vis[16] = 1.5 / 5.0
        bel_alert = np.zeros((18,), dtype=np.float32)
        bel_alert[6] = 0.23  # front_mid >= tau1 (0.16)
        shield.evaluate_masks(obs_vis, env_mask, belief_probs=bel_alert, agent_ids=["av_5"])
        # Step 2: cyclist occluded (obs_occ has no visible cyclist) -> hold_rem=1 -> held
        obs_occ = np.zeros((92,), dtype=np.float32)
        obs_occ[0] = 4.2 / 13.89
        obs_occ[4] = 2.0 / 60.0
        shield.evaluate_masks(obs_occ, env_mask, belief_probs=bel_alert, agent_ids=["av_5"])
        # Step 3: hold_rem=0, still occluded with front_mid belief=0.23 >= tau1 -> must still block STRONG_ACCEL/ACCEL!
        shd_occ, _, _ = shield.evaluate_masks(obs_occ, env_mask, belief_probs=bel_alert, agent_ids=["av_5"])
        self.assertFalse(bool(shd_occ[2] or shd_occ[1]), "Belief-assisted occlusion hold must block blind acceleration while front belief >= tau1")
        self.assertTrue(bool(shd_occ[0] and shd_occ[3]), "Should still allow smooth KEEP/DECEL without freezing")

    def test_seed2057_anti_midblock_stall_parallel_bike_and_stopped_right_turn(self) -> None:
        """Seed=2057 & 2046 guards: no mid-block open-road dead stop, no stopped far-side right-turn freeze, no parallel bike-lane phantom slam, and high-speed occluded-junction moderation."""
        cfg = AlgoConfig(
            use_belief=True, belief_dim=18, use_shield=True,
            shield_motor_vehicle_gating=False, shield_hysteresis_steps=0,
            shield_default_tau0=0.32, shield_default_tau1=0.16,
        )
        shield = PreSamplingShield(cfg, obs_dim=92, num_actions=7, ego_dim=11, max_cyclists=4, max_vehicles=5)
        env_mask = np.ones((7,), dtype=bool)

        # Case 1 (seed=2057 av_9): Stopped mid-block 47.7m from next junction & 51m from red light, wide open road -> must force pull-away (block KEEP/DECEL/YIELD_STOP, allow ACCEL)
        obs_mb = np.zeros((92,), dtype=np.float32)
        obs_mb[0] = 0.0
        obs_mb[4] = 47.7 / 60.0
        obs_mb[9] = 51.0 / 60.0
        obs_mb[10] = 0.0  # red light 51m away
        shd_mb, _, _ = shield.evaluate_masks(obs_mb, env_mask)
        self.assertTrue(bool(shd_mb[1] and shd_mb[2]), "Mid-block open road must allow ACCEL/STRONG_ACCEL")
        self.assertFalse(bool(shd_mb[0] or shd_mb[3] or shd_mb[4]), "Mid-block open road must prevent illegal dead parking 51m before red light")

        # Case 2 (seed=2057 av_7): Right turn at green stop line (dist_junc=0.6m) with completely stopped bike 5.9m to right -> must allow smooth ACCEL (no 21s freeze!)
        obs_av7 = np.zeros((92,), dtype=np.float32)
        obs_av7[0] = 0.0
        obs_av7[4] = 0.6 / 60.0
        obs_av7[8] = 1.0  # turn_r
        obs_av7[9] = 9.5 / 60.0
        obs_av7[10] = 1.0  # green
        obs_av7[11] = 1.0
        obs_av7[12] = 4.1 / 60.0
        obs_av7[13] = -5.9 / 60.0
        obs_av7[16] = 1.0  # ttc=5.0
        obs_av7[17] = 1.0  # parallel heading
        shd_7, vis_7, _ = shield.evaluate_masks(obs_av7, env_mask)
        self.assertTrue(bool(vis_7[1] and shd_7[1]), "Stopped far-side cyclist at red light must not freeze right-turning AV")

        # Case 3 (seed=2057 av_0): Straight at 10 m/s with parallel bike in adjacent bike lane (lat=-3.5m, dvt=0.1, cos=1.0) -> must NOT slam YIELD_STOP
        obs_par = np.zeros((92,), dtype=np.float32)
        obs_par[0] = 10.0 / 13.89
        obs_par[4] = 12.0 / 60.0
        obs_par[7] = 1.0  # straight
        obs_par[11] = 1.0
        obs_par[12] = 6.0 / 60.0
        obs_par[13] = -3.5 / 60.0
        obs_par[14] = -4.5 / 15.0  # bike at 5.5 m/s same dir
        obs_par[15] = 0.1 / 15.0   # parallel
        obs_par[16] = 1.0          # ttc=5.0
        obs_par[17] = 1.0          # cos_dt=1.0
        obs_par[18] = 0.0          # sin_dt=0.0
        shd_par, vis_par, _ = shield.evaluate_masks(obs_par, env_mask)
        self.assertTrue(bool(vis_par[0] and vis_par[1] and shd_par[1]), "Parallel bike-lane cyclist must not cause straightaway phantom slam")

        # Case 4 (seed=2046 av_5): High-speed (11 m/s) approach to occluded junction (dJ=11m) with elevated front_mid belief (0.22) -> must moderate speed!
        obs_occ_fast = np.zeros((92,), dtype=np.float32)
        obs_occ_fast[0] = 11.0 / 13.89
        obs_occ_fast[4] = 11.0 / 60.0
        obs_occ_fast[7] = 1.0
        obs_occ_fast[47] = 1.0          # occluder vehicle within 35m
        obs_occ_fast[48] = 12.0 / 60.0
        obs_occ_fast[49] = 3.5 / 60.0
        bel_22 = np.zeros((18,), dtype=np.float32)
        bel_22[6] = 0.22
        shield.tau0_by_region["front_mid"] = 0.58
        shield.tau1_by_region["front_mid"] = 0.26
        shd_of, _, bel_of = shield.evaluate_masks(obs_occ_fast, env_mask, belief_probs=bel_22)
        self.assertFalse(bool(bel_of[0] or bel_of[1] or bel_of[2] or shd_of[1]), "High-speed occluded junction with front_mid=0.22 must moderate speed")
        self.assertTrue(bool(shd_of[4]))

    def test_multi_edge_turn_pocket_46m_ramp_prevents_high_speed_turn_entry(self) -> None:
        """Seed=2064 regression guard: short OSM turn-pocket split edges (<46m) ahead of a 90-deg turn MUST engage the smooth 46m turn-entry speed ramp."""
        from types import SimpleNamespace
        from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
        from marl_decision.envs.observation import VehicleState
        from marl_decision.utils.config import load_config

        cfg = load_config(REPO_ROOT / "configs" / "env" / "south_7a.yaml")
        cfg["action"]["smooth_red_light"] = False
        cfg["action"]["max_jerk_mps3"] = 0.0
        env = AVCyclistParallelEnv(cfg, backend="libsumo")

        class _FakeStaticCache:
            edge_lengths = {"e0": 35.0, "e_split": 4.8, "e_pocket": 7.4, "e_turn": 20.0}

            def get_conn_dir(self, fe: str, te: str) -> str:
                return "l" if (fe == "e_pocket" and te == "e_turn") else "s"

        env._net = object()
        env._snapshot_static_cache = _FakeStaticCache()  # type: ignore[assignment]

        # Ego is 10m from end of e0 -> total dist to left turn at end of e_pocket is 10 + 4.8 + 7.4 = 22.2m,
        # while next_turn_intent still reads STRAIGHT because e_pocket is >= 5m long.
        veh = VehicleState(
            veh_id="av_4",
            x=0.0,
            y=0.0,
            speed=13.89,
            angle_deg=0.0,
            is_av=True,
            road_id="e0",
            lane_id="e0_0",
            lane_pos=25.0,
            lane_length=35.0,
            dist_to_junction=10.0,
            is_in_junction=False,
            next_turn_intent=(0.0, 1.0, 0.0),
            allowed_speed=13.89,
            route=("e0", "e_split", "e_pocket", "e_turn"),
            route_index=0,
        )
        fake_conn = SimpleNamespace(vehicle=SimpleNamespace())
        v_cap = env._motorized_safe_speed_cap(fake_conn, "av_4", veh, {"av_4": veh})
        expected = math.sqrt(5.5 * 5.5 + 2.0 * 1.8 * (22.2 - 1.0))
        self.assertAlmostEqual(v_cap, expected, places=3)
        self.assertLess(v_cap, 10.5, "Must ramp down smoothly before short OSM turn pocket")


if __name__ == "__main__":
    unittest.main()
