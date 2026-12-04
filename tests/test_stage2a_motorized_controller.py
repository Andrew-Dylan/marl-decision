"""Stage 2A unit tests: non-privileged motorized-only low-level speed/priority controller."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import SimSnapshot, VehicleState
from marl_decision.envs.static_row import build_static_junction_row_table
from marl_decision.utils.config import load_config


class _MockVehApi:
    def __init__(
        self,
        *,
        leader: tuple[str, float] | None = None,
        follow_speed: float = 13.89,
        foes: tuple[tuple[object, ...], ...] = (),
    ) -> None:
        self._leader = leader
        self._follow_speed = float(follow_speed)
        self._foes = foes
        self.speed_cmds: list[tuple[str, float]] = []
        self.speed_mode_cmds: list[tuple[str, int]] = []

    def getIDList(self) -> list[str]:
        return ["av_0", "av_5"]

    def getLeader(self, vid: str, dist: float) -> tuple[str, float] | None:
        return self._leader

    def getFollowSpeed(
        self,
        vid: str,
        speed: float,
        gap: float,
        leader_speed: float,
        leader_max_decel: float,
        leader_id: str,
    ) -> float:
        return self._follow_speed

    def getJunctionFoes(self, vid: str, dist: float) -> tuple[tuple[object, ...], ...]:
        return self._foes

    def setSpeed(self, vid: str, speed: float) -> None:
        self.speed_cmds.append((vid, float(speed)))

    def setSpeedMode(self, vid: str, mode: int) -> None:
        self.speed_mode_cmds.append((vid, int(mode)))

    def changeLane(self, vid: str, lane_idx: int, duration: float) -> None:
        pass


class _MockConn:
    def __init__(self, veh_api: _MockVehApi) -> None:
        self.vehicle = veh_api


class TestStage2AMotorizedController(unittest.TestCase):
    def test_v1_off_v2_on_config_parity(self) -> None:
        for tier in ("easy", "medium", "hard"):
            cfg_v1 = load_config(REPO_ROOT / f"configs/env/utbm_{tier}.yaml")
            env_v1 = AVCyclistParallelEnv(cfg_v1, backend="libsumo", control_mode="rl")
            try:
                self.assertFalse(env_v1.motorized_row_guard)
                self.assertAlmostEqual(env_v1.smooth_accel_alpha, 1.0, places=6)
            finally:
                env_v1.close()

            cfg_v2 = load_config(REPO_ROOT / f"configs/env/utbm_{tier}_v2.yaml")
            env_v2 = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
            try:
                self.assertTrue(env_v2.motorized_row_guard)
                self.assertLess(env_v2.smooth_accel_alpha, 1.0)
            finally:
                env_v2.close()

    def test_minor_yields_to_major_and_major_never_falsely_stops(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego = VehicleState(
                "av_0", 0.0, 0.0, speed=8.0, is_av=True, dist_to_junction=4.0, allowed_speed=13.89
            )
            major_hdv = VehicleState("hdv_1", 10.0, 4.0, speed=9.0, vclass="passenger")
            vehicles = {"av_0": ego, "hdv_1": major_hdv}
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Case 1: Minor arm (egoMustYield=True) approaching stop line with active major foe -> MUST cap speed!
            veh_minor = _MockVehApi(
                foes=(("hdv_1", 4.0, 10.0, 12.0, 18.0, ":j_0_0", ":j_1_0", True, False),)
            )
            env._apply_rl_substep_actions(_MockConn(veh_minor), ["av_0"], {"av_0": 2}, vehicles, mask, 0)
            expected_cap = math.sqrt(2.0 * 2.6 * (4.0 - 1.5))
            self.assertLessEqual(veh_minor.speed_cmds[-1][1], expected_cap + 1e-6)
            self.assertLess(veh_minor.speed_cmds[-1][1], 5.0)

            # Case 2: Major arm (egoMustYield=False) with waiting minor foe outside box -> NEVER falsely stops!
            env._prev_cmd_accel.clear()
            minor_hdv = VehicleState("hdv_1", 10.0, 4.0, speed=0.0, vclass="passenger", is_in_junction=False)
            veh_major = _MockVehApi(
                foes=(("hdv_1", 4.0, 3.0, 12.0, 11.0, ":j_1_0", ":j_0_0", False, True),)
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_major), ["av_0"], {"av_0": 2}, {"av_0": ego, "hdv_1": minor_hdv}, mask, 0
            )
            self.assertAlmostEqual(veh_major.speed_cmds[-1][1], 8.0 + 2.5 * 0.1, places=6)
        finally:
            env.close()

    def test_major_yields_to_in_junction_clearing_foe_not_waiting_minor(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego = VehicleState(
                "av_0", 0.0, 0.0, speed=8.0, is_av=True, dist_to_junction=4.0, allowed_speed=13.89
            )
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Boundary 1: major + fv.is_in_junction=True + foe_speed=6.0 + foe_dist=0.0 -> MUST cap!
            clearing_hdv = VehicleState(
                "hdv_2", 0.0, 4.0, speed=6.0, vclass="passenger", is_in_junction=True
            )
            veh_clear = _MockVehApi(
                foes=(("hdv_2", 4.0, 0.0, 12.0, 4.0, ":j_1_0", ":j_2_0", False, True),)
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_clear), ["av_0"], {"av_0": 2}, {"av_0": ego, "hdv_2": clearing_hdv}, mask, 0
            )
            expected_cap = math.sqrt(2.0 * 3.0 * (4.0 - 1.5))
            self.assertLessEqual(veh_clear.speed_cmds[-1][1], expected_cap + 1e-6)
            self.assertLess(veh_clear.speed_cmds[-1][1], 5.0)

            # Boundary 2: major + fv.is_in_junction=False + foe_speed=0.0 + foe_dist=0.0 -> MUST NOT cap!
            env._prev_cmd_accel.clear()
            waiting_minor = VehicleState(
                "hdv_3", 2.0, 4.0, speed=0.0, vclass="passenger", is_in_junction=False
            )
            veh_wait = _MockVehApi(
                foes=(("hdv_3", 4.0, 0.0, 12.0, 4.0, ":j_1_0", ":j_3_0", False, True),)
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_wait), ["av_0"], {"av_0": 2}, {"av_0": ego, "hdv_3": waiting_minor}, mask, 0
            )
            self.assertAlmostEqual(veh_wait.speed_cmds[-1][1], 8.0 + 2.5 * 0.1, places=6)
        finally:
            env.close()

    def test_motorized_leader_car_following_prevents_rear_end(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego = VehicleState("av_0", 0.0, 0.0, speed=9.0, is_av=True, allowed_speed=13.89)
            leader = VehicleState("hdv_0", 0.0, 10.0, speed=2.0, vclass="passenger")
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}
            veh_api = _MockVehApi(leader=("hdv_0", 3.5), follow_speed=2.4)
            env._apply_rl_substep_actions(
                _MockConn(veh_api), ["av_0"], {"av_0": 2}, {"av_0": ego, "hdv_0": leader}, mask, 0
            )
            self.assertAlmostEqual(veh_api.speed_cmds[-1][1], 2.4, places=6)
        finally:
            env.close()

    def test_zero_cyclist_privilege_for_leader_and_junction_foes(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego = VehicleState(
                "av_0", 0.0, 0.0, speed=8.0, is_av=True, dist_to_junction=4.0, allowed_speed=13.89
            )
            bike = VehicleState("bike_0", 2.0, 4.0, speed=4.0, vclass="bicycle")
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Even if SUMO reports bike_0 as close leader (follow_speed=0.0) AND junction foe
            # with egoMustYield=True, 2A MUST ignore vclass=='bicycle' completely!
            veh_api = _MockVehApi(
                leader=("bike_0", 1.0),
                follow_speed=0.0,
                foes=(("bike_0", 4.0, 1.0, 10.0, 5.0, ":j_0_0", ":j_b_0", True, False),),
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_api), ["av_0"], {"av_0": 2}, {"av_0": ego, "bike_0": bike}, mask, 0
            )
            self.assertAlmostEqual(veh_api.speed_cmds[-1][1], 8.0 + 2.5 * 0.1, places=6)
        finally:
            env.close()

    def test_strictly_speed_lowering_never_overrides_yield_stop_or_decel(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego = VehicleState("av_0", 0.0, 0.0, speed=6.0, is_av=True, allowed_speed=13.89)
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}
            veh_api = _MockVehApi()

            # Prime with strong_accel (+2.5 m/s^2)
            env._apply_rl_substep_actions(_MockConn(veh_api), ["av_0"], {"av_0": 2}, {"av_0": ego}, mask, 0)
            # Immediate yield_stop (-3.5 m/s^2) MUST execute at full braking authority (no lag!)
            env._apply_rl_substep_actions(_MockConn(veh_api), ["av_0"], {"av_0": 4}, {"av_0": ego}, mask, 0)
            self.assertAlmostEqual(veh_api.speed_cmds[-1][1], 6.0 - 3.5 * 0.1, places=6)

            # Prime again with strong_accel, then decel (-1.0 m/s^2): smoothing MUST NOT weaken decel!
            env._prev_cmd_accel["av_0"] = 2.5
            env._apply_rl_substep_actions(_MockConn(veh_api), ["av_0"], {"av_0": 3}, {"av_0": ego}, mask, 0)
            self.assertLessEqual(veh_api.speed_cmds[-1][1], 6.0 - 1.0 * 0.1 + 1e-6)

            # Keep (0 m/s^2) after positive accel MUST NOT accelerate above v0!
            env._prev_cmd_accel["av_0"] = 2.5
            env._apply_rl_substep_actions(_MockConn(veh_api), ["av_0"], {"av_0": 0}, {"av_0": ego}, mask, 0)
            self.assertLessEqual(veh_api.speed_cmds[-1][1], 6.0 + 1e-6)
        finally:
            env.close()

    def test_turn_entry_lookahead_smooth_speed_ramp(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego_turn = VehicleState(
                "av_0",
                0.0,
                0.0,
                speed=11.0,
                is_av=True,
                dist_to_junction=5.0,
                next_turn_intent=(1.0, 0.0, 0.0),
                allowed_speed=13.89,
            )
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}
            veh_api = _MockVehApi()
            env._apply_rl_substep_actions(_MockConn(veh_api), ["av_0"], {"av_0": 2}, {"av_0": ego_turn}, mask, 0)
            expected = math.sqrt(5.5 * 5.5 + 2.0 * 1.8 * (5.0 - 1.0))
            self.assertAlmostEqual(veh_api.speed_cmds[-1][1], expected, places=5)
        finally:
            env.close()

    def test_2a1_junction_box_occupancy_fallback_and_zero_cyclist_privilege(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego = VehicleState(
                "av_5",
                0.0,
                0.0,
                speed=10.0,
                angle_deg=0.0,
                is_av=True,
                dist_to_junction=5.0,
                allowed_speed=13.89,
            )
            mask = {"av_5": np.array([True, True, True, True, True, False, False], dtype=bool)}
            veh_api = _MockVehApi(foes=())  # getJunctionFoes is EMPTY!

            # 1. Motorized HDV stopped inside junction box (:321625750_0) ahead -> MUST cap!
            hdv_in_box = VehicleState(
                "hdv_18",
                0.5,
                8.0,
                speed=0.0,
                angle_deg=90.0,
                vclass="passenger",
                road_id=":321625750_0",
                is_in_junction=True,
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_api), ["av_5"], {"av_5": 2}, {"av_5": ego, "hdv_18": hdv_in_box}, mask, 0
            )
            self.assertLess(veh_api.speed_cmds[-1][1], 10.0)

            # 2. Same exact position with vclass == 'bicycle' -> MUST NOT cap (zero cyclist privilege)!
            env._prev_cmd_accel.clear()
            bike_in_box = VehicleState(
                "bike_0",
                0.5,
                8.0,
                speed=0.0,
                angle_deg=90.0,
                vclass="bicycle",
                road_id=":321625750_0",
                is_in_junction=True,
            )
            veh_api_b = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api_b), ["av_5"], {"av_5": 2}, {"av_5": ego, "bike_0": bike_in_box}, mask, 0
            )
            self.assertAlmostEqual(veh_api_b.speed_cmds[-1][1], 10.0 + 2.5 * 0.1, places=6)

            # 3. Parallel same-direction adjacent-lane motorized vehicle -> MUST NOT falsely stop!
            env._prev_cmd_accel.clear()
            adj_hdv = VehicleState(
                "hdv_adj",
                3.2,
                6.0,
                speed=9.0,
                angle_deg=0.0,
                vclass="passenger",
                is_in_junction=True,
            )
            veh_api_adj = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api_adj), ["av_5"], {"av_5": 2}, {"av_5": ego, "hdv_adj": adj_hdv}, mask, 0
            )
            self.assertAlmostEqual(veh_api_adj.speed_cmds[-1][1], 10.0 + 2.5 * 0.1, places=6)

            # 4. Motorized vehicle outside junction box (is_in_junction=False, stopped minor on side) -> MUST NOT cap!
            env._prev_cmd_accel.clear()
            outside_hdv = VehicleState(
                "hdv_out",
                4.0,
                8.0,
                speed=0.0,
                angle_deg=90.0,
                vclass="passenger",
                is_in_junction=False,
            )
            veh_api_out = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api_out), ["av_5"], {"av_5": 2}, {"av_5": ego, "hdv_out": outside_hdv}, mask, 0
            )
            self.assertAlmostEqual(veh_api_out.speed_cmds[-1][1], 10.0 + 2.5 * 0.1, places=6)

            # 5. Normal car-following + side box vehicle -> smooth cap never weakens follow_speed (no rear-end)
            env._prev_cmd_accel.clear()
            leader_hdv = VehicleState("hdv_ldr", 0.0, 12.0, speed=5.0, angle_deg=0.0, vclass="passenger")
            side_box_hdv = VehicleState(
                "hdv_side", 2.0, 9.0, speed=1.0, angle_deg=270.0, vclass="passenger", is_in_junction=True
            )
            veh_api_both = _MockVehApi(leader=("hdv_ldr", 6.0), follow_speed=6.5, foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api_both),
                ["av_5"],
                {"av_5": 2},
                {"av_5": ego, "hdv_ldr": leader_hdv, "hdv_side": side_box_hdv},
                mask,
                0,
            )
            self.assertLessEqual(veh_api_both.speed_cmds[-1][1], 6.5 + 1e-6)
            self.assertGreater(veh_api_both.speed_cmds[-1][1], 0.0)  # smooth ramp, no abrupt setSpeed(0)
        finally:
            env.close()

    def test_2a2_static_request_index_uses_intlanes_order(self) -> None:
        """Rule 1: request index MUST use intLanes.index(via_lane), never numeric suffix."""
        row = build_static_junction_row_table(REPO_ROOT / "maps/utbm/utbm_2int.net.xml")

        # 322634672: _5_0 major straight (response empty), _6_0 minor left (response non-empty),
        # _16_0 is at intLanes index 7 (NOT 16!).
        l5 = row.get_link_by_via(":322634672_5_0")
        l6 = row.get_link_by_via(":322634672_6_0")
        l16 = row.get_link_by_via(":322634672_16_0")
        self.assertIsNotNone(l5)
        self.assertIsNotNone(l6)
        self.assertIsNotNone(l16)
        assert l5 is not None and l6 is not None and l16 is not None
        self.assertEqual(l5.link_index, 5)
        self.assertEqual(l5.resp_indices, frozenset())
        self.assertEqual(l6.link_index, 6)
        self.assertEqual(l6.resp_indices, frozenset({12, 13}))
        self.assertEqual(l16.link_index, 7)
        self.assertIn(13, l16.resp_indices)

        # 321625749 _4_1 -> index 5 (major straight, resp empty); 321625750 _1_1 -> index 2 (major straight)
        sw1 = row.get_link_by_via(":321625749_4_1")
        sw2 = row.get_link_by_via(":321625750_1_1")
        self.assertIsNotNone(sw1)
        self.assertIsNotNone(sw2)
        assert sw1 is not None and sw2 is not None
        self.assertEqual(sw1.link_index, 5)
        self.assertEqual(sw1.resp_indices, frozenset())
        self.assertEqual(sw2.link_index, 2)
        self.assertEqual(sw2.resp_indices, frozenset())

    def test_2a2_blindspot_a_short_edge_overhang_cap_and_zero_cyclist_privilege(self) -> None:
        """Rule 3: 0.2m short connector (29278782/-29278782) with lane_pos<length MUST cap motorized, never bicycle or long-edge start."""
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            env._ensure_network_loaded()
            assert env._static_row is not None

            # Verify overhang predicate on 29278782, -29278782, and normal long edge 93656334#6
            short_a = VehicleState(
                "hdv_4", 0.0, 0.0, speed=0.0, road_id="29278782", lane_id="29278782_0",
                lane_pos=0.1, lane_length=0.2, length=4.5, is_in_junction=False,
            )
            short_b = VehicleState(
                "hdv_0", 0.0, 0.0, speed=0.0, road_id="-29278782", lane_id="-29278782_0",
                lane_pos=0.1, lane_length=0.2, length=4.5, is_in_junction=False,
            )
            long_start = VehicleState(
                "hdv_long", 0.0, 0.0, speed=0.0, road_id="93656334#6", lane_id="93656334#6_1",
                lane_pos=0.1, lane_length=10.58, length=4.5, is_in_junction=False,
            )
            self.assertTrue(env._static_row.is_tail_in_upstream_junction(short_a))
            self.assertTrue(env._static_row.is_tail_in_upstream_junction(short_b))
            self.assertFalse(env._static_row.is_tail_in_upstream_junction(long_start))

            # Reproduce seed=33 geometry: ego on 93656334#6_1 approaching 321625749, hdv_4 stopped on 29278782_0
            # (is_in_junction=False, getJunctionFoes=(), rlong~11.5m, rlat~2.3m, angle 81 vs 33) -> MUST cap!
            ego = VehicleState(
                "av_0", 0.0, 0.0, speed=6.5, angle_deg=81.3, is_av=True,
                road_id="93656334#6", lane_id="93656334#6_1", lane_index=1,
                lane_pos=6.5, lane_length=10.58, dist_to_junction=4.0, is_in_junction=False,
                allowed_speed=13.89,
            )
            hdv_overhang = VehicleState(
                "hdv_4", 11.4, -0.5, speed=0.0, angle_deg=33.4, vclass="passenger",
                road_id="29278782", lane_id="29278782_0", lane_pos=0.1, lane_length=0.2,
                length=4.5, width=1.8, is_in_junction=False,
            )
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}
            veh_api = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api), ["av_0"], {"av_0": 2}, {"av_0": ego, "hdv_4": hdv_overhang}, mask, 0
            )
            self.assertLess(veh_api.speed_cmds[-1][1], 5.0)

            # Same exact position & short edge with vclass == "bicycle" -> MUST NOT cap!
            env._prev_cmd_accel.clear()
            bike_overhang = VehicleState(
                "bike_0", 11.4, -0.5, speed=0.0, angle_deg=33.4, vclass="bicycle",
                road_id="29278782", lane_id="29278782_0", lane_pos=0.1, lane_length=0.2,
                length=1.6, width=0.65, is_in_junction=False,
            )
            veh_api_b = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api_b), ["av_0"], {"av_0": 2}, {"av_0": ego, "bike_0": bike_overhang}, mask, 0
            )
            self.assertAlmostEqual(veh_api_b.speed_cmds[-1][1], 6.5 + 2.5 * 0.1, places=6)
        finally:
            env.close()

    def test_2a2_blindspot_b_static_multijunction_row_and_zero_cyclist_privilege(self) -> None:
        """Blindspot B: look past micro-junction :9873830132/:9873830134 into 322634672; filter bicycles; no major false stops."""
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            env._ensure_network_loaded()
            mask = {"av_5": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Case 1 (seed=20): av_5 on -30694533#1 -> :9873830132 -> -30694533#0 -> 923147757#0 (322634672 idx=10, minor)
            # while hdv_8 approaches on -923147757#1 -> -923147757#0 -> -711422949#3 (idx=13, major in resp[10]).
            # getJunctionFoes=() -> static multi-junction RoW MUST cap av_5!
            ego_minor = VehicleState(
                "av_5", 0.0, 0.0, speed=5.0, angle_deg=73.6, is_av=True,
                road_id="-30694533#1", lane_id="-30694533#1_0", lane_index=0,
                lane_pos=1.5, lane_length=2.2, dist_to_junction=0.7, is_in_junction=False,
                allowed_speed=13.89,
                route=("-30694533#1", "-30694533#0", "923147757#0"),
                route_index=0,
            )
            major_hdv = VehicleState(
                "hdv_8", 10.0, 15.0, speed=10.5, angle_deg=168.7, vclass="passenger",
                road_id="-923147757#1", lane_id="-923147757#1_0", lane_index=0,
                lane_pos=2.0, lane_length=7.36, dist_to_junction=5.36, is_in_junction=False,
                route=("-923147757#1", "-923147757#0", "-711422949#3"),
                route_index=0,
            )
            veh_api = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api), ["av_5"], {"av_5": 2}, {"av_5": ego_minor, "hdv_8": major_hdv}, mask, 0
            )
            self.assertLess(veh_api.speed_cmds[-1][1], 5.0)

            # Case 2 (Rule 2): same foe link occupied ONLY by a bicycle -> MUST NOT cap!
            env._prev_cmd_accel.clear()
            major_bike = VehicleState(
                "bike_1", 10.0, 15.0, speed=5.0, angle_deg=168.7, vclass="bicycle",
                road_id="-923147757#1", lane_id="-923147757#1_0", lane_index=0,
                lane_pos=2.0, lane_length=7.36, dist_to_junction=5.36, is_in_junction=False,
                route=("-923147757#1", "-923147757#0", "-711422949#3"),
                route_index=0,
            )
            veh_api_b = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api_b), ["av_5"], {"av_5": 2}, {"av_5": ego_minor, "bike_1": major_bike}, mask, 0
            )
            self.assertAlmostEqual(veh_api_b.speed_cmds[-1][1], 5.0 + 2.5 * 0.1, places=6)

            # Case 3: major straight (711422949#3 -> 923147757#0, idx=5, resp=[]) vs minor waiting outside box
            # (-30694533#1 -> -30694533#0 -> 923147757#0, idx=10) -> major MUST NOT falsely stop!
            env._prev_cmd_accel.clear()
            ego_major = VehicleState(
                "av_5", 0.0, 0.0, speed=9.0, angle_deg=350.0, is_av=True,
                road_id="711422949#3", lane_id="711422949#3_0", lane_index=0,
                lane_pos=0.2, lane_length=1.06, dist_to_junction=0.86, is_in_junction=False,
                allowed_speed=13.89,
                route=("711422949#3", "923147757#0"),
                route_index=0,
            )
            waiting_minor = VehicleState(
                "hdv_wait", -8.0, 4.0, speed=0.0, angle_deg=73.6, vclass="passenger",
                road_id="-30694533#1", lane_id="-30694533#1_0", lane_index=0,
                lane_pos=1.8, lane_length=2.2, dist_to_junction=0.4, is_in_junction=False,
                route=("-30694533#1", "-30694533#0", "923147757#0"),
                route_index=0,
            )
            veh_api_maj = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api_maj), ["av_5"], {"av_5": 2}, {"av_5": ego_major, "hdv_wait": waiting_minor}, mask, 0
            )
            self.assertAlmostEqual(veh_api_maj.speed_cmds[-1][1], 9.0 + 2.5 * 0.1, places=6)
        finally:
            env.close()

    def test_2a2_broad_4b_deleted_and_speed_mode_never_switches(self) -> None:
        """Broad 4b deleted: non-box/non-overhang car within 35m must NOT cap; speedMode stays 6; yield_stop intact."""
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            env._ensure_network_loaded()
            self.assertEqual(env.av_speed_mode, 6)

            # Crossing motorized vehicle outside junction on a normal long edge (NOT in box, NOT overhang,
            # no static conflict route, empty getJunctionFoes) -> broad 4b is gone, so MUST NOT cap!
            ego = VehicleState(
                "av_0", 0.0, 0.0, speed=8.0, angle_deg=0.0, is_av=True,
                dist_to_junction=12.0, is_in_junction=False, allowed_speed=13.89,
            )
            crossing_outside = VehicleState(
                "hdv_cross", 6.0, 12.0, speed=5.0, angle_deg=270.0, vclass="passenger",
                road_id="93656334#6", lane_pos=5.0, lane_length=10.58, is_in_junction=False,
            )
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}
            veh_api = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api), ["av_0"], {"av_0": 2}, {"av_0": ego, "hdv_cross": crossing_outside}, mask, 0
            )
            self.assertAlmostEqual(veh_api.speed_cmds[-1][1], 8.0 + 2.5 * 0.1, places=6)
            # speedMode is NEVER switched during RL substeps
            self.assertEqual(veh_api.speed_mode_cmds, [])

            # yield_stop remains always True in action mask and retains full braking authority
            act_mask = env.get_action_mask("av_0", SimSnapshot(sim_time=0.0, vehicles={"av_0": ego}))
            yield_idx = env._opt_idx("yield_stop")
            self.assertIsNotNone(yield_idx)
            assert yield_idx is not None
            self.assertTrue(bool(act_mask[yield_idx]))
            env._apply_rl_substep_actions(
                _MockConn(veh_api), ["av_0"], {"av_0": yield_idx}, {"av_0": ego, "hdv_cross": crossing_outside}, mask, 0
            )
            self.assertAlmostEqual(veh_api.speed_cmds[-1][1], 8.0 - 3.5 * 0.1, places=6)
            self.assertEqual(veh_api.speed_mode_cmds, [])
        finally:
            env.close()

    def test_2a2_mutual_inbox_stalemate_unlock(self) -> None:
        """Seed=65 regression guard: when BOTH ego and motorized foe are inside the box and foe is stopped yielding (>3.5m OBB, foe_dist>0.5), do not lock ego at 0 m/s forever."""
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, angle_deg=180.0, is_av=True,
                road_id=":322634672_14", lane_id=":322634672_14_0", is_in_junction=True,
                dist_to_junction=0.0, allowed_speed=13.89,
            )
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Case 1: Foe stopped yielding inside box at 9.3m OBB clearance -> ego unlocks smoothly (>0, <=3.0)
            yielded_foe = VehicleState(
                "hdv_3", 0.6, -14.0, speed=0.0, angle_deg=0.0, vclass="passenger",
                road_id=":322634672_5", lane_id=":322634672_5_0", is_in_junction=True,
            )
            veh_unlock = _MockVehApi(
                foes=(("hdv_3", 1.5, 2.5, 10.0, 12.0, ":322634672_14_0", ":322634672_5_0", True, False),)
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_unlock), ["av_0"], {"av_0": 2}, {"av_0": ego, "hdv_3": yielded_foe}, mask, 0
            )
            self.assertGreater(veh_unlock.speed_cmds[-1][1], 0.0)
            self.assertLessEqual(veh_unlock.speed_cmds[-1][1], 3.0)

            # Case 2: Same geometry, but foe is MOVING (speed=4.0) -> MUST keep full yield cap (0.0 m/s)!
            env._prev_cmd_accel.clear()
            moving_foe = VehicleState(
                "hdv_3", 0.6, -14.0, speed=4.0, angle_deg=0.0, vclass="passenger",
                road_id=":322634672_5", lane_id=":322634672_5_0", is_in_junction=True,
            )
            veh_yield = _MockVehApi(
                foes=(("hdv_3", 1.5, 2.5, 10.0, 12.0, ":322634672_14_0", ":322634672_5_0", True, False),)
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_yield), ["av_0"], {"av_0": 2}, {"av_0": ego, "hdv_3": moving_foe}, mask, 0
            )
            self.assertAlmostEqual(veh_yield.speed_cmds[-1][1], 0.0, places=6)
        finally:
            env.close()

    def test_blocker1_motorized_vs_bicycle_micro_junction_classification(self) -> None:
        """Blocker #1: distinguish motorized conflict junctions from pure bicycle-crossing micro-junctions."""
        row_2int = build_static_junction_row_table(REPO_ROOT / "maps/utbm/utbm_2int.net.xml")
        for main_jid in ("321625749", "321625750", "322634672", "336719737", "989303577"):
            self.assertIn(main_jid, row_2int.motorized_conflict_junctions)
            self.assertTrue(row_2int.is_motorized_conflict_junction(main_jid))
        for micro_jid in ("9873830132", "9873830134", "401529235", "401529236", "10754560308"):
            self.assertNotIn(micro_jid, row_2int.motorized_conflict_junctions)
            self.assertFalse(row_2int.is_motorized_conflict_junction(micro_jid))
            self.assertIn(micro_jid, row_2int.conflict_junctions)

        # OOD 4-intersection map preserves both motorized classification and full junction_links table
        row_trim = build_static_junction_row_table(REPO_ROOT / "maps/utbm/utbm_trimmed.net.xml")
        for main_jid in ("322634672", "321625749", "321625750", "36310240", "310527396"):
            self.assertIn(main_jid, row_trim.motorized_conflict_junctions)
        for micro_jid in ("9873830132", "9873830134", "401529235", "401529236", "5486882939", "5486882933"):
            self.assertNotIn(micro_jid, row_trim.motorized_conflict_junctions)
        self.assertGreater(len(row_trim.junction_links), 20)

        # Legally yielding vehicles downstream of bicycle micro-junctions MUST NOT be flagged as overhanging
        for stub_edge in ("-30694533#0", "572710286#3", "-30765041#0", "-711422949#0"):
            yield_veh = VehicleState(
                "hdv_yield", 0.0, 0.0, speed=0.0, road_id=stub_edge, lane_id=f"{stub_edge}_0",
                lane_pos=0.1, lane_length=0.2, length=4.5, is_in_junction=False,
            )
            self.assertFalse(row_2int.is_tail_in_upstream_junction(yield_veh))
            self.assertIsNone(row_2int.occupied_motorized_junction(yield_veh))

        # Vehicle sitting inside pure bicycle micro-junction :9873830132_8_0 is NOT in a motorized conflict box
        micro_veh = VehicleState(
            "av_micro", 0.0, 0.0, speed=0.0, road_id=":9873830132_8", lane_id=":9873830132_8_0",
            is_in_junction=True,
        )
        self.assertIsNone(row_2int.is_in_motorized_junction_box(micro_veh))
        self.assertIsNone(row_2int.occupied_motorized_junction(micro_veh))

        # Vehicles truly overhanging or occupying motorized junctions ARE still detected
        for stub_edge, expected_jid in (
            ("29278782", "321625749"),
            ("-29278782", "321625750"),
            ("30694533#0", "322634672"),
        ):
            overhang_veh = VehicleState(
                "hdv_oh", 0.0, 0.0, speed=0.0, road_id=stub_edge, lane_id=f"{stub_edge}_0",
                lane_pos=0.1, lane_length=0.2, length=4.5, is_in_junction=False,
            )
            self.assertTrue(row_2int.is_tail_in_upstream_junction(overhang_veh))
            self.assertEqual(row_2int.occupied_motorized_junction(overhang_veh), expected_jid)

        box_veh = VehicleState(
            "hdv_box", 0.0, 0.0, speed=0.0, road_id=":322634672_5", lane_id=":322634672_5_0",
            is_in_junction=True,
        )
        self.assertEqual(row_2int.occupied_motorized_junction(box_veh), "322634672")

    def test_blocker1_micro_junction_and_cross_junction_isolation(self) -> None:
        """Blocker #1: micro-junction yields and non-target junctions never deadlock ego, while same-junction threats still cap."""
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            env._ensure_network_loaded()
            mask_av0 = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Case 1 (seed=2000): av_0 exiting 322634672 across :9873830132_0 vs opposite car stopped on :9873830132_8
            # MUST NOT lock at 0 m/s!
            ego_exit = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, angle_deg=235.9, is_av=True,
                road_id=":9873830132_0", lane_id=":9873830132_0_0", lane_pos=1.8, lane_length=3.0,
                dist_to_junction=0.0, is_in_junction=True, allowed_speed=13.89,
                route=("30694533#0", "30694533#1", "30694533#2"), route_index=0,
            )
            opp_micro = VehicleState(
                "av_3", -3.05, -5.03, speed=0.0, angle_deg=73.6, vclass="passenger",
                road_id=":9873830132_8", lane_id=":9873830132_8_0", lane_pos=1.7, lane_length=3.0,
                is_in_junction=True,
            )
            veh_api1 = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api1), ["av_0"], {"av_0": 1}, {"av_0": ego_exit, "av_3": opp_micro}, mask_av0, 0
            )
            self.assertGreater(veh_api1.speed_cmds[-1][1], 0.0)

            # Case 2 (seed=2016): major-arm av_0 inside :322634672_13 vs minor av_1 waiting OUTSIDE 322634672
            # on :9873830132_8 -> Section 3 major-arm check MUST NOT falsely freeze av_0!
            env._prev_cmd_accel.clear()
            ego_major = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, angle_deg=168.9, is_av=True,
                road_id=":322634672_13", lane_id=":322634672_13_0", lane_pos=2.7, lane_length=14.9,
                dist_to_junction=0.0, is_in_junction=True, allowed_speed=13.89,
                route=("-923147757#0", "-711422949#3"), route_index=0,
            )
            minor_in_micro = VehicleState(
                "av_1", -5.0, -10.5, speed=0.0, angle_deg=73.6, vclass="passenger",
                road_id=":9873830132_8", lane_id=":9873830132_8_0", is_in_junction=True,
            )
            veh_api2 = _MockVehApi(
                foes=(("av_1", 1.5, 1.5, 8.0, 8.4, ":322634672_13_0", ":322634672_10_0", False, True),)
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_api2), ["av_0"], {"av_0": 1}, {"av_0": ego_major, "av_1": minor_in_micro}, mask_av0, 0
            )
            self.assertGreater(veh_api2.speed_cmds[-1][1], 0.0)

            # Once av_1 actually enters :322634672_10_0 inside 322634672, major-arm av_0 MUST cap!
            env._prev_cmd_accel.clear()
            minor_in_main = VehicleState(
                "av_1", -2.0, -5.0, speed=1.0, angle_deg=73.6, vclass="passenger",
                road_id=":322634672_10", lane_id=":322634672_10_0", is_in_junction=True,
            )
            veh_api2b = _MockVehApi(
                foes=(("av_1", 1.5, 1.5, 8.0, 8.4, ":322634672_13_0", ":322634672_10_0", False, True),)
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_api2b), ["av_0"], {"av_0": 1}, {"av_0": ego_major, "av_1": minor_in_main}, mask_av0, 0
            )
            self.assertAlmostEqual(veh_api2b.speed_cmds[-1][1], 0.0, places=6)

            # Case 3 (seed=2008 cross-junction isolation): ego straight inside :321625749_4_1
            # vs car inside adjacent non-target junction :321625750_4_0 -> MUST NOT cap!
            env._prev_cmd_accel.clear()
            ego_321 = VehicleState(
                "av_0", 0.0, 0.0, speed=4.0, angle_deg=81.3, is_av=True,
                road_id=":321625749_4", lane_id=":321625749_4_1", lane_index=1,
                dist_to_junction=0.0, is_in_junction=True, allowed_speed=13.89,
                route=("93656334#6", "929171240#0"), route_index=0,
            )
            other_adj_junc = VehicleState(
                "hdv_9", 6.0, 3.3, speed=0.3, angle_deg=33.4, vclass="passenger",
                road_id=":321625750_4", lane_id=":321625750_4_0", is_in_junction=True,
            )
            veh_api3 = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api3), ["av_0"], {"av_0": 2}, {"av_0": ego_321, "hdv_9": other_adj_junc}, mask_av0, 0
            )
            self.assertGreater(veh_api3.speed_cmds[-1][1], 4.0)

            # Whereas if hdv_9 is on 29278782 overhanging 321625749 (same motorized junction), MUST cap!
            env._prev_cmd_accel.clear()
            other_same_oh = VehicleState(
                "hdv_9", 6.0, 3.3, speed=0.0, angle_deg=33.4, vclass="passenger",
                road_id="29278782", lane_id="29278782_0", lane_pos=0.1, lane_length=0.2,
                length=4.5, is_in_junction=False,
            )
            veh_api3b = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_api3b), ["av_0"], {"av_0": 2}, {"av_0": ego_321, "hdv_9": other_same_oh}, mask_av0, 0
            )
            self.assertLess(veh_api3b.speed_cmds[-1][1], 4.0)
        finally:
            env.close()

    def test_blocker1_section5_inbox_low_speed_stalemate_alignment(self) -> None:
        """Blocker #1: Section 5 aligns with Section 3 in-box low-speed stalemate breaking without unlocking colliding blocks."""
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            env._ensure_network_loaded()
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Case 1 (seed=2003): av_0 on :322634672_0_0 (right turn) vs stopped av_5 on non-conflicting
            # opposite lane :322634672_13_0 (d_obb ~ 1.6m, abs(rlat) ~ 2.5m, collision-free creep) -> unlocks > 0!
            ego_rt = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, angle_deg=321.8, is_av=True,
                road_id=":322634672_0", lane_id=":322634672_0_0", lane_pos=6.0, lane_length=7.2,
                dist_to_junction=0.0, is_in_junction=True, allowed_speed=13.89,
                route=("572710286#3", "923147757#0"), route_index=0,
            )
            # Place av_5 at rel_long=4.84, rel_lat=2.51 in ego_rt's frame (angle=321.8 deg)
            rad = math.radians(321.8)
            fx, fy = math.sin(rad), math.cos(rad)
            lx, ly = -fy, fx
            ox = 4.84 * fx + 2.51 * lx
            oy = 4.84 * fy + 2.51 * ly
            opp_stopped = VehicleState(
                "av_5", ox, oy, speed=0.0, angle_deg=168.9, vclass="passenger",
                road_id=":322634672_13", lane_id=":322634672_13_0", is_in_junction=True,
            )
            veh_unlock = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_unlock), ["av_0"], {"av_0": 1}, {"av_0": ego_rt, "av_5": opp_stopped}, mask, 0
            )
            self.assertGreater(veh_unlock.speed_cmds[-1][1], 0.0)
            self.assertLessEqual(veh_unlock.speed_cmds[-1][1], 2.5)

            # Case 2 (Safety guard): conflicting link directly ahead at d_obb <= 1.6m -> MUST stay capped at 0.0!
            env._prev_cmd_accel.clear()
            ego_lt = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, angle_deg=0.0, is_av=True,
                road_id=":322634672_6", lane_id=":322634672_6_0", is_in_junction=True,
                dist_to_junction=0.0, allowed_speed=13.89,
                route=("711422949#3", "30694533#0"), route_index=0,
            )
            blocking_foe = VehicleState(
                "hdv_blk", 0.2, 5.5, speed=0.0, angle_deg=180.0, vclass="passenger",
                road_id=":322634672_13", lane_id=":322634672_13_0", is_in_junction=True,
            )
            veh_stop = _MockVehApi(foes=())
            env._apply_rl_substep_actions(
                _MockConn(veh_stop), ["av_0"], {"av_0": 2}, {"av_0": ego_lt, "hdv_blk": blocking_foe}, mask, 0
            )
            self.assertAlmostEqual(veh_stop.speed_cmds[-1][1], 0.0, places=6)
        finally:
            env.close()

    def test_inbox_ego_vs_stopped_outside_foe_deadlock_unlock(self) -> None:
        """Regression guard (Hard seed=2004/2019, OOD seed=11/12): when ego is ALREADY inside the
        junction box and a major-arm foe is stopped outside behind the stop line (speed=0,
        foe_dist>1.2m, d_obb>3.5m), ego unlocks smoothly (<=3.0 m/s) instead of mutual 0 m/s
        deadlock; if the outside foe is moving or too close, ego must still yield at 0 m/s.
        """
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            ego = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, angle_deg=180.0, is_av=True,
                road_id=":322634672_9", lane_id=":322634672_9_0", is_in_junction=True,
                dist_to_junction=0.0, allowed_speed=13.89,
            )
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Case 1: Major foe stopped outside junction at foe_dist=5.9m, d_obb>3.5m -> unlock!
            stopped_outside = VehicleState(
                "av_8", 6.0, -8.0, speed=0.0, angle_deg=0.0, vclass="passenger",
                road_id="711422949#2", lane_id="711422949#2_0", is_in_junction=False,
                dist_to_junction=0.3,
            )
            veh_unlock = _MockVehApi(
                foes=(("av_8", 1.5, 5.9, 5.0, 9.1, ":322634672_9_0", ":322634672_5_0", True, False),)
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_unlock), ["av_0"], {"av_0": 2}, {"av_0": ego, "av_8": stopped_outside}, mask, 0
            )
            self.assertGreater(veh_unlock.speed_cmds[-1][1], 0.0)
            self.assertLessEqual(veh_unlock.speed_cmds[-1][1], 3.0)

            # Case 2: Same outside foe is MOVING (speed=2.5 m/s) -> MUST yield at 0.0 m/s!
            env._prev_cmd_accel.clear()
            moving_outside = VehicleState(
                "av_8", 6.0, -8.0, speed=2.5, angle_deg=0.0, vclass="passenger",
                road_id="711422949#2", lane_id="711422949#2_0", is_in_junction=False,
                dist_to_junction=0.3,
            )
            veh_yield = _MockVehApi(
                foes=(("av_8", 1.5, 5.9, 5.0, 9.1, ":322634672_9_0", ":322634672_5_0", True, False),)
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_yield), ["av_0"], {"av_0": 2}, {"av_0": ego, "av_8": moving_outside}, mask, 0
            )
            self.assertAlmostEqual(veh_yield.speed_cmds[-1][1], 0.0, places=6)

            # Case 3: Ego is OUTSIDE the junction (not in_j) -> MUST NOT unlock even if foe stopped!
            env._prev_cmd_accel.clear()
            ego_outside = VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, angle_deg=180.0, is_av=True,
                road_id="572710286#3", lane_id="572710286#3_0", is_in_junction=False,
                dist_to_junction=1.5, allowed_speed=13.89,
            )
            veh_wait = _MockVehApi(
                foes=(("av_8", 1.5, 5.9, 5.0, 9.1, ":322634672_9_0", ":322634672_5_0", True, False),)
            )
            env._apply_rl_substep_actions(
                _MockConn(veh_wait), ["av_0"], {"av_0": 2}, {"av_0": ego_outside, "av_8": stopped_outside}, mask, 0
            )
            self.assertAlmostEqual(veh_wait.speed_cmds[-1][1], 0.0, places=6)
        finally:
            env.close()

    def test_section5_angled_junction_foe_not_excluded_as_parallel(self) -> None:
        """Regression guard (Hard seed=2055): a stopped vehicle angled ~36 deg across the
        junction box (cos_dt~0.81, rlat~2.5m, finite TTC<3s) MUST NOT be skipped as a
        parallel adjacent-lane vehicle; truly parallel traffic (cos_dt>0.94, rlat>=2.2m) is skipped.
        """
        cfg_v2 = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
        env = AVCyclistParallelEnv(cfg_v2, backend="libsumo", control_mode="rl")
        try:
            env._ensure_network_loaded()
            ego = VehicleState(
                "av_0", 0.0, 0.0, speed=13.0, angle_deg=0.0, is_av=True,
                road_id="929173018#8", lane_id="929173018#8_1", is_in_junction=False,
                dist_to_junction=15.0, allowed_speed=13.89,
                route=("929173018#8", "93392008#0"), route_index=0,
            )
            mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}

            # Angled vehicle inside :321625750 at rel_long=20m, rel_lat=2.5m, angle=-36 deg (cos_dt=0.81)
            angled_foe = VehicleState(
                "av_1", -2.5, 20.0, speed=0.0, angle_deg=324.0, vclass="passenger",
                road_id=":321625750_3", lane_id=":321625750_3_0", is_in_junction=True,
            )
            v_cap_angled = env._motorized_safe_speed_cap(
                _MockConn(_MockVehApi()), "av_0", ego, {"av_0": ego, "av_1": angled_foe}
            )
            self.assertLess(v_cap_angled, 10.0)

            # Truly parallel vehicle in adjacent lane (angle=0 deg, cos_dt=1.0, rel_lat=3.2m) -> NOT capped!
            parallel_foe = VehicleState(
                "av_2", -3.2, 20.0, speed=0.0, angle_deg=0.0, vclass="passenger",
                road_id=":321625750_1", lane_id=":321625750_1_0", is_in_junction=True,
            )
            v_cap_parallel = env._motorized_safe_speed_cap(
                _MockConn(_MockVehApi()), "av_0", ego, {"av_0": ego, "av_2": parallel_foe}
            )
            self.assertGreater(v_cap_parallel, 13.0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
