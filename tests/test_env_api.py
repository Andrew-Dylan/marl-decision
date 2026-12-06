"""Phase 1 verification suite for map crop, config contracts, pure-relative observations,
symmetric 7-action space & masking, yellow-light dilemma zone, turning speed limits,
OBB-TTC & forward/crossing conflict filter, reward attribution, split AV-cyclist metrics,
RouteGenerator/SumoBackend P0/P2 guards, and PettingZoo API compliance.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import random
import tempfile
import unittest
import warnings
import xml.etree.ElementTree as ET

from gymnasium import spaces
import numpy as np
from pettingzoo.test import parallel_api_test
import sumolib

from marl_decision.baselines.idm_policy import IDMPolicy
from marl_decision.baselines.random_policy import RandomPolicy
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from tests.test_utils import sumo_integration
from marl_decision.envs.metrics import MetricsTracker
from marl_decision.envs.observation import (
    CollisionRecord,
    ObservationBuilder,
    ObservationConfig,
    SimSnapshot,
    VehicleState,
    collect_snapshot,
    compute_2d_ttc,
    compute_obb_distance,
    compute_obb_ttc,
    is_forward_or_crossing_conflict,
)
from marl_decision.envs.reward import RewardCalculator, RewardConfig
from marl_decision.envs.route_generator import RouteGenerator
from marl_decision.envs.sumo_backend import SumoBackend, SumoBackendConfig
from marl_decision.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_ACTIONS = [
    "keep",
    "accel",
    "strong_accel",
    "decel",
    "yield_stop",
    "lane_left",
    "lane_right",
]


def test_map_crop_config() -> None:
    """Verify original full-crop config and 2-intersection crop config, con_fix & net integrity."""
    crop_cfg = load_config(REPO_ROOT / "configs" / "map_crop.yaml")
    assert crop_cfg["source_net"] == "Track_1/map.net.xml"
    assert crop_cfg["disable_normalization"] is True
    assert crop_cfg["discard_tls"] is False
    assert set(crop_cfg["keep_vclasses"]) == {"passenger", "bicycle", "bus"}
    assert set(crop_cfg["remove_types"]) == {"highway.service", "highway.path"}
    assert len(crop_cfg["force_keep_edges"]) == 11
    assert len(crop_cfg["boundary_xy"]) == 4

    crop_2int_cfg = load_config(REPO_ROOT / "configs" / "map_crop_2int.yaml")
    assert crop_2int_cfg["source_net"] == "Track_1/map.net.xml"
    assert crop_2int_cfg["output_net"] == "maps/utbm/utbm_2int.net.xml"
    assert crop_2int_cfg["disable_normalization"] is True
    assert crop_2int_cfg["discard_tls"] is False
    assert set(crop_2int_cfg["keep_vclasses"]) == {"passenger", "bicycle", "bus"}
    assert set(crop_2int_cfg["remove_types"]) == {"highway.service", "highway.path"}
    assert crop_2int_cfg["force_keep_edges"] == []
    assert crop_2int_cfg["keep_components"] == 1
    assert len(crop_2int_cfg["boundary_xy"]) == 4
    assert "configs/utbm_2int_con_fix.con.xml" in crop_2int_cfg.get("connection_files", [])

    con_fix_path = REPO_ROOT / "configs" / "utbm_2int_con_fix.con.xml"
    assert con_fix_path.exists(), f"Missing {con_fix_path}"

    src_net_path = REPO_ROOT / "Track_1" / "map.net.xml"
    net_2int_path = REPO_ROOT / "maps" / "utbm" / "utbm_2int.net.xml"
    utbm_net_path = REPO_ROOT / "maps" / "utbm" / "utbm.net.xml"
    trimmed_net_path = REPO_ROOT / "maps" / "utbm" / "utbm_trimmed.net.xml"

    assert net_2int_path.exists(), f"Missing {net_2int_path}"
    assert utbm_net_path.exists(), "maps/utbm/utbm.net.xml must remain intact"
    assert trimmed_net_path.exists(), "maps/utbm/utbm_trimmed.net.xml must remain intact"
    assert (REPO_ROOT / "maps" / "utbm" / "utbm_2int.sumocfg").exists()
    assert (REPO_ROOT / "maps" / "utbm" / "utbm_2int.rou.xml").exists()

    src_net = sumolib.net.readNet(str(src_net_path))
    net_2int = sumolib.net.readNet(str(net_2int_path))
    net_trimmed = sumolib.net.readNet(str(trimmed_net_path))

    assert net_2int.getLocationOffset() == src_net.getLocationOffset(), (
        f"netOffset mismatch: {net_2int.getLocationOffset()} vs {src_net.getLocationOffset()}"
    )
    assert net_trimmed.getLocationOffset() == src_net.getLocationOffset()
    # Confirm utbm_2int is strictly smaller than utbm_trimmed (originals not overwritten)
    assert len(net_2int.getEdges()) < len(net_trimmed.getEdges())
    assert len(net_2int.getTrafficLights()) == 10

    service_edges = [e for e in net_2int.getEdges() if e.getType() == "highway.service"]
    ped_only_edges = [
        e
        for e in net_2int.getEdges()
        if e.allows("pedestrian") and not e.allows("bicycle") and not e.allows("passenger")
    ]
    assert len(service_edges) == 0, f"Unexpected service edges: {service_edges}"
    assert len(ped_only_edges) == 0, f"Unexpected ped-only edges: {ped_only_edges}"


def test_env_configs_and_spaces() -> None:
    """Verify frozen Phase 2 MDP dimensions (53 / 228 / 7), safety switches, and monotonic density."""
    expected_obs_dim: int | None = None
    expected_state_dim: int | None = None
    expected_presets = [
        ("utbm_easy.yaml", 4, 2, 6, 28.0, 600),
        ("utbm_medium.yaml", 7, 4, 13, 28.0, 600),
        ("utbm_hard.yaml", 11, 6, 19, 28.0, 600),
    ]
    arrival_rates: list[float] = []

    for name, n_av, n_cyc, n_hdv, dep_win, max_steps in expected_presets:
        cfg = load_config(REPO_ROOT / "configs" / "env" / name)
        assert cfg["sim"]["backend"] in ("traci", "libsumo")
        assert cfg["sim"]["sim_step_length"] == 0.1
        assert cfg["sim"]["action_repeat"] == 2
        assert cfg["sim"]["collision_check_junctions"] is True
        assert float(cfg["sim"]["collision_mingap_factor"]) == 0.0
        assert cfg["sim"]["time_to_teleport"] == -1
        assert cfg["sim"]["net_file"] == "maps/utbm/utbm_2int.net.xml"
        assert cfg["sim"]["route_file"] == "maps/utbm/utbm_2int.rou.xml"
        assert cfg["sim"]["sumocfg_file"] == "maps/utbm/utbm_2int.sumocfg"
        assert cfg["episode"]["active_zones"] == ["sw_technhom", "nw_thierry_mieg"]

        obs_cfg = cfg["observation"]
        assert obs_cfg["cyclist_vclass"] == "bicycle"
        assert obs_cfg["include_turn_intent"] is True
        assert obs_cfg["include_tls_features"] is True
        assert float(obs_cfg["max_remaining_dist_m"]) == 200.0
        assert int(obs_cfg["max_global_avs"]) == 12
        assert int(obs_cfg["max_global_cyclists"]) == 6
        assert int(obs_cfg["max_global_hdvs"]) == 20
        assert int(obs_cfg["max_global_tls"]) == 10

        act_cfg = cfg["action"]
        assert act_cfg["use_action_mask"] is True
        assert act_cfg["enforce_red_light_stop"] is True
        assert act_cfg["av_speed_mode"] == 6
        assert act_cfg["baseline_speed_mode"] == 31
        assert act_cfg["av_lane_change_mode"] == 256
        assert act_cfg["actions"] == EXPECTED_ACTIONS
        delta_sum = (
            float(act_cfg["accel_delta"])
            + float(act_cfg["strong_accel_delta"])
            + float(act_cfg["decel_delta"])
            + float(act_cfg["yield_decel"])
        )
        assert math.isclose(delta_sum, 0.0, abs_tol=1e-9), f"Asymmetric action drift: {delta_sum}"

        scen = cfg["scenario"]
        assert int(scen["num_avs"]) == n_av
        assert int(scen["num_cyclists"]) == n_cyc
        assert int(scen["num_hdvs"]) == n_hdv
        assert math.isclose(float(scen["depart_window_s"]), dep_win, abs_tol=1e-9)
        assert int(scen["max_steps"]) == max_steps
        arrival_rates.append((n_av + n_cyc + n_hdv) / dep_win)

        env = AVCyclistParallelEnv(cfg)
        try:
            assert len(env.possible_agents) == n_av
            assert env.possible_agents[0] == "av_0"

            obs_space = env.observation_space("av_0")
            act_space = env.action_space("av_0")
            assert obs_space is env.observation_space("av_0")
            assert act_space is env.action_space("av_0")
            assert isinstance(obs_space, spaces.Box)
            assert obs_space.shape == (53,)
            assert isinstance(act_space, spaces.Discrete)
            assert act_space.n == 7
            assert isinstance(env.state_space, spaces.Box)
            assert env.state_space.shape == (228,)

            # Verify obs_dim and global state_dim stay identical across easy -> medium -> hard
            if expected_obs_dim is None:
                expected_obs_dim = obs_space.shape[0]
                expected_state_dim = env.state_space.shape[0]
            else:
                assert obs_space.shape[0] == expected_obs_dim
                assert env.state_space.shape[0] == expected_state_dim
        finally:
            env.close()

    # Total-volume 1:2:3 arrival gradient under a unified 28s window:
    # Easy (12/28=0.43) < Medium (24/28=0.86) < Hard (36/28=1.29), with an
    # approximately constant mixed fleet (AV share 29-33%).
    assert arrival_rates[0] < arrival_rates[1] < arrival_rates[2], (
        f"Expected monotonic arrival density gradient, got {arrival_rates}"
    )
    assert math.isclose(arrival_rates[0], 12.0 / 28.0, abs_tol=1e-6)
    assert math.isclose(arrival_rates[1], 24.0 / 28.0, abs_tol=1e-6)
    assert math.isclose(arrival_rates[2], 36.0 / 28.0, abs_tol=1e-6)
    assert math.isclose(arrival_rates[1] / arrival_rates[0], 2.0, abs_tol=1e-9)
    assert math.isclose(arrival_rates[2] / arrival_rates[0], 3.0, abs_tol=1e-9)


def _make_synthetic_snapshot(
    dx: float = 0.0,
    dy: float = 0.0,
    rotate_deg: float = 0.0,
    pivot_xy: tuple[float, float] = (1052.27, 5068.55),
) -> SimSnapshot:
    """Build a rich multi-agent synthetic snapshot with optional translation & rigid rotation."""
    base_specs = [
        # (vid, x, y, speed, angle_deg, accel, vclass, is_av, road_id, lane_idx, num_lanes, rem_dist, turn_intent, junc_d, in_j, tls_d, tls_g)
        ("av_0", 1045.0, 5030.0, 8.2, 18.0, 0.7, "passenger", True, "e1", 0, 2, 130.0, (1.0, 0.0, 0.0), 14.0, False, 12.0, True),
        ("av_1", 1062.0, 5042.0, 6.5, 95.0, -1.2, "passenger", True, "e2", 1, 2, 85.0, (0.0, 1.0, 0.0), 8.0, False, 7.5, False),
        ("av_2", 1040.0, 5075.0, 5.1, 215.0, 0.0, "passenger", True, ":j0", 0, 1, 240.0, (0.0, 0.0, 1.0), 0.0, True, 60.0, True),
        ("av_3", 1080.0, 5025.0, 9.4, 310.0, 1.1, "passenger", True, "e3", 0, 1, 42.0, (0.0, 1.0, 0.0), 32.0, False, 30.0, True),
        ("bike_0", 1051.5, 5038.0, 4.8, 285.0, -0.4, "bicycle", False, "c0", 0, 1, 70.0, (0.0, 1.0, 0.0), 6.0, False, 6.0, True),
        ("bike_1", 1038.0, 5049.0, 5.5, 120.0, 0.3, "bicycle", False, "c1", 0, 1, 55.0, (1.0, 0.0, 0.0), 10.0, False, 10.0, False),
        ("hdv_0", 1058.0, 5033.0, 7.0, 270.0, 0.2, "passenger", False, "e4", 0, 2, 110.0, (0.0, 1.0, 0.0), 15.0, False, 15.0, True),
        ("hdv_1", 1047.0, 5015.0, 10.0, 5.0, -0.5, "passenger", False, "e5", 1, 2, 150.0, (0.0, 0.0, 1.0), 24.0, False, 24.0, True),
        # Far-away vehicle outside perception_range (60m) to verify range filtering
        ("hdv_far", 1180.0, 5190.0, 11.0, 45.0, 0.0, "passenger", False, "e6", 0, 1, 90.0, (0.0, 1.0, 0.0), 40.0, False, 40.0, True),
    ]

    # SUMO angle increases clockwise, so rotating geometry clockwise by rotate_deg
    # transforms (rx, ry) -> (rx*cos + ry*sin, -rx*sin + ry*cos).
    theta = math.radians(rotate_deg)
    c, s = math.cos(theta), math.sin(theta)
    px, py = pivot_xy

    vehicles: dict[str, VehicleState] = {}
    for (
        vid,
        x0,
        y0,
        spd,
        ang,
        acc,
        vcls,
        is_av,
        rid,
        lidx,
        nlanes,
        rem_d,
        turn_intent,
        jd,
        inj,
        td,
        tg,
    ) in base_specs:
        rx, ry = x0 - px, y0 - py
        x_rot = px + rx * c + ry * s
        y_rot = py - rx * s + ry * c
        vehicles[vid] = VehicleState(
            veh_id=vid,
            x=x_rot + dx,
            y=y_rot + dy,
            speed=spd,
            angle_deg=(ang + rotate_deg) % 360.0,
            accel=acc,
            vclass=vcls,
            is_av=is_av,
            road_id=rid,
            lane_id=f"{rid}_{lidx}",
            lane_index=lidx,
            num_lanes=nlanes,
            remaining_distance=rem_d,
            next_turn_intent=turn_intent,
            dist_to_junction=jd,
            is_in_junction=inj,
            tls_dist=td,
            tls_is_green_or_none=tg,
        )

    tls_states = {
        "tls_0": (0.75, 0.40),
        "tls_1": (0.25, 0.80),
        "tls_2": (1.00, 0.15),
    }

    return SimSnapshot(
        sim_time=12.4,
        vehicles=vehicles,
        av_ids=("av_0", "av_1", "av_2", "av_3"),
        cyclist_ids=("bike_0", "bike_1"),
        tls_states=tls_states,
    )


def test_zero_global_coordinate_invariance() -> None:
    """Verify 53-dim local obs is translation/rotation invariant and 228-dim state is zone-relative."""
    builder = ObservationBuilder(ObservationConfig())
    assert builder.obs_dim == 53
    assert builder.state_dim == 228

    zone_center = (1052.27, 5068.55)
    shift = (500.0, 300.0)  # Simulating East UTBM zero-shot transfer
    neg_shift = (-1250.0, 840.0)

    snap_orig = _make_synthetic_snapshot()
    snap_shifted = _make_synthetic_snapshot(dx=shift[0], dy=shift[1])
    snap_neg_shifted = _make_synthetic_snapshot(dx=neg_shift[0], dy=neg_shift[1])
    snap_rotated = _make_synthetic_snapshot(dx=shift[0], dy=shift[1], rotate_deg=37.0)

    for av_id in snap_orig.av_ids:
        obs_orig = builder.build_obs(snap_orig, av_id)
        obs_shifted = builder.build_obs(snap_shifted, av_id)
        obs_neg = builder.build_obs(snap_neg_shifted, av_id)
        obs_rot = builder.build_obs(snap_rotated, av_id)

        assert obs_orig.shape == (53,)
        assert obs_orig.dtype == np.float32

        # Verify clipped remaining distance at idx 2 and 3-dim next-turn intent one-hot at [6:9]
        veh = snap_orig.vehicles[av_id]
        expected_rem = min(max(veh.remaining_distance / 200.0, 0.0), 1.0)
        assert math.isclose(float(obs_orig[2]), expected_rem, abs_tol=1e-6)
        assert tuple(float(x) for x in obs_orig[6:9]) == veh.next_turn_intent
        if av_id == "av_2":
            # remaining_distance=240m clips strictly to 1.0 (length-invariant!)
            assert math.isclose(float(obs_orig[2]), 1.0, abs_tol=1e-6)

        # Confirm cyclist (offset 11) and vehicle (offset 23) slots are actively populated
        assert obs_orig[11] == 1.0, f"Expected nearby cyclist slot populated for {av_id}"
        assert obs_orig[23] == 1.0, f"Expected nearby vehicle slot populated for {av_id}"

        np.testing.assert_allclose(obs_orig, obs_shifted, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(obs_orig, obs_neg, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(obs_orig, obs_rot, rtol=0.0, atol=1e-5)

    # Global CTDE state() invariance when zone_center_xy shifts by the same (+500, +300)
    state_orig = builder.build_state(snap_orig, zone_center)
    state_shifted = builder.build_state(
        snap_shifted, (zone_center[0] + shift[0], zone_center[1] + shift[1])
    )
    assert state_orig.shape == (228,)
    assert state_orig.dtype == np.float32
    assert state_orig[0] == 1.0          # AV slot 0 exists (offset 0)
    assert state_orig[12 * 6] == 1.0     # Cyclist slot 0 exists (offset 72)
    assert state_orig[108] == 1.0        # HDV slot 0 exists (offset 108)
    assert state_orig[108 + 5] == 1.0    # HDV slot 1 exists
    assert state_orig[108 + 10] == 1.0   # HDV slot 2 exists (hdv_far)
    assert math.isclose(float(state_orig[208]), 0.75, abs_tol=1e-6)  # TLS 0 green_ratio
    assert math.isclose(float(state_orig[209]), 0.40, abs_tol=1e-6)  # TLS 0 rem_phase
    assert math.isclose(float(state_orig[210]), 0.25, abs_tol=1e-6)  # TLS 1 green_ratio
    assert math.isclose(float(state_orig[212]), 1.00, abs_tol=1e-6)  # TLS 2 green_ratio
    np.testing.assert_allclose(state_orig, state_shifted, rtol=0.0, atol=1e-6)

    # Also verify through AVCyclistParallelEnv.state()
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")
    env = AVCyclistParallelEnv(cfg, backend="libsumo")
    try:
        env._zone_center_xy = zone_center
        env_state_orig = env.state(snapshot=snap_orig)
        env._zone_center_xy = (zone_center[0] + shift[0], zone_center[1] + shift[1])
        env_state_shifted = env.state(snapshot=snap_shifted)
        assert env_state_orig.shape == (228,)
        np.testing.assert_allclose(env_state_orig, env_state_shifted, rtol=0.0, atol=1e-6)
    finally:
        env.close()


class _MockLane:
    def __init__(self, allowed_vclasses: set[str], lane_id: str = "") -> None:
        self._allowed = set(allowed_vclasses)
        self._lane_id = lane_id

    def allows(self, vclass: str) -> bool:
        return vclass in self._allowed

    def getID(self) -> str:
        return self._lane_id


class _MockEdge:
    def __init__(self, lanes: list[_MockLane]) -> None:
        self._lanes = lanes

    def getLanes(self) -> list[_MockLane]:
        return self._lanes


class _MockNet:
    def __init__(self, edges: dict[str, _MockEdge]) -> None:
        self._edges = edges

    def getEdge(self, edge_id: str) -> _MockEdge:
        return self._edges[edge_id]


def test_action_mask_rules_and_invariants() -> None:
    """Verify action_mask is bool[7], never all-False, masks bicycle/non-continuing lanes & red/yellow TLS."""
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")
    env = AVCyclistParallelEnv(cfg, backend="libsumo")
    try:
        # 1. Waiting-to-spawn AV (absent from snapshot) -> keep-only valid mask, never all-False
        empty_snap = SimSnapshot(sim_time=0.1, vehicles={}, av_ids=tuple(env.possible_agents))
        m_wait = env.get_action_mask("av_0", snapshot=empty_snap)
        assert m_wait.dtype == np.bool_ and m_wait.shape == (7,)
        assert bool(m_wait.any())
        assert list(m_wait) == [True, False, False, False, False, False, False]

        def _single_snap(
            road_id: str,
            lane_index: int,
            num_lanes: int,
            *,
            speed: float = 8.0,
            is_in_junction: bool = False,
            tls_dist: float = 60.0,
            tls_state: str = "",
            tls_green: bool = True,
        ) -> SimSnapshot:
            veh = VehicleState(
                veh_id="av_0",
                x=1050.0,
                y=5050.0,
                speed=speed,
                angle_deg=0.0,
                vclass="passenger",
                is_av=True,
                road_id=road_id,
                lane_id=f"{road_id}_{lane_index}",
                lane_index=lane_index,
                num_lanes=num_lanes,
                is_in_junction=is_in_junction,
                tls_dist=tls_dist,
                tls_state=tls_state,
                tls_is_green_or_none=tls_green,
            )
            return SimSnapshot(sim_time=1.0, vehicles={"av_0": veh}, av_ids=("av_0",))

        # 2. Real utbm_2int 1-lane passenger edge (-29278782): neither lane_left(5) nor lane_right(6) allowed
        m_1lane = env.get_action_mask("av_0", snapshot=_single_snap("-29278782", 0, 1))
        assert m_1lane.dtype == np.bool_ and m_1lane.shape == (7,)
        assert list(m_1lane) == [True, True, True, True, True, False, False]

        # 3. Real utbm_2int 2-lane passenger edge (929171240#0)
        m_2lane_r = env.get_action_mask("av_0", snapshot=_single_snap("929171240#0", 0, 2))
        assert list(m_2lane_r) == [True, True, True, True, True, True, False]
        m_2lane_l = env.get_action_mask("av_0", snapshot=_single_snap("929171240#0", 1, 2))
        assert list(m_2lane_l) == [True, True, True, True, True, False, True]

        # 4. Real utbm_2int mixed edge (-711422950: lane 0 non-passenger, lane 1 passenger)
        m_mixed_real = env.get_action_mask("av_0", snapshot=_single_snap("-711422950", 1, 2))
        assert list(m_mixed_real) == [True, True, True, True, True, False, False]

        # 5. Inside junction: lane_left(5) & lane_right(6) must both be False
        m_junc = env.get_action_mask(
            "av_0", snapshot=_single_snap(":cluster_0", 0, 2, is_in_junction=True)
        )
        assert bool(m_junc[5]) is False and bool(m_junc[6]) is False
        assert bool(m_junc.any())

        # 6. Red-light stop enforcement within braking distance masks keep(0), accel(1), strong_accel(2)
        #    and keeps decel(3) & yield_stop(4)
        m_red_close = env.get_action_mask(
            "av_0",
            snapshot=_single_snap(
                "929171240#0", 0, 2, speed=8.0, tls_dist=10.0, tls_state="r", tls_green=False
            ),
        )
        assert bool(m_red_close[0]) is False
        assert bool(m_red_close[1]) is False
        assert bool(m_red_close[2]) is False
        assert bool(m_red_close[3]) is True
        assert bool(m_red_close[4]) is True
        assert bool(m_red_close.any())

        # Distant red light outside braking distance still allows keep, accel, strong_accel
        m_red_far = env.get_action_mask(
            "av_0",
            snapshot=_single_snap(
                "929171240#0", 0, 2, speed=6.0, tls_dist=45.0, tls_state="r", tls_green=False
            ),
        )
        assert bool(m_red_far[0]) is True and bool(m_red_far[1]) is True and bool(m_red_far[2]) is True

        # 7. Adjacent bicycle-only lanes (synthetic net) MUST mask both lane_left and lane_right
        saved_net = env._net
        try:
            env._net = _MockNet(
                {
                    "bike_flanked": _MockEdge(
                        [
                            _MockLane({"bicycle"}, "bike_flanked_0"),          # lane 0: bicycle-only
                            _MockLane({"passenger", "bus"}, "bike_flanked_1"), # lane 1: AV current
                            _MockLane({"bicycle"}, "bike_flanked_2"),          # lane 2: bicycle-only
                        ]
                    ),
                    "bike_right_pass_left": _MockEdge(
                        [
                            _MockLane({"bicycle"}, "bike_right_pass_left_0"),
                            _MockLane({"passenger"}, "bike_right_pass_left_1"),
                            _MockLane({"passenger"}, "bike_right_pass_left_2"),
                        ]
                    ),
                }
            )
            m_flanked = env.get_action_mask("av_0", snapshot=_single_snap("bike_flanked", 1, 3))
            assert list(m_flanked) == [True, True, True, True, True, False, False]

            m_one_side = env.get_action_mask(
                "av_0", snapshot=_single_snap("bike_right_pass_left", 1, 3)
            )
            assert list(m_one_side) == [True, True, True, True, True, True, False]

            # P2: getBestLanes continuation check masks adjacent passenger lane if allowsContinuation=False
            class _BestLanesVehApi:
                def getBestLanes(self, vid: str) -> tuple[tuple[object, ...], ...]:
                    return (
                        ("bike_right_pass_left_1", 100.0, 0.0, 0, True, ("bike_right_pass_left_1",)),
                        ("bike_right_pass_left_2", 30.0, 0.0, -1, False, ("bike_right_pass_left_2",)),
                    )

            class _FakeConn:
                vehicle = _BestLanesVehApi()

            class _FakeBackend:
                is_running = True
                conn = _FakeConn()

            saved_backend = env._backend
            saved_last_snap = env._last_snapshot
            try:
                cont_snap = _single_snap("bike_right_pass_left", 1, 3)
                env._backend = _FakeBackend()  # type: ignore[assignment]
                env._last_snapshot = cont_snap
                m_no_cont = env.get_action_mask("av_0", snapshot=cont_snap)
                # Left passenger lane (idx 5) masked because allowsContinuation=False
                assert list(m_no_cont) == [True, True, True, True, True, False, False]
            finally:
                env._backend = saved_backend
                env._last_snapshot = saved_last_snap
        finally:
            env._net = saved_net

        # 8. Baseline policy 7-action mask compatibility
        idm_pol = IDMPolicy(env=env)
        rand_pol = RandomPolicy(num_actions=7, seed=42)
        assert idm_pol.num_actions == 7
        assert idm_pol.select_action(action_mask=m_red_close) == 4  # yield_stop fallback
        for _ in range(20):
            act = rand_pol.select_action(action_mask=m_red_close)
            assert bool(m_red_close[act]) is True

        # 9. Live rollout invariant check: action_mask is bool[7] and never all-False on every reset/step
        rng = np.random.default_rng(7)
        obs, infos = env.reset(seed=7)
        for aid in env.agents:
            m = infos[aid]["action_mask"]
            assert isinstance(m, np.ndarray) and m.dtype == np.bool_ and m.shape == (7,)
            assert bool(m.any())

        for _ in range(30):
            if not env.agents:
                break
            actions = {
                aid: int(rng.choice(np.flatnonzero(infos[aid]["action_mask"])))
                for aid in env.agents
            }
            obs, rewards, terms, truncs, infos = env.step(actions)
            for aid, info in infos.items():
                m = info["action_mask"]
                assert isinstance(m, np.ndarray) and m.dtype == np.bool_ and m.shape == (7,)
                assert bool(m.any()), f"All-False action_mask encountered for {aid}!"
    finally:
        env.close()


def test_p1_symmetric_actions_dilemma_zone_and_turning_speed() -> None:
    """Verify exact zero-drift 7-action deltas, yellow dilemma zone pass-through, and junction turning limit."""
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")
    env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl")
    try:
        # 1. Exact zero-drift symmetric longitudinal action deltas
        assert env.action_names == EXPECTED_ACTIONS
        assert math.isclose(env.accel_delta, 2.0, abs_tol=1e-9)
        assert math.isclose(env.strong_accel_delta, 2.5, abs_tol=1e-9)
        assert math.isclose(env.decel_delta, -1.0, abs_tol=1e-9)
        assert math.isclose(env.yield_decel, -3.5, abs_tol=1e-9)
        assert math.isclose(
            env.accel_delta + env.strong_accel_delta + env.decel_delta + env.yield_decel,
            0.0,
            abs_tol=1e-9,
        )

        # 2. Yellow-light dilemma zone (P1-10)
        # At v = 10.0 m/s, yield_decel = -3.5 m/s^2:
        # d_min_stop = 10^2 / (2 * 3.5) + 1.5 = 15.7857 m
        # stop_trigger_dist = max(8.0, 10^2 / (2 * 3.0) + 4.0) = 20.6667 m
        d_min_stop = (10.0 * 10.0) / (2.0 * abs(env.yield_decel)) + env.RED_LIGHT_STOP_MARGIN_M
        assert 15.5 < d_min_stop < 16.0

        # Inside dilemma zone (tls_dist = 10.0 < d_min_stop): YELLOW allows pass-through!
        veh_yellow_dilemma = VehicleState(
            "av_0",
            0.0,
            0.0,
            speed=10.0,
            is_av=True,
            road_id="929171240#0",
            lane_index=0,
            num_lanes=2,
            tls_dist=10.0,
            tls_state="y",
            tls_is_green_or_none=False,
        )
        assert env._needs_red_light_stop(veh_yellow_dilemma) is False
        m_yellow_pass = env.get_action_mask(
            "av_0",
            snapshot=SimSnapshot(sim_time=5.0, vehicles={"av_0": veh_yellow_dilemma}, av_ids=("av_0",)),
        )
        assert bool(m_yellow_pass[0]) is True
        assert bool(m_yellow_pass[1]) is True
        assert bool(m_yellow_pass[2]) is True

        # Outside dilemma zone but inside stop trigger (d_min_stop <= 18.0 <= 20.67): YELLOW requires stop!
        veh_yellow_stop = copy.deepcopy(veh_yellow_dilemma)
        veh_yellow_stop.tls_dist = 18.0
        veh_yellow_stop.tls_state = "Y"
        assert env._needs_red_light_stop(veh_yellow_stop) is True
        m_yellow_stop = env.get_action_mask(
            "av_0",
            snapshot=SimSnapshot(sim_time=5.0, vehicles={"av_0": veh_yellow_stop}, av_ids=("av_0",)),
        )
        assert bool(m_yellow_stop[0]) is False
        assert bool(m_yellow_stop[1]) is False
        assert bool(m_yellow_stop[2]) is False
        assert bool(m_yellow_stop[3]) is True and bool(m_yellow_stop[4]) is True

        # Same close distance (10.0m) under RED light STILL requires stop!
        veh_red_close = copy.deepcopy(veh_yellow_dilemma)
        veh_red_close.tls_state = "r"
        assert env._needs_red_light_stop(veh_red_close) is True

        # 3. Junction turning speed limit (P1-12): allowed_speed caps RL commands inside internal ':' edges
        veh_turning = VehicleState(
            "av_0",
            0.0,
            0.0,
            speed=5.4,
            is_av=True,
            road_id=":cluster_0",
            lane_id=":cluster_0_0_0",
            lane_index=0,
            num_lanes=1,
            is_in_junction=True,
            allowed_speed=5.5,
            max_speed=13.89,
        )
        assert math.isclose(env._edge_speed_limit(veh_turning), 5.5, abs_tol=1e-9)

        # Speed limit cannot exceed env.max_speed even if allowed_speed is larger
        veh_fast_allowed = copy.deepcopy(veh_turning)
        veh_fast_allowed.allowed_speed = 25.0
        assert math.isclose(env._edge_speed_limit(veh_fast_allowed), env.max_speed, abs_tol=1e-9)

        # Verify _apply_rl_substep_actions applies strong_accel_delta AND respects allowed_speed cap
        speed_cmds: list[tuple[str, float]] = []

        class _SpyVehApi:
            def getIDList(self) -> list[str]:
                return ["av_0"]

            def setSpeed(self, vid: str, speed: float) -> None:
                speed_cmds.append((vid, speed))

            def changeLane(self, vid: str, lane_idx: int, duration: float) -> None:
                pass

        class _SpyConn:
            vehicle = _SpyVehApi()

        full_mask = {"av_0": np.array([True, True, True, True, True, False, False], dtype=bool)}
        # strong_accel (idx 2) from 5.4 m/s inside turning junction (allowed_speed=5.5) caps at 5.5
        env._apply_rl_substep_actions(
            _SpyConn(), ["av_0"], {"av_0": 2}, {"av_0": veh_turning}, full_mask, 0
        )
        assert math.isclose(speed_cmds[-1][1], 5.5, abs_tol=1e-9)

        # strong_accel (idx 2) on straight edge (allowed_speed=13.89) applies +2.5 * 0.1 = +0.25 m/s
        veh_straight = VehicleState(
            "av_0", 0.0, 0.0, speed=4.0, is_av=True, road_id="e0", allowed_speed=13.89
        )
        env._apply_rl_substep_actions(
            _SpyConn(), ["av_0"], {"av_0": 2}, {"av_0": veh_straight}, full_mask, 0
        )
        assert math.isclose(speed_cmds[-1][1], 4.0 + 2.5 * 0.1, abs_tol=1e-9)
    finally:
        env.close()


def test_p1_conflict_filter_and_split_av_cyclist_metrics() -> None:
    """Verify is_forward_or_crossing_conflict, per-vehicle collision dedup, and AV-Cyclist TTC metrics."""
    av = VehicleState(
        "av_0", x=0.0, y=0.0, speed=8.0, angle_deg=0.0, vclass="passenger", is_av=True, length=4.5, width=1.8
    )

    # 1. Rear parallel follower strictly behind ego (rel_long = -8.0 < -2.25, cos_hdg = 1.0 > 0.7) -> excluded
    rear_car = VehicleState(
        "hdv_rear", x=0.0, y=-8.0, speed=12.0, angle_deg=0.0, vclass="passenger", length=4.5, width=1.8
    )
    assert is_forward_or_crossing_conflict(av, rear_car) is False

    # Rear parallel follower in adjacent lane slightly angled (cos(20 deg) = 0.94 > 0.7) -> excluded
    rear_adj = VehicleState(
        "hdv_rear_adj", x=3.2, y=-6.0, speed=11.0, angle_deg=20.0, vclass="passenger", length=4.5, width=1.8
    )
    assert is_forward_or_crossing_conflict(av, rear_adj) is False

    # 2. Stopped queue (both speeds < 0.25 m/s) -> excluded even when directly ahead
    av_stopped = VehicleState(
        "av_0", x=0.0, y=0.0, speed=0.1, angle_deg=0.0, vclass="passenger", is_av=True
    )
    lead_stopped = VehicleState(
        "hdv_stopped", x=0.0, y=6.0, speed=0.0, angle_deg=0.0, vclass="passenger"
    )
    assert is_forward_or_crossing_conflict(av_stopped, lead_stopped) is False

    # 3. Forward same-lane leader -> included
    lead_car = VehicleState(
        "hdv_lead", x=0.0, y=14.8, speed=3.0, angle_deg=0.0, vclass="passenger", length=4.5, width=1.8
    )
    assert is_forward_or_crossing_conflict(av, lead_car) is True

    # 4. Perpendicular crossing cyclist -> included (even if slightly behind ego center, cos_hdg = 0 <= 0.7)
    cross_bike = VehicleState(
        "bike_cross", x=5.0, y=8.0, speed=5.0, angle_deg=270.0, vclass="bicycle", length=1.7, width=0.65
    )
    assert is_forward_or_crossing_conflict(av, cross_bike) is True
    cross_bike_slightly_behind = VehicleState(
        "bike_cross_2", x=5.0, y=-3.0, speed=5.0, angle_deg=270.0, vclass="bicycle", length=1.7, width=0.65
    )
    assert is_forward_or_crossing_conflict(av, cross_bike_slightly_behind) is True

    # 5. Oncoming head-on vehicle -> included
    oncoming = VehicleState(
        "hdv_oncoming", x=0.0, y=20.0, speed=8.0, angle_deg=180.0, vclass="passenger"
    )
    assert is_forward_or_crossing_conflict(av, oncoming) is True

    # 6. MetricsTracker split AV-Cyclist TTC & conflict filtering
    tracker = MetricsTracker(ttc_threshold=3.0, ttc_horizon=5.0, ttc_margin=0.30)
    tracker.reset(expected_av_ids=("av_0",), expected_cyclist_ids=("bike_0",))

    # Substep 1: ONLY rear follower (fast, would have had finite TTC if unfiltered) + stopped queue
    #            + safe distant cyclist -> ZERO risk steps, inf MinTTC & inf CycMinTTC!
    safe_bike = VehicleState(
        "bike_0", x=25.0, y=25.0, speed=4.0, angle_deg=0.0, vclass="bicycle", length=1.7, width=0.65
    )
    snap_rear_only = SimSnapshot(
        sim_time=0.1,
        vehicles={"av_0": av, "hdv_rear": rear_car, "bike_0": safe_bike},
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    tracker.update(snap_rear_only)
    m1 = tracker.compute()
    assert m1.av_active_substeps == 1
    assert m1.av_cyclist_coactive_substeps == 1
    assert m1.ttc_risk_steps == 0
    assert m1.av_cyclist_ttc_risk_steps == 0
    assert math.isinf(m1.min_ttc)
    assert math.isinf(m1.av_cyclist_min_ttc)

    # Substep 2: Forward AV-HDV conflict (TTC = 2.0s) while cyclist is safe -> updates min_ttc ONLY!
    snap_car_conflict = SimSnapshot(
        sim_time=0.2,
        vehicles={"av_0": av, "hdv_lead": lead_car, "bike_0": safe_bike},
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    tracker.update(snap_car_conflict)
    m2 = tracker.compute()
    assert math.isclose(m2.min_ttc, 2.0, abs_tol=1e-9)
    assert m2.ttc_risk_steps == 1
    assert math.isinf(m2.av_cyclist_min_ttc), "AV-HDV conflict must NOT pollute av_cyclist_min_ttc"
    assert m2.av_cyclist_ttc_risk_steps == 0

    # Substep 3: Perpendicular AV-Cyclist conflict (TTC = 0.640625s) -> updates BOTH!
    av_cross = VehicleState(
        "av_0", x=0.0, y=-8.0, speed=8.0, angle_deg=0.0, vclass="passenger", is_av=True, length=4.5, width=1.8
    )
    bike_cross = VehicleState(
        "bike_0", x=5.0, y=0.0, speed=5.0, angle_deg=270.0, vclass="bicycle", length=1.7, width=0.65
    )
    snap_cyc_conflict = SimSnapshot(
        sim_time=0.3,
        vehicles={"av_0": av_cross, "bike_0": bike_cross},
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    tracker.update(snap_cyc_conflict)
    m3 = tracker.compute()
    assert m3.av_active_substeps == 3
    assert m3.av_cyclist_coactive_substeps == 3
    assert math.isclose(m3.min_ttc, 0.640625, abs_tol=1e-9)
    assert math.isclose(m3.av_cyclist_min_ttc, 0.640625, abs_tol=1e-9)
    assert m3.ttc_risk_steps == 2
    assert m3.av_cyclist_ttc_risk_steps == 1
    assert math.isclose(m3.ttc_risk_rate, 2.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(m3.av_cyclist_ttc_risk_rate, 1.0 / 3.0, abs_tol=1e-9)

    # Substep 4: Per-vehicle collision dedup (stuck av_0 hits bike_0 AND hdv_0 across substeps -> counted ONCE)
    snap_multi_hit_1 = SimSnapshot(
        sim_time=0.4,
        vehicles={"av_0": av_cross, "bike_0": bike_cross, "hdv_0": lead_car},
        collisions=(
            CollisionRecord("av_0", "hdv_0", "passenger", "passenger"),
            CollisionRecord("av_0", "bike_0", "passenger", "bicycle"),
        ),
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    snap_multi_hit_2 = SimSnapshot(
        sim_time=0.5,
        vehicles={"av_0": av_cross, "hdv_rear": rear_car},
        collisions=(CollisionRecord("hdv_rear", "av_0", "passenger", "passenger"),),
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    tracker.update(snap_multi_hit_1)
    tracker.update(snap_multi_hit_2)
    m4 = tracker.compute()
    assert m4.total_collisions == 1, f"Expected per-vehicle dedup total=1, got {m4.total_collisions}"
    assert m4.cyclist_collisions == 1, f"Expected prioritized AV-cyclist attribution=1, got {m4.cyclist_collisions}"


def test_reward_and_metrics_contracts() -> None:
    """Verify TTC monotonicity, collision weighting, P1-9 idle/comfort attribution, and MetricsTracker."""
    rcfg = RewardConfig()
    calc = RewardCalculator(rcfg)

    # Exponential TTC penalty monotonicity: 0 at >= T, strictly more negative as TTC -> 0
    assert calc.ttc_penalty(5.0) == 0.0
    assert calc.ttc_penalty(3.0) == 0.0
    p_2 = calc.ttc_penalty(2.0)
    p_1 = calc.ttc_penalty(1.0)
    p_0 = calc.ttc_penalty(0.0)
    assert 0.0 > p_2 > p_1 > p_0
    assert math.isclose(p_0, rcfg.w_ttc, rel_tol=1e-6)

    # Compute 2D TTC closing vs separating
    assert compute_2d_ttc((0.0, 0.0), (10.0, 0.0), (13.0, 0.0), (0.0, 0.0), radius_sum=3.0, horizon=5.0) == 1.0
    assert compute_2d_ttc((0.0, 0.0), (-10.0, 0.0), (13.0, 0.0), (0.0, 0.0), radius_sum=3.0, horizon=5.0) == 5.0

    # Waiting-to-spawn AV receives 0.0 reward with no idle penalty
    empty = SimSnapshot(sim_time=0.2, vehicles={}, av_ids=("av_0",))
    bd_wait = calc.compute_agent_reward("av_0", empty)
    assert bd_wait.total == 0.0 and bd_wait.idle == 0.0

    # 1. Idle penalty applied when stopped on green with far leader (leader_gap=60m) and no front cyclist
    stopped_free = SimSnapshot(
        sim_time=1.0,
        vehicles={
            "av_0": VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, is_av=True, tls_dist=30.0, tls_is_green_or_none=True, leader_gap=60.0
            )
        },
        av_ids=("av_0",),
    )
    assert calc.compute_agent_reward("av_0", stopped_free).idle == rcfg.w_idle_penalty

    # 2. Idle penalty EXEMPTED at red light (tls_dist <= 15m)
    stopped_red = SimSnapshot(
        sim_time=1.0,
        vehicles={
            "av_0": VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, is_av=True, tls_dist=5.0, tls_is_green_or_none=False, leader_gap=60.0
            )
        },
        av_ids=("av_0",),
    )
    assert calc.compute_agent_reward("av_0", stopped_red).idle == 0.0

    # 3. P1-9: Idle penalty EXEMPTED when queued behind leader (leader_gap <= 8m)
    stopped_queue = SimSnapshot(
        sim_time=1.0,
        vehicles={
            "av_0": VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, is_av=True, tls_dist=30.0, tls_is_green_or_none=True, leader_gap=6.5
            )
        },
        av_ids=("av_0",),
    )
    assert calc.compute_agent_reward("av_0", stopped_queue).idle == 0.0

    # Leader just beyond 8m queue threshold (leader_gap=12m) does NOT exempt idle
    stopped_far_leader = SimSnapshot(
        sim_time=1.0,
        vehicles={
            "av_0": VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, is_av=True, tls_dist=30.0, tls_is_green_or_none=True, leader_gap=12.0
            )
        },
        av_ids=("av_0",),
    )
    assert calc.compute_agent_reward("av_0", stopped_far_leader).idle == rcfg.w_idle_penalty

    # 4. P1-9: Idle penalty EXEMPTED for cyclist in front/conflict cone, NOT for unrelated cyclist 14m behind!
    stopped_yield_front_bike = SimSnapshot(
        sim_time=1.0,
        vehicles={
            "av_0": VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, angle_deg=0.0, is_av=True, tls_dist=30.0, tls_is_green_or_none=True
            ),
            # Directly 8m ahead in ego heading frame (North = +y)
            "bike_0": VehicleState("bike_0", 0.0, 8.0, speed=4.0, angle_deg=90.0, vclass="bicycle"),
        },
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    assert calc.compute_agent_reward("av_0", stopped_yield_front_bike).idle == 0.0

    stopped_bike_14m_behind = SimSnapshot(
        sim_time=1.0,
        vehicles={
            "av_0": VehicleState(
                "av_0", 0.0, 0.0, speed=0.0, angle_deg=0.0, is_av=True, tls_dist=30.0, tls_is_green_or_none=True
            ),
            # Unrelated cyclist 14m behind AV (rel_long = -14.0m) -> MUST NOT exempt idle!
            "bike_0": VehicleState("bike_0", 0.0, -14.0, speed=4.0, angle_deg=180.0, vclass="bicycle"),
        },
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    assert calc.compute_agent_reward("av_0", stopped_bike_14m_behind).idle == rcfg.w_idle_penalty

    # 5. P1-9: Cyclist comfort attribution — braking for own red light does NOT blame AV
    bike_braking_own_red = SimSnapshot(
        sim_time=1.5,
        vehicles={
            # AV ahead of cyclist (distance 8m > safe_clearance_m=2.5m), green for AV
            "av_0": VehicleState(
                "av_0", 0.0, 8.0, speed=8.0, angle_deg=0.0, is_av=True, tls_dist=30.0, tls_is_green_or_none=True
            ),
            # Cyclist braking hard (-3.5 m/s^2) for its OWN red light 5m ahead
            "bike_0": VehicleState(
                "bike_0",
                0.0,
                0.0,
                speed=3.0,
                angle_deg=0.0,
                accel=-3.5,
                vclass="bicycle",
                tls_dist=5.0,
                tls_is_green_or_none=False,
            ),
        },
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    assert calc.compute_agent_reward("av_0", bike_braking_own_red).cyclist_comfort == 0.0

    # Cyclist braking hard on GREEN while AV is behind cyclist (outside cyclist's forward cone) -> no blame
    bike_braking_av_behind = SimSnapshot(
        sim_time=1.5,
        vehicles={
            "av_0": VehicleState(
                "av_0", 0.0, -10.0, speed=5.0, angle_deg=0.0, is_av=True, tls_dist=30.0, tls_is_green_or_none=True
            ),
            "bike_0": VehicleState(
                "bike_0",
                0.0,
                0.0,
                speed=5.0,
                angle_deg=0.0,
                accel=-3.5,
                vclass="bicycle",
                tls_dist=30.0,
                tls_is_green_or_none=True,
            ),
        },
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    assert calc.compute_agent_reward("av_0", bike_braking_av_behind).cyclist_comfort == 0.0

    # Cyclist braking hard on GREEN because AV is right in cyclist's forward conflict cone -> penalized!
    bike_braking_for_av = SimSnapshot(
        sim_time=1.5,
        vehicles={
            "av_0": VehicleState(
                "av_0", 0.0, 8.0, speed=4.0, angle_deg=90.0, is_av=True, tls_dist=30.0, tls_is_green_or_none=True
            ),
            "bike_0": VehicleState(
                "bike_0",
                0.0,
                0.0,
                speed=5.0,
                angle_deg=0.0,
                accel=-3.5,
                vclass="bicycle",
                tls_dist=30.0,
                tls_is_green_or_none=True,
            ),
        },
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    assert calc.compute_agent_reward("av_0", bike_braking_for_av).cyclist_comfort < 0.0

    # 6. Rear parallel car does NOT incur AV TTC penalty in RewardCalculator
    rear_follower_snap = SimSnapshot(
        sim_time=2.0,
        vehicles={
            "av_0": VehicleState("av_0", 0.0, 0.0, speed=6.0, angle_deg=0.0, is_av=True),
            "hdv_rear": VehicleState("hdv_rear", 0.0, -8.0, speed=12.0, angle_deg=0.0),
        },
        av_ids=("av_0",),
    )
    bd_rear = calc.compute_agent_reward("av_0", rear_follower_snap)
    assert bd_rear.min_ttc == rcfg.ttc_horizon
    assert bd_rear.ttc == 0.0

    # Cyclist collision vs passenger collision weighting
    col_bike = SimSnapshot(
        sim_time=2.0,
        vehicles={"av_0": VehicleState("av_0", 0.0, 0.0, speed=5.0, is_av=True)},
        collisions=(CollisionRecord("av_0", "bike_0", "passenger", "bicycle"),),
        av_ids=("av_0",),
    )
    col_car = SimSnapshot(
        sim_time=2.0,
        vehicles={"av_0": VehicleState("av_0", 0.0, 0.0, speed=5.0, is_av=True)},
        collisions=(CollisionRecord("av_0", "hdv_0", "passenger", "passenger"),),
        av_ids=("av_0",),
    )
    assert calc.compute_agent_reward("av_0", col_bike).collision == rcfg.w_cyclist_collision
    assert calc.compute_agent_reward("av_0", col_car).collision == rcfg.w_collision

    # MetricsTracker deduplicates consecutive warn substeps and tracks connector queues
    tracker = MetricsTracker(ttc_threshold=3.0, connector_edge_ids=("711422949#2",))
    tracker.reset(expected_av_ids=("av_0",), expected_cyclist_ids=("bike_0",))
    snap1 = SimSnapshot(
        sim_time=0.1,
        vehicles={
            "av_0": VehicleState("av_0", 0.0, 0.0, speed=5.0, is_av=True, road_id="711422949#2"),
            "hdv_0": VehicleState("hdv_0", 10.0, 0.0, speed=5.0, road_id="711422949#2"),
            "bike_0": VehicleState("bike_0", 2.0, 0.0, speed=4.0, vclass="bicycle", road_id="cyc_0"),
        },
        collisions=(CollisionRecord("av_0", "bike_0", "passenger", "bicycle"),),
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    snap2 = copy.deepcopy(snap1)
    snap2.sim_time = 0.2
    snap2.arrived_ids = ("bike_0",)
    tracker.update(snap1)
    tracker.update(snap2)
    m = tracker.compute()
    assert m.total_collisions == 1  # deduplicated across consecutive substeps
    assert m.cyclist_collisions == 1
    assert m.max_connector_queue == 2
    assert m.cyclist_passing_rate == 0.0  # collided cyclist excluded from safe arrivals

    # Verify av_mean_stop_time, av_timeout, and cyclist_drain_censored flags in MetricsTracker
    stop_tracker = MetricsTracker(ttc_threshold=3.0, step_length=0.1, stop_speed_threshold=0.1)
    stop_tracker.reset(expected_av_ids=("av_0", "av_1"), expected_cyclist_ids=("bike_0",))
    for step_idx in range(3):
        stop_tracker.update(
            SimSnapshot(
                sim_time=0.1 * (step_idx + 1),
                vehicles={
                    "av_0": VehicleState("av_0", 0.0, 0.0, speed=0.05, is_av=True),
                    "av_1": VehicleState("av_1", 20.0, 0.0, speed=5.0, is_av=True),
                },
                av_ids=("av_0", "av_1"),
            )
        )
    stop_tracker.set_episode_flags(
        av_timeout=True, cyclist_drain_censored=True, gridlock=True
    )
    sm = stop_tracker.compute()
    assert math.isclose(sm.av_mean_stop_time, 0.15, abs_tol=1e-9)  # 3 * 0.1s / 2 spawned AVs
    assert sm.av_timeout is True
    assert sm.cyclist_drain_censored is True
    assert sm.gridlock is True


def test_route_generator_and_backend_contract() -> None:
    """Verify RouteGenerator IDM vTypes, utbm_2int/utbm_trimmed support, and SumoBackend mingap CLI."""
    cfg_hard = load_config(REPO_ROOT / "configs" / "env" / "utbm_hard_v2.yaml")
    rg_2int = RouteGenerator.from_env_config(cfg_hard, repo_root=REPO_ROOT)
    assert "711422949#2" in rg_2int.connector_edge_ids
    # Keep micro-median blocking surgical (only passenger-multiway 29278782) so SW/NW arms
    # remain full two-way arterials, while eliminating unsignalized <1m bike-stub ring locks.
    assert rg_2int._micro_median_pairs == [("-29278782", "29278782")]
    assert len(rg_2int.passenger_routes) == 30
    assert rg_2int.config.cyclist_route_policy == "sidepath_aware"
    # The legacy 50:50 pool is retained for the balanced_legacy ablation, but the
    # default sidepath-aware pool is smaller and excludes long carriageway riding.
    assert len(rg_2int.legacy_bicycle_routes) >= 50
    assert len(rg_2int.sidepath_bicycle_routes) == 11
    assert len(rg_2int.bicycle_routes) == 11
    assert sum(1 for r in rg_2int.bicycle_routes if r.uses_dedicated_cycleway and r.longitudinal_mixed_m <= 1e-9) == 2
    assert sum(1 for r in rg_2int.bicycle_routes if r.uses_dedicated_cycleway and r.longitudinal_mixed_m > 1e-9) == 7
    assert sum(1 for r in rg_2int.bicycle_routes if not r.uses_dedicated_cycleway) == 2
    blocked_sample = rg_2int._sample_blocked_median_edges(random.Random(0))
    eligible_passenger = [
        r for r in rg_2int.passenger_routes if not any(eid in blocked_sample for eid in r.edges)
    ]
    assert len(eligible_passenger) >= 20
    assert {"-572710286#3", "572710286#3", "-30694533#0", "30694533#0"} <= (
        rg_2int._unsignalized_micro_mixed_stubs
    )
    assert len(rg_2int.bicycle_routes) == 11
    advanced_mixed_types = {
        "highway.primary",
        "highway.secondary",
        "highway.tertiary",
        "highway.trunk",
    }
    for bike_route in rg_2int.bicycle_routes:
        assert not rg_2int._uses_unsignalized_micro_bike_stub_turn(bike_route)
        edge_pairs = set(zip(bike_route.edges, bike_route.edges[1:]))
        assert ("-572710286#3", "1076769603#1") not in edge_pairs
        assert ("1076769602#0", "-30694533#0") not in edge_pairs
        assert 0.0 <= bike_route.mixed_lane_ratio <= 1.0
        # Sidepath-aware default must not retain long mixed riding on a main road
        # or on a road with a parallel bike-only sidepath.
        for eid in bike_route.edges:
            edge = rg_2int.net.getEdge(eid)
            if edge.allows("passenger") and edge.getLength() >= 5.0:
                assert edge.getType() not in advanced_mixed_types
                assert eid not in rg_2int._parallel_sidepath_mixed_edges
    assert 950.0 < rg_2int.zone_center_xy[0] < 1200.0
    assert 4950.0 < rg_2int.zone_center_xy[1] < 5200.0

    with tempfile.TemporaryDirectory(prefix="test_rg_") as tmp:
        rou_path = Path(tmp) / "ep_hard.rou.xml"
        plan = rg_2int.write_episode_routes(rou_path, seed=123)
        assert plan.route_file.exists()
        assert len(plan.av_ids) == 11
        assert len(plan.cyclist_ids) == 6
        assert len(plan.hdv_ids) == 19
        assert plan.depart_times["av_0"] == 0.0
        assert max(plan.depart_times.values()) > 20.0  # staggered departures

        # P0-3: Verify carFollowModel="IDM" for both av_car and car + av_car accel="2.5"
        root = ET.parse(rou_path).getroot()
        vtypes = {el.attrib["id"]: el.attrib for el in root.findall("vType")}
        assert "av_car" in vtypes and "car" in vtypes
        assert vtypes["av_car"].get("carFollowModel") == "IDM"
        assert vtypes["car"].get("carFollowModel") == "IDM"
        assert math.isclose(float(vtypes["av_car"]["accel"]), 2.5, abs_tol=1e-6)

        # Also check standalone default maps/utbm/utbm_2int.rou.xml has IDM vTypes
        default_root = ET.parse(REPO_ROOT / "maps" / "utbm" / "utbm_2int.rou.xml").getroot()
        default_vtypes = {el.attrib["id"]: el.attrib for el in default_root.findall("vType")}
        assert default_vtypes["av_car"].get("carFollowModel") == "IDM"
        assert default_vtypes["car"].get("carFollowModel") == "IDM"

        # Generalization check on full utbm_trimmed.net.xml
        rg_trim = RouteGenerator(REPO_ROOT / "maps" / "utbm" / "utbm_trimmed.net.xml", config=cfg_hard)
        plan_trim = rg_trim.write_episode_routes(Path(tmp) / "ep_trim.rou.xml", seed=123)
        assert plan_trim.route_file.exists()
        assert len(plan_trim.av_ids) == 11

    # SumoBackend command generation for traci and libsumo (including P0-2 collision_mingap_factor=0.0)
    for backend_name in ("traci", "libsumo"):
        bcfg = SumoBackendConfig.from_dict({**cfg_hard["sim"], "backend": backend_name})
        assert bcfg.collision_mingap_factor == 0.0
        backend = SumoBackend(bcfg)
        cmd = backend.build_cmd(route_file="dummy.rou.xml", seed=99)
        assert "--step-length" in cmd and "0.1" in cmd
        assert "--collision.check-junctions" in cmd and "true" in cmd
        assert "--collision.mingap-factor" in cmd
        mf_idx = cmd.index("--collision.mingap-factor")
        assert math.isclose(float(cmd[mf_idx + 1]), 0.0, abs_tol=1e-9)
        assert "--time-to-teleport" in cmd and "-1" in cmd
        assert "--route-files" in cmd and "dummy.rou.xml" in cmd
        assert "--seed" in cmd and "99" in cmd
        backend.close()  # idempotent even before start()

    # libsumo with gui=True warns cleanly and falls back headless
    lib_gui = SumoBackend(SumoBackendConfig(backend="libsumo", gui=True, net_file="maps/utbm/utbm_2int.net.xml"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cmd_gui = lib_gui.build_cmd()
    assert any("libsumo" in str(w.message).lower() for w in caught)
    assert "--start" not in cmd_gui


def test_p2_libsumo_singleton_slot_capacity_and_temp_rou_cleanup() -> None:
    """Verify P2 libsumo singleton guard, global slot capacity ValueError, and temp .rou.xml cleanup."""
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")

    # 1. Slot capacity assertions raise ValueError when exceeding global state capacities
    for key, bad_val in (("num_avs", 13), ("num_cyclists", 7), ("num_hdvs", 21)):
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["scenario"][key] = bad_val
        try:
            AVCyclistParallelEnv(bad_cfg)
        except ValueError as exc:
            assert key in str(exc) or "max_global" in str(exc)
        else:
            raise AssertionError(f"Expected ValueError for scenario.{key}={bad_val}")

    # 2. libsumo process-wide singleton guard raises RuntimeError on concurrent start()
    bcfg = SumoBackendConfig(
        backend="libsumo",
        sumocfg_file=str(REPO_ROOT / "maps" / "utbm" / "utbm_2int.sumocfg"),
        net_file=str(REPO_ROOT / "maps" / "utbm" / "utbm_2int.net.xml"),
        route_file=str(REPO_ROOT / "maps" / "utbm" / "utbm_2int.rou.xml"),
    )
    b1 = SumoBackend(bcfg)
    b2 = SumoBackend(bcfg)
    try:
        b1.start(seed=0)
        assert b1.is_running is True

        try:
            b2.start(seed=1)
        except RuntimeError as exc:
            assert "libsumo" in str(exc).lower()
        else:
            raise AssertionError("Expected RuntimeError when second SumoBackend starts libsumo")

        # Non-owner close() must NOT tear down active owner's libsumo session
        b2.close()
        assert b1.is_running is True
        b1.step()

        # Once owner closes, second SumoBackend can cleanly acquire libsumo
        b1.close()
        assert b1.is_running is False
        b2.start(seed=1)
        assert b2.is_running is True
    finally:
        b1.close()
        b2.close()

    # 3. Temp .rou.xml from episode 1 is deleted on episode 2 reset() (and final cleaned on close())
    env = AVCyclistParallelEnv(cfg, backend="libsumo")
    try:
        env.reset(seed=0)
        rou_ep1 = env._last_tmp_rou_path
        assert rou_ep1 is not None and rou_ep1.exists()

        env.reset(seed=1)
        rou_ep2 = env._last_tmp_rou_path
        assert rou_ep2 is not None and rou_ep2.exists()
        assert rou_ep2 != rou_ep1
        assert not rou_ep1.exists(), f"Expected episode 1 temp route file deleted: {rou_ep1}"
    finally:
        env.close()
    assert not rou_ep2.exists(), f"Expected episode 2 temp route file cleaned on close: {rou_ep2}"


def test_pettingzoo_parallel_api() -> None:
    """Run PettingZoo official parallel_api_test(env, num_cycles=20) on AVCyclistParallelEnv."""
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")
    env = AVCyclistParallelEnv(cfg, backend="libsumo")
    try:
        parallel_api_test(env, num_cycles=20)
    finally:
        env.close()


def test_obb_ttc_adjacent_parallel_lanes_zero_false_positive() -> None:
    """Verify OBB-TTC gives zero false-positive TTC alarms for adjacent parallel lanes."""
    horizon = 5.0
    margin = 0.30

    av = VehicleState(
        veh_id="av_0",
        x=0.0,
        y=0.0,
        speed=10.0,
        angle_deg=0.0,
        vclass="passenger",
        is_av=True,
        length=4.5,
        width=1.8,
    )

    # Adjacent parallel bike lane (2.4m lateral separation): approaching, overlapping-y, and abreast
    for dy in (10.0, 1.5, 0.0, -2.0):
        bike = VehicleState(
            veh_id="bike_0",
            x=2.4,
            y=dy,
            speed=4.0,
            angle_deg=0.0,
            vclass="bicycle",
            length=1.7,
            width=0.65,
        )
        ttc_ab = compute_obb_ttc(av, bike, margin=margin, horizon=horizon)
        ttc_ba = compute_obb_ttc(bike, av, margin=margin, horizon=horizon)
        assert ttc_ab == horizon, f"False-positive bike TTC={ttc_ab} at dy={dy}"
        assert ttc_ba == horizon, f"Asymmetric bike TTC={ttc_ba} at dy={dy}"

    # Adjacent parallel car lane (3.2m lateral separation): approaching and abreast
    for dy in (8.0, 0.0, -3.0):
        car = VehicleState(
            veh_id="hdv_0",
            x=-3.2,
            y=dy,
            speed=6.0,
            angle_deg=0.0,
            vclass="passenger",
            length=4.5,
            width=1.8,
        )
        ttc_ac = compute_obb_ttc(av, car, margin=margin, horizon=horizon)
        ttc_ca = compute_obb_ttc(car, av, margin=margin, horizon=horizon)
        assert ttc_ac == horizon, f"False-positive car TTC={ttc_ac} at dy={dy}"
        assert ttc_ca == horizon, f"Asymmetric car TTC={ttc_ca} at dy={dy}"

    # Full pipeline check (ObservationBuilder, RewardCalculator, MetricsTracker): ZERO false-positive risk
    bike_abreast = VehicleState(
        veh_id="bike_0",
        x=2.4,
        y=0.5,
        speed=4.0,
        angle_deg=0.0,
        vclass="bicycle",
        length=1.7,
        width=0.65,
    )
    car_abreast = VehicleState(
        veh_id="hdv_0",
        x=-3.2,
        y=0.5,
        speed=6.0,
        angle_deg=0.0,
        vclass="passenger",
        length=4.5,
        width=1.8,
    )
    snap = SimSnapshot(
        sim_time=5.0,
        vehicles={"av_0": av, "bike_0": bike_abreast, "hdv_0": car_abreast},
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )

    obs = ObservationBuilder(ObservationConfig()).build_obs(snap, "av_0")
    assert obs.shape == (53,)
    assert obs[11] == 1.0  # cyclist slot 0 populated (ego_dim = 11)
    assert math.isclose(float(obs[16]), 1.0, abs_tol=1e-6)  # min(ttc / 5.0, 1.0) == 1.0

    bd = RewardCalculator(RewardConfig()).compute_agent_reward("av_0", snap)
    assert bd.min_ttc == horizon
    assert bd.ttc == 0.0

    tracker = MetricsTracker(ttc_threshold=3.0, ttc_horizon=horizon, ttc_margin=margin)
    tracker.reset(expected_av_ids=("av_0",), expected_cyclist_ids=("bike_0",))
    tracker.update(snap)
    metrics = tracker.compute()
    assert metrics.ttc_risk_steps == 0
    assert metrics.ttc_risk_rate == 0.0
    assert math.isinf(metrics.min_ttc)
    assert metrics.av_cyclist_ttc_risk_steps == 0
    assert metrics.av_cyclist_ttc_risk_rate == 0.0
    assert math.isinf(metrics.av_cyclist_min_ttc)


def test_obb_ttc_true_conflicts() -> None:
    """Verify exact finite OBB-TTC for rear-end approach and perpendicular right-hook crossing."""
    horizon = 5.0
    margin = 0.30

    # 1. Same-lane rear-end approach: AV catching cyclist
    # Inflated half-lengths: (2.25 + 0.15) + (0.85 + 0.15) = 3.40m; gap = 12.4 - 3.4 = 9.0m; closing = 8.0 m/s
    av_rear = VehicleState(
        "av_0", x=0.0, y=0.0, speed=12.0, angle_deg=0.0, vclass="passenger", is_av=True, length=4.5, width=1.8
    )
    bike_lead = VehicleState(
        "bike_0", x=0.0, y=12.4, speed=4.0, angle_deg=0.0, vclass="bicycle", length=1.7, width=0.65
    )
    t_rear_bike = compute_obb_ttc(av_rear, bike_lead, margin=margin, horizon=horizon)
    assert 0.0 < t_rear_bike < 3.0
    assert math.isclose(t_rear_bike, 1.125, abs_tol=1e-9)

    # 2. Same-lane rear-end approach: AV catching lead car (Eastbound)
    # Inflated half-lengths: 2.40 + 2.40 = 4.80m; gap = 14.8 - 4.8 = 10.0m; closing = 5.0 m/s
    av_east = VehicleState(
        "av_0", x=0.0, y=0.0, speed=10.0, angle_deg=90.0, vclass="passenger", is_av=True, length=4.5, width=1.8
    )
    car_lead = VehicleState(
        "hdv_0", x=14.8, y=0.0, speed=5.0, angle_deg=90.0, vclass="passenger", length=4.5, width=1.8
    )
    t_rear_car = compute_obb_ttc(av_east, car_lead, margin=margin, horizon=horizon)
    assert 0.0 < t_rear_car < 3.0
    assert math.isclose(t_rear_car, 2.0, abs_tol=1e-9)

    # 3. Perpendicular right-hook intersection crossing
    # AV heading North from (0, -8) @ 8 m/s; cyclist heading West from (5, 0) @ 5 m/s.
    av_cross = VehicleState(
        "av_0", x=0.0, y=-8.0, speed=8.0, angle_deg=0.0, vclass="passenger", is_av=True, length=4.5, width=1.8
    )
    bike_cross = VehicleState(
        "bike_0", x=5.0, y=0.0, speed=5.0, angle_deg=270.0, vclass="bicycle", length=1.7, width=0.65
    )
    t_cross = compute_obb_ttc(av_cross, bike_cross, margin=margin, horizon=horizon)
    assert 0.0 < t_cross < 3.0
    assert math.isclose(t_cross, 0.640625, abs_tol=1e-9)
    assert math.isclose(
        compute_obb_ttc(bike_cross, av_cross, margin=margin, horizon=horizon),
        t_cross,
        abs_tol=1e-9,
    )

    # 4. Already-overlapping inflated OBBs: closing -> 0.0, separating -> horizon
    bike_overlap_close = VehicleState(
        "bike_close", x=0.0, y=2.0, speed=2.0, angle_deg=0.0, vclass="bicycle", length=1.7, width=0.65
    )
    assert compute_obb_ttc(av_rear, bike_overlap_close, margin=margin, horizon=horizon) == 0.0

    av_slow = VehicleState(
        "av_slow", x=0.0, y=0.0, speed=1.0, angle_deg=0.0, vclass="passenger", is_av=True, length=4.5, width=1.8
    )
    bike_overlap_sep = VehicleState(
        "bike_sep", x=0.0, y=2.0, speed=6.0, angle_deg=0.0, vclass="bicycle", length=1.7, width=0.65
    )
    assert compute_obb_ttc(av_slow, bike_overlap_sep, margin=margin, horizon=horizon) == horizon


def test_obb_ttc_invariance_and_geometric_center() -> None:
    """Verify OBB-TTC invariance and collect_snapshot center shift, accel clamp, turn intent & TLS."""

    def _transform(
        v: VehicleState,
        *,
        dx: float = 0.0,
        dy: float = 0.0,
        rotate_deg: float = 0.0,
        pivot: tuple[float, float] = (1052.27, 5068.55),
    ) -> VehicleState:
        theta = math.radians(rotate_deg)
        c, s = math.cos(theta), math.sin(theta)
        rx, ry = v.x - pivot[0], v.y - pivot[1]
        x_new = pivot[0] + rx * c + ry * s + dx
        y_new = pivot[1] - rx * s + ry * c + dy
        return VehicleState(
            veh_id=v.veh_id,
            x=x_new,
            y=y_new,
            speed=v.speed,
            angle_deg=(v.angle_deg + rotate_deg) % 360.0,
            vclass=v.vclass,
            is_av=v.is_av,
            length=v.length,
            width=v.width,
        )

    pairs = [
        (
            VehicleState("av_0", 1045.0, 5050.0, 8.0, 0.0, is_av=True, length=4.5, width=1.8),
            VehicleState("bike_0", 1050.0, 5058.0, 5.0, 270.0, vclass="bicycle", length=1.7, width=0.65),
        ),
        (
            VehicleState("av_0", 1040.0, 5040.0, 9.5, 15.0, is_av=True, length=4.5, width=1.8),
            VehicleState("bike_1", 1048.5, 5051.0, 4.8, 110.0, vclass="bicycle", length=1.7, width=0.65),
        ),
        (
            VehicleState("av_0", 1050.0, 5060.0, 10.0, 0.0, is_av=True, length=4.5, width=1.8),
            VehicleState("bike_2", 1052.4, 5062.0, 4.5, 0.0, vclass="bicycle", length=1.7, width=0.65),
        ),
    ]

    for v1, v2 in pairs:
        base_ttc = compute_obb_ttc(v1, v2, margin=0.30, horizon=5.0)
        base_dist = compute_obb_distance(v1, v2)
        base_conflict = is_forward_or_crossing_conflict(v1, v2)
        for dx, dy, rot in ((500.0, 300.0, 0.0), (0.0, 0.0, 37.0), (500.0, 300.0, 37.0)):
            tv1 = _transform(v1, dx=dx, dy=dy, rotate_deg=rot)
            tv2 = _transform(v2, dx=dx, dy=dy, rotate_deg=rot)
            assert math.isclose(
                compute_obb_ttc(tv1, tv2, margin=0.30, horizon=5.0),
                base_ttc,
                abs_tol=1e-9,
            )
            assert math.isclose(compute_obb_distance(tv1, tv2), base_dist, abs_tol=1e-9)
            assert is_forward_or_crossing_conflict(tv1, tv2) == base_conflict

    # Verify collect_snapshot() shifts front bumper to geometric center, clamps accel [-6, 4],
    # extracts remaining_distance, next_turn_intent, leader_gap, allowed_speed, and tls_states.
    mock_specs = {
        # vid: (pos, speed, angle, len, width, vclass, raw_accel, link_dir, leader, allowed_spd)
        "av_north": ((100.0, 200.0), 8.0, 0.0, 4.5, 1.8, "passenger", 18.0, "l", ("hdv_0", 7.5), 5.5),
        "av_east": ((120.0, 210.0), 6.0, 90.0, 4.5, 1.8, "passenger", -25.0, "r", None, 13.89),
        "bike_south": ((140.0, 220.0), 4.5, 180.0, 1.7, 0.65, "bicycle", -1.2, "s", None, 6.0),
        "bike_diag": ((160.0, 230.0), 5.0, 37.0, 1.7, 0.65, "bicycle", 0.5, "s", None, 6.0),
    }

    class _MockSim:
        def getTime(self) -> float:
            return 10.0

        def getDepartedIDList(self) -> tuple[str, ...]:
            return ()

        def getArrivedIDList(self) -> tuple[str, ...]:
            return ()

        def getCollisions(self) -> tuple[object, ...]:
            return ()

    class _MockVehicle:
        def getIDList(self) -> list[str]:
            return list(mock_specs.keys())

        def getPosition(self, vid: str) -> tuple[float, float]:
            return mock_specs[vid][0]

        def getSpeed(self, vid: str) -> float:
            return mock_specs[vid][1]

        def getAngle(self, vid: str) -> float:
            return mock_specs[vid][2]

        def getAcceleration(self, vid: str) -> float:
            return mock_specs[vid][6]

        def getVehicleClass(self, vid: str) -> str:
            return mock_specs[vid][5]

        def getRoadID(self, vid: str) -> str:
            return "e0"

        def getLaneID(self, vid: str) -> str:
            return "e0_0"

        def getLaneIndex(self, vid: str) -> int:
            return 0

        def getLanePosition(self, vid: str) -> float:
            return 10.0

        def getDistance(self, vid: str) -> float:
            return 10.0

        def getLength(self, vid: str) -> float:
            return mock_specs[vid][3]

        def getWidth(self, vid: str) -> float:
            return mock_specs[vid][4]

        def getMaxSpeed(self, vid: str) -> float:
            return 13.89

        def getAllowedSpeed(self, vid: str) -> float:
            return mock_specs[vid][9]

        def getRoute(self, vid: str) -> tuple[str, ...]:
            return ("e0", "e1")

        def getRouteIndex(self, vid: str) -> int:
            return 0

        def getNextLinks(self, vid: str) -> tuple[tuple[object, ...], ...]:
            d = mock_specs[vid][7]
            return (("e1_0", True, False, False, "", "M", d, 100.0),)

        def getLeader(self, vid: str, dist: float) -> tuple[str, float] | None:
            return mock_specs[vid][8]

        def getNextTLS(self, vid: str) -> tuple[object, ...]:
            return ()

    class _MockLaneApi:
        def getLength(self, lane_id: str) -> float:
            return 100.0

    class _MockEdgeApi:
        def getLaneNumber(self, road_id: str) -> int:
            return 1

    class _MockTlsApi:
        def getIDList(self) -> tuple[str, ...]:
            return ("tls_b", "tls_a")

        def getRedYellowGreenState(self, tls_id: str) -> str:
            return "GGrr" if tls_id == "tls_a" else "rrrG"

        def getNextSwitch(self, tls_id: str) -> float:
            return 28.0 if tls_id == "tls_a" else 19.0

    class _MockConn:
        simulation = _MockSim()
        vehicle = _MockVehicle()
        lane = _MockLaneApi()
        edge = _MockEdgeApi()
        trafficlight = _MockTlsApi()

    snap = collect_snapshot(_MockConn(), av_ids=("av_north", "av_east"))
    for vid, ((fx, fy), _, angle_deg, length, width, _, _, _, _, allowed_spd) in mock_specs.items():
        veh = snap.vehicles[vid]
        rad = math.radians(angle_deg)
        assert math.isclose(veh.x, fx - 0.5 * length * math.sin(rad), abs_tol=1e-9)
        assert math.isclose(veh.y, fy - 0.5 * length * math.cos(rad), abs_tol=1e-9)
        assert math.isclose(veh.length, length, abs_tol=1e-9)
        assert math.isclose(veh.width, width, abs_tol=1e-9)
        assert math.isclose(veh.remaining_distance, 190.0, abs_tol=1e-6)  # (100 - 10) + 100
        assert math.isclose(veh.allowed_speed, allowed_spd, abs_tol=1e-9)

    assert snap.vehicles["av_north"].accel == 4.0       # clamped from +18.0
    assert snap.vehicles["av_east"].accel == -6.0       # clamped from -25.0
    assert snap.vehicles["av_north"].next_turn_intent == (1.0, 0.0, 0.0)
    assert snap.vehicles["av_east"].next_turn_intent == (0.0, 0.0, 1.0)
    assert snap.vehicles["bike_south"].next_turn_intent == (0.0, 1.0, 0.0)
    assert math.isclose(snap.vehicles["av_north"].leader_gap, 7.5, abs_tol=1e-9)
    assert math.isclose(snap.vehicles["av_east"].leader_gap, 60.0, abs_tol=1e-9)
    assert "tls_a" in snap.tls_states and "tls_b" in snap.tls_states
    assert math.isclose(snap.tls_states["tls_a"][0], 0.50, abs_tol=1e-9)
    assert math.isclose(snap.tls_states["tls_a"][1], 18.0 / 45.0, abs_tol=1e-9)

    # Also verify live SUMO snapshot geometric center shift & TLS collection against libsumo
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")
    env = AVCyclistParallelEnv(cfg, backend="libsumo")
    try:
        env.reset(seed=0)
        assert env._last_snapshot is not None
        assert len(env._last_snapshot.vehicles) > 0
        assert len(env._last_snapshot.tls_states) == 10
        conn = env._backend.conn
        for vid, veh in env._last_snapshot.vehicles.items():
            raw_fx, raw_fy = conn.vehicle.getPosition(vid)
            raw_ang = float(conn.vehicle.getAngle(vid))
            raw_len = float(conn.vehicle.getLength(vid))
            rad = math.radians(raw_ang)
            assert math.isclose(veh.x, float(raw_fx) - 0.5 * raw_len * math.sin(rad), abs_tol=1e-6)
            assert math.isclose(veh.y, float(raw_fy) - 0.5 * raw_len * math.cos(rad), abs_tol=1e-6)
            assert -6.0 <= veh.accel <= 4.0
    finally:
        env.close()


def test_substep_refresh_and_drain_remaining_cyclists() -> None:
    """Verify RL substep snapshot refresh and unbiased post-episode cyclist draining."""
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")

    # Part 1: Verify substep snapshot refresh on real RL step (action_repeat == 2)
    env_rl = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl")
    try:
        _, infos = env_rl.reset(seed=0)
        assert env_rl.action_repeat == 2
        captured_calls: list[tuple[int, int, dict[str, tuple[float, float, float]]]] = []
        orig_apply = env_rl._apply_rl_substep_actions

        def _spy_apply(
            conn: object,
            step_agents: list[str],
            actions: dict[str, int],
            current_vehicles: dict[str, VehicleState],
            pre_step_masks: dict[str, np.ndarray],
            substep_idx: int,
        ) -> None:
            captured_calls.append(
                (
                    substep_idx,
                    id(current_vehicles),
                    {k: (v.x, v.y, v.speed) for k, v in current_vehicles.items()},
                )
            )
            orig_apply(conn, step_agents, actions, current_vehicles, pre_step_masks, substep_idx)

        env_rl._apply_rl_substep_actions = _spy_apply  # type: ignore[method-assign]
        accel_actions = {aid: 1 for aid in env_rl.agents}
        env_rl.step(accel_actions)

        assert len(captured_calls) == 2
        assert captured_calls[0][0] == 0 and captured_calls[1][0] == 1
        assert captured_calls[0][1] != captured_calls[1][1], (
            "substep_idx=1 must receive refreshed snapshot vehicles, not stale pre_vehicles"
        )
        assert "av_0" in captured_calls[0][2] and "av_0" in captured_calls[1][2]
        assert captured_calls[1][2]["av_0"] != captured_calls[0][2]["av_0"]

        # Direct unit check: incremental dt speed command & changeLane only on substep_idx == 0
        speed_cmds: list[tuple[str, float]] = []
        lane_cmds: list[tuple[str, int, float]] = []

        class _SpyVehApi:
            def getIDList(self) -> list[str]:
                return ["av_0"]

            def setSpeed(self, vid: str, speed: float) -> None:
                speed_cmds.append((vid, speed))

            def changeLane(self, vid: str, lane_idx: int, duration: float) -> None:
                lane_cmds.append((vid, lane_idx, duration))

        class _SpyConn:
            vehicle = _SpyVehApi()

        veh_s0 = VehicleState(
            "av_0", 0.0, 0.0, speed=4.0, road_id="929171240#0", lane_index=0, num_lanes=2, is_av=True
        )
        veh_s1 = VehicleState(
            "av_0", 0.0, 0.5, speed=4.20, road_id="929171240#0", lane_index=0, num_lanes=2, is_av=True
        )
        full_mask = {"av_0": np.array([True, True, True, True, True, True, False], dtype=bool)}

        # Accelerating (action 1) across two substeps uses refreshed v0 + accel_delta * 0.1 each time
        orig_apply(_SpyConn(), ["av_0"], {"av_0": 1}, {"av_0": veh_s0}, full_mask, 0)
        orig_apply(_SpyConn(), ["av_0"], {"av_0": 1}, {"av_0": veh_s1}, full_mask, 1)
        assert len(speed_cmds) == 2
        assert math.isclose(speed_cmds[0][1], 4.0 + env_rl.accel_delta * 0.1, abs_tol=1e-9)
        assert math.isclose(speed_cmds[1][1], 4.20 + env_rl.accel_delta * 0.1, abs_tol=1e-9)

        # Lane change (lane_left = action 5) fires ONLY on substep_idx == 0
        orig_apply(_SpyConn(), ["av_0"], {"av_0": 5}, {"av_0": veh_s0}, full_mask, 0)
        orig_apply(_SpyConn(), ["av_0"], {"av_0": 5}, {"av_0": veh_s1}, full_mask, 1)
        assert len(lane_cmds) == 1
        assert lane_cmds[0][0] == "av_0" and lane_cmds[0][1] == 1
    finally:
        env_rl.close()

    # Part 2: Verify drain_remaining_cyclists() preserves AV & AV-cyclist TTC metrics
    env_idm = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="idm")
    try:
        env_idm.reset(seed=1)
        while env_idm.agents:
            actions = {aid: 0 for aid in env_idm.agents}
            _, _, terms, truncs, _ = env_idm.step(actions)
            if all(terms[a] or truncs[a] for a in terms):
                break

        pre = env_idm.get_episode_metrics()
        drained = env_idm.drain_remaining_cyclists()

        # Zero dilution / mutation of AV safety & efficiency metrics
        assert drained.av_active_substeps == pre.av_active_substeps
        assert drained.ttc_risk_steps == pre.ttc_risk_steps
        assert math.isclose(drained.ttc_risk_rate, pre.ttc_risk_rate, abs_tol=1e-12)
        if math.isinf(pre.min_ttc):
            assert math.isinf(drained.min_ttc)
        else:
            assert math.isclose(drained.min_ttc, pre.min_ttc, abs_tol=1e-12)
        assert drained.av_cyclist_coactive_substeps == pre.av_cyclist_coactive_substeps
        assert drained.av_cyclist_ttc_risk_steps == pre.av_cyclist_ttc_risk_steps
        assert math.isclose(drained.av_cyclist_ttc_risk_rate, pre.av_cyclist_ttc_risk_rate, abs_tol=1e-12)
        if math.isinf(pre.av_cyclist_min_ttc):
            assert math.isinf(drained.av_cyclist_min_ttc)
        else:
            assert math.isclose(drained.av_cyclist_min_ttc, pre.av_cyclist_min_ttc, abs_tol=1e-12)
        assert drained.total_collisions == pre.total_collisions
        assert drained.cyclist_collisions == pre.cyclist_collisions
        assert math.isclose(drained.av_passing_rate, pre.av_passing_rate, abs_tol=1e-12)
        assert math.isclose(drained.av_mean_speed, pre.av_mean_speed, abs_tol=1e-12)
        assert drained.max_connector_queue == pre.max_connector_queue

        # Unbiased cyclist passing rate preserved or increased after drain
        assert drained.cyclist_passing_rate >= pre.cyclist_passing_rate
        assert drained.cyclist_arrived_safely >= pre.cyclist_arrived_safely
        assert drained.cyclist_passing_rate == 1.0
        assert drained.cyclist_drain_censored is False
        assert drained.av_timeout is False
        assert env_idm.get_episode_metrics() == drained
    finally:
        env_idm.close()

    # Part 3: Verify cyclist_drain_censored=True when max_extra_steps=1 stops early & av_timeout=True on max_steps truncation,
    # plus drain collision forwarding (drain_snap does not drop snap.collisions)
    short_cfg = copy.deepcopy(cfg)
    short_cfg["scenario"]["max_steps"] = 2
    env_short = AVCyclistParallelEnv(short_cfg, backend="libsumo", control_mode="idm")
    try:
        env_short.reset(seed=1)
        while env_short.agents:
            _, _, terms, truncs, _ = env_short.step({aid: 0 for aid in env_short.agents})
            if all(terms[a] or truncs[a] for a in terms):
                break
        pre_short = env_short.get_episode_metrics()
        assert pre_short.av_timeout is True
        drained_censored = env_short.drain_remaining_cyclists(max_extra_steps=1)
        assert drained_censored.cyclist_drain_censored is True
        assert drained_censored.av_timeout is True

        # Verify drain_remaining_cyclists forwards snap.collisions cleanly to MetricsTracker
        orig_collect = env_short._metrics_tracker.update
        seen_drain_collisions: list[tuple] = []

        def _spy_update(snap: SimSnapshot) -> None:
            seen_drain_collisions.append(snap.collisions)
            orig_collect(snap)

        env_short._metrics_tracker.update = _spy_update  # type: ignore[method-assign]
        import marl_decision.envs.av_cyclist_env as env_mod

        real_collect_snapshot = env_mod.collect_snapshot

        def _fake_collect(*args: object, **kwargs: object) -> SimSnapshot:
            snap = real_collect_snapshot(*args, **kwargs)  # type: ignore[arg-type]
            snap.collisions = (CollisionRecord("av_0", "bike_0", "passenger", "bicycle"),)
            return snap

        env_mod.collect_snapshot = _fake_collect  # type: ignore[assignment]
        try:
            env_short.drain_remaining_cyclists(max_extra_steps=1)
        finally:
            env_mod.collect_snapshot = real_collect_snapshot  # type: ignore[assignment]
        assert any(len(cols) == 1 for cols in seen_drain_collisions)

        # Gridlock guard: once the network is fully stalled, drain must not burn
        # the full 3000-substep budget; it should return immediately with flags.
        idx_before = env_short._drained_substeps
        env_short._is_gridlocked = lambda *args, **kwargs: True  # type: ignore[method-assign]
        grid = env_short.drain_remaining_cyclists(max_extra_steps=3000)
        assert grid.gridlock is True
        assert grid.cyclist_drain_censored is True
        assert env_short._drained_substeps == idx_before
    finally:
        env_short.close()


def test_sumocfg_fallback_when_net_file_none() -> None:
    """Verify net_file=None in config reaches -c sumocfg_file and runs cleanly end-to-end."""
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")
    cfg["sim"]["net_file"] = None

    env = AVCyclistParallelEnv(cfg, backend="libsumo")
    try:
        assert env._net_path is None
        assert env._backend_config.net_file is None

        cmd = env._backend.build_cmd(route_file="dummy.rou.xml", seed=7, net_file=None)
        assert "-c" in cmd, f"Expected -c sumocfg fallback in cmd, got: {cmd}"
        assert "-n" not in cmd, f"net_file=None must not shadow -c with -n: {cmd}"
        c_idx = cmd.index("-c")
        assert cmd[c_idx + 1].endswith("utbm_2int.sumocfg")

        # Spy on build_cmd during actual reset() to confirm -c is used (not shadowed by -n)
        seen_cmds: list[list[str]] = []
        orig_build_cmd = env._backend.build_cmd

        def _spy_build_cmd(
            route_file: str | None = None,
            seed: int | None = None,
            net_file: str | None = None,
        ) -> list[str]:
            built = orig_build_cmd(route_file=route_file, seed=seed, net_file=net_file)
            seen_cmds.append(built)
            return built

        env._backend.build_cmd = _spy_build_cmd  # type: ignore[method-assign]

        obs, infos = env.reset(seed=0)
        assert len(seen_cmds) == 1
        assert "-c" in seen_cmds[0] and "-n" not in seen_cmds[0]
        assert env._net is not None  # resolved via _resolve_net_path_from_sumocfg()
        assert len(obs) == len(env.possible_agents)
        for aid in env.agents:
            assert obs[aid].shape == (53,)
            assert infos[aid]["action_mask"].shape == (7,)
            assert bool(infos[aid]["action_mask"].any())

        # Step cleanly for 2 RL decisions
        for _ in range(2):
            if not env.agents:
                break
            env.step({aid: 0 for aid in env.agents})
    finally:
        env.close()


def test_b2_idle_reward_knobs() -> None:
    """B2 keeps v7 defaults but can tighten idle exemptions via YAML."""
    default_cfg = RewardConfig.from_dict({})
    assert default_cfg.idle_yield_cyclist_range_m == 15.0
    assert default_cfg.idle_red_light_exempt_in_junction is True

    b2_reward = load_config(REPO_ROOT / "configs/env/utbm_hard_v2_b2.yaml")["reward"]
    b2_cfg = RewardConfig.from_dict(b2_reward)
    assert b2_cfg.w_idle_penalty == -0.6
    assert b2_cfg.leader_queue_gap_m == 4.0
    assert b2_cfg.idle_yield_cyclist_range_m == 7.0
    assert b2_cfg.idle_red_light_exempt_in_junction is False
    # The comfort-penalty cone must stay at its v7 default (15m).
    assert b2_cfg.yield_cyclist_range_m == 15.0

    def stopped_with_cyclist(cfg: RewardConfig, ahead_m: float) -> float:
        calc = RewardCalculator(cfg)
        snap = SimSnapshot(
            sim_time=1.0,
            vehicles={
                "av_0": VehicleState(
                    "av_0",
                    0.0,
                    0.0,
                    speed=0.0,
                    angle_deg=0.0,
                    is_av=True,
                    tls_dist=30.0,
                    tls_is_green_or_none=True,
                    leader_gap=60.0,
                ),
                "bike_0": VehicleState(
                    "bike_0", 0.0, ahead_m, speed=4.0, angle_deg=90.0, vclass="bicycle"
                ),
            },
            av_ids=("av_0",),
            cyclist_ids=("bike_0",),
        )
        return calc.compute_agent_reward("av_0", snap).idle

    # 8m ahead is inside v7's 15m cone but outside B2's 7m cone.
    assert stopped_with_cyclist(default_cfg, 8.0) == 0.0
    assert stopped_with_cyclist(b2_cfg, 8.0) == b2_cfg.w_idle_penalty
    # A cyclist within 7m is still a real yield and remains exempt.
    assert stopped_with_cyclist(b2_cfg, 5.0) == 0.0

    def stopped_in_junction(cfg: RewardConfig) -> float:
        calc = RewardCalculator(cfg)
        snap = SimSnapshot(
            sim_time=1.0,
            vehicles={
                "av_0": VehicleState(
                    "av_0",
                    0.0,
                    0.0,
                    speed=0.0,
                    is_av=True,
                    is_in_junction=True,
                    tls_dist=5.0,
                    tls_is_green_or_none=False,
                    leader_gap=60.0,
                )
            },
            av_ids=("av_0",),
        )
        return calc.compute_agent_reward("av_0", snap).idle

    # Default: in-junction red stop stays exempt; B2 removes that cover.
    assert stopped_in_junction(default_cfg) == 0.0
    assert stopped_in_junction(b2_cfg) == b2_cfg.w_idle_penalty


class Phase1VerificationTests(unittest.TestCase):
    """unittest wrapper so tests run cleanly with `python -m unittest` or directly."""

    @sumo_integration
    def test_01_map_crop_config(self) -> None:
        test_map_crop_config()

    @sumo_integration
    def test_02_env_configs_and_spaces(self) -> None:
        test_env_configs_and_spaces()

    def test_03_zero_global_coordinate_invariance(self) -> None:
        test_zero_global_coordinate_invariance()

    def test_04_action_mask_rules_and_invariants(self) -> None:
        test_action_mask_rules_and_invariants()

    def test_05_p1_symmetric_actions_dilemma_zone_and_turning_speed(self) -> None:
        test_p1_symmetric_actions_dilemma_zone_and_turning_speed()

    def test_06_p1_conflict_filter_and_split_av_cyclist_metrics(self) -> None:
        test_p1_conflict_filter_and_split_av_cyclist_metrics()

    def test_07_reward_and_metrics_contracts(self) -> None:
        test_reward_and_metrics_contracts()

    def test_08_route_generator_and_backend_contract(self) -> None:
        test_route_generator_and_backend_contract()

    @sumo_integration
    def test_09_p2_libsumo_singleton_slot_capacity_and_temp_rou_cleanup(self) -> None:
        test_p2_libsumo_singleton_slot_capacity_and_temp_rou_cleanup()

    @sumo_integration
    def test_10_pettingzoo_parallel_api(self) -> None:
        test_pettingzoo_parallel_api()

    def test_11_obb_ttc_adjacent_parallel_lanes_zero_false_positive(self) -> None:
        test_obb_ttc_adjacent_parallel_lanes_zero_false_positive()

    def test_12_obb_ttc_true_conflicts(self) -> None:
        test_obb_ttc_true_conflicts()

    def test_13_obb_ttc_invariance_and_geometric_center(self) -> None:
        test_obb_ttc_invariance_and_geometric_center()

    @sumo_integration
    def test_14_substep_refresh_and_drain_remaining_cyclists(self) -> None:
        test_substep_refresh_and_drain_remaining_cyclists()

    @sumo_integration
    def test_15_sumocfg_fallback_when_net_file_none(self) -> None:
        test_sumocfg_fallback_when_net_file_none()

    def test_16_b2_idle_reward_knobs(self) -> None:
        test_b2_idle_reward_knobs()


# Prevent pytest from collecting the module-level helpers a second time outside Phase1VerificationTests.
for _fn in (
    test_map_crop_config,
    test_env_configs_and_spaces,
    test_zero_global_coordinate_invariance,
    test_action_mask_rules_and_invariants,
    test_p1_symmetric_actions_dilemma_zone_and_turning_speed,
    test_p1_conflict_filter_and_split_av_cyclist_metrics,
    test_reward_and_metrics_contracts,
    test_route_generator_and_backend_contract,
    test_p2_libsumo_singleton_slot_capacity_and_temp_rou_cleanup,
    test_pettingzoo_parallel_api,
    test_obb_ttc_adjacent_parallel_lanes_zero_false_positive,
    test_obb_ttc_true_conflicts,
    test_obb_ttc_invariance_and_geometric_center,
    test_substep_refresh_and_drain_remaining_cyclists,
    test_sumocfg_fallback_when_net_file_none,
    test_b2_idle_reward_knobs,
):
    setattr(_fn, "__test__", False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
