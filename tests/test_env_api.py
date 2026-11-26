"""Phase 1 verification suite for map crop, config contracts, pure-relative observations,
action masking, reward/metrics, RouteGenerator/SumoBackend, and PettingZoo API compliance.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
import unittest
import warnings

from gymnasium import spaces
import numpy as np
from pettingzoo.test import parallel_api_test
import sumolib

from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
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
)
from marl_decision.envs.reward import RewardCalculator, RewardConfig
from marl_decision.envs.route_generator import RouteGenerator
from marl_decision.envs.sumo_backend import SumoBackend, SumoBackendConfig
from marl_decision.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_map_crop_config() -> None:
    """Verify original full-crop config and new 2-intersection crop config & net integrity."""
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
    assert len(net_2int.getTrafficLights()) > 0

    service_edges = [e for e in net_2int.getEdges() if e.getType() == "highway.service"]
    ped_only_edges = [
        e
        for e in net_2int.getEdges()
        if e.allows("pedestrian") and not e.allows("bicycle") and not e.allows("passenger")
    ]
    assert len(service_edges) == 0, f"Unexpected service edges: {service_edges}"
    assert len(ped_only_edges) == 0, f"Unexpected ped-only edges: {ped_only_edges}"


def test_env_configs_and_spaces() -> None:
    """Verify env YAML configs point to utbm_2int and preserve safety switches & spaces."""
    expected_obs_dim: int | None = None
    expected_state_dim: int | None = None

    for name in ("utbm_easy.yaml", "utbm_medium.yaml", "utbm_hard.yaml"):
        cfg = load_config(REPO_ROOT / "configs" / "env" / name)
        assert cfg["sim"]["backend"] in ("traci", "libsumo")
        assert cfg["sim"]["sim_step_length"] == 0.1
        assert cfg["sim"]["action_repeat"] == 2
        assert cfg["sim"]["collision_check_junctions"] is True
        assert cfg["sim"]["time_to_teleport"] == -1
        assert cfg["sim"]["net_file"] == "maps/utbm/utbm_2int.net.xml"
        assert cfg["sim"]["route_file"] == "maps/utbm/utbm_2int.rou.xml"
        assert cfg["sim"]["sumocfg_file"] == "maps/utbm/utbm_2int.sumocfg"
        assert cfg["episode"]["active_zones"] == ["sw_technhom", "nw_thierry_mieg"]
        assert cfg["observation"]["cyclist_vclass"] == "bicycle"
        assert cfg["observation"]["include_tls_features"] is True
        assert cfg["action"]["use_action_mask"] is True
        assert cfg["action"]["enforce_red_light_stop"] is True
        assert cfg["action"]["av_speed_mode"] == 6
        assert cfg["action"]["av_lane_change_mode"] == 256
        assert cfg["scenario"]["num_avs"] > 0
        assert cfg["scenario"]["num_cyclists"] > 0
        assert float(cfg["scenario"]["depart_window_s"]) > 0.0

        env = AVCyclistParallelEnv(cfg)
        try:
            assert len(env.possible_agents) == cfg["scenario"]["num_avs"]
            assert env.possible_agents[0] == "av_0"

            obs_space = env.observation_space("av_0")
            act_space = env.action_space("av_0")
            assert obs_space is env.observation_space("av_0")
            assert act_space is env.action_space("av_0")
            assert isinstance(obs_space, spaces.Box)
            assert obs_space.shape == (50,)
            assert isinstance(act_space, spaces.Discrete)
            assert act_space.n == 6
            assert isinstance(env.state_space, spaces.Box)
            assert env.state_space.shape == (108,)

            # Verify obs_dim and global state_dim stay identical across easy -> medium -> hard
            if expected_obs_dim is None:
                expected_obs_dim = obs_space.shape[0]
                expected_state_dim = env.state_space.shape[0]
            else:
                assert obs_space.shape[0] == expected_obs_dim
                assert env.state_space.shape[0] == expected_state_dim
        finally:
            env.close()


def _make_synthetic_snapshot(
    dx: float = 0.0,
    dy: float = 0.0,
    rotate_deg: float = 0.0,
    pivot_xy: tuple[float, float] = (1052.27, 5068.55),
) -> SimSnapshot:
    """Build a rich multi-agent synthetic snapshot with optional translation & rigid rotation."""
    base_specs = [
        # (vid, x, y, speed, angle_deg, accel, vclass, is_av, road_id, lane_idx, num_lanes, prog, junc_d, in_j, tls_d, tls_g)
        ("av_0", 1045.0, 5030.0, 8.2, 18.0, 0.7, "passenger", True, "e1", 0, 2, 0.35, 14.0, False, 12.0, True),
        ("av_1", 1062.0, 5042.0, 6.5, 95.0, -1.2, "passenger", True, "e2", 1, 2, 0.52, 8.0, False, 7.5, False),
        ("av_2", 1040.0, 5075.0, 5.1, 215.0, 0.0, "passenger", True, ":j0", 0, 1, 0.71, 0.0, True, 60.0, True),
        ("av_3", 1080.0, 5025.0, 9.4, 310.0, 1.1, "passenger", True, "e3", 0, 1, 0.15, 32.0, False, 30.0, True),
        ("bike_0", 1051.5, 5038.0, 4.8, 285.0, -0.4, "bicycle", False, "c0", 0, 1, 0.40, 6.0, False, 6.0, True),
        ("bike_1", 1038.0, 5049.0, 5.5, 120.0, 0.3, "bicycle", False, "c1", 0, 1, 0.60, 10.0, False, 10.0, False),
        ("hdv_0", 1058.0, 5033.0, 7.0, 270.0, 0.2, "passenger", False, "e4", 0, 2, 0.44, 15.0, False, 15.0, True),
        ("hdv_1", 1047.0, 5015.0, 10.0, 5.0, -0.5, "passenger", False, "e5", 1, 2, 0.22, 24.0, False, 24.0, True),
        # Far-away vehicle outside perception_range (60m) to verify range filtering
        ("hdv_far", 1180.0, 5190.0, 11.0, 45.0, 0.0, "passenger", False, "e6", 0, 1, 0.10, 40.0, False, 40.0, True),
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
        prog,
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
            route_progress=prog,
            dist_to_junction=jd,
            is_in_junction=inj,
            tls_dist=td,
            tls_is_green_or_none=tg,
        )

    return SimSnapshot(
        sim_time=12.4,
        vehicles=vehicles,
        av_ids=("av_0", "av_1", "av_2", "av_3"),
        cyclist_ids=("bike_0", "bike_1"),
    )


def test_zero_global_coordinate_invariance() -> None:
    """Verify local obs is 100% translation- & rotation-invariant, and global state is zone-relative."""
    builder = ObservationBuilder(ObservationConfig())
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

        assert obs_orig.shape == (50,)
        assert obs_orig.dtype == np.float32
        # Confirm cyclist and vehicle slots are actively populated (non-trivial check)
        assert obs_orig[8] == 1.0, f"Expected nearby cyclist slot populated for {av_id}"
        assert obs_orig[20] == 1.0, f"Expected nearby vehicle slot populated for {av_id}"

        np.testing.assert_allclose(obs_orig, obs_shifted, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(obs_orig, obs_neg, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(obs_orig, obs_rot, rtol=0.0, atol=1e-5)

    # Global CTDE state() invariance when zone_center_xy shifts by the same (+500, +300)
    state_orig = builder.build_state(snap_orig, zone_center)
    state_shifted = builder.build_state(
        snap_shifted, (zone_center[0] + shift[0], zone_center[1] + shift[1])
    )
    assert state_orig.shape == (108,)
    assert state_orig.dtype == np.float32
    assert state_orig[0] == 1.0  # av_0 slot exists
    assert state_orig[12 * 6] == 1.0  # bike_0 slot exists
    np.testing.assert_allclose(state_orig, state_shifted, rtol=0.0, atol=1e-6)

    # Also verify through AVCyclistParallelEnv.state()
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")
    env = AVCyclistParallelEnv(cfg, backend="libsumo")
    try:
        env._zone_center_xy = zone_center
        env_state_orig = env.state(snapshot=snap_orig)
        env._zone_center_xy = (zone_center[0] + shift[0], zone_center[1] + shift[1])
        env_state_shifted = env.state(snapshot=snap_shifted)
        np.testing.assert_allclose(env_state_orig, env_state_shifted, rtol=0.0, atol=1e-6)
    finally:
        env.close()


class _MockLane:
    def __init__(self, allowed_vclasses: set[str]) -> None:
        self._allowed = set(allowed_vclasses)

    def allows(self, vclass: str) -> bool:
        return vclass in self._allowed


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
    """Verify action_mask is always bool[6], never all-False, and masks invalid/bicycle-only lanes & red TLS."""
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")
    env = AVCyclistParallelEnv(cfg, backend="libsumo")
    try:
        # 1. Waiting-to-spawn AV (absent from snapshot) -> keep-only valid mask, never all-False
        empty_snap = SimSnapshot(sim_time=0.1, vehicles={}, av_ids=tuple(env.possible_agents))
        m_wait = env.get_action_mask("av_0", snapshot=empty_snap)
        assert m_wait.dtype == np.bool_ and m_wait.shape == (6,)
        assert bool(m_wait.any())
        assert bool(m_wait[0]) is True

        # 2. Real utbm_2int 1-lane passenger edge (-29278782): neither lane_left nor lane_right allowed
        def _single_snap(
            road_id: str,
            lane_index: int,
            num_lanes: int,
            *,
            speed: float = 8.0,
            is_in_junction: bool = False,
            tls_dist: float = 60.0,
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
                tls_is_green_or_none=tls_green,
            )
            return SimSnapshot(sim_time=1.0, vehicles={"av_0": veh}, av_ids=("av_0",))

        m_1lane = env.get_action_mask("av_0", snapshot=_single_snap("-29278782", 0, 1))
        assert m_1lane.dtype == np.bool_ and m_1lane.shape == (6,)
        assert list(m_1lane) == [True, True, True, True, False, False]

        # 3. Real utbm_2int 2-lane passenger edge (929171240#0)
        m_2lane_r = env.get_action_mask("av_0", snapshot=_single_snap("929171240#0", 0, 2))
        assert list(m_2lane_r) == [True, True, True, True, True, False]
        m_2lane_l = env.get_action_mask("av_0", snapshot=_single_snap("929171240#0", 1, 2))
        assert list(m_2lane_l) == [True, True, True, True, False, True]

        # 4. Real utbm_2int mixed edge (-711422950: lane 0 non-passenger, lane 1 passenger)
        m_mixed_real = env.get_action_mask("av_0", snapshot=_single_snap("-711422950", 1, 2))
        assert list(m_mixed_real) == [True, True, True, True, False, False]

        # 5. Inside junction: lane_left & lane_right must both be False
        m_junc = env.get_action_mask(
            "av_0", snapshot=_single_snap(":cluster_0", 0, 2, is_in_junction=True)
        )
        assert m_junc[4] is np.bool_(False) and m_junc[5] is np.bool_(False)
        assert bool(m_junc.any())

        # 6. Red-light stop enforcement within braking distance masks keep(0) & accel(1), keeps decel(2) & yield(3)
        m_red_close = env.get_action_mask(
            "av_0",
            snapshot=_single_snap("929171240#0", 0, 2, speed=8.0, tls_dist=10.0, tls_green=False),
        )
        assert bool(m_red_close[0]) is False
        assert bool(m_red_close[1]) is False
        assert bool(m_red_close[2]) is True
        assert bool(m_red_close[3]) is True
        assert bool(m_red_close.any())

        # Distant red light outside braking distance still allows keep & accel
        m_red_far = env.get_action_mask(
            "av_0",
            snapshot=_single_snap("929171240#0", 0, 2, speed=6.0, tls_dist=45.0, tls_green=False),
        )
        assert bool(m_red_far[0]) is True and bool(m_red_far[1]) is True

        # 7. Adjacent bicycle-only lanes (synthetic net) MUST mask both lane_left and lane_right
        saved_net = env._net
        try:
            env._net = _MockNet(
                {
                    "bike_flanked": _MockEdge(
                        [
                            _MockLane({"bicycle"}),             # lane 0: bicycle-only (right)
                            _MockLane({"passenger", "bus"}),    # lane 1: AV current lane
                            _MockLane({"bicycle"}),             # lane 2: bicycle-only (left)
                        ]
                    ),
                    "bike_right_pass_left": _MockEdge(
                        [
                            _MockLane({"bicycle"}),             # lane 0: bicycle-only (right)
                            _MockLane({"passenger"}),           # lane 1: AV current lane
                            _MockLane({"passenger"}),           # lane 2: passenger (left)
                        ]
                    ),
                }
            )
            m_flanked = env.get_action_mask("av_0", snapshot=_single_snap("bike_flanked", 1, 3))
            assert list(m_flanked) == [True, True, True, True, False, False]

            m_one_side = env.get_action_mask(
                "av_0", snapshot=_single_snap("bike_right_pass_left", 1, 3)
            )
            assert list(m_one_side) == [True, True, True, True, True, False]
        finally:
            env._net = saved_net

        # 8. Live rollout invariant check: action_mask is bool[6] and never all-False on every reset/step
        rng = np.random.default_rng(7)
        obs, infos = env.reset(seed=7)
        for aid in env.agents:
            m = infos[aid]["action_mask"]
            assert isinstance(m, np.ndarray) and m.dtype == np.bool_ and m.shape == (6,)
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
                assert isinstance(m, np.ndarray) and m.dtype == np.bool_ and m.shape == (6,)
                assert bool(m.any()), f"All-False action_mask encountered for {aid}!"
    finally:
        env.close()


def test_reward_and_metrics_contracts() -> None:
    """Verify TTC monotonicity, collision weighting, idle guard, and MetricsTracker accounting."""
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

    # Idle penalty applied when stopped on green with no nearby cyclist, suppressed at red or yielding to bike
    stopped_free = SimSnapshot(
        sim_time=1.0,
        vehicles={
            "av_0": VehicleState("av_0", 0.0, 0.0, speed=0.0, is_av=True, tls_dist=30.0, tls_is_green_or_none=True)
        },
        av_ids=("av_0",),
    )
    assert calc.compute_agent_reward("av_0", stopped_free).idle == rcfg.w_idle_penalty

    stopped_red = SimSnapshot(
        sim_time=1.0,
        vehicles={
            "av_0": VehicleState("av_0", 0.0, 0.0, speed=0.0, is_av=True, tls_dist=5.0, tls_is_green_or_none=False)
        },
        av_ids=("av_0",),
    )
    assert calc.compute_agent_reward("av_0", stopped_red).idle == 0.0

    stopped_yield_bike = SimSnapshot(
        sim_time=1.0,
        vehicles={
            "av_0": VehicleState("av_0", 0.0, 0.0, speed=0.0, is_av=True, tls_dist=30.0, tls_is_green_or_none=True),
            "bike_0": VehicleState("bike_0", 8.0, 0.0, speed=4.0, vclass="bicycle"),
        },
        av_ids=("av_0",),
        cyclist_ids=("bike_0",),
    )
    assert calc.compute_agent_reward("av_0", stopped_yield_bike).idle == 0.0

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


def test_route_generator_and_backend_contract() -> None:
    """Verify RouteGenerator works on both utbm_2int and utbm_trimmed, and SumoBackend builds valid args."""
    cfg_hard = load_config(REPO_ROOT / "configs" / "env" / "utbm_hard.yaml")
    rg_2int = RouteGenerator.from_env_config(cfg_hard, repo_root=REPO_ROOT)
    assert "711422949#2" in rg_2int.connector_edge_ids
    assert 950.0 < rg_2int.zone_center_xy[0] < 1200.0
    assert 4950.0 < rg_2int.zone_center_xy[1] < 5200.0

    with tempfile.TemporaryDirectory(prefix="test_rg_") as tmp:
        plan = rg_2int.write_episode_routes(Path(tmp) / "ep_hard.rou.xml", seed=123)
        assert plan.route_file.exists()
        assert len(plan.av_ids) == 11
        assert len(plan.cyclist_ids) == 6
        assert len(plan.hdv_ids) == 19
        assert plan.depart_times["av_0"] == 0.0
        assert max(plan.depart_times.values()) > 20.0  # staggered departures

        # Generalization check on full utbm_trimmed.net.xml
        rg_trim = RouteGenerator(REPO_ROOT / "maps" / "utbm" / "utbm_trimmed.net.xml", config=cfg_hard)
        plan_trim = rg_trim.write_episode_routes(Path(tmp) / "ep_trim.rou.xml", seed=123)
        assert plan_trim.route_file.exists()
        assert len(plan_trim.av_ids) == 11

    # SumoBackend command generation for traci and libsumo
    for backend_name in ("traci", "libsumo"):
        bcfg = SumoBackendConfig.from_dict({**cfg_hard["sim"], "backend": backend_name})
        backend = SumoBackend(bcfg)
        cmd = backend.build_cmd(route_file="dummy.rou.xml", seed=99)
        assert "--step-length" in cmd and "0.1" in cmd
        assert "--collision.check-junctions" in cmd and "true" in cmd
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
    assert obs[8] == 1.0  # cyclist slot populated
    assert math.isclose(float(obs[13]), 1.0, abs_tol=1e-6)  # min(ttc / 5.0, 1.0) == 1.0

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
    # Y-axis overlap: [(8 - (2.40 + 0.475)) / 8, (8 + 2.875) / 8] = [0.640625, 1.359375]
    # X-axis overlap: [(5 - (1.05 + 1.00)) / 5, (5 + 2.05) / 5] = [0.59, 1.41]
    # Intersection entry = max(0.640625, 0.59) = 0.640625s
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
    """Verify OBB-TTC translation/rotation invariance and collect_snapshot geometric-center shift."""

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
        # Perpendicular right-hook crossing
        (
            VehicleState("av_0", 1045.0, 5050.0, 8.0, 0.0, is_av=True, length=4.5, width=1.8),
            VehicleState("bike_0", 1050.0, 5058.0, 5.0, 270.0, vclass="bicycle", length=1.7, width=0.65),
        ),
        # Oblique crossing
        (
            VehicleState("av_0", 1040.0, 5040.0, 9.5, 15.0, is_av=True, length=4.5, width=1.8),
            VehicleState("bike_1", 1048.5, 5051.0, 4.8, 110.0, vclass="bicycle", length=1.7, width=0.65),
        ),
        # Non-colliding parallel bike lane (2.4m separation)
        (
            VehicleState("av_0", 1050.0, 5060.0, 10.0, 0.0, is_av=True, length=4.5, width=1.8),
            VehicleState("bike_2", 1052.4, 5062.0, 4.5, 0.0, vclass="bicycle", length=1.7, width=0.65),
        ),
    ]

    for v1, v2 in pairs:
        base_ttc = compute_obb_ttc(v1, v2, margin=0.30, horizon=5.0)
        base_dist = compute_obb_distance(v1, v2)
        for dx, dy, rot in ((500.0, 300.0, 0.0), (0.0, 0.0, 37.0), (500.0, 300.0, 37.0)):
            tv1 = _transform(v1, dx=dx, dy=dy, rotate_deg=rot)
            tv2 = _transform(v2, dx=dx, dy=dy, rotate_deg=rot)
            assert math.isclose(
                compute_obb_ttc(tv1, tv2, margin=0.30, horizon=5.0),
                base_ttc,
                abs_tol=1e-9,
            )
            assert math.isclose(compute_obb_distance(tv1, tv2), base_dist, abs_tol=1e-9)

    # Verify collect_snapshot() shifts SUMO front-bumper coordinates to geometric center
    mock_specs = {
        "av_north": ((100.0, 200.0), 8.0, 0.0, 4.5, 1.8, "passenger"),
        "av_east": ((120.0, 210.0), 6.0, 90.0, 4.5, 1.8, "passenger"),
        "bike_south": ((140.0, 220.0), 4.5, 180.0, 1.7, 0.65, "bicycle"),
        "bike_diag": ((160.0, 230.0), 5.0, 37.0, 1.7, 0.65, "bicycle"),
    }

    class _MockSim:
        def getTime(self) -> float:
            return 1.0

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
            return 0.0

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

        def getRoute(self, vid: str) -> tuple[str, ...]:
            return ("e0",)

        def getRouteIndex(self, vid: str) -> int:
            return 0

        def getNextTLS(self, vid: str) -> tuple[object, ...]:
            return ()

    class _MockLaneApi:
        def getLength(self, lane_id: str) -> float:
            return 100.0

    class _MockEdgeApi:
        def getLaneNumber(self, road_id: str) -> int:
            return 1

    class _MockConn:
        simulation = _MockSim()
        vehicle = _MockVehicle()
        lane = _MockLaneApi()
        edge = _MockEdgeApi()

    snap = collect_snapshot(_MockConn(), av_ids=("av_north", "av_east"))
    for vid, ((fx, fy), _, angle_deg, length, width, _) in mock_specs.items():
        veh = snap.vehicles[vid]
        rad = math.radians(angle_deg)
        assert math.isclose(veh.x, fx - 0.5 * length * math.sin(rad), abs_tol=1e-9)
        assert math.isclose(veh.y, fy - 0.5 * length * math.cos(rad), abs_tol=1e-9)
        assert math.isclose(veh.length, length, abs_tol=1e-9)
        assert math.isclose(veh.width, width, abs_tol=1e-9)

    # Also verify live SUMO snapshot geometric center shift against raw libsumo front bumper
    cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_easy.yaml")
    env = AVCyclistParallelEnv(cfg, backend="libsumo")
    try:
        env.reset(seed=0)
        assert env._last_snapshot is not None
        assert len(env._last_snapshot.vehicles) > 0
        conn = env._backend.conn
        for vid, veh in env._last_snapshot.vehicles.items():
            raw_fx, raw_fy = conn.vehicle.getPosition(vid)
            raw_ang = float(conn.vehicle.getAngle(vid))
            raw_len = float(conn.vehicle.getLength(vid))
            rad = math.radians(raw_ang)
            assert math.isclose(veh.x, float(raw_fx) - 0.5 * raw_len * math.sin(rad), abs_tol=1e-6)
            assert math.isclose(veh.y, float(raw_fy) - 0.5 * raw_len * math.cos(rad), abs_tol=1e-6)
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
        # Advance until av_0 is active and accelerating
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
            "av_0", 0.0, 0.5, speed=4.15, road_id="929171240#0", lane_index=0, num_lanes=2, is_av=True
        )
        full_mask = {"av_0": np.array([True, True, True, True, True, False], dtype=bool)}

        # Accelerating across two substeps uses refreshed v0 + accel_delta * 0.1 each time
        orig_apply(_SpyConn(), ["av_0"], {"av_0": 1}, {"av_0": veh_s0}, full_mask, 0)
        orig_apply(_SpyConn(), ["av_0"], {"av_0": 1}, {"av_0": veh_s1}, full_mask, 1)
        assert len(speed_cmds) == 2
        assert math.isclose(speed_cmds[0][1], 4.0 + env_rl.accel_delta * 0.1, abs_tol=1e-9)
        assert math.isclose(speed_cmds[1][1], 4.15 + env_rl.accel_delta * 0.1, abs_tol=1e-9)

        # Lane change fires ONLY on substep_idx == 0
        orig_apply(_SpyConn(), ["av_0"], {"av_0": 4}, {"av_0": veh_s0}, full_mask, 0)
        orig_apply(_SpyConn(), ["av_0"], {"av_0": 4}, {"av_0": veh_s1}, full_mask, 1)
        assert len(lane_cmds) == 1
        assert lane_cmds[0][0] == "av_0" and lane_cmds[0][1] == 1
    finally:
        env_rl.close()

    # Part 2: Verify drain_remaining_cyclists() preserves AV metrics & yields unbiased cyclist passing rate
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
        assert drained.total_collisions == pre.total_collisions
        assert drained.cyclist_collisions == pre.cyclist_collisions
        assert math.isclose(drained.av_passing_rate, pre.av_passing_rate, abs_tol=1e-12)
        assert math.isclose(drained.av_mean_speed, pre.av_mean_speed, abs_tol=1e-12)
        assert drained.max_connector_queue == pre.max_connector_queue

        # Unbiased cyclist passing rate preserved or increased after drain
        assert drained.cyclist_passing_rate >= pre.cyclist_passing_rate
        assert drained.cyclist_arrived_safely >= pre.cyclist_arrived_safely
        assert drained.cyclist_passing_rate == 1.0
        assert env_idm.get_episode_metrics() == drained
    finally:
        env_idm.close()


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
            assert infos[aid]["action_mask"].shape == (6,)
            assert bool(infos[aid]["action_mask"].any())

        # Step cleanly for 2 RL decisions
        for _ in range(2):
            if not env.agents:
                break
            env.step({aid: 0 for aid in env.agents})
    finally:
        env.close()


class Phase1VerificationTests(unittest.TestCase):
    """unittest wrapper so tests run cleanly with `python -m unittest` or directly."""

    def test_01_map_crop_config(self) -> None:
        test_map_crop_config()

    def test_02_env_configs_and_spaces(self) -> None:
        test_env_configs_and_spaces()

    def test_03_zero_global_coordinate_invariance(self) -> None:
        test_zero_global_coordinate_invariance()

    def test_04_action_mask_rules_and_invariants(self) -> None:
        test_action_mask_rules_and_invariants()

    def test_05_reward_and_metrics_contracts(self) -> None:
        test_reward_and_metrics_contracts()

    def test_06_route_generator_and_backend_contract(self) -> None:
        test_route_generator_and_backend_contract()

    def test_07_pettingzoo_parallel_api(self) -> None:
        test_pettingzoo_parallel_api()

    def test_08_obb_ttc_adjacent_parallel_lanes_zero_false_positive(self) -> None:
        test_obb_ttc_adjacent_parallel_lanes_zero_false_positive()

    def test_09_obb_ttc_true_conflicts(self) -> None:
        test_obb_ttc_true_conflicts()

    def test_10_obb_ttc_invariance_and_geometric_center(self) -> None:
        test_obb_ttc_invariance_and_geometric_center()

    def test_11_substep_refresh_and_drain_remaining_cyclists(self) -> None:
        test_substep_refresh_and_drain_remaining_cyclists()

    def test_12_sumocfg_fallback_when_net_file_none(self) -> None:
        test_sumocfg_fallback_when_net_file_none()


if __name__ == "__main__":
    unittest.main(verbosity=2)
