"""Fast headless unit tests (+ optional live-SUMO smoke test) for Phase 1 P1-04 audit.

Tests ``scripts/analysis/phase1_sidechannel_audit.py`` offline with lightweight mocks/stubs
so ``tests/run_tests.py --fast`` runs completely headless with zero SUMO dependency.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from marl_decision.envs.conflicts import (
    SCHEMA_VERSION as CONFLICTS_SCHEMA_VERSION,
    extract_conflicts,
    parse_net_topology,
    parse_net_topology_from_string,
    summarize_exposure_and_missed_selection,
)
from marl_decision.envs.events import (
    SCHEMA_VERSION as EVENTS_SCHEMA_VERSION,
    PETMatchingConfig,
    SmoothnessConfig,
    TTCConfig,
    zone_from_mapping,
)
from marl_decision.envs.metrics import EpisodeMetrics
from marl_decision.envs.observation import (
    ObservationBuilder,
    ObservationConfig,
    SimSnapshot,
    VehicleState,
)
from scripts.analysis.phase1_sidechannel_audit import (
    AUDIT_SCHEMA_VERSION,
    EpisodeRolloutTrace,
    Phase1SideChannelObserver,
    ReadOnlyBackendProxy,
    SnapshotIntegrityTracker,
    collect_real_substep_snapshot,
    compare_parity_traces,
    compute_selected_cyclist_ids,
    run_phase1_audit,
    run_single_episode_rollout,
    write_audit_json,
)


def _synthetic_crossing_and_merging_xml() -> str:
    """Synthetic SUMO net with both a crossing conflict (0 vs 1) and a merging conflict (0 vs 2)."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<net version="1.20">
    <edge id=":J_0" function="internal">
        <lane id=":J_0_0" index="0" disallow="tram" speed="13.89" length="10.00" width="3.20" shape="10,5 10,15"/>
    </edge>
    <edge id=":J_1" function="internal">
        <lane id=":J_1_0" index="0" allow="bicycle" speed="5.56" length="10.00" width="1.00" shape="5,10 15,10"/>
    </edge>
    <edge id=":J_2" function="internal">
        <lane id=":J_2_0" index="0" allow="bicycle" speed="5.56" length="11.18" width="1.00" shape="15,5 10,15"/>
    </edge>
    <edge id="A_pre" from="N0" to="J">
        <lane id="A_pre_0" index="0" disallow="tram" speed="13.89" length="20.00" width="3.20" shape="10,-15 10,5"/>
    </edge>
    <edge id="A_out" from="J" to="N2">
        <lane id="A_out_0" index="0" disallow="tram" speed="13.89" length="30.00" width="3.20" shape="10,15 10,45"/>
    </edge>
    <edge id="B_pre" from="M0" to="J">
        <lane id="B_pre_0" index="0" allow="bicycle" speed="5.56" length="20.00" width="1.00" shape="-15,10 5,10"/>
    </edge>
    <edge id="B_out" from="J" to="M2">
        <lane id="B_out_0" index="0" allow="bicycle" speed="5.56" length="20.00" width="1.00" shape="15,10 35,10"/>
    </edge>
    <edge id="BM_pre" from="M1" to="J">
        <lane id="BM_pre_0" index="0" allow="bicycle" speed="5.56" length="15.00" width="1.00" shape="15,-10 15,5"/>
    </edge>
    <tlLogic id="TL_J" type="static" programID="0" offset="0">
        <phase duration="22" state="gGG"/>
        <phase duration="3" state="gyy"/>
        <phase duration="29" state="rrr"/>
    </tlLogic>
    <junction id="J" type="traffic_light" x="10" y="10" incLanes="A_pre_0 B_pre_0 BM_pre_0" intLanes=":J_0_0 :J_1_0 :J_2_0">
        <request index="0" response="000" foes="110" cont="0"/>
        <request index="1" response="001" foes="001" cont="0"/>
        <request index="2" response="001" foes="001" cont="0"/>
    </junction>
    <connection from="A_pre" to="A_out" fromLane="0" toLane="0" via=":J_0_0" tl="TL_J" linkIndex="0" dir="s" state="o"/>
    <connection from=":J_0" to="A_out" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="B_pre" to="B_out" fromLane="0" toLane="0" via=":J_1_0" tl="TL_J" linkIndex="1" dir="s" state="O"/>
    <connection from=":J_1" to="B_out" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="BM_pre" to="A_out" fromLane="0" toLane="0" via=":J_2_0" tl="TL_J" linkIndex="2" dir="s" state="O"/>
    <connection from=":J_2" to="A_out" fromLane="0" toLane="0" dir="s" state="M"/>
</net>
"""


class _StubTraCIConn:
    """Lightweight TraCI/libsumo stub driven by an explicit frame sequence."""

    def __init__(
        self,
        frames: list[dict[str, Any]],
        lane_lengths: dict[str, float],
        *,
        fail_getters: dict[tuple[str, str], Exception] | None = None,
        fail_tls: set[str] | None = None,
        decel_by_veh: dict[str, float] | None = None,
        accel_by_veh: dict[str, float] | None = None,
        fail_set_speed: dict[tuple[int, str], Exception] | None = None,
    ) -> None:
        self._frames = frames
        self._lane_lengths = dict(lane_lengths)
        self._fail_getters = dict(fail_getters or {})
        self._fail_tls = set(fail_tls or ())
        self._decel_by_veh = dict(decel_by_veh or {})
        self._accel_by_veh = dict(accel_by_veh or {})
        self._fail_set_speed = dict(fail_set_speed or {})
        self._idx = -1
        self.set_speed_calls: list[tuple[str, float]] = []

        self.simulation = SimpleNamespace(
            getTime=self._get_time,
            getDepartedIDList=self._get_departed,
            getArrivedIDList=self._get_arrived,
            getCollisions=self._get_collisions,
        )
        self.vehicle = SimpleNamespace(
            getIDList=self._get_id_list,
            getVehicleClass=lambda vid: self._vfield(vid, "vclass", "getVehicleClass"),
            getPosition=lambda vid: self._vfield(vid, "front_xy", "getPosition"),
            getSpeed=lambda vid: self._vfield(vid, "speed", "getSpeed"),
            getAngle=lambda vid: self._vfield(vid, "angle_deg", "getAngle"),
            getLength=lambda vid: self._vfield(vid, "length", "getLength"),
            getWidth=lambda vid: self._vfield(vid, "width", "getWidth"),
            getLaneID=lambda vid: self._vfield(vid, "lane_id", "getLaneID"),
            getLanePosition=lambda vid: self._vfield(vid, "lane_pos", "getLanePosition"),
            getRoute=lambda vid: self._vfield(vid, "route", "getRoute"),
            getRouteIndex=lambda vid: self._vfield(vid, "route_index", "getRouteIndex"),
            getDecel=self._get_decel,
            getAccel=self._get_accel,
            setSpeed=self._set_speed,
        )
        self.lane = SimpleNamespace(getLength=self._get_lane_length)
        self.trafficlight = SimpleNamespace(getRedYellowGreenState=self._get_tls_state)

    def advance(self) -> None:
        if self._idx + 1 < len(self._frames):
            self._idx += 1

    @property
    def frame(self) -> dict[str, Any]:
        return self._frames[max(0, self._idx)]

    def _get_time(self) -> float:
        return float(self.frame["sim_time"])

    def _get_departed(self) -> tuple[str, ...]:
        return tuple(self.frame.get("departed_ids", ()))

    def _get_arrived(self) -> tuple[str, ...]:
        return tuple(self.frame.get("arrived_ids", ()))

    def _get_collisions(self) -> tuple[Any, ...]:
        return tuple(self.frame.get("collisions", ()))

    def _get_id_list(self) -> tuple[str, ...]:
        return tuple(self.frame["vehicles"].keys())

    def _vfield(self, vid: str, field: str, getter_name: str) -> Any:
        err = self._fail_getters.get((vid, getter_name))
        if err is not None:
            raise err
        return self.frame["vehicles"][vid][field]

    def _get_lane_length(self, lane_id: str) -> float:
        if lane_id not in self._lane_lengths:
            raise KeyError(f"Unknown lane_id {lane_id!r}")
        return float(self._lane_lengths[lane_id])

    def _get_tls_state(self, tl_id: str) -> str:
        if tl_id in self._fail_tls:
            raise RuntimeError(f"TLS read failed for {tl_id}")
        return str(self.frame["tls"][tl_id])

    def _get_decel(self, vid: str) -> float:
        return float(self._decel_by_veh.get(vid, 4.5))

    def _get_accel(self, vid: str) -> float:
        return float(self._accel_by_veh.get(vid, 2.5))

    def _set_speed(self, vid: str, speed: float) -> None:
        err = self._fail_set_speed.get((self._idx, vid))
        if err is not None:
            raise err
        self.set_speed_calls.append((str(vid), float(speed)))


class _StubBackend:
    """Minimal SumoBackend-compatible stub."""

    def __init__(self, conn: _StubTraCIConn) -> None:
        self._conn = conn
        self.is_running = False
        self.step_calls = 0
        self.label = "stub_backend"

    @property
    def conn(self) -> _StubTraCIConn:
        return self._conn

    def start(self, *args: Any, **kwargs: Any) -> _StubTraCIConn:
        del args, kwargs
        self.is_running = True
        return self._conn

    def step(self, step: float = 0.0) -> None:
        del step
        self.step_calls += 1
        self._conn.advance()

    def close(self) -> None:
        self.is_running = False


def _build_main_drain_frames() -> tuple[list[dict[str, Any]], dict[str, float]]:
    """7-substep deterministic scenario exercising crossing, red-light, TTC<2s, main & cross_phase PET."""
    lane_lengths = {
        "A_pre_0": 20.0,
        ":J_0_0": 10.0,
        "A_out_0": 30.0,
        "B_pre_0": 20.0,
        ":J_1_0": 10.0,
        "B_out_0": 20.0,
        "BM_pre_0": 15.0,
        ":J_2_0": 11.18,
    }
    av_route = ("A_pre", "A_out")
    bike_route = ("B_pre", "B_out")

    def _av(lane_id: str, lane_pos: float, route_idx: int, front_y: float, speed: float) -> dict[str, Any]:
        return {
            "vclass": "passenger",
            "front_xy": (10.0, front_y),
            "speed": speed,
            "angle_deg": 0.0,  # North (+y)
            "length": 4.0,
            "width": 1.8,
            "lane_id": lane_id,
            "lane_pos": lane_pos,
            "route": av_route,
            "route_index": route_idx,
        }

    def _bike(lane_id: str, lane_pos: float, route_idx: int, front_x: float, speed: float) -> dict[str, Any]:
        return {
            "vclass": "bicycle",
            "front_xy": (front_x, 10.0),
            "speed": speed,
            "angle_deg": 90.0,  # East (+x)
            "length": 1.8,
            "width": 0.6,
            "lane_id": lane_id,
            "lane_pos": lane_pos,
            "route": bike_route,
            "route_index": route_idx,
        }

    frames = [
        # Substep 0 (t=0.1, main, reset): bike_1 occupies crossing zone [0.1, 0.2]; bike_0 approaching
        {
            "sim_time": 0.1,
            "tls": {"TL_J": "gGG"},
            "departed_ids": ("av_0", "bike_0", "bike_1"),
            "arrived_ids": (),
            "vehicles": {
                "av_0": _av("A_pre_0", 18.0, 0, 3.0, 5.0),
                "bike_0": _bike("B_pre_0", 15.0, 0, 0.0, 4.0),
                "bike_1": _bike(":J_1_0", 5.0, 0, 10.0, 4.0),
            },
        },
        # Substep 1 (t=0.2, main, step 0 sub 0): TLS turns red; bike_1 clears crossing zone & arrives
        {
            "sim_time": 0.2,
            "tls": {"TL_J": "rrr"},
            "departed_ids": (),
            "arrived_ids": ("bike_1",),
            "vehicles": {
                "av_0": _av("A_pre_0", 19.5, 0, 4.5, 5.0),
                "bike_0": _bike("B_pre_0", 17.0, 0, 2.0, 4.0),
                "bike_1": _bike("B_out_0", 2.0, 1, 17.0, 4.0),
            },
        },
        # Substep 2 (t=0.3, main, step 0 sub 1): av_0 crosses stop line into :J_0_0 on red -> red_light_crossing!
        {
            "sim_time": 0.3,
            "tls": {"TL_J": "rrr"},
            "departed_ids": (),
            "arrived_ids": (),
            "vehicles": {
                "av_0": _av(":J_0_0", 1.0, 0, 6.0, 5.0),
                "bike_0": _bike("B_pre_0", 19.0, 0, 4.0, 4.0),
            },
        },
        # Substep 3 (t=0.4, main, step 1 sub 0): av_0 enters crossing zone, brakes (-10 m/s^2); TTC(av_0, bike_0) = 0.525s < 2s!
        {
            "sim_time": 0.4,
            "tls": {"TL_J": "gGG"},
            "departed_ids": (),
            "arrived_ids": (),
            "vehicles": {
                "av_0": _av(":J_0_0", 5.0, 0, 10.0, 4.0),
                "bike_0": _bike(":J_1_0", 2.0, 0, 7.0, 4.0),
            },
        },
        # Substep 4 (t=0.5, main, step 1 sub 1): av_0 clears crossing zone & arrives; main phase ends
        {
            "sim_time": 0.5,
            "tls": {"TL_J": "gGG"},
            "departed_ids": (),
            "arrived_ids": ("av_0",),
            "vehicles": {
                "av_0": _av("A_out_0", 1.0, 1, 16.0, 4.5),
                "bike_0": _bike(":J_1_0", 3.0, 0, 8.0, 4.0),
            },
        },
        # Substep 5 (t=0.6, drain): bike_0 enters crossing zone -> cross_phase PET with av_0 (0.6 - 0.5 = 0.1s)
        {
            "sim_time": 0.6,
            "tls": {"TL_J": "gGG"},
            "departed_ids": (),
            "arrived_ids": (),
            "vehicles": {
                "bike_0": _bike(":J_1_0", 4.5, 0, 9.5, 4.0),
            },
        },
        # Substep 6 (t=0.7, drain): bike_0 clears crossing zone & arrives
        {
            "sim_time": 0.7,
            "tls": {"TL_J": "gGG"},
            "departed_ids": (),
            "arrived_ids": ("bike_0",),
            "vehicles": {
                "bike_0": _bike("B_out_0", 2.0, 1, 17.0, 4.0),
            },
        },
    ]
    return frames, lane_lengths


class _StubAuditEnv:
    """Deterministic PettingZoo-style env stub matching AVCyclistParallelEnv's lifecycle.

    Intentionally puts placeholder ``0.0 / 1.0 / ()`` fields on cyclists inside
    ``env._last_snapshot`` (just like ``observation.py#L1127``'s ``only_av_allowed_speed=True``)
    so tests prove the side-channel reads REAL cyclist fields directly from ``conn``.
    """

    def __init__(self, frames: list[dict[str, Any]], lane_lengths: dict[str, float]) -> None:
        self._frames = frames
        self._lane_lengths = lane_lengths
        self.possible_agents = ["av_0"]
        self.agents: list[str] = []
        self.num_actions = 9
        self.action_names = [
            "keep",
            "accel",
            "strong_accel",
            "decel",
            "yield_stop",
            "lane_left",
            "lane_right",
            "mild_accel",
            "mild_decel",
        ]
        self.control_mode = "rl"
        self.sim_step_length = 0.1
        self.action_repeat = 2
        self.obs_config = ObservationConfig(
            max_cyclists=1,  # Only 1 slot so 2 cyclists exercise missed-selection!
            max_vehicles=5,
            perception_range=60.0,
            cyclist_vclass="bicycle",
            cyclist_los_occlusion=False,
        )
        self._expected_cyclists = {"bike_0", "bike_1"}
        self._speed_cmd_failures = 0
        self._conn = _StubTraCIConn(frames, lane_lengths)
        self._backend: Any = _StubBackend(self._conn)
        self._last_snapshot: SimSnapshot | None = None
        self._decision_idx = 0
        self._seed = 0

    def _build_simplified_env_snapshot(self) -> SimSnapshot:
        """Mirror observation.py#L1127: real AV fields, placeholder 0/1/() for cyclists."""
        f = self._conn.frame
        vehs: dict[str, VehicleState] = {}
        for vid, vd in f["vehicles"].items():
            is_av = vid in self.possible_agents
            is_cyc = vd["vclass"] == "bicycle"
            rad = math.radians(float(vd["angle_deg"]))
            hl = 0.5 * float(vd["length"])
            cx = float(vd["front_xy"][0]) - hl * math.sin(rad)
            cy = float(vd["front_xy"][1]) - hl * math.cos(rad)
            vehs[vid] = VehicleState(
                veh_id=vid,
                x=cx,
                y=cy,
                speed=float(vd["speed"]),
                angle_deg=float(vd["angle_deg"]),
                vclass=str(vd["vclass"]),
                is_av=is_av,
                lane_id=str(vd["lane_id"]),
                # Deliberate placeholder 0.0 / 1.0 / () on cyclists matching observation.py#L1127
                lane_pos=0.0 if is_cyc else float(vd["lane_pos"]),
                lane_length=1.0 if is_cyc else float(self._lane_lengths[vd["lane_id"]]),
                length=float(vd["length"]),
                width=float(vd["width"]),
                route=() if is_cyc else tuple(vd["route"]),
                route_index=0 if is_cyc else int(vd["route_index"]),
            )
        return SimSnapshot(
            sim_time=float(f["sim_time"]),
            vehicles=vehs,
            av_ids=tuple(self.possible_agents),
            cyclist_ids=tuple(sorted(v for v, d in f["vehicles"].items() if d["vclass"] == "bicycle")),
            departed_ids=tuple(f.get("departed_ids", ())),
            arrived_ids=tuple(f.get("arrived_ids", ())),
        )

    def reset(self, seed: int | None = None) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        self._seed = 0 if seed is None else int(seed)
        self._decision_idx = 0
        self._conn._idx = -1
        self._backend.start()
        self._backend.step()  # Substep 0
        self._last_snapshot = self._build_simplified_env_snapshot()
        self.agents = list(self.possible_agents)
        obs = {
            "av_0": np.array([float(self._seed % 10), 0.1], dtype=np.float32),
        }
        infos = {
            "av_0": {
                "action_mask": np.ones(self.num_actions, dtype=bool),
                "active": True,
                "spawned": True,
            }
        }
        return obs, infos

    def step(self, actions: dict[str, int]) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, bool], dict[str, bool], dict[str, dict[str, Any]]]:
        for _ in range(self.action_repeat):
            self._backend.step()
        self._last_snapshot = self._build_simplified_env_snapshot()
        self._decision_idx += 1
        act = int(actions["av_0"])
        done = self._decision_idx >= 2
        reward = 1.5 + 0.1 * act + 0.01 * (self._seed % 7)
        obs = {"av_0": np.array([float(self._seed % 10), float(self._decision_idx)], dtype=np.float32)}
        rewards = {"av_0": float(reward)}
        terms = {"av_0": done}
        truncs = {"av_0": False}
        info_av: dict[str, Any] = {
            "action_mask": np.ones(self.num_actions, dtype=bool),
            "active": not done,
            "spawned": True,
        }
        if done:
            self.agents = []
            info_av["episode_metrics"] = self._make_metrics(drained=False).to_dict()
        return obs, rewards, terms, truncs, {"av_0": info_av}

    def _make_metrics(self, *, drained: bool) -> EpisodeMetrics:
        return EpisodeMetrics(
            total_collisions=0,
            cyclist_collisions=0,
            min_ttc=0.525,
            av_passing_rate=1.0,
            cyclist_passing_rate=1.0 if drained else 0.5,
            av_spawned=1,
            av_arrived_safely=1,
            cyclist_spawned=2,
            cyclist_arrived_safely=2 if drained else 1,
            collision_pair_counts={
                "av_av": 0,
                "av_hdv": 0,
                "av_cyclist": 0,
                "hdv_hdv": 0,
                "hdv_cyclist": 0,
                "cyclist_cyclist": 0,
                "other": 0,
            },
            av_timeout=False,
            cyclist_drain_censored=False,
            gridlock=False,
        )

    def get_episode_metrics(self) -> EpisodeMetrics:
        return self._make_metrics(drained=False)

    def drain_remaining_cyclists(self) -> EpisodeMetrics:
        # Advance remaining 2 drain substeps (5 and 6)
        for _ in range(2):
            self._backend.step()
        self._last_snapshot = self._build_simplified_env_snapshot()
        return self._make_metrics(drained=True)

    def close(self) -> None:
        self._backend.close()


class _DeterministicStubPolicy:
    """Simple deterministic policy for OFF-vs-ON parity tests."""

    def __init__(self) -> None:
        self._step = 0
        self._seed = 0

    def configure_env(self, env: Any) -> None:
        del env

    def reset(self, seed: int | None = None) -> None:
        self._step = 0
        self._seed = 0 if seed is None else int(seed)

    def select_actions(
        self,
        obs: dict[str, np.ndarray],
        infos: dict[str, dict[str, Any]],
    ) -> dict[str, int]:
        del infos
        act = (self._seed + self._step) % 5
        self._step += 1
        return {aid: act for aid in obs}


class TestReadOnlyBackendProxy(unittest.TestCase):
    def test_proxy_delegates_fires_callback_and_detaches_cleanly(self) -> None:
        frames, lane_lengths = _build_main_drain_frames()
        topology = parse_net_topology_from_string(_synthetic_crossing_and_merging_xml())
        extraction = extract_conflicts(
            topology,
            av_routes=[("A_pre", "A_out")],
            bike_routes=[("B_pre", "B_out"), ("BM_pre", "A_out")],
            tls_phase_buckets=("g/G",),
        )
        env = _StubAuditEnv(frames, lane_lengths)
        orig_backend = env._backend
        orig_id = id(orig_backend)

        seen_times: list[float] = []
        proxy = ReadOnlyBackendProxy(orig_backend, lambda conn: seen_times.append(conn.simulation.getTime()))
        self.assertIs(proxy.wrapped_backend, orig_backend)
        self.assertEqual(id(proxy.wrapped_backend), orig_id)
        self.assertEqual(proxy.label, "stub_backend")
        self.assertFalse(proxy.is_running)

        proxy.start()
        self.assertTrue(proxy.is_running)
        self.assertTrue(orig_backend.is_running)
        proxy.step()
        proxy.step()
        self.assertEqual(orig_backend.step_calls, 2)
        self.assertEqual(seen_times, [0.1, 0.2])

        # Verify Observer.attach / detach restores exact original backend
        observer = Phase1SideChannelObserver(topology=topology, extraction=extraction)
        observer.attach(env)
        self.assertIsInstance(env._backend, ReadOnlyBackendProxy)
        self.assertIs(env._backend.wrapped_backend, orig_backend)
        observer.detach()
        self.assertIs(env._backend, orig_backend)


class TestRealCyclistSnapshotExtraction(unittest.TestCase):
    def test_real_non_placeholder_cyclist_capture_and_center_conversion(self) -> None:
        frames, lane_lengths = _build_main_drain_frames()
        topology = parse_net_topology_from_string(_synthetic_crossing_and_merging_xml())
        conn = _StubTraCIConn(frames, lane_lengths)
        conn.advance()  # Substep 0 (t=0.1)

        integrity = SnapshotIntegrityTracker()
        snap = collect_real_substep_snapshot(
            conn,
            phase="main",
            decision_step=0,
            substep=0,
            av_id_set=frozenset({"av_0"}),
            cyclist_vclass="bicycle",
            target_tls_ids=("TL_J",),
            topology=topology,
            integrity=integrity,
            vclass_cache={},
            geom_cache={},
            route_cache={},
            lane_length_cache={},
        )

        self.assertTrue(integrity.cyclist_all_real_non_placeholder)
        self.assertEqual(snap.live_tls_states, {"TL_J": "gGG"})

        # Verify AV center shift: front (10, 3), angle_deg=0 (North/+y), length=4 -> center (10, 1), heading=pi/2
        av0 = snap.vehicles["av_0"]
        self.assertTrue(av0.is_route_snapshot_valid)
        self.assertAlmostEqual(av0.x, 10.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(av0.y, 1.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(av0.heading_rad, math.pi / 2.0, places=9)  # type: ignore[arg-type]

        # Verify cyclist has REAL non-placeholder fields (never 0 / 1 / ())
        b0 = snap.vehicles["bike_0"]
        self.assertEqual(b0.role, "cyclist")
        self.assertTrue(b0.is_route_snapshot_valid)
        self.assertFalse(b0.placeholder_suspected)
        self.assertEqual(b0.lane_id, "B_pre_0")
        self.assertAlmostEqual(b0.lane_pos, 15.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(b0.lane_length, 20.0, places=9)  # type: ignore[arg-type]
        self.assertEqual(b0.route, ("B_pre", "B_out"))
        self.assertEqual(b0.route_index, 0)
        # Front (0, 10), angle_deg=90 (East/+x), length=1.8 -> center (-0.9, 10.0), heading=0.0
        self.assertAlmostEqual(b0.x, -0.9, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(b0.y, 10.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(b0.heading_rad, 0.0, places=9)  # type: ignore[arg-type]

    def test_genuine_traci_missing_fields_tracked_explicitly_without_placeholders(self) -> None:
        frames, lane_lengths = _build_main_drain_frames()
        topology = parse_net_topology_from_string(_synthetic_crossing_and_merging_xml())
        conn = _StubTraCIConn(
            frames,
            lane_lengths,
            fail_getters={("bike_0", "getLanePosition"): RuntimeError("traci disconnect")},
            fail_tls={"TL_J"},
        )
        conn.advance()

        integrity = SnapshotIntegrityTracker()
        snap = collect_real_substep_snapshot(
            conn,
            phase="main",
            decision_step=0,
            substep=0,
            av_id_set=frozenset({"av_0"}),
            cyclist_vclass="bicycle",
            target_tls_ids=("TL_J",),
            topology=topology,
            integrity=integrity,
            vclass_cache={},
            geom_cache={},
            route_cache={},
            lane_length_cache={},
        )

        b0 = snap.vehicles["bike_0"]
        self.assertIsNone(b0.lane_pos)  # NEVER substituted with 0.0!
        self.assertIn("lane_pos", b0.missing_fields)
        self.assertFalse(b0.is_route_snapshot_valid)
        self.assertFalse(integrity.cyclist_all_real_non_placeholder)
        int_dict = integrity.to_dict()
        self.assertEqual(int_dict["traci_read_errors"]["vehicle.getLanePosition"], 1)
        self.assertEqual(int_dict["tls_read_errors"]["TL_J"], 1)
        self.assertEqual(int_dict["by_role"]["cyclist"]["missing_field_counts"]["lane_pos"], 1)
        self.assertEqual(snap.live_tls_states, {})


class TestSelectedCyclistSlotsAndMultiEnvExposure(unittest.TestCase):
    def test_selected_cyclist_ids_matches_observation_builder_without_mutation(self) -> None:
        obs_cfg = ObservationConfig(
            max_cyclists=2,
            max_vehicles=5,
            perception_range=60.0,
            cyclist_vclass="bicycle",
            cyclist_los_occlusion=False,
        )
        builder = ObservationBuilder(obs_cfg)
        snap = SimSnapshot(
            sim_time=1.0,
            vehicles={
                "av_0": VehicleState("av_0", x=0.0, y=0.0, speed=5.0, is_av=True),
                "bike_far": VehicleState("bike_far", x=40.0, y=0.0, speed=4.0, vclass="bicycle"),
                "bike_near_b": VehicleState("bike_near_b", x=10.0, y=0.0, speed=4.0, vclass="bicycle"),
                "bike_near_a": VehicleState("bike_near_a", x=5.0, y=0.0, speed=4.0, vclass="bicycle"),
                "bike_out_of_range": VehicleState(
                    "bike_out_of_range", x=80.0, y=0.0, speed=4.0, vclass="bicycle"
                ),
            },
        )
        obs_before = builder.build_obs(snap, "av_0").copy()
        selected = compute_selected_cyclist_ids(snap, "av_0", obs_cfg)
        obs_after = builder.build_obs(snap, "av_0")

        self.assertEqual(selected, frozenset({"bike_near_a", "bike_near_b"}))
        self.assertNotIn("bike_far", selected)
        self.assertNotIn("bike_out_of_range", selected)
        np.testing.assert_array_equal(obs_before, obs_after)
        self.assertEqual(snap._cyc_vis_cache, {})

    def test_multi_env_identity_keys_preserve_separate_envs_on_identical_episode_id(self) -> None:
        frames, lane_lengths = _build_main_drain_frames()
        topology = parse_net_topology_from_string(_synthetic_crossing_and_merging_xml())
        extraction = extract_conflicts(
            topology,
            av_routes=[("A_pre", "A_out")],
            bike_routes=[("B_pre", "B_out"), ("BM_pre", "A_out")],
            tls_phase_buckets=("g/G",),
        )
        all_obs = []
        for env_id in ("env_0", "env_1"):
            env = _StubAuditEnv(frames, lane_lengths)
            obs_hook = Phase1SideChannelObserver(topology=topology, extraction=extraction)
            obs_hook.attach(env)
            try:
                _, _, ep_obs, _ = run_single_episode_rollout(
                    env,
                    _DeterministicStubPolicy(),
                    seed=2000,
                    run_id="shared_run",
                    env_id=env_id,
                    episode_id="ep_same",
                    drain_cyclists=False,
                    observer=obs_hook,
                )
                all_obs.extend(ep_obs)
            finally:
                obs_hook.detach()
                env.close()

        summary = summarize_exposure_and_missed_selection(
            all_obs, distance_window_m=35.0, tls_buckets=("g/G",)
        )
        ai = summary.approaching_or_inside.overall
        # Same run_id & episode_id across env_0 and env_1 must NOT collapse!
        self.assertEqual(ai.qualifying_episodes, 2)
        self.assertEqual(ai.qualifying_decisions, 2)
        self.assertEqual(ai.qualifying_instances, 4)
        self.assertEqual(ai.missed_instances, 2)
        self.assertAlmostEqual(ai.instance_missed_rate, 0.5, places=9)  # type: ignore[arg-type]
        self.assertEqual(summary.approaching_or_inside.by_tls_bucket_episodes["g/G"], 2)


class TestEndToEndStubAuditMainDrainAndMerging(unittest.TestCase):
    def test_full_audit_wiring_main_drain_merging_and_strict_json(self) -> None:
        frames, lane_lengths = _build_main_drain_frames()
        topology = parse_net_topology_from_string(_synthetic_crossing_and_merging_xml())
        extraction = extract_conflicts(
            topology,
            av_routes=[("A_pre", "A_out")],
            bike_routes=[("B_pre", "B_out"), ("BM_pre", "A_out")],
            tls_phase_buckets=("g/G",),
        )
        self.assertEqual(len(extraction.conflicts), 2)
        kinds = {c.conflict_kind for c in extraction.conflicts}
        self.assertEqual(kinds, {"crossing", "merging"})

        # Verify conflicts.py merging zone -> events.zone_from_mapping constructs concrete MergingBoundary
        merge_conflict = next(c for c in extraction.conflicts if c.conflict_kind == "merging")
        merge_zone_spec = zone_from_mapping(merge_conflict.zone.to_dict())
        self.assertIsNotNone(merge_zone_spec.merging_boundary)
        assert merge_zone_spec.merging_boundary is not None
        self.assertEqual(merge_zone_spec.merging_boundary.clearance_mode, "rear_past_clear_line")

        env_cfg = {
            "sim": {"backend": "traci", "sim_step_length": 0.1, "action_repeat": 2},
            "scenario": {"name": "synthetic_south_unit", "max_steps": 10},
            "observation": {"cyclist_vclass": "bicycle"},
            "action": {"occ_stationary_ttc_speed_mps": 2.5},
        }

        payload = run_phase1_audit(
            env_config=env_cfg,
            seeds=[2000, 2034],
            policy_name="idm",
            drain_cyclists=True,
            verify_parity=True,
            include_event_windows=False,
            run_id="unit_run_1",
            env_id="unit_env_0",
            pet_config=PETMatchingConfig(max_interaction_gap_s=15.0, risk_threshold_s=1.5),
            ttc_config=TTCConfig(prediction_horizon_s=3.0, margin_m=0.0),
            smoothness_config=SmoothnessConfig(),
            topology=topology,
            extraction=extraction,
            env_factory=lambda _cfg: _StubAuditEnv(frames, lane_lengths),
            policy_factory=lambda _env, _seed: _DeterministicStubPolicy(),
            verbose=False,
        )

        # 1. Schema & metadata provenance
        self.assertEqual(payload["audit_schema_version"], AUDIT_SCHEMA_VERSION)
        self.assertEqual(payload["conflicts_schema_version"], CONFLICTS_SCHEMA_VERSION)
        self.assertEqual(payload["events_schema_version"], EVENTS_SCHEMA_VERSION)
        self.assertEqual(payload["run_id"], "unit_run_1")
        self.assertEqual(payload["env_id"], "unit_env_0")
        self.assertEqual(payload["metadata"]["seeds"], [2000, 2034])
        self.assertTrue(payload["metadata"]["drain_cyclists"])
        self.assertAlmostEqual(payload["metadata"]["occ_stationary_ttc_speed_mps"], 2.5, places=9)

        # 2. Real non-placeholder cyclist snapshots proven despite fake env._last_snapshot
        snap_overall = payload["snapshot_integrity"]["overall"]
        self.assertTrue(snap_overall["cyclist_snapshots_all_real_non_placeholder"])
        self.assertEqual(snap_overall["by_role"]["cyclist"]["placeholder_suspected_samples"], 0)
        self.assertGreater(snap_overall["by_role"]["cyclist"]["valid_samples"], 0)

        # 3. Exposure & missed-selection (max_cyclists=1 -> bike_1 closer than bike_0 at t=0.1 -> bike_0 missed!)
        exp_ai = payload["exposure_summary"]["overall"]["approaching_or_inside"]["overall"]
        self.assertEqual(exp_ai["qualifying_episodes"], 2)
        self.assertEqual(exp_ai["qualifying_decisions"], 2)
        self.assertEqual(exp_ai["qualifying_instances"], 4)  # 2 bikes * 2 episodes at t=0.1 g/G
        self.assertEqual(exp_ai["missed_instances"], 2)  # bike_0 missed in both episodes
        self.assertAlmostEqual(exp_ai["instance_missed_rate"], 0.5, places=9)

        # 4. Main vs cross_phase PET strictly separated (never folded into main!)
        ev_rep = payload["events_report"]
        ext = ev_rep["external_selection_summary"]
        drain = ev_rep["drain_summary"]
        # Main PET: bike_1 [0.1, 0.2] -> av_0 [0.4, 0.5] => PET = 0.2 s (2 episodes => count=2)
        self.assertEqual(ext["pet_summary"]["phase_scope"], "main")
        self.assertEqual(ext["pet_summary"]["valid_encounter_count"], 2)
        self.assertEqual(ext["pet_summary"]["non_overlap_count"], 2)
        self.assertAlmostEqual(ext["pet_summary"]["non_overlap_pet_stats"]["min"], 0.2, places=6)
        self.assertAlmostEqual(ext["pet_summary"]["combined_risk_rate"], 1.0, places=9)
        # Cross-phase PET: av_0 [0.4, 0.5] (main) -> bike_0 [0.6, 0.7] (drain) => PET = 0.1 s (count=2)
        self.assertEqual(drain["pet_cross_phase"]["phase_scope"], "cross_phase")
        self.assertEqual(drain["pet_cross_phase"]["valid_encounter_count"], 2)
        self.assertAlmostEqual(drain["pet_cross_phase"]["non_overlap_pet_stats"]["min"], 0.1, places=6)

        # 5. Independent av_cyclist TTC preserved with full config & both pair-instance and substep rates
        ttc_cyc = ev_rep["ttc_av_cyclist_main"]
        self.assertEqual(ttc_cyc["pair_type"], "av_cyclist")
        self.assertAlmostEqual(ttc_cyc["prediction_horizon_s"], 3.0, places=9)
        self.assertAlmostEqual(ttc_cyc["min_active_speed_mps"], 0.25, places=9)
        self.assertAlmostEqual(ttc_cyc["rear_align_cos_threshold"], 0.7, places=9)
        self.assertAlmostEqual(ttc_cyc["min_ttc_s"], 0.525, places=6)
        self.assertGreaterEqual(ttc_cyc["pair_instance_ttc_lt_2s_count"], 2)
        self.assertGreaterEqual(ttc_cyc["substep_ttc_lt_2s_count"], 2)

        # 6. Smoothness substep jerk (m/s^3), harsh brake onset, and separated scopes
        smooth_g = ext["smoothness_main"]["global"]["pooled"]
        self.assertEqual(smooth_g["sample_count"], 6)  # 3 jerk samples * 2 episodes
        self.assertEqual(smooth_g["harsh_brake_onset_total"], 2)
        self.assertIn("potential_interaction_35m", ext["smoothness_main"])
        self.assertIn("interaction", ext["smoothness_main"])
        self.assertIn("non_directed_spatial_pet", payload)
        self.assertIn("tls_stop_line_crossings", payload)
        self.assertIn("actuator_compliance_summary", payload)

        # 7. Completeness main vs drain + real red-light crossing detection
        comp_main = ext["completeness_main"]
        comp_drain = drain["completeness_drain"]
        self.assertEqual(comp_main["rates"]["red_light_crossing_rate"]["count"], 2)
        self.assertEqual(comp_main["rates"]["red_light_crossing_rate"]["denominator"], 2)
        self.assertAlmostEqual(comp_main["rates"]["red_light_crossing_rate"]["rate"], 1.0, places=9)
        self.assertEqual(comp_drain["drain_entered_episodes"], 2)
        self.assertEqual(comp_drain["drain_substeps_total"], 4)
        self.assertAlmostEqual(comp_drain["rates"]["cyclist_arrival_rate"]["rate"], 1.0, places=9)

        # 8. Default event_windows omitted while failure_samples are retained
        self.assertFalse(ev_rep["event_windows_included"])
        ep0 = ev_rep["per_episode"][0]
        self.assertNotIn("event_windows", ep0)
        failure_types = {f["event_type"] for f in ep0["failure_samples"]}
        self.assertIn("red_light_crossing", failure_types)
        self.assertIn("ttc_lt_2s", failure_types)
        self.assertIn("pet_short", failure_types)

        # 9. OFF-vs-ON parity verified across both seeds
        parity = payload["parity_verification"]
        self.assertIsNotNone(parity)
        self.assertTrue(parity["verified"])
        self.assertTrue(parity["summary"]["all_exact_match"])
        self.assertTrue(parity["summary"]["action_exact_match"])
        self.assertEqual(parity["summary"]["total_action_mismatches"], 0)
        self.assertEqual(parity["summary"]["total_action_decisions_compared"], 4)
        self.assertTrue(parity["summary"]["collisions_exact_match"])
        self.assertTrue(parity["summary"]["throughput_exact_match"])
        self.assertTrue(parity["summary"]["returns_exact_match"])
        self.assertEqual(parity["summary"]["max_abs_step_reward_diff"], 0.0)

        # 10. Strict JSON serialization round-trip (allow_nan=False) + include_event_windows=True check
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = write_audit_json(payload, Path(tmpdir) / "audit.json")
            reloaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(reloaded["audit_schema_version"], AUDIT_SCHEMA_VERSION)
            self.assertTrue(reloaded["parity_verification"]["verified"])

        payload_with_win = run_phase1_audit(
            env_config=env_cfg,
            seeds=[2000],
            policy_name="idm",
            drain_cyclists=True,
            verify_parity=False,
            include_event_windows=True,
            run_id="unit_run_win",
            env_id="unit_env_0",
            topology=topology,
            extraction=extraction,
            env_factory=lambda _cfg: _StubAuditEnv(frames, lane_lengths),
            policy_factory=lambda _env, _seed: _DeterministicStubPolicy(),
            verbose=False,
        )
        self.assertTrue(payload_with_win["events_report"]["event_windows_included"])
        ep_win = payload_with_win["events_report"]["per_episode"][0]
        self.assertIn("event_windows", ep_win)
        win_types = {w["event_type"] for w in ep_win["event_windows"]}
        self.assertIn("harsh_brake_onset", win_types)
        self.assertIn("missed_selection", win_types)

    def test_unordered_av_av_ttc_no_double_count_and_car_following_preserved(self) -> None:
        topology = parse_net_topology_from_string(_synthetic_crossing_and_merging_xml())
        extraction = extract_conflicts(
            topology,
            av_routes=[("A_pre", "A_out")],
            bike_routes=[("B_pre", "B_out")],
            tls_phase_buckets=("g/G",),
        )
        lane_lengths = {
            "A_pre_0": 20.0,
            ":J_0_0": 10.0,
            "A_out_0": 30.0,
            "B_pre_0": 20.0,
            ":J_1_0": 10.0,
            "B_out_0": 20.0,
        }
        frames = [
            # Substep 0: perpendicular crossing av_0 (North) vs av_1 (East), exact TTC = 0.62s < 2s;
            # plus bike_0 (East, beyond horizon vs av_0, rear-aligned vs av_1).
            {
                "sim_time": 0.1,
                "tls": {"TL_J": "gGG"},
                "departed_ids": ("av_0", "av_1", "bike_0"),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 6.0),
                        "speed": 5.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": ":J_0_0",
                        "lane_pos": 1.0,
                        "route": ("A_pre", "A_out"),
                        "route_index": 0,
                    },
                    "av_1": {
                        "vclass": "passenger",
                        "front_xy": (6.0, 10.0),
                        "speed": 5.0,
                        "angle_deg": 90.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": ":J_1_0",
                        "lane_pos": 1.0,
                        "route": ("B_pre", "B_out"),
                        "route_index": 0,
                    },
                    "bike_0": {
                        "vclass": "bicycle",
                        "front_xy": (1.9, 10.0),
                        "speed": 4.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "B_pre_0",
                        "lane_pos": 16.9,
                        "route": ("B_pre", "B_out"),
                        "route_index": 0,
                    },
                },
            },
            # Substep 1: car-following av_1 (faster, behind) approaching av_0 (leader), both North.
            # Lexicographically av_0 < av_1, so forward (av_0 -> av_1) is rear-aligned excluded,
            # while reverse (av_1 -> av_0) is included with exact TTC = 1.0s < 2s.
            {
                "sim_time": 0.2,
                "tls": {"TL_J": "gGG"},
                "departed_ids": (),
                "arrived_ids": ("av_0", "av_1"),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 17.0),
                        "speed": 4.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": "A_out_0",
                        "lane_pos": 2.0,
                        "route": ("A_pre", "A_out"),
                        "route_index": 1,
                    },
                    "av_1": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 7.0),
                        "speed": 10.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": ":J_0_0",
                        "lane_pos": 2.0,
                        "route": ("A_pre", "A_out"),
                        "route_index": 0,
                    },
                },
            },
        ]

        conn = _StubTraCIConn(frames, lane_lengths)
        backend = _StubBackend(conn)
        observer = Phase1SideChannelObserver(
            topology=topology,
            extraction=extraction,
            ttc_config=TTCConfig(prediction_horizon_s=3.0, margin_m=0.0),
        )
        proxy = ReadOnlyBackendProxy(backend, observer._on_after_substep)
        observer.begin_episode(
            run_id="av_av_dedup_run",
            env_id="env_0",
            episode_id="ep_1",
            possible_agents=["av_0", "av_1"],
            control_mode="rl",
            sim_step_length=0.1,
        )
        proxy.start()
        proxy.step()  # Substep 0: crossing
        proxy.step()  # Substep 1: car-following
        report, _, _ = observer.finalize_episode(
            av_timeout=False,
            main_gridlock=False,
            drain_enabled=False,
            cyclist_drain_censored=False,
            drain_gridlock=False,
        )

        ttc_all = report.ttc_main
        ttc_motor = report.ttc_by_pair_type_main["av_motor"]
        ttc_cyc = report.ttc_by_pair_type_main["av_cyclist"]

        # Crossing counted ONCE + car-following counted ONCE (not dropped, not doubled!)
        self.assertEqual(ttc_motor.evaluated_pair_instances, 2)
        self.assertEqual(ttc_motor.pair_instance_ttc_lt_2s_count, 2)
        self.assertEqual(ttc_motor.evaluated_substeps, 2)
        self.assertEqual(ttc_motor.substep_ttc_lt_2s_count, 2)
        self.assertIsNotNone(ttc_motor.min_ttc_s)
        self.assertAlmostEqual(ttc_motor.min_ttc_s, 0.62, places=6)  # type: ignore[arg-type]

        # av_cyclist stays intact and av_motor + av_cyclist sum cleanly into ttc_main
        self.assertEqual(ttc_cyc.evaluated_pair_instances, 1)
        self.assertEqual(ttc_cyc.pair_instance_ttc_lt_2s_count, 0)
        self.assertEqual(ttc_cyc.excluded_rear_aligned_pairs, 1)
        self.assertEqual(
            ttc_all.evaluated_pair_instances,
            ttc_motor.evaluated_pair_instances + ttc_cyc.evaluated_pair_instances,
        )
        self.assertEqual(ttc_all.pair_instance_ttc_lt_2s_count, 2)

        # Exactly 2 ttc_lt_2s failure samples (no duplicate crossing, follower recorded on car-follow)
        ttc_failures = [f for f in report.failure_samples if f.event_type == "ttc_lt_2s"]
        self.assertEqual(len(ttc_failures), 2)
        self.assertEqual(ttc_failures[0].substep, 0)
        self.assertEqual(ttc_failures[0].vehicle_id, "av_0")
        self.assertEqual(ttc_failures[0].payload["other_id"], "av_1")
        self.assertAlmostEqual(ttc_failures[0].payload["ttc_s"], 0.62, places=6)
        self.assertEqual(ttc_failures[1].substep, 1)
        self.assertEqual(ttc_failures[1].vehicle_id, "av_1")
        self.assertEqual(ttc_failures[1].payload["other_id"], "av_0")
        self.assertAlmostEqual(ttc_failures[1].payload["ttc_s"], 1.0, places=6)


class TestOffVsOnParityChecker(unittest.TestCase):
    def _base_trace(self) -> EpisodeRolloutTrace:
        return EpisodeRolloutTrace(
            seed=2034,
            episode_id="ep_1_seed_2034",
            rl_steps=2,
            step_actions=[{"av_0": 0, "av_1": 3}, {"av_0": 1, "av_1": 4}],
            step_rewards=[{"av_0": 0.5, "av_1": -0.2}, {"av_0": 0.8, "av_1": 0.1}],
            episode_returns={"av_0": 1.3, "av_1": -0.1},
            mean_av_return=0.6,
            legacy_metrics={
                "total_collisions": 0,
                "cyclist_collisions": 0,
                "collision_pair_counts": {"av_av": 0, "av_cyclist": 0, "av_hdv": 0},
                "av_passing_rate": 1.0,
                "cyclist_passing_rate": 1.0,
                "av_arrived_safely": 2,
                "cyclist_arrived_safely": 2,
                "av_spawned": 2,
                "cyclist_spawned": 2,
            },
        )

    def test_exact_match_passes(self) -> None:
        res = compare_parity_traces(self._base_trace(), self._base_trace())
        self.assertTrue(res["all_exact_match"])
        self.assertTrue(res["actions"]["exact_match"])
        self.assertEqual(res["actions"]["mismatch_count"], 0)
        self.assertTrue(res["collisions"]["exact_match"])
        self.assertTrue(res["throughput"]["exact_match"])
        self.assertTrue(res["returns"]["exact_match"])
        self.assertEqual(res["returns"]["max_abs_step_reward_diff"], 0.0)

    def test_intentional_action_mismatch_detected(self) -> None:
        off = self._base_trace()
        on = self._base_trace()
        on.step_actions[1]["av_1"] = 2
        res = compare_parity_traces(off, on)
        self.assertFalse(res["all_exact_match"])
        self.assertFalse(res["actions"]["exact_match"])
        self.assertEqual(res["actions"]["mismatch_count"], 1)
        self.assertEqual(res["actions"]["first_mismatch"]["decision_step"], 1)
        self.assertEqual(res["actions"]["first_mismatch"]["agent_id"], "av_1")
        self.assertEqual(res["actions"]["first_mismatch"]["off_action"], 4)
        self.assertEqual(res["actions"]["first_mismatch"]["on_action"], 2)

    def test_intentional_collision_mismatch_detected(self) -> None:
        off = self._base_trace()
        on = self._base_trace()
        on.legacy_metrics["total_collisions"] = 1
        on.legacy_metrics["cyclist_collisions"] = 1
        on.legacy_metrics["collision_pair_counts"]["av_cyclist"] = 1
        res = compare_parity_traces(off, on)
        self.assertFalse(res["all_exact_match"])
        self.assertFalse(res["collisions"]["exact_match"])
        self.assertTrue(res["actions"]["exact_match"])

    def test_intentional_throughput_mismatch_detected(self) -> None:
        off = self._base_trace()
        on = self._base_trace()
        on.legacy_metrics["cyclist_passing_rate"] = 0.9
        on.legacy_metrics["cyclist_arrived_safely"] = 1
        res = compare_parity_traces(off, on)
        self.assertFalse(res["all_exact_match"])
        self.assertFalse(res["throughput"]["exact_match"])

    def test_intentional_return_and_reward_mismatch_detected(self) -> None:
        off = self._base_trace()
        on = self._base_trace()
        on.step_rewards[0]["av_0"] = 0.5 + 1e-6
        on.episode_returns["av_0"] = 1.3 + 1e-6
        on.mean_av_return = 0.6 + 5e-7
        res = compare_parity_traces(off, on)
        self.assertFalse(res["all_exact_match"])
        self.assertFalse(res["returns"]["exact_match"])
        self.assertGreater(res["returns"]["max_abs_step_reward_diff"], 1e-12)


def _synthetic_two_zone_xml() -> str:
    """Two well-separated junctions J_A (x=10, y=10) and J_B (x=210, y=10) for P1-2 tests."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<net version="1.20">
    <edge id=":JA_0" function="internal">
        <lane id=":JA_0_0" index="0" disallow="tram" speed="13.89" length="10.00" width="3.20" shape="10,5 10,15"/>
    </edge>
    <edge id=":JA_1" function="internal">
        <lane id=":JA_1_0" index="0" allow="bicycle" speed="5.56" length="10.00" width="1.00" shape="5,10 15,10"/>
    </edge>
    <edge id=":JB_0" function="internal">
        <lane id=":JB_0_0" index="0" disallow="tram" speed="13.89" length="10.00" width="3.20" shape="210,5 210,15"/>
    </edge>
    <edge id=":JB_1" function="internal">
        <lane id=":JB_1_0" index="0" allow="bicycle" speed="5.56" length="10.00" width="1.00" shape="205,10 215,10"/>
    </edge>
    <edge id="AA_pre" from="NA0" to="J_A">
        <lane id="AA_pre_0" index="0" disallow="tram" speed="13.89" length="40.00" width="3.20" shape="10,-35 10,5"/>
    </edge>
    <edge id="AA_out" from="J_A" to="NA2">
        <lane id="AA_out_0" index="0" disallow="tram" speed="13.89" length="30.00" width="3.20" shape="10,15 10,45"/>
    </edge>
    <edge id="BA_pre" from="MA0" to="J_A">
        <lane id="BA_pre_0" index="0" allow="bicycle" speed="5.56" length="40.00" width="1.00" shape="-35,10 5,10"/>
    </edge>
    <edge id="BA_out" from="J_A" to="MA2">
        <lane id="BA_out_0" index="0" allow="bicycle" speed="5.56" length="20.00" width="1.00" shape="15,10 35,10"/>
    </edge>
    <edge id="AB_pre" from="NB0" to="J_B">
        <lane id="AB_pre_0" index="0" disallow="tram" speed="13.89" length="40.00" width="3.20" shape="210,-35 210,5"/>
    </edge>
    <edge id="AB_out" from="J_B" to="NB2">
        <lane id="AB_out_0" index="0" disallow="tram" speed="13.89" length="30.00" width="3.20" shape="210,15 210,45"/>
    </edge>
    <edge id="BB_pre" from="MB0" to="J_B">
        <lane id="BB_pre_0" index="0" allow="bicycle" speed="5.56" length="40.00" width="1.00" shape="165,10 205,10"/>
    </edge>
    <edge id="BB_out" from="J_B" to="MB2">
        <lane id="BB_out_0" index="0" allow="bicycle" speed="5.56" length="20.00" width="1.00" shape="215,10 235,10"/>
    </edge>
    <tlLogic id="TL_A" type="static" programID="0" offset="0">
        <phase duration="22" state="gG"/>
        <phase duration="29" state="rr"/>
    </tlLogic>
    <tlLogic id="TL_B" type="static" programID="0" offset="0">
        <phase duration="22" state="gG"/>
        <phase duration="29" state="rr"/>
    </tlLogic>
    <junction id="J_A" type="traffic_light" x="10" y="10" incLanes="AA_pre_0 BA_pre_0" intLanes=":JA_0_0 :JA_1_0">
        <request index="0" response="00" foes="10" cont="0"/>
        <request index="1" response="01" foes="01" cont="0"/>
    </junction>
    <junction id="J_B" type="traffic_light" x="210" y="10" incLanes="AB_pre_0 BB_pre_0" intLanes=":JB_0_0 :JB_1_0">
        <request index="0" response="00" foes="10" cont="0"/>
        <request index="1" response="01" foes="01" cont="0"/>
    </junction>
    <connection from="AA_pre" to="AA_out" fromLane="0" toLane="0" via=":JA_0_0" tl="TL_A" linkIndex="0" dir="s" state="o"/>
    <connection from=":JA_0" to="AA_out" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="BA_pre" to="BA_out" fromLane="0" toLane="0" via=":JA_1_0" tl="TL_A" linkIndex="1" dir="s" state="O"/>
    <connection from=":JA_1" to="BA_out" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="AB_pre" to="AB_out" fromLane="0" toLane="0" via=":JB_0_0" tl="TL_B" linkIndex="0" dir="s" state="o"/>
    <connection from=":JB_0" to="AB_out" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="BB_pre" to="BB_out" fromLane="0" toLane="0" via=":JB_1_0" tl="TL_B" linkIndex="1" dir="s" state="O"/>
    <connection from=":JB_1" to="BB_out" fromLane="0" toLane="0" dir="s" state="M"/>
</net>
"""


def _synthetic_short_connectors_tls_xml() -> str:
    """Synthetic net exercising normal->int, 0.20m connector int->int, 0.10m skip, & multi-hop via."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<net version="1.20">
    <edge id=":T1_0" function="internal">
        <lane id=":T1_0_0" index="0" disallow="tram" speed="13.89" length="4.00" width="3.20" shape="0,20 0,24"/>
    </edge>
    <edge id=":U1_0" function="internal">
        <lane id=":U1_0_0" index="0" disallow="tram" speed="13.89" length="5.00" width="3.20" shape="0,34 0,39"/>
    </edge>
    <edge id=":T2_0" function="internal">
        <lane id=":T2_0_0" index="0" disallow="tram" speed="13.89" length="4.00" width="3.20" shape="0,39.2 0,43.2"/>
    </edge>
    <edge id=":T3_0" function="internal">
        <lane id=":T3_0_0" index="0" disallow="tram" speed="13.89" length="0.10" width="3.20" shape="0,58.2 0,58.3"/>
    </edge>
    <edge id=":T4_0" function="internal">
        <lane id=":T4_0_0" index="0" disallow="tram" speed="13.89" length="3.00" width="3.20" shape="0,73.3 0,76.3"/>
    </edge>
    <edge id=":T4_c0" function="internal">
        <lane id=":T4_c0_0" index="0" disallow="tram" speed="13.89" length="3.00" width="3.20" shape="0,76.3 0,79.3"/>
    </edge>
    <edge id="E0" from="N0" to="T1">
        <lane id="E0_0" index="0" disallow="tram" speed="13.89" length="20.00" width="3.20" shape="0,0 0,20"/>
    </edge>
    <edge id="E1" from="T1" to="U1">
        <lane id="E1_0" index="0" disallow="tram" speed="13.89" length="10.00" width="3.20" shape="0,24 0,34"/>
    </edge>
    <edge id="E_short" from="U1" to="T2">
        <lane id="E_short_0" index="0" disallow="tram" speed="13.89" length="0.20" width="3.20" shape="0,39 0,39.2"/>
    </edge>
    <edge id="E2" from="T2" to="T3">
        <lane id="E2_0" index="0" disallow="tram" speed="13.89" length="15.00" width="3.20" shape="0,43.2 0,58.2"/>
    </edge>
    <edge id="E3" from="T3" to="T4">
        <lane id="E3_0" index="0" disallow="tram" speed="13.89" length="15.00" width="3.20" shape="0,58.3 0,73.3"/>
    </edge>
    <edge id="E4" from="T4" to="N5">
        <lane id="E4_0" index="0" disallow="tram" speed="13.89" length="20.00" width="3.20" shape="0,79.3 0,99.3"/>
    </edge>
    <tlLogic id="TL1" type="static" programID="0" offset="0"><phase duration="20" state="r"/></tlLogic>
    <tlLogic id="TL2" type="static" programID="0" offset="0"><phase duration="20" state="g"/></tlLogic>
    <tlLogic id="TL3" type="static" programID="0" offset="0"><phase duration="20" state="R"/></tlLogic>
    <tlLogic id="TL4" type="static" programID="0" offset="0"><phase duration="20" state="G"/></tlLogic>
    <junction id="T1" type="traffic_light" x="0" y="22" incLanes="E0_0" intLanes=":T1_0_0">
        <request index="0" response="0" foes="0" cont="0"/>
    </junction>
    <junction id="U1" type="priority" x="0" y="36.5" incLanes="E1_0" intLanes=":U1_0_0">
        <request index="0" response="0" foes="0" cont="0"/>
    </junction>
    <junction id="T2" type="traffic_light" x="0" y="41.2" incLanes="E_short_0" intLanes=":T2_0_0">
        <request index="0" response="0" foes="0" cont="0"/>
    </junction>
    <junction id="T3" type="traffic_light" x="0" y="58.25" incLanes="E2_0" intLanes=":T3_0_0">
        <request index="0" response="0" foes="0" cont="0"/>
    </junction>
    <junction id="T4" type="traffic_light" x="0" y="76.3" incLanes="E3_0" intLanes=":T4_0_0 :T4_c0_0">
        <request index="0" response="00" foes="00" cont="1"/>
        <request index="1" response="00" foes="00" cont="0"/>
    </junction>
    <connection from="E0" to="E1" fromLane="0" toLane="0" via=":T1_0_0" tl="TL1" linkIndex="0" dir="s" state="o"/>
    <connection from=":T1_0" to="E1" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="E1" to="E_short" fromLane="0" toLane="0" via=":U1_0_0" dir="s" state="M"/>
    <connection from=":U1_0" to="E_short" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="E_short" to="E2" fromLane="0" toLane="0" via=":T2_0_0" tl="TL2" linkIndex="0" dir="s" state="O"/>
    <connection from=":T2_0" to="E2" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="E2" to="E3" fromLane="0" toLane="0" via=":T3_0_0" tl="TL3" linkIndex="0" dir="s" state="O"/>
    <connection from=":T3_0" to="E3" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="E3" to="E4" fromLane="0" toLane="0" via=":T4_0_0" tl="TL4" linkIndex="0" dir="s" state="O"/>
    <connection from=":T4_0" to="E4" fromLane="0" toLane="0" via=":T4_c0_0" dir="s" state="M"/>
    <connection from=":T4_c0" to="E4" fromLane="0" toLane="0" dir="s" state="M"/>
</net>
"""


class TestP1DirectedVsNonDirectedPET(unittest.TestCase):
    """Codex Round 2 P1-1 (Part B): directed-route PET vs non-directed spatial overlap."""

    def test_seed2000_merging_lateral_exit_and_non_directed_route_separation(self) -> None:
        net_path = REPO_ROOT / "maps" / "utbm_south.net.xml"
        topology = parse_net_topology(net_path)
        av_route = ("93656334#6", "30765041#0", "30765041#1", "30765041#2")
        bike_cross_route = ("30747223#14", "30747223#15", "30747223#16")
        bike_merge_route = ("30747223#14", "30765041#1", "30765041#2")
        extraction = extract_conflicts(
            topology,
            av_routes=[av_route],
            bike_routes=[bike_cross_route, bike_merge_route],
            tls_phase_buckets=("g/G",),
        )
        merge_c = next(c for c in extraction.conflicts if c.conflict_kind == "merging")
        cross_c = next(c for c in extraction.conflicts if c.conflict_kind == "crossing")
        self.assertEqual(merge_c.zone.zone_id, "401529236:av_r5_l5:bike_r2_l2:merging")
        self.assertEqual(cross_c.zone.zone_id, "401529236:av_r5_l5:bike_r3_l3:crossing")

        tls_all = {
            "401529235": "GGGggrr",
            "401529236": "rrGGGgg",
            "5496253482": "GG",
            "5496253483": "GG",
            "5496253484": "GG",
            "5496253485": "GG",
        }

        def _av9(lane_id: str, lane_pos: float, ridx: int, front_xy: tuple[float, float], speed: float) -> dict[str, Any]:
            return {
                "vclass": "passenger",
                "front_xy": front_xy,
                "speed": speed,
                "angle_deg": 172.39,  # SSE aligned with exit_direction_xy=(0.1324, -0.9912)
                "length": 4.0,
                "width": 1.8,
                "lane_id": lane_id,
                "lane_pos": lane_pos,
                "route": av_route,
                "route_index": ridx,
            }

        def _bike(lane_id: str, lane_pos: float, ridx: int, front_xy: tuple[float, float], speed: float) -> dict[str, Any]:
            return {
                "vclass": "bicycle",
                "front_xy": front_xy,
                "speed": speed,
                "angle_deg": 90.0,  # East (+x) along crossing 30747223#14 -> #15 -> #16
                "length": 1.8,
                "width": 0.6,
                "lane_id": lane_id,
                "lane_pos": lane_pos,
                "route": bike_cross_route,
                "route_index": ridx,
            }

        frames = [
            # t=55.0: bike_0 crosses 401529236 (touches both 5/3 crossing & 5/2 merging polygon)
            {
                "sim_time": 55.0,
                "tls": tls_all,
                "departed_ids": ("av_9", "bike_0", "bike_9"),
                "arrived_ids": (),
                "vehicles": {
                    "av_9": _av9("93656334#6_0", 5.0, 0, (1050.0, 5025.5), 4.0),
                    "bike_0": _bike(":401529236_3_0", 4.0, 0, (1060.4, 5020.65), 4.5),
                    "bike_9": _bike("30747223#14_0", 5.0, 0, (1050.0, 5020.3), 4.5),
                },
            },
            # t=56.0: bike_0 exits laterally east; bike_9 crosses 401529236
            {
                "sim_time": 56.0,
                "tls": tls_all,
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_9": _av9("93656334#6_0", 7.0, 0, (1051.5, 5025.5), 4.0),
                    "bike_0": _bike("30747223#15_0", 5.0, 1, (1071.5, 5022.4), 4.5),
                    "bike_9": _bike(":401529236_3_0", 4.0, 0, (1060.4, 5020.65), 4.5),
                },
            },
            # t=57.0: both cyclists far east (Seed 2000 coords: (1114.0, 5025.7) & (1094.2, 5024.2))
            {
                "sim_time": 57.0,
                "tls": tls_all,
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_9": _av9("93656334#6_0", 9.0, 0, (1053.0, 5025.5), 4.0),
                    "bike_0": _bike("30747223#16_0", 35.0, 2, (1114.9, 5025.7), 4.5),
                    "bike_9": _bike("30747223#16_0", 15.0, 2, (1095.1, 5024.2), 4.5),
                },
            },
            # t=60.8: av_9 enters :401529236_5_0 while bikes are 35-55m away laterally
            {
                "sim_time": 60.8,
                "tls": tls_all,
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_9": _av9(":401529236_5_0", 1.8, 1, (1059.9, 5018.6), 5.0),
                    "bike_0": _bike("30747223#16_0", 40.0, 2, (1114.9, 5025.7), 4.5),
                    "bike_9": _bike("30747223#16_0", 20.0, 2, (1095.1, 5024.2), 4.5),
                },
            },
            # t=62.0: av_9 clears south past downstream_clear_line
            {
                "sim_time": 62.0,
                "tls": tls_all,
                "departed_ids": (),
                "arrived_ids": ("av_9", "bike_0", "bike_9"),
                "vehicles": {
                    "av_9": _av9("30765041#2_0", 10.0, 3, (1062.0, 5005.0), 5.0),
                    "bike_0": _bike("30747223#16_0", 45.0, 2, (1120.0, 5026.0), 4.5),
                    "bike_9": _bike("30747223#16_0", 25.0, 2, (1100.0, 5024.5), 4.5),
                },
            },
        ]

        conn = _StubTraCIConn(frames, topology.lane_lengths)
        backend = _StubBackend(conn)
        observer = Phase1SideChannelObserver(topology=topology, extraction=extraction)
        proxy = ReadOnlyBackendProxy(backend, observer._on_after_substep)
        observer.begin_episode(
            run_id="seed2000_reg",
            env_id="env_0",
            episode_id="ep_seed_2000",
            possible_agents=["av_9"],
            control_mode="rl",
            sim_step_length=0.1,
        )
        proxy.start()
        for _ in frames:
            proxy.step()
        report, _, _ = observer.finalize_episode(
            av_timeout=False,
            main_gridlock=False,
            drain_enabled=False,
            cyclist_drain_censored=False,
            drain_gridlock=False,
        )

        # 1. Merging zone MUST have ZERO events in main PET (neither bike matches 5/2 route!).
        main_merge_events = [e for e in report.pet_events if e.zone_id == merge_c.zone.zone_id]
        self.assertEqual(main_merge_events, [])

        # 2. Crossing zone has BOTH directed non-overlapping PETs (4.8s & 3.8s), ZERO overlaps!
        main_cross_valid = [
            e
            for e in report.pet_events
            if e.zone_id == cross_c.zone.zone_id and e.status in ("valid", "overlap")
        ]
        self.assertEqual(len(main_cross_valid), 2)
        self.assertTrue(all(e.status == "valid" for e in main_cross_valid))
        cross_pets = sorted(float(e.pet_s) for e in main_cross_valid if e.pet_s is not None)
        self.assertAlmostEqual(cross_pets[0], 3.8, places=6)
        self.assertAlmostEqual(cross_pets[1], 4.8, places=6)

        # 3. Non-directed spatial PET logs merging encounters separately with 0 false overlaps!
        nd = observer.last_non_directed_spatial_pet
        self.assertEqual(nd["total_events"], 2)
        self.assertEqual(nd["overlap_count"], 0)
        self.assertEqual(nd["non_overlap_count"], 2)
        for ev in nd["events"]:
            self.assertEqual(ev["zone_id"], merge_c.zone.zone_id)
            self.assertTrue(ev["av_route_matches"])
            self.assertFalse(ev["bike_route_matches"])
            self.assertEqual(ev["status"], "valid")

    def test_true_simultaneous_non_directed_overlap_isolated_from_main_pet(self) -> None:
        topology = parse_net_topology_from_string(_synthetic_crossing_and_merging_xml())
        extraction = extract_conflicts(
            topology,
            av_routes=[("A_pre", "A_out")],
            bike_routes=[("B_pre", "B_out"), ("BM_pre", "A_out")],
            tls_phase_buckets=("g/G",),
        )
        merge_zid = next(c.zone.zone_id for c in extraction.conflicts if c.conflict_kind == "merging")
        lane_lengths = dict(topology.lane_lengths)

        frames = [
            # t=0.1: everyone outside merging zone
            {
                "sim_time": 0.1,
                "tls": {"TL_J": "gGG"},
                "departed_ids": ("av_0", "bike_cross", "bike_merge"),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 2.0),
                        "speed": 5.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": "A_pre_0",
                        "lane_pos": 17.0,
                        "route": ("A_pre", "A_out"),
                        "route_index": 0,
                    },
                    "bike_cross": {
                        "vclass": "bicycle",
                        "front_xy": (0.0, 10.0),
                        "speed": 4.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "B_pre_0",
                        "lane_pos": 15.0,
                        "route": ("B_pre", "B_out"),
                        "route_index": 0,
                    },
                    "bike_merge": {
                        "vclass": "bicycle",
                        "front_xy": (15.0, 0.0),
                        "speed": 4.0,
                        "angle_deg": 0.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "BM_pre_0",
                        "lane_pos": 10.0,
                        "route": ("BM_pre", "A_out"),
                        "route_index": 0,
                    },
                },
            },
            # t=0.2: av_0 AND non-matching bike_cross simultaneously inside merging polygon!
            {
                "sim_time": 0.2,
                "tls": {"TL_J": "gGG"},
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 15.0),  # center (10, 13) inside merging zone
                        "speed": 5.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": ":J_0_0",
                        "lane_pos": 9.0,
                        "route": ("A_pre", "A_out"),
                        "route_index": 0,
                    },
                    "bike_cross": {
                        "vclass": "bicycle",
                        "front_xy": (10.9, 13.5),  # center (10.0, 13.5) inside merging zone, wrong route!
                        "speed": 4.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": ":J_1_0",
                        "lane_pos": 5.0,
                        "route": ("B_pre", "B_out"),
                        "route_index": 0,
                    },
                    "bike_merge": {
                        "vclass": "bicycle",
                        "front_xy": (15.0, 2.0),
                        "speed": 4.0,
                        "angle_deg": 0.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "BM_pre_0",
                        "lane_pos": 12.0,
                        "route": ("BM_pre", "A_out"),
                        "route_index": 0,
                    },
                },
            },
            # t=0.3: av_0 clears north past y=15, bike_cross clears east
            {
                "sim_time": 0.3,
                "tls": {"TL_J": "gGG"},
                "departed_ids": (),
                "arrived_ids": ("bike_cross",),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 21.0),  # rear y=17 > 15 -> cleared!
                        "speed": 5.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": "A_out_0",
                        "lane_pos": 6.0,
                        "route": ("A_pre", "A_out"),
                        "route_index": 1,
                    },
                    "bike_cross": {
                        "vclass": "bicycle",
                        "front_xy": (25.0, 10.0),
                        "speed": 4.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "B_out_0",
                        "lane_pos": 10.0,
                        "route": ("B_pre", "B_out"),
                        "route_index": 1,
                    },
                    "bike_merge": {
                        "vclass": "bicycle",
                        "front_xy": (15.0, 4.0),
                        "speed": 4.0,
                        "angle_deg": 0.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "BM_pre_0",
                        "lane_pos": 14.0,
                        "route": ("BM_pre", "A_out"),
                        "route_index": 0,
                    },
                },
            },
            # t=0.5: directed bike_merge enters merging zone -> PET = 0.5 - 0.3 = 0.2s (valid!)
            {
                "sim_time": 0.5,
                "tls": {"TL_J": "gGG"},
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 25.0),
                        "speed": 5.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": "A_out_0",
                        "lane_pos": 10.0,
                        "route": ("A_pre", "A_out"),
                        "route_index": 1,
                    },
                    "bike_merge": {
                        "vclass": "bicycle",
                        "front_xy": (10.0, 14.5),  # center (10.0, 13.6) inside merging zone
                        "speed": 4.0,
                        "angle_deg": 0.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": ":J_2_0",
                        "lane_pos": 9.5,
                        "route": ("BM_pre", "A_out"),
                        "route_index": 0,
                    },
                },
            },
            # t=0.6: bike_merge clears merging zone
            {
                "sim_time": 0.6,
                "tls": {"TL_J": "gGG"},
                "departed_ids": (),
                "arrived_ids": ("av_0", "bike_merge"),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 30.0),
                        "speed": 5.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": "A_out_0",
                        "lane_pos": 15.0,
                        "route": ("A_pre", "A_out"),
                        "route_index": 1,
                    },
                    "bike_merge": {
                        "vclass": "bicycle",
                        "front_xy": (10.0, 20.0),  # rear y=18.2 > 15 -> cleared!
                        "speed": 4.0,
                        "angle_deg": 0.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "A_out_0",
                        "lane_pos": 5.0,
                        "route": ("BM_pre", "A_out"),
                        "route_index": 1,
                    },
                },
            },
        ]

        conn = _StubTraCIConn(frames, lane_lengths)
        backend = _StubBackend(conn)
        observer = Phase1SideChannelObserver(topology=topology, extraction=extraction)
        proxy = ReadOnlyBackendProxy(backend, observer._on_after_substep)
        observer.begin_episode(
            run_id="nd_overlap_iso",
            env_id="env_0",
            episode_id="ep_1",
            possible_agents=["av_0"],
            control_mode="rl",
            sim_step_length=0.1,
        )
        proxy.start()
        for _ in frames:
            proxy.step()
        report, _, _ = observer.finalize_episode(
            av_timeout=False,
            main_gridlock=False,
            drain_enabled=False,
            cyclist_drain_censored=False,
            drain_gridlock=False,
        )

        # Main PET for merging zone contains ONLY directed (av_0, bike_merge) with status="valid"
        merge_main = [e for e in report.pet_events if e.zone_id == merge_zid and e.status in ("valid", "overlap")]
        self.assertEqual(len(merge_main), 1)
        self.assertEqual(merge_main[0].status, "valid")
        self.assertEqual(set(merge_main[0].entity_pair), {"av_0", "bike_merge"})
        self.assertAlmostEqual(float(merge_main[0].pet_s), 0.2, places=6)  # type: ignore[arg-type]

        # Non-directed overlap (av_0, bike_cross) is recorded strictly in non_directed_spatial_pet
        nd = observer.last_non_directed_spatial_pet
        self.assertEqual(nd["overlap_count"], 1)
        self.assertEqual(nd["total_events"], 1)
        self.assertEqual(nd["events"][0]["zone_id"], merge_zid)
        self.assertEqual(nd["events"][0]["av_id"], "av_0")
        self.assertEqual(nd["events"][0]["bike_id"], "bike_cross")
        self.assertTrue(nd["events"][0]["av_route_matches"])
        self.assertFalse(nd["events"][0]["bike_route_matches"])
        self.assertEqual(nd["events"][0]["status"], "overlap")


class TestP1SmoothnessInteractionScopes(unittest.TestCase):
    """Codex Round 2 P1-2: no cross-zone interaction false positives + 35m vs actual split."""

    def test_cross_zone_occupancy_never_triggers_interaction_jerk(self) -> None:
        topology = parse_net_topology_from_string(_synthetic_two_zone_xml())
        extraction = extract_conflicts(
            topology,
            av_routes=[("AA_pre", "AA_out"), ("AB_pre", "AB_out")],
            bike_routes=[("BA_pre", "BA_out"), ("BB_pre", "BB_out")],
            tls_phase_buckets=("g/G",),
        )
        self.assertEqual(len(extraction.conflicts), 2)

        speeds = [5.0, 4.5, 3.0, 2.0, 3.0]
        frames = [
            {
                "sim_time": round(0.1 * (idx + 1), 3),
                "tls": {"TL_A": "gG", "TL_B": "gG"},
                "departed_ids": ("av_0", "bike_b") if idx == 0 else (),
                "arrived_ids": (),
                "vehicles": {
                    # av_0 occupies zone_A (x=10, y=10)
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 10.5 + 0.1 * idx),
                        "speed": spd,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": ":JA_0_0",
                        "lane_pos": 5.5 + 0.1 * idx,
                        "route": ("AA_pre", "AA_out"),
                        "route_index": 0,
                    },
                    # bike_b occupies zone_B (x=210, y=10), 200m away in a DIFFERENT zone!
                    "bike_b": {
                        "vclass": "bicycle",
                        "front_xy": (210.0 + 0.1 * idx, 10.0),
                        "speed": 3.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": ":JB_1_0",
                        "lane_pos": 5.0 + 0.1 * idx,
                        "route": ("BB_pre", "BB_out"),
                        "route_index": 0,
                    },
                },
            }
            for idx, spd in enumerate(speeds)
        ]

        conn = _StubTraCIConn(frames, topology.lane_lengths)
        backend = _StubBackend(conn)
        observer = Phase1SideChannelObserver(topology=topology, extraction=extraction)
        proxy = ReadOnlyBackendProxy(backend, observer._on_after_substep)
        observer.begin_episode(
            run_id="p1_2_cross_zone",
            env_id="env_0",
            episode_id="ep_1",
            possible_agents=["av_0"],
            control_mode="rl",
            sim_step_length=0.1,
        )
        proxy.start()
        for _ in frames:
            proxy.step()
        report, _, _ = observer.finalize_episode(
            av_timeout=False,
            main_gridlock=False,
            drain_enabled=False,
            cyclist_drain_censored=False,
            drain_gridlock=False,
        )

        sm = report.smoothness_main.by_scope
        self.assertEqual(sm["global"].sample_count, 3)
        self.assertEqual(sm["near_junction"].sample_count, 3)
        self.assertEqual(sm["potential_interaction_35m"].sample_count, 0)
        self.assertEqual(sm["interaction"].sample_count, 0)

    def test_potential_interaction_35m_separated_from_actual_same_zone_interaction(self) -> None:
        topology = parse_net_topology_from_string(_synthetic_two_zone_xml())
        extraction = extract_conflicts(
            topology,
            av_routes=[("AA_pre", "AA_out"), ("AB_pre", "AB_out")],
            bike_routes=[("BA_pre", "BA_out"), ("BB_pre", "BB_out")],
            tls_phase_buckets=("g/G",),
        )

        # Substeps 0..3 (t=0.1..0.4): both 22m away on g/G (within 35m, outside 15m, no TTC<3s)
        #   -> potential_interaction_35m=True, interaction=False
        # Substeps 4..6 (t=0.5..0.7): both co-occupy zone_A (same zone, route-matched!)
        #   -> potential_interaction_35m=True, interaction=True
        frames = [
            {
                "sim_time": 0.1,
                "tls": {"TL_A": "gG", "TL_B": "gG"},
                "departed_ids": ("av_0", "bike_a"),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, -17.0),
                        "speed": 2.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": "AA_pre_0",
                        "lane_pos": 18.0,
                        "route": ("AA_pre", "AA_out"),
                        "route_index": 0,
                    },
                    "bike_a": {
                        "vclass": "bicycle",
                        "front_xy": (-17.0, 10.0),
                        "speed": 1.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "BA_pre_0",
                        "lane_pos": 18.0,
                        "route": ("BA_pre", "BA_out"),
                        "route_index": 0,
                    },
                },
            },
            {
                "sim_time": 0.2,
                "tls": {"TL_A": "gG", "TL_B": "gG"},
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, -16.8),
                        "speed": 2.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": "AA_pre_0",
                        "lane_pos": 18.2,
                        "route": ("AA_pre", "AA_out"),
                        "route_index": 0,
                    },
                    "bike_a": {
                        "vclass": "bicycle",
                        "front_xy": (-16.9, 10.0),
                        "speed": 1.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "BA_pre_0",
                        "lane_pos": 18.1,
                        "route": ("BA_pre", "BA_out"),
                        "route_index": 0,
                    },
                },
            },
            {
                "sim_time": 0.3,
                "tls": {"TL_A": "gG", "TL_B": "gG"},
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, -16.6),
                        "speed": 1.5,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": "AA_pre_0",
                        "lane_pos": 18.4,
                        "route": ("AA_pre", "AA_out"),
                        "route_index": 0,
                    },
                    "bike_a": {
                        "vclass": "bicycle",
                        "front_xy": (-16.8, 10.0),
                        "speed": 1.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "BA_pre_0",
                        "lane_pos": 18.2,
                        "route": ("BA_pre", "BA_out"),
                        "route_index": 0,
                    },
                },
            },
            {
                "sim_time": 0.4,
                "tls": {"TL_A": "gG", "TL_B": "gG"},
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, -16.4),
                        "speed": 2.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": "AA_pre_0",
                        "lane_pos": 18.6,
                        "route": ("AA_pre", "AA_out"),
                        "route_index": 0,
                    },
                    "bike_a": {
                        "vclass": "bicycle",
                        "front_xy": (-16.7, 10.0),
                        "speed": 1.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": "BA_pre_0",
                        "lane_pos": 18.3,
                        "route": ("BA_pre", "BA_out"),
                        "route_index": 0,
                    },
                },
            },
            # t=0.5..0.7: co-occupying zone_A!
            {
                "sim_time": 0.5,
                "tls": {"TL_A": "gG", "TL_B": "gG"},
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 10.5),
                        "speed": 3.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": ":JA_0_0",
                        "lane_pos": 5.5,
                        "route": ("AA_pre", "AA_out"),
                        "route_index": 0,
                    },
                    "bike_a": {
                        "vclass": "bicycle",
                        "front_xy": (10.2, 10.0),
                        "speed": 1.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": ":JA_1_0",
                        "lane_pos": 5.2,
                        "route": ("BA_pre", "BA_out"),
                        "route_index": 0,
                    },
                },
            },
            {
                "sim_time": 0.6,
                "tls": {"TL_A": "gG", "TL_B": "gG"},
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 10.8),
                        "speed": 2.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": ":JA_0_0",
                        "lane_pos": 5.8,
                        "route": ("AA_pre", "AA_out"),
                        "route_index": 0,
                    },
                    "bike_a": {
                        "vclass": "bicycle",
                        "front_xy": (10.4, 10.0),
                        "speed": 1.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": ":JA_1_0",
                        "lane_pos": 5.4,
                        "route": ("BA_pre", "BA_out"),
                        "route_index": 0,
                    },
                },
            },
            {
                "sim_time": 0.7,
                "tls": {"TL_A": "gG", "TL_B": "gG"},
                "departed_ids": (),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (10.0, 11.0),
                        "speed": 2.5,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": ":JA_0_0",
                        "lane_pos": 6.0,
                        "route": ("AA_pre", "AA_out"),
                        "route_index": 0,
                    },
                    "bike_a": {
                        "vclass": "bicycle",
                        "front_xy": (10.6, 10.0),
                        "speed": 1.0,
                        "angle_deg": 90.0,
                        "length": 1.8,
                        "width": 0.6,
                        "lane_id": ":JA_1_0",
                        "lane_pos": 5.6,
                        "route": ("BA_pre", "BA_out"),
                        "route_index": 0,
                    },
                },
            },
        ]

        conn = _StubTraCIConn(frames, topology.lane_lengths)
        backend = _StubBackend(conn)
        observer = Phase1SideChannelObserver(topology=topology, extraction=extraction)
        proxy = ReadOnlyBackendProxy(backend, observer._on_after_substep)
        observer.begin_episode(
            run_id="p1_2_split",
            env_id="env_0",
            episode_id="ep_1",
            possible_agents=["av_0"],
            control_mode="rl",
            sim_step_length=0.1,
        )
        proxy.start()
        for _ in frames:
            proxy.step()
        report, _, _ = observer.finalize_episode(
            av_timeout=False,
            main_gridlock=False,
            drain_enabled=False,
            cyclist_drain_censored=False,
            drain_gridlock=False,
        )

        sm = report.smoothness_main.by_scope
        self.assertEqual(sm["global"].sample_count, 5)
        self.assertEqual(sm["potential_interaction_35m"].sample_count, 5)
        self.assertEqual(sm["interaction"].sample_count, 3)
        self.assertEqual(sm["near_junction"].sample_count, 3)

        # Verify per-substep flags directly: approaching substeps have pot35=True, inter=False
        self.assertEqual(len(observer._speed_samples), 7)
        for idx in range(4):
            self.assertTrue(observer._speed_samples[idx].in_potential_interaction_35m)
            self.assertFalse(observer._speed_samples[idx].in_interaction)
        for idx in range(4, 7):
            self.assertTrue(observer._speed_samples[idx].in_potential_interaction_35m)
            self.assertTrue(observer._speed_samples[idx].in_interaction)


class TestP1RouteTopologyTLSCrossings(unittest.TestCase):
    """Codex Round 2 P1-3: route-topology TLS stop-line crossings without misses/doubles."""

    def test_normal_to_int_020m_int_to_int_010m_skip_and_multihop_via_chain(self) -> None:
        topology = parse_net_topology_from_string(_synthetic_short_connectors_tls_xml())
        route = ("E0", "E1", "E_short", "E2", "E3", "E4")
        extraction = extract_conflicts(topology, av_routes=[route], bike_routes=[])

        tls_frame = {"TL1": "r", "TL2": "g", "TL3": "R", "TL4": "G"}

        def _f(t: float, lane_id: str, lane_pos: float, ridx: int, y: float) -> dict[str, Any]:
            return {
                "sim_time": t,
                "tls": tls_frame,
                "departed_ids": ("av_0",) if t == 0.1 else (),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (0.0, y),
                        "speed": 6.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": lane_id,
                        "lane_pos": lane_pos,
                        "route": route,
                        "route_index": ridx,
                    }
                },
            }

        frames = [
            # (a) normal -> internal on TL1="r", staying 3 substeps inside :T1_0_0 -> counted ONCE!
            _f(0.1, "E0_0", 19.0, 0, 19.0),
            _f(0.2, ":T1_0_0", 0.5, 0, 20.5),
            _f(0.3, ":T1_0_0", 2.0, 0, 22.0),
            _f(0.4, ":T1_0_0", 3.5, 0, 23.5),
            _f(0.5, "E1_0", 5.0, 1, 29.0),
            # (b) internal (:U1_0_0) -> internal (:T2_0_0) skipping 0.20m E_short on TL2="g" -> CAUGHT ONCE!
            _f(0.6, ":U1_0_0", 4.5, 1, 38.5),
            _f(0.7, ":T2_0_0", 1.5, 2, 40.7),
            _f(0.8, "E2_0", 14.0, 3, 57.2),
            # (c) normal (E2_0) -> normal (E3_0) skipping 0.10m :T3_0_0 on TL3="R" -> CAUGHT ONCE!
            _f(0.9, "E3_0", 14.0, 4, 72.3),
            # (d) multi-hop via chain (:T4_0_0 -> :T4_c0_0 -> E4_0) on TL4="G" -> CAUGHT ONCE!
            _f(1.0, ":T4_0_0", 1.5, 4, 74.8),
            _f(1.1, ":T4_c0_0", 1.5, 4, 77.8),
            _f(1.2, "E4_0", 5.0, 5, 84.3),
        ]

        conn = _StubTraCIConn(frames, topology.lane_lengths)
        backend = _StubBackend(conn)
        observer = Phase1SideChannelObserver(topology=topology, extraction=extraction)
        proxy = ReadOnlyBackendProxy(backend, observer._on_after_substep)
        observer.begin_episode(
            run_id="p1_3_tls",
            env_id="env_0",
            episode_id="ep_1",
            possible_agents=["av_0"],
            control_mode="rl",
            sim_step_length=0.1,
        )
        proxy.start()
        for _ in frames:
            proxy.step()
        report, _, _ = observer.finalize_episode(
            av_timeout=False,
            main_gridlock=False,
            drain_enabled=False,
            cyclist_drain_censored=False,
            drain_gridlock=False,
        )

        comp = report.completeness_main
        self.assertEqual(comp.red_light_opportunities, 4)
        self.assertEqual(comp.red_light_crossings, 2)
        self.assertAlmostEqual(
            float(comp.rates()["red_light_crossing_rate"].rate),  # type: ignore[arg-type]
            0.5,
            places=9,
        )

        tls_main = observer.last_tls_stop_line_crossings["main"]
        self.assertEqual(
            tls_main["by_transition_kind"],
            {
                "internal_to_internal": 1,
                "normal_to_internal": 2,
                "normal_to_normal_skip": 1,
            },
        )
        self.assertEqual(tls_main["by_signal_char"], {"G": 1, "R": 1, "g": 1, "r": 1})
        red_failures = [f for f in report.failure_samples if f.event_type == "red_light_crossing"]
        self.assertEqual(len(red_failures), 2)
        self.assertEqual([f.payload["tl_id"] for f in red_failures], ["TL1", "TL3"])
        self.assertEqual(
            [f.payload["transition_kind"] for f in red_failures],
            ["normal_to_internal", "normal_to_normal_skip"],
        )


class TestP2ActuatorFeasibilityAndCompliance(unittest.TestCase):
    """Codex Round 2 P2: real actuator kinematic feasibility, tracking, and red-light caps."""

    def _av_frame(
        self,
        t: float,
        speed: float,
        *,
        lane_id: str = "A_pre_0",
        lane_pos: float = 10.0,
        tls_state: str = "gGG",
    ) -> dict[str, Any]:
        return {
            "sim_time": t,
            "tls": {"TL_J": tls_state},
            "departed_ids": ("av_0",) if t == 0.1 else (),
            "arrived_ids": (),
            "vehicles": {
                "av_0": {
                    "vclass": "passenger",
                    "front_xy": (10.0, -5.0 + lane_pos),
                    "speed": speed,
                    "angle_deg": 0.0,
                    "length": 4.0,
                    "width": 1.8,
                    "lane_id": lane_id,
                    "lane_pos": lane_pos,
                    "route": ("A_pre", "A_out"),
                    "route_index": 0,
                }
            },
        }

    def test_feasible_commands_report_zero_over_n_not_zero_over_zero(self) -> None:
        topology = parse_net_topology_from_string(_synthetic_crossing_and_merging_xml())
        extraction = extract_conflicts(
            topology, av_routes=[("A_pre", "A_out")], bike_routes=[("B_pre", "B_out")]
        )
        frames = [
            self._av_frame(0.1, 5.0, lane_pos=5.0),
            self._av_frame(0.2, 4.8, lane_pos=5.5),
            self._av_frame(0.3, 5.0, lane_pos=6.0),
            self._av_frame(0.4, 5.2, lane_pos=6.5),
            self._av_frame(0.5, 5.2, lane_pos=7.0),  # drain substep after setSpeed(-1.0)
        ]
        conn = _StubTraCIConn(
            frames,
            topology.lane_lengths,
            decel_by_veh={"av_0": 4.5},
            accel_by_veh={"av_0": 2.5},
        )
        backend = _StubBackend(conn)
        observer = Phase1SideChannelObserver(topology=topology, extraction=extraction)
        proxy = ReadOnlyBackendProxy(
            backend, observer._on_after_substep, on_set_speed=observer._on_set_speed
        )
        observer.begin_episode(
            run_id="p2_feasible",
            env_id="env_0",
            episode_id="ep_1",
            possible_agents=["av_0"],
            control_mode="rl",
            sim_step_length=0.1,
        )
        wrapped_conn = proxy.start()
        proxy.step()  # t=0.1 (v_prev=5.0)
        for cmd_v in (4.8, 5.0, 5.2):
            wrapped_conn.vehicle.setSpeed("av_0", cmd_v)
            proxy.step()
        observer.enter_drain_phase()
        wrapped_conn.vehicle.setSpeed("av_0", -1.0)  # SUMO native release, NOT an infeasible cmd!
        proxy.step()

        report, _, _ = observer.finalize_episode(
            av_timeout=False,
            main_gridlock=False,
            drain_enabled=True,
            cyclist_drain_censored=False,
            drain_gridlock=False,
        )

        comp = report.completeness_main
        self.assertEqual(comp.commands_total, 3)
        self.assertEqual(comp.infeasible_commands, 0)
        self.assertEqual(comp.rates()["infeasible_command_rate"].rate, 0.0)
        self.assertEqual(comp.send_attempts, 3)
        self.assertEqual(comp.send_failures, 0)
        self.assertEqual(conn.set_speed_calls, [("av_0", 4.8), ("av_0", 5.0), ("av_0", 5.2), ("av_0", -1.0)])

        act = observer.last_actuator_compliance["main"]
        self.assertEqual(act["evaluated_commands"], 3)
        self.assertEqual(act["infeasible_commands"], 0)
        self.assertEqual(act["actual_speed_exceeds_command_count"], 0)
        self.assertEqual(observer.last_actuator_compliance["drain"]["evaluated_commands"], 0)

    def test_kinematically_infeasible_decel_accel_tracking_and_send_failure_separated(self) -> None:
        topology = parse_net_topology_from_string(_synthetic_crossing_and_merging_xml())
        extraction = extract_conflicts(
            topology, av_routes=[("A_pre", "A_out")], bike_routes=[("B_pre", "B_out")]
        )
        frames = [
            self._av_frame(0.1, 5.00, lane_pos=5.0),  # initial
            self._av_frame(0.2, 4.55, lane_pos=5.5),  # cmd=3.50 (decel exc=1.05), SUMO clamps v=4.55
            self._av_frame(0.3, 4.80, lane_pos=6.0),  # cmd=5.30 (accel exc=0.50), SUMO clamps v=4.80
            self._av_frame(0.4, 4.72, lane_pos=6.5),  # cmd=4.60 (feasible!), v_act=4.72 > 4.60+0.01
            self._av_frame(0.5, 4.72, lane_pos=7.0),  # cmd=4.50 raises send failure!
        ]
        conn = _StubTraCIConn(
            frames,
            topology.lane_lengths,
            decel_by_veh={"av_0": 4.5},
            accel_by_veh={"av_0": 2.5},
            fail_set_speed={(3, "av_0"): RuntimeError("traci write err")},
        )
        backend = _StubBackend(conn)
        observer = Phase1SideChannelObserver(topology=topology, extraction=extraction)
        proxy = ReadOnlyBackendProxy(
            backend, observer._on_after_substep, on_set_speed=observer._on_set_speed
        )
        observer.begin_episode(
            run_id="p2_infeasible",
            env_id="env_0",
            episode_id="ep_1",
            possible_agents=["av_0"],
            control_mode="rl",
            sim_step_length=0.1,
        )
        wrapped_conn = proxy.start()
        proxy.step()  # idx=0, t=0.1

        wrapped_conn.vehicle.setSpeed("av_0", 3.50)
        proxy.step()  # idx=1, t=0.2

        wrapped_conn.vehicle.setSpeed("av_0", 5.30)
        proxy.step()  # idx=2, t=0.3

        wrapped_conn.vehicle.setSpeed("av_0", 4.60)
        proxy.step()  # idx=3, t=0.4

        with self.assertRaises(RuntimeError):
            wrapped_conn.vehicle.setSpeed("av_0", 4.50)
        proxy.step()  # idx=4, t=0.5

        report, _, _ = observer.finalize_episode(
            av_timeout=False,
            main_gridlock=False,
            drain_enabled=False,
            cyclist_drain_censored=False,
            drain_gridlock=False,
            speed_cmd_failures=1,
        )

        comp = report.completeness_main
        self.assertEqual(comp.send_attempts, 4)
        self.assertEqual(comp.send_failures, 1)
        self.assertAlmostEqual(float(comp.rates()["send_failure_rate"].rate), 0.25, places=9)  # type: ignore[arg-type]
        self.assertEqual(comp.commands_total, 3)
        self.assertEqual(comp.infeasible_commands, 2)
        self.assertAlmostEqual(
            float(comp.rates()["infeasible_command_rate"].rate),  # type: ignore[arg-type]
            2.0 / 3.0,
            places=9,
        )

        act = observer.last_actuator_compliance["main"]
        self.assertEqual(act["command_kinematically_infeasible_count"], 2)
        self.assertEqual(act["command_decel_infeasible_count"], 1)
        self.assertAlmostEqual(act["max_decel_excess_mps"], 1.05, places=6)
        self.assertEqual(act["command_accel_infeasible_count"], 1)
        self.assertAlmostEqual(act["max_accel_excess_mps"], 0.50, places=6)
        self.assertEqual(act["actual_speed_tracked_commands"], 3)
        self.assertEqual(act["actual_speed_exceeds_command_count"], 2)  # steps 1 & 3
        self.assertAlmostEqual(act["max_actual_over_cmd_mps"], 1.05, places=6)

        infeas_failures = [f for f in report.failure_samples if f.event_type == "infeasible_command"]
        self.assertEqual(len(infeas_failures), 2)
        self.assertAlmostEqual(infeas_failures[0].payload["decel_excess_mps"], 1.05, places=6)
        self.assertAlmostEqual(infeas_failures[1].payload["accel_excess_mps"], 0.50, places=6)

    def test_red_light_cap_infeasible_and_exceedance_tracked_explicitly(self) -> None:
        topology = parse_net_topology_from_string(_synthetic_crossing_and_merging_xml())
        extraction = extract_conflicts(
            topology, av_routes=[("A_pre", "A_out")], bike_routes=[("B_pre", "B_out")]
        )
        # A_pre_0 length=20.0; lane_pos=17.5 -> dist_to_stop_line=2.5m.
        # On red (smooth_red_light=False -> red_decel=3.0, stop_margin=1.5):
        # safe_stop_v = sqrt(2 * 3.0 * (2.5 - 1.5)) = sqrt(6.0) ~= 2.44949 m/s.
        # v_prev = 6.0 -> v_min_reachable = 6.0 - 4.5*0.1 = 5.55 m/s > safe_stop_v!
        frames = [
            self._av_frame(0.1, 6.0, lane_pos=17.5, tls_state="rrr"),
            self._av_frame(0.2, 5.6, lane_pos=18.1, tls_state="rrr"),
        ]
        conn = _StubTraCIConn(
            frames,
            topology.lane_lengths,
            decel_by_veh={"av_0": 4.5},
            accel_by_veh={"av_0": 2.5},
        )
        backend = _StubBackend(conn)
        observer = Phase1SideChannelObserver(topology=topology, extraction=extraction)
        proxy = ReadOnlyBackendProxy(
            backend, observer._on_after_substep, on_set_speed=observer._on_set_speed
        )
        observer.begin_episode(
            run_id="p2_red_cap",
            env_id="env_0",
            episode_id="ep_1",
            possible_agents=["av_0"],
            control_mode="rl",
            sim_step_length=0.1,
            enforce_red_light_stop=True,
            smooth_red_light=False,
        )
        wrapped_conn = proxy.start()
        proxy.step()  # t=0.1
        wrapped_conn.vehicle.setSpeed("av_0", 5.6)
        proxy.step()  # t=0.2

        report, _, _ = observer.finalize_episode(
            av_timeout=False,
            main_gridlock=False,
            drain_enabled=False,
            cyclist_drain_censored=False,
            drain_gridlock=False,
        )
        act = observer.last_actuator_compliance["main"]
        self.assertEqual(act["evaluated_commands"], 1)
        self.assertEqual(act["infeasible_commands"], 1)
        self.assertEqual(act["command_kinematically_infeasible_count"], 0)
        self.assertEqual(act["red_light_cap_active_commands"], 1)
        self.assertEqual(act["red_light_cap_infeasible_count"], 1)
        self.assertEqual(act["command_exceeds_red_light_cap_count"], 1)
        self.assertEqual(act["actual_speed_exceeds_red_light_cap_count"], 1)
        self.assertAlmostEqual(
            act["max_actual_over_red_light_cap_mps"],
            5.6 - math.sqrt(6.0),
            places=5,
        )
        self.assertEqual(report.completeness_main.infeasible_commands, 1)
        self.assertEqual(report.completeness_main.commands_total, 1)


@unittest.skipIf(
    os.environ.get("MARL_FAST_UNIT_ONLY") == "1",
    "Skipping live-SUMO side-channel audit smoke test when MARL_FAST_UNIT_ONLY=1.",
)
class TestLiveSumoSideChannelAuditSmoke(unittest.TestCase):
    def test_south_idm_live_sumo_parity_and_real_snapshots(self) -> None:
        import importlib.util
        from marl_decision.utils.config import load_config

        cfg_path = REPO_ROOT / "configs" / "env" / "south_9a.yaml"
        env_cfg = load_config(cfg_path)
        backend = "libsumo" if importlib.util.find_spec("libsumo") is not None else None
        payload = run_phase1_audit(
            env_config=env_cfg,
            env_config_path=cfg_path,
            seeds=[2000],
            policy_name="idm",
            backend=backend,
            max_steps=40,
            drain_cyclists=False,
            verify_parity=True,
            verbose=False,
        )
        self.assertTrue(payload["parity_verification"]["verified"])
        self.assertEqual(len(payload["static_conflicts"]["extraction"]["conflicts"]), 3)
        cyc_by_role = payload["snapshot_integrity"]["overall"]["by_role"].get("cyclist")
        if cyc_by_role and cyc_by_role["total_samples"] > 0:
            self.assertTrue(
                payload["snapshot_integrity"]["overall"]["cyclist_snapshots_all_real_non_placeholder"]
            )


if __name__ == "__main__":
    unittest.main()
