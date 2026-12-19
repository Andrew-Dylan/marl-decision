"""Unit tests for Phase 2 M1 observation versioning, RoW extension, and relevance ordering."""

from __future__ import annotations

import copy
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.networks import EntityAttnEncoder
from marl_decision.algos.ppo import CheckpointPolicy, MAPPOTrainer
from marl_decision.algos.shield import PreSamplingShield
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import (
    CYC_ROW_FEATURE_DIM,
    EGO_ROW_FEATURE_DIM,
    ObservationBuilder,
    ObservationConfig,
    SimSnapshot,
    SnapshotStaticCache,
    VehicleState,
    collect_snapshot,
)
from marl_decision.envs.row_features import (
    CYC_ROW_DIM,
    EGO_ROW_DIM,
    TLS_STATE_CATEGORIES,
    RowContext,
    ego_row_features,
)
from marl_decision.envs.vec_env import SubprocAVCyclistVecEnv
from marl_decision.utils.config import load_config
from tests.test_utils import sumo_integration

REPO_ROOT = Path(__file__).resolve().parents[1]
SOUTH_NET = REPO_ROOT / "maps" / "utbm_south.net.xml"
GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "obs_legacy_golden.npz"
SMOOTH9_CKPT = REPO_ROOT / "outputs" / "runs" / "south_av_cyc10_smooth9" / "ours_s0" / "best_model.pt"

CFG_LEGACY = REPO_ROOT / "configs" / "env" / "south_9a.yaml"
CFG_M1_ROW = REPO_ROOT / "configs" / "env" / "south_9a_m1_row.yaml"
CFG_M1_REL = REPO_ROOT / "configs" / "env" / "south_9a_m1_rel.yaml"
CFG_M1_ROW_REL = REPO_ROOT / "configs" / "env" / "south_9a_m1_row_rel.yaml"

# Real UTBM South AV/bike crossing pair at node 401529235 (from RouteGenerator / conflicts.py).
AV_ROUTE_401529235 = (
    "-30765041#2",
    "-30765041#1",
    "-30765041#0",
    "29278782",
    "711422949#0",
    "711422949#1",
    "711422949#2",
)
BIKE_ROUTE_401529235 = (
    "-1076769603#0",
    "30746961#6",
    "30746961#7",
    "30746961#8",
    "30746961#9",
    "30746961#10",
    "30746961#11",
)
BIKE_ROUTE_ALT = (
    "30746961#5",
    "30746961#6",
    "30746961#7",
    "30746961#8",
)


def _load_golden_cases() -> tuple[list[dict], dict[str, np.ndarray]]:
    data = np.load(GOLDEN_PATH, allow_pickle=False)
    cases = json.loads(str(data["cases_json"].item()))
    expected = {c["name"]: data[f"obs__{c['name']}"] for c in cases}
    return cases, expected


def _build_snapshot_from_case(case: dict) -> SimSnapshot:
    vehicles: dict[str, VehicleState] = {}
    for kw in case["vehicles"]:
        kw_copy = dict(kw)
        if "next_turn_intent" in kw_copy:
            kw_copy["next_turn_intent"] = tuple(kw_copy["next_turn_intent"])
        vs = VehicleState(**kw_copy)
        vehicles[vs.veh_id] = vs
    return SimSnapshot(sim_time=float(case["sim_time"]), vehicles=vehicles)


def _build_real_conflict_snapshot(
    *,
    num_irrelevant: int = 0,
    include_relevant: bool = True,
    relevant_x: float = 1060.10,
    relevant_y: float = 5049.02,
    relevant_route: tuple[str, ...] = (),
    relevant_route_index: int = 0,
    tls_link_states: dict[str, str] | None = None,
    add_occluder_before_relevant: bool = False,
) -> SimSnapshot:
    """Build a snapshot around node 401529235 with optional nearer irrelevant cyclists."""
    vehicles: dict[str, VehicleState] = {
        "av_0": VehicleState(
            veh_id="av_0",
            x=1060.35,
            y=5035.10,
            speed=6.0,
            angle_deg=351.5,
            accel=0.2,
            is_av=True,
            vclass="passenger",
            road_id="29278782",
            lane_id="29278782_0",
            lane_index=0,
            num_lanes=1,
            lane_pos=0.10,
            lane_length=0.20,
            dist_to_junction=12.4,
            is_in_junction=False,
            tls_dist=12.4,
            tls_state="G",
            tls_is_green_or_none=True,
            remaining_distance=75.0,
            next_turn_intent=(0.0, 1.0, 0.0),
            route=AV_ROUTE_401529235,
            route_index=3,
        ),
        "hdv_0": VehicleState(
            veh_id="hdv_0",
            x=1064.0,
            y=5026.0,
            speed=5.0,
            angle_deg=350.0,
            accel=-0.1,
            is_av=False,
            vclass="passenger",
            road_id="-30765041#0",
            lane_id="-30765041#0_0",
            lane_pos=0.1,
            lane_length=0.2,
        ),
    }
    if include_relevant:
        vehicles["cyc_rel"] = VehicleState(
            veh_id="cyc_rel",
            x=relevant_x,
            y=relevant_y,
            speed=4.0,
            angle_deg=273.0,
            accel=0.0,
            vclass="bicycle",
            road_id="30746961#6",
            lane_id="30746961#6_0",
            lane_pos=0.05,
            lane_length=0.20,
            length=1.6,
            width=0.65,
            route=relevant_route,
            route_index=relevant_route_index,
        )
    if add_occluder_before_relevant:
        # Place a wide box vehicle directly on the line segment between av_0 and cyc_rel.
        vehicles["occluder_truck"] = VehicleState(
            veh_id="occluder_truck",
            x=0.5 * (1060.35 + relevant_x),
            y=0.5 * (5035.10 + relevant_y),
            speed=0.0,
            angle_deg=90.0,
            is_av=False,
            vclass="passenger",
            length=8.0,
            width=3.5,
        )
    for i in range(num_irrelevant):
        # Downstream non-conflicting lane (711422949#2_0) closer to av_0 than cyc_rel (~13.9 m).
        dist = 3.0 + i * 1.5
        vehicles[f"cyc_irr_{i}"] = VehicleState(
            veh_id=f"cyc_irr_{i}",
            x=1060.35 - 0.15 * dist,
            y=5035.10 + dist,
            speed=3.5,
            angle_deg=349.3,
            accel=0.1,
            vclass="bicycle",
            road_id="711422949#2",
            lane_id="711422949#2_0",
            lane_pos=20.0 + i * 2.0,
            lane_length=57.75,
            length=1.6,
            width=0.65,
        )
    tls_map = {"401529235": "rrrGGGG"} if tls_link_states is None else dict(tls_link_states)
    return SimSnapshot(
        sim_time=4.0,
        vehicles=vehicles,
        tls_states={"401529235": (4.0 / 7.0, 0.5)},
        tls_link_states=tls_map,
    )


class _FakeConn:
    """Minimal TraCI-like double recording all API calls made by collect_snapshot."""

    def __init__(
        self,
        *,
        vehicles: dict[str, dict],
        tls_ryg: dict[str, str | Exception],
        tls_next_switch: dict[str, float | Exception],
        lane_lengths: dict[str, float],
        sim_time: float = 3.0,
    ) -> None:
        self.calls: list[tuple[str, str, tuple]] = []
        self._vehicles = vehicles
        self._tls_ryg = tls_ryg
        self._tls_next_switch = tls_next_switch
        self._lane_lengths = lane_lengths
        self._sim_time = sim_time
        self.simulation = SimpleNamespace(
            getTime=lambda: self._record("simulation", "getTime", (), self._sim_time),
            getDepartedIDList=lambda: self._record("simulation", "getDepartedIDList", (), ()),
            getArrivedIDList=lambda: self._record("simulation", "getArrivedIDList", (), ()),
            getCollisions=lambda: self._record("simulation", "getCollisions", (), ()),
        )
        self.vehicle = SimpleNamespace(
            getIDList=lambda: self._record("vehicle", "getIDList", (), tuple(self._vehicles.keys())),
            getPosition=lambda vid: self._record("vehicle", "getPosition", (vid,), self._vehicles[vid]["pos"]),
            getSpeed=lambda vid: self._record("vehicle", "getSpeed", (vid,), self._vehicles[vid]["speed"]),
            getAngle=lambda vid: self._record("vehicle", "getAngle", (vid,), self._vehicles[vid]["angle"]),
            getAcceleration=lambda vid: self._record("vehicle", "getAcceleration", (vid,), self._vehicles[vid]["accel"]),
            getVehicleClass=lambda vid: self._record("vehicle", "getVehicleClass", (vid,), self._vehicles[vid]["vclass"]),
            getRoadID=lambda vid: self._record("vehicle", "getRoadID", (vid,), self._vehicles[vid]["road_id"]),
            getLaneID=lambda vid: self._record("vehicle", "getLaneID", (vid,), self._vehicles[vid]["lane_id"]),
            getLaneIndex=lambda vid: self._record("vehicle", "getLaneIndex", (vid,), self._vehicles[vid]["lane_index"]),
            getLanePosition=lambda vid: self._record("vehicle", "getLanePosition", (vid,), self._vehicles[vid]["lane_pos"]),
            getDistance=lambda vid: self._record("vehicle", "getDistance", (vid,), self._vehicles[vid]["distance"]),
            getLength=lambda vid: self._record("vehicle", "getLength", (vid,), self._vehicles[vid]["length"]),
            getWidth=lambda vid: self._record("vehicle", "getWidth", (vid,), self._vehicles[vid]["width"]),
            getMaxSpeed=lambda vid: self._record("vehicle", "getMaxSpeed", (vid,), self._vehicles[vid]["max_speed"]),
            getAllowedSpeed=lambda vid: self._record("vehicle", "getAllowedSpeed", (vid,), self._vehicles[vid]["allowed_speed"]),
            getRouteIndex=lambda vid: self._record("vehicle", "getRouteIndex", (vid,), self._vehicles[vid]["route_index"]),
            getRoute=lambda vid: self._record("vehicle", "getRoute", (vid,), self._vehicles[vid]["route"]),
            getLeader=lambda vid, rng: self._record("vehicle", "getLeader", (vid, rng), None),
            getNextTLS=lambda vid: self._record("vehicle", "getNextTLS", (vid,), ()),
            getNextLinks=lambda vid: self._record("vehicle", "getNextLinks", (vid,), ()),
        )
        self.lane = SimpleNamespace(
            getLength=lambda lid: self._record("lane", "getLength", (lid,), self._lane_lengths[lid]),
        )
        self.edge = SimpleNamespace(
            getLaneNumber=lambda eid: self._record("edge", "getLaneNumber", (eid,), 1),
        )
        self.trafficlight = SimpleNamespace(
            getIDList=lambda: self._record("trafficlight", "getIDList", (), tuple(self._tls_ryg.keys())),
            getRedYellowGreenState=lambda tid: self._call_or_raise("trafficlight", "getRedYellowGreenState", (tid,), self._tls_ryg[tid]),
            getNextSwitch=lambda tid: self._call_or_raise("trafficlight", "getNextSwitch", (tid,), self._tls_next_switch[tid]),
        )

    def _record(self, api: str, method: str, args: tuple, ret):
        self.calls.append((api, method, args))
        return ret

    def _call_or_raise(self, api: str, method: str, args: tuple, val):
        self.calls.append((api, method, args))
        if isinstance(val, Exception):
            raise val
        return val


class TestObsM1(unittest.TestCase):
    row_ctx: RowContext

    @classmethod
    def setUpClass(cls) -> None:
        cls.row_ctx = RowContext.from_net_file(SOUTH_NET)

    def _make_builder(self, cfg_path: Path, *, with_row_ctx: bool = True, **obs_overrides) -> ObservationBuilder:
        cfg = load_config(cfg_path)
        obs_dict = dict(cfg["observation"])
        obs_dict.update(obs_overrides)
        obs_cfg = ObservationConfig.from_dict(obs_dict, max_speed=float(cfg["action"]["max_speed"]))
        ctx = self.row_ctx if (with_row_ctx and (obs_cfg.row_features or obs_cfg.cyclist_slot_order == "relevance")) else None
        return ObservationBuilder(obs_cfg, row_context=ctx)

    def test_constants_match_row_features(self) -> None:
        self.assertEqual(EGO_ROW_FEATURE_DIM, EGO_ROW_DIM)
        self.assertEqual(CYC_ROW_FEATURE_DIM, CYC_ROW_DIM)

    def test_legacy_golden_byte_identity(self) -> None:
        self.assertTrue(GOLDEN_PATH.exists(), f"Missing golden fixture: {GOLDEN_PATH}")
        cases, expected = _load_golden_cases()
        builder = self._make_builder(CFG_LEGACY)
        env = AVCyclistParallelEnv(load_config(CFG_LEGACY))
        self.assertEqual(builder.obs_version, "legacy")
        self.assertEqual(env.obs_version, "legacy")
        self.assertIsNone(env._row_context)
        self.assertEqual(builder.obs_dim, 110)

        for case in cases:
            snap = _build_snapshot_from_case(case)
            obs_b = builder.build_obs(snap, case["agent_id"])
            obs_e = env.obs_builder.build_obs(snap, case["agent_id"])
            exp = expected[case["name"]]
            self.assertEqual(obs_b.dtype, np.float32)
            self.assertEqual(obs_b.shape, (110,))
            self.assertEqual(obs_b.tobytes(), exp.tobytes(), f"Mismatch in {case['name']}")
            self.assertEqual(obs_e.tobytes(), exp.tobytes(), f"Env mismatch in {case['name']}")

    def test_dims_obs_version_and_validation(self) -> None:
        specs = [
            (CFG_LEGACY, "legacy", 11, 9, 9, 110),
            (CFG_M1_ROW, "m1_row", 26, 18, 18, 224),
            (CFG_M1_REL, "m1_rel", 11, 9, 9, 110),
            (CFG_M1_ROW_REL, "m1_row_rel", 26, 18, 18, 224),
        ]
        state_dims = set()
        for cfg_path, ver, edim, cdim, vdim, odim in specs:
            b = self._make_builder(cfg_path)
            self.assertEqual(b.obs_version, ver)
            self.assertEqual(b.ego_dim, edim)
            self.assertEqual(b.cyclist_slot_dim, cdim)
            self.assertEqual(b.vehicle_slot_dim, vdim)
            self.assertEqual(b.obs_dim, odim)
            state_dims.add(b.state_dim)
        self.assertEqual(len(state_dims), 1)

        with self.assertRaises(ValueError):
            ObservationConfig(cyclist_slot_order="bogus")
        with self.assertRaises(ValueError):
            ObservationConfig.from_dict({"cyclist_slot_order": "ttc"})

        # Missing row_context raises clearly when either switch is enabled.
        snap = _build_real_conflict_snapshot()
        for cfg_path in (CFG_M1_ROW, CFG_M1_REL, CFG_M1_ROW_REL):
            b_no_ctx = self._make_builder(cfg_path, with_row_ctx=False)
            with self.assertRaises(ValueError):
                b_no_ctx.build_obs(snap, "av_0")

    def test_in_place_extension_encoder_and_state_unchanged(self) -> None:
        cases, _ = _load_golden_cases()
        b_legacy = self._make_builder(CFG_LEGACY)
        b_row = self._make_builder(CFG_M1_ROW)
        b_rel = self._make_builder(CFG_M1_REL)
        b_row_rel = self._make_builder(CFG_M1_ROW_REL)

        snaps = [(_build_snapshot_from_case(c), c["agent_id"]) for c in cases]
        snaps.append((_build_real_conflict_snapshot(num_irrelevant=3), "av_0"))

        for snap, aid in snaps:
            o_leg = b_legacy.build_obs(snap, aid)
            o_row = b_row.build_obs(snap, aid)
            self.assertEqual(o_leg[:11].tobytes(), o_row[:11].tobytes())
            for k in range(b_legacy.config.max_cyclists):
                lb = 11 + k * 9
                rb = b_row.ego_dim + k * b_row.cyclist_slot_dim
                self.assertEqual(o_leg[lb : lb + 9].tobytes(), o_row[rb : rb + 9].tobytes())
            for m in range(b_legacy.config.max_vehicles):
                lb = 11 + 6 * 9 + m * 9
                rb = b_row.ego_dim + 6 * b_row.cyclist_slot_dim + m * b_row.vehicle_slot_dim
                self.assertEqual(o_leg[lb : lb + 9].tobytes(), o_row[rb : rb + 9].tobytes())
                self.assertTrue(np.all(o_row[rb + 9 : rb + b_row.vehicle_slot_dim] == 0.0))

            s_leg = b_legacy.build_state(snap, (1058.0, 5049.0))
            for other in (b_row, b_rel, b_row_rel):
                self.assertEqual(s_leg.tobytes(), other.build_state(snap, (1058.0, 5049.0)).tobytes())

        # EntityAttnEncoder parses both legacy (110) and M1 row (224) unchanged.
        sample_snap, aid = snaps[-1]
        for b in (b_legacy, b_row):
            enc = EntityAttnEncoder(
                b.obs_dim,
                ego_dim=b.ego_dim,
                max_cyclists=b.config.max_cyclists,
                max_vehicles=b.config.max_vehicles,
            )
            x = torch.from_numpy(b.build_obs(sample_snap, aid)).unsqueeze(0)
            y = enc(x)
            self.assertEqual(y.shape, (1, enc.out_dim))
            self.assertTrue(bool(torch.isfinite(y).all().item()))

    def test_shield_masks_identical_legacy_vs_m1_row(self) -> None:
        cases, _ = _load_golden_cases()
        b_legacy = self._make_builder(CFG_LEGACY)
        builders = [self._make_builder(c) for c in (CFG_M1_ROW, CFG_M1_REL, CFG_M1_ROW_REL)]

        algo_cfgs = [
            AlgoConfig(use_shield=True),
            AlgoConfig.from_dict(load_config(REPO_ROOT / "configs/algo/ours_south_nolag.yaml")),
        ]
        snaps = [(_build_snapshot_from_case(c), c["agent_id"]) for c in cases]
        snaps.append((_build_real_conflict_snapshot(num_irrelevant=3), "av_0"))
        env_mask = np.ones(9, dtype=bool)

        for algo_cfg in algo_cfgs:
            algo_cfg = copy.deepcopy(algo_cfg)
            algo_cfg.use_shield = True
            sh_leg = PreSamplingShield(
                algo_cfg,
                obs_dim=b_legacy.obs_dim,
                num_actions=9,
                ego_dim=b_legacy.ego_dim,
                max_cyclists=b_legacy.config.max_cyclists,
                max_vehicles=b_legacy.config.max_vehicles,
            )
            sh_row = PreSamplingShield(
                algo_cfg,
                obs_dim=b_legacy.shield_obs_dim,
                num_actions=9,
                ego_dim=b_legacy.shield_ego_dim,
                max_cyclists=b_legacy.shield_max_cyclists,
                max_vehicles=b_legacy.config.max_vehicles,
            )
            for snap, aid in snaps:
                sh_leg.reset_hysteresis()
                sh_row.reset_hysteresis()
                m_leg = sh_leg.evaluate_masks(b_legacy.build_obs(snap, aid), env_mask, agent_ids=[aid])
                for builder in builders:
                    sh_row.reset_hysteresis()
                    row = builder.build_shield_obs(snap, aid)
                    np.testing.assert_array_equal(row, b_legacy.build_obs(snap, aid))
                    m_row = sh_row.evaluate_masks(row, env_mask, agent_ids=[aid])
                    for a, b in zip(m_leg, m_row):
                        self.assertEqual(a.tobytes(), b.tobytes())

    def test_relevance_ordering_and_fallback_to_nearest(self) -> None:
        b_legacy = self._make_builder(CFG_LEGACY)
        b_row = self._make_builder(CFG_M1_ROW)
        b_rel = self._make_builder(CFG_M1_REL)
        b_row_rel = self._make_builder(CFG_M1_ROW_REL)

        # 6 irrelevant cyclists closer than cyc_rel (~13.9 m): nearest drops cyc_rel; relevance promotes it to slot 0.
        snap_mixed = _build_real_conflict_snapshot(num_irrelevant=6, include_relevant=True)
        o_leg = b_legacy.build_obs(snap_mixed, "av_0")
        o_rel = b_rel.build_obs(snap_mixed, "av_0")
        o_row_rel = b_row_rel.build_obs(snap_mixed, "av_0")

        cyc_rel = snap_mixed.vehicles["cyc_rel"]
        ego = snap_mixed.vehicles["av_0"]
        rel_long = (cyc_rel.x - ego.x) * ego._ux + (cyc_rel.y - ego.y) * ego._uy
        expected_slot0_rel_long = rel_long / 60.0

        # Under nearest, slot 0 is cyc_irr_0 (closer), and cyc_rel is NOT in any of the 6 slots.
        nearest_rel_longs = [o_leg[11 + k * 9 + 1] for k in range(6)]
        self.assertFalse(any(abs(v - expected_slot0_rel_long) < 1e-5 for v in nearest_rel_longs))
        # Under relevance (both m1_rel and m1_row_rel), cyc_rel jumps into slot 0 while keeping max_cyclists=6.
        self.assertAlmostEqual(float(o_rel[11 + 1]), expected_slot0_rel_long, places=5)
        self.assertAlmostEqual(float(o_row_rel[b_row_rel.ego_dim + 1]), expected_slot0_rel_long, places=5)
        self.assertEqual(float(o_row_rel[b_row_rel.ego_dim + 9]), 1.0)  # conflict_relevant flag == 1.0
        self.assertEqual(b_rel.config.max_cyclists, 6)
        self.assertEqual(b_row_rel.config.max_cyclists, 6)

        # When NO cyclist is conflict-relevant, relevance order == nearest order byte-for-byte.
        snap_none = _build_real_conflict_snapshot(num_irrelevant=7, include_relevant=False)
        self.assertEqual(b_rel.build_obs(snap_none, "av_0").tobytes(), b_legacy.build_obs(snap_none, "av_0").tobytes())
        self.assertEqual(b_row_rel.build_obs(snap_none, "av_0").tobytes(), b_row.build_obs(snap_none, "av_0").tobytes())

        # Visibility/LOS occlusion filter still excludes occluded conflict-relevant cyclist under relevance.
        b_rel_los = self._make_builder(CFG_M1_REL, cyclist_los_occlusion=True)
        snap_occ = _build_real_conflict_snapshot(
            num_irrelevant=2, include_relevant=True, add_occluder_before_relevant=True
        )
        o_rel_los = b_rel_los.build_obs(snap_occ, "av_0")
        slot_rel_longs_los = [o_rel_los[11 + k * 9 + 1] for k in range(6) if o_rel_los[11 + k * 9] > 0.05]
        self.assertEqual(len(slot_rel_longs_los), 2)
        self.assertFalse(any(abs(v - expected_slot0_rel_long) < 1e-5 for v in slot_rel_longs_los))

    def test_cyclist_route_leakage_mutation_invariance(self) -> None:
        builders = [self._make_builder(p) for p in (CFG_LEGACY, CFG_M1_ROW, CFG_M1_REL, CFG_M1_ROW_REL)]
        snap_a = _build_real_conflict_snapshot(
            num_irrelevant=3,
            include_relevant=True,
            relevant_route=(),
            relevant_route_index=0,
        )
        snap_b = _build_real_conflict_snapshot(
            num_irrelevant=3,
            include_relevant=True,
            relevant_route=BIKE_ROUTE_401529235,
            relevant_route_index=1,
        )
        snap_c = _build_real_conflict_snapshot(
            num_irrelevant=3,
            include_relevant=True,
            relevant_route=BIKE_ROUTE_ALT,
            relevant_route_index=3,
        )
        for b in builders:
            oa = b.build_obs(snap_a, "av_0")
            ob = b.build_obs(snap_b, "av_0")
            oc = b.build_obs(snap_c, "av_0")
            self.assertEqual(oa.tobytes(), ob.tobytes(), f"route leakage in {b.obs_version}")
            self.assertEqual(oa.tobytes(), oc.tobytes(), f"route leakage in {b.obs_version}")

    def test_collect_snapshot_lazy_calls_no_cyc_route_and_tls_failures(self) -> None:
        vehicles = {
            "av_0": {
                "pos": (1060.35, 5035.10),
                "speed": 6.0,
                "angle": 351.5,
                "accel": 0.0,
                "vclass": "passenger",
                "road_id": "29278782",
                "lane_id": "29278782_0",
                "lane_index": 0,
                "lane_pos": 0.1,
                "distance": 10.0,
                "length": 4.5,
                "width": 1.8,
                "max_speed": 13.89,
                "allowed_speed": 13.89,
                "route": AV_ROUTE_401529235,
                "route_index": 3,
            },
            "cyc_0": {
                "pos": (1060.10, 5049.02),
                "speed": 4.0,
                "angle": 273.0,
                "accel": 0.0,
                "vclass": "bicycle",
                "road_id": "30746961#6",
                "lane_id": "30746961#6_0",
                "lane_index": 0,
                "lane_pos": 0.07,
                "distance": 5.0,
                "length": 1.6,
                "width": 0.65,
                "max_speed": 5.56,
                "allowed_speed": 5.56,
                "route": BIKE_ROUTE_401529235,
                "route_index": 1,
            },
        }
        # 1. Legacy path: no extra cyclist lane_pos/lane_length calls, empty tls_link_states.
        conn_leg = _FakeConn(
            vehicles=vehicles,
            tls_ryg={"401529235": "rrrGGGG"},
            tls_next_switch={"401529235": 10.0},
            lane_lengths={"30746961#6_0": 0.20, "29278782_0": 0.20},
        )
        snap_leg = collect_snapshot(conn_leg, ["av_0"], only_av_allowed_speed=True)
        self.assertEqual(snap_leg.tls_link_states, {})
        self.assertEqual(snap_leg.vehicles["cyc_0"].lane_pos, 0.0)
        self.assertEqual(snap_leg.vehicles["cyc_0"].lane_length, 1.0)
        self.assertNotIn(("vehicle", "getLanePosition", ("cyc_0",)), conn_leg.calls)
        self.assertNotIn(("vehicle", "getRoute", ("cyc_0",)), conn_leg.calls)
        self.assertNotIn(("vehicle", "getRouteIndex", ("cyc_0",)), conn_leg.calls)

        # 2. M1 path with one failing TLS and one getNextSwitch failure:
        #    - real cyclist lane_id/lane_pos/lane_length collected
        #    - ZERO getRoute / getRouteIndex / getAllowedSpeed / getLaneIndex / getNextTLS on cyclist
        #    - getRedYellowGreenState called ONCE per TLS (not duplicated)
        #    - failing TLS omitted -> query_failed in ego_row_features
        #    - getNextSwitch failure still keeps tls_link_states entry
        conn_m1 = _FakeConn(
            vehicles=vehicles,
            tls_ryg={"401529235": RuntimeError("boom"), "401529236": "GGrrrGG"},
            tls_next_switch={"401529235": 10.0, "401529236": RuntimeError("no switch")},
            lane_lengths={"30746961#6_0": 0.20, "29278782_0": 0.20},
        )
        cache = SnapshotStaticCache(net=None)
        snap_m1 = collect_snapshot(
            conn_m1,
            ["av_0"],
            static_cache=cache,
            only_av_allowed_speed=True,
            collect_tls_states=True,
            collect_cyclist_lane_state=True,
            collect_tls_link_states=True,
        )
        cyc = snap_m1.vehicles["cyc_0"]
        self.assertEqual(cyc.lane_id, "30746961#6_0")
        self.assertAlmostEqual(cyc.lane_pos, 0.07)
        self.assertAlmostEqual(cyc.lane_length, 0.20)
        self.assertEqual(snap_m1.tls_link_states, {"401529236": "GGrrrGG"})
        self.assertNotIn("401529235", snap_m1.tls_link_states)
        self.assertEqual(
            sum(1 for c in conn_m1.calls if c == ("trafficlight", "getRedYellowGreenState", ("401529236",))),
            1,
        )
        for forbidden in ("getRoute", "getRouteIndex", "getAllowedSpeed", "getLaneIndex", "getNextTLS"):
            self.assertNotIn(("vehicle", forbidden, ("cyc_0",)), conn_m1.calls)
        ego_row = ego_row_features(self.row_ctx, snap_m1.vehicles["av_0"], snap_m1.tls_link_states, range_m=60.0)
        self.assertEqual(ego_row[TLS_STATE_CATEGORIES.index("query_failed")], 1.0)

        # 3. collect_tls_states=False with collect_tls_link_states=True never calls getNextSwitch.
        conn_nosw = _FakeConn(
            vehicles=vehicles,
            tls_ryg={"401529235": "rrrGGGG"},
            tls_next_switch={"401529235": 10.0},
            lane_lengths={"30746961#6_0": 0.20, "29278782_0": 0.20},
        )
        snap_nosw = collect_snapshot(
            conn_nosw,
            ["av_0"],
            only_av_allowed_speed=True,
            collect_tls_states=False,
            collect_cyclist_lane_state=True,
            collect_tls_link_states=True,
        )
        self.assertEqual(snap_nosw.tls_link_states, {"401529235": "rrrGGGG"})
        self.assertEqual(snap_nosw.tls_states, {})
        self.assertFalse(any(m == "getNextSwitch" for _, m, _ in conn_nosw.calls))

    def test_env_builds_row_context_once_when_enabled(self) -> None:
        env_leg = AVCyclistParallelEnv(load_config(CFG_LEGACY))
        self.assertEqual(env_leg.obs_version, "legacy")
        self.assertIsNone(env_leg._row_context)

        for cfg_path, ver in (
            (CFG_M1_ROW, "m1_row"),
            (CFG_M1_REL, "m1_rel"),
            (CFG_M1_ROW_REL, "m1_row_rel"),
        ):
            with patch.object(
                RowContext, "from_net_file", wraps=RowContext.from_net_file
            ) as spy:
                env = AVCyclistParallelEnv(load_config(cfg_path))
                self.assertEqual(env.obs_version, ver)
                self.assertIsNotNone(env._row_context)
                self.assertIs(env.obs_builder.row_context, env._row_context)
                env._ensure_row_context_loaded(required=True)
                self.assertEqual(spy.call_count, 1)

    def _trainer(self, builder: ObservationBuilder, agents=("av_0",)) -> MAPPOTrainer:
        layout = builder.obs_layout
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2034)
            return MAPPOTrainer(
                obs_dim=layout.obs_dim, state_dim=builder.state_dim, num_actions=9,
                obs_layout=layout, ego_dim=layout.ego_dim, max_cyclists=layout.max_cyclists,
                max_vehicles=layout.max_vehicles, agent_ids=agents,
                algo_cfg=AlgoConfig(use_shield=True, use_entity_attn=True, use_recurrent=True,
                                    rollout_steps=8, device="cpu"),
            )

    def test_strict_checkpoint_layout_and_explicit_eval_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for src, dst in ((CFG_LEGACY, CFG_M1_REL), (CFG_M1_ROW, CFG_M1_ROW_REL)):
                b = self._make_builder(src)
                trainer = self._trainer(b)
                ckpt = trainer.save_checkpoint(Path(td) / "policy.pt")
                env = AVCyclistParallelEnv(load_config(dst))
                self.addCleanup(env.close)
                same = self._trainer(b)
                meta = same.load_checkpoint(ckpt)["env_meta"]
                self.assertEqual(meta["obs_version"], b.obs_version)
                self.assertEqual(meta["cyclist_slot_order"], "nearest")
                self.assertEqual(meta["shield_obs_dim"], 110)
                policy = CheckpointPolicy.from_path(ckpt)
                other = self._trainer(env.obs_builder)
                with self.assertRaisesRegex(ValueError, "obs_version"):
                    policy.configure_env(env)
                for load in (other.load_checkpoint, other.load_weights_only):
                    with self.assertRaisesRegex(ValueError, "obs_version"):
                        load(ckpt)
                policy.configure_env(env, allow_slot_order_change=True)
                bad = load_config(dst)
                bad["observation"]["shield_cyclist_slot_order"] = "relevance"
                changed_shield = AVCyclistParallelEnv(bad)
                self.addCleanup(changed_shield.close)
                with self.assertRaisesRegex(ValueError, "shield_cyclist_slot_order"):
                    policy.configure_env(changed_shield, allow_slot_order_change=True)

    def test_pre_m1_checkpoint_defaults_to_legacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trainer = self._trainer(self._make_builder(CFG_LEGACY))
            path = trainer.save_checkpoint(Path(td) / "old.pt")
            raw = torch.load(path, map_location="cpu", weights_only=False)
            raw["env_meta"] = {k: raw["env_meta"][k] for k in (
                "obs_dim", "ego_dim", "state_dim", "max_cyclists", "max_vehicles", "num_actions"
            )}
            torch.save(raw, path)
            with self.assertRaisesRegex(ValueError, "obs_version"):
                CheckpointPolicy.from_path(path)
            raw["checkpoint_schema_version"] = 2
            torch.save(raw, path)
            policy = CheckpointPolicy.from_path(path)
            self.assertEqual(policy.obs_layout.obs_version, "legacy")
            for cfg in (CFG_LEGACY, CFG_M1_REL, CFG_M1_ROW):
                env = AVCyclistParallelEnv(load_config(cfg))
                self.addCleanup(env.close)
                if cfg == CFG_LEGACY:
                    policy.configure_env(env)
                else:
                    with self.assertRaises(ValueError):
                        policy.configure_env(env)

    def test_real_policy_uses_independent_shield_rows(self) -> None:
        snap = _build_real_conflict_snapshot(num_irrelevant=6, include_relevant=True)
        mask = np.ones(9, dtype=bool)
        with tempfile.TemporaryDirectory() as td:
            for cfg in (CFG_M1_REL, CFG_M1_ROW_REL):
                env = AVCyclistParallelEnv(load_config(cfg))
                self.addCleanup(env.close)
                b = env.obs_builder
                trainer = self._trainer(b)
                path = trainer.save_checkpoint(Path(td) / "policy.pt")
                policy = CheckpointPolicy.from_path(path)
                policy.configure_env(env)
                row = b.build_obs(snap, "av_0")
                sh = b.build_shield_obs(snap, "av_0")
                self.assertFalse(np.array_equal(row, sh))
                np.testing.assert_array_equal(sh, self._make_builder(CFG_LEGACY).build_obs(snap, "av_0"))
                infos = {"av_0": {"shield_obs": sh, "action_mask": mask, "active": True}}
                policy.select_actions({"av_0": row}, infos)
                np.testing.assert_array_equal(policy.shield.last_obs, sh[None, :])
                policy.select_action(row, mask, shield_obs=sh)
                np.testing.assert_array_equal(policy.shield.last_obs, sh)
                policy.explain_step(row, mask, shield_obs=sh)
                np.testing.assert_array_equal(policy.shield.last_obs, sh)
                with self.assertRaisesRegex(ValueError, "shield_obs"):
                    policy.select_actions({"av_0": row}, {})
                with self.assertRaisesRegex(ValueError, "shield_obs"):
                    policy.select_action(row, mask, shield_obs=sh[:-1])

    @sumo_integration
    def test_rollout_shield_cursor_across_reset_single_and_vec(self) -> None:
        """Exercise actual collectors and automatic resets without an optimizer step."""
        cfg = load_config(CFG_M1_ROW_REL)
        cfg["scenario"].update(max_steps=2, depart_window_s=1.0)
        cfg["observation"]["shield_max_cyclists"] = 8
        base = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl")
        self.addCleanup(base.close)
        for parallel in (False, True):
            env = SubprocAVCyclistVecEnv(cfg, num_envs=2) if parallel else base
            try:
                trainer = self._trainer(base.obs_builder, env.possible_agents)
                self.assertEqual(trainer.shield.obs_dim, 128)
                original = trainer.shield.get_shield_mask
                checks = []

                def verify(rows, *args, **kwargs):
                    if parallel:
                        expected = env.last_shield_obs.reshape(-1, 128)
                    else:
                        expected = np.stack([
                            trainer._cur_infos[a]["shield_obs"] for a in trainer.agent_ids
                        ])
                    np.testing.assert_array_equal(rows, expected)
                    checks.append(np.any(rows))
                    return original(rows, *args, **kwargs)

                with patch.object(trainer.shield, "get_shield_mask", side_effect=verify):
                    buf = trainer.collect_rollout(env)
                self.assertTrue(any(checks))
                self.assertEqual(len(checks), 4 if parallel else 8)
                self.assertEqual(buf.obs.shape[-1], 224)
                self.assertEqual(trainer.update_count, 0)
            finally:
                env.close()

    @sumo_integration
    @unittest.skipUnless(SMOOTH9_CKPT.is_file(), "Optional local Smooth9 integration checkpoint")
    def test_seed2034_live_relevance_keeps_nearest_shield(self) -> None:
        legacy = AVCyclistParallelEnv(load_config(CFG_LEGACY), backend="libsumo")
        env = AVCyclistParallelEnv(load_config(CFG_M1_REL), backend="libsumo")
        self.addCleanup(legacy.close)
        self.addCleanup(env.close)
        controller = CheckpointPolicy.from_path(SMOOTH9_CKPT)
        probe = CheckpointPolicy.from_path(SMOOTH9_CKPT)
        controller.configure_env(legacy)
        probe.configure_env(env, allow_slot_order_change=True)
        controller.reset(seed=2034)
        probe.reset(seed=2034)
        obs, infos = env.reset(seed=2034)
        for step in range(114):
            nearest = legacy.obs_builder.build_all_obs(env._last_snapshot, list(obs))
            actions = controller.select_actions(nearest, infos)
            probe.select_actions(obs, infos)
            if step >= 110:
                active = [a for a in obs if infos[a]["active"]]
                i = active.index("av_8")
                self.assertFalse(np.array_equal(obs["av_8"], nearest["av_8"]))
                for model in (controller, probe):
                    shield = model.shield
                    np.testing.assert_array_equal(shield.last_obs[i], nearest["av_8"])
                    allowed = (infos["av_8"]["action_mask"] & shield.last_safety_mask[i]
                               & shield.last_recovery_mask[i])
                    np.testing.assert_array_equal(np.flatnonzero(allowed), [0, 3, 4, 8])
            obs, _, _, _, infos = env.step(actions)

    @unittest.skipUnless(SMOOTH9_CKPT.is_file(), "Optional local Smooth9 integration checkpoint")
    def test_smooth9_checkpoint_compatibility(self) -> None:
        policy = CheckpointPolicy.from_path(SMOOTH9_CKPT, device="cpu")
        self.assertEqual(policy.obs_dim, 110)

        env_leg = AVCyclistParallelEnv(load_config(CFG_LEGACY))
        policy.configure_env(env_leg)

        env_row = AVCyclistParallelEnv(load_config(CFG_M1_ROW))
        with self.assertRaises(ValueError) as ctx:
            policy.configure_env(env_row)
        msg = str(ctx.exception)
        self.assertIn("obs_dim=110", msg)
        self.assertIn("obs_dim=224", msg)


if __name__ == "__main__":
    unittest.main()
