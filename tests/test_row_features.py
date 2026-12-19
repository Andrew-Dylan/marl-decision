"""Unit tests for M1 right-of-way features (row_features.py).

Uses the real ``maps/utbm_south.net.xml`` network plus minimal synthetic XML
nets and hand-built ``VehicleState`` fixtures (zero TraCI / live SUMO).
Covers:
- All three SOLID_NEXT §1 node/route groups (401529235 crossing, 401529236
  crossing and merge), plus signal-protected crossings and upstream signal
  independence.
- All 7 TLS_STATE_CATEGORIES (G, g, y, r, off, no_light, query_failed),
  including 'u'/'s' -> 'r', 'o'/'O' -> 'off', missing id / None / OOB.
- Approaching / inside / passed / invalid / placeholder states.
- Exact 65.76 m along-route distance (30747223#13 -> :5496253479_0 ->
  30747223#14) and mid-internal 13.09 m for cyclists, plus ego equivalent.
- Downstream RoW validity flags (EGO_ROW_DIM=15 ``zone_row_valid``,
  CYC_ROW_DIM=9 ``priority_valid``) with Kleene three-valued OR semantics.
- Stopped (< 0.3 m/s), boundary (0.3 m/s), reversing (opposite heading and
  opposite velocity), and unknown-lane cyclists.
- Strict non-leakage: mutating ``cyc.route`` / ``cyc.route_index`` leaves all
  outputs identical, and sentinel properties that raise on access never fire.
- Relevance key ordering tiers, tie-breaking, and legacy nearest equivalence.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
from pathlib import Path
import unittest

import numpy as np

from marl_decision.envs.conflicts import parse_net_topology_from_string
from marl_decision.envs.observation import VehicleState
from marl_decision.envs.route_generator import RouteGenerator
from marl_decision.envs.row_features import (
    CYC_ROW_DIM,
    EGO_ROW_DIM,
    STOPPED_SPEED_THRESHOLD_MPS,
    TLS_STATE_CATEGORIES,
    RowContext,
    cyclist_relevance_key,
    cyclist_row_features,
    ego_row_features,
    encode_tls_char,
)
from marl_decision.utils.config import load_config


REPO_ROOT = Path(__file__).resolve().parents[1]
SOUTH_NET = REPO_ROOT / "maps" / "utbm_south.net.xml"
SOUTH_CFG = REPO_ROOT / "configs" / "env" / "south_base.yaml"


def _lane_angle_deg(ctx: RowContext, lane_id: str, lane_pos: float = 0.0) -> float:
    """Compute SUMO heading angle (0=North, CW) matching ``lane_id`` at ``lane_pos``."""
    lane = ctx.topology.lanes[lane_id]
    shape = lane.shape
    seg_lens = [
        math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(shape, shape[1:])
    ]
    total = sum(seg_lens)
    target = lane_pos * (total / lane.length) if lane.length > 0 else 0.0
    cum = 0.0
    for (a, b), sl in zip(zip(shape, shape[1:]), seg_lens):
        if sl <= 1e-9:
            continue
        if cum + sl >= target - 1e-9:
            return (math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) + 360.0) % 360.0
        cum += sl
    a, b = shape[-2], shape[-1]
    return (math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) + 360.0) % 360.0


def _make_veh(
    ctx: RowContext,
    veh_id: str,
    lane_id: str,
    lane_pos: float,
    *,
    speed: float = 5.0,
    angle_deg: float | None = None,
    route: tuple[str, ...] = (),
    route_index: int = 0,
    length: float = 1.8,
    width: float = 0.7,
    is_av: bool = False,
    vclass: str = "bicycle",
    lane_length: float | None = None,
    vx: float | None = None,
    vy: float | None = None,
) -> VehicleState:
    eff_len = (
        ctx.topology.lane_lengths[lane_id]
        if (lane_length is None and lane_id in ctx.topology.lane_lengths)
        else (1.0 if lane_length is None else lane_length)
    )
    if angle_deg is None:
        angle_deg = (
            _lane_angle_deg(ctx, lane_id, lane_pos)
            if lane_id in ctx.topology.lanes
            else 0.0
        )
    road_id = (
        ctx.topology.lanes[lane_id].edge_id
        if lane_id in ctx.topology.lanes
        else ""
    )
    return VehicleState(
        veh_id=veh_id,
        x=0.0,
        y=0.0,
        speed=speed,
        angle_deg=angle_deg,
        vx=vx,
        vy=vy,
        vclass=vclass,
        is_av=is_av,
        road_id=road_id,
        lane_id=lane_id,
        lane_pos=lane_pos,
        lane_length=eff_len,
        length=length,
        width=width,
        route=route,
        route_index=route_index,
    )


class _RouteTrapCyclist:
    """Proxy delegating VehicleState attributes except raising if route fields are read."""

    def __init__(self, inner: VehicleState) -> None:
        object.__setattr__(self, "_inner", inner)

    @property
    def route(self) -> tuple[str, ...]:
        raise AssertionError("FORBIDDEN: cyclist route was accessed!")

    @property
    def route_index(self) -> int:
        raise AssertionError("FORBIDDEN: cyclist route_index was accessed!")

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "_inner"), name)


def _synthetic_priority_net_xml(
    *,
    av_state: str = "m",
    av_response: str = "10",
    bike_state: str = "M",
    bike_response: str = "00",
    signalized: bool = False,
    dedicated_bike: bool = True,
    two_stage_bike: bool = False,
    av_upstream_len: float = 52.55,
    av_upstream_via_len: float = 0.30,
    av_approach_len: float = 12.91,
    bike_link_idx: int = 3,
    av_link_idx: int = 1,
    phase_states: tuple[str, ...] = ("rGrr", "rgrG", "rgry", "rrrr"),
) -> str:
    bike_perm = 'allow="bicycle"' if dedicated_bike else 'disallow="tram"'
    if two_stage_bike:
        bike_internals = """
    <edge id=":J_1" function="internal">
        <lane id=":J_1_0" index="0" {bp} speed="5.56" length="3.00" width="1.0" shape="6,5 9,5"/>
    </edge>
    <edge id=":J_2" function="internal">
        <lane id=":J_2_0" index="0" {bp} speed="5.56" length="5.00" width="1.0" shape="9,5 14,5"/>
    </edge>""".format(bp=bike_perm)
        int_lanes = ":J_0_0 :J_2_0"
        bike_cont = (
            '<connection from=":J_1" to="B_out" fromLane="0" toLane="0" via=":J_2_0" dir="s" state="M"/>\n'
            '    <connection from=":J_2" to="B_out" fromLane="0" toLane="0" dir="s" state="M"/>'
        )
    else:
        bike_internals = """
    <edge id=":J_1" function="internal">
        <lane id=":J_1_0" index="0" {bp} speed="5.56" length="10.00" width="1.0" shape="5,5 15,5"/>
    </edge>""".format(bp=bike_perm)
        int_lanes = ":J_0_0 :J_1_0"
        bike_cont = '<connection from=":J_1" to="B_out" fromLane="0" toLane="0" dir="s" state="M"/>'

    if signalized:
        tl_block = (
            '<tlLogic id="TL_J" type="static" programID="0" offset="0">\n'
            + "\n".join(
                f'        <phase duration="10" state="{st}"/>' for st in phase_states
            )
            + "\n    </tlLogic>"
        )
        jtype = "traffic_light"
        av_tl_attr = f'tl="TL_J" linkIndex="{av_link_idx}"'
        bk_tl_attr = f'tl="TL_J" linkIndex="{bike_link_idx}"'
    else:
        tl_block = ""
        jtype = "priority"
        av_tl_attr = ""
        bk_tl_attr = ""

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<net version="1.20">
    <edge id=":UP_A_0" function="internal">
        <lane id=":UP_A_0_0" index="0" disallow="tram" speed="13.89" length="{av_upstream_via_len:.2f}" shape="10,-13.21 10,-12.91"/>
    </edge>
    <edge id=":J_0" function="internal">
        <lane id=":J_0_0" index="0" disallow="tram" speed="13.89" length="6.00" width="3.2" shape="10,0 10,6"/>
    </edge>
    {bike_internals}
    <edge id="A_far" from="N0" to="UP_A">
        <lane id="A_far_0" index="0" disallow="tram" speed="13.89" length="{av_upstream_len:.2f}" width="3.2" shape="10,-65.76 10,-13.21"/>
    </edge>
    <edge id="A_pre" from="UP_A" to="J">
        <lane id="A_pre_0" index="0" disallow="tram" speed="13.89" length="{av_approach_len:.2f}" width="3.2" shape="10,-12.91 10,0"/>
    </edge>
    <edge id="A_out" from="J" to="N2">
        <lane id="A_out_0" index="0" disallow="tram" speed="13.89" length="20.00" width="3.2" shape="10,6 10,26"/>
    </edge>
    <edge id="B_pre" from="M0" to="J">
        <lane id="B_pre_0" index="0" {bike_perm} speed="5.56" length="15.00" width="1.0" shape="-10,5 5,5"/>
    </edge>
    <edge id="B_out" from="J" to="M2">
        <lane id="B_out_0" index="0" {bike_perm} speed="5.56" length="20.00" width="1.0" shape="15,5 35,5"/>
    </edge>
    {tl_block}
    <junction id="UP_A" type="priority" x="10" y="-13" incLanes="A_far_0" intLanes=":UP_A_0_0">
        <request index="0" response="0" foes="0" cont="0"/>
    </junction>
    <junction id="J" type="{jtype}" x="10" y="5" incLanes="A_pre_0 B_pre_0" intLanes="{int_lanes}">
        <request index="0" response="{av_response}" foes="10" cont="0"/>
        <request index="1" response="{bike_response}" foes="01" cont="0"/>
    </junction>
    <connection from="A_far" to="A_pre" fromLane="0" toLane="0" via=":UP_A_0_0" dir="s" state="M"/>
    <connection from=":UP_A_0" to="A_pre" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="A_pre" to="A_out" fromLane="0" toLane="0" via=":J_0_0" {av_tl_attr} dir="s" state="{av_state}"/>
    <connection from=":J_0" to="A_out" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="B_pre" to="B_out" fromLane="0" toLane="0" via=":J_1_0" {bk_tl_attr} dir="s" state="{bike_state}"/>
    {bike_cont}
</net>
"""


class TestEncodeTlsChar(unittest.TestCase):
    def test_all_categories_and_aliases(self) -> None:
        self.assertEqual(
            TLS_STATE_CATEGORIES,
            ("G", "g", "y", "r", "off", "no_light", "query_failed"),
        )
        cases = [
            ("G", True, 0),
            ("g", True, 1),
            ("y", True, 2),
            ("Y", True, 2),
            ("r", True, 3),
            ("R", True, 3),
            ("u", True, 3),  # red-yellow mapped conservatively to "r"
            ("s", True, 3),  # stop-then-go mapped conservatively to "r"
            ("o", True, 4),
            ("O", True, 4),
            (None, True, 5),
            (None, False, 6),
            ("G", False, 6),
            ("?", True, 6),
            ("", True, 6),
            ("GG", True, 6),
        ]
        for ch, ok, expected_idx in cases:
            vec = encode_tls_char(ch, query_ok=ok)
            self.assertEqual(vec.shape, (7,))
            self.assertEqual(vec.dtype, np.float32)
            self.assertAlmostEqual(float(vec.sum()), 1.0, places=6)
            expected = np.zeros(7, dtype=np.float32)
            expected[expected_idx] = 1.0
            np.testing.assert_array_equal(vec, expected)


class TestSouthRowFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cfg = load_config(SOUTH_CFG)
        cls.rg = RouteGenerator.from_env_config(cfg, repo_root=REPO_ROOT)
        cls.av_routes = [tuple(r.edges) for r in cls.rg.passenger_routes]
        cls.bike_routes = [tuple(r.edges) for r in cls.rg.bicycle_routes]
        cls.ctx = RowContext.from_net_file(SOUTH_NET)

    def test_context_is_immutable_and_filters_dedicated_conflict_junctions(self) -> None:
        self.assertEqual(self.ctx.conflict_junction_ids, frozenset({"401529235", "401529236"}))
        with self.assertRaises(FrozenInstanceError):
            self.ctx.conflict_junction_ids = frozenset()  # type: ignore[misc]
        with self.assertRaises(TypeError):
            self.ctx.lane_continuations["fake"] = ()  # type: ignore[index]

    def test_401529235_crossing_all_tls_and_progress_states(self) -> None:
        # SOLID_NEXT §1 group 1: 401529235 (AV 3 / Bike 1, crossing), AV routes 0, 7, 10; Bike 0, 3, 5.
        av_r0 = self.av_routes[0]  # (..., '-30765041#0', '29278782', '711422949#0', '711422949#1', '711422949#2')
        ego_idx = av_r0.index("711422949#0")
        ego_app = _make_veh(
            self.ctx,
            "av_0",
            "711422949#0_0",
            0.0,
            speed=6.0,
            route=av_r0,
            route_index=ego_idx,
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        # Phase 3: GGGggrr -> AV li=3 is 'g', Bike li=1 is 'G' -> ego must yield.
        tls_gG = {"401529235": "GGGggrr"}
        e_gG = ego_row_features(self.ctx, ego_app, tls_gG, range_m=60.0)
        self.assertEqual(e_gG.shape, (EGO_ROW_DIM,))
        self.assertEqual(EGO_ROW_DIM, 15)
        self.assertEqual(e_gG.dtype, np.float32)
        np.testing.assert_array_equal(e_gG[0:7], encode_tls_char("g", query_ok=True))
        self.assertEqual(e_gG[7], 1.0)   # next_zone_valid
        self.assertEqual(e_gG[8], 1.0)   # zone_is_crossing
        self.assertEqual(e_gG[10], 1.0)  # ego_must_yield
        self.assertAlmostEqual(float(e_gG[11]) * 60.0, 0.20, places=4)
        self.assertAlmostEqual(float(e_gG[12]) * 60.0, 0.20 + 3.85, places=4)
        self.assertEqual(e_gG[13], 0.0)  # not inside
        self.assertEqual(e_gG[14], 1.0)  # zone_row_valid

        # Phase 4: yyyggrr -> AV li=3 is 'g', Bike li=1 is 'y' -> ego still yields.
        e_gy = ego_row_features(self.ctx, ego_app, {"401529235": "yyyggrr"}, range_m=60.0)
        self.assertEqual(e_gy[1], 1.0)
        self.assertEqual(e_gy[10], 1.0)
        self.assertEqual(e_gy[14], 1.0)

        # Phase 0: rrrGGGG -> AV li=3 is 'G', Bike li=1 is 'r' -> ego has priority.
        e_Gr = ego_row_features(self.ctx, ego_app, {"401529235": "rrrGGGG"}, range_m=60.0)
        self.assertEqual(e_Gr[0], 1.0)
        self.assertEqual(e_Gr[10], 0.0)
        self.assertEqual(e_Gr[14], 1.0)

        # Signal off ('o' / 'O'): AV state is 'O' (major) vs bike 'o' (minor) -> AV priority.
        e_off = ego_row_features(self.ctx, ego_app, {"401529235": "ooOOooo"}, range_m=60.0)
        self.assertEqual(e_off[4], 1.0)  # "off"
        self.assertEqual(e_off[10], 0.0)
        self.assertEqual(e_off[14], 1.0)

        # Query failed (None and missing id): category 6, ego_must_yield=0, zone_row_valid=0.
        for bad_tls in (None, {}, {"401529235": "rr"}):
            e_bad = ego_row_features(self.ctx, ego_app, bad_tls, range_m=60.0)
            self.assertEqual(e_bad[6], 1.0)
            self.assertEqual(e_bad[10], 0.0)
            self.assertEqual(e_bad[14], 0.0)

        # Ego inside :401529235_3_0 (len 3.85) at pos 1.35 -> dist_entry=0, dist_exit=2.50.
        ego_in = _make_veh(
            self.ctx,
            "av_0",
            ":401529235_3_0",
            1.35,
            speed=4.0,
            route=av_r0,
            route_index=ego_idx,
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        e_in = ego_row_features(self.ctx, ego_in, tls_gG, range_m=60.0)
        self.assertEqual(e_in[7], 1.0)
        self.assertEqual(e_in[11], 0.0)
        self.assertAlmostEqual(float(e_in[12]) * 60.0, 2.50, places=4)
        self.assertEqual(e_in[13], 1.0)

        # Ego passed onto 711422949#1_0 -> no remaining conflict site.
        ego_passed = _make_veh(
            self.ctx,
            "av_0",
            "711422949#1_0",
            1.0,
            speed=6.0,
            route=av_r0,
            route_index=av_r0.index("711422949#1"),
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        e_passed = ego_row_features(self.ctx, ego_passed, tls_gG, range_m=60.0)
        np.testing.assert_array_equal(e_passed[0:7], encode_tls_char(None, query_ok=True))
        np.testing.assert_array_equal(e_passed[7:], np.zeros(8, dtype=np.float32))
        self.assertEqual(e_passed[14], 0.0)

        # Cyclist on 30746961#5_0 (before 9873830133 fork): 1 dead-end + 3 hitting 401529235 -> 3/4.
        cyc_fork = _make_veh(
            self.ctx,
            "bike_fork",
            "30746961#5_0",
            0.0,
            speed=4.0,
            route=self.bike_routes[5],
            route_index=self.bike_routes[5].index("30746961#5"),
        )
        cf = cyclist_row_features(self.ctx, ego_app, cyc_fork, tls_gG, range_m=60.0, horizon_s=10.0)
        self.assertEqual(cf.shape, (CYC_ROW_DIM,))
        self.assertEqual(CYC_ROW_DIM, 9)
        self.assertEqual(cf[0], 1.0)
        self.assertAlmostEqual(float(cf[1]), 0.75, places=5)
        # 10.58 + 3.89 (:9873830133_1_0) + 0.20 (30746961#6_0) = 14.67 m
        self.assertAlmostEqual(float(cf[2]) * 60.0, 14.67, places=3)
        self.assertEqual(cf[3], 0.0)
        self.assertAlmostEqual(float(cf[4]) * 10.0, 14.67 / 4.0, places=3)
        # max exit len at 401529235 from 30746961#6_0 is bike_r1 = 8.05 m (+ 1.8 bike length)
        self.assertAlmostEqual(float(cf[5]) * 10.0, (14.67 + 8.05 + 1.8) / 4.0, places=3)
        self.assertEqual(cf[6], 1.0)
        self.assertEqual(cf[7], 1.0)  # bike has priority in g/G
        self.assertEqual(cf[8], 1.0)  # priority_valid

        # Same cyclist under G/r -> has_priority == 0.0, priority_valid == 1.0.
        cf_Gr = cyclist_row_features(self.ctx, ego_app, cyc_fork, {"401529235": "rrrGGGG"}, range_m=60.0, horizon_s=10.0)
        self.assertEqual(cf_Gr[7], 0.0)
        self.assertEqual(cf_Gr[8], 1.0)

        # Cyclist inside :401529235_1_0 (len 8.05) at pos 3.05 -> inside=1, fraction=1.0, dist=0, exit=5.0.
        cyc_in = _make_veh(
            self.ctx,
            "bike_in",
            ":401529235_1_0",
            3.05,
            speed=5.0,
            route=self.bike_routes[5],
            route_index=self.bike_routes[5].index("30746961#6"),
        )
        ci = cyclist_row_features(self.ctx, ego_app, cyc_in, tls_gG, range_m=60.0, horizon_s=10.0)
        self.assertEqual(ci[0], 1.0)
        self.assertEqual(ci[1], 1.0)
        self.assertEqual(ci[2], 0.0)
        self.assertEqual(ci[3], 1.0)
        self.assertEqual(ci[4], 0.0)
        self.assertAlmostEqual(float(ci[5]) * 10.0, (5.0 + 1.8) / 5.0, places=4)
        self.assertEqual(ci[6], 1.0)
        self.assertEqual(ci[7], 1.0)
        self.assertEqual(ci[8], 1.0)

        # Cyclist passed onto 30746961#7_0 -> not relevant, [4]=0, [5]=1, [6]=0, [8]=0.
        cyc_past = _make_veh(
            self.ctx,
            "bike_past",
            "30746961#7_0",
            0.10,
            speed=4.0,
            route=self.bike_routes[5],
            route_index=self.bike_routes[5].index("30746961#7"),
        )
        cp = cyclist_row_features(self.ctx, ego_app, cyc_past, tls_gG, range_m=60.0, horizon_s=10.0)
        np.testing.assert_array_equal(
            cp, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        )

    def test_401529236_crossing_and_merge_and_exact_65_76_distance(self) -> None:
        # SOLID_NEXT §1 groups 2 & 3: 401529236 (AV 5 / Bike 3 crossing, AV 5 / Bike 2 merge).
        # AV routes 3, 6, 9; Bike 6 (crossing) and Bike 7 (merge).
        av_r3 = self.av_routes[3]
        ego = _make_veh(
            self.ctx,
            "av_3",
            "30765041#0_0",
            0.0,
            speed=5.0,
            route=av_r3,
            route_index=av_r3.index("30765041#0"),
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        tls_gG = {"401529236": "rrGGGgg"}
        ef = ego_row_features(self.ctx, ego, tls_gG, range_m=60.0)
        self.assertEqual(ef[7], 1.0)
        self.assertEqual(ef[8], 1.0)   # crossing foes exist (bike_r3, bike_r4)
        self.assertEqual(ef[9], 1.0)   # merge foe exists (bike_r2)
        self.assertEqual(ef[10], 1.0)  # g vs G
        self.assertEqual(ef[1], 1.0)   # ego link 5 is 'g'

        # Phase 4: rryyygg -> g/y -> ego still yields.
        ef_gy = ego_row_features(self.ctx, ego, {"401529236": "rryyygg"}, range_m=60.0)
        self.assertEqual(ef_gy[10], 1.0)

        # Phase 0: GGrrrGG -> AV link 5 is 'G', bike links 2/3/4 are 'r' -> no yield.
        ef_Gr = ego_row_features(self.ctx, ego, {"401529236": "GGrrrGG"}, range_m=60.0)
        self.assertEqual(ef_Gr[0], 1.0)
        self.assertEqual(ef_Gr[10], 0.0)

        # Exact 65.76 m: 30747223#13 (52.55) -> :5496253479_0_0 (0.30) -> 30747223#14 (12.91).
        cyc_65 = _make_veh(
            self.ctx,
            "bike_65",
            "30747223#13_0",
            0.0,
            speed=5.0,
            route=self.bike_routes[6],
            route_index=self.bike_routes[6].index("30747223#13"),
        )
        c65 = cyclist_row_features(self.ctx, ego, cyc_65, tls_gG, range_m=100.0, horizon_s=20.0)
        self.assertEqual(c65[0], 1.0)
        self.assertEqual(c65[1], 1.0)  # all 3 exits from #14 hit av_r5
        self.assertAlmostEqual(float(c65[2]) * 100.0, 65.76, places=4)
        self.assertAlmostEqual(float(c65[4]) * 20.0, 65.76 / 5.0, places=3)
        # Longest exit chain from #14 is bike_r3 (9.57 m) + 1.8 m length.
        self.assertAlmostEqual(float(c65[5]) * 20.0, (65.76 + 9.57 + 1.8) / 5.0, places=3)
        self.assertEqual(c65[6], 1.0)
        self.assertEqual(c65[7], 1.0)

        # Mid-internal :5496253479_0_0 (len 0.30) at pos 0.12 -> rem 0.18 + 12.91 = 13.09 m.
        cyc_mid = _make_veh(
            self.ctx,
            "bike_mid",
            ":5496253479_0_0",
            0.12,
            speed=5.0,
            route=self.bike_routes[6],
            route_index=self.bike_routes[6].index("30747223#13"),
        )
        cm = cyclist_row_features(self.ctx, ego, cyc_mid, tls_gG, range_m=100.0, horizon_s=20.0)
        self.assertEqual(cm[0], 1.0)
        self.assertAlmostEqual(float(cm[2]) * 100.0, 13.09, places=4)
        self.assertEqual(cm[3], 0.0)

        # Clipping at range_m=60.0.
        c65_clip = cyclist_row_features(self.ctx, ego, cyc_65, tls_gG, range_m=60.0, horizon_s=5.0)
        self.assertEqual(c65_clip[2], 1.0)
        self.assertEqual(c65_clip[4], 1.0)
        self.assertEqual(c65_clip[5], 1.0)

        # Inside crossing (:401529236_3_0, len 9.57) vs inside merge (:401529236_2_0, len 3.65).
        cyc_cross_in = _make_veh(
            self.ctx,
            "bike_cross_in",
            ":401529236_3_0",
            2.57,
            speed=5.0,
            route=self.bike_routes[6],
            route_index=self.bike_routes[6].index("30747223#14"),
        )
        cci = cyclist_row_features(self.ctx, ego, cyc_cross_in, tls_gG, range_m=60.0, horizon_s=10.0)
        self.assertEqual(cci[0], 1.0)
        self.assertEqual(cci[1], 1.0)
        self.assertEqual(cci[2], 0.0)
        self.assertEqual(cci[3], 1.0)
        self.assertAlmostEqual(float(cci[5]) * 10.0, (7.0 + 1.8) / 5.0, places=4)

        cyc_merge_in = _make_veh(
            self.ctx,
            "bike_merge_in",
            ":401529236_2_0",
            1.65,
            speed=4.0,
            route=self.bike_routes[7],
            route_index=self.bike_routes[7].index("30747223#14"),
        )
        cmi = cyclist_row_features(self.ctx, ego, cyc_merge_in, tls_gG, range_m=60.0, horizon_s=10.0)
        self.assertEqual(cmi[0], 1.0)
        self.assertEqual(cmi[1], 1.0)
        self.assertEqual(cmi[2], 0.0)
        self.assertEqual(cmi[3], 1.0)
        self.assertAlmostEqual(float(cmi[5]) * 10.0, (2.0 + 1.8) / 4.0, places=4)

        # Cyclist passed merge onto 30765041#1_0 -> not relevant.
        cyc_merge_past = _make_veh(
            self.ctx,
            "bike_merge_past",
            "30765041#1_0",
            1.0,
            speed=4.0,
            route=self.bike_routes[7],
            route_index=self.bike_routes[7].index("30765041#1"),
        )
        cmp_ = cyclist_row_features(self.ctx, ego, cyc_merge_past, tls_gG, range_m=60.0, horizon_s=10.0)
        self.assertEqual(cmp_[0], 0.0)
        self.assertEqual(cmp_[4], 0.0)
        self.assertEqual(cmp_[5], 1.0)
        self.assertEqual(cmp_[6], 0.0)

        # Signal-protected AV route 0 at 401529236 (-30765041#1 -> -30765041#0, av_r1_l1):
        # bike_r2 (right turn) is NOT a foe of av_r1_l1, while bike_r3 and bike_r4 ARE -> fraction 2/3.
        av_r0 = self.av_routes[0]
        ego_prot = _make_veh(
            self.ctx,
            "av_0_prot",
            "-30765041#1_0",
            0.0,
            speed=6.0,
            route=av_r0,
            route_index=av_r0.index("-30765041#1"),
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        cyc_14 = _make_veh(
            self.ctx,
            "bike_14",
            "30747223#14_0",
            2.91,
            speed=5.0,
        )
        c_prot_rG = cyclist_row_features(self.ctx, ego_prot, cyc_14, tls_gG, range_m=60.0, horizon_s=10.0)
        self.assertEqual(c_prot_rG[0], 1.0)
        self.assertAlmostEqual(float(c_prot_rG[1]), 2.0 / 3.0, places=5)
        self.assertAlmostEqual(float(c_prot_rG[2]) * 60.0, 10.0, places=3)
        self.assertEqual(c_prot_rG[7], 1.0)  # AV 'r' vs bike 'G'

        c_prot_Gr = cyclist_row_features(
            self.ctx, ego_prot, cyc_14, {"401529236": "GGrrrGG"}, range_m=60.0, horizon_s=10.0
        )
        self.assertEqual(c_prot_Gr[7], 0.0)  # AV 'G' vs bike 'r'

    def test_upstream_signal_does_not_mask_downstream_conflict_priority(self) -> None:
        # AV route 6 starts at 929173018#6 -> 929173018#7 --(TL 5496253482)--> #8 -> ... -> 401529236.
        av_r6 = self.av_routes[6]
        ego_up = _make_veh(
            self.ctx,
            "av_6",
            "929173018#7_0",
            0.0,
            speed=7.0,
            route=av_r6,
            route_index=av_r6.index("929173018#7"),
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        # Upstream signal is 'G', downstream conflict junction 401529236 is g/G.
        ef = ego_row_features(
            self.ctx,
            ego_up,
            {"5496253482": "GG", "401529236": "rrGGGgg"},
            range_m=200.0,
        )
        np.testing.assert_array_equal(ef[0:7], encode_tls_char("G", query_ok=True))
        self.assertEqual(ef[7], 1.0)
        self.assertEqual(ef[10], 1.0)  # Must come from 401529236, NOT 5496253482!
        self.assertEqual(ef[14], 1.0)

        # If downstream 401529236 query fails while upstream 5496253482 succeeds:
        ef_miss = ego_row_features(
            self.ctx, ego_up, {"5496253482": "GG"}, range_m=200.0
        )
        np.testing.assert_array_equal(ef_miss[0:7], encode_tls_char("G", query_ok=True))
        self.assertEqual(ef_miss[7], 1.0)
        self.assertEqual(ef_miss[10], 0.0)
        self.assertEqual(ef_miss[14], 0.0)

        # AV route 7 upstream of 5496253482 ("GG") approaching downstream 401529235.
        av_r7 = self.av_routes[7]
        ego_r7 = _make_veh(
            self.ctx,
            "av_7",
            "929173018#7_0",
            0.0,
            speed=7.0,
            route=av_r7,
            route_index=av_r7.index("929173018#7"),
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        cyc_401529235 = _make_veh(self.ctx, "b_35", "30746961#6_0", 0.0, speed=4.0)

        # (a) Missing / broken downstream 401529235 while upstream 5496253482 is "G":
        for bad_ds in ({"5496253482": "GG"}, {"5496253482": "GG", "401529235": "rr"}):
            ef_bad = ego_row_features(self.ctx, ego_r7, bad_ds, range_m=200.0)
            self.assertEqual(ef_bad[0], 1.0)   # upstream "G"
            self.assertEqual(ef_bad[6], 0.0)   # upstream query succeeded
            self.assertEqual(ef_bad[7], 1.0)   # next_zone_valid
            self.assertEqual(ef_bad[10], 0.0)  # ego_must_yield unknown -> 0
            self.assertEqual(ef_bad[14], 0.0)  # zone_row_valid -> 0
            cf_bad = cyclist_row_features(
                self.ctx, ego_r7, cyc_401529235, bad_ds, range_m=60.0, horizon_s=10.0
            )
            self.assertEqual(cf_bad[0], 1.0)   # conflict_relevant
            self.assertEqual(cf_bad[7], 0.0)   # cyclist_has_priority unknown -> 0
            self.assertEqual(cf_bad[8], 0.0)   # priority_valid -> 0

        # (b) Valid downstream 401529235 phases: G/r -> (0, 1); g/G and g/y -> (1, 1).
        for state_str, expected_yield in (
            ("rrrGGGG", 0.0),  # G/r
            ("GGGggrr", 1.0),  # g/G
            ("yyyggrr", 1.0),  # g/y
        ):
            tls_ok = {"5496253482": "GG", "401529235": state_str}
            ef_ok = ego_row_features(self.ctx, ego_r7, tls_ok, range_m=200.0)
            self.assertEqual(ef_ok[10], expected_yield)
            self.assertEqual(ef_ok[14], 1.0)
            cf_ok = cyclist_row_features(
                self.ctx, ego_r7, cyc_401529235, tls_ok, range_m=60.0, horizon_s=10.0
            )
            self.assertEqual(cf_ok[0], 1.0)
            self.assertEqual(cf_ok[7], expected_yield)
            self.assertEqual(cf_ok[8], 1.0)

        # Ego approaching 401529235 along route 0 past upstream internal links (:321625749_1_0, :321625750_4_0).
        av_r0 = self.av_routes[0]
        ego_mid = _make_veh(
            self.ctx,
            "av_0_mid",
            "-30765041#0_0",
            0.0,
            speed=6.0,
            route=av_r0,
            route_index=av_r0.index("-30765041#0"),
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        expected_d = (
            self.ctx.topology.lane_lengths["-30765041#0_0"]
            + self.ctx.topology.lane_lengths[":321625749_1_0"]
            + self.ctx.topology.lane_lengths["29278782_0"]
            + self.ctx.topology.lane_lengths[":321625750_4_0"]
            + self.ctx.topology.lane_lengths["711422949#0_0"]
        )
        ef_mid = ego_row_features(self.ctx, ego_mid, {"401529235": "GGGggrr"}, range_m=100.0)
        self.assertEqual(ef_mid[7], 1.0)
        self.assertAlmostEqual(float(ef_mid[11]) * 100.0, expected_d, places=3)

    def test_stopped_reversing_boundary_and_unknown_lane(self) -> None:
        av_r3 = self.av_routes[3]
        ego = _make_veh(
            self.ctx,
            "av_3",
            "30765041#0_0",
            0.0,
            speed=5.0,
            route=av_r3,
            route_index=av_r3.index("30765041#0"),
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        tls = {"401529236": "rrGGGgg"}
        base_angle = _lane_angle_deg(self.ctx, "30747223#14_0", 2.91)

        # Stopped (0.0 and 0.29 m/s < 0.3 m/s) -> interval_valid=0, [4]=0, [5]=1.
        for spd in (0.0, STOPPED_SPEED_THRESHOLD_MPS - 0.01):
            cyc = _make_veh(self.ctx, "b_stop", "30747223#14_0", 2.91, speed=spd, angle_deg=base_angle)
            feats = cyclist_row_features(self.ctx, ego, cyc, tls, range_m=60.0, horizon_s=10.0)
            self.assertEqual(feats[0], 1.0)
            self.assertEqual(feats[4], 0.0)
            self.assertEqual(feats[5], 1.0)
            self.assertEqual(feats[6], 0.0)
            self.assertEqual(feats[7], 1.0)

        # Threshold boundary (0.30 m/s) -> interval_valid=1.
        cyc_thr = _make_veh(
            self.ctx, "b_thr", "30747223#14_0", 2.91, speed=STOPPED_SPEED_THRESHOLD_MPS, angle_deg=base_angle
        )
        f_thr = cyclist_row_features(self.ctx, ego, cyc_thr, tls, range_m=60.0, horizon_s=100.0)
        self.assertEqual(f_thr[6], 1.0)
        self.assertAlmostEqual(float(f_thr[4]) * 100.0, 10.0 / 0.3, places=2)

        # Reversing via opposite heading (+180 deg).
        cyc_rev_hdg = _make_veh(
            self.ctx, "b_revh", "30747223#14_0", 2.91, speed=4.0, angle_deg=(base_angle + 180.0) % 360.0
        )
        f_revh = cyclist_row_features(self.ctx, ego, cyc_rev_hdg, tls, range_m=60.0, horizon_s=10.0)
        self.assertEqual(f_revh[0], 1.0)
        self.assertEqual(f_revh[4], 0.0)
        self.assertEqual(f_revh[5], 1.0)
        self.assertEqual(f_revh[6], 0.0)

        # Reversing via opposite velocity vector while facing forward.
        rad_opp = math.radians((base_angle + 180.0) % 360.0)
        cyc_rev_vel = _make_veh(
            self.ctx,
            "b_revv",
            "30747223#14_0",
            2.91,
            speed=4.0,
            angle_deg=base_angle,
            vx=4.0 * math.sin(rad_opp),
            vy=4.0 * math.cos(rad_opp),
        )
        f_revv = cyclist_row_features(self.ctx, ego, cyc_rev_vel, tls, range_m=60.0, horizon_s=10.0)
        self.assertEqual(f_revv[4], 0.0)
        self.assertEqual(f_revv[5], 1.0)
        self.assertEqual(f_revv[6], 0.0)

        # Unknown lane and legacy (pos=0, len=1) placeholder -> [0]=0, [4]=0, [5]=1, [6]=0, [8]=0.
        cyc_unk = _make_veh(self.ctx, "b_unk", "no_such_lane_0", 0.0, speed=4.0, lane_length=10.0)
        cyc_ph = _make_veh(self.ctx, "b_ph", "30747223#13_0", 0.0, speed=4.0, lane_length=1.0)
        for bad in (cyc_unk, cyc_ph):
            fb = cyclist_row_features(self.ctx, ego, bad, tls, range_m=60.0, horizon_s=10.0)
            np.testing.assert_array_equal(
                fb, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            )

    def test_cyclist_route_mutation_invariance_and_trap(self) -> None:
        av_r3 = self.av_routes[3]
        ego = _make_veh(
            self.ctx,
            "av_3",
            "30765041#0_0",
            0.0,
            speed=5.0,
            route=av_r3,
            route_index=av_r3.index("30765041#0"),
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        tls = {"401529236": "rrGGGgg"}
        cyc = _make_veh(
            self.ctx,
            "b_mut",
            "30747223#14_0",
            2.91,
            speed=5.0,
            route=self.bike_routes[6],
            route_index=2,
        )
        ref_feats = cyclist_row_features(self.ctx, ego, cyc, tls, range_m=60.0, horizon_s=10.0)
        self.assertEqual(ref_feats.shape, (9,))
        ref_key = cyclist_relevance_key(self.ctx, ego, cyc, tls, euclid_dist=12.5, horizon_s=10.0)

        mutations = [
            ((), -1),
            ((), 0),
            (self.bike_routes[7], 2),
            (("completely_fake_edge",), 999),
            (tuple(reversed(self.bike_routes[6])), 0),
        ]
        for new_route, new_idx in mutations:
            cyc.route = new_route
            cyc.route_index = new_idx
            got_feats = cyclist_row_features(self.ctx, ego, cyc, tls, range_m=60.0, horizon_s=10.0)
            got_key = cyclist_relevance_key(self.ctx, ego, cyc, tls, euclid_dist=12.5, horizon_s=10.0)
            np.testing.assert_array_equal(got_feats, ref_feats)
            self.assertEqual(got_key, ref_key)

        # Trap proxy raises immediately if .route or .route_index is touched at all.
        trap = _RouteTrapCyclist(cyc)
        np.testing.assert_array_equal(
            cyclist_row_features(self.ctx, ego, trap, tls, range_m=60.0, horizon_s=10.0),  # type: ignore[arg-type]
            ref_feats,
        )
        self.assertEqual(
            cyclist_relevance_key(self.ctx, ego, trap, tls, euclid_dist=12.5, horizon_s=10.0),  # type: ignore[arg-type]
            ref_key,
        )

    def test_relevance_key_tiers_and_legacy_fallback(self) -> None:
        av_r3 = self.av_routes[3]
        ego = _make_veh(
            self.ctx,
            "av_3",
            "30765041#0_0",
            0.0,
            speed=5.0,
            route=av_r3,
            route_index=av_r3.index("30765041#0"),
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        tls = {"401529236": "rrGGGgg"}

        cyc_in = _make_veh(self.ctx, "b_in", ":401529236_3_0", 2.0, speed=3.0)
        cyc_soon = _make_veh(self.ctx, "b_soon", "30747223#14_0", 7.91, speed=5.0)  # d=5.0, t=1.0s
        cyc_far = _make_veh(self.ctx, "b_far", "30747223#13_0", 40.0, speed=5.0)  # d=25.76, t=5.15s
        cyc_irr_near = _make_veh(self.ctx, "b_irr_a", "30747223#15_0", 1.0, speed=5.0)
        cyc_irr_far = _make_veh(self.ctx, "b_irr_b", "30746961#7_0", 0.1, speed=5.0)

        items = [
            (cyc_irr_near, 3.0),
            (cyc_far, 45.0),
            (cyc_irr_far, 10.0),
            (cyc_soon, 18.0),
            (cyc_in, 25.0),
        ]
        ordered = sorted(
            items,
            key=lambda pair: cyclist_relevance_key(
                self.ctx, ego, pair[0], tls, euclid_dist=pair[1], horizon_s=10.0
            ),
        )
        self.assertEqual(
            [p[0].veh_id for p in ordered],
            ["b_in", "b_soon", "b_far", "b_irr_a", "b_irr_b"],
        )

        # When NO cyclist is relevant (non-conflicting AV route), ordering equals (euclid_dist, veh_id).
        av_r1 = self.av_routes[1]  # does not pass 401529235 or 401529236 bike conflicts
        ego_none = _make_veh(
            self.ctx,
            "av_1",
            "-30765041#0_0",
            0.0,
            speed=5.0,
            route=av_r1,
            route_index=av_r1.index("-30765041#0"),
            length=4.5,
            width=1.8,
            is_av=True,
            vclass="passenger",
        )
        tie_items = [
            (cyc_far, 10.0),
            (cyc_irr_near, 10.0),
            (cyc_soon, 5.0),
        ]
        got_ids = [
            p[0].veh_id
            for p in sorted(
                tie_items,
                key=lambda pair: cyclist_relevance_key(
                    self.ctx, ego_none, pair[0], tls, euclid_dist=pair[1], horizon_s=10.0
                ),
            )
        ]
        legacy_ids = [
            p[0].veh_id
            for p in sorted(tie_items, key=lambda pair: (pair[1], pair[0].veh_id))
        ]
        self.assertEqual(got_ids, legacy_ids)


class TestSyntheticRowFeatures(unittest.TestCase):
    def test_ego_65_76_and_mid_internal_with_no_light_static_priority(self) -> None:
        # Unsignalized junction: AV is minor (m, resp=10), bike is major (M, resp=00).
        xml = _synthetic_priority_net_xml(
            av_state="m", av_response="10", bike_state="M", bike_response="00", signalized=False
        )
        ctx = RowContext.from_topology(parse_net_topology_from_string(xml))
        ego_start = _make_veh(
            ctx, "av", "A_far_0", 0.0, speed=8.0, route=("A_far", "A_pre", "A_out"), route_index=0, length=4.5, width=1.8, is_av=True, vclass="passenger"
        )
        ef = ego_row_features(ctx, ego_start, None, range_m=100.0)
        np.testing.assert_array_equal(ef[0:7], encode_tls_char(None, query_ok=True))  # "no_light"
        self.assertEqual(ef[7], 1.0)
        self.assertEqual(ef[8], 1.0)
        self.assertEqual(ef[9], 0.0)
        self.assertEqual(ef[10], 1.0)  # minor yields to major even with no light!
        self.assertAlmostEqual(float(ef[11]) * 100.0, 65.76, places=4)
        self.assertAlmostEqual(float(ef[12]) * 100.0, 71.76, places=4)
        self.assertEqual(ef[13], 0.0)

        # Mid-internal :UP_A_0_0 (len 0.30) at pos 0.12 -> 0.18 + 12.91 = 13.09 m.
        ego_mid = _make_veh(
            ctx, "av", ":UP_A_0_0", 0.12, speed=8.0, route=("A_far", "A_pre", "A_out"), route_index=0, length=4.5, width=1.8, is_av=True, vclass="passenger"
        )
        ef_mid = ego_row_features(ctx, ego_mid, {}, range_m=100.0)
        self.assertAlmostEqual(float(ef_mid[11]) * 100.0, 13.09, places=4)

        # Flip static priority: AV major, bike minor -> ego_must_yield=0, cyc has_priority=0.
        xml_maj = _synthetic_priority_net_xml(
            av_state="M", av_response="00", bike_state="m", bike_response="01", signalized=False
        )
        ctx_maj = RowContext.from_topology(parse_net_topology_from_string(xml_maj))
        ego_maj = _make_veh(
            ctx_maj, "av", "A_pre_0", 0.0, speed=8.0, route=("A_far", "A_pre", "A_out"), route_index=1, length=4.5, width=1.8, is_av=True, vclass="passenger"
        )
        cyc_min = _make_veh(ctx_maj, "bk", "B_pre_0", 5.0, speed=4.0)
        self.assertEqual(ego_row_features(ctx_maj, ego_maj, {}, range_m=100.0)[10], 0.0)
        self.assertEqual(cyclist_row_features(ctx_maj, ego_maj, cyc_min, {}, range_m=100.0, horizon_s=10.0)[7], 0.0)

    def test_two_stage_internal_chain_request_distinct_from_tls_link_index(self) -> None:
        # request_index 0/1 vs TLS linkIndex 1/3; bike traverses :J_1_0 (3.0) -> :J_2_0 (5.0).
        xml = _synthetic_priority_net_xml(
            av_state="O",
            av_response="10",
            bike_state="o",
            bike_response="01",
            signalized=True,
            two_stage_bike=True,
            av_link_idx=1,
            bike_link_idx=3,
            phase_states=("rGrr", "rgrG", "rgry", "rrrr"),
        )
        ctx = RowContext.from_topology(parse_net_topology_from_string(xml))
        ego = _make_veh(
            ctx, "av", "A_pre_0", 2.91, speed=6.0, route=("A_far", "A_pre", "A_out"), route_index=1, length=4.5, width=1.8, is_av=True, vclass="passenger"
        )
        cyc_in_1 = _make_veh(ctx, "bk", ":J_1_0", 1.0, speed=4.0)
        cf = cyclist_row_features(ctx, ego, cyc_in_1, {"TL_J": "rgrG"}, range_m=60.0, horizon_s=10.0)
        self.assertEqual(cf[0], 1.0)
        self.assertEqual(cf[1], 1.0)
        self.assertEqual(cf[2], 0.0)
        self.assertEqual(cf[3], 1.0)
        # Remaining chain length = (3.0 - 1.0) + 5.0 = 7.0 m (+ 1.8 bike length).
        self.assertAlmostEqual(float(cf[5]) * 10.0, (7.0 + 1.8) / 4.0, places=4)
        self.assertEqual(cf[7], 1.0)

        # Shared-road fallback when no dedicated bike-only lane exists.
        xml_shared = _synthetic_priority_net_xml(
            av_state="m", av_response="10", bike_state="M", bike_response="00", signalized=False, dedicated_bike=False
        )
        ctx_shared = RowContext.from_topology(parse_net_topology_from_string(xml_shared))
        self.assertIn("J", ctx_shared.conflict_junction_ids)

    def test_multi_tls_kleene_or_validity(self) -> None:
        # One AV link (TL_A:0) conflicts with two bike branches from B_pre (TL_B1:0, TL_B2:0).
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<net version="1.20">
    <edge id=":J_0" function="internal">
        <lane id=":J_0_0" index="0" disallow="tram" speed="13.89" length="6.00" width="3.2" shape="10,0 10,6"/>
    </edge>
    <edge id=":J_1" function="internal">
        <lane id=":J_1_0" index="0" allow="bicycle" speed="5.56" length="8.00" width="1.0" shape="6,3 14,3"/>
    </edge>
    <edge id=":J_2" function="internal">
        <lane id=":J_2_0" index="0" allow="bicycle" speed="5.56" length="8.00" width="1.0" shape="6,3 14,5"/>
    </edge>
    <edge id="A_pre" from="N0" to="J">
        <lane id="A_pre_0" index="0" disallow="tram" speed="13.89" length="20.00" width="3.2" shape="10,-20 10,0"/>
    </edge>
    <edge id="A_out" from="J" to="N2">
        <lane id="A_out_0" index="0" disallow="tram" speed="13.89" length="20.00" width="3.2" shape="10,6 10,26"/>
    </edge>
    <edge id="B_pre" from="M0" to="J">
        <lane id="B_pre_0" index="0" allow="bicycle" speed="5.56" length="15.00" width="1.0" shape="-9,3 6,3"/>
    </edge>
    <edge id="B1_out" from="J" to="M1">
        <lane id="B1_out_0" index="0" allow="bicycle" speed="5.56" length="20.00" width="1.0" shape="14,3 34,3"/>
    </edge>
    <edge id="B2_out" from="J" to="M2">
        <lane id="B2_out_0" index="0" allow="bicycle" speed="5.56" length="20.00" width="1.0" shape="14,5 34,5"/>
    </edge>
    <tlLogic id="TL_A" type="static" programID="0" offset="0">
        <phase duration="10" state="g"/>
    </tlLogic>
    <tlLogic id="TL_B1" type="static" programID="0" offset="0">
        <phase duration="10" state="G"/>
    </tlLogic>
    <tlLogic id="TL_B2" type="static" programID="0" offset="0">
        <phase duration="10" state="r"/>
    </tlLogic>
    <junction id="J" type="traffic_light" x="10" y="3" incLanes="A_pre_0 B_pre_0" intLanes=":J_0_0 :J_1_0 :J_2_0">
        <request index="0" response="110" foes="110" cont="0"/>
        <request index="1" response="001" foes="001" cont="0"/>
        <request index="2" response="001" foes="001" cont="0"/>
    </junction>
    <connection from="A_pre" to="A_out" fromLane="0" toLane="0" via=":J_0_0" tl="TL_A" linkIndex="0" dir="s" state="O"/>
    <connection from=":J_0" to="A_out" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="B_pre" to="B1_out" fromLane="0" toLane="0" via=":J_1_0" tl="TL_B1" linkIndex="0" dir="s" state="o"/>
    <connection from=":J_1" to="B1_out" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="B_pre" to="B2_out" fromLane="0" toLane="0" via=":J_2_0" tl="TL_B2" linkIndex="0" dir="l" state="o"/>
    <connection from=":J_2" to="B2_out" fromLane="0" toLane="0" dir="s" state="M"/>
</net>
"""
        ctx = RowContext.from_topology(parse_net_topology_from_string(xml))
        ego = _make_veh(
            ctx, "av", "A_pre_0", 5.0, speed=6.0, route=("A_pre", "A_out"), route_index=0, length=4.5, width=1.8, is_av=True, vclass="passenger"
        )
        cyc = _make_veh(ctx, "bk", "B_pre_0", 5.0, speed=4.0)

        # True | Unknown = (True, True)
        tls_true_unk = {"TL_A": "g", "TL_B1": "G"}  # TL_B2 missing
        ef_tu = ego_row_features(ctx, ego, tls_true_unk, range_m=60.0)
        cf_tu = cyclist_row_features(ctx, ego, cyc, tls_true_unk, range_m=60.0, horizon_s=10.0)
        self.assertEqual(ef_tu[10], 1.0)
        self.assertEqual(ef_tu[14], 1.0)
        self.assertEqual(cf_tu[7], 1.0)
        self.assertEqual(cf_tu[8], 1.0)

        # False | Unknown = (False, False)
        tls_false_unk = {"TL_A": "g", "TL_B1": "r"}  # TL_B2 missing
        ef_fu = ego_row_features(ctx, ego, tls_false_unk, range_m=60.0)
        cf_fu = cyclist_row_features(ctx, ego, cyc, tls_false_unk, range_m=60.0, horizon_s=10.0)
        self.assertEqual(ef_fu[10], 0.0)
        self.assertEqual(ef_fu[14], 0.0)
        self.assertEqual(cf_fu[7], 0.0)
        self.assertEqual(cf_fu[8], 0.0)

        # False | False = (False, True)
        tls_ff = {"TL_A": "g", "TL_B1": "r", "TL_B2": "r"}
        ef_ff = ego_row_features(ctx, ego, tls_ff, range_m=60.0)
        cf_ff = cyclist_row_features(ctx, ego, cyc, tls_ff, range_m=60.0, horizon_s=10.0)
        self.assertEqual(ef_ff[10], 0.0)
        self.assertEqual(ef_ff[14], 1.0)
        self.assertEqual(cf_ff[7], 0.0)
        self.assertEqual(cf_ff[8], 1.0)

        # Route mutation leaves all 9 cyclist dims unchanged under partial TLS failure.
        cyc.route = ("B_pre", "B2_out")
        cyc.route_index = 0
        np.testing.assert_array_equal(
            cyclist_row_features(ctx, ego, cyc, tls_false_unk, range_m=60.0, horizon_s=10.0),
            cf_fu,
        )


if __name__ == "__main__":
    unittest.main()
