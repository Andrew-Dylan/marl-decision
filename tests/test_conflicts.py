"""Unit tests for Phase 1 §4.1 conflict extraction, route progress, and exposure diagnostics.

Purely headless (zero live SUMO, zero dependency on gitignored archives).
All UTBM South specific node/edge/route identifiers live strictly in this test module.
"""

from __future__ import annotations

import math
from pathlib import Path
import unittest

from marl_decision.envs.conflicts import (
    DEFAULT_EXPOSURE_DISTANCE_M,
    SCHEMA_VERSION,
    classify_tls_pair,
    distance_along_route_to_connection,
    evaluate_exposure_observation,
    evaluate_vehicle_conflict_state,
    extract_conflicts,
    parse_net_topology,
    parse_net_topology_from_string,
    read_conflict_tls_state,
    snapshot_from_mapping,
    snapshot_from_vehicle_state,
    summarize_exposure_and_missed_selection,
    validate_snapshot,
)
from marl_decision.envs.observation import VehicleState
from marl_decision.envs.route_generator import RouteGenerator
from marl_decision.utils.config import load_config


REPO_ROOT = Path(__file__).resolve().parents[1]
SOUTH_NET = REPO_ROOT / "maps" / "utbm_south.net.xml"
SOUTH_CFG = REPO_ROOT / "configs" / "env" / "south_base.yaml"


def _synthetic_xml(
    *,
    phase_states: tuple[str, ...] = ("rGrr", "rgrG", "rgry", "rrrr"),
    foe_0: str = "10",
    foe_3: str = "01",
    av_link_idx: int = 1,
    bike_link_idx: int = 3,
    include_two_stage: bool = False,
    bike_to_edge: str = "B_out",
) -> str:
    """Minimal synthetic net where request index (0/1) != TLS linkIndex."""
    if include_two_stage:
        internal_edges = """
    <edge id=":J_0" function="internal">
        <lane id=":J_0_0" index="0" disallow="tram" speed="13.89" length="4.00" shape="10,0 10,4"/>
    </edge>
    <edge id=":J_1" function="internal">
        <lane id=":J_1_0" index="0" allow="bicycle" speed="5.56" length="3.00" width="1.00" shape="6,5 9,5"/>
    </edge>
    <edge id=":J_2" function="internal">
        <lane id=":J_2_0" index="0" allow="bicycle" speed="5.56" length="5.00" width="1.00" shape="9,5 14,5"/>
    </edge>"""
        int_lanes = ":J_0_0 :J_2_0"
        cont_conn = '<connection from=":J_1" to="{to_e}" fromLane="0" toLane="0" via=":J_2_0" dir="s" state="M"/>\n    <connection from=":J_2" to="{to_e}" fromLane="0" toLane="0" dir="s" state="M"/>'.format(
            to_e=bike_to_edge
        )
        bike_via = ":J_1_0"
    else:
        internal_edges = """
    <edge id=":J_0" function="internal">
        <lane id=":J_0_0" index="0" disallow="tram" speed="13.89" length="10.00" shape="10,0 10,10"/>
    </edge>
    <edge id=":J_1" function="internal">
        <lane id=":J_1_0" index="0" allow="bicycle" speed="5.56" length="10.00" width="1.00" shape="5,5 15,5"/>
    </edge>"""
        int_lanes = ":J_0_0 :J_1_0"
        cont_conn = '<connection from=":J_1" to="{to_e}" fromLane="0" toLane="0" dir="s" state="M"/>'.format(
            to_e=bike_to_edge
        )
        bike_via = ":J_1_0"

    foe_a = foe_0
    foe_b = foe_3
    phases_xml = "\n        ".join(
        f'<phase duration="10" state="{st}"/>' for st in phase_states
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<net version="1.20">
    <edge id=":UP_0" function="internal">
        <lane id=":UP_0_0" index="0" allow="bicycle" speed="5.56" length="2.00" shape="3,5 5,5"/>
    </edge>
    {internal_edges}
    <edge id="A_pre" from="N0" to="N1">
        <lane id="A_pre_0" index="0" disallow="tram" speed="13.89" length="20.00" width="3.2" shape="10,-20 10,0"/>
    </edge>
    <edge id="A_out" from="J" to="N2">
        <lane id="A_out_0" index="0" disallow="tram" speed="13.89" length="30.00" width="3.2" shape="10,10 10,40"/>
    </edge>
    <edge id="B_far" from="M0" to="UP">
        <lane id="B_far_0" index="0" allow="bicycle" speed="5.56" length="15.00" width="1.0" shape="-12,5 3,5"/>
    </edge>
    <edge id="B_pre" from="UP" to="J">
        <lane id="B_pre_0" index="0" allow="bicycle" speed="5.56" length="5.00" width="1.0" shape="5,5 6,5"/>
    </edge>
    <edge id="B_out" from="J" to="M2">
        <lane id="B_out_0" index="0" allow="bicycle" speed="5.56" length="20.00" width="1.0" shape="14,5 34,5"/>
    </edge>
    <tlLogic id="TL_J" type="static" programID="0" offset="0">
        {phases_xml}
    </tlLogic>
    <junction id="UP" type="priority" x="4" y="5" incLanes="B_far_0" intLanes=":UP_0_0">
        <request index="0" response="0" foes="0" cont="0"/>
    </junction>
    <junction id="J" type="traffic_light" x="10" y="5" incLanes="A_pre_0 B_pre_0" intLanes="{int_lanes}">
        <request index="0" response="00" foes="{foe_a}" cont="0"/>
        <request index="1" response="01" foes="{foe_b}" cont="0"/>
    </junction>
    <connection from="B_far" to="B_pre" fromLane="0" toLane="0" via=":UP_0_0" dir="s" state="M"/>
    <connection from=":UP_0" to="B_pre" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="A_pre" to="A_out" fromLane="0" toLane="0" via=":J_0_0" tl="TL_J" linkIndex="{av_link_idx}" dir="s" state="O"/>
    <connection from=":J_0" to="A_out" fromLane="0" toLane="0" dir="s" state="M"/>
    <connection from="B_pre" to="{bike_to_edge}" fromLane="0" toLane="0" via="{bike_via}" tl="TL_J" linkIndex="{bike_link_idx}" dir="s" state="o"/>
    {cont_conn}
</net>
"""


class TestSouthConflictExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cfg = load_config(SOUTH_CFG)
        cls.rg = RouteGenerator.from_env_config(cfg, repo_root=REPO_ROOT)
        cls.topology = parse_net_topology(SOUTH_NET)
        cls.all_result = extract_conflicts(
            cls.topology,
            cls.rg.passenger_routes,
            cls.rg.bicycle_routes,
        )
        cls.result = extract_conflicts(
            cls.topology,
            cls.rg.passenger_routes,
            cls.rg.bicycle_routes,
            tls_phase_buckets=("g/G",),
        )

    def test_south_section1_table_exact(self) -> None:
        self.assertEqual(self.result.schema_version, SCHEMA_VERSION)
        self.assertEqual(self.result.total_av_routes, 12)
        self.assertEqual(self.result.total_bike_routes, 8)
        self.assertEqual(len(self.result.matched_av_route_indices), 6)
        self.assertEqual(len(self.result.matched_bike_route_indices), 5)
        self.assertEqual(self.result.total_conflict_route_pairs, 15)
        self.assertEqual(self.result.unique_route_pairs, 15)

        observed = {
            (
                c.junction_id,
                c.tls.av_link_index,
                c.tls.bike_link_index,
                c.conflict_kind,
            ): (
                c.av_route_indices,
                c.bike_route_indices,
                len(c.route_pairs),
            )
            for c in self.result.conflicts
        }
        expected = {
            ("401529235", 3, 1, "crossing"): ((0, 7, 10), (0, 3, 5), 9),
            ("401529236", 5, 3, "crossing"): ((3, 6, 9), (6,), 3),
            ("401529236", 5, 2, "merging"): ((3, 6, 9), (7,), 3),
        }
        self.assertEqual(observed, expected)

        # Without the g/G phase filter, topological foes extraction also retains
        # signal-protected crossings (e.g. 401529235 6/1 and 401529236 1/3 -> 10/12 AV routes).
        self.assertEqual(len(self.all_result.matched_av_route_indices), 10)
        all_keys = {
            (c.junction_id, c.tls.av_link_index, c.tls.bike_link_index)
            for c in self.all_result.conflicts
        }
        sec1_keys = {(j, a, b) for (j, a, b, _k) in expected}
        self.assertTrue(sec1_keys.issubset(all_keys))
        self.assertIn(("401529235", 6, 1), all_keys)
        self.assertIn(("401529236", 1, 3), all_keys)
        for c in self.all_result.conflicts:
            if (c.junction_id, c.tls.av_link_index, c.tls.bike_link_index) in sec1_keys:
                continue
            tls = self.topology.tls_logics[c.tls.tl_id]
            phase_buckets = {
                classify_tls_pair(ph.state[c.tls.av_link_index], ph.state[c.tls.bike_link_index])
                for ph in tls.phases
            }
            self.assertTrue(phase_buckets.isdisjoint({"g/G", "g/y"}))

    def test_south_zones_and_merging_boundary_metadata(self) -> None:
        by_key = {
            (c.junction_id, c.tls.av_link_index, c.tls.bike_link_index): c
            for c in self.result.conflicts
        }
        cross = by_key[("401529235", 3, 1)]
        self.assertGreaterEqual(len(cross.zone.polygon), 3)
        self.assertEqual(cross.zone.kind, "crossing")
        self.assertEqual(cross.zone.boundary_metadata["boundary_type"], "crossing_intersection_parallelogram")
        self.assertIsNone(cross.zone.boundary_metadata["shared_exit_edge"])
        self.assertIsNotNone(cross.zone.boundary_metadata["intersection_point_xy"])

        merge = by_key[("401529236", 5, 2)]
        self.assertGreaterEqual(len(merge.zone.polygon), 3)
        self.assertEqual(merge.zone.kind, "merging")
        self.assertEqual(merge.zone.boundary_metadata["boundary_type"], "merging_convergence_hull")
        self.assertEqual(merge.zone.boundary_metadata["shared_exit_edge"], "30765041#1")
        self.assertEqual(merge.zone.boundary_metadata["shared_exit_lane"], "30765041#1_0")
        self.assertEqual(merge.zone.boundary_metadata["clearance_mode"], "rear_past_clear_line")
        self.assertEqual(merge.zone.boundary_metadata["upstream_rule"], "first_lateral_overlap_point")
        self.assertEqual(merge.zone.boundary_metadata["downstream_rule"], "shared_exit_edge_entry")
        self.assertEqual(merge.zone.boundary_metadata["downstream_extension_m"], 0.0)
        self.assertIsNotNone(merge.zone.boundary_metadata["merge_point_xy"])

        up_line = merge.zone.boundary_metadata["upstream_entry_line"]
        dn_line = merge.zone.boundary_metadata["downstream_clear_line"]
        exit_dir = merge.zone.boundary_metadata["exit_direction_xy"]
        self.assertIsNotNone(up_line)
        self.assertIsNotNone(dn_line)
        self.assertIsNotNone(exit_dir)
        for seg in (up_line, dn_line):
            self.assertEqual(len(seg), 2)
            for pt in seg:
                self.assertTrue(all(math.isfinite(coord) for coord in pt))
        self.assertNotEqual(up_line, dn_line)
        self.assertAlmostEqual(math.hypot(exit_dir[0], exit_dir[1]), 1.0, places=6)

        exit_lane_shape = self.topology.lanes["30765041#1_0"].shape
        ldx = exit_lane_shape[1][0] - exit_lane_shape[0][0]
        ldy = exit_lane_shape[1][1] - exit_lane_shape[0][1]
        lnorm = math.hypot(ldx, ldy)
        lane_dir = (ldx / lnorm, ldy / lnorm)
        self.assertGreater(exit_dir[0] * lane_dir[0] + exit_dir[1] * lane_dir[1], 0.999999)

        for seg in (up_line, dn_line):
            sx = seg[1][0] - seg[0][0]
            sy = seg[1][1] - seg[0][1]
            self.assertGreater(math.hypot(sx, sy), 1.0)
            self.assertAlmostEqual(sx * exit_dir[0] + sy * exit_dir[1], 0.0, places=4)

        s_up = 0.5 * (up_line[0][0] + up_line[1][0]) * exit_dir[0] + 0.5 * (up_line[0][1] + up_line[1][1]) * exit_dir[1]
        s_dn = 0.5 * (dn_line[0][0] + dn_line[1][0]) * exit_dir[0] + 0.5 * (dn_line[0][1] + dn_line[1][1]) * exit_dir[1]
        self.assertGreater(s_dn - s_up, 0.5)
        for vx, vy in merge.zone.polygon:
            s_v = vx * exit_dir[0] + vy * exit_dir[1]
            self.assertGreaterEqual(s_v, s_up - 1e-4)
            self.assertLessEqual(s_v, s_dn + 1e-4)

    def test_south_distance_65_76_and_mid_internal_link(self) -> None:
        # 30747223#13 (52.55) -> :5496253479_0 (0.30) -> 30747223#14 (12.91) = 65.76 m
        route = ("30747223#13", "30747223#14", "30747223#15")
        d_start = distance_along_route_to_connection(
            route,
            "30747223#14",
            "30747223#15",
            self.topology,
            lane_id="30747223#13_0",
            lane_pos=0.0,
            lane_length=52.55,
            route_index=0,
        )
        self.assertAlmostEqual(d_start, 65.76, places=6)

        d_mid_edge = distance_along_route_to_connection(
            route,
            "30747223#14",
            "30747223#15",
            self.topology,
            lane_id="30747223#13_0",
            lane_pos=12.55,
            lane_length=52.55,
            route_index=0,
        )
        self.assertAlmostEqual(d_mid_edge, 53.21, places=6)

        # Inside :5496253479_0_0 (len 0.30) at pos 0.12 -> remaining 0.18 + 12.91 = 13.09 m
        d_mid_internal = distance_along_route_to_connection(
            route,
            "30747223#14",
            "30747223#15",
            self.topology,
            lane_id=":5496253479_0_0",
            lane_pos=0.12,
            lane_length=0.30,
            route_index=0,
        )
        self.assertAlmostEqual(d_mid_internal, 13.09, places=6)

    def test_south_foes_vs_tls_real_inconsistencies_surfaced(self) -> None:
        # In utbm_south.net.xml, junction 401529235 link 4 has foes={1,2,5,6} while phase 0
        # ("rrrGGGG") sets 4,5,6 all to 'G', and 401529236 link 6 has foes={0,1,3,4} while
        # phase 0 ("GGrrrGG") sets 0,1,6 all to 'G'. Meanwhile the §1 pairs (3/1, 5/3, 5/2)
        # have zero errors.
        both_G = [d for d in self.topology.diagnostics if d.code == "foes_both_protected_green"]
        self.assertGreaterEqual(len(both_G), 1)
        jids_with_both_G = {d.junction_id for d in both_G}
        self.assertIn("401529235", jids_with_both_G)
        self.assertIn("401529236", jids_with_both_G)
        for c in self.all_result.conflicts:
            self.assertEqual(
                [d for d in c.diagnostics if d.code == "foes_both_protected_green"],
                [],
            )


class TestSyntheticTopologyAndValidation(unittest.TestCase):
    def test_request_index_distinct_from_tls_link_index_and_two_stage_chain(self) -> None:
        xml = _synthetic_xml(
            phase_states=("rGrr", "rgrG", "rgry", "rrrr"),
            foe_0="10",
            foe_3="01",
            av_link_idx=1,
            bike_link_idx=3,
            include_two_stage=True,
        )
        topo = parse_net_topology_from_string(xml)
        self.assertEqual(
            [d for d in topo.diagnostics if d.severity == "error"],
            [],
        )
        res = extract_conflicts(
            topo,
            av_routes=[("A_pre", "A_out")],
            bike_routes=[("B_far", "B_pre", "B_out")],
        )
        self.assertEqual(len(res.conflicts), 1)
        c = res.conflicts[0]
        # Request indices are 0 and 1; TLS linkIndex values are 1 and 3!
        self.assertEqual(c.tls.av_request_index, 0)
        self.assertEqual(c.tls.bike_request_index, 1)
        self.assertEqual(c.tls.av_link_index, 1)
        self.assertEqual(c.tls.bike_link_index, 3)
        self.assertEqual(c.bike_connection.via_chain, (":J_1_0", ":J_2_0"))
        self.assertAlmostEqual(c.bike_connection.length_m, 8.0, places=6)

        # Upstream internal link :UP_0_0 (len 2.0) at pos 0.5 -> rem 1.5 + B_pre (5.0) = 6.5 m
        d_up = distance_along_route_to_connection(
            ("B_far", "B_pre", "B_out"),
            "B_pre",
            "B_out",
            topo,
            lane_id=":UP_0_0",
            lane_pos=0.5,
            lane_length=2.0,
            route_index=0,
        )
        self.assertAlmostEqual(d_up, 6.5, places=6)

        # Inside first hop :J_1_0 of the target 2-stage connection (len 3.0 + 5.0 = 8.0 m)
        d_in = distance_along_route_to_connection(
            ("B_far", "B_pre", "B_out"),
            "B_pre",
            "B_out",
            topo,
            lane_id=":J_1_0",
            lane_pos=1.2,
            lane_length=3.0,
            route_index=1,
        )
        self.assertAlmostEqual(d_in, 0.0, places=6)
        snap_in = validate_snapshot(
            "bike_2stage",
            lane_id=":J_1_0",
            lane_pos=1.2,
            lane_length=3.0,
            route=("B_far", "B_pre", "B_out"),
            route_index=1,
            topology=topo,
        )
        st_in = evaluate_vehicle_conflict_state(snap_in, c, topo, side="bike")
        self.assertEqual(st_in.route_progress, "inside")
        self.assertAlmostEqual(st_in.dist_to_connection_entry_m, 0.0, places=6)
        self.assertAlmostEqual(st_in.dist_to_connection_exit_m, 6.8, places=6)

    def test_foes_phase_mismatch_and_asymmetry_detected(self) -> None:
        # Both request 0 (linkIndex 1) and request 1 (linkIndex 3) are 'G' while mutual foes.
        xml_bad = _synthetic_xml(
            phase_states=("rGrG",),
            foe_0="10",
            foe_3="00",  # also asymmetric!
            av_link_idx=1,
            bike_link_idx=3,
        )
        topo = parse_net_topology_from_string(xml_bad)
        codes = {d.code for d in topo.diagnostics}
        self.assertIn("foes_both_protected_green", codes)
        self.assertIn("asymmetric_foes", codes)
        with self.assertRaises(ValueError):
            extract_conflicts(
                topo,
                av_routes=[("A_pre", "A_out")],
                bike_routes=[("B_far", "B_pre", "B_out")],
                strict=True,
            )

    def test_phase_state_length_mismatch_detected(self) -> None:
        xml_short = _synthetic_xml(
            phase_states=("rG",),
            foe_0="10",
            foe_3="01",
            av_link_idx=1,
            bike_link_idx=3,
        )
        topo = parse_net_topology_from_string(xml_short)
        self.assertIn("phase_state_length_mismatch", {d.code for d in topo.diagnostics})


class TestSnapshotProgressAndOccupancy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.topo = parse_net_topology(SOUTH_NET)
        cfg = load_config(SOUTH_CFG)
        cls.rg = RouteGenerator.from_env_config(cfg, repo_root=REPO_ROOT)
        cls.res = extract_conflicts(cls.topo, cls.rg.passenger_routes, cls.rg.bicycle_routes)
        cls.conflict_401529236_cross = next(
            c
            for c in cls.res.conflicts
            if c.junction_id == "401529236"
            and c.tls.av_link_index == 5
            and c.tls.bike_link_index == 3
        )

    def test_placeholder_snapshot_rejected(self) -> None:
        # Mirrors observation.py#L1127 simplified cyclist fields: lane_pos=0.0, lane_length=1.0, route=()
        fake_veh = VehicleState(
            veh_id="bike_fake",
            x=1050.0,
            y=5020.5,
            speed=3.0,
            angle_deg=90.0,
            vclass="bicycle",
            is_av=False,
            road_id="30747223#14",
            lane_id="30747223#14_0",
            lane_pos=0.0,
            lane_length=1.0,
            route=(),
            route_index=0,
            length=1.8,
            width=0.6,
        )
        snap = snapshot_from_vehicle_state(fake_veh, topology=self.topo)
        self.assertTrue(snap.placeholder_suspected)
        self.assertIn("route", snap.missing_fields)
        self.assertIn("lane_length", snap.invalid_fields)
        self.assertFalse(snap.is_route_snapshot_valid)

        st = evaluate_vehicle_conflict_state(
            snap, self.conflict_401529236_cross, self.topo, side="bike"
        )
        self.assertEqual(st.route_progress, "unknown")
        self.assertIsNone(st.dist_to_connection_entry_m)
        self.assertTrue(st.placeholder_suspected)

    def test_route_exclusion_and_progress_states(self) -> None:
        c = self.conflict_401529236_cross
        # Route does NOT traverse 30747223#14 -> 30747223#15 (e.g., turns onto 30765041#1 instead).
        excluded_snap = snapshot_from_mapping(
            {
                "veh_id": "bike_turn",
                "lane_id": "30747223#14_0",
                "lane_pos": 5.0,
                "lane_length": 12.91,
                "route": ("30747223#13", "30747223#14", "30765041#1"),
                "route_index": 1,
                "length": 1.8,
                "width": 0.6,
            },
            topology=self.topo,
        )
        st_excl = evaluate_vehicle_conflict_state(excluded_snap, c, self.topo, side="bike")
        self.assertFalse(st_excl.route_contains_connection)
        self.assertEqual(st_excl.route_progress, "unknown")
        self.assertEqual(st_excl.reason, "route_missing_target_connection")

        # Approaching on upstream edge 30747223#13 (no 2D geometry -> body_occupancy unknown)
        app_snap = validate_snapshot(
            "bike_app",
            lane_id="30747223#13_0",
            lane_pos=0.0,
            lane_length=52.55,
            route=("30747223#13", "30747223#14", "30747223#15"),
            route_index=0,
            length=1.8,
            topology=self.topo,
        )
        st_app = evaluate_vehicle_conflict_state(app_snap, c, self.topo, side="bike")
        self.assertTrue(st_app.route_contains_connection)
        self.assertEqual(st_app.route_progress, "approaching")
        self.assertAlmostEqual(st_app.dist_to_connection_entry_m, 65.76, places=6)
        self.assertEqual(st_app.body_occupancy, "unknown")
        self.assertEqual(st_app.occupancy_source, "missing_geometry")

        # Inside target internal link :401529236_3_0 (len 9.57)
        in_snap = validate_snapshot(
            "bike_in",
            lane_id=":401529236_3_0",
            lane_pos=4.0,
            lane_length=9.57,
            route=("30747223#13", "30747223#14", "30747223#15"),
            route_index=1,
            topology=self.topo,
        )
        st_in = evaluate_vehicle_conflict_state(in_snap, c, self.topo, side="bike")
        self.assertEqual(st_in.route_progress, "inside")
        self.assertAlmostEqual(st_in.dist_to_connection_entry_m, 0.0, places=6)
        self.assertAlmostEqual(st_in.dist_to_connection_exit_m, 5.57, places=6)
        self.assertEqual(st_in.body_occupancy, "unknown")
        self.assertEqual(st_in.occupancy_source, "missing_length")

        # Passed on downstream edge 30747223#15
        pass_snap = validate_snapshot(
            "bike_pass",
            lane_id="30747223#15_0",
            lane_pos=10.0,
            lane_length=12.11,
            route=("30747223#13", "30747223#14", "30747223#15"),
            route_index=2,
            length=1.8,
            topology=self.topo,
        )
        st_pass = evaluate_vehicle_conflict_state(pass_snap, c, self.topo, side="bike")
        self.assertEqual(st_pass.route_progress, "passed")
        self.assertIsNone(st_pass.dist_to_connection_entry_m)
        self.assertAlmostEqual(st_pass.dist_past_connection_exit_m, 10.0, places=6)

    def test_head_past_exit_while_tail_still_inside_zone(self) -> None:
        # Use synthetic orthogonal crossing at (10, 5): AV width 3.2 (x in [8.4, 11.6]),
        # bike width 1.0 (y in [4.5, 5.5]). AV moves +y along :J_0_0 (y=0..10).
        xml = _synthetic_xml(phase_states=("rgrG",), av_link_idx=1, bike_link_idx=3)
        topo = parse_net_topology_from_string(xml)
        c = extract_conflicts(topo, [("A_pre", "A_out")], [("B_far", "B_pre", "B_out")]).conflicts[0]
        # Set A_out lane_pos=0.5 -> head y=10.5; length=5.5 -> center y=7.75, tail y=5.0 (inside zone!).
        av_snap = validate_snapshot(
            "av_long",
            lane_id="A_out_0",
            lane_pos=0.5,
            lane_length=30.0,
            route=("A_pre", "A_out"),
            route_index=1,
            x=10.0,
            y=7.75,
            heading_rad=math.pi * 0.5,  # +y
            length=5.5,
            width=2.0,
            topology=topo,
        )
        st = evaluate_vehicle_conflict_state(av_snap, c, topo, side="av")
        self.assertEqual(st.route_progress, "passed")
        self.assertEqual(st.body_occupancy, "occupied")
        self.assertEqual(st.occupancy_source, "obb_2d_polygon")
        self.assertFalse(st.head_in_zone)
        self.assertTrue(st.tail_in_zone)
        self.assertTrue(st.polygon_intersects_zone)
        self.assertTrue(st.head_past_exit)
        self.assertTrue(st.tail_overhangs_zone)
        self.assertEqual(st.along_route_body_occupancy, "occupied")

    def test_sumo_angle_deg_conversion_in_adapter(self) -> None:
        # SUMO angle_deg=90 (East, +x) -> math heading_rad=0.0
        veh = VehicleState(
            veh_id="av_east",
            x=0.0,
            y=0.0,
            speed=5.0,
            angle_deg=90.0,
            is_av=True,
            lane_id="A_pre_0",
            lane_pos=1.0,
            lane_length=20.0,
            route=("A_pre", "A_out"),
            route_index=0,
            length=4.5,
            width=1.8,
        )
        snap = snapshot_from_vehicle_state(veh)
        self.assertAlmostEqual(snap.heading_rad, 0.0, places=6)


class TestTLSClassificationAndExposureDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.topo = parse_net_topology(SOUTH_NET)
        cfg = load_config(SOUTH_CFG)
        cls.rg = RouteGenerator.from_env_config(cfg, repo_root=REPO_ROOT)
        cls.res = extract_conflicts(
            cls.topo,
            cls.rg.passenger_routes,
            cls.rg.bicycle_routes,
            tls_phase_buckets=("g/G",),
        )
        cls.c_235 = next(
            c
            for c in cls.res.conflicts
            if c.junction_id == "401529235"
            and c.tls.av_link_index == 3
            and c.tls.bike_link_index == 1
        )
        cls.c_236_cross = next(
            c
            for c in cls.res.conflicts
            if c.junction_id == "401529236"
            and c.tls.av_link_index == 5
            and c.tls.bike_link_index == 3
        )
        cls.c_236_merge = next(
            c
            for c in cls.res.conflicts
            if c.junction_id == "401529236"
            and c.tls.av_link_index == 5
            and c.tls.bike_link_index == 2
        )

    def test_tls_phase_buckets_and_upstream_node_isolation(self) -> None:
        self.assertEqual(classify_tls_pair("g", "G"), "g/G")
        self.assertEqual(classify_tls_pair("g", "y"), "g/y")
        self.assertEqual(classify_tls_pair("G", "r"), "other")
        self.assertEqual(classify_tls_pair("r", "r"), "other")
        self.assertEqual(classify_tls_pair("g", "?"), "unknown")
        self.assertEqual(classify_tls_pair(None, "G"), "unknown")

        # Upstream node 5496253482 shows 'rr', while target 401529235 is 'GGGggrr' (3='g', 1='G')
        # and target 401529236 is 'rryyygg' (5='g', 3='y', 2='y').
        live_tls = {
            "5496253482": "rr",
            "401529235": "GGGggrr",
            "401529236": "rryyygg",
        }
        s235 = read_conflict_tls_state(self.c_235, live_tls)
        self.assertEqual(s235.av_char, "g")
        self.assertEqual(s235.bike_char, "G")
        self.assertEqual(s235.bucket, "g/G")

        s236 = read_conflict_tls_state(self.c_236_cross, live_tls)
        self.assertEqual(s236.av_char, "g")
        self.assertEqual(s236.bike_char, "y")
        self.assertEqual(s236.bucket, "g/y")

        # Missing target node must be 'unknown' even if upstream node is present.
        s_missing = read_conflict_tls_state(self.c_235, {"5496253482": "GG"})
        self.assertEqual(s_missing.bucket, "unknown")
        self.assertIsNone(s_missing.av_char)
        self.assertIsNone(s_missing.bike_char)

        # 'other' bucket
        s_other = read_conflict_tls_state(self.c_235, {"401529235": "rrrGGGG"})
        self.assertEqual(s_other.av_char, "G")
        self.assertEqual(s_other.bike_char, "r")
        self.assertEqual(s_other.bucket, "other")

    def test_exposure_window_dedup_overlap_and_zero_denominator_rates(self) -> None:
        self.assertEqual(DEFAULT_EXPOSURE_DISTANCE_M, 35.0)
        av_route_236 = self.rg.passenger_routes[3].edges
        bike_cross_route = self.rg.bicycle_routes[6].edges
        bike_merge_route = self.rg.bicycle_routes[7].edges

        av_edge_idx = next(
            i for i in range(len(av_route_236) - 1) if av_route_236[i] == "30765041#0"
        )
        # Put AV on 30765041#0 (len 0.20) at pos 0.0 -> approaching 0.20 m (<= 35 m)
        av_app = validate_snapshot(
            "av_0",
            lane_id="30765041#0_0",
            lane_pos=0.0,
            lane_length=0.20,
            route=av_route_236,
            route_index=av_edge_idx,
            topology=self.topo,
        )
        # Bike A (crossing) on 30747223#14 (len 12.91) at pos 2.91 -> approaching 10.0 m
        b_cross_app = validate_snapshot(
            "bike_c",
            lane_id="30747223#14_0",
            lane_pos=2.91,
            lane_length=12.91,
            route=bike_cross_route,
            route_index=bike_cross_route.index("30747223#14"),
            topology=self.topo,
        )
        # Bike B (merging) ALREADY INSIDE :401529236_2_0 (len 3.65)
        b_merge_in = validate_snapshot(
            "bike_m",
            lane_id=":401529236_2_0",
            lane_pos=1.0,
            lane_length=3.65,
            route=bike_merge_route,
            route_index=bike_merge_route.index("30747223#14"),
            topology=self.topo,
        )
        # Bike C (crossing) > 35 m away on 30747223#13 (dist = 65.76 m) -> excluded by 35 m window
        b_far = validate_snapshot(
            "bike_far",
            lane_id="30747223#13_0",
            lane_pos=0.0,
            lane_length=52.55,
            route=bike_cross_route,
            route_index=bike_cross_route.index("30747223#13"),
            topology=self.topo,
        )

        tls_gG = {"401529236": "rrGGGgg"}
        tls_gy = {"401529236": "rryyygg"}

        obs = [
            # Episode 1, decision step 10, av_0 sees TWO qualifying bikes (crossing selected, merging missed)
            evaluate_exposure_observation(
                episode_id="ep1",
                decision_step=10,
                av_snapshot=av_app,
                bike_snapshot=b_cross_app,
                conflict=self.c_236_cross,
                topology=self.topo,
                live_tls_states=tls_gG,
                selected=True,
            ),
            evaluate_exposure_observation(
                episode_id="ep1",
                decision_step=10,
                av_snapshot=av_app,
                bike_snapshot=b_merge_in,
                conflict=self.c_236_merge,
                topology=self.topo,
                live_tls_states=tls_gG,
                selected=False,
            ),
            # Same decision, far bike (> 35 m) -> ignored
            evaluate_exposure_observation(
                episode_id="ep1",
                decision_step=10,
                av_snapshot=av_app,
                bike_snapshot=b_far,
                conflict=self.c_236_cross,
                topology=self.topo,
                live_tls_states=tls_gG,
                selected=False,
            ),
            # Episode 2, decision step 5, av_0 under g/y (not in g/G filter, tracked in bucket counts)
            evaluate_exposure_observation(
                episode_id="ep2",
                decision_step=5,
                av_snapshot=av_app,
                bike_snapshot=b_cross_app,
                conflict=self.c_236_cross,
                topology=self.topo,
                live_tls_states=tls_gy,
                selected=False,
            ),
        ]

        summary = summarize_exposure_and_missed_selection(
            obs, distance_window_m=35.0, tls_buckets=("g/G",)
        )
        # Approaching-only: only bike_c qualifies (bike_m is inside, bike_far > 35 m, ep2 is g/y).
        app = summary.approaching
        self.assertEqual(app.overall.qualifying_instances, 1)
        self.assertEqual(app.overall.missed_instances, 0)
        self.assertAlmostEqual(app.overall.instance_missed_rate, 0.0, places=6)
        self.assertEqual(app.overall.qualifying_decisions, 1)
        self.assertEqual(app.overall.missed_decisions, 0)
        self.assertEqual(app.overall.qualifying_episodes, 1)
        self.assertEqual(app.by_kind["merging"].qualifying_instances, 0)
        self.assertIsNone(app.by_kind["merging"].instance_missed_rate)
        self.assertIsNone(app.by_kind["merging"].decision_missed_rate)
        self.assertIsNone(app.by_kind["merging"].episode_missed_rate)
        self.assertEqual(app.by_tls_bucket_records["g/y"], 1)

        # Approaching-or-inside: BOTH bike_c (crossing, selected) and bike_m (merging, missed) qualify.
        # Decision ep1/10/av_0 MUST be counted AT MOST ONCE at the decision level (1/1 missed)!
        both = summary.approaching_or_inside
        self.assertEqual(both.overall.qualifying_instances, 2)
        self.assertEqual(both.overall.missed_instances, 1)
        self.assertAlmostEqual(both.overall.instance_missed_rate, 0.5, places=6)
        self.assertEqual(both.overall.qualifying_decisions, 1)
        self.assertEqual(both.overall.missed_decisions, 1)
        self.assertAlmostEqual(both.overall.decision_missed_rate, 1.0, places=6)
        self.assertEqual(both.overall.qualifying_episodes, 1)
        self.assertEqual(both.overall.missed_episodes, 1)
        self.assertAlmostEqual(both.overall.episode_missed_rate, 1.0, places=6)

        # Crossing and merging overlap at the decision/episode level!
        self.assertEqual(both.by_kind["crossing"].qualifying_decisions, 1)
        self.assertEqual(both.by_kind["crossing"].missed_decisions, 0)
        self.assertEqual(both.by_kind["merging"].qualifying_decisions, 1)
        self.assertEqual(both.by_kind["merging"].missed_decisions, 1)

        # Empty input -> all rates strictly None (never 0.0).
        empty = summarize_exposure_and_missed_selection([], distance_window_m=35.0)
        self.assertIsNone(empty.approaching.overall.instance_missed_rate)
        self.assertIsNone(empty.approaching.overall.decision_missed_rate)
        self.assertIsNone(empty.approaching.overall.episode_missed_rate)
        self.assertIsNone(empty.approaching_or_inside.overall.instance_missed_rate)

    def test_multi_env_and_multi_run_identity_isolation(self) -> None:
        av_route_236 = self.rg.passenger_routes[3].edges
        bike_cross_route = self.rg.bicycle_routes[6].edges
        av_snap = validate_snapshot(
            "av_0",
            lane_id="30765041#0_0",
            lane_pos=0.0,
            lane_length=0.20,
            route=av_route_236,
            route_index=next(
                i for i in range(len(av_route_236) - 1) if av_route_236[i] == "30765041#0"
            ),
            topology=self.topo,
        )
        bike_snap = validate_snapshot(
            "bike_c",
            lane_id="30747223#14_0",
            lane_pos=2.91,
            lane_length=12.91,
            route=bike_cross_route,
            route_index=bike_cross_route.index("30747223#14"),
            topology=self.topo,
        )
        tls_gG = {"401529236": "rrGGGgg"}

        # Two environments, same run_id, identical (episode_id, decision_step, av_id, bike_id).
        multi_env_obs = [
            evaluate_exposure_observation(
                run_id="run_a",
                env_id="env_0",
                episode_id="ep_shared",
                decision_step=7,
                av_snapshot=av_snap,
                bike_snapshot=bike_snap,
                conflict=self.c_236_cross,
                topology=self.topo,
                live_tls_states=tls_gG,
                selected=False,
            ),
            evaluate_exposure_observation(
                run_id="run_a",
                env_id="env_1",
                episode_id="ep_shared",
                decision_step=7,
                av_snapshot=av_snap,
                bike_snapshot=bike_snap,
                conflict=self.c_236_cross,
                topology=self.topo,
                live_tls_states=tls_gG,
                selected=True,
            ),
        ]
        # Two runs, same env_id, identical (episode_id, decision_step, av_id, bike_id).
        multi_run_obs = [
            evaluate_exposure_observation(
                run_id="run_a",
                env_id="env_0",
                episode_id="ep_shared",
                decision_step=7,
                av_snapshot=av_snap,
                bike_snapshot=bike_snap,
                conflict=self.c_236_cross,
                topology=self.topo,
                live_tls_states=tls_gG,
                selected=False,
            ),
            evaluate_exposure_observation(
                run_id="run_b",
                env_id="env_0",
                episode_id="ep_shared",
                decision_step=7,
                av_snapshot=av_snap,
                bike_snapshot=bike_snap,
                conflict=self.c_236_cross,
                topology=self.topo,
                live_tls_states=tls_gG,
                selected=True,
            ),
        ]
        for obs_pair in (multi_env_obs, multi_run_obs):
            summary = summarize_exposure_and_missed_selection(
                obs_pair, distance_window_m=35.0, tls_buckets=("g/G",)
            )
            for mode_summary in (summary.approaching, summary.approaching_or_inside):
                for rates in (mode_summary.overall, mode_summary.by_kind["crossing"]):
                    self.assertEqual(rates.qualifying_records, 2)
                    self.assertEqual(rates.qualifying_instances, 2)
                    self.assertEqual(rates.missed_instances, 1)
                    self.assertAlmostEqual(rates.instance_missed_rate, 0.5, places=6)
                    self.assertEqual(rates.qualifying_decisions, 2)
                    self.assertEqual(rates.missed_decisions, 1)
                    self.assertAlmostEqual(rates.decision_missed_rate, 0.5, places=6)
                    self.assertEqual(rates.qualifying_episodes, 2)
                    self.assertEqual(rates.missed_episodes, 1)
                    self.assertAlmostEqual(rates.episode_missed_rate, 0.5, places=6)
                self.assertEqual(mode_summary.by_tls_bucket_records["g/G"], 2)
                self.assertEqual(mode_summary.by_tls_bucket_instances["g/G"], 2)
                self.assertEqual(mode_summary.by_tls_bucket_decisions["g/G"], 2)
                self.assertEqual(mode_summary.by_tls_bucket_episodes["g/G"], 2)

        # Empty run_id / env_id must fail loudly.
        with self.assertRaises(ValueError):
            evaluate_exposure_observation(
                run_id="",
                env_id="env_0",
                episode_id="ep_shared",
                decision_step=7,
                av_snapshot=av_snap,
                bike_snapshot=bike_snap,
                conflict=self.c_236_cross,
                topology=self.topo,
                live_tls_states=tls_gG,
                selected=True,
            )
        with self.assertRaises(ValueError):
            evaluate_exposure_observation(
                run_id="run_a",
                env_id="   ",
                episode_id="ep_shared",
                decision_step=7,
                av_snapshot=av_snap,
                bike_snapshot=bike_snap,
                conflict=self.c_236_cross,
                topology=self.topo,
                live_tls_states=tls_gG,
                selected=True,
            )


if __name__ == "__main__":
    unittest.main()
