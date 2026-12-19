"""Fast headless unit tests for Phase 1 §4.2 event metrics (src/marl_decision/envs/events.py)."""

from __future__ import annotations

import math
import sys
import unittest

from marl_decision.envs.events import (
    JERK_UNIT,
    LEGACY_REWARD_SMOOTH_UNIT,
    QUANTILE_METHOD,
    SCHEMA_VERSION,
    TTC_MODEL_ID,
    EpisodeEventReport,
    EventWindowRecord,
    MergingBoundary,
    MetricInvariantError,
    OBB2D,
    OBBKinematics,
    OBBSample,
    OccupancyInterval,
    OccupancySample,
    PETMatchingConfig,
    PhaseCompleteness,
    SmoothnessConfig,
    SpeedSample,
    TTCAccumulator,
    TTCConfig,
    ZoneClearanceEvent,
    ZoneSpec,
    aggregate_episode_reports,
    aggregate_smoothness,
    build_pet_summary,
    combine_ttc_summaries,
    compute_episode_smoothness,
    compute_quantile,
    compute_swept_obb_ttc,
    evaluate_zone_occupancy,
    extract_occupancy_intervals_from_obbs,
    extract_occupancy_intervals_from_samples,
    match_zone_pet_events,
    obb_intersects_polygon,
    partition_pet_events_by_phase,
    sumo_angle_deg_to_math_heading_rad,
    summarize_pet_events,
    validate_ratio,
    zone_from_mapping,
)


def _rect(x0: float, y0: float, x1: float, y1: float) -> tuple[tuple[float, float], ...]:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


class TestPETGeometryAndZones(unittest.TestCase):
    def test_obb_polygon_intersection_cases(self) -> None:
        sq = _rect(0.0, 0.0, 4.0, 4.0)
        # Clear miss
        self.assertFalse(obb_intersects_polygon((-5.0, 2.0, 0.0, 4.0, 2.0), sq))
        # Boundary touch (front bumper exactly at x=0)
        self.assertTrue(obb_intersects_polygon((-2.0, 2.0, 0.0, 4.0, 2.0), sq))
        # OBB fully inside polygon
        self.assertTrue(obb_intersects_polygon((2.0, 2.0, 0.3, 1.0, 0.5), sq))
        # Polygon fully inside huge OBB
        self.assertTrue(obb_intersects_polygon((2.0, 2.0, 0.0, 20.0, 20.0), sq))
        # Rotated 45 deg corner clipping into square
        self.assertTrue(obb_intersects_polygon((-1.2, 2.0, math.pi / 4.0, 4.0, 1.0), sq))
        # Concave L-shape: notch is (2..6, 2..6)
        l_poly = ((0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (2.0, 2.0), (2.0, 6.0), (0.0, 6.0))
        self.assertFalse(obb_intersects_polygon((4.0, 4.0, 0.0, 2.0, 2.0), l_poly))
        self.assertTrue(obb_intersects_polygon((2.6, 4.0, 0.0, 2.0, 1.0), l_poly))

    def test_heading_conventions_match_sumo_conversion(self) -> None:
        poly = _rect(1.0, -0.5, 3.0, 0.5)
        # SUMO angle_deg=90 means East (+x), equivalent to math heading 0 rad.
        h_math = sumo_angle_deg_to_math_heading_rad(90.0)
        self.assertAlmostEqual(h_math, 0.0, places=12)
        obb_math = OBB2D(x=0.0, y=0.0, heading_rad=h_math, length=4.0, width=1.0, heading_convention="math_ccw")
        obb_sumo = OBB2D(x=0.0, y=0.0, heading_rad=math.radians(90.0), length=4.0, width=1.0, heading_convention="sumo_cw_north")
        self.assertTrue(obb_intersects_polygon(obb_math, poly))
        self.assertTrue(obb_intersects_polygon(obb_sumo, poly))
        # Pointing North (SUMO 0 deg / math pi/2) with length 4, width 1 stays within x in [-0.5, 0.5]
        obb_n_math = OBB2D(x=0.0, y=0.0, heading_rad=math.pi / 2.0, length=4.0, width=1.0, heading_convention="math_ccw")
        obb_n_sumo = OBB2D(x=0.0, y=0.0, heading_rad=0.0, length=4.0, width=1.0, heading_convention="sumo_cw_north")
        self.assertFalse(obb_intersects_polygon(obb_n_math, poly))
        self.assertFalse(obb_intersects_polygon(obb_n_sumo, poly))

    def test_merging_zone_boundary_differs_from_crossing_zone(self) -> None:
        poly = _rect(0.0, -2.0, 6.0, 2.0)
        crossing = ZoneSpec(zone_id="z_cross", kind="crossing", polygon=poly)
        merging = ZoneSpec(
            zone_id="z_merge",
            kind="merging",
            polygon=poly,
            merging_boundary=MergingBoundary(
                upstream_entry_line=((0.0, -2.0), (0.0, 2.0)),
                downstream_clear_line=((10.0, -2.0), (10.0, 2.0)),
                clearance_mode="entry_to_clear_line",
            ),
        )
        self.assertNotEqual(crossing.boundary_semantics, merging.boundary_semantics)

        # Vehicle (length 4, hl=2) drives East from x=-3 to x=13
        poses = [
            OBBSample(0.0, OBB2D(-3.0, 0.0, 0.0, 4.0, 1.8)),  # front -1 (outside)
            OBBSample(1.0, OBB2D(-1.0, 0.0, 0.0, 4.0, 1.8)),  # front +1 (enters both)
            OBBSample(2.0, OBB2D(9.0, 0.0, 0.0, 4.0, 1.8)),   # rear +7 (past poly x=6, before merge clear x=10)
            OBBSample(3.0, OBB2D(12.1, 0.0, 0.0, 4.0, 1.8)),  # rear +10.1 (past merge clear x=10)
        ]
        iv_cross = extract_occupancy_intervals_from_obbs(crossing, "av_0", poses)
        iv_merge = extract_occupancy_intervals_from_obbs(merging, "av_0", poses)
        self.assertEqual(len(iv_cross), 1)
        self.assertEqual(len(iv_merge), 1)
        self.assertEqual((iv_cross[0].entry_time, iv_cross[0].clear_time), (1.0, 2.0))
        self.assertEqual((iv_merge[0].entry_time, iv_merge[0].clear_time), (1.0, 3.0))

        # Validation guards against conflating crossing and merging semantics
        with self.assertRaises(MetricInvariantError):
            ZoneSpec(
                zone_id="bad_cross",
                kind="crossing",
                polygon=poly,
                merging_boundary=merging.merging_boundary,
            )
        with self.assertRaises(MetricInvariantError):
            ZoneSpec(zone_id="bad_merge", kind="merging", polygon=poly)

    def test_zone_from_mapping_accepts_conflicts_boundary_metadata(self) -> None:
        conflicts_style = {
            "zone_id": "z_from_conflicts",
            "junction_id": "j1",
            "kind": "merging",
            "polygon": [(0.0, -2.0), (10.0, -2.0), (10.0, 2.0), (0.0, 2.0)],
            "center_xy": (5.0, 0.0),
            "boundary_metadata": {
                "boundary_type": "shared_exit_taper",
                "downstream_extension_m": 4.0,
                "shared_exit_edge": "e_out",
            },
        }
        zone = zone_from_mapping(conflicts_style)
        self.assertEqual(zone.kind, "merging")
        self.assertEqual(zone.boundary_semantics, "merging_shared_exit_taper")
        self.assertEqual(zone.boundary_metadata["downstream_extension_m"], 4.0)
        self.assertTrue(evaluate_zone_occupancy(zone, OBB2D(8.0, 0.0, 0.0, 4.0, 1.8)))

        # P1-02: concrete MergingBoundary from conflicts.py boundary_metadata keeps head-past-clear
        # with rear bumper still inside OCCUPIED until all 4 corners clear downstream_clear_line.
        conflicts_p102 = {
            "zone_id": "z_merge_p102",
            "junction_id": "j_m",
            "kind": "merging",
            "polygon": [(0.0, -2.0), (6.0, -2.0), (6.0, 2.0), (0.0, 2.0)],
            "center_xy": (3.0, 0.0),
            "boundary_metadata": {
                "boundary_type": "merging_convergence_hull",
                "upstream_entry_line": ((0.0, -2.0), (0.0, 2.0)),
                "downstream_clear_line": ((10.0, -2.0), (10.0, 2.0)),
                "exit_direction_xy": (1.0, 0.0),
                "clearance_mode": "rear_past_clear_line",
                "shared_exit_edge": "e_out",
                "shared_exit_lane": "e_out_0",
            },
        }
        mzone = zone_from_mapping(conflicts_p102)
        self.assertIsNotNone(mzone.merging_boundary)
        assert mzone.merging_boundary is not None
        self.assertEqual(mzone.merging_boundary.clearance_mode, "rear_past_clear_line")
        self.assertEqual(mzone.merging_boundary.exit_direction_xy, (1.0, 0.0))
        poses = [
            OBBSample(0.0, OBB2D(-3.0, 0.0, 0.0, 4.0, 1.8)),   # outside
            OBBSample(1.0, OBB2D(-1.0, 0.0, 0.0, 4.0, 1.8)),   # enters polygon
            OBBSample(2.0, OBB2D(10.5, 0.0, 0.0, 4.0, 1.8)),   # head 12.5 > 10, rear 8.5 < 10 -> OCCUPIED
            OBBSample(3.0, OBB2D(11.99, 0.0, 0.0, 4.0, 1.8)),  # rear 9.99 < 10.0 -> OCCUPIED
            OBBSample(4.0, OBB2D(12.0, 0.0, 0.0, 4.0, 1.8)),   # rear == 10.0 (s_min >= s_clear) -> CLEARED
        ]
        ivs = extract_occupancy_intervals_from_obbs(mzone, "av_0", poses)
        self.assertEqual(len(ivs), 1)
        self.assertEqual((ivs[0].entry_time, ivs[0].clear_time), (1.0, 4.0))

        # Lateral exit clears immediately and causes zero false overlap with a later entrant.
        lat_poses = [
            OBBSample(0.0, OBB2D(3.0, 0.0, math.pi / 2.0, 2.0, 1.0)),  # inside polygon
            OBBSample(1.0, OBB2D(3.0, 4.5, math.pi / 2.0, 2.0, 1.0)),  # lateral span [3.5, 5.5] outside [-2, 2]
        ]
        lat_ivs = extract_occupancy_intervals_from_obbs(mzone, "cyc_lat", lat_poses)
        self.assertEqual(len(lat_ivs), 1)
        self.assertEqual((lat_ivs[0].entry_time, lat_ivs[0].clear_time), (0.0, 1.0))
        later_av = extract_occupancy_intervals_from_obbs(
            mzone,
            "av_later",
            [OBBSample(2.0, OBB2D(2.0, 0.0, 0.0, 4.0, 1.8)), OBBSample(3.0, OBB2D(12.0, 0.0, 0.0, 4.0, 1.8))],
        )
        pet_lat = match_zone_pet_events(mzone, {"cyc_lat": lat_ivs, "av_later": later_av})
        self.assertEqual(len(pet_lat), 1)
        self.assertEqual(pet_lat[0].status, "valid")
        self.assertAlmostEqual(pet_lat[0].pet_s, 1.0, places=9)  # type: ignore[arg-type]

        # Upstream/reverse exit clears immediately once outside polygon with s_max <= s_entry.
        rev_poses = [
            OBBSample(0.0, OBB2D(-1.0, 0.0, 0.0, 4.0, 1.8)),  # inside polygon
            OBBSample(1.0, OBB2D(-2.1, 0.0, 0.0, 4.0, 1.8)),  # front -0.1 (outside polygon, s_max < s_entry=0.0) -> CLEARED
        ]
        rev_ivs = extract_occupancy_intervals_from_obbs(mzone, "av_rev", rev_poses)
        self.assertEqual((rev_ivs[0].entry_time, rev_ivs[0].clear_time), (0.0, 1.0))

    def test_seed2000_merging_lateral_exit_regression(self) -> None:
        # Exact UTBM South 401529236 5/2 merging geometry (literal fixture, zero file dependency).
        south_merge = zone_from_mapping(
            {
                "zone_id": "401529236:av_r5_l5:bike_r2_l2:merging",
                "junction_id": "401529236",
                "kind": "merging",
                "polygon": [
                    (1057.303629, 5020.003228),
                    (1058.377735, 5018.338012),
                    (1061.528948, 5018.868698),
                    (1061.064948, 5021.700698),
                    (1061.026281, 5021.936698),
                    (1057.868386, 5021.419302),
                ],
                "boundary_metadata": {
                    "boundary_type": "merging_convergence_hull",
                    "clearance_mode": "rear_past_clear_line",
                    "upstream_entry_line": ((1057.115161, 5021.414322), (1061.117553, 5021.948888)),
                    "downstream_clear_line": ((1057.540965, 5018.226252), (1061.543357, 5018.760818)),
                    "exit_direction_xy": (0.13238606, -0.99119823),
                    "shared_exit_edge": "30765041#1",
                    "shared_exit_lane": "30765041#1_0",
                },
            }
        )
        # Cyclists enter merge polygon, depart laterally East (never crossing downstream_clear_line),
        # and at t=60.8 are 55.7m and 35.9m away from av_9 near (1058.3, 5023.8).
        bike_0_poses = [
            OBBSample(10.0, OBB2D(1059.5, 5020.2, 0.0, 1.6, 0.6)),
            OBBSample(10.5, OBB2D(1063.0, 5020.5, 0.0, 1.6, 0.6)),
            OBBSample(60.8, OBB2D(1114.0, 5025.7, 0.0, 1.6, 0.6)),
        ]
        bike_9_poses = [
            OBBSample(15.0, OBB2D(1059.5, 5020.5, 0.0, 1.6, 0.6)),
            OBBSample(15.5, OBB2D(1063.5, 5020.8, 0.0, 1.6, 0.6)),
            OBBSample(60.8, OBB2D(1094.2, 5024.2, 0.0, 1.6, 0.6)),
        ]
        av_9_heading = math.atan2(-0.99119823, 0.13238606)
        av_9_poses = [
            OBBSample(60.6, OBB2D(1058.1, 5025.5, av_9_heading, 4.5, 1.8)),
            OBBSample(60.8, OBB2D(1058.3, 5023.8, av_9_heading, 4.5, 1.8)),
            OBBSample(61.0, OBB2D(1059.5, 5020.2, av_9_heading, 4.5, 1.8)),
            OBBSample(62.0, OBB2D(1060.2, 5014.0, av_9_heading, 4.5, 1.8)),
        ]
        iv_b0 = extract_occupancy_intervals_from_obbs(south_merge, "bike_0", bike_0_poses)
        iv_b9 = extract_occupancy_intervals_from_obbs(south_merge, "bike_9", bike_9_poses)
        iv_a9 = extract_occupancy_intervals_from_obbs(south_merge, "av_9", av_9_poses)
        self.assertEqual((iv_b0[0].entry_time, iv_b0[0].clear_time), (10.0, 10.5))
        self.assertEqual((iv_b9[0].entry_time, iv_b9[0].clear_time), (15.0, 15.5))
        self.assertFalse(evaluate_zone_occupancy(south_merge, bike_0_poses[-1].obb, was_occupied=True))
        self.assertFalse(evaluate_zone_occupancy(south_merge, bike_9_poses[-1].obb, was_occupied=True))
        pet_evs = match_zone_pet_events(
            south_merge,
            {"av_9": iv_a9, "bike_0": iv_b0, "bike_9": iv_b9},
            candidate_pairs=[("av_9", "bike_0"), ("av_9", "bike_9")],
        )
        self.assertEqual([e.status for e in pet_evs], ["expired_gap", "expired_gap"])
        self.assertEqual(sum(1 for e in pet_evs if e.status == "overlap"), 0)


class TestPETEvents(unittest.TestCase):
    def setUp(self) -> None:
        self.zone = ZoneSpec(zone_id="z1", kind="crossing", polygon=_rect(0.0, 0.0, 4.0, 4.0))

    def _iv(
        self,
        vid: str,
        idx: int,
        t_in: float,
        t_out: float | None,
        *,
        timeout: bool = False,
        entry_phase: str = "main",
        clear_phase: str | None = None,
    ) -> OccupancyInterval:
        c_phase = (entry_phase if clear_phase is None else clear_phase) if t_out is not None else None
        return OccupancyInterval(
            zone_id=self.zone.zone_id,
            zone_kind=self.zone.kind,
            boundary_semantics=self.zone.boundary_semantics,
            vehicle_id=vid,
            entry_index=idx,
            entry_time=t_in,
            clear_time=t_out,
            cleared=t_out is not None,
            end_reason="cleared" if t_out is not None else ("timeout_uncleared" if timeout else "episode_end_uncleared"),
            entry_phase=entry_phase,  # type: ignore[arg-type]
            clear_phase=c_phase,  # type: ignore[arg-type]
        )

    def test_pet_3p2_clear_4p0_enter_gives_0p8_from_samples_and_obbs(self) -> None:
        av_samples = [
            OccupancySample(2.8, False),
            OccupancySample(3.0, True),
            OccupancySample(3.1, True),
            OccupancySample(3.2, False),
        ]
        cyc_samples = [
            OccupancySample(3.9, False),
            OccupancySample(4.0, True),
            OccupancySample(4.5, False),
        ]
        ivs_av = extract_occupancy_intervals_from_samples(self.zone, "av_0", av_samples)
        ivs_cyc = extract_occupancy_intervals_from_samples(self.zone, "cyc_0", cyc_samples)
        events = match_zone_pet_events(self.zone, {"av_0": ivs_av, "cyc_0": ivs_cyc})
        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertEqual(ev.match_key, ("z1", ("av_0", "cyc_0"), 1))
        self.assertEqual(ev.status, "valid")
        self.assertEqual(ev.leader_id, "av_0")
        self.assertEqual(ev.follower_id, "cyc_0")
        self.assertEqual(ev.order_relation, "canonical")
        self.assertIsNotNone(ev.leader_clear_time)
        self.assertIsNotNone(ev.follower_entry_time)
        self.assertIsNotNone(ev.pet_s)
        self.assertAlmostEqual(ev.leader_clear_time, 3.2, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(ev.follower_entry_time, 4.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(ev.pet_s, 0.8, places=9)  # type: ignore[arg-type]
        self.assertFalse(ev.is_reentry)

        # Also verify end-to-end from actual OBB body trajectories against polygon (0..4, 0..4)
        # AV (len=2, hl=1) moving +x: front hits x=0 at center=-1 (t=2.0), rear clears x=4 at center=5.2 (t=3.2)
        av_obbs = [
            OBBSample(1.9, OBB2D(-1.1, 2.0, 0.0, 2.0, 1.0)),
            OBBSample(2.0, OBB2D(-1.0, 2.0, 0.0, 2.0, 1.0)),
            OBBSample(3.1, OBB2D(4.9, 2.0, 0.0, 2.0, 1.0)),
            OBBSample(3.2, OBB2D(5.1, 2.0, 0.0, 2.0, 1.0)),
        ]
        # Cyclist (len=2, hl=1) moving +y: front hits y=0 at center=-1 (t=4.0), clears at y=5.1 (t=5.0)
        cyc_obbs = [
            OBBSample(3.9, OBB2D(2.0, -1.1, math.pi / 2.0, 2.0, 0.6)),
            OBBSample(4.0, OBB2D(2.0, -1.0, math.pi / 2.0, 2.0, 0.6)),
            OBBSample(5.0, OBB2D(2.0, 5.1, math.pi / 2.0, 2.0, 0.6)),
        ]
        obb_events = match_zone_pet_events(
            self.zone,
            {
                "av_0": extract_occupancy_intervals_from_obbs(self.zone, "av_0", av_obbs),
                "cyc_0": extract_occupancy_intervals_from_obbs(self.zone, "cyc_0", cyc_obbs),
            },
        )
        self.assertIsNotNone(obb_events[0].pet_s)
        self.assertAlmostEqual(obb_events[0].pet_s, 0.8, places=9)  # type: ignore[arg-type]

    def test_reverse_order_overlap_simultaneous_and_zero_gap(self) -> None:
        # Reverse order: cyc_0 leads
        rev = match_zone_pet_events(
            self.zone,
            {"av_0": [self._iv("av_0", 1, 4.0, 5.0)], "cyc_0": [self._iv("cyc_0", 1, 1.0, 3.2)]},
        )[0]
        self.assertEqual(rev.leader_id, "cyc_0")
        self.assertEqual(rev.follower_id, "av_0")
        self.assertEqual(rev.order_relation, "reverse")
        self.assertIsNotNone(rev.pet_s)
        self.assertAlmostEqual(rev.pet_s, 0.8, places=9)  # type: ignore[arg-type]

        # Partial overlap preserves negative PET and positive overlap duration
        ov = match_zone_pet_events(
            self.zone,
            {"av_0": [self._iv("av_0", 1, 1.0, 4.0)], "cyc_0": [self._iv("cyc_0", 1, 2.5, 5.0)]},
        )[0]
        self.assertEqual(ov.status, "overlap")
        self.assertIsNotNone(ov.pet_s)
        self.assertIsNotNone(ov.overlap_duration_s)
        self.assertAlmostEqual(ov.pet_s, -1.5, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(ov.overlap_duration_s, 1.5, places=9)  # type: ignore[arg-type]

        # Full containment overlap
        cont = match_zone_pet_events(
            self.zone,
            {"av_0": [self._iv("av_0", 1, 1.0, 6.0)], "cyc_0": [self._iv("cyc_0", 1, 2.0, 3.0)]},
        )[0]
        self.assertEqual(cont.status, "overlap")
        self.assertIsNotNone(cont.pet_s)
        self.assertIsNotNone(cont.overlap_duration_s)
        self.assertAlmostEqual(cont.pet_s, -4.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(cont.overlap_duration_s, 1.0, places=9)  # type: ignore[arg-type]

        # Simultaneous entry
        sim = match_zone_pet_events(
            self.zone,
            {"av_0": [self._iv("av_0", 1, 1.0, 2.0)], "cyc_0": [self._iv("cyc_0", 1, 1.0, 3.0)]},
        )[0]
        self.assertEqual(sim.order_relation, "simultaneous")
        self.assertEqual(sim.status, "overlap")
        self.assertIsNotNone(sim.pet_s)
        self.assertIsNotNone(sim.overlap_duration_s)
        self.assertAlmostEqual(sim.pet_s, -1.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(sim.overlap_duration_s, 1.0, places=9)  # type: ignore[arg-type]

        # Exact boundary clearance == entry
        zero_gap = match_zone_pet_events(
            self.zone,
            {"av_0": [self._iv("av_0", 1, 1.0, 3.2)], "cyc_0": [self._iv("cyc_0", 1, 3.2, 4.0)]},
        )[0]
        self.assertEqual(zero_gap.status, "valid")
        self.assertIsNotNone(zero_gap.pet_s)
        self.assertIsNotNone(zero_gap.overlap_duration_s)
        self.assertAlmostEqual(zero_gap.pet_s, 0.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(zero_gap.overlap_duration_s, 0.0, places=9)  # type: ignore[arg-type]

    def test_reentry_and_unmatched_double_entry(self) -> None:
        # Both re-enter, flipping leader/follower order on 2nd pass
        events = match_zone_pet_events(
            self.zone,
            {
                "av_0": [self._iv("av_0", 1, 1.0, 2.0), self._iv("av_0", 2, 7.5, 8.2)],
                "cyc_0": [self._iv("cyc_0", 1, 2.8, 3.5), self._iv("cyc_0", 2, 6.0, 7.0)],
            },
        )
        self.assertEqual(len(events), 2)
        e1, e2 = events
        self.assertEqual(e1.entry_index, 1)
        self.assertFalse(e1.is_reentry)
        self.assertEqual((e1.leader_id, e1.order_relation), ("av_0", "canonical"))
        self.assertIsNotNone(e1.pet_s)
        self.assertAlmostEqual(e1.pet_s, 0.8, places=9)  # type: ignore[arg-type]
        self.assertEqual(e2.entry_index, 2)
        self.assertTrue(e2.is_reentry)
        self.assertEqual((e2.leader_id, e2.order_relation), ("cyc_0", "reverse"))
        self.assertIsNotNone(e2.pet_s)
        self.assertAlmostEqual(e2.pet_s, 0.5, places=9)  # type: ignore[arg-type]

        # Displaced same-vehicle entry is flagged unmatched rather than fabricated
        displaced = match_zone_pet_events(
            self.zone,
            {
                "av_0": [self._iv("av_0", 1, 1.0, 2.0), self._iv("av_0", 2, 4.0, 5.0)],
                "cyc_0": [self._iv("cyc_0", 1, 5.8, 6.5)],
            },
        )
        self.assertEqual([e.status for e in displaced], ["unmatched_entry", "valid"])
        self.assertIsNone(displaced[0].pet_s)
        self.assertIsNotNone(displaced[1].pet_s)
        self.assertAlmostEqual(displaced[1].pet_s, 0.8, places=9)  # type: ignore[arg-type]

    def test_timeout_uncleared_and_no_encounter(self) -> None:
        # Uncleared leader: never fabricate PET
        uncl = match_zone_pet_events(
            self.zone,
            {
                "av_0": [self._iv("av_0", 1, 1.0, None, timeout=True)],
                "cyc_0": [self._iv("cyc_0", 1, 2.0, 3.0)],
            },
        )[0]
        self.assertEqual(uncl.status, "timeout_uncleared")
        self.assertIsNone(uncl.pet_s)
        self.assertIsNone(uncl.leader_clear_time)
        self.assertIsNotNone(uncl.observed_overlap_s)
        self.assertAlmostEqual(uncl.observed_overlap_s, 1.0, places=9)  # type: ignore[arg-type]
        self.assertEqual(uncl.partner_uncleared_ids, ("av_0",))

        # Cleared leader, uncleared follower
        f_uncl = match_zone_pet_events(
            self.zone,
            {
                "av_0": [self._iv("av_0", 1, 1.0, 3.2)],
                "cyc_0": [self._iv("cyc_0", 1, 4.0, None, timeout=True)],
            },
        )[0]
        self.assertEqual(f_uncl.status, "valid")
        self.assertIsNotNone(f_uncl.pet_s)
        self.assertAlmostEqual(f_uncl.pet_s, 0.8, places=9)  # type: ignore[arg-type]
        self.assertFalse(f_uncl.follower_cleared)
        self.assertEqual(f_uncl.end_reason, "timeout_uncleared")

        # No encounter (registered pair where cyc_1 never enters)
        no_enc = match_zone_pet_events(
            self.zone,
            {"av_0": [self._iv("av_0", 1, 1.0, 2.0)]},
            candidate_pairs=[("av_0", "cyc_1")],
            include_no_encounter=True,
        )
        self.assertEqual(len(no_enc), 1)
        self.assertEqual(no_enc[0].status, "no_encounter")
        self.assertEqual(no_enc[0].entry_index, 0)
        self.assertIsNone(no_enc[0].pet_s)
        summary = summarize_pet_events(no_enc)
        self.assertEqual(summary["computed_event_count"], 0)
        self.assertIsNone(summary["below_threshold_rate"])

    def test_occupancy_non_monotonic_timestamps_raise(self) -> None:
        with self.assertRaises(MetricInvariantError):
            extract_occupancy_intervals_from_samples(
                self.zone,
                "av_0",
                [OccupancySample(1.0, True), OccupancySample(1.0, False)],
            )

    def test_p102_long_interval_overlapping_multiple_reentries(self) -> None:
        # A holds [1, 10) while B enters/exits 3 times inside it: all 3 are independent overlaps.
        events = match_zone_pet_events(
            self.zone,
            {
                "av_0": [self._iv("av_0", 1, 1.0, 10.0)],
                "cyc_0": [
                    self._iv("cyc_0", 1, 2.0, 3.0),
                    self._iv("cyc_0", 2, 5.0, 6.0),
                    self._iv("cyc_0", 3, 8.0, 9.0),
                ],
            },
        )
        self.assertEqual([e.status for e in events], ["overlap", "overlap", "overlap"])
        self.assertEqual([e.entry_index for e in events], [1, 2, 3])
        self.assertEqual([e.is_reentry for e in events], [False, True, True])
        self.assertEqual([e.pet_s for e in events], [-8.0, -5.0, -2.0])
        self.assertEqual([e.overlap_duration_s for e in events], [1.0, 1.0, 1.0])

        # Symmetric: B holds [1, 10) while A enters/exits twice.
        sym = match_zone_pet_events(
            self.zone,
            {
                "av_0": [self._iv("av_0", 1, 2.0, 3.0), self._iv("av_0", 2, 5.0, 6.0)],
                "cyc_0": [self._iv("cyc_0", 1, 1.0, 10.0)],
            },
        )
        self.assertEqual([e.status for e in sym], ["overlap", "overlap"])
        self.assertEqual([e.order_relation for e in sym], ["reverse", "reverse"])
        self.assertEqual([e.pet_s for e in sym], [-8.0, -5.0])
        self.assertEqual([e.overlap_duration_s for e in sym], [1.0, 1.0])

        # Partial overlap followed by subsequent non-overlap re-entry pair.
        mixed = match_zone_pet_events(
            self.zone,
            {
                "av_0": [self._iv("av_0", 1, 1.0, 4.0), self._iv("av_0", 2, 6.0, 7.0)],
                "cyc_0": [self._iv("cyc_0", 1, 2.0, 3.0), self._iv("cyc_0", 2, 4.8, 5.5)],
            },
        )
        self.assertEqual([e.status for e in mixed], ["overlap", "valid"])
        self.assertAlmostEqual(mixed[0].pet_s, -2.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(mixed[0].overlap_duration_s, 1.0, places=9)  # type: ignore[arg-type]
        self.assertEqual(mixed[1].order_relation, "reverse")
        self.assertTrue(mixed[1].is_reentry)
        self.assertAlmostEqual(mixed[1].pet_s, 0.5, places=9)  # type: ignore[arg-type]

    def test_p102_expired_gap_and_separated_pet_summary_metrics(self) -> None:
        cfg = PETMatchingConfig(max_interaction_gap_s=15.0, risk_threshold_s=1.5)
        # Boundary: exact 15.0s gap is valid; 15.1s and 60.0s (multi-cycle) are expired_gap.
        ev_eq = match_zone_pet_events(
            self.zone,
            {"av_0": [self._iv("av_0", 1, 1.0, 2.0)], "cyc_0": [self._iv("cyc_0", 1, 17.0, 18.0)]},
            config=cfg,
        )[0]
        self.assertEqual(ev_eq.status, "valid")
        ev_over = match_zone_pet_events(
            self.zone,
            {"av_0": [self._iv("av_0", 1, 1.0, 2.0)], "cyc_0": [self._iv("cyc_0", 1, 17.1, 18.0)]},
            config=cfg,
        )[0]
        self.assertEqual(ev_over.status, "expired_gap")

        # Anti-dilution counterexample: 60s gap must NOT dilute risk rate.
        events = (
            *match_zone_pet_events(
                self.zone,
                {"av_0": [self._iv("av_0", 1, 1.0, 3.0)], "cyc_0": [self._iv("cyc_0", 1, 2.0, 4.0)]},
                config=cfg,
            ),  # overlap: pet=-1.0, ov=1.0
            *match_zone_pet_events(
                self.zone,
                {"av_1": [self._iv("av_1", 1, 1.0, 2.0)], "cyc_1": [self._iv("cyc_1", 1, 2.8, 3.5)]},
                config=cfg,
            ),  # short non-overlap: pet=0.8 < 1.5
            *match_zone_pet_events(
                self.zone,
                {"av_2": [self._iv("av_2", 1, 1.0, 2.0)], "cyc_2": [self._iv("cyc_2", 1, 5.2, 6.0)]},
                config=cfg,
            ),  # long non-overlap: pet=3.2 >= 1.5
            *match_zone_pet_events(
                self.zone,
                {"av_3": [self._iv("av_3", 1, 1.0, 2.0)], "cyc_3": [self._iv("cyc_3", 1, 62.0, 63.0)]},
                config=cfg,
            ),  # expired_gap: 60.0s > 15.0s
            *match_zone_pet_events(
                self.zone,
                {"av_4": [self._iv("av_4", 1, 1.0, None, timeout=True)], "cyc_4": [self._iv("cyc_4", 1, 2.0, 3.0)]},
                config=cfg,
            ),  # timeout_uncleared
            *match_zone_pet_events(
                self.zone,
                {"av_5": [self._iv("av_5", 1, 1.0, 2.0)]},
                candidate_pairs=[("av_5", "cyc_5")],
                config=cfg,
            ),  # no_encounter
        )
        ps = build_pet_summary(events, risk_threshold_s=1.5, max_interaction_gap_s=15.0, phase_scope="main")
        self.assertEqual(ps.valid_encounter_count, 3)
        self.assertEqual(ps.non_overlap_count, 2)
        self.assertAlmostEqual(ps.non_overlap_pet_stats["min"], 0.8, places=9)
        self.assertAlmostEqual(ps.non_overlap_pet_stats["max"], 3.2, places=9)
        self.assertAlmostEqual(ps.non_overlap_pet_stats["mean"], 2.0, places=9)
        self.assertAlmostEqual(ps.non_overlap_pet_stats["p50"], 2.0, places=9)
        self.assertEqual(ps.short_non_overlap_pet_count, 1)
        self.assertIsNotNone(ps.short_non_overlap_pet_rate)
        self.assertAlmostEqual(ps.short_non_overlap_pet_rate, 0.5, places=12)  # type: ignore[arg-type]
        self.assertEqual(ps.overlap_count, 1)
        self.assertIsNotNone(ps.overlap_rate)
        self.assertAlmostEqual(ps.overlap_rate, 1.0 / 3.0, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(ps.overlap_duration_stats["min"], 1.0, places=9)
        self.assertAlmostEqual(ps.overlap_duration_stats["max"], 1.0, places=9)
        self.assertEqual(ps.combined_risk_count, 2)
        self.assertIsNotNone(ps.combined_risk_rate)
        self.assertAlmostEqual(ps.combined_risk_rate, 2.0 / 3.0, places=12)  # type: ignore[arg-type]
        self.assertEqual(ps.expired_gap_count, 1)
        self.assertEqual(ps.timeout_uncleared_count, 1)
        self.assertEqual(ps.no_encounter_count, 1)

    def test_p102_phase_scope_separation_main_drain_cross_phase(self) -> None:
        ev_main = match_zone_pet_events(
            self.zone,
            {
                "av_0": [self._iv("av_0", 1, 1.0, 2.0, entry_phase="main", clear_phase="main")],
                "cyc_0": [self._iv("cyc_0", 1, 2.5, 3.0, entry_phase="main", clear_phase="main")],
            },
        )[0]
        ev_drain = match_zone_pet_events(
            self.zone,
            {
                "av_1": [self._iv("av_1", 1, 10.0, 11.0, entry_phase="drain", clear_phase="drain")],
                "cyc_1": [self._iv("cyc_1", 1, 11.5, 12.0, entry_phase="drain", clear_phase="drain")],
            },
        )[0]
        ev_span = match_zone_pet_events(
            self.zone,
            {
                "av_2": [self._iv("av_2", 1, 8.0, 10.0, entry_phase="main", clear_phase="drain")],
                "cyc_2": [self._iv("cyc_2", 1, 10.5, 11.0, entry_phase="drain", clear_phase="drain")],
            },
        )[0]
        ev_split = match_zone_pet_events(
            self.zone,
            {
                "av_3": [self._iv("av_3", 1, 8.0, 9.0, entry_phase="main", clear_phase="main")],
                "cyc_3": [self._iv("cyc_3", 1, 10.0, 11.0, entry_phase="drain", clear_phase="drain")],
            },
        )[0]
        self.assertEqual(ev_main.phase_scope, "main")
        self.assertEqual(ev_drain.phase_scope, "drain")
        self.assertEqual(ev_span.phase_scope, "cross_phase")
        self.assertEqual(ev_split.phase_scope, "cross_phase")
        parts = partition_pet_events_by_phase((ev_main, ev_drain, ev_span, ev_split))
        self.assertEqual(len(parts["main"]), 1)
        self.assertEqual(len(parts["drain"]), 1)
        self.assertEqual(len(parts["cross_phase"]), 2)


class TestIndependentOBBTTC(unittest.TestCase):
    def _pair_with_gap(self, gap_m: float, speed_mps: float = 5.0) -> tuple[OBBKinematics, OBBKinematics]:
        # Ego length=4 (front at +2), Other length=4 (rear at x-2), so center dist = gap + 4
        ego = OBBKinematics("av_0", 0.0, 0.0, 0.0, 4.0, 2.0, vx=speed_mps, vy=0.0, role="av")
        other = OBBKinematics("cyc_0", 4.0 + gap_m, 0.0, 0.0, 4.0, 2.0, vx=0.0, vy=0.0, role="cyclist")
        return ego, other

    def test_horizon_guard_rejects_truncation_below_3s(self) -> None:
        with self.assertRaises(MetricInvariantError):
            TTCConfig(prediction_horizon_s=2.0)

    def test_strict_boundaries_2p0_2p5_3p0_and_shared_denominator(self) -> None:
        cfg = TTCConfig(prediction_horizon_s=3.0, margin_m=0.0, direction_filter="forward_or_crossing")
        acc = TTCAccumulator(cfg)

        cases = [
            (5.0, 1.0),   # 1.0 -> <2 and <3
            (10.0, 2.0),  # 2.0 -> NOT <2, IS <3
            (12.5, 2.5),  # 2.5 -> NOT <2, IS <3
            (15.0, 3.0),  # 3.0 -> NOT <2, NOT <3 (inclusive of horizon=3.0)
            (17.5, None), # 3.5 -> beyond horizon 3.0 -> None, still in denominator
        ]
        for idx, (gap, expected_ttc) in enumerate(cases):
            ego, other = self._pair_with_gap(gap)
            res = acc.record_pair(ego, other, sim_time=float(idx), keep_record=True)
            self.assertTrue(res.included)
            if expected_ttc is None:
                self.assertIsNone(res.ttc_s)
            else:
                self.assertIsNotNone(res.ttc_s)
                self.assertAlmostEqual(res.ttc_s, expected_ttc, places=9)  # type: ignore[arg-type]

        # Verify exact strict flags
        self.assertEqual([r.lt_2s for r in acc.results], [True, False, False, False, False])
        self.assertEqual([r.lt_3s for r in acc.results], [True, True, True, False, False])

        # Add excluded stationary and rear-aligned pairs (must NOT change denominator)
        stat_e = OBBKinematics("av_s", 0.0, 0.0, 0.0, 4.0, 2.0, vx=0.1, vy=0.0, role="av")
        stat_o = OBBKinematics("cyc_s", 5.0, 0.0, 0.0, 2.0, 1.0, vx=0.0, vy=0.0, role="cyclist")
        rear_e = OBBKinematics("av_r", 10.0, 0.0, 0.0, 4.0, 2.0, vx=5.0, vy=0.0, role="av")
        rear_o = OBBKinematics("cyc_r", 0.0, 0.0, 0.0, 2.0, 1.0, vx=8.0, vy=0.0, role="cyclist")
        self.assertFalse(acc.record_pair(stat_e, stat_o, sim_time=6.0).included)
        self.assertFalse(acc.record_pair(rear_e, rear_o, sim_time=7.0).included)

        summary = acc.summarize(phase="main", pair_type="av_cyclist")
        self.assertEqual(summary.model_id, TTC_MODEL_ID)
        self.assertFalse(summary.legacy_cyc_ttc3_reused)
        self.assertEqual(summary.denominator, 5)
        self.assertEqual(summary.count_lt_2s, 1)
        self.assertEqual(summary.count_lt_3s, 3)
        self.assertIsNotNone(summary.rate_lt_2s)
        self.assertIsNotNone(summary.rate_lt_3s)
        self.assertAlmostEqual(summary.rate_lt_2s, 1.0 / 5.0, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(summary.rate_lt_3s, 3.0 / 5.0, places=12)  # type: ignore[arg-type]
        self.assertEqual(summary.beyond_horizon_pairs, 1)
        self.assertEqual(summary.excluded_stationary_pairs, 1)
        self.assertEqual(summary.excluded_rear_aligned_pairs, 1)

        # Exact direct-division boundary guard (avoids 6*(1/3)=1.9999999999999998 & 9*(1/3)=2.9999999999999996)
        acc_div = TTCAccumulator(cfg)
        e2, o2 = self._pair_with_gap(6.0, speed_mps=3.0)
        e3, o3 = self._pair_with_gap(9.0, speed_mps=3.0)
        r2 = acc_div.record_pair(e2, o2, sim_time=8.0)
        r3 = acc_div.record_pair(e3, o3, sim_time=9.0)
        self.assertEqual(r2.ttc_s, 2.0)
        self.assertFalse(r2.lt_2s)
        self.assertTrue(r2.lt_3s)
        self.assertEqual(r3.ttc_s, 3.0)
        self.assertFalse(r3.lt_2s)
        self.assertFalse(r3.lt_3s)

        # With direction_filter="none", rear-aligned & stationary enter denominator
        acc_none = TTCAccumulator(TTCConfig(prediction_horizon_s=3.0, direction_filter="none"))
        self.assertTrue(acc_none.record_pair(stat_e, stat_o, sim_time=6.0).included)
        self.assertTrue(acc_none.record_pair(rear_e, rear_o, sim_time=7.0).included)
        self.assertEqual(acc_none.summarize().denominator, 2)

    def test_crossing_ttc_margin_zero_overlap_and_zero_denom(self) -> None:
        # Right-angle crossing: A front hits x=12.5 at 2.1s (leaves 3.1s); B front hits y=1.0 at 2.2s (leaves 3.0s)
        av = OBBKinematics("av_0", 0.0, 0.0, 0.0, 4.0, 2.0, vx=5.0, vy=0.0, role="av")
        cyc = OBBKinematics("cyc_0", 13.0, 13.0, -math.pi / 2.0, 2.0, 1.0, vx=0.0, vy=-5.0, role="cyclist")
        ttc_c0 = compute_swept_obb_ttc(av, cyc, margin_m=0.0, horizon_s=3.0)
        self.assertIsNotNone(ttc_c0)
        self.assertAlmostEqual(ttc_c0, 2.2, places=9)  # type: ignore[arg-type]
        # Positive margin shrinks TTC (hits 0.5m earlier along y relative to 5 m/s -> 0.1s earlier)
        ttc_c5 = compute_swept_obb_ttc(av, cyc, margin_m=0.5, horizon_s=3.0)
        self.assertIsNotNone(ttc_c5)
        self.assertAlmostEqual(ttc_c5, 2.1, places=9)  # type: ignore[arg-type]
        # Already touching & closing -> 0.0; moving apart -> None
        a0, b0 = self._pair_with_gap(0.0, speed_mps=5.0)
        self.assertEqual(compute_swept_obb_ttc(a0, b0, horizon_s=3.0), 0.0)
        a_sep = OBBKinematics("a", 0.0, 0.0, 0.0, 4.0, 2.0, vx=-5.0, vy=0.0, role="av")
        b_sep = OBBKinematics("b", 4.0, 0.0, 0.0, 4.0, 2.0, vx=0.0, vy=0.0, role="motor")
        self.assertIsNone(compute_swept_obb_ttc(a_sep, b_sep, horizon_s=3.0))

        # Symmetric motor->av classification
        acc = TTCAccumulator(TTCConfig(prediction_horizon_s=3.0))
        self.assertEqual(acc.record_pair(b_sep, a0, sim_time=0.0).pair_type, "av_motor")
        # Zero denominator -> None (never 0.0 or NaN)
        empty = TTCAccumulator(TTCConfig(prediction_horizon_s=3.0)).summarize()
        self.assertEqual(empty.denominator, 0)
        self.assertIsNone(empty.rate_lt_2s)
        self.assertIsNone(empty.rate_lt_3s)

        # Combining summaries with mismatched margin/speed/cos/horizon/closing must fail
        s1 = TTCAccumulator(TTCConfig(prediction_horizon_s=3.0, margin_m=0.0)).summarize()
        s2 = TTCAccumulator(TTCConfig(prediction_horizon_s=3.0, margin_m=0.3)).summarize()
        s_spd = TTCAccumulator(TTCConfig(prediction_horizon_s=3.0, min_active_speed_mps=0.5)).summarize()
        s_cos = TTCAccumulator(TTCConfig(prediction_horizon_s=3.0, rear_align_cos_threshold=0.8)).summarize()
        s_hor = TTCAccumulator(TTCConfig(prediction_horizon_s=4.0)).summarize()
        s_cls = TTCAccumulator(TTCConfig(prediction_horizon_s=3.0, require_closing=False)).summarize()
        for bad_s in (s2, s_spd, s_cos, s_hor, s_cls):
            with self.assertRaises(MetricInvariantError):
                combine_ttc_summaries([s1, bad_s])
        # Verify full filtering config is serialized on TTCSummary
        s1_d = s1.to_dict()
        for cfg_key in (
            "model_id",
            "prediction_horizon_s",
            "margin_m",
            "min_active_speed_mps",
            "rear_align_cos_threshold",
            "lt_2s_threshold_s",
            "lt_3s_threshold_s",
            "require_closing",
        ):
            self.assertIn(cfg_key, s1_d)
        # require_closing=False counts stationary overlap as TTC=0.0
        o_a = OBBKinematics("oa", 0.0, 0.0, 0.0, 4.0, 2.0, vx=0.0, vy=0.0, role="av")
        o_b = OBBKinematics("ob", 1.0, 0.0, 0.0, 4.0, 2.0, vx=0.0, vy=0.0, role="cyclist")
        self.assertIsNone(compute_swept_obb_ttc(o_a, o_b, horizon_s=3.0, require_closing=True))
        self.assertEqual(compute_swept_obb_ttc(o_a, o_b, horizon_s=3.0, require_closing=False), 0.0)
        # Combining summaries with mismatched requested phase or pair_type must fail
        drain_s = TTCAccumulator(TTCConfig(prediction_horizon_s=3.0)).summarize(phase="drain", pair_type="all")
        with self.assertRaises(MetricInvariantError):
            combine_ttc_summaries([drain_s], phase="main", pair_type="all")
        with self.assertRaises(MetricInvariantError):
            combine_ttc_summaries([s1], phase="main", pair_type="av_cyclist")

    def test_p103_pair_instance_vs_substep_risk_rate_and_multi_env_keys(self) -> None:
        acc = TTCAccumulator(
            TTCConfig(prediction_horizon_s=3.0),
            run_id="r1",
            env_id="env_0",
            episode_id="ep_0",
        )
        # 1 substep, 2 pairs: one TTC=1.5s (<2s), one TTC=5.0s (beyond horizon 3.0)
        p_risky_e, p_risky_o = self._pair_with_gap(7.5, speed_mps=5.0)
        p_safe_e, p_safe_o = self._pair_with_gap(25.0, speed_mps=5.0)
        acc.record_pair(p_risky_e, p_risky_o, sim_time=0.1, decision_step=0, substep=0)
        acc.record_pair(p_safe_e, p_safe_o, sim_time=0.1, decision_step=0, substep=0)
        s = acc.summarize(phase="main", pair_type="av_cyclist")
        self.assertEqual(s.evaluated_pair_instances, 2)
        self.assertEqual(s.pair_instance_ttc_lt_2s_count, 1)
        self.assertIsNotNone(s.pair_instance_ttc_lt_2s_rate)
        self.assertAlmostEqual(s.pair_instance_ttc_lt_2s_rate, 0.5, places=12)  # type: ignore[arg-type]
        self.assertEqual(s.evaluated_substeps, 1)
        self.assertEqual(s.substep_ttc_lt_2s_count, 1)
        self.assertIsNotNone(s.substep_ttc_lt_2s_rate)
        self.assertAlmostEqual(s.substep_ttc_lt_2s_rate, 1.0, places=12)  # type: ignore[arg-type]

        # Same (episode_id, decision_step, substep) in different env_id counts as a separate substep.
        acc.record_pair(p_safe_e, p_safe_o, sim_time=0.1, env_id="env_1", decision_step=0, substep=0)
        # Same (run_id, env_id, episode_id, substep) in different decision_step counts separately.
        acc.record_pair(p_safe_e, p_safe_o, sim_time=0.3, decision_step=1, substep=0)
        s2 = acc.summarize(phase="main", pair_type="av_cyclist")
        self.assertEqual(s2.evaluated_pair_instances, 4)
        self.assertEqual(s2.evaluated_substeps, 3)
        self.assertIsNotNone(s2.pair_instance_ttc_lt_2s_rate)
        self.assertIsNotNone(s2.substep_ttc_lt_2s_rate)
        self.assertAlmostEqual(s2.pair_instance_ttc_lt_2s_rate, 0.25, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(s2.substep_ttc_lt_2s_rate, 1.0 / 3.0, places=12)  # type: ignore[arg-type]


class TestSmoothnessAndEfficiency(unittest.TestCase):
    def _spd(
        self,
        ep: str,
        step: int,
        sub: int,
        t: float,
        v: float,
        *,
        veh: str = "av_0",
        nj: bool = False,
        pot35: bool = False,
        inter: bool = False,
        phase: str = "main",
    ) -> SpeedSample:
        return SpeedSample(
            run_id="r1",
            env_id="e0",
            episode_id=ep,
            vehicle_id=veh,
            decision_step=step,
            substep=sub,
            sim_time=t,
            speed_mps=v,
            phase=phase,  # type: ignore[arg-type]
            near_junction=nj,
            in_potential_interaction_35m=pot35,
            in_interaction=inter,
        )

    def test_hand_calculated_jerk_onsets_stops_restarts_and_scopes(self) -> None:
        # Uniform dt=0.1s
        # v = [10.0, 9.8, 9.4, 9.2, 9.1, 9.1, 0.0, 0.0, 0.2, 0.6]
        # t = [0.0,  0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        # a_1 (0.1) = -2.0
        # a_2 (0.2) = -4.0  -> harsh brake onset #1 (t=0.2); |j_2| = |-4 - (-2)| / 0.1 = 20.0
        # a_3 (0.3) = -2.0  -> |j_3| = 20.0
        # a_4 (0.4) = -1.0  -> |j_4| = 10.0
        # a_5 (0.5) =  0.0  -> |j_5| = 10.0
        # a_6 (0.6) = -91.0 -> harsh brake onset #2 (t=0.6); |j_6| = 910.0
        # a_7 (0.7) =  0.0  -> |j_7| = 910.0
        # a_8 (0.8) =  2.0  -> |j_8| = 20.0  (speed 0.2 >= stop thr 0.1 -> stop clears at 0.8, dur = 0.2s)
        # a_9 (0.9) =  4.0  -> |j_9| = 20.0  (speed 0.6 >= restart thr 0.5 -> restart delay = 0.9 - 0.6 = 0.3s)
        speeds = [10.0, 9.8, 9.4, 9.2, 9.1, 9.1, 0.0, 0.0, 0.2, 0.6]
        samples = [
            self._spd(
                "ep1",
                i // 2,
                i % 2,
                round(0.1 * i, 1),
                v,
                nj=(i in (2, 3, 6, 7, 8, 9)),
                pot35=(i in (3, 4, 6, 7, 8, 9)),
                inter=(i in (6, 7, 8, 9)),
            )
            for i, v in enumerate(speeds)
        ]
        # Sustained harsh brake: insert check where two consecutive substeps stay < -3.0
        sustained = [
            self._spd("ep_s", 0, 0, 0.0, 10.0),
            self._spd("ep_s", 0, 1, 0.1, 9.6),  # a = -4.0 -> onset #1
            self._spd("ep_s", 1, 0, 0.2, 9.2),  # a = -4.0 -> NOT a new onset
            self._spd("ep_s", 1, 1, 0.3, 9.0),  # a = -2.0 -> recovered
            self._spd("ep_s", 2, 0, 0.4, 8.6),  # a = -4.0 -> onset #2
        ]
        res_s = compute_episode_smoothness(sustained, config=SmoothnessConfig(harsh_brake_threshold_mps2=-3.0))
        self.assertEqual(res_s.by_scope["global"].harsh_brake_onset_count, 2)
        self.assertEqual(res_s.by_scope["global"].harsh_brake_onset_times, (0.1, 0.4))

        clearances = [
            ZoneClearanceEvent("av_0", "z1", 0.6, near_junction=True, in_interaction=True),
            ZoneClearanceEvent("av_0", "z2", 0.1, near_junction=False, in_interaction=False),  # already moving
            ZoneClearanceEvent("av_0", "z3", 0.7, near_junction=True, in_interaction=True),
        ]
        res = compute_episode_smoothness(samples, clearance_events=clearances)
        g = res.by_scope["global"]
        nj = res.by_scope["near_junction"]
        pot35 = res.by_scope["potential_interaction_35m"]
        inter = res.by_scope["interaction"]
        self.assertEqual(g.jerk_unit, JERK_UNIT)
        self.assertEqual(g.legacy_reward_smooth_unit, LEGACY_REWARD_SMOOTH_UNIT)
        self.assertEqual(g.quantile_method, QUANTILE_METHOD)
        self.assertEqual(g.sample_count, 8)
        self.assertIsNotNone(g.abs_jerk_mean)
        self.assertAlmostEqual(g.abs_jerk_mean, (20 + 20 + 10 + 10 + 910 + 910 + 20 + 20) / 8.0, places=9)  # type: ignore[arg-type]
        self.assertEqual(g.harsh_brake_onset_count, 2)
        self.assertEqual(g.harsh_brake_onset_times, (0.2, 0.6))
        self.assertEqual(g.stop_event_count, 1)
        self.assertEqual(g.cleared_stop_count, 1)
        self.assertAlmostEqual(g.stop_durations_s[0], 0.2, places=9)
        # Near-junction has j_2, j_3, j_6..j_9 (6); potential_interaction_35m has j_3, j_4, j_6..j_9 (6);
        # actual interaction has j_6..j_9 (4).
        self.assertEqual(nj.sample_count, 6)
        self.assertEqual(pot35.sample_count, 6)
        self.assertAlmostEqual(pot35.abs_jerk_mean, (20 + 10 + 910 + 910 + 20 + 20) / 6.0, places=9)  # type: ignore[arg-type]
        self.assertEqual(pot35.harsh_brake_onset_count, 1)
        self.assertEqual(pot35.harsh_brake_onset_times, (0.6,))
        self.assertEqual(inter.sample_count, 4)
        self.assertEqual(inter.harsh_brake_onset_count, 1)
        self.assertEqual(inter.harsh_brake_onset_times, (0.6,))
        # Post-clear restart delays
        by_z = {r.zone_id: r for r in res.restart_events}
        self.assertEqual(by_z["z1"].status, "restarted")
        self.assertTrue(by_z["z1"].was_stopped_at_clear)
        self.assertIsNotNone(by_z["z1"].restart_delay_s)
        self.assertAlmostEqual(by_z["z1"].restart_delay_s, 0.3, places=9)  # type: ignore[arg-type]
        self.assertEqual(by_z["z2"].status, "already_moving")
        self.assertEqual(by_z["z2"].restart_delay_s, 0.0)
        self.assertEqual(by_z["z3"].status, "restarted")
        self.assertIsNotNone(by_z["z3"].restart_delay_s)
        self.assertAlmostEqual(by_z["z3"].restart_delay_s, 0.2, places=9)  # type: ignore[arg-type]

        # Censored stop at episode end has cleared=False, duration_s=None
        cens = compute_episode_smoothness([
            self._spd("ep_c", 0, 0, 0.0, 1.0),
            self._spd("ep_c", 0, 1, 0.1, 0.0),
            self._spd("ep_c", 1, 0, 0.2, 0.0),
        ])
        self.assertEqual(cens.stop_events[0].cleared, False)
        self.assertIsNone(cens.stop_events[0].duration_s)
        self.assertAlmostEqual(cens.stop_events[0].observed_duration_s, 0.1, places=9)

    def test_quantile_rule_and_pooled_vs_episode_equal_weight(self) -> None:
        vals = [float(i) for i in range(101)]
        q95 = compute_quantile(vals, 0.95)
        q99 = compute_quantile(vals, 0.99)
        self.assertIsNotNone(q95)
        self.assertIsNotNone(q99)
        self.assertAlmostEqual(q95, 95.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(q99, 99.0, places=9)  # type: ignore[arg-type]
        self.assertIsNone(compute_quantile([], 0.95))

        # Episode 1: 10 jerk samples of 1.0 m/s^3 (12 speed samples with v[i] = 0.005 * i^2? Simpler: alternating accel +-0.05)
        ep1_samples = [self._spd("ep1", 0, 0, 0.0, 10.0)]
        a = 0.0
        v = 10.0
        for i in range(1, 12):
            a = 0.1 if i % 2 == 1 else 0.0  # |da/dt| = 1.0 m/s^3 for i>=2 (10 jerk samples)
            v += a * 0.1
            ep1_samples.append(self._spd("ep1", i // 2, i % 2, round(0.1 * i, 1), v))
        # Episode 2: 1 jerk sample of 11.0 m/s^3 (a_1=0.0, a_2=1.1 -> |j_2|=11.0)
        ep2_samples = [
            self._spd("ep2", 0, 0, 0.0, 10.0),
            self._spd("ep2", 0, 1, 0.1, 10.0),
            self._spd("ep2", 1, 0, 0.2, 10.11),
        ]
        r1 = compute_episode_smoothness(ep1_samples)
        r2 = compute_episode_smoothness(ep2_samples)
        self.assertEqual(r1.by_scope["global"].sample_count, 10)
        self.assertIsNotNone(r1.by_scope["global"].abs_jerk_mean)
        self.assertAlmostEqual(r1.by_scope["global"].abs_jerk_mean, 1.0, places=9)  # type: ignore[arg-type]
        self.assertEqual(r2.by_scope["global"].sample_count, 1)
        self.assertIsNotNone(r2.by_scope["global"].abs_jerk_mean)
        self.assertAlmostEqual(r2.by_scope["global"].abs_jerk_mean, 11.0, places=9)  # type: ignore[arg-type]

        agg = aggregate_smoothness([r1, r2])["global"]
        self.assertAlmostEqual(agg["pooled"]["abs_jerk_mean"], 21.0 / 11.0, places=9)
        self.assertAlmostEqual(agg["episode_equal_weight"]["abs_jerk_mean"], 6.0, places=9)

    def test_max_step_gap_and_non_monotonic_speed_timestamps(self) -> None:
        with self.assertRaises(MetricInvariantError):
            compute_episode_smoothness([
                self._spd("ep", 0, 0, 0.1, 5.0),
                self._spd("ep", 0, 1, 0.1, 5.0),
            ])
        gapped = compute_episode_smoothness(
            [
                self._spd("ep", 0, 0, 0.0, 5.0),
                self._spd("ep", 0, 1, 0.1, 5.5),
                self._spd("ep", 5, 0, 1.0, 0.0),  # gap > 0.25s resets continuity
                self._spd("ep", 5, 1, 1.1, 0.0),
            ],
            config=SmoothnessConfig(max_step_gap_s=0.25),
        )
        self.assertEqual(gapped.by_scope["global"].sample_count, 0)
        self.assertEqual(gapped.by_scope["global"].harsh_brake_onset_count, 0)


class TestCompletenessAndInvariants(unittest.TestCase):
    def test_validate_ratio_strict_invariants(self) -> None:
        self.assertIsNone(validate_ratio("zero_zero", 0, 0))
        half_rate = validate_ratio("half", 1, 2, reported_rate=0.5)
        self.assertIsNotNone(half_rate)
        self.assertAlmostEqual(half_rate, 0.5, places=12)  # type: ignore[arg-type]

        for label, args, kwargs in [
            ("missing_denom", ("m", 0, None), {}),
            ("pos_count_zero_denom", ("m", 1, 0), {}),
            ("zero_denom_fake_zero_rate", ("m", 0, 0), {"reported_rate": 0.0}),
            ("zero_denom_nan_rate", ("m", 0, 0), {"reported_rate": float("nan")}),
            ("neg_count", ("m", -1, 5), {}),
            ("neg_denom", ("m", 0, -1), {}),
            ("count_gt_denom", ("m", 6, 5), {}),
            ("rate_contradiction", ("m", 1, 4), {"reported_rate": 0.5}),
            ("bool_count", ("m", True, 2), {}),
            ("bool_denom", ("m", 1, True), {}),
        ]:
            with self.subTest(case=label):
                with self.assertRaises(MetricInvariantError):
                    validate_ratio(*args, **kwargs)

    def test_main_vs_drain_separation_and_collision_sum(self) -> None:
        main_ok = PhaseCompleteness(
            phase="main",
            av_arrived_safely=15,
            av_denominator=15,
            cyclist_arrived_safely=10,
            cyclist_denominator=10,
            collisions_total=0,
            collisions_av_cyclist=0,
            collisions_av_motor=0,
            collisions_other=0,
            timeouts=0,
            timeout_denominator=1,
            deadlocks=0,
            deadlock_denominator=1,
            red_light_crossings=0,
            red_light_opportunities=0,
            infeasible_commands=1,
            commands_total=100,
            send_failures=0,
            send_attempts=100,
        )
        self.assertIsNone(main_ok.rates()["red_light_crossing_rate"].rate)
        drain_ok = PhaseCompleteness(
            phase="drain",
            av_arrived_safely=0,
            av_denominator=0,
            cyclist_arrived_safely=2,
            cyclist_denominator=2,
            collisions_total=1,
            collisions_av_cyclist=0,
            collisions_av_motor=1,
            collisions_other=0,
            timeouts=0,
            timeout_denominator=1,
            deadlocks=0,
            deadlock_denominator=1,
            red_light_crossings=0,
            red_light_opportunities=0,
            infeasible_commands=0,
            commands_total=0,
            send_failures=0,
            send_attempts=0,
            drain_entered=True,
            drain_substeps=20,
            drain_duration_s=2.0,
        )
        self.assertEqual(drain_ok.collisions_av_motor, 1)
        self.assertEqual(main_ok.collisions_total, 0)

        # Drain activity forbidden on phase="main"
        with self.assertRaises(MetricInvariantError):
            PhaseCompleteness(
                phase="main",
                av_arrived_safely=1,
                av_denominator=1,
                cyclist_arrived_safely=1,
                cyclist_denominator=1,
                collisions_total=0,
                collisions_av_cyclist=0,
                collisions_av_motor=0,
                collisions_other=0,
                timeouts=0,
                timeout_denominator=1,
                deadlocks=0,
                deadlock_denominator=1,
                red_light_crossings=0,
                red_light_opportunities=0,
                infeasible_commands=0,
                commands_total=1,
                send_failures=0,
                send_attempts=1,
                drain_entered=True,
            )

        # Collision subtype sum mismatch
        with self.assertRaises(MetricInvariantError):
            PhaseCompleteness(
                phase="main",
                av_arrived_safely=1,
                av_denominator=1,
                cyclist_arrived_safely=1,
                cyclist_denominator=1,
                collisions_total=2,
                collisions_av_cyclist=1,
                collisions_av_motor=0,
                collisions_other=0,
                timeouts=0,
                timeout_denominator=1,
                deadlocks=0,
                deadlock_denominator=1,
                red_light_crossings=0,
                red_light_opportunities=0,
                infeasible_commands=0,
                commands_total=1,
                send_failures=0,
                send_attempts=1,
            )


class TestVersionedSchemaAndExport(unittest.TestCase):
    def test_schema_isolation_id_linkage_and_optional_event_window_export(self) -> None:
        # Confirm events.py does not import legacy metrics/protocol/conflicts
        mod_file = sys.modules["marl_decision.envs.events"].__file__
        assert mod_file is not None
        with open(mod_file, encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("from marl_decision.envs.metrics", src)
        self.assertNotIn("from marl_decision.protocol", src)
        self.assertNotIn("from marl_decision.envs.conflicts", src)

        acc = TTCAccumulator(TTCConfig(prediction_horizon_s=3.0))
        acc.record_pair(
            OBBKinematics("av_0", 0.0, 0.0, 0.0, 4.0, 2.0, vx=5.0, vy=0.0, role="av"),
            OBBKinematics("cyc_0", 14.0, 0.0, 0.0, 4.0, 2.0, vx=0.0, vy=0.0, role="cyclist"),
            sim_time=1.0,
            phase="main",
        )
        smooth = compute_episode_smoothness([
            SpeedSample("run1", "env0", "ep1", "av_0", 0, 0, 0.0, 5.0),
            SpeedSample("run1", "env0", "ep1", "av_0", 0, 1, 0.1, 5.0),
            SpeedSample("run1", "env0", "ep1", "av_0", 1, 0, 0.2, 5.1),
        ])
        comp_main = PhaseCompleteness(
            phase="main",
            av_arrived_safely=1,
            av_denominator=1,
            cyclist_arrived_safely=1,
            cyclist_denominator=1,
            collisions_total=0,
            collisions_av_cyclist=0,
            collisions_av_motor=0,
            collisions_other=0,
            timeouts=0,
            timeout_denominator=1,
            deadlocks=0,
            deadlock_denominator=1,
            red_light_crossings=0,
            red_light_opportunities=0,
            infeasible_commands=0,
            commands_total=1,
            send_failures=0,
            send_attempts=1,
        )
        w_normal = EventWindowRecord(
            run_id="run1",
            env_id="env0",
            episode_id="ep1",
            vehicle_id="av_0",
            decision_step=0,
            substep=0,
            sim_time=0.0,
            phase="main",
            event_type="normal_substep",
            is_failure=False,
            payload={"speed": 5.0},
        )
        w_fail = EventWindowRecord(
            run_id="run1",
            env_id="env0",
            episode_id="ep1",
            vehicle_id="av_0",
            decision_step=1,
            substep=0,
            sim_time=0.2,
            phase="main",
            event_type="infeasible_command",
            is_failure=True,
            payload={"excess_mps": 0.4},
        )
        self.assertEqual(w_fail.window_key, ("run1", "env0", "ep1", "av_0", 1, 0))

        rep = EpisodeEventReport(
            run_id="run1",
            env_id="env0",
            episode_id="ep1",
            pet_events=(),
            ttc_main=acc.summarize(phase="main", pair_type="all"),
            smoothness_main=smooth,
            completeness_main=comp_main,
            event_windows=(w_normal, w_fail),
        )

        # Default export omits non-failure event windows while retaining stats & failure samples
        default_dict = rep.to_dict()
        self.assertEqual(default_dict["schema_version"], SCHEMA_VERSION)
        self.assertFalse(default_dict["legacy_metrics_compatible"])
        self.assertFalse(default_dict["legacy_cyc_ttc3_reused"])
        self.assertFalse(default_dict["event_windows_included"])
        self.assertNotIn("event_windows", default_dict)
        self.assertEqual(default_dict["event_window_count_omitted"], 2)
        self.assertEqual(len(default_dict["failure_samples"]), 1)
        self.assertEqual(default_dict["failure_samples"][0]["window_key"], ["run1", "env0", "ep1", "av_0", 1, 0])

        # Opt-in export includes all event windows
        full_dict = rep.to_dict(include_event_windows=True)
        self.assertTrue(full_dict["event_windows_included"])
        self.assertEqual(len(full_dict["event_windows"]), 2)

        # Aggregate summary is reward-independent
        agg = aggregate_episode_reports([rep])
        self.assertEqual(agg["schema_version"], SCHEMA_VERSION)
        self.assertTrue(agg["reward_variant_comparable"])
        self.assertIn("external_selection_summary", agg)
        self.assertNotIn("event_windows", agg["per_episode"][0])

        # Mismatched window lineage rejected
        bad_win = EventWindowRecord(
            run_id="run1",
            env_id="env0",
            episode_id="OTHER",
            vehicle_id="av_0",
            decision_step=0,
            substep=0,
            sim_time=0.0,
            phase="main",
            event_type="normal_substep",
            is_failure=False,
        )
        with self.assertRaises(MetricInvariantError):
            EpisodeEventReport(
                run_id="run1",
                env_id="env0",
                episode_id="ep1",
                pet_events=(),
                ttc_main=acc.summarize(phase="main", pair_type="all"),
                smoothness_main=smooth,
                completeness_main=comp_main,
                event_windows=(bad_win,),
            )

        # Mismatched schema_version rejected
        with self.assertRaises(MetricInvariantError):
            EpisodeEventReport(
                run_id="run1",
                env_id="env0",
                episode_id="ep1",
                pet_events=(),
                ttc_main=acc.summarize(phase="main", pair_type="all"),
                smoothness_main=smooth,
                completeness_main=comp_main,
                schema_version="legacy_v0",
            )

        # Mismatched ttc_by_pair_type_main phase or pair_type key rejected
        with self.assertRaises(MetricInvariantError):
            EpisodeEventReport(
                run_id="run1",
                env_id="env0",
                episode_id="ep1",
                pet_events=(),
                ttc_main=acc.summarize(phase="main", pair_type="all"),
                ttc_by_pair_type_main={"av_cyclist": acc.summarize(phase="drain", pair_type="av_cyclist")},
                smoothness_main=smooth,
                completeness_main=comp_main,
            )
        with self.assertRaises(MetricInvariantError):
            EpisodeEventReport(
                run_id="run1",
                env_id="env0",
                episode_id="ep1",
                pet_events=(),
                ttc_main=acc.summarize(phase="main", pair_type="all"),
                ttc_by_pair_type_main={"av_cyclist": acc.summarize(phase="main", pair_type="av_motor")},
                smoothness_main=smooth,
                completeness_main=comp_main,
            )

        # Mismatched pet_risk_threshold_s and pet_max_interaction_gap_s across aggregated reports rejected
        rep_other_pet = EpisodeEventReport(
            run_id="run1",
            env_id="env0",
            episode_id="ep2",
            pet_events=(),
            ttc_main=acc.summarize(phase="main", pair_type="all"),
            smoothness_main=smooth,
            completeness_main=comp_main,
            pet_risk_threshold_s=2.0,
        )
        with self.assertRaises(MetricInvariantError):
            aggregate_episode_reports([rep, rep_other_pet])
        rep_other_gap = EpisodeEventReport(
            run_id="run1",
            env_id="env0",
            episode_id="ep3",
            pet_events=(),
            ttc_main=acc.summarize(phase="main", pair_type="all"),
            smoothness_main=smooth,
            completeness_main=comp_main,
            pet_max_interaction_gap_s=20.0,
        )
        with self.assertRaises(MetricInvariantError):
            aggregate_episode_reports([rep, rep_other_gap])

        # P1-03.4 & P1-02.4: multi-episode aggregation preserves independent av_cyclist TTC
        # (pair-instance AND substep) and separates main/drain/cross_phase PET.
        cfg_t = TTCConfig(prediction_horizon_s=3.0)
        a1 = TTCAccumulator(cfg_t, run_id="run1", env_id="env0", episode_id="eA")
        a1.record_pair(
            OBBKinematics("av_0", 0.0, 0.0, 0.0, 4.0, 2.0, vx=5.0, vy=0.0, role="av"),
            OBBKinematics("cyc_0", 11.5, 0.0, 0.0, 4.0, 2.0, vx=0.0, vy=0.0, role="cyclist"),  # 1.5s
            sim_time=0.1,
            decision_step=0,
            substep=0,
        )
        a1.record_pair(
            OBBKinematics("av_0", 0.0, 0.0, 0.0, 4.0, 2.0, vx=5.0, vy=0.0, role="av"),
            OBBKinematics("m_0", 29.0, 0.0, 0.0, 4.0, 2.0, vx=0.0, vy=0.0, role="motor"),  # 5.0s
            sim_time=0.1,
            decision_step=0,
            substep=0,
        )
        a1.record_pair(
            OBBKinematics("av_0", 0.0, 0.0, 0.0, 4.0, 2.0, vx=5.0, vy=0.0, role="av"),
            OBBKinematics("cyc_0", 14.0, 0.0, 0.0, 4.0, 2.0, vx=0.0, vy=0.0, role="cyclist"),  # 2.0s drain
            sim_time=5.0,
            phase="drain",
            decision_step=25,
            substep=0,
        )
        a2 = TTCAccumulator(cfg_t, run_id="run1", env_id="env0", episode_id="eB")
        a2.record_pair(
            OBBKinematics("av_0", 0.0, 0.0, 0.0, 4.0, 2.0, vx=5.0, vy=0.0, role="av"),
            OBBKinematics("cyc_0", 16.5, 0.0, 0.0, 4.0, 2.0, vx=0.0, vy=0.0, role="cyclist"),  # 2.5s
            sim_time=0.1,
            decision_step=0,
            substep=0,
        )
        z_t = ZoneSpec(zone_id="zt", kind="crossing", polygon=_rect(0.0, 0.0, 4.0, 4.0))
        pet_m = match_zone_pet_events(
            z_t,
            {
                "av_0": [OccupancyInterval("zt", "crossing", z_t.boundary_semantics, "av_0", 1, 1.0, 2.0, True, "cleared", "main", "main")],
                "cyc_0": [OccupancyInterval("zt", "crossing", z_t.boundary_semantics, "cyc_0", 1, 2.8, 3.5, True, "cleared", "main", "main")],
            },
        )
        pet_d = match_zone_pet_events(
            z_t,
            {
                "av_0": [OccupancyInterval("zt", "crossing", z_t.boundary_semantics, "av_0", 1, 10.0, 11.0, True, "cleared", "drain", "drain")],
                "cyc_0": [OccupancyInterval("zt", "crossing", z_t.boundary_semantics, "cyc_0", 1, 11.5, 12.0, True, "cleared", "drain", "drain")],
            },
        )
        rA = EpisodeEventReport(
            run_id="run1",
            env_id="env0",
            episode_id="eA",
            pet_events=pet_m,
            ttc_main=a1.summarize(phase="main", pair_type="all"),
            ttc_drain=a1.summarize(phase="drain", pair_type="all"),
            ttc_by_pair_type_main={
                "av_cyclist": a1.summarize(phase="main", pair_type="av_cyclist"),
                "av_motor": a1.summarize(phase="main", pair_type="av_motor"),
            },
            ttc_by_pair_type_drain={
                "av_cyclist": a1.summarize(phase="drain", pair_type="av_cyclist"),
            },
            smoothness_main=smooth,
            completeness_main=comp_main,
        )
        rB = EpisodeEventReport(
            run_id="run1",
            env_id="env0",
            episode_id="eB",
            pet_events=pet_d,
            ttc_main=a2.summarize(phase="main", pair_type="all"),
            ttc_by_pair_type_main={
                "av_cyclist": a2.summarize(phase="main", pair_type="av_cyclist"),
            },
            smoothness_main=smooth,
            completeness_main=comp_main,
        )
        agg2 = aggregate_episode_reports([rA, rB])
        ac_main = agg2["external_selection_summary"]["ttc_av_cyclist_main"]
        all_main = agg2["external_selection_summary"]["ttc_main"]
        self.assertEqual(agg2["ttc_av_cyclist_main"], ac_main)
        self.assertEqual(ac_main["evaluated_pair_instances"], 2)
        self.assertEqual(ac_main["pair_instance_ttc_lt_2s_count"], 1)
        self.assertEqual(ac_main["pair_instance_ttc_lt_3s_count"], 2)
        self.assertAlmostEqual(ac_main["pair_instance_ttc_lt_2s_rate"], 0.5, places=12)
        self.assertAlmostEqual(ac_main["pair_instance_ttc_lt_3s_rate"], 1.0, places=12)
        self.assertEqual(ac_main["evaluated_substeps"], 2)
        self.assertAlmostEqual(ac_main["substep_ttc_lt_2s_rate"], 0.5, places=12)
        # All pairs includes the 1 safe av_motor pair (3 pair instances, 2 substeps)
        self.assertEqual(all_main["evaluated_pair_instances"], 3)
        self.assertAlmostEqual(all_main["pair_instance_ttc_lt_2s_rate"], 1.0 / 3.0, places=12)
        self.assertEqual(agg2["drain_summary"]["ttc_av_cyclist_drain"]["evaluated_pair_instances"], 1)
        self.assertEqual(agg2["drain_summary"]["ttc_av_cyclist_drain"]["pair_instance_ttc_lt_3s_count"], 1)
        # Main PET excludes drain event (1 main, 1 drain, 0 cross_phase)
        self.assertEqual(agg2["external_selection_summary"]["pet_summary"]["valid_encounter_count"], 1)
        self.assertEqual(agg2["drain_summary"]["pet_drain"]["valid_encounter_count"], 1)
        self.assertEqual(agg2["drain_summary"]["pet_cross_phase"]["valid_encounter_count"], 0)
        # Config mismatch between ttc_main and ttc_by_pair_type_main rejected
        bad_ac = TTCAccumulator(TTCConfig(prediction_horizon_s=4.0)).summarize(phase="main", pair_type="av_cyclist")
        with self.assertRaises(MetricInvariantError):
            EpisodeEventReport(
                run_id="run1",
                env_id="env0",
                episode_id="eBad",
                pet_events=(),
                ttc_main=a1.summarize(phase="main", pair_type="all"),
                ttc_by_pair_type_main={"av_cyclist": bad_ac},
                smoothness_main=smooth,
                completeness_main=comp_main,
            )


if __name__ == "__main__":
    unittest.main()
