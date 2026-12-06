"""Stage 1 unit tests: route-aware turn intent, collision pair metrics, and hard-constraint selection."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import sumolib

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marl_decision.envs.metrics import MetricsTracker
from marl_decision.envs.observation import (
    CollisionRecord,
    SimSnapshot,
    VehicleState,
    _extract_next_turn_intent,
)
from scripts.train import check_eval_hard_constraints, compute_eval_selection_score


class TestStage1BenchmarkAndMetrics(unittest.TestCase):
    def test_route_aware_turn_intent_approaching_and_inside_junction(self) -> None:
        net = sumolib.net.readNet(str(REPO_ROOT / "maps" / "utbm" / "utbm_2int.net.xml"))
        # Find a real left-turn route transition into junction 322634672:
        # -923147757#0 -> -572710286#3 (left turn at NW junction 322634672).
        e_from = net.getEdge("-923147757#0")
        e_to = net.getEdge("-572710286#3")
        conns = e_from.getOutgoing().get(e_to, ())
        self.assertTrue(conns, "Expected connection -923147757#0 -> -572710286#3")
        via_lane = str(conns[0].getViaLaneID())
        via_road = via_lane.rsplit("_", 1)[0]
        direction = str(conns[0].getDirection()).lower()
        self.assertEqual(direction, "l")

        # Preceding edge on the same approach (before 0.2m stub -923147757#0)
        prev_edges = [e.getID() for e in e_from.getIncoming() if e.allows("passenger")]
        self.assertTrue(prev_edges)
        route = (prev_edges[0], "-923147757#0", "-572710286#3", "-572710286#2")

        # 1. Approaching on prev edge: must report LEFT (1, 0, 0), not masked by straight stub!
        intent_approach = _extract_next_turn_intent(
            conn=None,
            vid="av_1",
            net=net,
            route=route,
            route_index=0,
            road_id=prev_edges[0],
            lane_id=f"{prev_edges[0]}_0",
            is_in_junction=False,
            rem_on_lane=10.0,
            perception_range=60.0,
        )
        self.assertEqual(intent_approach, (1.0, 0.0, 0.0))

        # 2. Inside internal junction lane :322634672_...: must HOLD LEFT (1, 0, 0), NOT flip to straight!
        intent_inside = _extract_next_turn_intent(
            conn=None,
            vid="av_1",
            net=net,
            route=route,
            route_index=1,
            road_id=via_road,
            lane_id=via_lane,
            is_in_junction=True,
            rem_on_lane=3.0,
            perception_range=60.0,
        )
        self.assertEqual(intent_inside, (1.0, 0.0, 0.0))

    def test_collision_pair_counts_and_junction_stop_metrics(self) -> None:
        mt = MetricsTracker(step_length=0.1)
        mt.reset(expected_av_ids=("av_0", "av_1"), expected_cyclist_ids=("bike_0",))

        snap1 = SimSnapshot(
            sim_time=10.0,
            vehicles={
                "av_0": VehicleState("av_0", 0.0, 0.0, speed=0.0, is_av=True, is_in_junction=True, dist_to_junction=0.0),
                "av_1": VehicleState("av_1", 10.0, 0.0, speed=0.0, is_av=True, is_in_junction=False, dist_to_junction=2.5),
                "hdv_0": VehicleState("hdv_0", 20.0, 0.0, speed=5.0, is_av=False),
                "bike_0": VehicleState("bike_0", 30.0, 0.0, speed=4.0, vclass="bicycle"),
            },
            collisions=(
                CollisionRecord("av_0", "hdv_0", "passenger", "passenger", lane_id=":j_0_0"),
                CollisionRecord("av_1", "bike_0", "passenger", "bicycle", lane_id="e_1_0"),
            ),
            av_ids=("av_0", "av_1"),
            cyclist_ids=("bike_0",),
        )
        mt.update(snap1)
        m = mt.compute()
        self.assertEqual(m.total_collisions, 2)
        self.assertEqual(m.cyclist_collisions, 1)
        self.assertEqual(m.collision_pair_counts["av_hdv"], 1)
        self.assertEqual(m.collision_pair_counts["av_cyclist"], 1)
        self.assertEqual(m.collision_pair_counts["av_av"], 0)
        self.assertEqual(len(m.collision_events), 2)
        self.assertEqual(m.av_in_junction_stop_substeps, 1)
        self.assertEqual(m.av_stopline_stop_substeps, 1)

    def test_hard_constraint_eval_selection_score_and_fallback(self) -> None:
        feasible_sum = {
            "mean_av_return": {"mean": 10.0},
            "av_passing_rate_pct": {"mean": 92.0, "count": 100},
            "collision_rate_pct": {"mean": 3.0, "count": 100},
            "cyclist_collision_rate_pct": {"mean": 0.0},
            "gridlock_rate_pct": {"mean": 0.0},
            "av_timeout_rate_pct": {"mean": 25.0},
            "av_in_junction_stop_time_s": {"mean": 3.5},
            "av_cyclist_ttc_risk_rate_pct": {"mean": 6.2},
            "av_cyclist_max_drac_mps2": {"mean": 3.2, "p95": 7.4},
            "max_drac_mps2": {"mean": 12.5, "p50": 10.5, "cap_share_pct": 18.0},
            "collision_pair_totals": {"av_av": 1, "av_hdv": 0, "av_cyclist": 0, "hdv_hdv": 2},
        }
        infeasible_high_ret = {
            "mean_av_return": {"mean": 45.0},
            "av_passing_rate_pct": {"mean": 82.0, "count": 100},
            "collision_rate_pct": {"mean": 1.0, "count": 100},
            "cyclist_collision_rate_pct": {"mean": 0.0},
            "gridlock_rate_pct": {"mean": 0.0},
            "av_timeout_rate_pct": {"mean": 55.0},
            "av_in_junction_stop_time_s": {"mean": 6.2},
            "av_cyclist_ttc_risk_rate_pct": {"mean": 6.5},
            "av_cyclist_max_drac_mps2": {"mean": 3.0, "p95": 6.0},
            "max_drac_mps2": {"mean": 6.0},
            "collision_pair_totals": {"av_av": 0, "av_hdv": 1, "av_cyclist": 0, "hdv_hdv": 0},
        }
        ok1, r1 = check_eval_hard_constraints(feasible_sum)
        ok2, r2 = check_eval_hard_constraints(infeasible_high_ret)
        self.assertTrue(ok1, r1)
        self.assertEqual(r1, [])
        self.assertFalse(ok2)
        self.assertTrue(any("AVPass" in x for x in r2))
        self.assertTrue(any("TO" in x for x in r2))
        self.assertTrue(any("InJStop" in x for x in r2))
        self.assertGreater(
            compute_eval_selection_score(feasible_sum),
            compute_eval_selection_score(infeasible_high_ret),
        )

    def test_stage3_exit_gate_isolates_hdv_hdv_and_enforces_cycdrac_p95_and_cycttc(self) -> None:
        """Stage 3 exit gate: HDV-HDV never fails AV motor; AV motor>1/100, CycDRAC p95>=8, CycTTC>7 fail."""
        base = {
            "mean_av_return": {"mean": 18.0},
            "av_passing_rate_pct": {"mean": 92.09, "count": 100},
            "collision_rate_pct": {"mean": 6.0, "count": 100},
            "cyclist_collision_rate_pct": {"mean": 0.0},
            "gridlock_rate_pct": {"mean": 0.0},
            "av_timeout_rate_pct": {"mean": 29.0},
            "av_in_junction_stop_time_s": {"mean": 2.95},
            "av_cyclist_ttc_risk_rate_pct": {"mean": 6.80},
            "av_cyclist_max_drac_mps2": {"mean": 3.25, "p95": 7.73},
            "max_drac_mps2": {"mean": 12.99, "p50": 12.77, "p95": 20.0, "cap_share_pct": 22.0},
            # 5 background HDV-HDV crashes + 1 AV-involved motor crash -> AV motor = 1/100 (PASS!)
            "collision_pair_totals": {"av_av": 1, "av_hdv": 0, "av_cyclist": 0, "hdv_hdv": 5},
        }
        ok, reasons = check_eval_hard_constraints(base)
        self.assertTrue(ok, reasons)

        # AV motor = 2/100 -> INFEASIBLE
        bad_motor = dict(base)
        bad_motor["collision_pair_totals"] = {"av_av": 1, "av_hdv": 1, "av_cyclist": 0, "hdv_hdv": 0}
        ok_m, r_m = check_eval_hard_constraints(bad_motor)
        self.assertFalse(ok_m)
        self.assertEqual(r_m, ["AVMotor=2/100>1/100"])

        # CycDRAC mean < 8 but p95 >= 8 -> INFEASIBLE
        bad_p95 = dict(base)
        bad_p95["av_cyclist_max_drac_mps2"] = {"mean": 3.25, "p95": 8.20}
        ok_p, r_p = check_eval_hard_constraints(bad_p95)
        self.assertFalse(ok_p)
        self.assertEqual(r_p, ["CycDRACp95=8.20>=8"])

        # 2B latest profile (CycTTC=7.84%, TO=29%) -> ONLY CycTTC fails
        like_2b_latest = dict(base)
        like_2b_latest["av_cyclist_ttc_risk_rate_pct"] = {"mean": 7.84}
        ok_2b, r_2b = check_eval_hard_constraints(like_2b_latest)
        self.assertFalse(ok_2b)
        self.assertEqual(r_2b, ["CycTTC3=7.84%>7%"])

        # Total MaxDRAC differences alone never change feasibility or score.
        low_total = dict(base)
        low_total["max_drac_mps2"] = {"mean": 5.0, "p50": 4.0, "p95": 8.0, "cap_share_pct": 0.0}
        self.assertAlmostEqual(
            compute_eval_selection_score(base), compute_eval_selection_score(low_total), places=9
        )

        # Robustness 1: missing or empty collision_pair_totals MUST NOT silently pass AV motor gate!
        for bad_val in (None, {}):
            no_pairs = dict(base)
            if bad_val is None:
                no_pairs.pop("collision_pair_totals", None)
            else:
                no_pairs["collision_pair_totals"] = bad_val
            ok_np, r_np = check_eval_hard_constraints(no_pairs)
            self.assertFalse(ok_np)
            self.assertIn("missing collision_pair_totals", r_np)

        # Robustness 2: missing CycDRAC p95 MUST NOT silently fall back to mean!
        no_p95 = dict(base)
        no_p95["av_cyclist_max_drac_mps2"] = {"mean": 3.25}
        ok_p95, r_p95 = check_eval_hard_constraints(no_p95)
        self.assertFalse(ok_p95)
        self.assertIn("missing CycDRACp95", r_p95)

    def test_aggregate_metrics_reports_p50_p95_and_cap_share(self) -> None:
        from scripts.run_baseline import aggregate_metrics

        stats_fn_input = [float(v) for v in range(1, 101)]
        import numpy as _np

        expected_p95 = float(_np.percentile(_np.asarray(stats_fn_input), 95))
        # Full-schema synthetic records (mirrors run_baseline episode_records keys).
        template = {
            "av_active_substeps": 100, "av_arrived_safely": 11, "av_cyclist_coactive_substeps": 10,
            "av_cyclist_max_drac": 1.0, "av_cyclist_min_ttc": float("inf"),
            "av_cyclist_ttc_risk_rate": 0.0, "av_cyclist_ttc_risk_steps": 0,
            "av_in_junction_stop_substeps": 0, "av_in_junction_stop_time": 0.0,
            "av_mean_speed": 5.0, "av_mean_stop_time": 0.0, "av_passing_rate": 1.0,
            "av_spawn_rate": 1.0, "av_spawned": 11, "av_stopline_stop_substeps": 0,
            "av_stopline_stop_time": 0.0, "av_timeout": False, "belief_shield_rate": 0.0,
            "collision_events": [], "collision_occurred": False,
            "collision_pair_counts": {"av_av": 0, "av_hdv": 0, "av_cyclist": 0, "hdv_hdv": 0,
                                      "hdv_cyclist": 0, "cyclist_cyclist": 0, "other": 0},
            "connector_edge_queues": {}, "cyclist_arrived_safely": 6,
            "cyclist_collision_occurred": False, "cyclist_collisions": 0,
            "cyclist_drain_censored": False, "cyclist_mean_speed": 4.0,
            "cyclist_passing_rate": 1.0, "cyclist_spawned": 6, "drac_risk_rate": 0.0,
            "drac_risk_steps": 0, "episode": 0, "gridlock": False, "max_connector_queue": 1,
            "max_drac": 0.0, "mean_av_return": 1.0, "mean_inference_ms": 1.0,
            "min_ttc": float("inf"), "num_avs": 11, "occluded_idm_blind_substeps": 0,
            "rl_steps": 100, "seed": 0, "shield_intervention_rate": 0.0, "total_collisions": 0,
            "total_substeps": 1000, "ttc_risk_rate": 0.0, "ttc_risk_steps": 0,
            "visible_shield_rate": 0.0,
        }
        recs = []
        for idx, v in enumerate(stats_fn_input):
            r = dict(template)
            r["max_drac"] = v
            r["seed"] = idx
            r["episode"] = idx + 1
            recs.append(r)
        summary = aggregate_metrics(recs)
        self.assertIn("p50", summary["max_drac_mps2"])
        self.assertIn("p95", summary["max_drac_mps2"])
        self.assertIn("cap_share_pct", summary["max_drac_mps2"])
        self.assertAlmostEqual(summary["max_drac_mps2"]["p50"], 50.5, places=6)
        self.assertAlmostEqual(summary["max_drac_mps2"]["p95"], expected_p95, places=6)
        # Values 20..100 (81/100) are >= 19.99 -> cap_share_pct = 81.0%
        self.assertAlmostEqual(summary["max_drac_mps2"]["cap_share_pct"], 81.0, places=6)

    def test_conference_pet_jerk_and_speed_std_metrics(self) -> None:
        """Verify AV-cyclist PET (exact crossing + zero parallel false positive), Mean/p95 |Jerk|, Speed Std, and aggregation."""
        tracker = MetricsTracker(step_length=0.1)
        tracker.reset(expected_av_ids=["av_0"], expected_cyclist_ids=["bike_cross", "bike_par"])

        # Simulate 3.0s @ 10Hz:
        # - bike_cross crosses (0.5, 0.5) at t = 1.0s heading +x (5 m/s)
        # - bike_par rides parallel in adjacent bike lane at x = 3.2m (must NOT trigger PET!)
        # - av_0 travels along x = 0.5m heading +y, entering (0.5, 0.5) at t = 2.2s (exact PET = 1.2s < 1.5s)
        #   with constant accel +2.0 m/s^2 for t <= 1.0s then constant decel -1.0 m/s^2 -> known jerk impulse!
        v_av = 2.0
        y_av = -8.0
        for step in range(30):
            t = round(step * 0.1, 2)
            # AV speed profile: accelerate +2.0 m/s^2 until t=1.0, then coast (0.0 m/s^2)
            if step == 0:
                v_av = 2.0
            elif step <= 10:
                v_av = 2.0 + 0.2 * step  # a = +2.0 m/s^2
            else:
                v_av = 4.0  # a = 0.0 m/s^2 -> single jerk jump |0 - 2| / 0.1 = 20 m/s^3 at step=11
            y_av = -7.7 + 0.35 * step  # front bumper (y + 1.4) reaches y=0.5 around step 19..20 (t~2.0s)
            # Place bike_cross at (0.5, 0.5) specifically at t = 1.0s (step=10)
            bx = 0.5 + (step - 10) * 0.6
            snap = SimSnapshot(
                sim_time=t,
                av_ids=("av_0",),
                vehicles={
                    "av_0": VehicleState(
                        veh_id="av_0", x=0.5, y=y_av, speed=v_av, angle_deg=0.0, is_av=True
                    ),
                    "bike_cross": VehicleState(
                        veh_id="bike_cross", x=bx, y=0.5, speed=6.0, angle_deg=90.0, vclass="bicycle"
                    ),
                    "bike_par": VehicleState(
                        veh_id="bike_par", x=3.5, y=y_av, speed=4.0, angle_deg=0.0, vclass="bicycle"
                    ),
                },
            )
            tracker.update(snap)

        ep = tracker.compute()
        # Only bike_cross encroached (bike_par at x=3.5m produced ZERO false PET!)
        self.assertEqual(ep.av_cyclist_pet_events, 1)
        self.assertTrue(ep.av_cyclist_pet_risk_occurred)
        self.assertEqual(ep.av_cyclist_pet_below_1p5s_count, 1)
        self.assertAlmostEqual(ep.av_cyclist_pet_below_1p5s_rate, 1.0, places=6)
        self.assertGreater(ep.av_cyclist_min_pet, 0.5)
        self.assertLess(ep.av_cyclist_min_pet, 1.5)
        # Jerk: 28 jerk samples, 27 are 0.0, 1 is 20.0 m/s^3 -> mean = 20/28 = 0.7143
        self.assertAlmostEqual(ep.av_mean_abs_jerk, 20.0 / 28.0, places=4)
        self.assertGreater(ep.av_speed_std, 0.3)

        # Verify aggregate_metrics exposes all new conference keys
        from scripts.run_baseline import aggregate_metrics
        rec = ep.to_dict()
        rec.update({"episode": 1, "seed": 0, "rl_steps": 15, "num_avs": 1, "mean_av_return": 10.0, "mean_inference_ms": 2.0})
        agg = aggregate_metrics([rec])
        for key in (
            "av_cyclist_min_pet_s",
            "av_cyclist_pet_below_1p5s_ep_pct",
            "av_cyclist_pet_below_1p5s_event_rate_pct",
            "av_mean_abs_jerk_mps3",
            "av_p95_abs_jerk_mps3",
            "av_speed_std_mps",
        ):
            self.assertIn(key, agg)


if __name__ == "__main__":
    unittest.main()
