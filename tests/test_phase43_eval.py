"""Offline checks for the external Phase 4.3 evaluation runner. No model or SUMO required."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts.analysis.phase43 import run
from scripts.analysis.phase43.analyze import exposure, pet_counts, pool, summarize
from scripts.analysis.phase43.observer import (
    Collector, diagnostics, episode_state, legacy_rows, observe, raw_argmax_tap,
    record_windows, window_class,
)
from scripts.analysis.phase43.plan import ROOT, Round
from scripts.analysis.phase43.results import Result, read, write
from marl_decision.envs.conflicts import summarize_exposure_and_missed_selection
from marl_decision.envs.events import build_pet_summary
from marl_decision.envs.observation import ObservationConfig


class MechanismTests(unittest.TestCase):
    def test_interval_boundaries(self):
        def pair(end, start, clearance=0.5):
            return window_class([dict(start_s=0, end_s=end), dict(start_s=start, end_s=3)],
                                clearance)

        key, flags = pair(1, 1)
        self.assertEqual(key, "ge_2_disjoint")
        self.assertTrue(flags["endpoint_only"])
        self.assertFalse(flags["finite_strict"])
        self.assertTrue(flags["finite_clearance"])
        self.assertEqual(pair(1.1, 1)[0], "ge_2_finite_overlap")
        self.assertEqual(pair(None, 1)[0], "ge_2_unknown_exit_only_overlap")
        self.assertTrue(pair(1, 1.5)[1]["finite_clearance"])
        self.assertFalse(pair(1, 1.5, 0.4)[1]["finite_clearance"])

    def test_window_domains_and_deduplication(self):
        state = episode_state(True)
        row = SimpleNamespace(
            active_windows=[dict(start_s=5, end_s=7), dict(start_s=5.1, end_s=None)],
            conflict_windows=[dict(cyclist_id="a")], blocked=True,
            blocking_windows=[dict(cyclist_id="a", reason="inside_overlap"),
                              dict(cyclist_id="b", reason="inside_unknown_exit"),
                              dict(cyclist_id="c", reason="inside_clear_beyond_preview")],
        )
        config = SimpleNamespace(clearance_s=0.5, preview_s=5)
        record_windows(state, [None, row, row], config, dict(decisions=1))
        self.assertEqual(state["m2_win_in_horizon"]["1"]["decisions"], 1)
        self.assertEqual(state["m2_win_all"]["ge_2_unknown_exit_only_overlap"]["decisions"], 1)
        self.assertEqual(state["m2_pred_conflict_union"]["ge_2"]["decisions"], 1)
        self.assertEqual(state["m2_pred_conflict_outside_only"]["1"]["decisions"], 1)
        row.conflict_windows = []
        row.blocking_windows = row.blocking_windows[-1:]
        record_windows(state, [row], config, dict(decisions=1))
        self.assertEqual(state["m2_pred_conflict_union"]["0"]["decisions"], 1)

    def test_shadow_masks_and_emergency(self):
        row = dict(env=np.array([True, True]), diag_safe_feasible_mask=np.array([False, True]),
                   support=np.array([False, True]), p=np.array([0.75, 0.25]),
                   raw_unsafe_prob_mass=0.75, autonomous_safe_selected=False)
        shadow = diagnostics(row, 0, True)
        self.assertEqual(shadow["safety_blocked"], 0)
        self.assertEqual(shadow["D_constrained_sum"], 0.75)
        self.assertEqual(diagnostics(row, 1, False)["safety_blocked"], 1)
        row["diag_safe_feasible_mask"][:] = False
        emergency = diagnostics(row, 1, False)
        self.assertEqual(emergency["empty"], 1)
        self.assertNotIn("A_sum", emergency)
        row.update(legacy_safety_mask=row["env"], m2_preview_mask=row["env"])
        with self.assertRaises(ValueError):
            diagnostics(row, 1, False)

    def test_pooling_counts_extrema_and_missing_coverage(self):
        data = [dict(min_pet_s=None, vis_count_max=6, n=2),
                dict(min_pet_s=0.5, vis_count_max=3, n=1)]
        self.assertEqual(pool(data), dict(min_pet_s=0.5, vis_count_max=6, n=3))
        with self.assertRaises(ValueError):
            pool([None, 0])

    def test_callbacks_restored_on_error(self):
        rb = SimpleNamespace(_build_policy_for_env=object(), _build_phase1_episode_dict=object())
        before = vars(rb).copy()
        with self.assertRaises(RuntimeError), observe(rb):
            raise RuntimeError("interrupted")
        self.assertEqual(vars(rb), before)

    def test_approval_before_any_preflight(self):
        with patch.object(run, "build_plan") as plan, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run.main(["--mode", "confirm"])
            with self.assertRaises(SystemExit):
                run.main(["--mode", "confirm", "--i-approve"])
            plan.assert_not_called()

    def test_start_s_required_and_max_cyclists_from_config(self):
        with self.assertRaisesRegex(ValueError, "start_s"):
            window_class([dict(start_s=None, end_s=1.0)], 0.5)
        with self.assertRaisesRegex(ValueError, "start_s"):
            record_windows(
                episode_state(True),
                [SimpleNamespace(active_windows=[dict(start_s=None, end_s=1.0)],
                                 conflict_windows=[], blocking_windows=[], blocked=False)],
                SimpleNamespace(clearance_s=0.5, preview_s=5.0),
                dict(decisions=1),
            )

        # Configure max_cyclists=4 with 6 visible cyclists where top-4 sets differ
        # (c4 and c5 swap at slots 3/4) while top-6 sets would otherwise be identical.
        near = [(float(i), f"c{i}", None, 0.0) for i in range(6)]
        rel = [near[i] for i in (0, 1, 2, 4, 3, 5)]
        stub_env = SimpleNamespace(
            m2=None,
            m2_mode=None,
            _needs_row_context=True,
            _row_context=object(),
            _last_snapshot=object(),
            obs_config=ObservationConfig(max_cyclists=4, row_features=True, cyclist_slot_order="relevance"),
            obs_builder=SimpleNamespace(
                select_visible_cyclists=lambda snap, aid, *, slot_order=None, max_cyclists=None: (
                    near if slot_order == "nearest" else rel[:max_cyclists]
                )
            ),
        )
        stub_policy = SimpleNamespace(select_actions=lambda obs, infos: {})
        with patch("marl_decision.envs.observation.ObservationBuilder", return_value=stub_env.obs_builder), \
             ExitStack() as stack:
            col = Collector(stub_env, stub_policy, stack)
            sample = dict(decisions=1)
            n = col.visibility("av_0", sample)
            self.assertEqual(n, 6)
            self.assertEqual(sample["set_diff"], 1)
            self.assertEqual(col.slots[0, "av_0"], ({"c0", "c1", "c2", "c3"}, {"c0", "c1", "c2", "c4"}))

    def test_exact_raw_argmax_under_float32_softmax_tie(self):
        logits = torch.tensor([[0.0, 1e-8, -1e9]], dtype=torch.float32)
        p = logits.softmax(-1).numpy()[0]
        self.assertEqual(int(p.argmax()), 0)
        self.assertEqual(int(logits.argmax(-1).item()), 1)

        env_t = torch.tensor([[True, True, False]])
        safe_np = np.array([[True, False, False]])
        support_t = torch.tensor([[True, False, False]])
        policy = SimpleNamespace(
            shield=SimpleNamespace(enabled=True, last_diag_safety_mask=safe_np),
            policy=SimpleNamespace(logits_from_features=lambda *a, **kw: (logits, logits.argmax(-1), support_t, logits)),
        )
        with ExitStack() as stack:
            rows = legacy_rows(policy, stack)
            policy.policy.logits_from_features(env_mask=env_t)
        self.assertEqual(rows[0]["raw"], 1)
        self.assertFalse(rows[0]["autonomous_safe_selected"])
        out_leg = diagnostics(rows[0], action=0, shadow=False)
        self.assertEqual((out_leg["A_sum"], out_leg["det_changed"], out_leg["safety_blocked"]), (0, 1, 1))

        # Verify M2 raw_argmax_tap + Collector overrides p.argmax()=0 with out[1]=1.
        m2_row = dict(
            agent="av_0", env=env_t[0].numpy(), diag_safe_feasible_mask=safe_np[0],
            legacy_safety_mask=safe_np[0], m2_preview_mask=env_t[0].numpy(),
            support=support_t[0].numpy(), p=p, raw_unsafe_prob_mass=0.5,
            autonomous_safe_selected=True,
            candidates=[SimpleNamespace(active_windows=[], conflict_windows=[], blocking_windows=[], blocked=False)] * 3,
        )
        m2_env = SimpleNamespace(
            m2=SimpleNamespace(clearance_s=0.5, preview_s=5.0), m2_mode="enforce",
            _needs_row_context=False, _row_context=None, _last_snapshot=object(),
            obs_config=SimpleNamespace(max_cyclists=6),
            obs_builder=SimpleNamespace(select_visible_cyclists=lambda *a, **kw: []),
        )
        m2_policy = SimpleNamespace(
            shield=SimpleNamespace(enabled=True, m2=SimpleNamespace(last=[m2_row])),
            policy=SimpleNamespace(logits_from_features=lambda *a, **kw: (logits, logits.argmax(-1), support_t, logits)),
            select_actions=lambda obs, infos: (m2_policy.policy.logits_from_features(env_mask=env_t), {"av_0": 0})[1],
        )
        with ExitStack() as stack:
            col = Collector(m2_env, m2_policy, stack)
            col.select_actions({"av_0": np.zeros(1)}, {"av_0": {"active": True}})
        ov = col.state["overall"]
        self.assertEqual((ov["A_sum"], ov["det_changed"], ov["safety_blocked"]), (0, 1, 1))


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        spec = dict(round_id="example", policy="idm", m2_mode=None, env_config="env.yaml",
                    train_seed=None, checkpoint=None)
        identity = dict(checkpoint_sha256=None, config_hash="expected", use_shield_override=None)
        self.result = Result(Round(spec, identity), Path(folder.name), 10000, 2)
        pet = build_pet_summary([]).to_dict()
        exp_raw = summarize_exposure_and_missed_selection([], distance_window_m=35.0, tls_buckets=("g/G",)).to_dict()
        act_main = dict(evaluated_commands=0, command_kinematically_infeasible_count=0,
                        actual_speed_tracked_commands=0, actual_speed_exceeds_command_count=0,
                        max_actual_over_cmd_mps=0.0)
        tls_main = dict(
            opportunities=2,
            red_light_crossings=0,
            red_light_crossings_by_substep_class=dict(
                strict_red=0, yellow_to_red_boundary=0,
                other_to_red_transition=0, unknown_prev_signal=0,
            ),
        )
        smooth = {k: dict(pooled=dict(abs_jerk_mean=0.0, abs_jerk_p99=0.0))
                  for k in ("global", "potential_interaction_35m", "interaction")}
        summary = {k: dict(mean=0.0, count=2) for k in (
            "av_mean_stop_time_s", "av_in_junction_stop_time_s", "av_cyclist_max_drac_mps2",
            "cyclist_collision_rate_pct")}
        for k in ("av_passing_rate_pct", "cyclist_passing_rate_pct",
                  "main_cyclist_passing_rate_pct"):
            summary[k] = dict(mean=100.0, count=2)
        summary["main_total_collisions_total"] = 0
        summary["main_cyclist_collisions_total"] = 0
        summary["drain_only_collisions_total"] = 0
        summary["phase1_events"] = dict(
            events=dict(external_selection_summary=dict(smoothness_main=smooth, pet_summary=pet)),
            exposure=copy.deepcopy(exp_raw),
            actuator_compliance=dict(main=copy.deepcopy(act_main)),
            tls_stop_line_crossings=dict(main=copy.deepcopy(tls_main)),
        )
        records = [
            dict(
                seed=s, num_avs=15, safety_diag_available=False,
                safety_nonempty_decision_count=0, safety_empty_decision_count=0,
                m3_target_divergence_count=0, decision_changed_count=0, safety_blocked_count=0,
                main_total_collisions=0, main_cyclist_collisions=0, drain_only_collisions=0,
                total_collisions=0, cyclist_collisions=0, cyclist_collision_occurred=False,
                av_passing_rate=1.0, cyclist_passing_rate=1.0, main_cyclist_passing_rate=1.0,
                av_mean_stop_time=0.0, av_in_junction_stop_time=0.0, av_cyclist_max_drac=0.0,
                phase1_events=dict(
                    events=dict(failure_samples=[]),
                    tls_stop_line_crossings=dict(main=dict(opportunities=1, red_light_crossings=0)),
                    actuator_compliance=dict(main=copy.deepcopy(act_main)),
                    exposure=copy.deepcopy(exp_raw),
                ),
            )
            for s in (10000, 10001)
        ]
        self.official = dict(
            backend="libsumo", episodes=2, seed=10000, policy="idm", training_seed=None,
            env_config=str(ROOT / "env.yaml"), checkpoint=None, drain_cyclists=True,
            phase1_events=True, summary=summary, episode_records=records,
            provenance=dict(identity, evaluation_seed=10000, num_episodes=2),
        )
        episodes = [dict(seed=r["seed"], state=episode_state(False),
                         observed_pet_main={"all": pet_counts(pet)},
                         exposure_35m_gG=dict(actual=exposure(exp_raw), counterfactual_relevance=None))
                    for r in records]
        self.mechanism = summarize(spec, self.official, episodes)

    def publish(self):
        stage = self.result.begin()
        write(stage / "official.json", self.official)
        self.result.publish(stage, self.mechanism)

    def test_published_pair_and_corruption(self):
        self.assertFalse(self.result.complete())
        self.publish()
        self.assertTrue(self.result.complete())
        self.assertIsNone(self.mechanism["overall"]["A_global_pct"])
        self.assertIsNone(self.mechanism["observed_pet_main"]["all"]["combined_risk_pct"])
        self.result.path("mechanism.json").write_text("{")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.result.complete()

    def test_unmarked_legacy_outputs_do_not_trigger_replay(self):
        write(self.result.path("official.json"), self.official)
        self.result.path("mechanism.json").write_text("truncated")
        with self.assertRaisesRegex(ValueError, "refusing replay"):
            self.result.complete()

    def test_incomplete_round_and_concurrent_claim(self):
        self.result.begin()
        with self.assertRaises(FileExistsError):
            self.result.begin()
        with self.assertRaises(ValueError):
            self.result.complete()

    def test_reject_duplicate_and_unpaired_seeds(self):
        self.official["episode_records"][1]["seed"] = 10000
        with self.assertRaisesRegex(ValueError, "scenarios"):
            self.result.validate(self.official, self.mechanism)
        self.official["episode_records"][1]["seed"] = 10001
        self.mechanism["per_episode"].pop()
        with self.assertRaisesRegex(ValueError, "scenarios"):
            self.result.validate(self.official, self.mechanism)

    def test_resume_rechecks_identity_beyond_file_hashes(self):
        self.publish()
        path = self.result.path("official.json")
        data = read(path)
        for key in ("checkpoint_sha256", "use_shield_override", "config_hash"):
            with self.subTest(key=key):
                write(path, dict(data, provenance=dict(data["provenance"], **{key: "wrong"})))
                write(self.result.path("done.json"), self.result.marker())
                with self.assertRaisesRegex(ValueError, "Provenance"):
                    self.result.complete()

    def test_write_cleans_up_temp_file_and_stale_pending_blocks_complete(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            with self.assertRaises(ValueError):
                write(td_p / "bad.json", {"x": float("nan")})
            self.assertEqual(list(td_p.iterdir()), [])

        self.publish()
        self.result.path("pending").mkdir()
        with self.assertRaisesRegex(ValueError, "stale pending"):
            self.result.complete()

    def test_validate_enforces_actuator_tls_and_exposure_invariants(self):
        # Consistent non-zero red-light crossing across all 4 representations succeeds.
        ok_off = copy.deepcopy(self.official)
        tls_main = ok_off["summary"]["phase1_events"]["tls_stop_line_crossings"]["main"]
        tls_main["red_light_crossings"] = 1
        tls_main["red_light_crossings_by_substep_class"]["strict_red"] = 1
        ok_off["episode_records"][0]["phase1_events"]["tls_stop_line_crossings"]["main"]["red_light_crossings"] = 1
        ok_off["episode_records"][0]["phase1_events"]["events"]["failure_samples"].append(
            dict(phase="main", event_type="red_light_crossing")
        )
        self.result.validate(ok_off, self.mechanism)

        # Actuator compliance missing or negative -> rejected.
        bad_act = copy.deepcopy(ok_off)
        del bad_act["summary"]["phase1_events"]["actuator_compliance"]
        with self.assertRaisesRegex(ValueError, "actuator"):
            self.result.validate(bad_act, self.mechanism)
        bad_act2 = copy.deepcopy(ok_off)
        bad_act2["summary"]["phase1_events"]["actuator_compliance"]["main"]["evaluated_commands"] = -1
        with self.assertRaisesRegex(ValueError, "actuator"):
            self.result.validate(bad_act2, self.mechanism)

        # TLS mismatch across total vs substep class / episode sum / failure_samples -> rejected.
        for label, mutator in (
            ("missing_class", lambda d: d["summary"]["phase1_events"]["tls_stop_line_crossings"]["main"]["red_light_crossings_by_substep_class"].pop("strict_red")),
            ("class_sum", lambda d: d["summary"]["phase1_events"]["tls_stop_line_crossings"]["main"]["red_light_crossings_by_substep_class"].update(strict_red=2)),
            ("ep_sum", lambda d: d["episode_records"][0]["phase1_events"]["tls_stop_line_crossings"]["main"].update(red_light_crossings=2)),
            ("fs_sum", lambda d: d["episode_records"][0]["phase1_events"]["events"]["failure_samples"].pop()),
        ):
            with self.subTest(label=label):
                bad_tls = copy.deepcopy(ok_off)
                mutator(bad_tls)
                with self.assertRaisesRegex(ValueError, "Red-light|red_light"):
                    self.result.validate(bad_tls, self.mechanism)

        # Summary exposure tampering -> rejected.
        bad_exp = copy.deepcopy(ok_off)
        bad_exp["summary"]["phase1_events"]["exposure"]["approaching"]["overall"]["missed_instances"] = 1
        with self.assertRaisesRegex(ValueError, "exposure"):
            self.result.validate(bad_exp, self.mechanism)

    def test_reject_codex_contract_anomalies_and_block_resume(self):
        self.publish()

        def assert_rejected(label, mutator, pattern, *, check_resume=False):
            with self.subTest(label=label):
                tampered = copy.deepcopy(self.official)
                mutator(tampered)
                with self.assertRaisesRegex(ValueError, pattern):
                    self.result.validate(tampered, self.mechanism)
                if check_resume:
                    write(self.result.path("official.json"), tampered)
                    write(self.result.path("done.json"), self.result.marker())
                    with self.assertRaisesRegex(ValueError, pattern):
                        self.result.complete()

        # Restore clean sealed report after each resume check.
        def reset_sealed():
            write(self.result.path("official.json"), self.official)
            write(self.result.path("done.json"), self.result.marker())

        # Anomaly 1: TLS opportunities missing, exceeded, mismatched, or negative class count.
        assert_rejected(
            "missing_ep_tls_opportunities",
            lambda d: d["episode_records"][0]["phase1_events"]["tls_stop_line_crossings"]["main"].pop("opportunities"),
            "opportunities",
            check_resume=True,
        )
        reset_sealed()
        assert_rejected(
            "ep_red_exceeds_opportunities",
            lambda d: d["episode_records"][0]["phase1_events"]["tls_stop_line_crossings"]["main"].update(
                opportunities=0, red_light_crossings=1
            ),
            "exceeds opportunities",
        )
        assert_rejected(
            "summary_tls_opportunities_mismatch",
            lambda d: d["summary"]["phase1_events"]["tls_stop_line_crossings"]["main"].update(opportunities=9),
            "opportunities sum mismatch",
        )
        assert_rejected(
            "negative_substep_class",
            lambda d: d["summary"]["phase1_events"]["tls_stop_line_crossings"]["main"][
                "red_light_crossings_by_substep_class"
            ].update(strict_red=1, yellow_to_red_boundary=-1),
            "Invalid integer",
        )

        # Anomaly 2: Actuator numerator > denominator and episode/summary mismatch.
        def set_exceeds_gt_tracked(d):
            for blk in (
                d["summary"]["phase1_events"]["actuator_compliance"]["main"],
                d["episode_records"][0]["phase1_events"]["actuator_compliance"]["main"],
            ):
                blk["actual_speed_tracked_commands"] = 5
                blk["actual_speed_exceeds_command_count"] = 6

        assert_rejected(
            "exceeds_gt_tracked_both",
            set_exceeds_gt_tracked,
            "exceeds tracked commands",
            check_resume=True,
        )
        reset_sealed()
        assert_rejected(
            "infeasible_gt_evaluated",
            lambda d: d["episode_records"][0]["phase1_events"]["actuator_compliance"]["main"].update(
                evaluated_commands=4, command_kinematically_infeasible_count=5
            ),
            "exceeds evaluated commands",
        )
        assert_rejected(
            "missing_ep_actuator",
            lambda d: d["episode_records"][1]["phase1_events"].pop("actuator_compliance"),
            "actuator",
        )
        assert_rejected(
            "summary_actuator_sum_mismatch",
            lambda d: d["summary"]["phase1_events"]["actuator_compliance"]["main"].update(evaluated_commands=3),
            "actuator evaluated_commands mismatch",
        )
        assert_rejected(
            "summary_actuator_max_mismatch",
            lambda d: d["summary"]["phase1_events"]["actuator_compliance"]["main"].update(max_actual_over_cmd_mps=0.5),
            "max_actual_over_cmd_mps mismatch",
        )

        # Anomaly 3: Missing core collision field and outcome bounds / summary aggregation mismatch.
        assert_rejected(
            "missing_ep_main_cyclist_collisions",
            lambda d: d["episode_records"][0].pop("main_cyclist_collisions"),
            "main_cyclist_collisions",
            check_resume=True,
        )
        reset_sealed()
        assert_rejected(
            "main_cyc_gt_main_total",
            lambda d: d["episode_records"][0].update(main_cyclist_collisions=2, main_total_collisions=1, total_collisions=1),
            "main collision bounds",
        )
        assert_rejected(
            "main_plus_drain_ne_total",
            lambda d: d["episode_records"][0].update(main_total_collisions=1, drain_only_collisions=1, total_collisions=1),
            "main \\+ drain",
        )
        assert_rejected(
            "cyc_occ_mismatch",
            lambda d: d["episode_records"][0].update(cyclist_collision_occurred=True),
            "cyclist_collision_occurred",
        )
        assert_rejected(
            "passing_rate_gt_1",
            lambda d: d["episode_records"][0].update(av_passing_rate=1.05),
            "Out-of-range rate",
        )
        assert_rejected(
            "stop_time_nan",
            lambda d: d["episode_records"][0].update(av_mean_stop_time=float("nan")),
            "Invalid numeric",
        )
        assert_rejected(
            "summary_main_cyc_total_mismatch",
            lambda d: d["summary"].update(main_cyclist_collisions_total=1),
            "main_cyclist_collisions_total mismatch",
        )
        assert_rejected(
            "summary_stop_time_mean_mismatch",
            lambda d: d["summary"]["av_mean_stop_time_s"].update(mean=0.25),
            "Summary mean mismatch: av_mean_stop_time_s",
        )
        assert_rejected(
            "summary_cyc_coll_rate_mismatch",
            lambda d: d["summary"]["cyclist_collision_rate_pct"].update(mean=50.0),
            "Summary mean mismatch: cyclist_collision_rate_pct",
        )
        assert_rejected(
            "summary_count_mismatch",
            lambda d: d["summary"]["av_passing_rate_pct"].update(count=1),
            "Summary count mismatch",
        )
        assert_rejected(
            "negative_pooled_abs_jerk_p99",
            lambda d: d["summary"]["phase1_events"]["events"]["external_selection_summary"][
                "smoothness_main"
            ]["global"]["pooled"].update(abs_jerk_p99=-1),
            "Invalid numeric",
        )
        assert_rejected(
            "negative_pooled_abs_jerk_mean",
            lambda d: d["summary"]["phase1_events"]["events"]["external_selection_summary"][
                "smoothness_main"
            ]["interaction"]["pooled"].update(abs_jerk_mean=-0.1),
            "Invalid numeric",
        )

        def set_drain_cyc_gt_drain_total(d):
            d["episode_records"][0].update(
                main_total_collisions=1,
                main_cyclist_collisions=0,
                drain_only_collisions=0,
                total_collisions=1,
                cyclist_collisions=1,
                cyclist_collision_occurred=True,
            )
            d["summary"]["main_total_collisions_total"] = 1
            d["summary"]["cyclist_collision_rate_pct"]["mean"] = 50.0

        assert_rejected(
            "drain_cyc_exceeds_drain_total",
            set_drain_cyc_gt_drain_total,
            "drain cyclist collisions exceed",
        )
        # Confirmed sealed state still intact at the end.
        self.assertTrue(self.result.complete())

    def test_read_allows_legacy_episode_pos_inf_sentinels_only(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "legacy.json"
            p.write_text(json.dumps({
                "episode_records": [{
                    "min_ttc": float("inf"),
                    "ttc_risk_steps": 0,
                    "av_cyclist_min_ttc": float("inf"),
                    "av_cyclist_ttc_risk_steps": 0,
                    "av_cyclist_min_pet": float("inf"),
                    "av_cyclist_pet_events": 0,
                    "av_mean_stop_time": 1.0,
                }],
                "summary": {"ok": 1.0},
            }))
            loaded = read(p)
            self.assertEqual(loaded["episode_records"][0]["min_ttc"], float("inf"))
            self.assertEqual(loaded["episode_records"][0]["av_cyclist_min_ttc"], float("inf"))
            self.assertEqual(loaded["episode_records"][0]["av_cyclist_min_pet"], float("inf"))

            for payload in (
                {"episode_records": [{"av_cyclist_min_pet": float("nan"), "av_cyclist_pet_events": 0}]},
                {"episode_records": [{"av_cyclist_min_pet": float("-inf"), "av_cyclist_pet_events": 0}]},
                {"episode_records": [{"av_cyclist_min_pet": float("inf"), "av_cyclist_pet_events": 1}]},
                {"episode_records": [{"av_cyclist_min_pet": float("inf")}]},
                {"episode_records": [{"av_cyclist_min_pet": float("inf"), "av_cyclist_pet_events": False}]},
                {"episode_records": [{"min_ttc": float("inf"), "ttc_risk_steps": 1}]},
                {"episode_records": [{"av_cyclist_min_ttc": float("inf"), "av_cyclist_ttc_risk_steps": 1}]},
                {"episode_records": [{"av_mean_stop_time": float("inf")}]},
                {"episode_records": [], "summary": {"av_cyclist_min_pet_s": float("inf")}},
            ):
                p.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, "nonfinite JSON value"):
                    read(p)

            for raw_json in (
                '{"summary": {"ok": 1e999}}',
                '{"summary": {"ok": -1e999}}',
                '{"episode_records": [{"av_cyclist_min_pet": 1e999, "av_cyclist_pet_events": 0}]}',
            ):
                p.write_text(raw_json)
                with self.assertRaisesRegex(ValueError, "nonfinite JSON value"):
                    read(p)
