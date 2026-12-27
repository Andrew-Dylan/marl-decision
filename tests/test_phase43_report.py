"""Offline unit, portable synthetic confirm, and optional real-dev replay tests for Phase 4.3 reporting."""

import copy
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.analysis.phase43.results import read
from scripts.analysis.phase43_report.bootstrap import (
    make_resample_indices,
    summarize_arm_metric,
    summarize_contrast,
)
from scripts.analysis.phase43_report.metrics import (
    CONTRASTS_BY_KEY,
    METRICS_BY_KEY,
    STRATA_GROUPS,
    Dataset,
    ExtractedMetric,
    RoundData,
    extract_round,
    load_dataset,
    parse_round_identity,
)
from scripts.analysis.phase43_report.report import (
    TABLE4A_METRICS,
    _build_tables,
    _fmt_cell,
    _md_escape,
    _render_md_table,
    build_report,
    main as report_main,
    render_latex,
    render_markdown,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_DIR = REPO_ROOT / "outputs/audits/phase43_rebuild/smoke"
DEV20_DIR = Path(
    "/Users/andrew/.gemini/antigravity/brain/27f7e9d8-8663-40c4-8e4f-2e60a52737e4/scratch/plan_b_dev_verify/dev20_fixed"
)

_SYNTHETIC_ARM_SPEC = {
    "B0_idm":          ("Table1",        "B0",        "idm",       "legacy_explicit",    "idm",        False, None,  None),
    "B2":              ("Table1",        "B2",        "default",   "legacy_explicit",    "checkpoint", False, None,  None),
    "B3":              ("Table1",        "B3",        "default",   "legacy_explicit",    "checkpoint", False, None,  None),
    "S0":              ("Table1_Table2", "S0",        "enforce",   "m1_m2_enforce",      "checkpoint", False, None,  "enforce"),
    "A1_none":         ("Table2",        "A1-none",   "enforce",   "m2_enforce",         "checkpoint", False, None,  "enforce"),
    "A2_legacy":       ("Table2",        "A2-legacy", "legacy",    "m1_legacy_explicit", "checkpoint", False, None,  None),
    "S0_shadow":       ("Table3",        "S0",        "shadow",    "m1_m2_shadow",       "checkpoint", False, None,  "shadow"),
    "S0_on_legacy":    ("Table3",        "S0",        "on_legacy", "m1_legacy_explicit", "checkpoint", False, None,  None),
    "A2_legacy_on_m2": ("Table3",        "A2-legacy", "on_m2",     "m1_m2_enforce",      "checkpoint", False, None,  "enforce"),
    "B3_noshield":     ("Table3",        "B3",        "no_shield", "legacy_explicit",    "checkpoint", True,  False, None),
}


def _dir_accessible(path):
    try:
        return path.is_dir()
    except OSError:
        return False


def _dummy_round(round_id, arm, train_seed, seeds, metric_overrides=None, strata_overrides=None):
    zeros_n = np.zeros(len(seeds), dtype=np.float64)
    ones_n = np.ones(len(seeds), dtype=np.float64)
    metrics = {}
    for sp in METRICS_BY_KEY.values():
        if sp.kind == "count_sum":
            metrics[sp.key] = ExtractedMetric("count_sum", 1.0, num=zeros_n.copy())
        elif sp.kind == "ratio":
            metrics[sp.key] = ExtractedMetric("ratio", sp.scale, num=zeros_n.copy(), den=ones_n.copy())
        else:
            metrics[sp.key] = ExtractedMetric("round_only", 1.0, round_value=1.0, no_ci_reason=sp.no_ci_reason)
    if metric_overrides:
        metrics.update(metric_overrides)
    strata = {}
    for grp, buckets in STRATA_GROUPS.items():
        strata[grp] = {
            b: {
                "decisions": ExtractedMetric("count_sum", 1.0, num=ones_n.copy()),
                "share_of_active_pct": ExtractedMetric("ratio", 100.0, num=ones_n.copy(), den=ones_n.copy()),
                "constrained_share_pct": ExtractedMetric("ratio", 100.0, num=ones_n.copy(), den=ones_n.copy()),
                "D_global_pct": ExtractedMetric("ratio", 100.0, num=zeros_n.copy(), den=ones_n.copy()),
                "A_global_pct": ExtractedMetric("ratio", 100.0, num=ones_n.copy(), den=ones_n.copy()),
                "D_constrained_pct": ExtractedMetric("ratio", 100.0, num=zeros_n.copy(), den=ones_n.copy()),
                "A_constrained_pct": ExtractedMetric("ratio", 100.0, num=ones_n.copy(), den=ones_n.copy()),
            }
            for b in buckets
        }
    if strata_overrides:
        for g, gmap in strata_overrides.items():
            strata[g].update(gmap)
    return RoundData(
        round_id=round_id,
        arm=arm,
        train_seed=train_seed,
        seeds=tuple(seeds),
        spec=dict(round_id=round_id),
        metrics=metrics,
        strata=strata,
    )


def _zero_bucket():
    return dict(
        decisions=0, diag_avail_decisions=0, nonempty=0, empty=0,
        unconstrained=0, constrained=0, D_sum=0.0, A_sum=0.0,
        D_constrained_sum=0.0, A_constrained_sum=0.0, safety_blocked=0,
        det_changed=0, order_diff=0, set_diff=0, beh_narrower_than_hard=0,
        m3_diverged=0, rec_excl_mass_sum=0.0,
    )


def _make_exposure_block(cross_inst=6, cross_missed=0, merge_inst=4, merge_missed=0):
    cross = dict(instances=cross_inst, missed_instances=cross_missed)
    merge = dict(instances=merge_inst, missed_instances=merge_missed)
    all_b = dict(instances=cross_inst + merge_inst, missed_instances=cross_missed + merge_missed)
    return dict(all=copy.deepcopy(all_b), crossing=copy.deepcopy(cross), merging=copy.deepcopy(merge))


def _make_synthetic_round(
    round_id,
    seeds,
    *,
    schema="phase4_3_2_mechanism_stratification_v3",
    diag_avail=None,
    has_cf=None,
    tracked_per_ep=None,
    red_cap_per_ep=None,
    max_over_cmd=0.0,
    max_over_red_cap=0.0,
    empty_per_ep=1,
    cf_hook=None,
    ep_hook=None,
):
    """Build a self-contained, consistent synthetic (official, mechanism) pair."""
    arm, train_seed = parse_round_identity(round_id)
    table, train_arm, eval_tag, env_suffix, policy, no_shield, use_shield_ovr, m2_mode = (
        _SYNTHETIC_ARM_SPEC[arm]
    )
    if diag_avail is None:
        diag_avail = arm not in {"B0_idm", "B2", "B3_noshield"}
    if has_cf is None:
        has_cf = arm in {"S0", "A2_legacy", "S0_shadow", "S0_on_legacy", "A2_legacy_on_m2"}
    if tracked_per_ep is None:
        tracked_per_ep = 0 if arm == "B0_idm" else 100
    if red_cap_per_ep is None:
        red_cap_per_ep = 0 if arm == "B0_idm" else 40

    env_rel = f"configs/env/south_9a_{env_suffix}.yaml"
    round_spec = dict(
        round_id=round_id,
        table=table,
        arm=train_arm,
        eval_tag=eval_tag,
        train_seed=train_seed,
        env_config=env_rel,
        policy=policy,
        checkpoint=None if train_seed is None else f"outputs/runs/synthetic/{train_arm}/s{train_seed}/best_model.pt",
        no_shield=no_shield,
        m2_mode=m2_mode,
    )
    provenance = dict(
        policy=policy,
        training_seed=train_seed,
        use_shield_override=use_shield_ovr,
    )

    records = []
    mech_eps = []
    for idx, s in enumerate(seeds):
        decisions = 100
        empty = int(empty_per_ep) if diag_avail else 0
        nonempty = (decisions - empty) if diag_avail else 0
        constrained = min(20, nonempty) if diag_avail else 0
        unconstrained = nonempty - constrained
        d_sum = 0.05 * nonempty if diag_avail else 0.0
        a_sum = float(nonempty - (1 if constrained > 0 else 0)) if diag_avail else 0.0
        overall_b = dict(
            decisions=decisions,
            diag_avail_decisions=decisions if diag_avail else 0,
            nonempty=nonempty,
            empty=empty,
            unconstrained=unconstrained,
            constrained=constrained,
            D_sum=d_sum,
            A_sum=a_sum,
            D_constrained_sum=d_sum,
            A_constrained_sum=float(max(0, constrained - 1)) if diag_avail else 0.0,
            safety_blocked=1 if (diag_avail and eval_tag != "shadow") else 0,
            det_changed=1 if diag_avail else 0,
            order_diff=10 if has_cf else 0,
            set_diff=2 if has_cf else 0,
            beh_narrower_than_hard=1 if (diag_avail and m2_mode is not None) else 0,
            m3_diverged=1 if diag_avail else 0,
            rec_excl_mass_sum=0.02 if diag_avail else 0.0,
        )

        by_vis = {
            "0_3": copy.deepcopy(overall_b),
            "4_6": _zero_bucket(),
            "ge_7": _zero_bucket(),
        }
        state = dict(
            vis_count_sum=200,
            overall=overall_b,
            by_vis=by_vis,
        )
        if m2_mode is not None:
            for grp, buckets in STRATA_GROUPS.items():
                if grp == "by_vis":
                    continue
                state[grp] = {
                    b: (copy.deepcopy(overall_b) if b == buckets[0] else _zero_bucket())
                    for b in buckets
                }

        actual_app = _make_exposure_block(6, 1 if arm != "S0" else 0, 4, 1 if arm == "A1_none" else 0)
        actual_app_in = _make_exposure_block(8, 1 if arm != "S0" else 0, 5, 1 if arm == "A1_none" else 0)
        exp_map = dict(
            actual=dict(approaching=actual_app, approaching_or_inside=actual_app_in),
            counterfactual_nearest=None,
            counterfactual_relevance=None,
        )
        if has_cf:
            if cf_hook is not None:
                cf_near, cf_rel = cf_hook(idx, s)
            else:
                cf_near = dict(
                    approaching=_make_exposure_block(6, 2, 4, 1),
                    approaching_or_inside=_make_exposure_block(8, 2, 5, 1),
                )
                cf_rel = dict(
                    approaching=_make_exposure_block(6, 1, 4, 0),
                    approaching_or_inside=_make_exposure_block(8, 1, 5, 0),
                )
            exp_map["counterfactual_nearest"] = cf_near
            exp_map["counterfactual_relevance"] = cf_rel

        pet_cross = dict(valid_encounters=3, short_non_overlap=0, overlap=0, expired_gap=1)
        pet_merge = dict(valid_encounters=2, short_non_overlap=1 if arm == "B2" else 0, overlap=0, expired_gap=0)
        pet_all = dict(
            valid_encounters=pet_cross["valid_encounters"] + pet_merge["valid_encounters"],
            short_non_overlap=pet_cross["short_non_overlap"] + pet_merge["short_non_overlap"],
            overlap=pet_cross["overlap"] + pet_merge["overlap"],
            expired_gap=pet_cross["expired_gap"] + pet_merge["expired_gap"],
        )

        ep_rec = dict(
            episode=idx + 1,
            seed=s,
            main_total_collisions=0,
            main_cyclist_collisions=0,
            drain_only_collisions=0,
            drain_handed_over_av_cyclist=0,
            drain_handed_over_av_motor=0,
            av_passing_rate=1.0,
            main_cyclist_passing_rate=0.95 if arm == "B0_idm" else 1.0,
            cyclist_passing_rate=1.0,
            av_mean_stop_time=8.0 + (idx % 3) * 0.5,
            av_in_junction_stop_time=0.2,
            av_cyclist_max_drac=0.5,
            av_timeout=False,
            main_gridlock=False,
            drain_gridlock=False,
            safety_diag_available=diag_avail,
            m3_target_divergence_count=overall_b["m3_diverged"],
            recovery_excluded_prob_mass_on_divergent=(
                overall_b["rec_excl_mass_sum"] / overall_b["m3_diverged"]
                if overall_b["m3_diverged"] > 0 else None
            ),
            phase1_events=dict(
                events=dict(
                    episode_stats=dict(
                        ttc_av_cyclist_main=dict(
                            physical_substep=dict(denominator=50, count_lt_2s=0, count_lt_3s=1),
                            pair_instance=dict(denominator=10, count_lt_2s=0, count_lt_3s=1),
                        ),
                        smoothness_main=dict(
                            by_scope={
                                "global": dict(sample_count=100, abs_jerk_mean=0.6),
                                "potential_interaction_35m": dict(sample_count=20, abs_jerk_mean=1.1),
                                "interaction": dict(sample_count=10, abs_jerk_mean=1.4),
                            }
                        ),
                    )
                ),
                actuator_compliance=dict(
                    main=dict(
                        evaluated_commands=0 if arm == "B0_idm" else 100,
                        command_kinematically_infeasible_count=0,
                        actual_speed_tracked_commands=int(tracked_per_ep),
                        actual_speed_exceeds_command_count=0,
                        red_light_cap_active_commands=int(red_cap_per_ep),
                        actual_speed_exceeds_red_light_cap_count=0,
                    )
                ),
                tls_stop_line_crossings=dict(
                    main=dict(
                        opportunities=10,
                        red_light_crossings=0,
                        red_light_crossings_by_substep_class=dict(
                            strict_red=0,
                            yellow_to_red_boundary=0,
                            other_to_red_transition=0,
                            unknown_prev_signal=0,
                        ),
                    )
                ),
            ),
        )
        if m2_mode is not None:
            ep_rec["m2"] = dict(
                config=dict(mode=m2_mode),
                actuator=dict(
                    commands=100, infeasible=1, infeasible_signal=0,
                    infeasible_motor=1, infeasible_lane=0,
                ),
            )

        mech_ep = dict(
            seed=s,
            state=state,
            exposure_35m_gG=exp_map,
            observed_pet_main=dict(all=pet_all, crossing=pet_cross, merging=pet_merge),
        )
        if ep_hook is not None:
            ep_hook(idx, s, ep_rec, mech_ep)
        records.append(ep_rec)
        mech_eps.append(mech_ep)

    n = len(records)
    act_l = [r["phase1_events"]["actuator_compliance"]["main"] for r in records]
    ev_cmd = sum(a["evaluated_commands"] for a in act_l)
    inf_cmd = sum(a["command_kinematically_infeasible_count"] for a in act_l)
    tr_cmd = sum(a["actual_speed_tracked_commands"] for a in act_l)
    ex_cmd = sum(a["actual_speed_exceeds_command_count"] for a in act_l)
    rc_cmd = sum(a["red_light_cap_active_commands"] for a in act_l)
    rc_ex = sum(a["actual_speed_exceeds_red_light_cap_count"] for a in act_l)

    tls_l = [r["phase1_events"]["tls_stop_line_crossings"]["main"] for r in records]
    tls_opp = sum(t["opportunities"] for t in tls_l)
    tls_red = sum(t["red_light_crossings"] for t in tls_l)

    ttc_l = [r["phase1_events"]["events"]["episode_stats"]["ttc_av_cyclist_main"]["physical_substep"] for r in records]
    ttc_den = sum(t["denominator"] for t in ttc_l)
    ttc_lt2 = sum(t["count_lt_2s"] for t in ttc_l)

    smooth_sum = {}
    for scope in ("global", "potential_interaction_35m", "interaction"):
        b_list = [r["phase1_events"]["events"]["episode_stats"]["smoothness_main"]["by_scope"][scope] for r in records]
        den = sum(b["sample_count"] for b in b_list)
        mean_j = sum(b["sample_count"] * b["abs_jerk_mean"] for b in b_list if b["sample_count"] > 0) / den if den > 0 else 0.0
        smooth_sum[scope] = dict(pooled=dict(abs_jerk_mean=mean_j, abs_jerk_p99=12.0))

    div_tot = sum(r["m3_target_divergence_count"] for r in records)
    div_mass = sum(
        r["m3_target_divergence_count"] * r["recovery_excluded_prob_mass_on_divergent"]
        for r in records if r["m3_target_divergence_count"] > 0
    )

    summary = dict(
        main_total_collisions_total=sum(r["main_total_collisions"] for r in records),
        main_cyclist_collisions_total=sum(r["main_cyclist_collisions"] for r in records),
        drain_only_collisions_total=sum(r["drain_only_collisions"] for r in records),
        av_passing_rate_pct=dict(mean=100.0 * sum(r["av_passing_rate"] for r in records) / n),
        main_cyclist_passing_rate_pct=dict(mean=100.0 * sum(r["main_cyclist_passing_rate"] for r in records) / n),
        cyclist_passing_rate_pct=dict(mean=100.0 * sum(r["cyclist_passing_rate"] for r in records) / n),
        av_mean_stop_time_s=dict(mean=sum(r["av_mean_stop_time"] for r in records) / n),
        av_in_junction_stop_time_s=dict(mean=sum(r["av_in_junction_stop_time"] for r in records) / n),
        av_cyclist_max_drac_mps2=dict(mean=sum(r["av_cyclist_max_drac"] for r in records) / n),
        pooled_recovery_excluded_prob_mass_on_divergent=(div_mass / div_tot if div_tot > 0 else None),
        phase1_events=dict(
            events=dict(
                external_selection_summary=dict(
                    smoothness_main=smooth_sum,
                    ttc_av_cyclist_main=dict(
                        physical_substep=dict(
                            denominator=ttc_den,
                            count_lt_2s=ttc_lt2,
                            rate_lt_2s=(ttc_lt2 / ttc_den if ttc_den > 0 else None),
                        )
                    ),
                )
            ),
            actuator_compliance=dict(
                main=dict(
                    evaluated_commands=ev_cmd,
                    command_kinematically_infeasible_count=inf_cmd,
                    command_kinematically_infeasible_rate=(inf_cmd / ev_cmd if ev_cmd > 0 else None),
                    actual_speed_tracked_commands=tr_cmd,
                    actual_speed_exceeds_command_count=ex_cmd,
                    actual_speed_exceeds_command_rate=(ex_cmd / tr_cmd if tr_cmd > 0 else None),
                    max_actual_over_cmd_mps=float(max_over_cmd),
                    red_light_cap_active_commands=rc_cmd,
                    actual_speed_exceeds_red_light_cap_count=rc_ex,
                    max_actual_over_red_light_cap_mps=float(max_over_red_cap),
                )
            ),
            tls_stop_line_crossings=dict(
                main=dict(
                    opportunities=tls_opp,
                    red_light_crossings=tls_red,
                    red_light_crossing_rate=(tls_red / tls_opp if tls_opp > 0 else None),
                )
            ),
        ),
    )

    official = dict(
        env_config=f"/workspace/{env_rel}",
        policy=policy,
        training_seed=train_seed,
        episodes=n,
        seed=seeds[0],
        provenance=provenance,
        summary=summary,
        episode_records=records,
    )

    ov_ne = sum(ep["state"]["overall"]["nonempty"] for ep in mech_eps)
    ov_d = sum(ep["state"]["overall"]["D_sum"] for ep in mech_eps)
    ov_a = sum(ep["state"]["overall"]["A_sum"] for ep in mech_eps)
    exp_all = [ep["exposure_35m_gG"]["actual"]["approaching"]["all"] for ep in mech_eps]
    exp_inst = sum(x["instances"] for x in exp_all)
    exp_miss = sum(x["missed_instances"] for x in exp_all)
    pet_all_eps = [ep["observed_pet_main"]["all"] for ep in mech_eps]
    pet_val = sum(p["valid_encounters"] for p in pet_all_eps)
    pet_risk = sum(p["short_non_overlap"] + p["overlap"] for p in pet_all_eps)

    mechanism = dict(
        schema=schema,
        round_spec=round_spec,
        overall=dict(
            D_global_pct=(100.0 * ov_d / ov_ne if ov_ne > 0 else None),
            A_global_pct=(100.0 * ov_a / ov_ne if ov_ne > 0 else None),
        ),
        m1_visibility=dict(
            exposure_35m_gG=dict(
                actual=dict(
                    approaching=dict(
                        all=dict(missed_rate_pct=(100.0 * exp_miss / exp_inst if exp_inst > 0 else None))
                    )
                )
            )
        ),
        observed_pet_main=dict(
            all=dict(
                min_pet_s=1.8,
                combined_risk_pct=(100.0 * pet_risk / pet_val if pet_val > 0 else None),
            ),
            crossing=dict(min_pet_s=2.1),
            merging=dict(min_pet_s=1.8),
        ),
        per_episode=mech_eps,
    )
    return official, mechanism


def _write_round_pair(directory, round_id, official, mechanism):
    (directory / f"{round_id}.official.json").write_text(json.dumps(official))
    (directory / f"{round_id}.mechanism.json").write_text(json.dumps(mechanism))


class BootstrapKernelTests(unittest.TestCase):
    def test_ratio_of_sums_vs_mean_of_ratios(self):
        seeds = (0, 1, 2, 3, 4)
        em = ExtractedMetric("ratio", 100.0,
                             num=np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
                             den=np.array([1.0, 100.0, 100.0, 100.0, 100.0]))
        rd = _dummy_round("S0_s0", "S0", 0, seeds, metric_overrides={"m1_missed_app_all_pct": em})
        idx = make_resample_indices(len(seeds), n_resamples=500, bootstrap_seed=7)
        out = summarize_arm_metric([rd], "ratio", lambda r: r.metrics["m1_missed_app_all_pct"], idx)
        expected_point = 100.0 / 401.0
        self.assertAlmostEqual(out["point"], expected_point, places=10)
        self.assertLess(out["ci95"][1], 2.0)
        self.assertEqual(out["valid_resamples"], 500)

    def test_paired_coupling_identical_and_constant_shift(self):
        seeds = tuple(range(12))
        vals = np.linspace(0.0, 11.0, 12)
        den = np.full(12, 10.0)
        r_a = _dummy_round("S0_s0", "S0", 0, seeds,
                           {"av_mean_stop_time_s": ExtractedMetric("ratio", 1.0, vals, den)})
        r_b = _dummy_round("A1_none_s0", "A1_none", 0, seeds,
                           {"av_mean_stop_time_s": ExtractedMetric("ratio", 1.0, vals, den)})
        r_c = _dummy_round("A1_none_s0", "A1_none", 0, seeds,
                           {"av_mean_stop_time_s": ExtractedMetric("ratio", 1.0, vals - 2.0 * den, den)})
        ds_same = Dataset("dev", Path("."), seeds, {"S0": (r_a,), "A1_none": (r_b,)})
        idx = make_resample_indices(12, n_resamples=500, bootstrap_seed=11)
        c_same = summarize_contrast(ds_same, CONTRASTS_BY_KEY["C1_M1"], "ratio",
                                    lambda r: r.metrics["av_mean_stop_time_s"], idx)
        self.assertEqual(c_same["point"], 0.0)
        self.assertEqual(c_same["ci95"], [0.0, 0.0])

        ds_shift = Dataset("dev", Path("."), seeds, {"S0": (r_a,), "A1_none": (r_c,)})
        c_shift = summarize_contrast(ds_shift, CONTRASTS_BY_KEY["C1_M1"], "ratio",
                                     lambda r: r.metrics["av_mean_stop_time_s"], idx)
        self.assertAlmostEqual(c_shift["point"], 2.0, places=10)
        self.assertAlmostEqual(c_shift["ci95"][0], 2.0, places=10)
        self.assertAlmostEqual(c_shift["ci95"][1], 2.0, places=10)

    def test_zero_denominator_and_partial_seed_handling(self):
        seeds = tuple(range(10))
        num0 = np.array([1.0] + [0.0] * 9)
        den0 = np.array([2.0] + [0.0] * 9)
        num1 = np.array([0.0, 3.0] + [0.0] * 8)
        den1 = np.array([0.0, 4.0] + [0.0] * 8)
        r0 = _dummy_round("S0_s0", "S0", 0, seeds,
                          {"m1_missed_app_merging_pct": ExtractedMetric("ratio", 100.0, num0, den0)})
        r1 = _dummy_round("S0_s1", "S0", 1, seeds,
                          {"m1_missed_app_merging_pct": ExtractedMetric("ratio", 100.0, num1, den1)})
        idx = make_resample_indices(10, n_resamples=1000, bootstrap_seed=19)
        out = summarize_arm_metric([r0, r1], "ratio",
                                   lambda r: r.metrics["m1_missed_app_merging_pct"], idx)
        self.assertAlmostEqual(out["point"], 0.5 * (50.0 + 75.0), places=10)
        self.assertGreater(out["valid_resamples"], 0)
        self.assertLess(out["valid_resamples"], 1000)

        den_zero = np.zeros(10)
        r1_zero = _dummy_round("S0_s1", "S0", 1, seeds,
                               {"m1_missed_app_merging_pct": ExtractedMetric("ratio", 100.0, den_zero, den_zero)})
        out_partial = summarize_arm_metric([r0, r1_zero], "ratio",
                                           lambda r: r.metrics["m1_missed_app_merging_pct"], idx)
        self.assertIsNone(out_partial["point"])
        self.assertIsNone(out_partial["ci95"])
        self.assertEqual(out_partial["valid_resamples"], 0)
        self.assertEqual(out_partial["status"], "zero_denominator")

    def test_cross_seed_std_ddof1_and_2x2_interaction_and_b0_broadcast(self):
        seeds = tuple(range(8))
        ones = np.ones(8)
        arms = {}
        for arm, vals in (
            ("S0", (10.0, 20.0, 30.0)),
            ("S0_on_legacy", (5.0, 10.0, 15.0)),
            ("A2_legacy_on_m2", (4.0, 6.0, 8.0)),
            ("A2_legacy", (3.0, 4.0, 5.0)),
        ):
            arms[arm] = tuple(
                _dummy_round(f"{arm}_s{i}", arm, i, seeds,
                             {"av_mean_stop_time_s": ExtractedMetric("ratio", 1.0, ones * v, ones)})
                for i, v in enumerate(vals)
            )
        b0 = _dummy_round("B0_idm", "B0_idm", None, seeds,
                          {"av_mean_stop_time_s": ExtractedMetric("ratio", 1.0, ones * 2.0, ones)})
        arms["B0_idm"] = (b0,)
        ds = Dataset("dev", Path("."), seeds, arms)
        idx = make_resample_indices(8, n_resamples=400, bootstrap_seed=23)

        s0_sum = summarize_arm_metric(arms["S0"], "ratio",
                                      lambda r: r.metrics["av_mean_stop_time_s"], idx)
        self.assertAlmostEqual(s0_sum["point"], 20.0, places=10)
        self.assertAlmostEqual(s0_sum["seed_sample_std"], 10.0, places=10)

        b0_sum = summarize_arm_metric(arms["B0_idm"], "ratio",
                                      lambda r: r.metrics["av_mean_stop_time_s"], idx)
        self.assertAlmostEqual(b0_sum["point"], 2.0, places=10)
        self.assertIsNone(b0_sum["seed_sample_std"])

        inter = summarize_contrast(ds, CONTRASTS_BY_KEY["C2_interaction"], "ratio",
                                   lambda r: r.metrics["av_mean_stop_time_s"], idx)
        self.assertAlmostEqual(inter["point"], 8.0, places=10)
        self.assertAlmostEqual(inter["seed_sample_std"], 4.0, places=10)
        self.assertEqual(inter["ci95"], [8.0, 8.0])

        t1_b0 = summarize_contrast(ds, CONTRASTS_BY_KEY["T1_S0_vs_B0"], "ratio",
                                   lambda r: r.metrics["av_mean_stop_time_s"], idx)
        self.assertAlmostEqual(t1_b0["point"], 18.0, places=10)
        self.assertAlmostEqual(t1_b0["seed_sample_std"], 10.0, places=10)

    def test_round_only_and_unavailable_never_emit_fake_ci_or_zero(self):
        seeds = (0, 1, 2)
        ro = ExtractedMetric("round_only", 1.0, round_value=9.5,
                             no_ci_reason="pooled_quantile_without_substep_samples")
        un = ExtractedMetric("ratio", 100.0, available=False)
        r0 = _dummy_round("B0_idm", "B0_idm", None, seeds,
                          {"jerk_p99_interaction_mps3": ro, "m3_D_global_pct": un})
        idx = make_resample_indices(3, n_resamples=200, bootstrap_seed=5)
        s_ro = summarize_arm_metric([r0], "round_only",
                                    lambda r: r.metrics["jerk_p99_interaction_mps3"], idx,
                                    no_ci_reason="pooled_quantile_without_substep_samples")
        self.assertEqual(s_ro["point"], 9.5)
        self.assertIsNone(s_ro["ci95"])
        self.assertEqual(s_ro["valid_resamples"], 0)
        self.assertEqual(s_ro["no_ci_reason"], "pooled_quantile_without_substep_samples")

        s_un = summarize_arm_metric([r0], "ratio", lambda r: r.metrics["m3_D_global_pct"], idx)
        self.assertIsNone(s_un["point"])
        self.assertIsNone(s_un["ci95"])
        self.assertEqual(s_un["status"], "unavailable")


class SyntheticConfirmPipelineTests(unittest.TestCase):
    def test_full_28_round_confirmation_with_10000_resamples_and_guards(self):
        seeds = list(range(3000, 3100))

        # P2-5: confirm mode rejects --rounds and n_resamples != 10000 before loading anything.
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            report_main(["--input-dir", "unused_in", "--output-dir", "unused_out",
                         "--mode", "confirm", "--rounds", "S0_s0"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            report_main(["--input-dir", "unused_in", "--output-dir", "unused_out",
                         "--mode", "confirm", "--n-resamples", "200"])

        with tempfile.TemporaryDirectory() as td:
            in_dir, out_dir = Path(td) / "confirm_in", Path(td) / "confirm_out"
            in_dir.mkdir()
            plan = {}
            for arm in ("B0_idm", "B2", "B3", "S0", "A1_none", "A2_legacy",
                        "S0_shadow", "S0_on_legacy", "A2_legacy_on_m2", "B3_noshield"):
                rids = ["B0_idm"] if arm == "B0_idm" else [f"{arm}_s{k}" for k in range(3)]
                for rid in rids:
                    plan[rid] = SimpleNamespace(name=rid)
                    off, mech = _make_synthetic_round(
                        rid, seeds,
                        max_over_cmd=0.0 if arm == "B0_idm" else 0.75,
                        max_over_red_cap=0.0 if arm == "B0_idm" else 1.25,
                    )
                    _write_round_pair(in_dir, rid, off, mech)

            class FakeResult:
                def __init__(self, job, directory, seed, count):
                    self.job = job
                    self.directory = directory

                def path(self, suffix):
                    return self.directory / f"{self.job.name}.{suffix}"

                def complete(self):
                    return self.path("official.json").exists() and self.path("mechanism.json").exists()

            with patch("scripts.analysis.phase43_report.metrics.build_plan", return_value=plan), \
                 patch("scripts.analysis.phase43_report.metrics.Result", FakeResult):
                ds_confirm = load_dataset(in_dir, mode="confirm")
                with self.assertRaisesRegex(ValueError, "n_resamples"):
                    build_report(ds_confirm, n_resamples=200)
                with self.assertRaisesRegex(ValueError, "n_resamples"):
                    build_report(ds_confirm, n_resamples=True)

                report_main(["--input-dir", str(in_dir), "--output-dir", str(out_dir),
                             "--mode", "confirm", "--n-resamples", "10000"])
                rep = read(out_dir / "summary.json")
                self.assertTrue(rep["metadata"]["is_confirmation"])
                self.assertEqual(rep["metadata"]["rounds_loaded"], 28)
                self.assertEqual(rep["metadata"]["n_scenarios"], 100)
                self.assertEqual(rep["metadata"]["n_resamples"], 10_000)
                self.assertEqual(len(rep["contrasts"]), 10)
                md = (out_dir / "tables.md").read_text()
                tex = (out_dir / "tables.tex").read_text()
                self.assertIn("Table 1: System Comparison", md)
                self.assertIn(r"\begin{table*}", tex)

                # Removing one round causes strict confirmation loader failure.
                (in_dir / "B3_noshield_s2.official.json").unlink()
                with self.assertRaisesRegex(ValueError, "Missing or unsealed"):
                    load_dataset(in_dir, mode="confirm")


class ReviewFixesRegressionTests(unittest.TestCase):
    def test_p1_1_within_trajectory_m1_cf_delta_pp_and_guards(self):
        seeds = list(range(10000, 10010))
        # Vary baseline missed rates together across episodes so rel - nearest is constant -2/10 = -20 pp
        # per episode (0-width CI), proving paired within-trajectory numerator (missed_rel - missed_near).
        def cf_hook(idx, _seed):
            base = 2 + (idx % 4)
            cf_near = dict(
                approaching=_make_exposure_block(6, base, 4, 1),
                approaching_or_inside=_make_exposure_block(8, base + 1, 5, 1),
            )
            cf_rel = dict(
                approaching=_make_exposure_block(6, base - 2, 4, 1),
                approaching_or_inside=_make_exposure_block(8, base - 1, 5, 1),
            )
            return cf_near, cf_rel

        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td)
            off, mech = _make_synthetic_round("S0_s0", seeds, cf_hook=cf_hook)
            _write_round_pair(in_dir, "S0_s0", off, mech)
            ds = load_dataset(in_dir, mode="dev")
            rep = build_report(ds, n_resamples=300, bootstrap_seed=17)

            delta = rep["arms"]["S0"]["m1_cf_delta_app_all_pp"]
            near = rep["arms"]["S0"]["m1_cf_nearest_missed_app_all_pct"]
            rel = rep["arms"]["S0"]["m1_cf_rel_missed_app_all_pct"]
            self.assertEqual(delta["status"], "ok")
            self.assertAlmostEqual(delta["point"], rel["point"] - near["point"], places=10)
            self.assertAlmostEqual(delta["point"], -20.0, places=10)
            self.assertEqual(delta["total_num_across_seeds"], -20.0)
            self.assertEqual(delta["total_den_across_seeds"], 100.0)
            self.assertAlmostEqual(delta["ci95"][0], -20.0, places=10)
            self.assertAlmostEqual(delta["ci95"][1], -20.0, places=10)

            # Missing counterfactual_nearest makes has_cf False -> CF metrics unavailable.
            mech_no_near = copy.deepcopy(mech)
            mech_no_near["per_episode"][0]["exposure_35m_gG"]["counterfactual_nearest"] = None
            rd_no_near = extract_round("S0_s0", "S0", 0, off, mech_no_near)
            self.assertFalse(rd_no_near.metrics["m1_cf_delta_app_all_pp"].available)
            self.assertFalse(rd_no_near.metrics["m1_order_diff_rate_pct"].available)

            # Mismatched instances between relevance and nearest raises ValueError.
            mech_bad_inst = copy.deepcopy(mech)
            mech_bad_inst["per_episode"][0]["exposure_35m_gG"]["counterfactual_relevance"]["approaching"]["all"]["instances"] += 1
            with self.assertRaisesRegex(ValueError, "counterfactual instances mismatch"):
                extract_round("S0_s0", "S0", 0, off, mech_bad_inst)

    def test_p1_2_idm_zero_tracked_and_red_cap_extrema_unavailable(self):
        seeds = list(range(10000, 10006))
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td)
            b0_off, b0_mech = _make_synthetic_round(
                "B0_idm", seeds, tracked_per_ep=0, red_cap_per_ep=0,
                max_over_cmd=0.0, max_over_red_cap=0.0,
            )
            s0_off, s0_mech = _make_synthetic_round(
                "S0_s0", seeds, tracked_per_ep=50, red_cap_per_ep=20,
                max_over_cmd=0.45, max_over_red_cap=1.15,
            )
            _write_round_pair(in_dir, "B0_idm", b0_off, b0_mech)
            _write_round_pair(in_dir, "S0_s0", s0_off, s0_mech)
            ds = load_dataset(in_dir, mode="dev")
            rep = build_report(ds, n_resamples=200, bootstrap_seed=7)

            b0 = rep["arms"]["B0_idm"]
            self.assertEqual(b0["act_max_over_cmd_mps"]["status"], "unavailable")
            self.assertIsNone(b0["act_max_over_cmd_mps"]["point"])
            self.assertEqual(b0["act_max_over_red_cap_mps"]["status"], "unavailable")
            self.assertIsNone(b0["act_max_over_red_cap_mps"]["point"])

            t1 = rep["contrasts"]["T1_S0_vs_B0"]
            self.assertEqual(t1["act_max_over_cmd_mps"]["status"], "unavailable")
            self.assertIsNone(t1["act_max_over_cmd_mps"]["point"])
            self.assertEqual(t1["act_max_over_red_cap_mps"]["status"], "unavailable")
            self.assertIsNone(t1["act_max_over_red_cap_mps"]["point"])

            md = render_markdown(rep)
            self.assertIn("| Max actual speed over command (m/s) |", md)
            cmd_line = next(ln for ln in md.splitlines() if "Max actual speed over command" in ln)
            self.assertTrue(cmd_line.endswith("| N/A |"))

    def test_p1_3_shadow_admissible_empty_valid_and_executed_emergency_unavailable(self):
        seeds = list(range(10000, 10006))
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td)
            s0_off, s0_mech = _make_synthetic_round("S0_s0", seeds, empty_per_ep=1)
            sh_off, sh_mech = _make_synthetic_round("S0_shadow_s0", seeds, empty_per_ep=3)
            _write_round_pair(in_dir, "S0_s0", s0_off, s0_mech)
            _write_round_pair(in_dir, "S0_shadow_s0", sh_off, sh_mech)
            ds = load_dataset(in_dir, mode="dev")
            rep = build_report(ds, n_resamples=200, bootstrap_seed=9)

            sh = rep["arms"]["S0_shadow"]
            self.assertEqual(sh["m3_admissible_empty_rate_pct"]["status"], "ok")
            self.assertAlmostEqual(sh["m3_admissible_empty_rate_pct"]["point"], 3.0, places=10)
            self.assertEqual(sh["shield_executed_emergency_rate_pct"]["status"], "unavailable")
            self.assertIsNone(sh["shield_executed_emergency_rate_pct"]["point"])
            self.assertEqual(
                ds.rounds_by_arm["S0_shadow"][0].metrics["shield_executed_emergency_rate_pct"].no_ci_reason,
                "shadow_no_executed_emergency",
            )

            c3 = rep["contrasts"]["C3_H3a_S0_removal"]
            self.assertEqual(c3["m3_admissible_empty_rate_pct"]["status"], "ok")
            self.assertAlmostEqual(c3["m3_admissible_empty_rate_pct"]["point"], 2.0, places=10)
            self.assertEqual(c3["shield_executed_emergency_rate_pct"]["status"], "unavailable")
            self.assertIsNone(c3["shield_executed_emergency_rate_pct"]["point"])

    def test_p2_1_p2_2_p2_3_p2_6_markdown_latex_formatting_and_table_structure(self):
        seeds = list(range(10000, 10008))
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td)
            for rid in ("B0_idm", "S0_s0", "A1_none_s0", "S0_shadow_s0"):
                off, mech = _make_synthetic_round(rid, seeds)
                _write_round_pair(in_dir, rid, off, mech)
            ds = load_dataset(in_dir, mode="dev")
            rep = build_report(ds, n_resamples=300, bootstrap_seed=13)

            md = render_markdown(rep)
            tex = render_latex(rep)

            # P2-1: _md_escape escapes pipes and newlines; every MD table row has identical column count.
            self.assertEqual(_md_escape("Mean |Jerk|\nline2\r\nline3"), r"Mean \|Jerk\| line2 line3")
            esc_tbl = _render_md_table(["Col|A", "Col\nB"], [["v1|2", "x\ny"]])
            self.assertEqual(esc_tbl[0], r"| Col\|A | Col B |")
            self.assertEqual(esc_tbl[2], r"| v1\|2 | x y |")
            self.assertIn(r"Mean \|Jerk\| (global) (m/s^3)", md)
            self.assertIn(r"Pooled P99 \|Jerk\| (interaction) (m/s^3)", md)

            cur_cols = None
            table_count = 0
            for idx_line, line in enumerate(md.splitlines(), 1):
                if line.startswith("|"):
                    cols = len(re.split(r"(?<!\\)\|", line))
                    if cur_cols is None:
                        cur_cols = cols
                        table_count += 1
                    self.assertEqual(cols, cur_cols, f"Line {idx_line} pipe mismatch: {line}")
                else:
                    cur_cols = None
            self.assertEqual(table_count, 7)

            # P2-2: pp labels & banner disclosure.
            self.assertIn("percentage points (pp)", md)
            self.assertIn("equal-weight averages across training seeds", md)
            self.assertIn("pooled (num/den)", md)
            self.assertIn(r"Main cyclist collision ep rate (% \| Δpp)", md)
            self.assertIn("M1 CF delta (rel - nearest, 35m g/G approaching, all) (pp)", md)
            self.assertIn(r"$\Delta$pp", tex)

            # P2-3: (num/den) displayed on both zero and non-zero rates when show_exposure=True, never on contrasts.
            cell_pos = _fmt_cell(
                dict(status="ok", point=1.4524, seed_sample_std=None,
                     total_num_across_seeds=66.0, total_den_across_seeds=4544.0,
                     ci95=[0.0, 3.28], valid_resamples=300, n_resamples=300),
                "%", show_exposure=True,
            )
            self.assertEqual(cell_pos, "1.45 (66/4544) [0.00, 3.28]")
            cell_neg = _fmt_cell(
                dict(status="ok", point=-3.301, seed_sample_std=None,
                     total_num_across_seeds=-150.0, total_den_across_seeds=4544.0,
                     ci95=[-5.32, -1.32], valid_resamples=300, n_resamples=300),
                "pp", show_exposure=True,
            )
            self.assertEqual(cell_neg, "-3.30 (-150/4544) [-5.32, -1.32]")
            cell_zero = _fmt_cell(
                dict(status="ok", point=0.0, seed_sample_std=None,
                     total_num_across_seeds=0.0, total_den_across_seeds=600.0,
                     ci95=[0.0, 0.0], valid_resamples=300, n_resamples=300),
                "%", show_exposure=True,
            )
            self.assertEqual(cell_zero, "0.00 (0/600) [0.00, 0.00]")
            cell_contrast = _fmt_cell(
                dict(status="ok", point=1.4524, seed_sample_std=None,
                     total_num_across_seeds=66.0, total_den_across_seeds=4544.0,
                     ci95=[0.0, 3.28], valid_resamples=300, n_resamples=300),
                "%", is_contrast=True, show_exposure=True,
            )
            self.assertEqual(cell_contrast, "+1.45 [0.00, +3.28]")
            # Non-zero exposure rate in rendered report shows (num/den)
            self.assertIn("(8/800)", md)
            # Zero exposure rate in rendered report shows (0/den)
            self.assertIn("(0/80)", md)

            # P2-6: unified _build_tables and Table 5 Category column + Table 4A completeness.
            md_tables = _build_tables(rep, latex=False)
            tex_tables = _build_tables(rep, latex=True)
            self.assertEqual(len(md_tables), 7)
            self.assertEqual(len(tex_tables), 7)
            self.assertEqual([t[0] for t in md_tables], [t[0] for t in tex_tables])
            self.assertEqual(md_tables[-1][1], ["Item", "Category", "Reason", "Disclosure"])
            cats = {r[1] for r in md_tables[-1][2]}
            self.assertEqual(cats, {"omitted_ci_by_design", "not_recorded_in_source"})
            self.assertIn("omitted_ci_by_design", md)
            self.assertIn("not_recorded_in_source", md)
            self.assertIn(r"omitted\_ci\_by\_design", tex)
            self.assertIn(r"not\_recorded\_in\_source", tex)
            for prefix in ("m1_missed", "m1_cf_nearest_missed", "m1_cf_rel_missed"):
                for mode_tag in ("app", "app_in"):
                    for kind in ("all", "crossing", "merging"):
                        self.assertIn(f"{prefix}_{mode_tag}_{kind}_pct", TABLE4A_METRICS)
            for mode_tag in ("app", "app_in"):
                for kind in ("all", "crossing", "merging"):
                    self.assertIn(f"m1_cf_delta_{mode_tag}_{kind}_pp", TABLE4A_METRICS)

    def test_p2_4_strict_dev_validation_rejects_spoofing_duplicate_seeds_and_bad_schema(self):
        seeds = list(range(10000, 10004))
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td)
            s0_off, s0_mech = _make_synthetic_round("S0_s0", seeds)

            # 1) Spoofing S0_s0 files as S0_shadow_s0 must fail.
            _write_round_pair(in_dir, "S0_shadow_s0", s0_off, s0_mech)
            with self.assertRaisesRegex(ValueError, "round_id|env_config|m2_mode|eval_tag"):
                load_dataset(in_dir, mode="dev")
            (in_dir / "S0_shadow_s0.official.json").unlink()
            (in_dir / "S0_shadow_s0.mechanism.json").unlink()

            # 2) Spoofing even if round_spec.round_id is edited while episode.m2.config.mode stays enforce.
            sh_off, sh_mech = _make_synthetic_round("S0_shadow_s0", seeds)
            sh_off_bad_ep = copy.deepcopy(sh_off)
            sh_off_bad_ep["episode_records"][1]["m2"]["config"]["mode"] = "enforce"
            _write_round_pair(in_dir, "S0_shadow_s0", sh_off_bad_ep, sh_mech)
            with self.assertRaisesRegex(ValueError, "m2.config.mode"):
                load_dataset(in_dir, mode="dev")
            (in_dir / "S0_shadow_s0.official.json").unlink()
            (in_dir / "S0_shadow_s0.mechanism.json").unlink()

            # 3) Duplicate scenario seeds raise ValueError.
            dup_off = copy.deepcopy(s0_off)
            dup_mech = copy.deepcopy(s0_mech)
            dup_off["episode_records"][1]["seed"] = dup_off["episode_records"][0]["seed"]
            dup_mech["per_episode"][1]["seed"] = dup_mech["per_episode"][0]["seed"]
            _write_round_pair(in_dir, "S0_s0", dup_off, dup_mech)
            with self.assertRaisesRegex(ValueError, "duplicate scenario seeds"):
                load_dataset(in_dir, mode="dev")

            # 4) Bad mechanism schema raises ValueError, while v2 is accepted.
            bad_schema_mech = copy.deepcopy(s0_mech)
            bad_schema_mech["schema"] = "phase4_3_2_mechanism_stratification_v1"
            _write_round_pair(in_dir, "S0_s0", s0_off, bad_schema_mech)
            with self.assertRaisesRegex(ValueError, "unsupported mechanism schema"):
                load_dataset(in_dir, mode="dev")

            v2_mech = copy.deepcopy(s0_mech)
            v2_mech["schema"] = "phase4_3_2_mechanism_stratification_v2"
            _write_round_pair(in_dir, "S0_s0", s0_off, v2_mech)
            ds_v2 = load_dataset(in_dir, mode="dev")
            self.assertEqual(len(ds_v2.rounds_by_arm["S0"]), 1)

    def test_p2_zero_event_and_zero_pct_count_render_denominator_not_continuous(self):
        # Verify show_exposure=True flags on Group A event rates/counts and Group D event counts,
        # while m3_rho_diff_pct and pet_expired_gap_total stay show_exposure=False.
        expected_show_exposure = (
            "main_cyclist_collision_ep_rate_pct",
            "main_total_collision_ep_rate_pct",
            "main_total_collisions_total",
            "main_cyclist_collisions_total",
            "main_non_cyclist_collisions_total",
            "av_timeout_rate_pct",
            "main_gridlock_rate_pct",
            "drain_only_collisions_total",
            "drain_gridlock_rate_pct",
            "drain_handed_over_av_cyclist_total",
            "drain_handed_over_av_motor_total",
            "tls_red_crossings_total",
            "tls_red_strict_total",
            "tls_red_yellow_boundary_total",
            "tls_red_other_transition_total",
            "tls_red_unknown_prev_total",
            "m2_hard_infeasible_signal_total",
            "m2_hard_infeasible_motor_total",
            "m2_hard_infeasible_lane_total",
        )
        for mk in expected_show_exposure:
            self.assertTrue(METRICS_BY_KEY[mk].show_exposure, f"{mk} should have show_exposure=True")
        self.assertFalse(METRICS_BY_KEY["m3_rho_diff_pct"].show_exposure)
        self.assertFalse(METRICS_BY_KEY["pet_expired_gap_total"].show_exposure)
        self.assertFalse(METRICS_BY_KEY["av_mean_stop_time_s"].show_exposure)

        seeds = list(range(10000, 10010))

        def s0_zero_hook(_idx, _seed, ep_rec, mech_ep):
            ep_rec["av_mean_stop_time"] = 0.0
            ep_rec["av_in_junction_stop_time"] = 0.0
            ep_rec["m3_target_divergence_count"] = 0
            ep_rec["recovery_excluded_prob_mass_on_divergent"] = None
            mech_ep["state"]["overall"]["m3_diverged"] = 0
            mech_ep["state"]["overall"]["rec_excl_mass_sum"] = 0.0
            mech_ep["state"]["by_vis"]["0_3"]["m3_diverged"] = 0
            mech_ep["state"]["by_vis"]["0_3"]["rec_excl_mass_sum"] = 0.0
            mech_ep["observed_pet_main"]["crossing"]["expired_gap"] = 0
            mech_ep["observed_pet_main"]["all"]["expired_gap"] = 0

        def a1_col_hook(idx, _seed, ep_rec, _mech_ep):
            if idx == 0:
                ep_rec["main_cyclist_collisions"] = 1
                ep_rec["main_total_collisions"] = 1

        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td)
            for rid in ("S0_s0", "S0_s1"):
                off, mech = _make_synthetic_round(rid, seeds, ep_hook=s0_zero_hook)
                _write_round_pair(in_dir, rid, off, mech)
            a1_off0, a1_mech0 = _make_synthetic_round("A1_none_s0", seeds, ep_hook=a1_col_hook)
            a1_off1, a1_mech1 = _make_synthetic_round("A1_none_s1", seeds)
            _write_round_pair(in_dir, "A1_none_s0", a1_off0, a1_mech0)
            _write_round_pair(in_dir, "A1_none_s1", a1_off1, a1_mech1)

            ds = load_dataset(in_dir, mode="dev")
            rep = build_report(ds, n_resamples=300, bootstrap_seed=29)
            md = render_markdown(rep)
            tex = render_latex(rep)

        def parse_md_tables(md_text):
            tables = {}
            cur_title = None
            headers = None
            for line in md_text.splitlines():
                if line.startswith("## "):
                    cur_title = line[3:].strip()
                    headers = None
                    tables[cur_title] = {}
                elif cur_title and line.startswith("|"):
                    cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
                    if all(set(c) <= {"-", ":"} for c in cells):
                        continue
                    if headers is None:
                        headers = cells
                    else:
                        tables[cur_title][cells[0]] = dict(zip(headers, cells))
            return tables

        def parse_tex_tables(tex_text):
            tables = {}
            cur_title = None
            headers = None
            for line in tex_text.splitlines():
                m_cap = re.match(r"\\caption\{(.+)\}$", line.strip())
                if m_cap:
                    cur_title = m_cap.group(1)
                    headers = None
                    tables[cur_title] = {}
                elif cur_title and " & " in line and line.rstrip().endswith(r"\\"):
                    row_str = line.rstrip()[:-2].strip()
                    cells = [c.strip() for c in row_str.split(" & ")]
                    if headers is None:
                        headers = cells
                    else:
                        tables[cur_title][cells[0]] = dict(zip(headers, cells))
            return tables

        md_tbls = parse_md_tables(md)
        tex_tbls = parse_tex_tables(tex)

        t1_md = md_tbls["Table 1: System Comparison (B0 / B2 / B3 / S0 + Contrasts)"]
        t2_md = md_tbls["Table 2: Module Ablations (S0 / A1_none / A2_legacy + C1_M1 & C2_end_to_end)"]
        t4b_md = md_tbls["Table 4B: M2 Physical Compliance, Signal Crossings, PET & Smoothness"]

        t1_tex = tex_tbls["Table 1: System Comparison (B0 / B2 / B3 / S0 + Contrasts)"]
        t2_tex = tex_tbls[r"Table 2: Module Ablations (S0 / A1\_none / A2\_legacy + C1\_M1 \& C2\_end\_to\_end)"]
        t4b_tex = tex_tbls[r"Table 4B: M2 Physical Compliance, Signal Crossings, PET \& Smoothness"]

        # Zero Group A event rates (collision, timeout, gridlock) render (0/20) in MD & LaTeX
        for md_label, tex_label in (
            (r"Main cyclist collision ep rate (% \| Δpp)", r"Main cyclist collision ep rate (\% | $\Delta$pp)"),
            (r"Main total collision ep rate (% \| Δpp)", r"Main total collision ep rate (\% | $\Delta$pp)"),
            (r"AV timeout ep rate (% \| Δpp)", r"AV timeout ep rate (\% | $\Delta$pp)"),
            (r"Main gridlock ep rate (% \| Δpp)", r"Main gridlock ep rate (\% | $\Delta$pp)"),
            (r"Drain gridlock ep rate (% \| Δpp)", r"Drain gridlock ep rate (\% | $\Delta$pp)"),
        ):
            self.assertEqual(t1_md[md_label]["S0"], "0.00 ± 0.00 (0/20) [0.00, 0.00]")
            self.assertEqual(t1_tex[tex_label]["S0"], r"0.00 $\pm$ 0.00 (0/20) [0.00, 0.00]")

        # Zero Group A/D counts and non-show_exposure count (pet_expired_gap_total) render (0/20)
        self.assertEqual(t1_md["Main cyclist collisions (count)"]["S0"], "0 ± 0 (0/20) [0, 0]")
        self.assertEqual(t1_tex["Main cyclist collisions (count)"]["S0"], r"0 $\pm$ 0 (0/20) [0, 0]")
        self.assertEqual(t4b_md["Main red-light crossings (count)"]["S0"], "0 ± 0 (0/20) [0, 0]")
        self.assertEqual(t4b_tex["Main red-light crossings (count)"]["S0"], r"0 $\pm$ 0 (0/20) [0, 0]")
        self.assertEqual(t4b_md["M2 signal hard-limit residuals (count)"]["S0"], "0 ± 0 (0/20) [0, 0]")
        self.assertEqual(t4b_tex["M2 signal hard-limit residuals (count)"]["S0"], r"0 $\pm$ 0 (0/20) [0, 0]")
        self.assertEqual(t4b_md["Expired-gap PET encounters (>15s) (count)"]["S0"], "0 ± 0 (0/20) [0, 0]")
        self.assertEqual(t4b_tex["Expired-gap PET encounters (>15s) (count)"]["S0"], r"0 $\pm$ 0 (0/20) [0, 0]")

        # Non-zero Group A rate & count on A1_none render (1/20), while contrast C1_M1 never gets (num/den)
        a1_rate_md = t2_md[r"Main cyclist collision ep rate (% \| Δpp)"]["A1_none"]
        a1_rate_tex = t2_tex[r"Main cyclist collision ep rate (\% | $\Delta$pp)"][r"A1\_none"]
        self.assertIn("(1/20)", a1_rate_md)
        self.assertIn("(1/20)", a1_rate_tex)
        self.assertIn("(1/20)", t2_md["Main cyclist collisions (count)"]["A1_none"])
        self.assertIn("(1/20)", t2_tex["Main cyclist collisions (count)"][r"A1\_none"])
        c1_rate_md = t2_md[r"Main cyclist collision ep rate (% \| Δpp)"]["C1_M1"]
        c1_rate_tex = t2_tex[r"Main cyclist collision ep rate (\% | $\Delta$pp)"][r"C1\_M1"]
        self.assertNotRegex(c1_rate_md, r"\(-?\d+/\d+\)")
        self.assertNotRegex(c1_rate_tex, r"\(-?\d+/\d+\)")

        # Non-show_exposure % metric at 0.0 (m3_rho_diff_pct) unconditionally renders (0/den)
        self.assertEqual(
            t2_md[r"M3 target divergence rate rho_diff (% \| Δpp)"]["S0"],
            "0.00 ± 0.00 (0/1980) [0.00, 0.00]",
        )
        self.assertEqual(
            t2_tex[r"M3 target divergence rate rho\_diff (\% | $\Delta$pp)"]["S0"],
            r"0.00 $\pm$ 0.00 (0/1980) [0.00, 0.00]",
        )

        # Continuous 0.0 stop time (s) does NOT append (0/den) in MD or LaTeX
        for md_label, tex_label in (
            ("AV mean stop time (s)", "AV mean stop time (s)"),
            ("AV in-junction stop time (s)", "AV in-junction stop time (s)"),
        ):
            self.assertEqual(t1_md[md_label]["S0"], "0.000 ± 0.000 [0.000, 0.000]")
            self.assertEqual(t1_tex[tex_label]["S0"], r"0.000 $\pm$ 0.000 [0.000, 0.000]")
            self.assertNotIn("/", t1_md[md_label]["S0"])
            self.assertNotIn("/", t1_tex[tex_label]["S0"])


class RealDevReportReplayTests(unittest.TestCase):
    @unittest.skipUnless(_dir_accessible(SMOKE_DIR), "Smoke phase43_rebuild reports not present")
    def test_smoke_v3_end_to_end_offline(self):
        ds = load_dataset(SMOKE_DIR, mode="dev")
        self.assertEqual(ds.seeds, (10000, 10001, 10002))
        rep = build_report(ds, n_resamples=300, bootstrap_seed=42)
        self.assertFalse(rep["metadata"]["is_confirmation"])
        self.assertEqual(rep["contrasts"]["C1_M1"]["main_cyclist_collision_ep_rate_pct"]["status"],
                         "missing_arm")
        self.assertEqual(rep["contrasts"]["C2_end_to_end"]["main_cyclist_collision_ep_rate_pct"]["status"],
                         "ok")
        self.assertEqual(rep["contrasts"]["C3_H3a_S0_removal"]["main_cyclist_collision_ep_rate_pct"]["status"],
                         "ok")
        self.assertIsNone(rep["arms"]["B0_idm"]["m3_D_global_pct"]["point"])
        self.assertEqual(rep["arms"]["B0_idm"]["m3_D_global_pct"]["status"], "unavailable")
        self.assertIsNone(rep["arms"]["B0_idm"]["act_max_over_cmd_mps"]["point"])
        self.assertIsNone(rep["arms"]["B0_idm"]["act_max_over_red_cap_mps"]["point"])
        self.assertIsNone(rep["contrasts"]["T1_S0_vs_B0"]["act_max_over_cmd_mps"]["point"])
        self.assertEqual(rep["arms"]["S0_shadow"]["m3_admissible_empty_rate_pct"]["status"], "ok")
        self.assertIsNone(rep["arms"]["S0_shadow"]["shield_executed_emergency_rate_pct"]["point"])
        self.assertIsNone(rep["contrasts"]["C3_H3a_S0_removal"]["shield_executed_emergency_rate_pct"]["point"])

        md = render_markdown(rep)
        tex = render_latex(rep)
        self.assertIn("DEVELOPMENT / PARTIAL SET", md)
        self.assertIn("Table 4C: M3 Conditional Safety Consistency Decomposition", md)
        self.assertIn("Table 5: Unrecoverable Metrics", md)
        self.assertIn("omitted_ci_by_design", md)
        self.assertIn("100.00 (ref)", md)
        self.assertIn(r"\toprule", tex)
        with tempfile.TemporaryDirectory() as td:
            report_main(["--input-dir", str(SMOKE_DIR), "--output-dir", td,
                         "--mode", "dev", "--n-resamples", "200",
                         "--rounds", "S0_s0,A2_legacy_s0"])
            loaded = read(Path(td) / "summary.json")
            self.assertEqual(loaded["metadata"]["rounds_loaded"], 2)

    @unittest.skipUnless(_dir_accessible(DEV20_DIR), "Scratch dev20_fixed reports not present")
    def test_dev20_fixed_paired_bootstrap_c1_c2(self):
        ds = load_dataset(DEV20_DIR, mode="dev")
        self.assertEqual(ds.seeds, tuple(range(10000, 10020)))
        rep = build_report(ds, n_resamples=1000, bootstrap_seed=20260403)
        c1 = rep["contrasts"]["C1_M1"]
        c2 = rep["contrasts"]["C2_end_to_end"]
        self.assertEqual(c1["m1_missed_app_merging_pct"]["status"], "ok")
        self.assertEqual(len(c1["m1_missed_app_merging_pct"]["ci95"]), 2)
        self.assertEqual(rep["arms"]["S0"]["m1_cf_delta_app_all_pp"]["status"], "ok")
        self.assertEqual(c2["jerk_p99_interaction_mps3"]["status"], "round_only")
        self.assertIsNone(c2["jerk_p99_interaction_mps3"]["ci95"])
        self.assertIn("Table 4A", render_markdown(rep))
        self.assertEqual(parse_round_identity("B0_idm"), ("B0_idm", None))
        self.assertEqual(parse_round_identity("A2_legacy_on_m2_s1"), ("A2_legacy_on_m2", 1))
