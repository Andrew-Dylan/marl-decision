"""Cross-round statistical report and paper tables (Markdown/LaTeX) for Phase 4.3."""

import argparse
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.analysis.phase43.plan import require
from scripts.analysis.phase43.results import write

from .bootstrap import make_resample_indices, summarize_arm_metric, summarize_contrast
from .metrics import (
    ARM_ORDER,
    CONTRASTS,
    CONTRASTS_BY_KEY,
    METRICS,
    METRICS_BY_KEY,
    STRATA_GROUPS,
    UNRECOVERABLE_METRICS,
    load_dataset,
)

STRATUM_METRIC_KINDS = {
    "decisions": ("count_sum", None),
    "share_of_active_pct": ("ratio", None),
    "constrained_share_pct": ("ratio", None),
    "D_global_pct": ("ratio", None),
    "A_global_pct": ("ratio", None),
    "D_constrained_pct": ("ratio", None),
    "A_constrained_pct": ("ratio", None),
}

TABLE1_METRICS = (
    "main_cyclist_collision_ep_rate_pct",
    "main_cyclist_collisions_total",
    "main_total_collision_ep_rate_pct",
    "main_total_collisions_total",
    "main_non_cyclist_collisions_total",
    "av_passing_rate_pct",
    "main_cyclist_passing_rate_pct",
    "cyclist_passing_rate_pct",
    "av_mean_stop_time_s",
    "av_in_junction_stop_time_s",
    "av_timeout_rate_pct",
    "main_gridlock_rate_pct",
    "pet_combined_risk_all_pct",
    "pet_min_s_all",
    "ttc_substep_lt2s_pct",
    "jerk_mean_interaction_mps3",
    "jerk_p99_interaction_mps3",
    "jerk_mean_global_mps3",
    "jerk_p99_global_mps3",
    "av_cyclist_max_drac_mps2",
    "tls_red_crossing_rate_pct",
    "act_cmd_infeasible_rate_pct",
    "act_speed_exceeds_cmd_rate_pct",
    "drain_only_collisions_total",
    "drain_gridlock_rate_pct",
)

TABLE2_METRICS = (
    "main_cyclist_collision_ep_rate_pct",
    "main_cyclist_collisions_total",
    "av_passing_rate_pct",
    "main_cyclist_passing_rate_pct",
    "av_mean_stop_time_s",
    "av_in_junction_stop_time_s",
    "m1_missed_app_all_pct",
    "m1_missed_app_crossing_pct",
    "m1_missed_app_merging_pct",
    "m1_cf_nearest_missed_app_merging_pct",
    "m1_cf_rel_missed_app_merging_pct",
    "m1_cf_delta_app_merging_pp",
    "pet_combined_risk_all_pct",
    "pet_combined_risk_crossing_pct",
    "pet_combined_risk_merging_pct",
    "pet_min_s_all",
    "ttc_substep_lt2s_pct",
    "jerk_mean_interaction_mps3",
    "jerk_p99_interaction_mps3",
    "jerk_p99_potential_interaction_35m_mps3",
    "jerk_p99_global_mps3",
    "av_cyclist_max_drac_mps2",
    "tls_red_crossing_rate_pct",
    "act_cmd_infeasible_rate_pct",
    "act_speed_exceeds_cmd_rate_pct",
    "m3_D_global_pct",
    "m3_A_global_pct",
    "m3_D_constrained_pct",
    "m3_A_constrained_pct",
    "m3_rho_diff_pct",
    "m3_M_R_pct",
    "m3_admissible_empty_rate_pct",
    "shield_executed_emergency_rate_pct",
)

TABLE3_METRICS = (
    "main_cyclist_collision_ep_rate_pct",
    "main_cyclist_collisions_total",
    "main_total_collision_ep_rate_pct",
    "main_total_collisions_total",
    "av_passing_rate_pct",
    "main_cyclist_passing_rate_pct",
    "av_mean_stop_time_s",
    "av_in_junction_stop_time_s",
    "pet_combined_risk_all_pct",
    "pet_combined_risk_crossing_pct",
    "pet_overlap_rate_all_pct",
    "pet_min_s_all",
    "ttc_substep_lt2s_pct",
    "jerk_mean_interaction_mps3",
    "jerk_p99_interaction_mps3",
    "jerk_p99_global_mps3",
    "av_cyclist_max_drac_mps2",
    "tls_red_crossing_rate_pct",
    "act_cmd_infeasible_rate_pct",
    "act_speed_exceeds_cmd_rate_pct",
    "m3_D_global_pct",
    "m3_A_global_pct",
    "m3_D_constrained_pct",
    "m3_A_constrained_pct",
    "m3_constrained_share_pct",
    "m3_admissible_empty_rate_pct",
    "shield_executed_emergency_rate_pct",
    "shield_safety_blocked_rate_pct",
    "shield_det_changed_rate_pct",
)

TABLE4A_METRICS = (
    "m1_mean_visible_60m",
    "m1_overflow_ge7_share_pct",
    "m1_order_diff_rate_pct",
    "m1_set_diff_rate_pct",
    "m1_missed_app_all_pct",
    "m1_missed_app_crossing_pct",
    "m1_missed_app_merging_pct",
    "m1_missed_app_in_all_pct",
    "m1_missed_app_in_crossing_pct",
    "m1_missed_app_in_merging_pct",
    "m1_cf_nearest_missed_app_all_pct",
    "m1_cf_nearest_missed_app_crossing_pct",
    "m1_cf_nearest_missed_app_merging_pct",
    "m1_cf_nearest_missed_app_in_all_pct",
    "m1_cf_nearest_missed_app_in_crossing_pct",
    "m1_cf_nearest_missed_app_in_merging_pct",
    "m1_cf_rel_missed_app_all_pct",
    "m1_cf_rel_missed_app_crossing_pct",
    "m1_cf_rel_missed_app_merging_pct",
    "m1_cf_rel_missed_app_in_all_pct",
    "m1_cf_rel_missed_app_in_crossing_pct",
    "m1_cf_rel_missed_app_in_merging_pct",
    "m1_cf_delta_app_all_pp",
    "m1_cf_delta_app_crossing_pp",
    "m1_cf_delta_app_merging_pp",
    "m1_cf_delta_app_in_all_pp",
    "m1_cf_delta_app_in_crossing_pp",
    "m1_cf_delta_app_in_merging_pp",
)

TABLE4B_METRICS = (
    "act_cmd_infeasible_rate_pct",
    "act_speed_exceeds_cmd_rate_pct",
    "act_max_over_cmd_mps",
    "act_red_cap_exceeds_rate_pct",
    "act_max_over_red_cap_mps",
    "tls_red_crossing_rate_pct",
    "tls_red_crossings_total",
    "tls_red_strict_total",
    "tls_red_yellow_boundary_total",
    "tls_red_other_transition_total",
    "tls_red_unknown_prev_total",
    "m2_hard_infeasible_rate_pct",
    "m2_hard_infeasible_signal_total",
    "m2_hard_infeasible_motor_total",
    "m2_hard_infeasible_lane_total",
    "m2_beh_narrower_than_hard_pct",
    "pet_combined_risk_all_pct",
    "pet_combined_risk_crossing_pct",
    "pet_combined_risk_merging_pct",
    "pet_overlap_rate_all_pct",
    "pet_short_non_overlap_rate_all_pct",
    "pet_valid_encounters_total",
    "pet_expired_gap_total",
    "pet_min_s_all",
    "pet_min_s_crossing",
    "pet_min_s_merging",
    "ttc_substep_lt2s_pct",
    "ttc_substep_lt3s_pct",
    "ttc_pair_lt2s_pct",
    "ttc_pair_lt3s_pct",
    "jerk_mean_global_mps3",
    "jerk_p99_global_mps3",
    "jerk_mean_potential_interaction_35m_mps3",
    "jerk_p99_potential_interaction_35m_mps3",
    "jerk_mean_interaction_mps3",
    "jerk_p99_interaction_mps3",
)


def build_report(dataset, n_resamples=10_000, bootstrap_seed=20260403):
    require(
        dataset.mode != "confirm"
        or (not isinstance(n_resamples, bool) and int(n_resamples) == 10_000),
        f"Confirmation mode requires n_resamples == 10000, got {n_resamples}",
    )
    idx = make_resample_indices(len(dataset.seeds), n_resamples=n_resamples,
                                bootstrap_seed=bootstrap_seed)
    present_arms = [arm for arm in ARM_ORDER if arm in dataset.rounds_by_arm]
    arms_out = {}
    for arm in present_arms:
        rounds = dataset.rounds_by_arm[arm]
        arms_out[arm] = {
            spec.key: summarize_arm_metric(
                rounds, spec.kind, lambda r, k=spec.key: r.metrics[k], idx,
                no_ci_reason=spec.no_ci_reason,
            )
            for spec in METRICS
        }

    contrasts_out = {}
    for c_spec in CONTRASTS:
        contrasts_out[c_spec.key] = {
            spec.key: summarize_contrast(
                dataset, c_spec, spec.kind, lambda r, k=spec.key: r.metrics[k], idx,
                no_ci_reason=spec.no_ci_reason,
            )
            for spec in METRICS
        }

    strata_contrasts = [CONTRASTS_BY_KEY[k] for k in
                        ("C1_M1", "C3_H3a_S0_removal", "C3_H3b_B3_removal")]
    strata_out = {"arms": {}, "contrasts": {}}
    for arm in present_arms:
        rounds = dataset.rounds_by_arm[arm]
        arm_strata = {}
        for grp, buckets in STRATA_GROUPS.items():
            arm_strata[grp] = {
                bkt: {
                    sk: summarize_arm_metric(
                        rounds, m_kind,
                        lambda r, g=grp, b=bkt, k=sk: r.strata[g][b][k],
                        idx, no_ci_reason=reason,
                    )
                    for sk, (m_kind, reason) in STRATUM_METRIC_KINDS.items()
                }
                for bkt in buckets
            }
        strata_out["arms"][arm] = arm_strata

    for c_spec in strata_contrasts:
        c_strata = {}
        for grp, buckets in STRATA_GROUPS.items():
            c_strata[grp] = {
                bkt: {
                    sk: summarize_contrast(
                        dataset, c_spec, m_kind,
                        lambda r, g=grp, b=bkt, k=sk: r.strata[g][b][k],
                        idx, no_ci_reason=reason,
                    )
                    for sk, (m_kind, reason) in STRATUM_METRIC_KINDS.items()
                }
                for bkt in buckets
            }
        strata_out["contrasts"][c_spec.key] = c_strata

    is_confirm = dataset.mode == "confirm"
    seeds = dataset.seeds
    return dict(
        schema="phase4_3_2_cross_round_report_v1",
        metadata=dict(
            mode=dataset.mode,
            is_confirmation=is_confirm,
            input_dir=str(dataset.input_dir),
            n_scenarios=len(seeds),
            seed_min=seeds[0],
            seed_max=seeds[-1],
            seeds=list(seeds),
            n_resamples=int(n_resamples),
            bootstrap_seed=int(bootstrap_seed),
            present_arms=present_arms,
            seeds_per_arm={arm: [r.train_seed for r in dataset.rounds_by_arm[arm]]
                           for arm in present_arms},
            rounds_loaded=sum(len(v) for v in dataset.rounds_by_arm.values()),
        ),
        metric_specs=[vars(s) for s in METRICS],
        contrast_specs=[vars(c) for c in CONTRASTS],
        arms=arms_out,
        contrasts=contrasts_out,
        strata=strata_out,
        unrecoverable_metrics=list(UNRECOVERABLE_METRICS),
    )


def _md_escape(text):
    """Escape pipe and newline characters so Markdown table columns never split."""
    return (str(text)
            .replace("\r\n", " ")
            .replace("\n", " ")
            .replace("\r", " ")
            .replace("|", r"\|"))


def _tex_escape(text):
    out = (str(text)
           .replace("\\", r"\textbackslash{}")
           .replace("&", r"\&")
           .replace("%", r"\%")
           .replace("_", r"\_")
           .replace("#", r"\#"))
    return out.replace("^3", r"$^3$").replace("^2", r"$^2$").replace("Δ", r"$\Delta$")


def _fmt_num(val, spec_unit):
    if spec_unit == "count":
        if abs(val - round(val)) < 1e-9:
            return f"{int(round(val))}"
        return f"{val:.2f}"
    if spec_unit in ("s", "m/s", "m/s^2", "m/s^3", "cyclists"):
        return f"{val:.3f}"
    return f"{val:.2f}"


def _signed_num(val, spec_unit, signed):
    s = _fmt_num(val, spec_unit)
    if signed and val > 0 and any(ch in "123456789" for ch in s):
        return f"+{s}"
    if s.startswith("-") and not any(ch in "123456789" for ch in s):
        return s.lstrip("-")
    return s


def _is_int_valued(val):
    return (val is not None
            and isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(val)
            and abs(val - round(val)) < 1e-9)


def _fmt_cell(entry, spec_unit, *, latex=False, is_contrast=False, show_exposure=False):
    if entry is None:
        return "N/A"
    st = entry.get("status")
    pt = entry.get("point")
    if pt is None:
        if st == "zero_denominator":
            return "undef (0/0)"
        return "N/A"
    pm = r"$\pm$" if latex else "±"
    base = _signed_num(pt, spec_unit, is_contrast)
    std = entry.get("seed_sample_std")
    parts = [base if std is None else f"{base} {pm} {_fmt_num(std, spec_unit)}"]
    if not is_contrast and (show_exposure or (pt == 0.0 and spec_unit in ("%", "count"))):
        num_val = entry.get("total_num_across_seeds")
        den_val = entry.get("total_den_across_seeds")
        if _is_int_valued(num_val) and _is_int_valued(den_val) and round(den_val) > 0:
            parts.append(f"({int(round(num_val))}/{int(round(den_val))})")
    ci = entry.get("ci95")
    if ci is not None:
        lo = _signed_num(ci[0], spec_unit, is_contrast)
        hi = _signed_num(ci[1], spec_unit, is_contrast)
        ci_str = f"[{lo}, {hi}]"
        if entry["valid_resamples"] < entry["n_resamples"]:
            ci_str += f" ({entry['valid_resamples']}/{entry['n_resamples']})"
        parts.append(ci_str)
    elif entry.get("no_ci_reason"):
        parts.append("[no CI]")
    return " ".join(parts)


def _banner_lines(meta, latex=False):
    mode_tag = (
        f"CONFIRMATION SET ({meta['seed_min']}..{meta['seed_max']}, N={meta['n_scenarios']} paired scenarios, {meta['rounds_loaded']}/28 rounds)"
        if meta["is_confirmation"] else
        f"DEVELOPMENT / PARTIAL SET ({meta['seed_min']}..{meta['seed_max']}, N={meta['n_scenarios']} scenarios, {meta['rounds_loaded']} rounds — NOT CONFIRMATION)"
    )
    info = (f"Bootstrap resamples: B={meta['n_resamples']} (seed={meta['bootstrap_seed']}), "
            "ratio estimators use sum(num)/sum(den) per resample, cross-seed std uses ddof=1.")
    notes = (
        "Contrast columns for % metrics are in percentage points (pp), labeled (% | Δpp). "
        "Arm point estimates, ± std, and 95% CIs are equal-weight averages across training seeds, "
        "whereas pooled (num/den) shows raw counts summed across seeds."
    )
    if latex:
        return [f"% {mode_tag}", f"% {info}", f"% {notes}"]
    return [
        "# Phase 4.3 Cross-Round Statistical Report",
        "",
        f"> **{mode_tag}**  ",
        f"> {info}  ",
        f"> {notes}",
        "",
    ]


def _table_specs():
    return [
        ("Table 1: System Comparison (B0 / B2 / B3 / S0 + Contrasts)",
         ("B0_idm", "B2", "B3", "S0"),
         ("T1_S0_vs_B3", "T1_S0_vs_B2", "T1_S0_vs_B0"),
         TABLE1_METRICS),
        ("Table 2: Module Ablations (S0 / A1_none / A2_legacy + C1_M1 & C2_end_to_end)",
         ("S0", "A1_none", "A2_legacy"),
         ("C1_M1", "C2_end_to_end"),
         TABLE2_METRICS),
        ("Table 3: Frozen-Weight 2x2 Crossing & Shield Removal",
         ("S0", "S0_on_legacy", "A2_legacy_on_m2", "A2_legacy", "S0_shadow", "B3", "B3_noshield"),
         ("C2_switch_on_M2_trained", "C2_switch_on_Legacy_trained", "C2_interaction",
          "C3_H3a_S0_removal", "C3_H3b_B3_removal"),
         TABLE3_METRICS),
        ("Table 4A: M1 Priority Cyclist Coverage & Counterfactual Sorting (35m, g/G)",
         ("S0", "A1_none", "A2_legacy", "B3", "B2", "B0_idm"),
         ("C1_M1",),
         TABLE4A_METRICS),
        ("Table 4B: M2 Physical Compliance, Signal Crossings, PET & Smoothness",
         ("S0", "A1_none", "A2_legacy", "S0_on_legacy", "A2_legacy_on_m2", "S0_shadow",
          "B3", "B3_noshield", "B0_idm"),
         ("C2_end_to_end", "C2_switch_on_M2_trained", "C2_switch_on_Legacy_trained"),
         TABLE4B_METRICS),
    ]


def _render_md_table(headers, rows):
    esc_headers = [_md_escape(h) for h in headers]
    out = [
        "| " + " | ".join(esc_headers) + " |",
        "|" + "|".join(["---"] + ["---:" for _ in esc_headers[1:]]) + "|",
    ]
    for row in rows:
        out.append("| " + " | ".join(_md_escape(cell) for cell in row) + " |")
    out.append("")
    return out


def _render_tex_table(caption, headers, rows):
    cols = "l" + "r" * (len(headers) - 1)
    out = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & ".join(_tex_escape(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        escaped = [_tex_escape(row[0])] + [
            c.replace("%", r"\%") if r"$\pm$" in c else _tex_escape(c) for c in row[1:]
        ]
        out.append(" & ".join(escaped) + r" \\")
    out.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return out


def _strata_rows(report, *, latex=False):
    arms = [a for a in ("S0", "A1_none", "A2_legacy", "B3", "S0_shadow") if a in report["arms"]]
    strata = report["strata"]["arms"]
    rows = []
    # Overall reference row
    for arm in arms:
        ov = report["arms"][arm]
        rows.append([
            f"overall ({arm})",
            "100.00 (ref)",
            _fmt_cell(ov["m3_constrained_share_pct"], "%", latex=latex),
            _fmt_cell(ov["m3_D_global_pct"], "%", latex=latex),
            _fmt_cell(ov["m3_A_global_pct"], "%", latex=latex),
            _fmt_cell(ov["m3_D_constrained_pct"], "%", latex=latex),
            _fmt_cell(ov["m3_A_constrained_pct"], "%", latex=latex),
        ])
    for grp, buckets in STRATA_GROUPS.items():
        for bkt in buckets:
            for arm in arms:
                if grp != "by_vis" and strata[arm][grp][bkt]["decisions"]["status"] == "unavailable":
                    continue
                cell_d = strata[arm][grp][bkt]
                rows.append([
                    f"{grp}:{bkt} ({arm})",
                    _fmt_cell(cell_d["share_of_active_pct"], "%", latex=latex),
                    _fmt_cell(cell_d["constrained_share_pct"], "%", latex=latex),
                    _fmt_cell(cell_d["D_global_pct"], "%", latex=latex),
                    _fmt_cell(cell_d["A_global_pct"], "%", latex=latex),
                    _fmt_cell(cell_d["D_constrained_pct"], "%", latex=latex),
                    _fmt_cell(cell_d["A_constrained_pct"], "%", latex=latex),
                ])
    return rows


def _metric_row_label(spec):
    if spec.contrast_unit and spec.contrast_unit != spec.unit:
        return f"{spec.label} ({spec.unit} | Δ{spec.contrast_unit})"
    return f"{spec.label} ({spec.unit})"


def _build_tables(report, latex=False):
    """Build (title, headers, rows) for Tables 1-4B, Table 4C, and Table 5."""
    tables = []
    for title, arms, contrasts, metric_keys in _table_specs():
        headers = ["Metric (Unit)", *arms, *contrasts]
        rows = []
        for mk in metric_keys:
            sp = METRICS_BY_KEY[mk]
            row = [_metric_row_label(sp)]
            for arm in arms:
                row.append(_fmt_cell(
                    report["arms"].get(arm, {}).get(mk),
                    sp.unit,
                    latex=latex,
                    show_exposure=sp.show_exposure,
                ))
            for ck in contrasts:
                row.append(_fmt_cell(
                    report["contrasts"].get(ck, {}).get(mk),
                    sp.unit,
                    latex=latex,
                    is_contrast=True,
                ))
            rows.append(row)
        tables.append((title, headers, rows))

    c_headers = [
        "Stratum (Arm)", "Active Share (%)", "Constrained (%)",
        "D_global (%)", "A_global (%)", "D_constr (%)", "A_constr (%)",
    ]
    tables.append((
        "Table 4C: M3 Conditional Safety Consistency Decomposition",
        c_headers,
        _strata_rows(report, latex=latex),
    ))

    u_rows = [
        [u["key"], u["category"], u["reason"], u["disclosure"]]
        for u in report["unrecoverable_metrics"]
    ]
    tables.append((
        "Table 5: Unrecoverable Metrics & Omitted Scenario CIs",
        ["Item", "Category", "Reason", "Disclosure"],
        u_rows,
    ))
    return tables


def render_markdown(report):
    lines = _banner_lines(report["metadata"], latex=False)
    for title, headers, rows in _build_tables(report, latex=False):
        lines.extend([f"## {title}", ""])
        lines.extend(_render_md_table(headers, rows))
    return "\n".join(lines)


def render_latex(report):
    lines = _banner_lines(report["metadata"], latex=True)
    for title, headers, rows in _build_tables(report, latex=True):
        lines.extend(_render_tex_table(title, headers, rows))
    return "\n".join(lines)


def _write_text_atomic(path, text):
    tmp = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
            tmp = Path(handle.name)
            handle.write(text)
        tmp.replace(path)
    except BaseException:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("confirm", "dev"), default="confirm")
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260403)
    parser.add_argument("--rounds", default=None,
                        help="Comma-separated round_id filter (dev mode only)")
    args = parser.parse_args(argv)
    if args.mode == "confirm" and args.rounds is not None:
        parser.error("--rounds is forbidden in confirm mode")
    if args.mode == "confirm" and args.n_resamples != 10_000:
        parser.error("--n-resamples must be 10000 in confirm mode")
    allow_rounds = [r.strip() for r in args.rounds.split(",") if r.strip()] if args.rounds else None
    if args.rounds is not None:
        require(bool(allow_rounds), "Empty --rounds filter")

    dataset = load_dataset(args.input_dir, mode=args.mode, allow_rounds=allow_rounds)
    report = build_report(dataset, n_resamples=args.n_resamples,
                          bootstrap_seed=args.bootstrap_seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write(out_dir / "summary.json", report)
    _write_text_atomic(out_dir / "tables.md", render_markdown(report))
    _write_text_atomic(out_dir / "tables.tex", render_latex(report))


if __name__ == "__main__":
    main()
