"""Metric catalog, paired strict loaders, and self-consistent extractors for Phase 4.3."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from marl_decision.utils.config import load_config
from scripts.analysis.phase43.plan import (
    HERE as PHASE43_DIR,
    ROOT as REPO_ROOT,
    build_plan,
    require,
)
from scripts.analysis.phase43.results import Result, read

VALID_MECHANISM_SCHEMAS = frozenset({
    "phase4_3_2_mechanism_stratification_v3",
    "phase4_3_2_mechanism_stratification_v2",
})

ARM_ORDER = (
    "B0_idm",
    "B2",
    "B3",
    "S0",
    "A1_none",
    "A2_legacy",
    "S0_shadow",
    "S0_on_legacy",
    "A2_legacy_on_m2",
    "B3_noshield",
)
M2_ARMS = frozenset({"S0", "A1_none", "S0_shadow", "A2_legacy_on_m2"})
STRATA_GROUPS = {
    "by_vis": ("0_3", "4_6", "ge_7"),
    "m2_win_all": (
        "0",
        "1",
        "ge_2_disjoint",
        "ge_2_finite_overlap",
        "ge_2_unknown_exit_only_overlap",
    ),
    "m2_win_in_horizon": (
        "0",
        "1",
        "ge_2_disjoint",
        "ge_2_finite_overlap",
        "ge_2_unknown_exit_only_overlap",
    ),
    "m2_pred_conflict_union": ("0", "1", "ge_2"),
}


@dataclass(frozen=True)
class MetricSpec:
    key: str
    group: str
    label: str
    unit: str
    kind: str  # "ratio" | "count_sum" | "round_only"
    source: str
    numerator_desc: str
    denominator_desc: str
    scale: float = 1.0
    no_ci_reason: str | None = None
    show_exposure: bool = False
    contrast_unit: str = ""

    def __post_init__(self):
        if not self.contrast_unit:
            object.__setattr__(self, "contrast_unit", "pp" if self.unit == "%" else self.unit)


@dataclass(frozen=True)
class ContrastSpec:
    key: str
    table: str
    label: str
    kind: str  # "diff" | "interaction_2x2"
    left: str
    right: str
    left2: str | None = None
    right2: str | None = None
    paired_checkpoint: bool = False
    note: str = ""


@dataclass(frozen=True)
class ExtractedMetric:
    kind: str
    scale: float
    num: np.ndarray | None = None
    den: np.ndarray | None = None
    round_value: float | None = None
    available: bool = True
    no_ci_reason: str | None = None


@dataclass(frozen=True)
class RoundData:
    round_id: str
    arm: str
    train_seed: int | None
    seeds: tuple[int, ...]
    spec: dict
    metrics: dict[str, ExtractedMetric]
    strata: dict[str, dict[str, dict[str, ExtractedMetric]]]


@dataclass(frozen=True)
class Dataset:
    mode: str
    input_dir: Path
    seeds: tuple[int, ...]
    rounds_by_arm: dict[str, tuple[RoundData, ...]]


def _build_metrics():
    specs = [
        # Group A: Common outcomes & drain diagnostics
        MetricSpec("main_cyclist_collision_ep_rate_pct", "A", "Main cyclist collision ep rate", "%", "ratio",
                   "official.episode_records", "1[main_cyclist_collisions > 0]", "episodes", 100.0,
                   show_exposure=True),
        MetricSpec("main_total_collision_ep_rate_pct", "A", "Main total collision ep rate", "%", "ratio",
                   "official.episode_records", "1[main_total_collisions > 0]", "episodes", 100.0,
                   show_exposure=True),
        MetricSpec("main_total_collisions_total", "A", "Main total collisions", "count", "count_sum",
                   "official.episode_records", "main_total_collisions", "episodes",
                   show_exposure=True),
        MetricSpec("main_cyclist_collisions_total", "A", "Main cyclist collisions", "count", "count_sum",
                   "official.episode_records", "main_cyclist_collisions", "episodes",
                   show_exposure=True),
        MetricSpec("main_non_cyclist_collisions_total", "A", "Main non-cyclist collisions", "count", "count_sum",
                   "official.episode_records", "main_total_collisions - main_cyclist_collisions", "episodes",
                   show_exposure=True),
        MetricSpec("av_passing_rate_pct", "A", "AV passing rate", "%", "ratio",
                   "official.episode_records", "av_passing_rate", "episodes", 100.0),
        MetricSpec("main_cyclist_passing_rate_pct", "A", "Main cyclist passing rate", "%", "ratio",
                   "official.episode_records", "main_cyclist_passing_rate", "episodes", 100.0),
        MetricSpec("cyclist_passing_rate_pct", "A", "Drain cyclist passing rate", "%", "ratio",
                   "official.episode_records", "cyclist_passing_rate", "episodes", 100.0),
        MetricSpec("av_mean_stop_time_s", "A", "AV mean stop time", "s", "ratio",
                   "official.episode_records", "av_mean_stop_time", "episodes", 1.0),
        MetricSpec("av_in_junction_stop_time_s", "A", "AV in-junction stop time", "s", "ratio",
                   "official.episode_records", "av_in_junction_stop_time", "episodes", 1.0),
        MetricSpec("av_timeout_rate_pct", "A", "AV timeout ep rate", "%", "ratio",
                   "official.episode_records", "1[av_timeout]", "episodes", 100.0,
                   show_exposure=True),
        MetricSpec("main_gridlock_rate_pct", "A", "Main gridlock ep rate", "%", "ratio",
                   "official.episode_records", "1[main_gridlock]", "episodes", 100.0,
                   show_exposure=True),
        MetricSpec("drain_only_collisions_total", "A", "Drain-only collisions", "count", "count_sum",
                   "official.episode_records", "drain_only_collisions", "episodes",
                   show_exposure=True),
        MetricSpec("drain_gridlock_rate_pct", "A", "Drain gridlock ep rate", "%", "ratio",
                   "official.episode_records", "1[drain_gridlock]", "episodes", 100.0,
                   show_exposure=True),
        MetricSpec("drain_handed_over_av_cyclist_total", "A", "Drain handed-over AV-cyclist collisions", "count",
                   "count_sum", "official.episode_records", "drain_handed_over_av_cyclist", "episodes",
                   show_exposure=True),
        MetricSpec("drain_handed_over_av_motor_total", "A", "Drain handed-over AV-motor collisions", "count",
                   "count_sum", "official.episode_records", "drain_handed_over_av_motor", "episodes",
                   show_exposure=True),
        # Group B: M1 priority coverage & sorting
        MetricSpec("m1_mean_visible_60m", "B", "Mean visible cyclists within 60 m", "cyclists", "ratio",
                   "mechanism.per_episode.state", "vis_count_sum", "decisions", 1.0),
        MetricSpec("m1_overflow_ge7_share_pct", "B", "Decision share with >=7 visible cyclists", "%", "ratio",
                   "mechanism.per_episode.state.by_vis.ge_7", "decisions", "overall.decisions", 100.0),
        MetricSpec("m1_order_diff_rate_pct", "B", "Slot order diff rate (rel vs nearest)", "%", "ratio",
                   "mechanism.per_episode.state", "order_diff", "decisions", 100.0),
        MetricSpec("m1_set_diff_rate_pct", "B", "Slot top-k set diff rate (rel vs nearest)", "%", "ratio",
                   "mechanism.per_episode.state", "set_diff", "decisions", 100.0),
    ]
    for mode_key, mode_tag in (("approaching", "app"), ("approaching_or_inside", "app_in")):
        for kind in ("all", "crossing", "merging"):
            specs.append(MetricSpec(
                f"m1_missed_{mode_tag}_{kind}_pct", "B",
                f"M1 actual missed rate (35m g/G {mode_key}, {kind})", "%", "ratio",
                f"mechanism.per_episode.exposure_35m_gG.actual.{mode_key}.{kind}",
                "missed_instances", "instances", 100.0, show_exposure=True,
            ))
            specs.append(MetricSpec(
                f"m1_cf_nearest_missed_{mode_tag}_{kind}_pct", "B",
                f"M1 CF nearest missed rate (35m g/G {mode_key}, {kind})", "%", "ratio",
                f"mechanism.per_episode.exposure_35m_gG.counterfactual_nearest.{mode_key}.{kind}",
                "missed_instances", "instances", 100.0, show_exposure=True,
            ))
            specs.append(MetricSpec(
                f"m1_cf_rel_missed_{mode_tag}_{kind}_pct", "B",
                f"M1 CF relevance missed rate (35m g/G {mode_key}, {kind})", "%", "ratio",
                f"mechanism.per_episode.exposure_35m_gG.counterfactual_relevance.{mode_key}.{kind}",
                "missed_instances", "instances", 100.0, show_exposure=True,
            ))
            specs.append(MetricSpec(
                f"m1_cf_delta_{mode_tag}_{kind}_pp", "B",
                f"M1 CF delta (rel - nearest, 35m g/G {mode_key}, {kind})", "pp", "ratio",
                f"mechanism.per_episode.exposure_35m_gG.counterfactual_{{relevance,nearest}}.{mode_key}.{kind}",
                "missed_rel - missed_near", "instances", 100.0, show_exposure=True,
            ))
    # Group C: PET, TTC, smoothness, DRAC
    for kind in ("all", "crossing", "merging"):
        specs.append(MetricSpec(
            f"pet_combined_risk_{kind}_pct", "C",
            f"Event PET<1.5s or overlap risk ({kind})", "%", "ratio",
            f"mechanism.per_episode.observed_pet_main.{kind}",
            "short_non_overlap + overlap", "valid_encounters", 100.0, show_exposure=True,
        ))
    specs.extend([
        MetricSpec("pet_overlap_rate_all_pct", "C", "Event PET overlap rate (all)", "%", "ratio",
                   "mechanism.per_episode.observed_pet_main.all", "overlap", "valid_encounters", 100.0,
                   show_exposure=True),
        MetricSpec("pet_short_non_overlap_rate_all_pct", "C", "Event short PET<1.5s rate (all)", "%", "ratio",
                   "mechanism.per_episode.observed_pet_main.all",
                   "short_non_overlap", "valid_encounters", 100.0, show_exposure=True),
        MetricSpec("pet_valid_encounters_total", "C", "Valid PET encounters (all)", "count", "count_sum",
                   "mechanism.per_episode.observed_pet_main.all", "valid_encounters", "episodes"),
        MetricSpec("pet_overlap_total", "C", "Overlap encounters (all)", "count", "count_sum",
                   "mechanism.per_episode.observed_pet_main.all", "overlap", "episodes"),
        MetricSpec("pet_short_non_overlap_total", "C", "Short non-overlap PET<1.5s (all)", "count", "count_sum",
                   "mechanism.per_episode.observed_pet_main.all", "short_non_overlap", "episodes"),
        MetricSpec("pet_expired_gap_total", "C", "Expired-gap PET encounters (>15s)", "count", "count_sum",
                   "mechanism.per_episode.observed_pet_main.all", "expired_gap", "episodes"),
    ])
    for kind in ("all", "crossing", "merging"):
        specs.append(MetricSpec(
            f"pet_min_s_{kind}", "C", f"Min observed PET ({kind})", "s", "round_only",
            f"mechanism.observed_pet_main.{kind}.min_pet_s", "-", "-", 1.0,
            "order_statistic_extremum_not_bootstrapped",
        ))
    for unit_key, unit_short, unit_desc in (
        ("physical_substep", "substep", "Physical 0.1s substeps"),
        ("pair_instance", "pair", "AV-cyclist pair instances"),
    ):
        for thr in ("2s", "3s"):
            specs.append(MetricSpec(
                f"ttc_{unit_short}_lt{thr}_pct", "C",
                f"AV-cyclist TTC<{thr} ({unit_short})", "%", "ratio",
                f"episode_stats.ttc_av_cyclist_main.{unit_key}", f"count_lt_{thr}", unit_desc, 100.0,
            ))
    for scope, scope_tag in (
        ("global", "global"),
        ("potential_interaction_35m", "35m"),
        ("interaction", "interaction"),
    ):
        specs.append(MetricSpec(
            f"jerk_mean_{scope}_mps3", "C", f"Mean |Jerk| ({scope_tag})", "m/s^3", "ratio",
            f"episode_stats.smoothness_main.by_scope.{scope}",
            "sample_count * abs_jerk_mean", "sample_count", 1.0,
        ))
        specs.append(MetricSpec(
            f"jerk_p99_{scope}_mps3", "C", f"Pooled P99 |Jerk| ({scope_tag})", "m/s^3", "round_only",
            f"summary.smoothness_main.{scope}.pooled.abs_jerk_p99", "-", "-", 1.0,
            "pooled_quantile_without_substep_samples",
        ))
    specs.append(MetricSpec(
        "av_cyclist_max_drac_mps2", "C", "AV-cyclist peak DRAC (ep mean)", "m/s^2", "ratio",
        "official.episode_records", "av_cyclist_max_drac", "episodes", 1.0,
    ))
    # Group D: Actuator & signal compliance
    specs.extend([
        MetricSpec("act_cmd_infeasible_rate_pct", "D", "Kinematically infeasible command rate", "%", "ratio",
                   "phase1_events.actuator_compliance.main",
                   "command_kinematically_infeasible_count", "evaluated_commands", 100.0,
                   show_exposure=True),
        MetricSpec("act_speed_exceeds_cmd_rate_pct", "D", "Actual speed exceeds cmd (>0.01 m/s) rate", "%", "ratio",
                   "phase1_events.actuator_compliance.main",
                   "actual_speed_exceeds_command_count", "actual_speed_tracked_commands", 100.0,
                   show_exposure=True),
        MetricSpec("act_max_over_cmd_mps", "D", "Max actual speed over command", "m/s", "round_only",
                   "summary.actuator_compliance.main.max_actual_over_cmd_mps", "-", "-", 1.0,
                   "order_statistic_extremum_not_bootstrapped"),
        MetricSpec("act_red_cap_exceeds_rate_pct", "D", "Actual speed exceeds red-light cap rate", "%", "ratio",
                   "phase1_events.actuator_compliance.main",
                   "actual_speed_exceeds_red_light_cap_count", "red_light_cap_active_commands", 100.0,
                   show_exposure=True),
        MetricSpec("act_max_over_red_cap_mps", "D", "Max actual speed over red-light cap", "m/s", "round_only",
                   "summary.actuator_compliance.main.max_actual_over_red_light_cap_mps", "-", "-", 1.0,
                   "order_statistic_extremum_not_bootstrapped"),
        MetricSpec("tls_red_crossing_rate_pct", "D", "Main red-light crossing rate", "%", "ratio",
                   "phase1_events.tls_stop_line_crossings.main", "red_light_crossings", "opportunities", 100.0,
                   show_exposure=True),
        MetricSpec("tls_red_crossings_total", "D", "Main red-light crossings", "count", "count_sum",
                   "phase1_events.tls_stop_line_crossings.main", "red_light_crossings", "episodes",
                   show_exposure=True),
        MetricSpec("tls_red_strict_total", "D", "Red crossings (strict_red)", "count", "count_sum",
                   "tls_stop_line_crossings.main.red_light_crossings_by_substep_class", "strict_red", "episodes",
                   show_exposure=True),
        MetricSpec("tls_red_yellow_boundary_total", "D", "Red crossings (yellow_to_red_boundary)", "count", "count_sum",
                   "tls_stop_line_crossings.main.red_light_crossings_by_substep_class",
                   "yellow_to_red_boundary", "episodes", show_exposure=True),
        MetricSpec("tls_red_other_transition_total", "D", "Red crossings (other_to_red_transition)", "count", "count_sum",
                   "tls_stop_line_crossings.main.red_light_crossings_by_substep_class",
                   "other_to_red_transition", "episodes", show_exposure=True),
        MetricSpec("tls_red_unknown_prev_total", "D", "Red crossings (unknown_prev_signal)", "count", "count_sum",
                   "tls_stop_line_crossings.main.red_light_crossings_by_substep_class",
                   "unknown_prev_signal", "episodes", show_exposure=True),
        MetricSpec("m2_hard_infeasible_rate_pct", "D", "M2 actuator hard-limit residual rate", "%", "ratio",
                   "official.episode_records.m2.actuator", "infeasible", "commands", 100.0,
                   show_exposure=True),
        MetricSpec("m2_hard_infeasible_signal_total", "D", "M2 signal hard-limit residuals", "count", "count_sum",
                   "official.episode_records.m2.actuator", "infeasible_signal", "episodes",
                   show_exposure=True),
        MetricSpec("m2_hard_infeasible_motor_total", "D", "M2 motor hard-limit residuals", "count", "count_sum",
                   "official.episode_records.m2.actuator", "infeasible_motor", "episodes",
                   show_exposure=True),
        MetricSpec("m2_hard_infeasible_lane_total", "D", "M2 lane hard-limit residuals", "count", "count_sum",
                   "official.episode_records.m2.actuator", "infeasible_lane", "episodes",
                   show_exposure=True),
    ])
    # Group E: M3 internalization & shield diagnostics
    specs.extend([
        MetricSpec("m3_D_global_pct", "E", "D_adm global unsafe prob mass", "%", "ratio",
                   "mechanism.per_episode.state.overall", "D_sum", "nonempty", 100.0),
        MetricSpec("m3_A_global_pct", "E", "A_adm global autonomous safe rate", "%", "ratio",
                   "mechanism.per_episode.state.overall", "A_sum", "nonempty", 100.0),
        MetricSpec("m3_D_constrained_pct", "E", "D_adm on constrained steps", "%", "ratio",
                   "mechanism.per_episode.state.overall", "D_constrained_sum", "constrained", 100.0),
        MetricSpec("m3_A_constrained_pct", "E", "A_adm on constrained steps", "%", "ratio",
                   "mechanism.per_episode.state.overall", "A_constrained_sum", "constrained", 100.0),
        MetricSpec("m3_constrained_share_pct", "E", "Shield-constrained share of nonempty", "%", "ratio",
                   "mechanism.per_episode.state.overall", "constrained", "nonempty", 100.0),
        MetricSpec("m3_admissible_empty_rate_pct", "E", "Admissible-set empty rate (diag)", "%", "ratio",
                   "mechanism.per_episode.state.overall", "empty", "diag_avail_decisions", 100.0,
                   show_exposure=True),
        MetricSpec("shield_executed_emergency_rate_pct", "E", "Executed emergency fallback rate", "%", "ratio",
                   "mechanism.per_episode.state.overall", "empty", "diag_avail_decisions", 100.0,
                   show_exposure=True),
        MetricSpec("shield_safety_blocked_rate_pct", "E", "Executed safety-blocked rate", "%", "ratio",
                   "mechanism.per_episode.state.overall", "safety_blocked", "diag_avail_decisions", 100.0),
        MetricSpec("shield_det_changed_rate_pct", "E", "Executed action-changed rate", "%", "ratio",
                   "mechanism.per_episode.state.overall", "det_changed", "diag_avail_decisions", 100.0),
        MetricSpec("m3_rho_diff_pct", "E", "M3 target divergence rate rho_diff", "%", "ratio",
                   "mechanism.per_episode.state.overall", "m3_diverged", "nonempty", 100.0),
        MetricSpec("m3_M_R_pct", "E", "Recovery excluded prob mass M_R", "%", "ratio",
                   "mechanism.per_episode.state.overall", "rec_excl_mass_sum", "nonempty", 100.0),
        MetricSpec("m3_M_R_on_divergent_pct", "E", "Recovery excluded prob mass (divergent)", "%", "ratio",
                   "mechanism.per_episode.state.overall", "rec_excl_mass_sum", "m3_diverged", 100.0),
        MetricSpec("m2_beh_narrower_than_hard_pct", "E", "M2 behavioral narrower than hard rate", "%", "ratio",
                   "mechanism.per_episode.state.overall", "beh_narrower_than_hard", "nonempty", 100.0),
    ])
    return tuple(specs)


METRICS = _build_metrics()
METRICS_BY_KEY = {spec.key: spec for spec in METRICS}

CONTRASTS = (
    ContrastSpec("C1_M1", "Table2", "M1 effect | M2 (S0 - A1_none)", "diff", "S0", "A1_none",
                 note="Conditional effect of M1 priority representation under M2"),
    ContrastSpec("C2_end_to_end", "Table2", "M2 vs Legacy end-to-end (S0 - A2_legacy)", "diff",
                 "S0", "A2_legacy", note="MM - LL"),
    ContrastSpec("C2_switch_on_M2_trained", "Table3", "Switch M2 vs Legacy on M2-trained (MM - ML)", "diff",
                 "S0", "S0_on_legacy", paired_checkpoint=True,
                 note="Fixed M2-trained weights evaluated under M2 vs Legacy"),
    ContrastSpec("C2_switch_on_Legacy_trained", "Table3", "Switch M2 vs Legacy on Legacy-trained (LM - LL)",
                 "diff", "A2_legacy_on_m2", "A2_legacy", paired_checkpoint=True,
                 note="Fixed Legacy-trained weights evaluated under M2 vs Legacy"),
    ContrastSpec("C2_interaction", "Table3", "2x2 interaction ((MM - ML) - (LM - LL))",
                 "interaction_2x2", "S0", "S0_on_legacy", "A2_legacy_on_m2", "A2_legacy",
                 note="Training-system adaptation difference in online M2 switching effect"),
    ContrastSpec("C3_H3a_S0_removal", "Table3", "H3a S0 shield removal (S0_shadow - S0)", "diff",
                 "S0_shadow", "S0", paired_checkpoint=True,
                 note="Unshielded shadow minus enforced M2 on identical S0 weights"),
    ContrastSpec("C3_H3b_B3_removal", "Table3", "H3b B3 shield removal (B3_noshield - B3)", "diff",
                 "B3_noshield", "B3", paired_checkpoint=True,
                 note="Unshielded minus enforced Legacy on identical B3 weights"),
    ContrastSpec("T1_S0_vs_B3", "Table1", "S0 - B3", "diff", "S0", "B3",
                 note="Full system comparison against EGRU+Legacy baseline"),
    ContrastSpec("T1_S0_vs_B2", "Table1", "S0 - B2", "diff", "S0", "B2",
                 note="Full system comparison against unshielded MAPPO baseline"),
    ContrastSpec("T1_S0_vs_B0", "Table1", "S0 - B0_idm", "diff", "S0", "B0_idm",
                 note="Full system comparison against rule-based IDM"),
)
CONTRASTS_BY_KEY = {spec.key: spec for spec in CONTRASTS}

UNRECOVERABLE_METRICS = (
    dict(key="pooled_abs_jerk_quantiles_ci",
         category="omitted_ci_by_design",
         reason="pooled_quantile_without_substep_samples",
         disclosure="Pooled abs_jerk_p95/p99 lack raw 0.1s substep arrays; round point estimates and cross-seed std are reported without scenario Bootstrap CI."),
    dict(key="order_statistic_extrema_ci",
         category="omitted_ci_by_design",
         reason="order_statistic_extremum_not_bootstrapped",
         disclosure="Extrema (min_pet_s, max_actual_over_cmd_mps, max_actual_over_red_cap_mps) are reported per round and across seeds without scenario Bootstrap CI."),
    dict(key="actuator_below_cmd_shortfalls",
         category="not_recorded_in_source",
         reason="not_recorded_in_official_json",
         disclosure="Below-command speed shortfall counts (< -0.01/-0.10/-0.50 m/s) and max shortfall are omitted in standard official.json."),
    dict(key="hard_cap_onset_continuation_stratification",
         category="not_recorded_in_source",
         reason="not_recorded_in_official_json",
         disclosure="Substep-level hard-cap residual onset vs continuation by vehicle and constraint source requires step logs (only aggregate m2.actuator counts exist on M2 rounds)."),
    dict(key="emergency_fallback_cross_tabulation",
         category="not_recorded_in_source",
         reason="not_recorded_in_official_json",
         disclosure="Emergency fallback cross-tabulation (reason x branch x inside_zone) requires step traces."),
    dict(key="behavior_constraint_excluded_prob_mass",
         category="not_recorded_in_source",
         reason="not_recorded_in_official_or_mechanism_json",
         disclosure="Probability mass excluded by F_hard \\ F_adm is not logged (only narrowing frequency m2_beh_narrower_than_hard_pct is recorded)."),
    dict(key="main_av_av_vs_other_pair_collision_split",
         category="not_recorded_in_source",
         reason="collision_pair_counts_pools_main_and_drain",
         disclosure="collision_pair_counts merges main and drain without phase tags; main non-cyclist collisions are reported strictly as main_total_collisions - main_cyclist_collisions."),
)


def parse_round_identity(round_id, round_spec=None):
    if round_spec is not None:
        require(isinstance(round_spec, dict), f"{round_id}: round_spec must be a dict")
    if round_id == "B0_idm":
        if round_spec is not None:
            require(round_spec.get("train_seed") is None, f"Round seed mismatch for {round_id}")
        return "B0_idm", None
    for arm in ARM_ORDER:
        prefix = f"{arm}_s"
        if round_id.startswith(prefix):
            suffix = round_id[len(prefix):]
            if suffix.isdigit():
                seed = int(suffix)
                if round_spec is not None and round_spec.get("train_seed") is not None:
                    ts = round_spec["train_seed"]
                    require(not isinstance(ts, bool) and int(ts) == seed,
                            f"Round seed mismatch for {round_id}")
                return arm, seed
    raise ValueError(f"Unrecognized Phase 4.3 round_id: {round_id}")


def _ratio(scale, num_vals, den_vals):
    return ExtractedMetric(
        kind="ratio", scale=float(scale),
        num=np.asarray(num_vals, dtype=np.float64),
        den=np.asarray(den_vals, dtype=np.float64),
    )


def _count(num_vals):
    return ExtractedMetric(kind="count_sum", scale=1.0, num=np.asarray(num_vals, dtype=np.float64))


def _unavail(spec_kind, scale=1.0, reason="unavailable"):
    return ExtractedMetric(kind=spec_kind, scale=scale, available=False, no_ci_reason=reason)


def _round_val(val, reason):
    if val is None:
        return ExtractedMetric(kind="round_only", scale=1.0, available=False, no_ci_reason=reason)
    return ExtractedMetric(kind="round_only", scale=1.0, round_value=float(val), no_ci_reason=reason)


def _check_close(actual, ref, label):
    if actual is None and ref is None:
        return
    require(actual is not None and ref is not None, f"Self-check null mismatch on {label}")
    require(math.isclose(float(actual), float(ref), rel_tol=1e-8, abs_tol=1e-8),
            f"Self-check value mismatch on {label}: {actual} vs {ref}")


def _extract_strata(ep_states, is_m2, diag_avail):
    strata = {}
    for group, buckets in STRATA_GROUPS.items():
        group_out = {}
        is_m2_group = group != "by_vis"
        for bucket in buckets:
            if is_m2_group and not is_m2:
                group_out[bucket] = {
                    "decisions": _unavail("count_sum"),
                    "share_of_active_pct": _unavail("ratio", 100.0),
                    "constrained_share_pct": _unavail("ratio", 100.0),
                    "D_global_pct": _unavail("ratio", 100.0),
                    "A_global_pct": _unavail("ratio", 100.0),
                    "D_constrained_pct": _unavail("ratio", 100.0),
                    "A_constrained_pct": _unavail("ratio", 100.0),
                }
                continue
            ov_dec = [st["overall"]["decisions"] for st in ep_states]
            b_rows = [st[group][bucket] for st in ep_states]
            b_dec = [b["decisions"] for b in b_rows]
            out = {
                "decisions": _count(b_dec),
                "share_of_active_pct": _ratio(100.0, b_dec, ov_dec),
            }
            if not diag_avail:
                for k in ("constrained_share_pct", "D_global_pct", "A_global_pct",
                          "D_constrained_pct", "A_constrained_pct"):
                    out[k] = _unavail("ratio", 100.0)
            else:
                b_ne = [b["nonempty"] for b in b_rows]
                b_con = [b["constrained"] for b in b_rows]
                out["constrained_share_pct"] = _ratio(100.0, b_con, b_ne)
                out["D_global_pct"] = _ratio(100.0, [b["D_sum"] for b in b_rows], b_ne)
                out["A_global_pct"] = _ratio(100.0, [b["A_sum"] for b in b_rows], b_ne)
                out["D_constrained_pct"] = _ratio(100.0, [b["D_constrained_sum"] for b in b_rows], b_con)
                out["A_constrained_pct"] = _ratio(100.0, [b["A_constrained_sum"] for b in b_rows], b_con)
            group_out[bucket] = out
        strata[group] = group_out
    return strata


def extract_round(round_id, arm, train_seed, official, mechanism):
    require(mechanism.get("schema") in VALID_MECHANISM_SCHEMAS,
            f"{round_id}: unsupported mechanism schema {mechanism.get('schema')!r}")
    records = official["episode_records"]
    mech_eps = mechanism["per_episode"]
    require(len(records) > 0, f"{round_id}: empty episode_records")
    seeds = tuple(int(r["seed"]) for r in records)
    require(len(set(seeds)) == len(seeds), f"{round_id}: duplicate scenario seeds")
    require(tuple(int(ep["seed"]) for ep in mech_eps) == seeds, f"{round_id}: mismatched seeds")
    ones = [1.0] * len(records)
    summary = official["summary"]
    p1_sum = summary["phase1_events"]
    ep_states = [ep["state"] for ep in mech_eps]
    ep_ov = [st["overall"] for st in ep_states]
    raw_spec = mechanism.get("round_spec")
    spec = raw_spec if isinstance(raw_spec, dict) else {}
    is_m2 = arm in M2_ARMS or spec.get("m2_mode") is not None
    has_cf = all(
        ep["exposure_35m_gG"].get("counterfactual_nearest") is not None
        and ep["exposure_35m_gG"].get("counterfactual_relevance") is not None
        for ep in mech_eps
    )
    diag_avail = any(bool(r.get("safety_diag_available", False)) for r in records)
    if diag_avail:
        require(all(bool(r.get("safety_diag_available", False)) for r in records),
                f"{round_id}: mixed safety_diag_available across episodes")

    m = {}
    # Group A
    m["main_cyclist_collision_ep_rate_pct"] = _ratio(
        100.0, [1.0 if r["main_cyclist_collisions"] > 0 else 0.0 for r in records], ones)
    m["main_total_collision_ep_rate_pct"] = _ratio(
        100.0, [1.0 if r["main_total_collisions"] > 0 else 0.0 for r in records], ones)
    m["main_total_collisions_total"] = _count([r["main_total_collisions"] for r in records])
    m["main_cyclist_collisions_total"] = _count([r["main_cyclist_collisions"] for r in records])
    m["main_non_cyclist_collisions_total"] = _count(
        [r["main_total_collisions"] - r["main_cyclist_collisions"] for r in records])
    m["av_passing_rate_pct"] = _ratio(100.0, [r["av_passing_rate"] for r in records], ones)
    m["main_cyclist_passing_rate_pct"] = _ratio(
        100.0, [r["main_cyclist_passing_rate"] for r in records], ones)
    m["cyclist_passing_rate_pct"] = _ratio(100.0, [r["cyclist_passing_rate"] for r in records], ones)
    m["av_mean_stop_time_s"] = _ratio(1.0, [r["av_mean_stop_time"] for r in records], ones)
    m["av_in_junction_stop_time_s"] = _ratio(1.0, [r["av_in_junction_stop_time"] for r in records], ones)
    m["av_timeout_rate_pct"] = _ratio(100.0, [1.0 if r["av_timeout"] else 0.0 for r in records], ones)
    m["main_gridlock_rate_pct"] = _ratio(
        100.0, [1.0 if r["main_gridlock"] else 0.0 for r in records], ones)
    m["drain_only_collisions_total"] = _count([r["drain_only_collisions"] for r in records])
    m["drain_gridlock_rate_pct"] = _ratio(
        100.0, [1.0 if r["drain_gridlock"] else 0.0 for r in records], ones)
    m["drain_handed_over_av_cyclist_total"] = _count(
        [r["drain_handed_over_av_cyclist"] for r in records])
    m["drain_handed_over_av_motor_total"] = _count(
        [r["drain_handed_over_av_motor"] for r in records])

    # Group B
    ov_dec = [ov["decisions"] for ov in ep_ov]
    m["m1_mean_visible_60m"] = _ratio(1.0, [st["vis_count_sum"] for st in ep_states], ov_dec)
    m["m1_overflow_ge7_share_pct"] = _ratio(
        100.0, [st["by_vis"]["ge_7"]["decisions"] for st in ep_states], ov_dec)
    if has_cf:
        m["m1_order_diff_rate_pct"] = _ratio(100.0, [ov["order_diff"] for ov in ep_ov], ov_dec)
        m["m1_set_diff_rate_pct"] = _ratio(100.0, [ov["set_diff"] for ov in ep_ov], ov_dec)
    else:
        m["m1_order_diff_rate_pct"] = _unavail("ratio", 100.0)
        m["m1_set_diff_rate_pct"] = _unavail("ratio", 100.0)
    for mode_key, mode_tag in (("approaching", "app"), ("approaching_or_inside", "app_in")):
        for kind in ("all", "crossing", "merging"):
            act_blocks = [ep["exposure_35m_gG"]["actual"][mode_key][kind] for ep in mech_eps]
            m[f"m1_missed_{mode_tag}_{kind}_pct"] = _ratio(
                100.0, [b["missed_instances"] for b in act_blocks], [b["instances"] for b in act_blocks]
            )
            near_key = f"m1_cf_nearest_missed_{mode_tag}_{kind}_pct"
            rel_key = f"m1_cf_rel_missed_{mode_tag}_{kind}_pct"
            delta_key = f"m1_cf_delta_{mode_tag}_{kind}_pp"
            if not has_cf:
                m[near_key] = _unavail("ratio", 100.0)
                m[rel_key] = _unavail("ratio", 100.0)
                m[delta_key] = _unavail("ratio", 100.0)
            else:
                near_blocks = [ep["exposure_35m_gG"]["counterfactual_nearest"][mode_key][kind] for ep in mech_eps]
                rel_blocks = [ep["exposure_35m_gG"]["counterfactual_relevance"][mode_key][kind] for ep in mech_eps]
                inst_near = [int(b["instances"]) for b in near_blocks]
                inst_rel = [int(b["instances"]) for b in rel_blocks]
                for ep, n_i, r_i in zip(mech_eps, inst_near, inst_rel):
                    require(
                        r_i == n_i,
                        f"{round_id} ep {ep['seed']}: counterfactual instances mismatch "
                        f"({mode_key}.{kind}): rel={r_i} vs nearest={n_i}",
                    )
                missed_near = [int(b["missed_instances"]) for b in near_blocks]
                missed_rel = [int(b["missed_instances"]) for b in rel_blocks]
                m[near_key] = _ratio(100.0, missed_near, inst_near)
                m[rel_key] = _ratio(100.0, missed_rel, inst_rel)
                m[delta_key] = _ratio(
                    100.0,
                    [r_m - n_m for n_m, r_m in zip(missed_near, missed_rel)],
                    inst_rel,
                )

    # Group C
    for kind in ("all", "crossing", "merging"):
        pet_rows = [ep["observed_pet_main"][kind] for ep in mech_eps]
        m[f"pet_combined_risk_{kind}_pct"] = _ratio(
            100.0, [p["short_non_overlap"] + p["overlap"] for p in pet_rows],
            [p["valid_encounters"] for p in pet_rows])
        m[f"pet_min_s_{kind}"] = _round_val(
            mechanism["observed_pet_main"][kind]["min_pet_s"], "order_statistic_extremum_not_bootstrapped")
    pet_all = [ep["observed_pet_main"]["all"] for ep in mech_eps]
    pet_den = [p["valid_encounters"] for p in pet_all]
    m["pet_overlap_rate_all_pct"] = _ratio(100.0, [p["overlap"] for p in pet_all], pet_den)
    m["pet_short_non_overlap_rate_all_pct"] = _ratio(
        100.0, [p["short_non_overlap"] for p in pet_all], pet_den)
    m["pet_valid_encounters_total"] = _count(pet_den)
    m["pet_overlap_total"] = _count([p["overlap"] for p in pet_all])
    m["pet_short_non_overlap_total"] = _count([p["short_non_overlap"] for p in pet_all])
    m["pet_expired_gap_total"] = _count([p["expired_gap"] for p in pet_all])

    ep_stats = [r["phase1_events"]["events"]["episode_stats"] for r in records]
    for unit_key, unit_short in (("physical_substep", "substep"), ("pair_instance", "pair")):
        ttc_rows = [es["ttc_av_cyclist_main"][unit_key] for es in ep_stats]
        for thr in ("2s", "3s"):
            m[f"ttc_{unit_short}_lt{thr}_pct"] = _ratio(
                100.0, [t[f"count_lt_{thr}"] for t in ttc_rows], [t["denominator"] for t in ttc_rows])
    smooth_sum = p1_sum["events"]["external_selection_summary"]["smoothness_main"]
    for scope in ("global", "potential_interaction_35m", "interaction"):
        sc_rows = [es["smoothness_main"]["by_scope"][scope] for es in ep_stats]
        num = [b["sample_count"] * float(b["abs_jerk_mean"]) if b["sample_count"] > 0 else 0.0
               for b in sc_rows]
        den = [b["sample_count"] for b in sc_rows]
        m[f"jerk_mean_{scope}_mps3"] = _ratio(1.0, num, den)
        m[f"jerk_p99_{scope}_mps3"] = _round_val(
            smooth_sum[scope]["pooled"]["abs_jerk_p99"], "pooled_quantile_without_substep_samples")
    m["av_cyclist_max_drac_mps2"] = _ratio(1.0, [r["av_cyclist_max_drac"] for r in records], ones)

    # Group D
    act_rows = [r["phase1_events"]["actuator_compliance"]["main"] for r in records]
    act_sum = p1_sum["actuator_compliance"]["main"]
    tracked = sum(int(a["actual_speed_tracked_commands"]) for a in act_rows)
    red_cap = sum(int(a["red_light_cap_active_commands"]) for a in act_rows)
    m["act_cmd_infeasible_rate_pct"] = _ratio(
        100.0, [a["command_kinematically_infeasible_count"] for a in act_rows],
        [a["evaluated_commands"] for a in act_rows])
    m["act_speed_exceeds_cmd_rate_pct"] = _ratio(
        100.0, [a["actual_speed_exceeds_command_count"] for a in act_rows],
        [a["actual_speed_tracked_commands"] for a in act_rows])
    m["act_max_over_cmd_mps"] = (
        _round_val(act_sum["max_actual_over_cmd_mps"], "order_statistic_extremum_not_bootstrapped")
        if tracked > 0 else _unavail("round_only", 1.0, "no_tracked_commands")
    )
    m["act_red_cap_exceeds_rate_pct"] = _ratio(
        100.0, [a["actual_speed_exceeds_red_light_cap_count"] for a in act_rows],
        [a["red_light_cap_active_commands"] for a in act_rows])
    m["act_max_over_red_cap_mps"] = (
        _round_val(act_sum["max_actual_over_red_light_cap_mps"], "order_statistic_extremum_not_bootstrapped")
        if red_cap > 0 else _unavail("round_only", 1.0, "no_red_cap_commands")
    )

    tls_rows = [r["phase1_events"]["tls_stop_line_crossings"]["main"] for r in records]
    m["tls_red_crossing_rate_pct"] = _ratio(
        100.0, [t["red_light_crossings"] for t in tls_rows], [t["opportunities"] for t in tls_rows])
    m["tls_red_crossings_total"] = _count([t["red_light_crossings"] for t in tls_rows])
    for cls_key, metric_key in (
        ("strict_red", "tls_red_strict_total"),
        ("yellow_to_red_boundary", "tls_red_yellow_boundary_total"),
        ("other_to_red_transition", "tls_red_other_transition_total"),
        ("unknown_prev_signal", "tls_red_unknown_prev_total"),
    ):
        m[metric_key] = _count(
            [t["red_light_crossings_by_substep_class"][cls_key] for t in tls_rows])

    if is_m2 and all("m2" in r for r in records):
        m2_act = [r["m2"]["actuator"] for r in records]
        m["m2_hard_infeasible_rate_pct"] = _ratio(
            100.0, [a["infeasible"] for a in m2_act], [a["commands"] for a in m2_act])
        for sub_k in ("signal", "motor", "lane"):
            m[f"m2_hard_infeasible_{sub_k}_total"] = _count([a[f"infeasible_{sub_k}"] for a in m2_act])
    else:
        m["m2_hard_infeasible_rate_pct"] = _unavail("ratio", 100.0)
        for sub_k in ("signal", "motor", "lane"):
            m[f"m2_hard_infeasible_{sub_k}_total"] = _unavail("count_sum")

    # Group E
    if not diag_avail:
        for k, sp in METRICS_BY_KEY.items():
            if sp.group == "E":
                m[k] = _unavail(sp.kind, sp.scale)
    else:
        ne = [ov["nonempty"] for ov in ep_ov]
        con = [ov["constrained"] for ov in ep_ov]
        diag = [ov["diag_avail_decisions"] for ov in ep_ov]
        div = [ov["m3_diverged"] for ov in ep_ov]
        m["m3_D_global_pct"] = _ratio(100.0, [ov["D_sum"] for ov in ep_ov], ne)
        m["m3_A_global_pct"] = _ratio(100.0, [ov["A_sum"] for ov in ep_ov], ne)
        m["m3_D_constrained_pct"] = _ratio(100.0, [ov["D_constrained_sum"] for ov in ep_ov], con)
        m["m3_A_constrained_pct"] = _ratio(100.0, [ov["A_constrained_sum"] for ov in ep_ov], con)
        m["m3_constrained_share_pct"] = _ratio(100.0, con, ne)
        m["m3_admissible_empty_rate_pct"] = _ratio(100.0, [ov["empty"] for ov in ep_ov], diag)
        is_enforcing = (
            arm != "S0_shadow"
            and spec.get("eval_tag") != "shadow"
            and spec.get("m2_mode") != "shadow"
        )
        m["shield_executed_emergency_rate_pct"] = (
            _ratio(100.0, [ov["empty"] for ov in ep_ov], diag)
            if is_enforcing else _unavail("ratio", 100.0, "shadow_no_executed_emergency")
        )
        m["shield_safety_blocked_rate_pct"] = _ratio(100.0, [ov["safety_blocked"] for ov in ep_ov], diag)
        m["shield_det_changed_rate_pct"] = _ratio(100.0, [ov["det_changed"] for ov in ep_ov], diag)
        m["m3_rho_diff_pct"] = _ratio(100.0, div, ne)
        m["m3_M_R_pct"] = _ratio(100.0, [ov["rec_excl_mass_sum"] for ov in ep_ov], ne)
        div_mass = [
            float(r["m3_target_divergence_count"]) * float(r["recovery_excluded_prob_mass_on_divergent"])
            if int(r["m3_target_divergence_count"]) > 0 else 0.0
            for r in records
        ]
        m["m3_M_R_on_divergent_pct"] = _ratio(100.0, div_mass, div)
        m["m2_beh_narrower_than_hard_pct"] = (
            _ratio(100.0, [ov["beh_narrower_than_hard"] for ov in ep_ov], ne)
            if is_m2 else _unavail("ratio", 100.0)
        )

    strata = _extract_strata(ep_states, is_m2, diag_avail)
    _verify_round_self_consistency(round_id, official, mechanism, m, diag_avail)
    return RoundData(
        round_id=round_id, arm=arm, train_seed=train_seed, seeds=seeds,
        spec=spec, metrics=m, strata=strata,
    )


def _metric_point(em):
    if em.kind == "count_sum":
        return float(em.num.sum())
    s_den = float(em.den.sum())
    return None if s_den <= 0.0 else float(em.scale * float(em.num.sum()) / s_den)


def _verify_round_self_consistency(round_id, official, mechanism, m, diag_avail):
    s = official["summary"]
    p1 = s["phase1_events"]
    _check_close(_metric_point(m["main_total_collisions_total"]), s["main_total_collisions_total"],
                 f"{round_id}:main_total_collisions_total")
    _check_close(_metric_point(m["main_cyclist_collisions_total"]), s["main_cyclist_collisions_total"],
                 f"{round_id}:main_cyclist_collisions_total")
    _check_close(_metric_point(m["drain_only_collisions_total"]), s["drain_only_collisions_total"],
                 f"{round_id}:drain_only_collisions_total")
    for k in ("av_passing_rate_pct", "main_cyclist_passing_rate_pct", "cyclist_passing_rate_pct",
              "av_mean_stop_time_s", "av_in_junction_stop_time_s", "av_cyclist_max_drac_mps2"):
        _check_close(_metric_point(m[k]), s[k]["mean"], f"{round_id}:{k}")
    smooth = p1["events"]["external_selection_summary"]["smoothness_main"]
    for scope in ("global", "potential_interaction_35m", "interaction"):
        _check_close(_metric_point(m[f"jerk_mean_{scope}_mps3"]),
                     smooth[scope]["pooled"]["abs_jerk_mean"], f"{round_id}:jerk_mean_{scope}")
    _check_close(_metric_point(m["pet_combined_risk_all_pct"]),
                 mechanism["observed_pet_main"]["all"]["combined_risk_pct"], f"{round_id}:pet_all")
    _check_close(_metric_point(m["m1_missed_app_all_pct"]),
                 mechanism["m1_visibility"]["exposure_35m_gG"]["actual"]["approaching"]["all"]["missed_rate_pct"],
                 f"{round_id}:m1_missed_app_all")
    act = p1["actuator_compliance"]["main"]
    _check_close(_metric_point(m["act_cmd_infeasible_rate_pct"]),
                 100.0 * act["command_kinematically_infeasible_rate"]
                 if act["evaluated_commands"] > 0 else None,
                 f"{round_id}:act_cmd_infeasible")
    _check_close(_metric_point(m["act_speed_exceeds_cmd_rate_pct"]),
                 100.0 * act["actual_speed_exceeds_command_rate"]
                 if act["actual_speed_tracked_commands"] > 0 else None,
                 f"{round_id}:act_speed_exceeds_cmd")
    tls = p1["tls_stop_line_crossings"]["main"]
    _check_close(_metric_point(m["tls_red_crossing_rate_pct"]),
                 100.0 * tls["red_light_crossing_rate"] if tls["opportunities"] > 0 else None,
                 f"{round_id}:tls_red_crossing_rate")
    ttc = p1["events"]["external_selection_summary"]["ttc_av_cyclist_main"]["physical_substep"]
    _check_close(_metric_point(m["ttc_substep_lt2s_pct"]),
                 100.0 * ttc["rate_lt_2s"] if ttc["denominator"] > 0 else None,
                 f"{round_id}:ttc_substep_lt2s")
    if diag_avail:
        _check_close(_metric_point(m["m3_D_global_pct"]), mechanism["overall"]["D_global_pct"],
                     f"{round_id}:m3_D_global")
        _check_close(_metric_point(m["m3_A_global_pct"]), mechanism["overall"]["A_global_pct"],
                     f"{round_id}:m3_A_global")
        ref_div = s.get("pooled_recovery_excluded_prob_mass_on_divergent")
        _check_close(_metric_point(m["m3_M_R_on_divergent_pct"]),
                     None if ref_div is None else 100.0 * ref_div,
                     f"{round_id}:m3_M_R_on_divergent")


def _load_dev_plan():
    raw = yaml.safe_load((PHASE43_DIR / "plan.yaml").read_text(encoding="utf-8"))
    out = {}
    for arm_key, row in raw.items():
        table, train_arm, eval_tag, env_suffix = row
        cfg = load_config(REPO_ROOT / f"configs/env/south_9a_{env_suffix}.yaml")
        m2_mode = cfg.get("action", {}).get("m2", {}).get("mode")
        policy = "idm" if train_arm == "B0" else "checkpoint"
        no_shield = eval_tag == "no_shield"
        out[arm_key] = dict(
            table=table,
            train_arm=train_arm,
            eval_tag=eval_tag,
            env_name=f"south_9a_{env_suffix}.yaml",
            policy=policy,
            no_shield=no_shield,
            use_shield_override=False if no_shield else None,
            m2_mode=m2_mode,
        )
    return out


def _same_seed(actual, target):
    if target is None:
        return actual is None
    return isinstance(actual, int) and not isinstance(actual, bool) and actual == target


def _validate_dev_round(round_id, arm, train_seed, off, mech, dev_plan):
    require(arm in dev_plan, f"{round_id}: arm {arm!r} missing from plan.yaml")
    expected = dev_plan[arm]
    spec = mech.get("round_spec")
    require(isinstance(spec, dict), f"{round_id}: missing or invalid mechanism round_spec")
    require(spec.get("round_id") == round_id,
            f"{round_id}: round_spec.round_id mismatch ({spec.get('round_id')!r})")
    if "arm" in spec and spec["arm"] is not None:
        require(spec["arm"] == expected["train_arm"],
                f"{round_id}: round_spec.arm mismatch ({spec['arm']!r} != {expected['train_arm']!r})")
    if "eval_tag" in spec and spec["eval_tag"] is not None:
        require(spec["eval_tag"] == expected["eval_tag"],
                f"{round_id}: round_spec.eval_tag mismatch ({spec['eval_tag']!r} != {expected['eval_tag']!r})")

    for src_name, src in (("official", off), ("round_spec", spec)):
        env_cfg = src.get("env_config")
        require(isinstance(env_cfg, str) and Path(env_cfg).name == expected["env_name"],
                f"{round_id}: {src_name}.env_config mismatch ({env_cfg!r} != *{expected['env_name']})")

    prov = off.get("provenance")
    require(isinstance(prov, dict), f"{round_id}: missing official.provenance")
    require(off.get("policy") == expected["policy"],
            f"{round_id}: official.policy mismatch ({off.get('policy')!r} != {expected['policy']!r})")
    require(spec.get("policy") == expected["policy"],
            f"{round_id}: round_spec.policy mismatch ({spec.get('policy')!r} != {expected['policy']!r})")
    if "policy" in prov:
        require(prov["policy"] == expected["policy"],
                f"{round_id}: provenance.policy mismatch ({prov['policy']!r} != {expected['policy']!r})")

    require("train_seed" in spec and _same_seed(spec["train_seed"], train_seed),
            f"{round_id}: round_spec.train_seed mismatch ({spec.get('train_seed')!r} != {train_seed!r})")
    require("training_seed" in off and _same_seed(off["training_seed"], train_seed),
            f"{round_id}: official.training_seed mismatch ({off.get('training_seed')!r} != {train_seed!r})")
    if "training_seed" in prov:
        require(_same_seed(prov["training_seed"], train_seed),
                f"{round_id}: provenance.training_seed mismatch ({prov['training_seed']!r} != {train_seed!r})")

    require(isinstance(spec.get("no_shield"), bool) and spec["no_shield"] is expected["no_shield"],
            f"{round_id}: round_spec.no_shield mismatch ({spec.get('no_shield')!r} != {expected['no_shield']!r})")
    require("use_shield_override" in prov and prov["use_shield_override"] is expected["use_shield_override"],
            f"{round_id}: provenance.use_shield_override mismatch "
            f"({prov.get('use_shield_override')!r} != {expected['use_shield_override']!r})")

    exp_m2 = expected["m2_mode"]
    require("m2_mode" in spec and spec["m2_mode"] == exp_m2,
            f"{round_id}: round_spec.m2_mode mismatch ({spec.get('m2_mode')!r} != {exp_m2!r})")
    records = off.get("episode_records")
    require(isinstance(records, list) and len(records) > 0, f"{round_id}: empty episode_records")
    for idx_ep, rec in enumerate(records):
        ep_m2 = rec.get("m2") if isinstance(rec, dict) else None
        if exp_m2 is None:
            ep_mode = (
                ep_m2.get("config", {}).get("mode")
                if isinstance(ep_m2, dict) and isinstance(ep_m2.get("config"), dict)
                else None
            )
            require(
                ep_m2 is None or (isinstance(ep_m2, dict) and ep_mode is None),
                f"{round_id}: episode[{idx_ep}] unexpected m2 mode {ep_mode!r} on non-M2 round",
            )
        else:
            require(isinstance(ep_m2, dict) and isinstance(ep_m2.get("config"), dict),
                    f"{round_id}: episode[{idx_ep}] missing m2.config for m2_mode={exp_m2!r}")
            require(ep_m2["config"].get("mode") == exp_m2,
                    f"{round_id}: episode[{idx_ep}] m2.config.mode mismatch "
                    f"({ep_m2['config'].get('mode')!r} != {exp_m2!r})")


def load_dataset(input_dir, mode="confirm", allow_rounds=None):
    root = Path(input_dir)
    require(root.is_dir(), f"Missing input directory: {root}")
    loaded = []
    if mode == "confirm":
        require(allow_rounds is None, "Confirmation mode forbids round subset filtering")
        plan = build_plan()
        expected_seeds = tuple(range(3000, 3100))
        for round_id, job in plan.items():
            res = Result(job, root, 3000, 100)
            require(res.complete(), f"Missing or unsealed confirmation round: {round_id}")
            off = read(res.path("official.json"))
            mech = read(res.path("mechanism.json"))
            arm, train_seed = parse_round_identity(round_id, mech.get("round_spec"))
            rd = extract_round(round_id, arm, train_seed, off, mech)
            require(rd.seeds == expected_seeds, f"{round_id}: expected seeds 3000..3099")
            loaded.append(rd)
    elif mode == "dev":
        dev_plan = _load_dev_plan()
        allow = None if allow_rounds is None else set(allow_rounds)
        seen = set()
        for off_path in sorted(root.glob("*.official.json")):
            round_id = off_path.name.removesuffix(".official.json")
            if allow is not None and round_id not in allow:
                continue
            mech_path = root / f"{round_id}.mechanism.json"
            require(mech_path.is_file(), f"Missing matching mechanism file: {mech_path}")
            off = read(off_path)
            mech = read(mech_path)
            arm, train_seed = parse_round_identity(round_id, mech.get("round_spec"))
            _validate_dev_round(round_id, arm, train_seed, off, mech, dev_plan)
            loaded.append(extract_round(round_id, arm, train_seed, off, mech))
            seen.add(round_id)
        require(len(loaded) > 0, f"No paired official/mechanism reports found in {root}")
        if allow is not None:
            missing = sorted(allow - seen)
            require(not missing, f"Requested rounds missing in {root}: {missing}")
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    base_seeds = loaded[0].seeds
    for rd in loaded[1:]:
        require(rd.seeds == base_seeds, f"Scenario pairing mismatch: {rd.round_id}")

    by_arm = {}
    for rd in loaded:
        by_arm.setdefault(rd.arm, []).append(rd)
    ordered = {
        arm: tuple(sorted(rows, key=lambda r: -1 if r.train_seed is None else r.train_seed))
        for arm, rows in by_arm.items()
    }
    return Dataset(mode=mode, input_dir=root, seeds=base_seeds, rounds_by_arm=ordered)
