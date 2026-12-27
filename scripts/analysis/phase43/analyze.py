"""Pure reduction of native episode reports and online counters. No simulator calls."""

from math import isclose

from marl_decision.envs.events import PETEvent, build_pet_summary

from .plan import require

SCHEMA = "phase4_3_2_mechanism_stratification_v3"
KINDS = ("all", "crossing", "merging")
MODES = ("approaching", "approaching_or_inside")
PET_FIELDS = dict(
    valid_encounters="valid_encounter_count", non_overlap="non_overlap_count",
    short_non_overlap="short_non_overlap_pet_count", overlap="overlap_count",
    expired_gap="expired_gap_count", timeout_uncleared="timeout_uncleared_count",
    min_pet_s="min_pet_s",
)


def pct(n, d):
    return 100 * n / d if d else None


def exposure(report):
    if report is None:
        return None
    require(report["distance_window_m"] == 35 and report["tls_buckets_filter"] == ["g/G"],
            "Unexpected exposure definition")

    def counts(row):
        return dict(instances=row["qualifying_instances"], missed_instances=row["missed_instances"],
                    decisions=row["qualifying_decisions"], missed_decisions=row["missed_decisions"])

    return {mode: {"all": counts(report[mode]["overall"]),
                   **{k: counts(report[mode]["by_kind"][k]) for k in KINDS[1:]}}
            for mode in MODES}


def pet_counts(summary):
    return {key: summary[field] for key, field in PET_FIELDS.items()}


def episode(record, observed):
    phase = record["phase1_events"]
    require(observed["episode_id"] == phase["events"]["episode_id"], "Wrong episode pairing")
    stats = phase["events"]["episode_stats"]
    main = stats["pet_summary"]
    events = [PETEvent(**{k: v for k, v in e.items() if k != "match_key"})
              for e in stats["pet_events"] if e["phase_scope"] == "main"]
    pets = {"all": pet_counts(main)}
    for kind in KINDS[1:]:
        summary = build_pet_summary([e for e in events if e.zone_kind == kind],
                                    risk_threshold_s=main["risk_threshold_s"],
                                    max_interaction_gap_s=main["max_interaction_gap_s"])
        pets[kind] = pet_counts(summary.to_dict())
    for key in PET_FIELDS.keys() - {"min_pet_s"}:
        require(pets["all"][key] == sum(pets[k][key] for k in KINDS[1:]), f"PET mismatch: {key}")
    exposures = dict(actual=exposure(phase["exposure"]))
    exposures.update({k: exposure(v) for k, v in observed["counterfactual"].items()})
    return dict(seed=record["seed"], state=observed["state"],
                exposure_35m_gG=exposures, observed_pet_main=pets)


def pool(rows, key=""):
    """Add nested counts before division. Preserve missing branches and extrema."""
    first = rows[0]
    if first is None and key != "min_pet_s":
        require(all(x is None for x in rows), f"Partial coverage for {key}")
        return None
    if isinstance(first, dict):
        require(all(row.keys() == first.keys() for row in rows), f"Inconsistent fields in {key}")
        return {k: pool([row[k] for row in rows], k) for k in first}
    if key == "min_pet_s":
        return min((x for x in rows if x is not None), default=None)
    return max(rows) if key.endswith("_max") else sum(rows)


def check_bucket(b):
    ne, con = b["nonempty"], b["constrained"]
    require(ne + b["empty"] == b["diag_avail_decisions"] <= b["decisions"] and
            con + b["unconstrained"] == ne, "Inconsistent decision counts")
    require(b["A_sum"] == b["A_constrained_sum"] + b["unconstrained"] and
            abs(b["D_sum"] - b["D_constrained_sum"]) <= ne * 1e-6,
            "Inconsistent constrained / free decisions")


def check_episode(spec, record, ep):
    state = ep["state"]
    b = state["overall"]
    check_bucket(b)
    if spec["policy"] == "checkpoint":
        require(b["decisions"] == record["active_decision_count"], "Active count mismatch")
    groups = ["by_vis"]
    if spec["m2_mode"]:
        groups.extend(["m2_win_all", "m2_win_in_horizon", "m2_pred_conflict_union",
                       "m2_pred_conflict_outside_only"])
    for group in groups:
        buckets = list(state[group].values())
        for counts in buckets:
            check_bucket(counts)
        sums = pool(buckets)
        require(all(isclose(sums[k], v, abs_tol=1e-7) for k, v in b.items()),
                f"Incomplete partition: {group}")
    require(b["diag_avail_decisions"] == (b["decisions"] if record["safety_diag_available"] else 0),
            "Missing diagnostic coverage")
    for key, field in (("nonempty", "safety_nonempty_decision_count"),
                       ("empty", "safety_empty_decision_count"),
                       ("m3_diverged", "m3_target_divergence_count"),
                       ("det_changed", "decision_changed_count"),
                       ("safety_blocked", "safety_blocked_count")):
        require(b[key] == record[field], f"Native counter mismatch: {field}")
    if b["nonempty"]:
        for key, field in (("D_sum", "raw_unsafe_prob_mass"),
                           ("A_sum", "autonomous_safe_selection_rate"),
                           ("rec_excl_mass_sum", "recovery_excluded_prob_mass")):
            require(isclose(b[key] / b["nonempty"], record[field], abs_tol=1e-6),
                    f"Native rate mismatch: {field}")


def summarize(spec, official, episodes):
    records = official["episode_records"]
    for row, ep in zip(records, episodes, strict=True):
        require(row["seed"] == ep["seed"], "Mismatched scenario")
        check_episode(spec, row, ep)
    state = pool([ep["state"] for ep in episodes])
    exp = pool([ep["exposure_35m_gG"] for ep in episodes])
    pets = pool([ep["observed_pet_main"] for ep in episodes])
    phase1 = official["summary"]["phase1_events"]
    native = phase1["events"]["external_selection_summary"]
    require(pets["all"] == pet_counts(native["pet_summary"]), "Native PET mismatch")
    require(exp["actual"] == exposure(phase1["exposure"]), "Native exposure mismatch")
    for item in pets.values():
        n = item["valid_encounters"]
        item["per_av"] = n / sum(row["num_avs"] for row in records)
        item["combined_risk_pct"] = pct(item["short_non_overlap"] + item["overlap"], n)
    for source in exp.values():
        for mode in (source or {}).values():
            for item in mode.values():
                item["missed_rate_pct"] = pct(item["missed_instances"], item["instances"])
                item["decision_missed_rate_pct"] = pct(item["missed_decisions"], item["decisions"])

    total = state["overall"]["decisions"]
    has_sort = exp["counterfactual_relevance"] is not None
    is_m2 = spec["m2_mode"] is not None

    def rates(b):
        dec, ne, con = b["decisions"], b["nonempty"], b["constrained"]
        diag = b["diag_avail_decisions"]
        return dict(
            decisions=dec, share_of_active_pct=pct(dec, total), diag_avail_decisions=diag,
            nonempty=ne, empty=b["empty"], unconstrained=b["unconstrained"], constrained=con,
            constrained_share_of_nonempty_pct=pct(con, ne),
            empty_share_of_diag_pct=pct(b["empty"], diag),
            D_global_pct=pct(b["D_sum"], ne), A_global_pct=pct(b["A_sum"], ne),
            D_constrained_pct=pct(b["D_constrained_sum"], con),
            A_constrained_pct=pct(b["A_constrained_sum"], con),
            safety_blocked_rate_pct=pct(b["safety_blocked"], diag),
            det_changed_rate_pct=pct(b["det_changed"], diag),
            order_diff_rate_pct=pct(b["order_diff"], dec) if has_sort else None,
            set_diff_rate_pct=pct(b["set_diff"], dec) if has_sort else None,
            beh_narrower_than_hard_pct=pct(b["beh_narrower_than_hard"], ne) if is_m2 else None,
            rho_diff_pct=pct(b["m3_diverged"], ne), M_R_pct=pct(b["rec_excl_mass_sum"], ne), raw=b,
        )

    def grouped(key):
        return {k: rates(v) for k, v in state[key].items()}

    visibility = dict(mean_visible_cyclists_60m=state["vis_count_sum"] / total if total else None,
                      max_visible_cyclists_60m=state["vis_count_max"],
                      by_visible_count=grouped("by_vis"), exposure_35m_gG=exp)
    windows = predicted = None
    if is_m2:
        windows = dict(preview_s=spec["m2_preview_s"], clearance_s=spec["m2_clearance_s"],
                       overlap_counts=state["m2_win_overlap_flags"],
                       all_windows=grouped("m2_win_all"),
                       in_horizon_windows=grouped("m2_win_in_horizon"))
        predicted = dict(union_outside_and_inside=grouped("m2_pred_conflict_union"),
                         outside_only_legacy_def=grouped("m2_pred_conflict_outside_only"),
                         diagnostics=state["m2_pred_conflict_diagnostics"])
    return dict(
        schema=SCHEMA, round_spec=spec, provenance=official["provenance"],
        preregistration_note=("Development-informed strata fixed before confirmation. "
                              "Strict overlap requires positive duration."),
        overall=rates(state["overall"]), m1_visibility=visibility,
        m2_active_priority_windows=windows, m2_candidate_predicted_conflict=predicted,
        observed_pet_main=pets, per_episode=episodes,
    )
