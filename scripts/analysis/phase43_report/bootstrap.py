"""Unified paired scenario Bootstrap engine across arms, contrasts, and strata."""

import numpy as np

from scripts.analysis.phase43.plan import require


def make_resample_indices(n_scenarios, n_resamples=10_000, bootstrap_seed=20260403):
    require(n_scenarios > 0, "Need at least 1 scenario for Bootstrap")
    require(n_resamples > 0, "n_resamples must be positive")
    rng = np.random.default_rng(int(bootstrap_seed))
    return rng.integers(0, int(n_scenarios), size=(int(n_resamples), int(n_scenarios)), dtype=np.int32)


def _eval_single_seed(extracted, idx):
    if not extracted.available:
        return None, None, None, None, "unavailable"
    if extracted.kind == "round_only":
        if extracted.round_value is None:
            return None, None, None, None, "unavailable"
        return float(extracted.round_value), None, None, None, "round_only"
    if extracted.kind == "count_sum":
        point = float(extracted.num.sum())
        boot = extracted.num[idx].sum(axis=1)
        return point, boot, point, float(len(extracted.num)), "ok"
    if extracted.kind == "ratio":
        s_num = float(extracted.num.sum())
        s_den = float(extracted.den.sum())
        num_b = extracted.num[idx].sum(axis=1)
        den_b = extracted.den[idx].sum(axis=1)
        safe_den = np.where(den_b > 0.0, den_b, 1.0)
        boot = np.where(den_b > 0.0, extracted.scale * num_b / safe_den, np.nan)
        point = float(extracted.scale * s_num / s_den) if s_den > 0.0 else None
        status = "ok" if s_den > 0.0 else "zero_denominator"
        return point, boot, s_num, s_den, status
    raise ValueError(f"Unsupported metric kind: {extracted.kind}")


def _aggregate_bootstrap(seed_values, seed_boots, n_resamples, no_ci_reason):
    n_seeds = len(seed_values)
    non_null = [v for v in seed_values if v is not None]
    valid_seeds = len(non_null)
    all_valid = n_seeds > 0 and valid_seeds == n_seeds
    point = float(np.mean(non_null)) if all_valid else None
    seed_std = float(np.std(non_null, ddof=1)) if valid_seeds >= 2 else None

    if all_valid and all(bv is not None for bv in seed_boots):
        pooled_boot = np.mean(np.vstack(seed_boots), axis=0)
        finite = pooled_boot[np.isfinite(pooled_boot)]
        valid_resamples = int(finite.size)
        if valid_resamples > 0:
            ci95 = [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]
            return point, seed_std, valid_seeds, ci95, valid_resamples, None
        return point, seed_std, valid_seeds, None, 0, no_ci_reason or "all_resamples_zero_denominator"

    reason = no_ci_reason if all_valid else (no_ci_reason or "unavailable_or_zero_denominator")
    return point, seed_std, valid_seeds, None, 0, reason


def summarize_arm_metric(arm_rounds, metric_kind, getter, idx, no_ci_reason=None):
    n_resamples = int(idx.shape[0])
    per_seed = []
    seed_vals, seed_boots, nums, dens, statuses = [], [], [], [], []
    for rd in arm_rounds:
        em = getter(rd)
        pt, bv, tot_num, tot_den, status = _eval_single_seed(em, idx)
        per_seed.append(dict(
            train_seed=rd.train_seed, value=pt, total_num=tot_num, total_den=tot_den, status=status
        ))
        seed_vals.append(pt)
        seed_boots.append(bv)
        nums.append(tot_num)
        dens.append(tot_den)
        statuses.append(status)

    eff_reason = no_ci_reason
    if any(s == "unavailable" for s in statuses):
        eff_reason = "unavailable"
    elif any(s == "zero_denominator" for s in statuses) and eff_reason is None:
        eff_reason = "zero_denominator"

    point, seed_std, valid_seeds, ci95, valid_res, out_reason = _aggregate_bootstrap(
        seed_vals, seed_boots, n_resamples, eff_reason
    )
    non_null_nums = [x for x in nums if x is not None]
    non_null_dens = [x for x in dens if x is not None]
    tot_num_all = float(sum(non_null_nums)) if len(non_null_nums) == len(arm_rounds) and arm_rounds else None
    tot_den_all = float(sum(non_null_dens)) if len(non_null_dens) == len(arm_rounds) and arm_rounds else None

    if all(s == "unavailable" for s in statuses):
        overall_status = "unavailable"
    elif point is None:
        overall_status = "zero_denominator" if all(s in {"ok", "zero_denominator"} for s in statuses) else "partial_unavailable"
    elif metric_kind == "round_only":
        overall_status = "round_only"
    else:
        overall_status = "ok"

    non_null_pts = [v for v in seed_vals if v is not None]
    return dict(
        status=overall_status,
        point=point,
        seed_sample_std=seed_std,
        n_seeds=len(arm_rounds),
        valid_seeds=valid_seeds,
        per_seed=per_seed,
        total_num_across_seeds=tot_num_all,
        total_den_across_seeds=tot_den_all,
        ci95=ci95,
        valid_resamples=valid_res,
        n_resamples=n_resamples,
        no_ci_reason=out_reason,
        seed_min=float(min(non_null_pts)) if metric_kind == "round_only" and non_null_pts else None,
        seed_max=float(max(non_null_pts)) if metric_kind == "round_only" and non_null_pts else None,
    )


def _align_arm_rounds(dataset, arm_keys):
    groups = {arm: dataset.rounds_by_arm[arm] for arm in arm_keys}
    rl_seed_tuples = {
        tuple(r.train_seed for r in rounds)
        for rounds in groups.values()
        if not (len(rounds) == 1 and rounds[0].train_seed is None)
    }
    require(len(rl_seed_tuples) <= 1, f"Mismatched training seeds across arms {arm_keys}: {rl_seed_tuples}")
    if rl_seed_tuples:
        target_seeds = next(iter(rl_seed_tuples))
    else:
        target_seeds = (None,)
    aligned = []
    for seed in target_seeds:
        entry = {"train_seed": seed}
        for arm, rounds in groups.items():
            if len(rounds) == 1 and rounds[0].train_seed is None:
                entry[arm] = rounds[0]
            else:
                matches = [r for r in rounds if r.train_seed == seed]
                require(len(matches) == 1, f"Missing seed {seed} in arm {arm}")
                entry[arm] = matches[0]
        aligned.append(entry)
    return aligned


def summarize_contrast(dataset, contrast_spec, metric_kind, getter, idx, no_ci_reason=None):
    n_resamples = int(idx.shape[0])
    needed = [contrast_spec.left, contrast_spec.right]
    if contrast_spec.kind == "interaction_2x2":
        needed.extend([contrast_spec.left2, contrast_spec.right2])
    missing = [arm for arm in needed if arm not in dataset.rounds_by_arm]
    if missing:
        return dict(
            status="missing_arm",
            missing_arms=missing,
            point=None,
            seed_sample_std=None,
            n_seeds=0,
            valid_seeds=0,
            per_seed_diffs=[],
            ci95=None,
            valid_resamples=0,
            n_resamples=n_resamples,
            paired_checkpoint=contrast_spec.paired_checkpoint,
            no_ci_reason="missing_arm",
        )

    aligned = _align_arm_rounds(dataset, needed)
    per_seed_diffs, diff_pts, diff_boots, statuses = [], [], [], []
    for entry in aligned:
        evals = {arm: _eval_single_seed(getter(entry[arm]), idx) for arm in needed}
        row_pts = {arm: val[0] for arm, val in evals.items()}
        row_bvs = {arm: val[1] for arm, val in evals.items()}
        row_sts = [val[4] for val in evals.values()]
        if all(row_pts[a] is not None for a in needed):
            if contrast_spec.kind == "diff":
                d_pt = float(row_pts[contrast_spec.left] - row_pts[contrast_spec.right])
            else:
                d_pt = float(
                    (row_pts[contrast_spec.left] - row_pts[contrast_spec.right])
                    - (row_pts[contrast_spec.left2] - row_pts[contrast_spec.right2])
                )
        else:
            d_pt = None

        if all(row_bvs[a] is not None for a in needed):
            if contrast_spec.kind == "diff":
                d_bv = row_bvs[contrast_spec.left] - row_bvs[contrast_spec.right]
            else:
                d_bv = (
                    (row_bvs[contrast_spec.left] - row_bvs[contrast_spec.right])
                    - (row_bvs[contrast_spec.left2] - row_bvs[contrast_spec.right2])
                )
        else:
            d_bv = None

        if any(s == "unavailable" for s in row_sts):
            st = "unavailable"
        elif any(s == "zero_denominator" for s in row_sts) and d_pt is None:
            st = "zero_denominator"
        elif metric_kind == "round_only":
            st = "round_only"
        else:
            st = "ok"
        per_seed_diffs.append(dict(train_seed=entry["train_seed"], value=d_pt, status=st))
        diff_pts.append(d_pt)
        diff_boots.append(d_bv)
        statuses.append(st)

    eff_reason = no_ci_reason
    if any(s == "unavailable" for s in statuses):
        eff_reason = "unavailable"
    elif any(s == "zero_denominator" for s in statuses) and eff_reason is None:
        eff_reason = "zero_denominator"

    point, seed_std, valid_seeds, ci95, valid_res, out_reason = _aggregate_bootstrap(
        diff_pts, diff_boots, n_resamples, eff_reason
    )
    if all(s == "unavailable" for s in statuses):
        overall_status = "unavailable"
    elif point is None:
        overall_status = "zero_denominator"
    elif metric_kind == "round_only":
        overall_status = "round_only"
    else:
        overall_status = "ok"

    return dict(
        status=overall_status,
        point=point,
        seed_sample_std=seed_std,
        n_seeds=len(aligned),
        valid_seeds=valid_seeds,
        per_seed_diffs=per_seed_diffs,
        ci95=ci95,
        valid_resamples=valid_res,
        n_resamples=n_resamples,
        paired_checkpoint=contrast_spec.paired_checkpoint,
        no_ci_reason=out_reason,
    )
