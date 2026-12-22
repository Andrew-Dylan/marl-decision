"""Mechanically enforceable experiment protocol guards and Stage-3 gate checks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
from typing import Any


class ExperimentSplit(str, Enum):
    """Typed CLI split enum enforcing Screening, Regression, and Confirmation seed separation."""

    SCREENING = "screening"
    REGRESSION = "regression"
    CONFIRM = "confirm"


SCREENING_TRAIN_SEEDS: frozenset[int] = frozenset({1000, 1001, 1002})
CONFIRM_TRAIN_SEEDS: frozenset[int] = frozenset({0, 1, 2})
SCREENING_EVAL_SEEDS: frozenset[int] = frozenset({1000})
SCREENING_EVAL_SEED_RANGE: tuple[int, int] = (1000, 1099)
DEV_REGRESSION_EVAL_SEEDS: frozenset[int] = frozenset({2000})
DEV_REGRESSION_EVAL_SEED_RANGE: tuple[int, int] = (2000, 2099)
VALIDATION_EVAL_SEEDS: frozenset[int] = frozenset({10000})
# Untouched 100-episode confirmation holdout seed block (3000..3099) for SOLID Phase 4.1+.
# Historical 2000..2099 seeds are contaminated by development/debugging and restricted to regression.
CONFIRM_EVAL_SEEDS: frozenset[int] = frozenset({3000})
CONFIRM_EVAL_SEED_RANGE: tuple[int, int] = (3000, 3099)
LEGACY_CONFIRM_EVAL_SEEDS: frozenset[int] = frozenset({0, 2000})

# Inclusive [lo, hi] episode-seed blocks reserved for validation, regression, and holdout confirmation.
# Random training episode seeds must never fall inside any of these intervals.
RESERVED_EVAL_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (0, 99),
    (1000, 1099),
    (2000, 2099),
    (3000, 3099),
    (10000, 10099),
)

# Frozen Phase 4.1+ formal training budget contract.
FORMAL_TOTAL_TIMESTEPS: int = 614_400
FORMAL_ROLLOUT_STEPS: int = 2048
FORMAL_NUM_ENVS: int = 8
FORMAL_VALIDATION_EPISODES: int = 20
FORMAL_VALIDATION_SEED: int = 10000
FORMAL_CONFIRM_EPISODES: int = 100

# Frozen Stage-3 hard-exit gate thresholds (shared across training & paper tables).
# NOTE: CYC_TTC_RISK_GATE_PCT gates legacy ``av_cyclist_ttc_risk_rate_pct``, which uses the
# environment's configured ``reward.ttc_threshold`` (2.0 s in south_base.yaml), NOT a fixed 3.0 s
# threshold. Decoupled <2.0 s and <3.0 s TTC rates are produced exclusively by Phase 1 ``events.py``.
AV_MOTOR_PER_100_GATE: float = 1.0
AV_PASS_GATE_PCT: float = 90.0
AV_TIMEOUT_GATE_PCT: float = 32.0
IN_JUNC_STOP_GATE_S: float = 5.0
CYC_TTC_RISK_GATE_PCT: float = 7.0
CYC_TTC3_GATE_PCT: float = CYC_TTC_RISK_GATE_PCT  # Deprecated compatibility alias
CYC_DRAC_GATE_MPS2: float = 8.0


def is_reserved_eval_seed(seed: int) -> bool:
    """Return True if ``seed`` falls inside any reserved validation/regression/confirm range."""
    s = int(seed)
    return any(lo <= s <= hi for lo, hi in RESERVED_EVAL_SEED_RANGES)


def sample_isolated_training_seed(
    rng: Any,
    *,
    low: int = 0,
    high: int = 2**31 - 1,
) -> int:
    """Draw a random episode seed guaranteed to stay disjoint from ``RESERVED_EVAL_SEED_RANGES``."""
    lo = int(low)
    hi = int(high)
    if hi <= lo:
        raise ValueError(f"Invalid training seed bounds: [{lo}, {hi}).")
    for _ in range(1024):
        cand = int(rng.integers(lo, hi))
        if not is_reserved_eval_seed(cand):
            return cand
    raise RuntimeError(
        f"Failed to sample a non-reserved training seed from [{lo}, {hi}) after 1024 attempts."
    )


def _coerce_split(split: ExperimentSplit | str | None) -> ExperimentSplit | None:
    if split is None:
        return None
    if isinstance(split, ExperimentSplit):
        return split
    return ExperimentSplit(str(split).strip().lower())


def _is_ood_env(env_config_path: str | Path) -> bool:
    return "trimmed" in Path(env_config_path).name.lower()


def validate_train_split(
    split: ExperimentSplit | str | None,
    *,
    seed: int,
    env_config_path: str | Path,
) -> None:
    """Enforce anti-leakage seed & environment isolation during training."""
    sp = _coerce_split(split)
    if sp is None:
        return
    if _is_ood_env(env_config_path):
        raise ValueError(
            f"Protocol violation (--split {sp.value}): training on OOD env '{env_config_path}' is forbidden."
        )
    s = int(seed)
    if sp is ExperimentSplit.REGRESSION:
        raise ValueError(
            "Protocol violation (--split regression): 'regression' split is evaluation-only."
        )
    if sp is ExperimentSplit.SCREENING and s not in SCREENING_TRAIN_SEEDS:
        raise ValueError(
            f"Protocol violation (--split screening): train --seed={s} not in allowed screening seeds "
            f"{sorted(SCREENING_TRAIN_SEEDS)}."
        )
    if sp is ExperimentSplit.CONFIRM and s not in CONFIRM_TRAIN_SEEDS:
        raise ValueError(
            f"Protocol violation (--split confirm): train --seed={s} not in allowed confirmation seeds "
            f"{sorted(CONFIRM_TRAIN_SEEDS)}."
        )


def validate_eval_split(
    split: ExperimentSplit | str | None,
    *,
    seed: int,
    env_config_path: str | Path,
    episodes: int,
) -> None:
    """Enforce anti-leakage closed seed-interval ``[seed, seed + episodes - 1]``, episode-count & OOD rules."""
    sp = _coerce_split(split)
    if sp is None:
        return
    s = int(seed)
    ep = int(episodes)
    if ep <= 0:
        raise ValueError(
            f"Protocol violation (--split {sp.value}): --episodes must be > 0 (got {ep})."
        )
    end_seed = s + ep - 1
    if sp is ExperimentSplit.SCREENING:
        if _is_ood_env(env_config_path):
            raise ValueError(
                f"Protocol violation (--split screening): evaluating on OOD env '{env_config_path}' "
                "is forbidden during screening (prevents OOD leakage)."
            )
        lo, hi = SCREENING_EVAL_SEED_RANGE
        if s < lo or end_seed > hi:
            raise ValueError(
                f"Protocol violation (--split screening): eval seed interval [{s}, {end_seed}] "
                f"(seed={s}, episodes={ep}) must lie within [{lo}, {hi}] "
                "(dev-regression 2000..2099 and confirmation 3000..3099 are off-limits during screening)."
            )
    elif sp is ExperimentSplit.REGRESSION:
        lo, hi = DEV_REGRESSION_EVAL_SEED_RANGE
        if s < lo or end_seed > hi:
            raise ValueError(
                f"Protocol violation (--split regression): eval seed interval [{s}, {end_seed}] "
                f"(seed={s}, episodes={ep}) must lie within [{lo}, {hi}]."
            )
    elif sp is ExperimentSplit.CONFIRM:
        lo, hi = CONFIRM_EVAL_SEED_RANGE
        if ep != FORMAL_CONFIRM_EPISODES:
            raise ValueError(
                f"Protocol violation (--split confirm): official confirmation eval requires "
                f"--episodes {FORMAL_CONFIRM_EPISODES} (got {ep})."
            )
        if s != lo or end_seed != hi:
            raise ValueError(
                f"Protocol violation (--split confirm): eval seed interval [{s}, {end_seed}] "
                f"(seed={s}, episodes={ep}) must equal exact confirmation block [{lo}, {hi}] "
                "(2000..2099 is restricted to --split regression)."
            )


class GateStatus(str, Enum):
    """Tri-state evaluation gate verdict separating invalid data from valid failures."""

    VALID_PASS = "VALID_PASS"
    VALID_FAIL = "VALID_FAIL"
    INVALID_DATA = "INVALID_DATA"


@dataclass(frozen=True)
class Stage3GateReport:
    """Structured result of evaluating all 8 frozen Stage-3 hard gates."""

    passed: bool
    passed_count: int
    total_gates: int
    failed_reasons: tuple[str, ...]
    metrics: dict[str, float]
    status: GateStatus = GateStatus.VALID_FAIL
    invalid_reasons: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        return self.status is not GateStatus.INVALID_DATA


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and (not isinstance(val, bool)) and val >= 0


def _extract_required_finite(
    eval_summary: Mapping[str, Any],
    key: str,
    *,
    field: str = "mean",
    min_val: float | None = None,
    max_val: float | None = None,
    invalid_reasons: list[str],
    missing_label: str | None = None,
) -> float:
    entry = eval_summary.get(key)
    label = missing_label or f"{key}.{field}"
    if not isinstance(entry, Mapping) or field not in entry or entry[field] is None:
        invalid_reasons.append(f"missing {label}")
        return float("nan")
    raw = entry[field]
    if isinstance(raw, bool):
        invalid_reasons.append(f"invalid bool for {label}")
        return float("nan")
    try:
        val = float(raw)
    except (TypeError, ValueError):
        invalid_reasons.append(f"non-numeric {label}={raw!r}")
        return float("nan")
    if not math.isfinite(val):
        invalid_reasons.append(f"non-finite {label}={val}")
        return float("nan")
    if min_val is not None and val < min_val - 1e-9:
        invalid_reasons.append(f"out-of-range {label}={val} < {min_val}")
        return float("nan")
    if max_val is not None and val > max_val + 1e-9:
        invalid_reasons.append(f"out-of-range {label}={val} > {max_val}")
        return float("nan")
    return val


def check_stage3_gates(
    eval_summary: Mapping[str, Any],
    *,
    expected_episodes: int | None = None,
) -> Stage3GateReport:
    """Validate an aggregated evaluation summary against all 8 Stage-3 hard gates.

    Strictly distinguishes three outcomes via ``GateStatus``:
    - ``VALID_PASS``: schema & values are complete/finite/in-range and all 8 gates pass.
    - ``VALID_FAIL``: schema & values are complete/finite/in-range and >=1 gate fails.
    - ``INVALID_DATA``: missing required field, NaN/Inf, out-of-range percentage, bad episode
      count, or missing/empty/non-integer ``collision_pair_totals``.

    Gates:
    1. CycC == 0.0%
    2. AVMotor (av_av + av_hdv) <= 1 / 100 episodes
    3. Gridlock == 0.0%
    4. AVPass >= 90.0%
    5. Timeout <= 32.0%
    6. InJStop <= 5.0 s
    7. CycTTCRisk (at env ``reward.ttc_threshold``, 2.0 s in south_base.yaml) <= 7.0%
    8. CycDRAC mean < 8.0 m/s^2 AND CycDRAC p95 < 8.0 m/s^2
    """
    invalid: list[str] = []
    if not isinstance(eval_summary, Mapping):
        invalid.append("eval_summary is not a mapping")
        return Stage3GateReport(
            passed=False,
            passed_count=0,
            total_gates=8,
            failed_reasons=tuple(invalid),
            metrics={},
            status=GateStatus.INVALID_DATA,
            invalid_reasons=tuple(invalid),
        )

    cyc_coll = _extract_required_finite(
        eval_summary,
        "cyclist_collision_rate_pct",
        min_val=0.0,
        max_val=100.0,
        invalid_reasons=invalid,
    )
    gridlock = _extract_required_finite(
        eval_summary,
        "gridlock_rate_pct",
        min_val=0.0,
        max_val=100.0,
        invalid_reasons=invalid,
    )
    av_pass = _extract_required_finite(
        eval_summary,
        "av_passing_rate_pct",
        min_val=0.0,
        max_val=100.0,
        invalid_reasons=invalid,
    )
    timeout = _extract_required_finite(
        eval_summary,
        "av_timeout_rate_pct",
        min_val=0.0,
        max_val=100.0,
        invalid_reasons=invalid,
    )
    in_junc_stop = _extract_required_finite(
        eval_summary,
        "av_in_junction_stop_time_s",
        min_val=0.0,
        invalid_reasons=invalid,
    )
    cyc_ttc_risk = _extract_required_finite(
        eval_summary,
        "av_cyclist_ttc_risk_rate_pct",
        min_val=0.0,
        max_val=100.0,
        invalid_reasons=invalid,
    )
    cyc_drac_mean = _extract_required_finite(
        eval_summary,
        "av_cyclist_max_drac_mps2",
        field="mean",
        min_val=0.0,
        invalid_reasons=invalid,
    )
    cyc_drac_p95 = _extract_required_finite(
        eval_summary,
        "av_cyclist_max_drac_mps2",
        field="p95",
        min_val=0.0,
        invalid_reasons=invalid,
        missing_label="CycDRACp95",
    )

    # Validate episode count
    av_pass_entry = eval_summary.get("av_passing_rate_pct")
    raw_count = av_pass_entry.get("count") if isinstance(av_pass_entry, Mapping) else None
    if not _is_nonneg_int(raw_count) or int(raw_count) <= 0:
        invalid.append(f"invalid episode count={raw_count!r}")
        n_eps = 0
    else:
        n_eps = int(raw_count)
        if expected_episodes is not None and n_eps != int(expected_episodes):
            invalid.append(f"episode count mismatch: got {n_eps}, expected {int(expected_episodes)}")
        for k_cnt in (
            "cyclist_collision_rate_pct",
            "gridlock_rate_pct",
            "av_timeout_rate_pct",
            "av_in_junction_stop_time_s",
            "av_cyclist_ttc_risk_rate_pct",
            "av_cyclist_max_drac_mps2",
        ):
            sub = eval_summary.get(k_cnt)
            if isinstance(sub, Mapping) and "count" in sub and sub["count"] is not None:
                c_val = sub["count"]
                if not _is_nonneg_int(c_val) or int(c_val) != n_eps:
                    invalid.append(f"inconsistent count in {k_cnt}: {c_val!r} != {n_eps}")

    # Validate collision_pair_totals (non-empty mapping with non-negative int av_av & av_hdv)
    pair_totals = eval_summary.get("collision_pair_totals")
    av_motor_count = float("nan")
    av_motor_per_100 = float("nan")
    if (
        not isinstance(pair_totals, Mapping)
        or len(pair_totals) == 0
        or ("av_av" not in pair_totals)
        or ("av_hdv" not in pair_totals)
    ):
        invalid.append("missing collision_pair_totals")
    else:
        pair_ok = True
        for pk, pv in pair_totals.items():
            if not _is_nonneg_int(pv):
                invalid.append(f"invalid collision count collision_pair_totals[{pk!r}]={pv!r}")
                pair_ok = False
        if pair_ok:
            av_motor_count = float(int(pair_totals["av_av"]) + int(pair_totals["av_hdv"]))
            av_motor_per_100 = (
                100.0 * av_motor_count / float(n_eps) if n_eps > 0 else float("nan")
            )

    metrics = {
        "cyc_coll": cyc_coll,
        "av_motor_count": av_motor_count,
        "av_motor_per_100": av_motor_per_100,
        "gridlock": gridlock,
        "av_pass": av_pass,
        "timeout": timeout,
        "in_junc_stop": in_junc_stop,
        "cyc_ttc_risk": cyc_ttc_risk,
        "cyc_ttc3": cyc_ttc_risk,  # Deprecated alias; reflects env reward.ttc_threshold
        "cyc_drac_mean": cyc_drac_mean,
        "cyc_drac_p95": cyc_drac_p95,
        "n_eps": float(n_eps),
    }

    if invalid:
        return Stage3GateReport(
            passed=False,
            passed_count=0,
            total_gates=8,
            failed_reasons=tuple(invalid),
            metrics=metrics,
            status=GateStatus.INVALID_DATA,
            invalid_reasons=tuple(invalid),
        )

    failed: list[str] = []
    if cyc_coll > 1e-9:
        failed.append(f"CycC={cyc_coll:.2f}%>0%")
    if av_motor_per_100 > AV_MOTOR_PER_100_GATE + 1e-9:
        failed.append(f"AVMotor={int(av_motor_count)}/{n_eps}>1/100")
    if gridlock > 1e-9:
        failed.append(f"Gridlock={gridlock:.2f}%>0%")
    if av_pass < AV_PASS_GATE_PCT - 1e-9:
        failed.append(f"AVPass={av_pass:.2f}%<{AV_PASS_GATE_PCT:g}%")
    if timeout > AV_TIMEOUT_GATE_PCT + 1e-9:
        failed.append(f"TO={timeout:.1f}%>{AV_TIMEOUT_GATE_PCT:g}%")
    if in_junc_stop > IN_JUNC_STOP_GATE_S + 1e-9:
        failed.append(f"InJStop={in_junc_stop:.2f}s>{IN_JUNC_STOP_GATE_S:g}s")
    if cyc_ttc_risk > CYC_TTC_RISK_GATE_PCT + 1e-9:
        failed.append(f"CycTTCRisk={cyc_ttc_risk:.2f}%>{CYC_TTC_RISK_GATE_PCT:g}%")
    drac_failed = False
    if cyc_drac_mean >= CYC_DRAC_GATE_MPS2:
        failed.append(f"CycDRAC={cyc_drac_mean:.2f}>={CYC_DRAC_GATE_MPS2:g}")
        drac_failed = True
    if cyc_drac_p95 >= CYC_DRAC_GATE_MPS2:
        failed.append(f"CycDRACp95={cyc_drac_p95:.2f}>={CYC_DRAC_GATE_MPS2:g}")
        drac_failed = True

    # 8 logical gates (DRAC mean & p95 share Gate #8)
    n_failed_gates = len(failed) - (
        1 if (drac_failed and cyc_drac_mean >= CYC_DRAC_GATE_MPS2 and cyc_drac_p95 >= CYC_DRAC_GATE_MPS2) else 0
    )
    total_gates = 8
    passed_count = max(0, total_gates - n_failed_gates)
    status = GateStatus.VALID_PASS if len(failed) == 0 else GateStatus.VALID_FAIL
    return Stage3GateReport(
        passed=(status is GateStatus.VALID_PASS),
        passed_count=passed_count,
        total_gates=total_gates,
        failed_reasons=tuple(failed),
        metrics=metrics,
        status=status,
        invalid_reasons=(),
    )


def compute_composite_selection_score(
    eval_summary: Mapping[str, Any],
    *,
    expected_episodes: int | None = None,
) -> tuple[tuple[int, float] | None, Stage3GateReport]:
    """Compute lexicographic model-selection key ``(int(feasible), composite_score)``.

    Note on reward coupling: ``composite_score`` includes ``mean_av_return`` alongside
    efficiency and safety penalty terms. It is a shared checkpoint-selection criterion valid
    for cross-arm comparison when all RL arms use identical reward weights (not a purely
    reward-independent external metric).

    Returns ``(None, report)`` whenever ``eval_summary`` is ``INVALID_DATA`` or has a missing /
    non-finite ``mean_av_return`` so corrupt evaluations can NEVER win model selection.
    """
    report = check_stage3_gates(eval_summary, expected_episodes=expected_episodes)
    if report.status is GateStatus.INVALID_DATA:
        return None, report

    ret_invalid: list[str] = []
    ret = _extract_required_finite(
        eval_summary,
        "mean_av_return",
        invalid_reasons=ret_invalid,
    )
    if ret_invalid:
        merged_invalid = tuple(ret_invalid)
        return (
            None,
            Stage3GateReport(
                passed=False,
                passed_count=0,
                total_gates=report.total_gates,
                failed_reasons=merged_invalid,
                metrics=dict(report.metrics),
                status=GateStatus.INVALID_DATA,
                invalid_reasons=merged_invalid,
            ),
        )

    m = report.metrics
    pass_shortfall = max(0.0, AV_PASS_GATE_PCT - m["av_pass"])
    to_excess = max(0.0, m["timeout"] - AV_TIMEOUT_GATE_PCT)
    inj_excess = max(0.0, m["in_junc_stop"] - IN_JUNC_STOP_GATE_S)
    cycttc_excess = max(0.0, m["cyc_ttc_risk"] - CYC_TTC_RISK_GATE_PCT)
    av_motor_excess = max(0.0, m["av_motor_per_100"] - AV_MOTOR_PER_100_GATE)
    cyc_drac_excess = max(0.0, m["cyc_drac_mean"] - CYC_DRAC_GATE_MPS2) + max(
        0.0, m["cyc_drac_p95"] - CYC_DRAC_GATE_MPS2
    )
    composite = float(
        ret
        + 0.25 * m["av_pass"]
        - 2.50 * m["cyc_coll"]
        - 2.00 * av_motor_excess
        - 2.00 * m["gridlock"]
        - 0.30 * m["timeout"]
        - 0.50 * pass_shortfall
        - 0.50 * to_excess
        - 0.80 * inj_excess
        - 0.80 * cycttc_excess
        - 2.00 * cyc_drac_excess
    )
    if not math.isfinite(composite):
        inv = ("non-finite composite selection score",)
        return (
            None,
            Stage3GateReport(
                passed=False,
                passed_count=0,
                total_gates=report.total_gates,
                failed_reasons=inv,
                metrics=dict(report.metrics),
                status=GateStatus.INVALID_DATA,
                invalid_reasons=inv,
            ),
        )
    return (1 if report.passed else 0, composite), report
