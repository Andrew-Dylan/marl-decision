"""Mechanically enforceable experiment protocol guards and Stage-3 gate checks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class ExperimentSplit(str, Enum):
    """Typed CLI split enum enforcing Screening vs. Confirmation seed separation."""

    SCREENING = "screening"
    CONFIRM = "confirm"


SCREENING_TRAIN_SEEDS: frozenset[int] = frozenset({1000, 1001, 1002})
CONFIRM_TRAIN_SEEDS: frozenset[int] = frozenset({0, 1, 2})
SCREENING_EVAL_SEEDS: frozenset[int] = frozenset({1000, 2000})
CONFIRM_EVAL_SEEDS: frozenset[int] = frozenset({0, 2000})

# Frozen Stage-3 hard-exit gate thresholds (shared across training & paper tables).
AV_MOTOR_PER_100_GATE: float = 1.0
AV_PASS_GATE_PCT: float = 90.0
AV_TIMEOUT_GATE_PCT: float = 32.0
IN_JUNC_STOP_GATE_S: float = 5.0
CYC_TTC3_GATE_PCT: float = 7.0
CYC_DRAC_GATE_MPS2: float = 8.0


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
    """Enforce anti-leakage seed, episode-count & OOD rules during evaluation."""
    sp = _coerce_split(split)
    if sp is None:
        return
    s = int(seed)
    ep = int(episodes)
    if sp is ExperimentSplit.SCREENING:
        if _is_ood_env(env_config_path):
            raise ValueError(
                f"Protocol violation (--split screening): evaluating on OOD env '{env_config_path}' "
                "is forbidden during screening (prevents OOD leakage)."
            )
        if s not in SCREENING_EVAL_SEEDS:
            raise ValueError(
                f"Protocol violation (--split screening): eval --seed={s} not in allowed screening eval seeds "
                f"{sorted(SCREENING_EVAL_SEEDS)} (Confirmation seed=0 is off-limits during tuning)."
            )
    elif sp is ExperimentSplit.CONFIRM:
        if ep != 100:
            raise ValueError(
                f"Protocol violation (--split confirm): official confirmation eval requires --episodes 100 (got {ep})."
            )
        if s not in CONFIRM_EVAL_SEEDS:
            raise ValueError(
                f"Protocol violation (--split confirm): eval --seed={s} not in allowed confirmation eval seeds "
                f"{sorted(CONFIRM_EVAL_SEEDS)}."
            )


@dataclass(frozen=True)
class Stage3GateReport:
    """Structured result of evaluating all 8 frozen Stage-3 hard gates."""

    passed: bool
    passed_count: int
    total_gates: int
    failed_reasons: tuple[str, ...]
    metrics: dict[str, float]


def check_stage3_gates(eval_summary: Mapping[str, Any]) -> Stage3GateReport:
    """Validate an aggregated evaluation summary against all 8 Stage-3 hard gates.

    Gates:
    1. CycC == 0.0%
    2. AVMotor (av_av + av_hdv) <= 1 / 100 episodes
    3. Gridlock == 0.0%
    4. AVPass >= 90.0%
    5. Timeout <= 32.0%
    6. InJStop <= 5.0 s
    7. CycTTC<3s <= 7.0%
    8. CycDRAC mean < 8.0 m/s^2 AND CycDRAC p95 < 8.0 m/s^2
    """
    cyc_coll = float(eval_summary.get("cyclist_collision_rate_pct", {}).get("mean") or 0.0)
    gridlock = float(eval_summary.get("gridlock_rate_pct", {}).get("mean") or 0.0)
    av_pass = float(eval_summary.get("av_passing_rate_pct", {}).get("mean") or 0.0)
    timeout = float(eval_summary.get("av_timeout_rate_pct", {}).get("mean") or 0.0)
    in_junc_stop = float(eval_summary.get("av_in_junction_stop_time_s", {}).get("mean") or 0.0)
    cyc_ttc3 = float(eval_summary.get("av_cyclist_ttc_risk_rate_pct", {}).get("mean") or 0.0)

    drac_stat = eval_summary.get("av_cyclist_max_drac_mps2", {})
    cyc_drac_mean = float(drac_stat.get("mean") or 0.0) if isinstance(drac_stat, Mapping) else 0.0
    cyc_drac_p95_raw = drac_stat.get("p95") if isinstance(drac_stat, Mapping) else None
    missing_p95 = cyc_drac_p95_raw is None
    cyc_drac_p95 = float(cyc_drac_p95_raw) if not missing_p95 else float("inf")

    n_eps = int(eval_summary.get("av_passing_rate_pct", {}).get("count") or 0)
    pair_totals = eval_summary.get("collision_pair_totals")
    missing_pairs = not isinstance(pair_totals, Mapping)
    if missing_pairs:
        av_motor_count = float("inf")
        av_motor_per_100 = float("inf")
    else:
        av_motor_count = float(pair_totals.get("av_av", 0) or 0) + float(
            pair_totals.get("av_hdv", 0) or 0
        )
        av_motor_per_100 = (
            100.0 * av_motor_count / float(n_eps) if n_eps > 0 else av_motor_count
        )

    failed: list[str] = []
    if cyc_coll > 1e-9:
        failed.append(f"CycC={cyc_coll:.2f}%>0%")
    if missing_pairs:
        failed.append("missing collision_pair_totals")
    elif av_motor_per_100 > AV_MOTOR_PER_100_GATE + 1e-9:
        failed.append(f"AVMotor={int(av_motor_count)}/{n_eps or 100}>1/100")
    if gridlock > 1e-9:
        failed.append(f"Gridlock={gridlock:.2f}%>0%")
    if av_pass < AV_PASS_GATE_PCT - 1e-9:
        failed.append(f"AVPass={av_pass:.2f}%<{AV_PASS_GATE_PCT:g}%")
    if timeout > AV_TIMEOUT_GATE_PCT + 1e-9:
        failed.append(f"TO={timeout:.1f}%>{AV_TIMEOUT_GATE_PCT:g}%")
    if in_junc_stop > IN_JUNC_STOP_GATE_S + 1e-9:
        failed.append(f"InJStop={in_junc_stop:.2f}s>{IN_JUNC_STOP_GATE_S:g}s")
    if cyc_ttc3 > CYC_TTC3_GATE_PCT + 1e-9:
        failed.append(f"CycTTC3={cyc_ttc3:.2f}%>{CYC_TTC3_GATE_PCT:g}%")
    drac_bad = (
        missing_p95
        or cyc_drac_mean >= CYC_DRAC_GATE_MPS2
        or cyc_drac_p95 >= CYC_DRAC_GATE_MPS2
    )
    if drac_bad:
        p95_str = "missing" if missing_p95 else f"{cyc_drac_p95:.2f}"
        failed.append(f"CycDRAC={cyc_drac_mean:.2f}/{p95_str}>={CYC_DRAC_GATE_MPS2:g}")

    total_gates = 8
    passed_count = total_gates - len(failed)
    return Stage3GateReport(
        passed=(len(failed) == 0),
        passed_count=passed_count,
        total_gates=total_gates,
        failed_reasons=tuple(failed),
        metrics={
            "cyc_coll": cyc_coll,
            "av_motor_count": av_motor_count,
            "av_motor_per_100": av_motor_per_100,
            "gridlock": gridlock,
            "av_pass": av_pass,
            "timeout": timeout,
            "in_junc_stop": in_junc_stop,
            "cyc_ttc3": cyc_ttc3,
            "cyc_drac_mean": cyc_drac_mean,
            "cyc_drac_p95": cyc_drac_p95,
        },
    )
