"""Phase 1 entrypoint: evaluate Random / IDM baselines and report safety metrics."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import copy
from dataclasses import asdict
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marl_decision.algos.ppo import CheckpointPolicy
from marl_decision.baselines.idm_policy import IDMPolicy
from marl_decision.baselines.occluded_idm_policy import OccludedIDMPolicy
from marl_decision.baselines.random_policy import RandomPolicy
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.visibility import (
    POLAR_BELIEF_DIM,
    compute_cyclist_visibility_prepared,
    compute_polar_hidden_belief_target,
    prepare_occluders,
)
from marl_decision.provenance import (
    build_eval_config_obj,
    build_experiment_manifest,
    compute_config_hash,
    extract_algo_signature,
)
from marl_decision.utils.config import load_config
from marl_decision.utils.progress import ProgressBar


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Random or SUMO/IDM baseline policies on AVCyclistParallelEnv."
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default="configs/env/south_9a.yaml",
        help="Path to environment YAML configuration file.",
    )
    parser.add_argument(
        "--policy",
        type=str,
        choices=("random", "idm", "occluded_idm", "checkpoint"),
        default="idm",
        help="Policy to evaluate ('random', 'idm', 'occluded_idm', or 'checkpoint').",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained .pt checkpoint (required when --policy checkpoint).",
    )
    parser.add_argument(
        "--allow-slot-order-change",
        action="store_true",
        help="Explicitly evaluate a checkpoint with another actor cyclist order. "
             "All other layout fields, including the shield selection, must match.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample stochastically from checkpoint policy instead of deterministic argmax.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=("traci", "libsumo"),
        default=None,
        help="Override SUMO backend ('traci' or 'libsumo').",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of evaluation episodes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed (episode i uses seed + i).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch SUMO GUI (requires traci backend).",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=80,
        help="Delay in ms per simulation step when --gui is enabled (0 = max speed).",
    )
    parser.add_argument(
        "--wait-start",
        action="store_true",
        help="Open SUMO-GUI paused until you click Play (requires --gui).",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep SUMO-GUI open after episode ends and wait for Enter before closing.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional override for scenario.max_steps.",
    )
    parser.add_argument(
        "--drain-cyclists",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Advance SUMO after AVs finish so remaining cyclists can complete their routes "
            "for unbiased cyclist passing rate & speed (default: True; pass --no-drain-cyclists to disable)."
        ),
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save per-episode and aggregated metrics as JSON.",
    )
    parser.add_argument(
        "--training-seed",
        type=int,
        default=None,
        help="Optional training seed provenance tag recorded in output JSON manifest.",
    )
    parser.add_argument(
        "--export-xai-json",
        type=str,
        default=None,
        help="Optional path to export per-step ante-hoc XAI traces (belief, attention, shield masks).",
    )
    parser.add_argument(
        "--xai-max-frames",
        type=int,
        default=2000,
        help="Max XAI frames exported to --export-xai-json (0 = unlimited).",
    )
    parser.add_argument(
        "--shield-motor-gating",
        type=str,
        choices=("auto", "true", "false"),
        default="auto",
        help="Optional override for PreSamplingShield motor-vehicle longitudinal gating ('auto' uses checkpoint config).",
    )
    parser.add_argument(
        "--no-shield",
        dest="use_shield_override",
        action="store_false",
        default=None,
        help="Disable PreSamplingShield when evaluating a checkpoint policy (BC-only / unshielded eval).",
    )
    parser.add_argument(
        "--show-episodes",
        action="store_true",
        help="Print the full per-episode table instead of a compact single-line progress bar.",
    )
    parser.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        default=True,
        help="Disable the live progress bar.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=("screening", "regression", "confirm"),
        default=None,
        help=(
            "Optional anti-leakage protocol split guard ('screening' guards 1000..1099; "
            "'regression' guards 2000..2099 dev-regression; 'confirm' enforces untouched 3000..3099, 100 ep)."
        ),
    )
    parser.add_argument(
        "--phase1-events",
        action="store_true",
        help=(
            "Attach read-only Phase 1 side-channel observer in the same closed-loop run to export "
            "event-level PET (main/drain/cross_phase), decoupled TTC (<2s/<3s), substep P99/near-junction "
            "jerk, post-clearance launch delay, g/G exposure/missed-selection, and completeness invariants."
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of parallel spawn worker processes for headless evaluation (>1 isolates libsumo per worker).",
    )
    return parser.parse_args(argv)


def _format_mean_std(values: Sequence[float], precision: int = 2, suffix: str = "") -> str:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return "N/A"
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    return f"{mean:.{precision}f} ± {std:.{precision}f}{suffix}"


def _format_min_ttc(val: float) -> str:
    if not math.isfinite(val):
        return "inf"
    return f"{val:.2f}"


def aggregate_metrics(episode_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean/std summary statistics across episodes."""
    if not episode_records:
        return {}

    def _stats(vals: Sequence[float]) -> dict[str, float | int | None]:
        arr = np.asarray(vals, dtype=np.float64)
        if arr.size == 0:
            return {"mean": None, "std": None, "min": None, "max": None, "p50": None, "p95": None, "count": 0}
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "count": int(arr.size),
        }

    collision_rate = [100.0 if r["collision_occurred"] else 0.0 for r in episode_records]
    cyclist_collision_rate = [
        100.0 if r["cyclist_collision_occurred"] else 0.0 for r in episode_records
    ]
    finite_ttcs = [float(r["min_ttc"]) for r in episode_records if math.isfinite(float(r["min_ttc"]))]
    ttc_risk_rate = [100.0 * float(r["ttc_risk_rate"]) for r in episode_records]
    finite_cyc_ttcs = [
        float(r["av_cyclist_min_ttc"])
        for r in episode_records
        if "av_cyclist_min_ttc" in r and math.isfinite(float(r["av_cyclist_min_ttc"]))
    ]
    av_cyclist_ttc_risk_rate = [
        100.0 * float(r.get("av_cyclist_ttc_risk_rate", 0.0)) for r in episode_records
    ]
    av_spawned = [float(r.get("av_spawned", 0)) for r in episode_records]
    av_spawn_rate = [
        100.0 * float(r["av_spawn_rate"])
        if "av_spawn_rate" in r
        else (
            100.0 * float(r.get("av_spawned", 0)) / float(r["num_avs"])
            if float(r.get("num_avs", 0)) > 0
            else 0.0
        )
        for r in episode_records
    ]
    av_passing_rate = [100.0 * float(r["av_passing_rate"]) for r in episode_records]
    cyclist_passing_rate = [100.0 * float(r["cyclist_passing_rate"]) for r in episode_records]
    av_mean_speed = [float(r["av_mean_speed"]) for r in episode_records]
    cyclist_mean_speed = [float(r["cyclist_mean_speed"]) for r in episode_records]
    av_mean_stop_time = [float(r.get("av_mean_stop_time", 0.0)) for r in episode_records]
    av_timeout_rate = [100.0 if r.get("av_timeout", False) else 0.0 for r in episode_records]
    cyclist_drain_censored_rate = [
        100.0 if r.get("cyclist_drain_censored", False) else 0.0 for r in episode_records
    ]
    gridlock_rate = [100.0 if r.get("gridlock", False) else 0.0 for r in episode_records]
    valid_records = [r for r in episode_records if not r.get("gridlock", False)]
    valid_av_passing_rate = [100.0 * float(r["av_passing_rate"]) for r in valid_records]
    valid_cyclist_passing_rate = [100.0 * float(r["cyclist_passing_rate"]) for r in valid_records]
    mean_inference_ms = [float(r.get("mean_inference_ms", 0.0)) for r in episode_records]
    max_connector_queue = [float(r["max_connector_queue"]) for r in episode_records]
    total_collisions = [float(r["total_collisions"]) for r in episode_records]
    cyclist_collisions = [float(r["cyclist_collisions"]) for r in episode_records]
    drain_ho_av_cyc = [
        float(r.get("drain_handed_over_av_cyclist", 0)) for r in episode_records
    ]
    drain_ho_av_motor = [
        float(r.get("drain_handed_over_av_motor", 0)) for r in episode_records
    ]
    drain_ho_av_cyc_total = int(
        sum(int(r.get("drain_handed_over_av_cyclist", 0)) for r in episode_records)
    )
    drain_ho_av_motor_total = int(
        sum(int(r.get("drain_handed_over_av_motor", 0)) for r in episode_records)
    )
    mean_return = [float(r["mean_av_return"]) for r in episode_records]
    blind_substeps = [float(r.get("occluded_idm_blind_substeps", 0.0)) for r in episode_records]
    max_drac = [float(r.get("max_drac", 0.0)) for r in episode_records]
    av_cyc_max_drac = [float(r.get("av_cyclist_max_drac", 0.0)) for r in episode_records]
    drac_risk_rate = [100.0 * float(r.get("drac_risk_rate", 0.0)) for r in episode_records]
    shield_interv_rate = [
        100.0 * float(r.get("shield_intervention_rate", 0.0)) for r in episode_records
    ]
    nominal_blocked_rate = [
        100.0 * float(r.get("nominal_action_blocked_rate", r.get("shield_intervention_rate", 0.0)))
        for r in episode_records
    ]
    det_changed_rate = [
        100.0 * float(r.get("deterministic_action_changed_rate", 0.0))
        for r in episode_records
    ]
    admissible_changed_rate = [
        100.0 * float(r.get("admissible_action_changed_rate", 0.0))
        for r in episode_records
    ]
    active_decision_count_total = int(
        sum(int(r.get("active_decision_count", 0)) for r in episode_records)
    )
    nominal_blocked_count_total = int(
        sum(int(r.get("nominal_blocked_count", 0)) for r in episode_records)
    )
    decision_changed_count_total = int(
        sum(int(r.get("decision_changed_count", 0)) for r in episode_records)
    )
    admissible_changed_count_total = int(
        sum(int(r.get("admissible_changed_count", 0)) for r in episode_records)
    )
    split_rate_keys = (
        "safety_intervention_rate",
        "recovery_override_rate",
        "safety_action_changed_rate",
        "recovery_action_changed_rate",
    )
    split_count_keys = (
        "safety_blocked_count",
        "recovery_blocked_count",
        "safety_changed_count",
        "recovery_changed_count",
    )
    parent_count_keys = (
        "nominal_blocked_count",
        "decision_changed_count",
        "admissible_changed_count",
    )

    def _ep_tag(idx: int, rec: dict[str, Any]) -> str:
        return f"index={idx}, episode={rec.get('episode')}, seed={rec.get('seed')}"

    def _check_schema_group(keys: tuple[str, ...], group_name: str) -> bool:
        full_count = 0
        none_count = 0
        partial_eps: list[str] = []
        for idx, rec in enumerate(episode_records):
            present = [k for k in keys if rec.get(k) is not None]
            if len(present) == len(keys):
                full_count += 1
            elif len(present) == 0:
                none_count += 1
            else:
                missing = [k for k in keys if rec.get(k) is None]
                partial_eps.append(f"{_ep_tag(idx, rec)} missing={missing}")
        if partial_eps:
            raise ValueError(
                f"Incomplete {group_name} schema in episode_records: " + "; ".join(partial_eps)
            )
        if full_count == len(episode_records):
            return True
        if none_count == len(episode_records):
            return False
        raise ValueError(
            f"Mixed {group_name} schema in episode_records: "
            f"{full_count}/{len(episode_records)} episodes have split keys and "
            f"{none_count}/{len(episode_records)} do not."
        )

    has_split_rates = _check_schema_group(split_rate_keys, "safety/recovery split rate")
    has_split_counts = _check_schema_group(split_count_keys, "safety/recovery split count")

    # M3 safety internalization core (5 fields) and target divergence (4 fields) schema checks.
    # Presence is checked by key membership because unavailable / empty-safe-set rates are legitimately None.
    m3_core_keys = (
        "safety_diag_available",
        "raw_unsafe_prob_mass",
        "autonomous_safe_selection_rate",
        "safety_nonempty_decision_count",
        "safety_empty_decision_count",
    )
    m3_div_keys = (
        "m3_target_divergence_count",
        "m3_target_divergence_rate",
        "recovery_excluded_prob_mass",
        "recovery_excluded_prob_mass_on_divergent",
    )

    def _check_key_presence_group(keys: tuple[str, ...], group_name: str) -> bool:
        full_count = 0
        none_count = 0
        partial_eps: list[str] = []
        for idx, rec in enumerate(episode_records):
            present = [k for k in keys if k in rec]
            if len(present) == len(keys):
                full_count += 1
            elif len(present) == 0:
                none_count += 1
            else:
                missing = [k for k in keys if k not in rec]
                partial_eps.append(f"{_ep_tag(idx, rec)} missing={missing}")
        if partial_eps:
            raise ValueError(
                f"Incomplete {group_name} schema in episode_records: " + "; ".join(partial_eps)
            )
        if full_count == len(episode_records):
            return True
        if none_count == len(episode_records):
            return False
        raise ValueError(
            f"Mixed {group_name} schema in episode_records: "
            f"{full_count}/{len(episode_records)} episodes have keys and "
            f"{none_count}/{len(episode_records)} do not."
        )

    def _is_nonneg_int_val(val: Any) -> bool:
        return isinstance(val, int) and (not isinstance(val, bool)) and val >= 0

    def _is_unit_prob(val: Any) -> bool:
        if val is None or isinstance(val, bool):
            return False
        try:
            f = float(val)
        except (TypeError, ValueError):
            return False
        return math.isfinite(f) and (-1e-6 <= f <= 1.0 + 1e-6)

    has_m3_core = _check_key_presence_group(m3_core_keys, "M3 safety internalization")
    has_m3_div = _check_key_presence_group(m3_div_keys, "M3 target divergence")
    if has_m3_div and not has_m3_core:
        raise ValueError(
            "M3 target divergence keys present without M3 safety internalization core keys."
        )

    m3_diag_available_agg: bool | None
    m3_nonempty_total: int | None
    m3_empty_total: int | None
    m3_pooled_raw_unsafe: float | None
    m3_pooled_auto_safe: float | None
    m3_ep_raw_unsafe: list[float] = []
    m3_ep_auto_safe: list[float] = []

    if has_m3_core:
        ne_sum = 0
        em_sum = 0
        du_weighted_sum = 0.0
        as_weighted_sum = 0.0
        any_diag_avail = False
        for idx, rec in enumerate(episode_records):
            avail = rec["safety_diag_available"]
            if not isinstance(avail, bool):
                raise ValueError(
                    f"Invalid safety_diag_available={avail!r} in episode {_ep_tag(idx, rec)}."
                )
            ne_cnt = rec["safety_nonempty_decision_count"]
            em_cnt = rec["safety_empty_decision_count"]
            if not _is_nonneg_int_val(ne_cnt) or not _is_nonneg_int_val(em_cnt):
                raise ValueError(
                    f"Invalid M3 decision counts in episode {_ep_tag(idx, rec)}: "
                    f"nonempty={ne_cnt!r}, empty={em_cnt!r}."
                )
            du_val = rec["raw_unsafe_prob_mass"]
            as_val = rec["autonomous_safe_selection_rate"]
            if not avail:
                if ne_cnt != 0 or em_cnt != 0 or du_val is not None or as_val is not None:
                    raise ValueError(
                        f"Inconsistent unavailable M3 diagnostics in episode {_ep_tag(idx, rec)}: "
                        f"avail=False with nonempty={ne_cnt}, empty={em_cnt}, "
                        f"raw_unsafe={du_val!r}, auto_safe={as_val!r}."
                    )
            else:
                any_diag_avail = True
                if ne_cnt == 0:
                    if du_val is not None or as_val is not None:
                        raise ValueError(
                            f"Non-None M3 rate with zero nonempty decisions in episode {_ep_tag(idx, rec)}: "
                            f"raw_unsafe={du_val!r}, auto_safe={as_val!r}."
                        )
                else:
                    if not _is_unit_prob(du_val) or not _is_unit_prob(as_val):
                        raise ValueError(
                            f"Invalid M3 rates for positive nonempty={ne_cnt} in episode {_ep_tag(idx, rec)}: "
                            f"raw_unsafe={du_val!r}, auto_safe={as_val!r}."
                        )
                    du_f = float(du_val)
                    as_f = float(as_val)
                    m3_ep_raw_unsafe.append(du_f)
                    m3_ep_auto_safe.append(as_f)
                    du_weighted_sum += du_f * float(ne_cnt)
                    as_weighted_sum += as_f * float(ne_cnt)
            ne_sum += int(ne_cnt)
            em_sum += int(em_cnt)
        m3_diag_available_agg = bool(any_diag_avail)
        m3_nonempty_total = int(ne_sum)
        m3_empty_total = int(em_sum)
        if ne_sum > 0:
            m3_pooled_raw_unsafe = float(du_weighted_sum / float(ne_sum))
            m3_pooled_auto_safe = float(as_weighted_sum / float(ne_sum))
        else:
            m3_pooled_raw_unsafe = None
            m3_pooled_auto_safe = None
    else:
        m3_diag_available_agg = None
        m3_nonempty_total = None
        m3_empty_total = None
        m3_pooled_raw_unsafe = None
        m3_pooled_auto_safe = None

    m3_div_total: int | None
    m3_pooled_div_rate: float | None
    m3_pooled_rec_excl_mass: float | None
    m3_pooled_rec_excl_mass_on_div: float | None
    m3_ep_div_rate: list[float] = []
    m3_ep_rec_excl_mass: list[float] = []
    m3_ep_rec_excl_mass_on_div: list[float] = []

    if has_m3_div:
        assert m3_nonempty_total is not None
        div_sum = 0
        mr_weighted_sum = 0.0
        mr_div_weighted_sum = 0.0
        for idx, rec in enumerate(episode_records):
            ne_cnt = int(rec["safety_nonempty_decision_count"])
            div_cnt = rec["m3_target_divergence_count"]
            if not _is_nonneg_int_val(div_cnt) or int(div_cnt) > ne_cnt:
                raise ValueError(
                    f"Invalid m3_target_divergence_count={div_cnt!r} vs nonempty={ne_cnt} "
                    f"in episode {_ep_tag(idx, rec)}."
                )
            div_i = int(div_cnt)
            div_rate = rec["m3_target_divergence_rate"]
            mr_val = rec["recovery_excluded_prob_mass"]
            mr_div_val = rec["recovery_excluded_prob_mass_on_divergent"]
            if ne_cnt == 0:
                if div_rate is not None or mr_val is not None or mr_div_val is not None:
                    raise ValueError(
                        f"Non-None M3 divergence metric with zero nonempty decisions in episode {_ep_tag(idx, rec)}."
                    )
            else:
                if not _is_unit_prob(div_rate) or not _is_unit_prob(mr_val):
                    raise ValueError(
                        f"Invalid M3 divergence rates in episode {_ep_tag(idx, rec)}: "
                        f"div_rate={div_rate!r}, mr={mr_val!r}."
                    )
                expected_div_rate = float(div_i) / float(ne_cnt)
                if abs(float(div_rate) - expected_div_rate) > 1e-6:
                    raise ValueError(
                        f"Inconsistent m3_target_divergence_rate={float(div_rate):.8f} != "
                        f"{div_i}/{ne_cnt} in episode {_ep_tag(idx, rec)}."
                    )
                m3_ep_div_rate.append(float(div_rate))
                m3_ep_rec_excl_mass.append(float(mr_val))
                mr_weighted_sum += float(mr_val) * float(ne_cnt)
                if div_i == 0:
                    if mr_div_val is not None:
                        raise ValueError(
                            f"Non-None recovery_excluded_prob_mass_on_divergent with div_cnt=0 "
                            f"in episode {_ep_tag(idx, rec)}."
                        )
                    if float(mr_val) > 1e-6:
                        raise ValueError(
                            f"Positive recovery_excluded_prob_mass={float(mr_val):.6f} with div_cnt=0 "
                            f"in episode {_ep_tag(idx, rec)}."
                        )
                else:
                    if not _is_unit_prob(mr_div_val):
                        raise ValueError(
                            f"Invalid recovery_excluded_prob_mass_on_divergent={mr_div_val!r} "
                            f"with div_cnt={div_i} in episode {_ep_tag(idx, rec)}."
                        )
                    if abs(float(mr_val) * float(ne_cnt) - float(mr_div_val) * float(div_i)) > 1e-4:
                        raise ValueError(
                            f"Inconsistent recovery_excluded_prob_mass={float(mr_val):.6f} * {ne_cnt} "
                            f"!= on_divergent={float(mr_div_val):.6f} * {div_i} "
                            f"in episode {_ep_tag(idx, rec)}."
                        )
                    m3_ep_rec_excl_mass_on_div.append(float(mr_div_val))
                    mr_div_weighted_sum += float(mr_div_val) * float(div_i)
            div_sum += div_i
        m3_div_total = int(div_sum)
        if m3_nonempty_total > 0:
            m3_pooled_div_rate = float(div_sum) / float(m3_nonempty_total)
            m3_pooled_rec_excl_mass = float(mr_weighted_sum / float(m3_nonempty_total))
        else:
            m3_pooled_div_rate = None
            m3_pooled_rec_excl_mass = None
        if div_sum > 0:
            m3_pooled_rec_excl_mass_on_div = float(mr_div_weighted_sum / float(div_sum))
        else:
            m3_pooled_rec_excl_mass_on_div = None
    else:
        m3_div_total = None
        m3_pooled_div_rate = None
        m3_pooled_rec_excl_mass = None
        m3_pooled_rec_excl_mass_on_div = None

    # Main vs drain explicit phase-boundary fields (backward-compatible with legacy JSONs).
    phase_boundary_keys = (
        "drain_enabled",
        "main_total_substeps",
        "drain_substeps",
        "main_total_collisions",
        "main_cyclist_collisions",
        "drain_only_collisions",
        "main_gridlock",
        "drain_gridlock",
        "main_cyclist_passing_rate",
    )
    has_phase_boundary = _check_key_presence_group(phase_boundary_keys, "main/drain phase boundary")
    if has_phase_boundary:
        main_gridlock_rate = [100.0 if r["main_gridlock"] else 0.0 for r in episode_records]
        drain_gridlock_rate = [100.0 if r["drain_gridlock"] else 0.0 for r in episode_records]
        main_cyc_pass_rate = [100.0 * float(r["main_cyclist_passing_rate"]) for r in episode_records]
        main_total_substeps_total: int | None = int(
            sum(int(r["main_total_substeps"]) for r in episode_records)
        )
        drain_substeps_total: int | None = int(
            sum(int(r["drain_substeps"]) for r in episode_records)
        )
        main_total_collisions_total: int | None = int(
            sum(int(r["main_total_collisions"]) for r in episode_records)
        )
        main_cyclist_collisions_total: int | None = int(
            sum(int(r["main_cyclist_collisions"]) for r in episode_records)
        )
        drain_only_collisions_total: int | None = int(
            sum(int(r["drain_only_collisions"]) for r in episode_records)
        )
    else:
        main_gridlock_rate = []
        drain_gridlock_rate = []
        main_cyc_pass_rate = []
        main_total_substeps_total = None
        drain_substeps_total = None
        main_total_collisions_total = None
        main_cyclist_collisions_total = None
        drain_only_collisions_total = None

    legacy_ttc_thresholds = {
        round(float(r["legacy_ttc_threshold_s"]), 6)
        for r in episode_records
        if "legacy_ttc_threshold_s" in r and r["legacy_ttc_threshold_s"] is not None
    }
    legacy_ttc_threshold_agg: float | None = (
        next(iter(legacy_ttc_thresholds)) if len(legacy_ttc_thresholds) == 1 else None
    )

    if has_split_rates:
        safety_interv_rate = [
            100.0 * float(r["safety_intervention_rate"]) for r in episode_records
        ]
        recovery_override_rate = [
            100.0 * float(r["recovery_override_rate"]) for r in episode_records
        ]
        safety_changed_rate = [
            100.0 * float(r["safety_action_changed_rate"]) for r in episode_records
        ]
        recovery_changed_rate = [
            100.0 * float(r["recovery_action_changed_rate"]) for r in episode_records
        ]
    else:
        safety_interv_rate = []
        recovery_override_rate = []
        safety_changed_rate = []
        recovery_changed_rate = []

    safety_blocked_count_total: int | None
    recovery_blocked_count_total: int | None
    safety_changed_count_total: int | None
    recovery_changed_count_total: int | None
    if has_split_counts:
        for idx, rec in enumerate(episode_records):
            missing_parent = [k for k in parent_count_keys if rec.get(k) is None]
            if missing_parent:
                raise ValueError(
                    f"Missing parent count keys for split consistency check in episode "
                    f"{_ep_tag(idx, rec)}: {missing_parent}"
                )
            nom_blk = int(rec["nominal_blocked_count"])
            saf_blk = int(rec["safety_blocked_count"])
            rec_blk = int(rec["recovery_blocked_count"])
            if nom_blk != saf_blk + rec_blk:
                raise ValueError(
                    f"Inconsistent blocked counts in episode {_ep_tag(idx, rec)}: "
                    f"nominal_blocked_count={nom_blk} != "
                    f"safety_blocked_count={saf_blk} + recovery_blocked_count={rec_blk}"
                )
            dec_chg = int(rec["decision_changed_count"])
            saf_chg = int(rec["safety_changed_count"])
            rec_chg = int(rec["recovery_changed_count"])
            adm_chg = int(rec["admissible_changed_count"])
            if dec_chg != saf_chg + rec_chg + adm_chg:
                raise ValueError(
                    f"Inconsistent changed counts in episode {_ep_tag(idx, rec)}: "
                    f"decision_changed_count={dec_chg} != "
                    f"safety_changed_count={saf_chg} + recovery_changed_count={rec_chg} "
                    f"+ admissible_changed_count={adm_chg}"
                )
        safety_blocked_count_total = int(
            sum(int(r["safety_blocked_count"]) for r in episode_records)
        )
        recovery_blocked_count_total = int(
            sum(int(r["recovery_blocked_count"]) for r in episode_records)
        )
        safety_changed_count_total = int(
            sum(int(r["safety_changed_count"]) for r in episode_records)
        )
        recovery_changed_count_total = int(
            sum(int(r["recovery_changed_count"]) for r in episode_records)
        )
        if nominal_blocked_count_total != safety_blocked_count_total + recovery_blocked_count_total:
            raise ValueError(
                f"Inconsistent aggregated blocked counts: "
                f"nominal_blocked_count={nominal_blocked_count_total} != "
                f"safety_blocked_count={safety_blocked_count_total} + "
                f"recovery_blocked_count={recovery_blocked_count_total}"
            )
        if (
            decision_changed_count_total
            != safety_changed_count_total + recovery_changed_count_total + admissible_changed_count_total
        ):
            raise ValueError(
                f"Inconsistent aggregated changed counts: "
                f"decision_changed_count={decision_changed_count_total} != "
                f"safety_changed_count={safety_changed_count_total} + "
                f"recovery_changed_count={recovery_changed_count_total} + "
                f"admissible_changed_count={admissible_changed_count_total}"
            )
    else:
        safety_blocked_count_total = None
        recovery_blocked_count_total = None
        safety_changed_count_total = None
        recovery_changed_count_total = None

    pooled_nom_blocked_pct = (
        100.0 * float(nominal_blocked_count_total) / float(active_decision_count_total)
        if active_decision_count_total > 0
        else 0.0
    )
    pooled_safety_blocked_pct: float | None
    pooled_recovery_override_pct: float | None
    if has_split_counts:
        assert safety_blocked_count_total is not None and recovery_blocked_count_total is not None
        pooled_safety_blocked_pct = (
            100.0 * float(safety_blocked_count_total) / float(active_decision_count_total)
            if active_decision_count_total > 0
            else 0.0
        )
        pooled_recovery_override_pct = (
            100.0 * float(recovery_blocked_count_total) / float(active_decision_count_total)
            if active_decision_count_total > 0
            else 0.0
        )
    else:
        pooled_safety_blocked_pct = None
        pooled_recovery_override_pct = None
    pooled_det_changed_pct = (
        100.0 * float(decision_changed_count_total) / float(active_decision_count_total)
        if active_decision_count_total > 0
        else 0.0
    )
    pooled_adm_changed_pct = (
        100.0 * float(admissible_changed_count_total) / float(active_decision_count_total)
        if active_decision_count_total > 0
        else 0.0
    )
    pooled_adm_among_changed_pct = (
        100.0 * float(admissible_changed_count_total) / float(decision_changed_count_total)
        if decision_changed_count_total > 0
        else 0.0
    )
    non_timeout_records = [r for r in episode_records if not r.get("av_timeout", False)]
    non_timeout_av_pass = [
        100.0 * float(r["av_passing_rate"]) for r in non_timeout_records
    ]
    av_in_junc_stop_time = [
        float(r.get("av_in_junction_stop_time", 0.0)) for r in episode_records
    ]
    av_stopline_stop_time = [
        float(r.get("av_stopline_stop_time", 0.0)) for r in episode_records
    ]
    finite_cyc_pets = [
        float(r["av_cyclist_min_pet"])
        for r in episode_records
        if "av_cyclist_min_pet" in r and math.isfinite(float(r["av_cyclist_min_pet"]))
    ]
    av_cyc_pet_ep_risk = [
        100.0 if r.get("av_cyclist_pet_risk_occurred", False) else 0.0
        for r in episode_records
    ]
    av_cyc_pet_ev_rate = [
        100.0 * float(r.get("av_cyclist_pet_below_1p5s_rate", 0.0))
        for r in episode_records
        if int(r.get("av_cyclist_pet_events", 0)) > 0
    ]
    av_cyc_pet_below_total = int(
        sum(int(r.get("av_cyclist_pet_below_1p5s_count", 0)) for r in episode_records)
    )
    av_cyc_pet_events_total = int(
        sum(int(r.get("av_cyclist_pet_events", 0)) for r in episode_records)
    )
    av_mean_abs_jerk = [float(r.get("av_mean_abs_jerk", 0.0)) for r in episode_records]
    av_p95_abs_jerk = [float(r.get("av_p95_abs_jerk", 0.0)) for r in episode_records]
    av_speed_std = [float(r.get("av_speed_std", 0.0)) for r in episode_records]
    pair_keys = (
        "av_av",
        "av_hdv",
        "av_cyclist",
        "hdv_hdv",
        "hdv_cyclist",
        "cyclist_cyclist",
        "other",
    )
    collision_pair_totals: dict[str, int] = {k: 0 for k in pair_keys}
    av_involved_coll_rate: list[float] = []
    for r in episode_records:
        pc = r.get("collision_pair_counts")
        if isinstance(pc, dict):
            for k in pair_keys:
                collision_pair_totals[k] += int(pc.get(k, 0))
            av_inv = int(pc.get("av_av", 0)) + int(pc.get("av_hdv", 0)) + int(pc.get("av_cyclist", 0))
            av_involved_coll_rate.append(100.0 if av_inv > 0 else 0.0)
        else:
            av_involved_coll_rate.append(100.0 if r.get("collision_occurred", False) else 0.0)

    max_drac_stats = _stats(max_drac)
    if max_drac:
        max_drac_stats["cap_share_pct"] = float(
            100.0 * sum(1 for v in max_drac if v >= 19.99) / len(max_drac)
        )
    else:
        max_drac_stats["cap_share_pct"] = None

    return {
        "av_spawned": _stats(av_spawned),
        "av_spawn_rate_pct": _stats(av_spawn_rate),
        "collision_rate_pct": _stats(collision_rate),
        "av_involved_collision_rate_pct": _stats(av_involved_coll_rate),
        "cyclist_collision_rate_pct": _stats(cyclist_collision_rate),
        "total_collisions": _stats(total_collisions),
        "cyclist_collisions": _stats(cyclist_collisions),
        "drain_handed_over_av_cyclist": _stats(drain_ho_av_cyc),
        "drain_handed_over_av_motor": _stats(drain_ho_av_motor),
        "drain_handed_over_av_cyclist_total": drain_ho_av_cyc_total,
        "drain_handed_over_av_motor_total": drain_ho_av_motor_total,
        "collision_pair_totals": collision_pair_totals,
        "min_ttc_s": _stats(finite_ttcs),
        "ttc_risk_rate_pct": _stats(ttc_risk_rate),
        "av_cyclist_min_ttc_s": _stats(finite_cyc_ttcs),
        "av_cyclist_ttc_risk_rate_pct": _stats(av_cyclist_ttc_risk_rate),
        "av_cyclist_min_pet_s": _stats(finite_cyc_pets),
        "av_cyclist_pet_below_1p5s_ep_pct": _stats(av_cyc_pet_ep_risk),
        "av_cyclist_pet_below_1p5s_event_rate_pct": _stats(av_cyc_pet_ev_rate),
        "av_cyclist_pet_below_1p5s_total": av_cyc_pet_below_total,
        "av_cyclist_pet_events_total": av_cyc_pet_events_total,
        "max_drac_mps2": max_drac_stats,
        "av_cyclist_max_drac_mps2": _stats(av_cyc_max_drac),
        "drac_risk_rate_pct": _stats(drac_risk_rate),
        "av_mean_abs_jerk_mps3": _stats(av_mean_abs_jerk),
        "av_p95_abs_jerk_mps3": _stats(av_p95_abs_jerk),
        "av_speed_std_mps": _stats(av_speed_std),
        "shield_intervention_rate_pct": _stats(shield_interv_rate),
        "safety_intervention_rate_pct": _stats(safety_interv_rate),
        "recovery_override_rate_pct": _stats(recovery_override_rate),
        "nominal_action_blocked_rate_pct": _stats(nominal_blocked_rate),
        "deterministic_action_changed_rate_pct": _stats(det_changed_rate),
        "safety_action_changed_rate_pct": _stats(safety_changed_rate),
        "recovery_action_changed_rate_pct": _stats(recovery_changed_rate),
        "admissible_action_changed_rate_pct": _stats(admissible_changed_rate),
        "active_decision_count": active_decision_count_total,
        "nominal_blocked_count": nominal_blocked_count_total,
        "safety_blocked_count": safety_blocked_count_total,
        "recovery_blocked_count": recovery_blocked_count_total,
        "decision_changed_count": decision_changed_count_total,
        "safety_changed_count": safety_changed_count_total,
        "recovery_changed_count": recovery_changed_count_total,
        "admissible_changed_count": admissible_changed_count_total,
        "pooled_nominal_action_blocked_rate_pct": pooled_nom_blocked_pct,
        "pooled_safety_intervention_rate_pct": pooled_safety_blocked_pct,
        "pooled_recovery_override_rate_pct": pooled_recovery_override_pct,
        "pooled_deterministic_action_changed_rate_pct": pooled_det_changed_pct,
        "pooled_admissible_action_changed_rate_pct": pooled_adm_changed_pct,
        "pooled_admissible_among_changed_pct": pooled_adm_among_changed_pct,
        "safety_diag_available": m3_diag_available_agg,
        "safety_nonempty_decision_count": m3_nonempty_total,
        "safety_empty_decision_count": m3_empty_total,
        "raw_unsafe_prob_mass": _stats(m3_ep_raw_unsafe),
        "autonomous_safe_selection_rate": _stats(m3_ep_auto_safe),
        "pooled_raw_unsafe_prob_mass": m3_pooled_raw_unsafe,
        "pooled_autonomous_safe_selection_rate": m3_pooled_auto_safe,
        "m3_target_divergence_count": m3_div_total,
        "m3_target_divergence_rate": _stats(m3_ep_div_rate),
        "pooled_m3_target_divergence_rate": m3_pooled_div_rate,
        "recovery_excluded_prob_mass": _stats(m3_ep_rec_excl_mass),
        "pooled_recovery_excluded_prob_mass": m3_pooled_rec_excl_mass,
        "recovery_excluded_prob_mass_on_divergent": _stats(m3_ep_rec_excl_mass_on_div),
        "pooled_recovery_excluded_prob_mass_on_divergent": m3_pooled_rec_excl_mass_on_div,
        "legacy_ttc_threshold_s": legacy_ttc_threshold_agg,
        "main_total_substeps_total": main_total_substeps_total,
        "drain_substeps_total": drain_substeps_total,
        "main_total_collisions_total": main_total_collisions_total,
        "main_cyclist_collisions_total": main_cyclist_collisions_total,
        "drain_only_collisions_total": drain_only_collisions_total,
        "main_gridlock_rate_pct": _stats(main_gridlock_rate),
        "drain_gridlock_rate_pct": _stats(drain_gridlock_rate),
        "main_cyclist_passing_rate_pct": _stats(main_cyc_pass_rate),
        "av_passing_rate_pct": _stats(av_passing_rate),
        "av_passing_rate_non_timeout_pct": _stats(non_timeout_av_pass),
        "cyclist_passing_rate_pct": _stats(cyclist_passing_rate),
        "av_mean_speed_mps": _stats(av_mean_speed),
        "cyclist_mean_speed_mps": _stats(cyclist_mean_speed),
        "av_mean_stop_time_s": _stats(av_mean_stop_time),
        "av_in_junction_stop_time_s": _stats(av_in_junc_stop_time),
        "av_stopline_stop_time_s": _stats(av_stopline_stop_time),
        "av_timeout_rate_pct": _stats(av_timeout_rate),
        "cyclist_drain_censored_pct": _stats(cyclist_drain_censored_rate),
        "gridlock_rate_pct": _stats(gridlock_rate),
        "valid_episode_count": len(valid_records),
        "non_timeout_episode_count": len(non_timeout_records),
        "av_passing_rate_valid_pct": _stats(valid_av_passing_rate),
        "cyclist_passing_rate_valid_pct": _stats(valid_cyclist_passing_rate),
        "mean_inference_ms": _stats(mean_inference_ms),
        "max_connector_queue": _stats(max_connector_queue),
        "mean_av_return": _stats(mean_return),
        "occluded_idm_blind_substeps": _stats(blind_substeps),
    }


def _collect_xai_context(
    env: AVCyclistParallelEnv,
    agent_id: str,
    *,
    belief_dim: int,
) -> dict[str, Any]:
    """Extract post-hoc ground-truth scene geometry/slot mapping for CALM-27 XAI visualization."""
    snap = env._last_snapshot
    if snap is None or agent_id not in snap.vehicles:
        return {}
    ego = snap.vehicles[agent_id]
    r_range = float(env.obs_config.perception_range)
    cyc_vclass = env.obs_config.cyclist_vclass
    prep = (
        prepare_occluders(snap.vehicles.values(), cyclist_vclass=cyc_vclass)
        if env.obs_config.cyclist_los_occlusion
        else ()
    )

    vis_cycs: list[tuple[float, str, dict[str, Any]]] = []
    occ_cycs: list[dict[str, Any]] = []
    veh_list: list[tuple[float, str, dict[str, Any]]] = []
    r_sq = r_range * r_range

    for vid, other in snap.vehicles.items():
        if vid == agent_id:
            continue
        dx = float(other.x) - float(ego.x)
        dy = float(other.y) - float(ego.y)
        if dx * dx + dy * dy > r_sq:
            continue
        dist = math.hypot(dx, dy)
        if other.vclass == cyc_vclass:
            if env.obs_config.cyclist_los_occlusion:
                vis = compute_cyclist_visibility_prepared(
                    ego,
                    other,
                    prep,
                    perception_range=r_range,
                    min_vis_ratio=float(env.obs_config.los_min_vis_ratio),
                    num_rays=int(env.obs_config.los_num_rays),
                )
                if vis.visible:
                    vis_cycs.append(
                        (
                            dist,
                            vid,
                            {
                                "id": vid,
                                "x": round(float(other.x), 3),
                                "y": round(float(other.y), 3),
                                "speed": round(float(other.speed), 3),
                                "vis_ratio": round(float(vis.vis_ratio), 3),
                                "primary_occluder_id": vis.primary_occluder_id,
                            },
                        )
                    )
                else:
                    occ_cycs.append(
                        {
                            "id": vid,
                            "x": round(float(other.x), 3),
                            "y": round(float(other.y), 3),
                            "speed": round(float(other.speed), 3),
                            "vis_ratio": round(float(vis.vis_ratio), 3),
                            "primary_occluder_id": vis.primary_occluder_id,
                        }
                    )
            else:
                vis_cycs.append(
                    (
                        dist,
                        vid,
                        {
                            "id": vid,
                            "x": round(float(other.x), 3),
                            "y": round(float(other.y), 3),
                            "speed": round(float(other.speed), 3),
                            "vis_ratio": 1.0,
                            "primary_occluder_id": None,
                        },
                    )
                )
        else:
            veh_list.append(
                (
                    dist,
                    vid,
                    {
                        "id": vid,
                        "x": round(float(other.x), 3),
                        "y": round(float(other.y), 3),
                        "speed": round(float(other.speed), 3),
                        "is_av": bool(other.is_av),
                        "length": round(float(other.length), 2),
                        "width": round(float(other.width), 2),
                    },
                )
            )

    # Match the actor's slot order even when the shield uses a different set.
    visible_by_id = {item[1]: item for item in vis_cycs}
    vis_cycs = [
        visible_by_id[vid] for _, vid, _, _ in env.obs_builder.select_visible_cyclists(
            snap, agent_id, _prepared_occluders=prep
        ) if vid in visible_by_id
    ]
    veh_list.sort(key=lambda it: (it[0], it[1]))

    b_target = compute_polar_hidden_belief_target(
        snap,
        agent_id,
        perception_range=r_range,
        cyclist_vclass=cyc_vclass,
        min_vis_ratio=float(env.obs_config.los_min_vis_ratio),
        num_rays=int(env.obs_config.los_num_rays),
        grid_dim=belief_dim,
        prepared_occluders=prep,
    )
    return {
        "sim_time": round(float(snap.sim_time), 2),
        "ego": {
            "x": round(float(ego.x), 3),
            "y": round(float(ego.y), 3),
            "speed": round(float(ego.speed), 3),
            "angle_deg": round(float(ego.angle_deg), 2),
            "dist_to_junction": round(float(ego.dist_to_junction), 3),
            "is_in_junction": bool(ego.is_in_junction),
            "road_id": str(ego.road_id),
        },
        "slot_entities": {
            "cyclists": [item[2] for item in vis_cycs[: env.obs_config.max_cyclists]],
            "vehicles": [item[2] for item in veh_list[: env.obs_config.max_vehicles]],
        },
        "posthoc_oracle_reference": {
            "note": "Post-hoc ground truth for visualization only; never accessed by policy or shield.",
            "oracle_belief_target": b_target.astype(int).tolist(),
            "oracle_occluded_cyclists": occ_cycs,
        },
    }


def _build_policy_for_env(
    env: AVCyclistParallelEnv,
    *,
    policy_name: str,
    seed: int,
    checkpoint_path: str | Path | None = None,
    stochastic: bool = False,
    shield_motor_vehicle_gating: bool | None = None,
    use_shield_override: bool | None = None,
    allow_slot_order_change: bool = False,
) -> RandomPolicy | IDMPolicy | OccludedIDMPolicy | CheckpointPolicy:
    if policy_name == "random":
        policy: RandomPolicy | IDMPolicy | OccludedIDMPolicy | CheckpointPolicy = RandomPolicy(
            num_actions=env.num_actions, seed=seed
        )
    elif policy_name == "idm":
        policy = IDMPolicy(env=env, num_actions=env.num_actions, seed=seed)
    elif policy_name == "occluded_idm":
        policy = OccludedIDMPolicy(env=env, num_actions=env.num_actions, seed=seed)
    elif policy_name == "checkpoint":
        if not checkpoint_path:
            raise ValueError("--checkpoint path is required when --policy checkpoint is used.")
        policy = CheckpointPolicy.from_path(
            checkpoint_path,
            stochastic=stochastic,
            device="cpu",
            shield_motor_vehicle_gating=shield_motor_vehicle_gating,
            use_shield=use_shield_override,
        )
    else:
        raise ValueError(
            f"Unsupported policy '{policy_name}'. Expected 'random', 'idm', 'occluded_idm', or 'checkpoint'."
        )
    if isinstance(policy, CheckpointPolicy):
        policy.configure_env(env, allow_slot_order_change=allow_slot_order_change)
    else:
        policy.configure_env(env)
    return policy


def _attach_shield_m3_and_phase_fields(
    record: dict[str, Any],
    sh_stats: Mapping[str, Any],
    *,
    has_shield_stats: bool,
    ep_metrics_main: Mapping[str, Any],
    ep_metrics_final: Mapping[str, Any],
    drain_cyclists: bool,
    legacy_ttc_threshold_s: float,
) -> None:
    """Populate shield split counts, M3 internalization/divergence diagnostics, and main/drain fields."""
    record["shield_intervention_rate"] = float(sh_stats.get("shield_intervention_rate", 0.0))
    record["safety_intervention_rate"] = float(sh_stats.get("safety_intervention_rate", 0.0))
    record["recovery_override_rate"] = float(sh_stats.get("recovery_override_rate", 0.0))
    record["nominal_action_blocked_rate"] = float(
        sh_stats.get("nominal_action_blocked_rate", record["shield_intervention_rate"])
    )
    record["deterministic_action_changed_rate"] = float(
        sh_stats.get("deterministic_action_changed_rate", 0.0)
    )
    record["safety_action_changed_rate"] = float(sh_stats.get("safety_action_changed_rate", 0.0))
    record["recovery_action_changed_rate"] = float(sh_stats.get("recovery_action_changed_rate", 0.0))
    record["admissible_action_changed_rate"] = float(
        sh_stats.get("admissible_action_changed_rate", 0.0)
    )
    record["active_decision_count"] = int(sh_stats.get("active_decision_count", 0))
    record["nominal_blocked_count"] = int(sh_stats.get("nominal_blocked_count", 0))
    record["safety_blocked_count"] = int(sh_stats.get("safety_blocked_count", 0))
    record["recovery_blocked_count"] = int(sh_stats.get("recovery_blocked_count", 0))
    record["decision_changed_count"] = int(sh_stats.get("decision_changed_count", 0))
    record["safety_changed_count"] = int(sh_stats.get("safety_changed_count", 0))
    record["recovery_changed_count"] = int(sh_stats.get("recovery_changed_count", 0))
    record["admissible_changed_count"] = int(sh_stats.get("admissible_changed_count", 0))
    record["visible_shield_rate"] = float(sh_stats.get("visible_shield_rate", 0.0))
    record["belief_shield_rate"] = float(sh_stats.get("belief_shield_rate", 0.0))

    if has_shield_stats:
        record["safety_diag_available"] = bool(sh_stats.get("safety_diag_available", False))
        record["raw_unsafe_prob_mass"] = (
            None
            if sh_stats.get("raw_unsafe_prob_mass") is None
            else float(sh_stats["raw_unsafe_prob_mass"])
        )
        record["autonomous_safe_selection_rate"] = (
            None
            if sh_stats.get("autonomous_safe_selection_rate") is None
            else float(sh_stats["autonomous_safe_selection_rate"])
        )
        record["safety_nonempty_decision_count"] = int(
            sh_stats.get("safety_nonempty_decision_count", 0)
        )
        record["safety_empty_decision_count"] = int(sh_stats.get("safety_empty_decision_count", 0))
        record["m3_target_divergence_count"] = int(sh_stats.get("m3_target_divergence_count", 0))
        record["m3_target_divergence_rate"] = (
            None
            if sh_stats.get("m3_target_divergence_rate") is None
            else float(sh_stats["m3_target_divergence_rate"])
        )
        record["recovery_excluded_prob_mass"] = (
            None
            if sh_stats.get("recovery_excluded_prob_mass") is None
            else float(sh_stats["recovery_excluded_prob_mass"])
        )
        record["recovery_excluded_prob_mass_on_divergent"] = (
            None
            if sh_stats.get("recovery_excluded_prob_mass_on_divergent") is None
            else float(sh_stats["recovery_excluded_prob_mass_on_divergent"])
        )
    else:
        record["safety_diag_available"] = False
        record["raw_unsafe_prob_mass"] = None
        record["autonomous_safe_selection_rate"] = None
        record["safety_nonempty_decision_count"] = 0
        record["safety_empty_decision_count"] = 0
        record["m3_target_divergence_count"] = 0
        record["m3_target_divergence_rate"] = None
        record["recovery_excluded_prob_mass"] = None
        record["recovery_excluded_prob_mass_on_divergent"] = None

    main_sub = int(ep_metrics_main.get("total_substeps", 0))
    final_sub = int(ep_metrics_final.get("total_substeps", 0))
    main_col = int(ep_metrics_main.get("total_collisions", 0))
    final_col = int(ep_metrics_final.get("total_collisions", 0))
    main_gl = bool(ep_metrics_main.get("gridlock", False))
    final_gl = bool(ep_metrics_final.get("gridlock", False))
    record["drain_enabled"] = bool(drain_cyclists)
    record["main_total_substeps"] = main_sub
    record["drain_substeps"] = max(0, final_sub - main_sub)
    record["main_total_collisions"] = main_col
    record["main_cyclist_collisions"] = int(ep_metrics_main.get("cyclist_collisions", 0))
    record["drain_only_collisions"] = max(0, final_col - main_col)
    record["main_gridlock"] = main_gl
    record["drain_gridlock"] = bool(final_gl and not main_gl)
    record["main_cyclist_passing_rate"] = float(ep_metrics_main.get("cyclist_passing_rate", 0.0))
    record["legacy_ttc_threshold_s"] = float(legacy_ttc_threshold_s)


def _create_phase1_observer(cfg: Mapping[str, Any]) -> Any:
    """Instantiate a strictly read-only Phase 1 side-channel observer for ``cfg``."""
    from marl_decision.envs.conflicts import extract_conflicts, parse_net_topology
    from marl_decision.envs.route_generator import RouteGenerator
    from scripts.analysis.phase1_sidechannel_audit import Phase1SideChannelObserver

    net_raw = cfg.get("sim", {}).get("net_file")
    if not net_raw:
        raise ValueError("Phase 1 side-channel requires sim.net_file in env_config.")
    net_path = Path(str(net_raw))
    if not net_path.is_absolute():
        net_path = (REPO_ROOT / net_path).resolve()
    if not net_path.is_file():
        raise FileNotFoundError(f"SUMO network file not found for Phase 1 observer: {net_path}")
    topology = parse_net_topology(net_path)
    route_gen = RouteGenerator.from_env_config(dict(cfg), repo_root=REPO_ROOT)
    extraction = extract_conflicts(
        topology,
        [r.edges for r in route_gen.passenger_routes],
        [r.edges for r in route_gen.bicycle_routes],
        tls_phase_buckets=("g/G",),
    )
    cyc_vclass = str(cfg.get("observation", {}).get("cyclist_vclass", "bicycle"))
    return Phase1SideChannelObserver(
        topology=topology,
        extraction=extraction,
        cyclist_vclass=cyc_vclass,
    )


def _build_phase1_episode_dict(
    ev_report: Any,
    exp_obs: Sequence[Any],
    ep_integrity: Any,
    observer: Any,
) -> dict[str, Any]:
    """Build compact JSON-safe per-episode Phase 1 event-metric payload."""
    from marl_decision.envs.conflicts import summarize_exposure_and_missed_selection
    from scripts.analysis.phase1_sidechannel_audit import _json_sanitize

    return _json_sanitize(
        {
            "events": ev_report.to_dict(include_event_windows=False),
            "exposure": summarize_exposure_and_missed_selection(
                exp_obs,
                distance_window_m=observer.exposure_distance_m,
                tls_buckets=observer.exposure_tls_buckets,
            ).to_dict(),
            "integrity": ep_integrity.to_dict(),
            "non_directed_spatial_pet": observer.last_non_directed_spatial_pet,
            "tls_stop_line_crossings": observer.last_tls_stop_line_crossings,
            "actuator_compliance": observer.last_actuator_compliance,
        }
    )


def _aggregate_phase1_bundles(bundles: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate ordered per-episode Phase 1 side-channel bundles into a single JSON-safe summary."""
    from marl_decision.envs.conflicts import summarize_exposure_and_missed_selection
    from marl_decision.envs.events import aggregate_episode_reports
    from scripts.analysis.phase1_sidechannel_audit import (
        AUDIT_SCHEMA_VERSION,
        SnapshotIntegrityTracker,
        _aggregate_actuator_compliance_summaries,
        _aggregate_non_directed_spatial_pet,
        _aggregate_tls_crossing_summaries,
        _json_sanitize,
    )

    if not bundles:
        return {}
    meta = bundles[0]["meta"]
    episode_reports = [b["ev_report"] for b in bundles]
    all_exposure_obs: list[Any] = []
    total_integrity = SnapshotIntegrityTracker()
    for b in bundles:
        all_exposure_obs.extend(b["exp_obs"])
        total_integrity.merge_from(b["integrity"])
    return _json_sanitize(
        {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "events": aggregate_episode_reports(episode_reports, include_event_windows=False),
            "exposure": summarize_exposure_and_missed_selection(
                all_exposure_obs,
                distance_window_m=float(meta["exposure_distance_m"]),
                tls_buckets=meta["exposure_tls_buckets"],
            ).to_dict(),
            "integrity": total_integrity.to_dict(),
            "non_directed_spatial_pet": _aggregate_non_directed_spatial_pet(
                [b["non_directed_spatial_pet"] for b in bundles],
                risk_threshold_s=float(meta["pet_risk_threshold_s"]),
            ),
            "tls_stop_line_crossings": _aggregate_tls_crossing_summaries(
                [b["tls_stop_line_crossings"] for b in bundles]
            ),
            "actuator_compliance": _aggregate_actuator_compliance_summaries(
                [b["actuator_compliance"] for b in bundles],
                kinematic_tol_mps=float(meta["kinematic_tol_mps"]),
                tracking_tol_mps=float(meta["tracking_tol_mps"]),
                default_max_decel_mps2=float(meta["default_max_decel_mps2"]),
                default_max_accel_mps2=float(meta["default_max_accel_mps2"]),
            ),
        }
    )


def _eval_worker_run_chunk(
    worker_id: int,
    result_queue: Any,
    cfg: dict[str, Any],
    policy_name: str,
    base_seed: int,
    episode_indices: list[int],
    drain_cyclists: bool,
    checkpoint_path: str | None,
    stochastic: bool,
    shield_motor_vehicle_gating: bool | None,
    use_shield_override: bool | None,
    allow_slot_order_change: bool = False,
    phase1_events: bool = False,
) -> None:
    """Isolated spawn worker evaluating a slice of episode seeds with its own libsumo instance."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    env: AVCyclistParallelEnv | None = None
    observer: Any = None
    try:
        if policy_name == "checkpoint":
            import torch

            torch.set_num_threads(1)

        control_mode = policy_name if policy_name in ("idm", "occluded_idm") else "rl"
        env = AVCyclistParallelEnv(
            cfg,
            backend=cfg.get("sim", {}).get("backend"),
            control_mode=control_mode,
        )
        if phase1_events:
            observer = _create_phase1_observer(cfg)
            observer.attach(env)
        policy = _build_policy_for_env(
            env,
            policy_name=policy_name,
            seed=base_seed,
            checkpoint_path=checkpoint_path,
            stochastic=stochastic,
            shield_motor_vehicle_gating=shield_motor_vehicle_gating,
            use_shield_override=use_shield_override,
            allow_slot_order_change=allow_slot_order_change,
        )
        num_avs = len(env.possible_agents)
        legacy_ttc_thr = float(getattr(env.reward_config, "ttc_threshold", 3.0))
        run_id_str = f"eval_{policy_name}_s{int(base_seed)}"

        for ep_idx in episode_indices:
            ep_seed = int(base_seed + ep_idx)
            ep_id_str = f"ep_{ep_idx + 1}_seed_{ep_seed}"
            if observer is not None:
                observer.begin_episode(
                    run_id=run_id_str,
                    env_id="eval_env",
                    episode_id=ep_id_str,
                    possible_agents=env.possible_agents,
                    control_mode=getattr(env, "control_mode", "rl"),
                    sim_step_length=float(getattr(env, "sim_step_length", 0.1)),
                    enforce_red_light_stop=bool(getattr(env, "enforce_red_light_stop", True)),
                    smooth_red_light=bool(getattr(env, "smooth_red_light", False)),
                    yield_decel=float(getattr(env, "yield_decel", -3.5)),
                )
            policy.reset(seed=ep_seed)
            obs, infos = env.reset(seed=ep_seed)
            if observer is not None:
                observer.sync_expected_cyclists(env)

            ep_returns: dict[str, float] = {a: 0.0 for a in env.possible_agents}
            rl_steps = 0
            infer_total_s = 0.0
            ep_metrics_main: dict[str, Any] | None = None

            while env.agents:
                d_step = rl_steps
                if observer is not None:
                    observer.record_decision_exposure(
                        decision_step=d_step,
                        env=env,
                        infos=infos,
                    )
                t0 = time.perf_counter()
                actions = policy.select_actions(obs, infos)
                infer_total_s += time.perf_counter() - t0
                if observer is not None:
                    observer.begin_decision_step(d_step, list(env.agents))
                obs, rewards, terminations, truncations, infos = env.step(actions)
                if observer is not None:
                    observer.end_decision_step()
                rl_steps += 1
                for aid, r in rewards.items():
                    ep_returns[aid] = ep_returns.get(aid, 0.0) + float(r)
                for agent_info in infos.values():
                    if "episode_metrics" in agent_info:
                        ep_metrics_main = dict(agent_info["episode_metrics"])
                        break
                if all(terminations.get(a, False) or truncations.get(a, False) for a in rewards):
                    break

            if ep_metrics_main is None:
                ep_metrics_main = env.get_episode_metrics().to_dict()

            av_timeout_flag = bool(ep_metrics_main.get("av_timeout", False))
            main_gridlock_flag = bool(ep_metrics_main.get("gridlock", False))
            speed_cmd_failures = int(getattr(env, "_speed_cmd_failures", 0))

            if drain_cyclists:
                if observer is not None:
                    observer.enter_drain_phase()
                ep_metrics = env.drain_remaining_cyclists().to_dict()
            else:
                ep_metrics = dict(ep_metrics_main)

            mean_av_ret = float(np.mean(list(ep_returns.values()))) if ep_returns else 0.0
            av_spawned_count = int(ep_metrics.get("av_spawned", 0))
            av_spawn_rate = float(av_spawned_count) / float(num_avs) if num_avs > 0 else 0.0
            mean_infer_ms = (1000.0 * infer_total_s / float(rl_steps)) if rl_steps > 0 else 0.0
            has_sh_stats = hasattr(policy, "get_episode_shield_stats")
            sh_stats = policy.get_episode_shield_stats() if has_sh_stats else {}
            record: dict[str, Any] = dict(ep_metrics)
            if getattr(env, "m2", None) and hasattr(policy, "shield"):
                record["m2"] = dict(
                    config=asdict(env.m2),
                    actuator=dict(env.m2_stats),
                    occ_stationary_ttc_speed_mps=env.occ_stationary_ttc_speed_mps,
                    projection=dict(policy.shield.m2.counts),
                    raw_preview_status=dict(policy.shield.m2.statuses),
                )
            record["episode"] = ep_idx + 1
            record["seed"] = ep_seed
            record["rl_steps"] = rl_steps
            record["num_avs"] = num_avs
            record["av_spawn_rate"] = av_spawn_rate
            record["mean_av_return"] = mean_av_ret
            record["mean_inference_ms"] = mean_infer_ms
            _attach_shield_m3_and_phase_fields(
                record,
                sh_stats,
                has_shield_stats=has_sh_stats,
                ep_metrics_main=ep_metrics_main,
                ep_metrics_final=ep_metrics,
                drain_cyclists=drain_cyclists,
                legacy_ttc_threshold_s=legacy_ttc_thr,
            )
            p1_bundle: dict[str, Any] | None = None
            if observer is not None:
                cyc_drain_cens = bool(ep_metrics.get("cyclist_drain_censored", False))
                drain_gl_flag = bool(ep_metrics.get("gridlock", False)) and (not main_gridlock_flag)
                ev_rep, exp_obs, ep_int = observer.finalize_episode(
                    av_timeout=av_timeout_flag,
                    main_gridlock=main_gridlock_flag,
                    drain_enabled=bool(drain_cyclists),
                    cyclist_drain_censored=cyc_drain_cens,
                    drain_gridlock=drain_gl_flag,
                    speed_cmd_failures=speed_cmd_failures,
                )
                record["phase1_events"] = _build_phase1_episode_dict(
                    ev_rep, exp_obs, ep_int, observer
                )
                p1_bundle = {
                    "episode": ep_idx + 1,
                    "ev_report": ev_rep,
                    "exp_obs": exp_obs,
                    "integrity": ep_int,
                    "non_directed_spatial_pet": observer.last_non_directed_spatial_pet,
                    "tls_stop_line_crossings": observer.last_tls_stop_line_crossings,
                    "actuator_compliance": observer.last_actuator_compliance,
                    "meta": {
                        "exposure_distance_m": observer.exposure_distance_m,
                        "exposure_tls_buckets": observer.exposure_tls_buckets,
                        "pet_risk_threshold_s": observer.pet_config.risk_threshold_s,
                        "kinematic_tol_mps": observer.kinematic_tol_mps,
                        "tracking_tol_mps": observer.tracking_tol_mps,
                        "default_max_decel_mps2": observer.default_max_decel_mps2,
                        "default_max_accel_mps2": observer.default_max_accel_mps2,
                    },
                }
            result_queue.put(("record", (record, p1_bundle)))

        result_queue.put(("done", worker_id))
    except BaseException:
        result_queue.put(("error", traceback.format_exc()))
    finally:
        if observer is not None:
            try:
                observer.detach()
            except Exception:
                pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def _format_episode_row(record: dict[str, Any]) -> str:
    ep_num = int(record["episode"])
    ep_seed = int(record["seed"])
    rl_steps = int(record["rl_steps"])
    num_avs = int(record.get("num_avs", 0))
    av_spawned_count = int(record.get("av_spawned", 0))
    av_spwn_str = f"{av_spawned_count}/{num_avs}"
    to_str = "Y" if record.get("av_timeout", False) else "N"
    gl_str = "Y" if record.get("gridlock", False) else "N"
    return (
        f"{ep_num:3d} | {ep_seed:5d} | {rl_steps:5d} | {to_str:>2s} | {gl_str:>2s} | {av_spwn_str:>6s} | "
        f"{int(record['total_collisions']):4d} | {int(record['cyclist_collisions']):4d} | "
        f"{_format_min_ttc(float(record['min_ttc'])):>9s} | "
        f"{100.0 * float(record['ttc_risk_rate']):9.2f} | "
        f"{_format_min_ttc(float(record.get('av_cyclist_min_ttc', float('inf')))):>12s} | "
        f"{100.0 * float(record.get('av_cyclist_ttc_risk_rate', 0.0)):12.2f} | "
        f"{100.0 * float(record['av_passing_rate']):9.2f} | "
        f"{100.0 * float(record['cyclist_passing_rate']):10.2f} | "
        f"{float(record['av_mean_speed']):10.2f} | "
        f"{float(record.get('av_mean_stop_time', 0.0)):8.2f} | "
        f"{float(record['cyclist_mean_speed']):11.2f} | "
        f"{int(record['max_connector_queue']):8d} | "
        f"{float(record['mean_av_return']):8.2f}"
    )


def evaluate_baseline(
    env_config: dict[str, Any],
    policy_name: str,
    episodes: int,
    seed: int = 0,
    backend: str | None = None,
    gui: bool = False,
    delay_ms: int = 80,
    wait_start: bool = False,
    keep_open: bool = False,
    max_steps: int | None = None,
    drain_cyclists: bool = True,
    checkpoint_path: str | Path | None = None,
    stochastic: bool = False,
    shield_motor_vehicle_gating: bool | None = None,
    use_shield_override: bool | None = None,
    allow_slot_order_change: bool = False,
    export_xai_path: str | Path | None = None,
    xai_max_frames: int = 2000,
    verbose: bool = True,
    show_episodes: bool = False,
    show_progress: bool = True,
    num_workers: int = 1,
    phase1_events: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ``episodes`` evaluation rollouts and return per-episode and aggregated metrics."""
    if episodes <= 0:
        raise ValueError(f"episodes must be positive, got {episodes}")
    if int(num_workers) < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")

    cfg = copy.deepcopy(env_config)
    sim_cfg = cfg.setdefault("sim", {})
    if gui:
        sim_cfg["gui"] = True
        if backend is None:
            sim_cfg["backend"] = "traci"
    if sim_cfg.get("gui", False):
        sim_cfg["gui_delay_ms"] = max(0, int(delay_ms))
        sim_cfg["gui_start"] = not bool(wait_start)
        sim_cfg["gui_quit_on_end"] = not bool(keep_open)
    if backend is not None:
        sim_cfg["backend"] = backend
    if max_steps is not None:
        cfg.setdefault("scenario", {})["max_steps"] = int(max_steps)

    use_parallel = (
        int(num_workers) > 1
        and episodes > 1
        and not bool(sim_cfg.get("gui", False))
        and export_xai_path is None
    )

    scenario_cfg = cfg.get("scenario", {})
    if use_parallel:
        if policy_name == "checkpoint" and not checkpoint_path:
            raise ValueError("--checkpoint path is required when --policy checkpoint is used.")
        if policy_name not in ("random", "idm", "occluded_idm", "checkpoint"):
            raise ValueError(
                f"Unsupported policy '{policy_name}'. Expected 'random', 'idm', 'occluded_idm', or 'checkpoint'."
            )
        n_workers = min(int(num_workers), int(episodes))
        backend_label = str(sim_cfg.get("backend", "traci"))
        max_steps_label = int(scenario_cfg.get("max_steps", 600))
        num_avs = int(scenario_cfg.get("num_avs", 0))
        print_episode_rows = bool(verbose and show_episodes)
        use_progress_bar = bool(verbose and show_progress and not print_episode_rows)
        if verbose:
            print(
                f"=== Baseline Evaluation: policy={policy_name} | scenario={scenario_cfg.get('name', 'unknown')} "
                f"| backend={backend_label} | gui=False | workers={n_workers} "
                f"| episodes={episodes} | seed={seed} | max_steps={max_steps_label} "
                f"| drain_cyclists={bool(drain_cyclists)} ==="
            )
            print(
                f"Traffic: AVs={scenario_cfg.get('num_avs', '?')}, "
                f"Cyclists={scenario_cfg.get('num_cyclists', '?')}, "
                f"HDVs={scenario_cfg.get('num_hdvs', '?')}, "
                f"depart_window_s={scenario_cfg.get('depart_window_s', 'default')}"
            )

        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()
        slices = [[i for i in range(episodes) if i % n_workers == w] for w in range(n_workers)]
        ckpt_str = str(checkpoint_path) if checkpoint_path is not None else None
        procs: list[mp.process.BaseProcess] = []
        episode_records: list[dict[str, Any]] = []
        p1_bundles: list[dict[str, Any]] = []
        bar = ProgressBar(
            total=episodes,
            desc=f"Eval {policy_name}/{scenario_cfg.get('name', 'unknown')} (x{n_workers})",
            unit="ep",
            enabled=use_progress_bar,
            leave=True,
        )
        coll_eps = 0
        cyc_coll_eps = 0
        gl_eps = 0
        av_pass_sum = 0.0
        cyc_pass_sum = 0.0
        try:
            for w_idx, ep_slice in enumerate(slices):
                proc = ctx.Process(
                    target=_eval_worker_run_chunk,
                    name=f"eval_sumo_worker_{w_idx}",
                    args=(
                        w_idx,
                        result_queue,
                        cfg,
                        policy_name,
                        int(seed),
                        ep_slice,
                        bool(drain_cyclists),
                        ckpt_str,
                        bool(stochastic),
                        shield_motor_vehicle_gating,
                        use_shield_override,
                        allow_slot_order_change,
                        bool(phase1_events),
                    ),
                    daemon=True,
                )
                proc.start()
                procs.append(proc)

            workers_done = 0
            while workers_done < n_workers:
                kind, payload = result_queue.get()
                if kind == "error":
                    raise RuntimeError(f"Evaluation worker failed:\n{payload}")
                if kind == "done":
                    workers_done += 1
                    continue
                if kind == "record":
                    record, p1_bundle = payload
                    episode_records.append(record)
                    if p1_bundle is not None:
                        p1_bundles.append(p1_bundle)
                    if num_avs <= 0:
                        num_avs = int(record.get("num_avs", 0))
                    if record.get("collision_occurred", False):
                        coll_eps += 1
                    if record.get("cyclist_collision_occurred", False):
                        cyc_coll_eps += 1
                    if record.get("gridlock", False):
                        gl_eps += 1
                    av_pass_sum += 100.0 * float(record["av_passing_rate"])
                    cyc_pass_sum += 100.0 * float(record["cyclist_passing_rate"])
                    if use_progress_bar:
                        done_n = len(episode_records)
                        bar.update(
                            1,
                            postfix=(
                                f"Coll={coll_eps} CycC={cyc_coll_eps} GL={gl_eps} "
                                f"AVPass={av_pass_sum / done_n:.1f}% CycPass={cyc_pass_sum / done_n:.1f}%"
                            ),
                        )
        finally:
            bar.close()
            for proc in procs:
                proc.join(timeout=5.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
            result_queue.close()

        episode_records.sort(key=lambda r: int(r["episode"]))
        ttc_thr_hdr = float(cfg.get("reward", {}).get("ttc_threshold", 3.0))
        ttc_col_label = f"TTC<{ttc_thr_hdr:g}s(%)"
        cyc_ttc_col_label = f"CycTTC<{ttc_thr_hdr:g}s(%)"
        if print_episode_rows:
            print()
            header = (
                f"{'Ep':>3s} | {'Seed':>5s} | {'Steps':>5s} | {'TO':>2s} | {'GL':>2s} | {'AVSpwn':>6s} | {'Coll':>4s} | {'CycC':>4s} | "
                f"{'MinTTC(s)':>9s} | {ttc_col_label:>9s} | {'CycMinTTC(s)':>12s} | {cyc_ttc_col_label:>12s} | "
                f"{'AVPass(%)':>9s} | {'CycPass(%)':>10s} | "
                f"{'AVSpd(m/s)':>10s} | {'StopT(s)':>8s} | {'CycSpd(m/s)':>11s} | {'MaxConnQ':>8s} | {'MeanRet':>8s}"
            )
            print(header)
            print("-" * len(header))
            for rec in episode_records:
                print(_format_episode_row(rec))

        summary = aggregate_metrics(episode_records)
        if phase1_events and p1_bundles:
            p1_bundles.sort(key=lambda b: int(b["episode"]))
            summary["phase1_events"] = _aggregate_phase1_bundles(p1_bundles)
        if verbose and episode_records:
            _print_aggregated_summary(
                episode_records=episode_records,
                summary=summary,
                policy_name=policy_name,
                num_avs=num_avs,
            )
        return episode_records, summary

    control_mode = (
        policy_name if policy_name in ("idm", "occluded_idm") else "rl"
    )
    env = AVCyclistParallelEnv(cfg, backend=sim_cfg.get("backend"), control_mode=control_mode)
    observer: Any = None
    try:
        if phase1_events:
            observer = _create_phase1_observer(cfg)
            observer.attach(env)
        policy = _build_policy_for_env(
            env,
            policy_name=policy_name,
            seed=seed,
            checkpoint_path=checkpoint_path,
            stochastic=stochastic,
            shield_motor_vehicle_gating=shield_motor_vehicle_gating,
            use_shield_override=use_shield_override,
            allow_slot_order_change=allow_slot_order_change,
        )
    except Exception:
        if observer is not None:
            try:
                observer.detach()
            except Exception:
                pass
        env.close()
        raise
    num_avs = len(env.possible_agents)
    legacy_ttc_thr = float(getattr(env.reward_config, "ttc_threshold", 3.0))
    run_id_str = f"eval_{policy_name}_s{int(seed)}"
    interactive_gui = bool(env.gui and env.backend_name == "traci")
    print_episode_rows = bool(verbose and (show_episodes or interactive_gui))
    use_progress_bar = bool(verbose and show_progress and not print_episode_rows)
    if verbose:
        print(
            f"=== Baseline Evaluation: policy={policy_name} | scenario={scenario_cfg.get('name', 'unknown')} "
            f"| backend={env.backend_name} | gui={bool(sim_cfg.get('gui', False))} "
            f"| episodes={episodes} | seed={seed} | max_steps={env.max_steps} "
            f"| drain_cyclists={bool(drain_cyclists)} ==="
        )
        print(
            f"Traffic: AVs={scenario_cfg.get('num_avs', num_avs)}, "
            f"Cyclists={scenario_cfg.get('num_cyclists', '?')}, "
            f"HDVs={scenario_cfg.get('num_hdvs', '?')}, "
            f"depart_window_s={scenario_cfg.get('depart_window_s', 'default')}"
        )
        if print_episode_rows:
            print()
            ttc_col_label = f"TTC<{legacy_ttc_thr:g}s(%)"
            cyc_ttc_col_label = f"CycTTC<{legacy_ttc_thr:g}s(%)"
            header = (
                f"{'Ep':>3s} | {'Seed':>5s} | {'Steps':>5s} | {'TO':>2s} | {'GL':>2s} | {'AVSpwn':>6s} | {'Coll':>4s} | {'CycC':>4s} | "
                f"{'MinTTC(s)':>9s} | {ttc_col_label:>9s} | {'CycMinTTC(s)':>12s} | {cyc_ttc_col_label:>12s} | "
                f"{'AVPass(%)':>9s} | {'CycPass(%)':>10s} | "
                f"{'AVSpd(m/s)':>10s} | {'StopT(s)':>8s} | {'CycSpd(m/s)':>11s} | {'MaxConnQ':>8s} | {'MeanRet':>8s}"
            )
            print(header)
            print("-" * len(header))

    episode_records: list[dict[str, Any]] = []
    p1_bundles_sp: list[dict[str, Any]] = []
    bar = ProgressBar(
        total=episodes,
        desc=f"Eval {policy_name}/{scenario_cfg.get('name', 'unknown')}",
        unit="ep",
        enabled=use_progress_bar,
        leave=True,
    )
    coll_eps = 0
    cyc_coll_eps = 0
    gl_eps = 0
    av_pass_sum = 0.0
    cyc_pass_sum = 0.0
    collect_xai = bool(export_xai_path is not None and isinstance(policy, CheckpointPolicy))
    xai_limit = max(0, int(xai_max_frames))
    xai_frames: list[dict[str, Any]] = []
    xai_belief_dim = (
        int(policy.algo_cfg.belief_dim)
        if isinstance(policy, CheckpointPolicy)
        else POLAR_BELIEF_DIM
    )
    try:
        if verbose and interactive_gui and wait_start:
            print("[GUI] Opened paused (--wait-start): zoom/pan in SUMO-GUI, then click Play to start.")
        for ep_idx in range(episodes):
            ep_seed = int(seed + ep_idx)
            ep_id_str = f"ep_{ep_idx + 1}_seed_{ep_seed}"
            if observer is not None:
                observer.begin_episode(
                    run_id=run_id_str,
                    env_id="eval_env",
                    episode_id=ep_id_str,
                    possible_agents=env.possible_agents,
                    control_mode=getattr(env, "control_mode", "rl"),
                    sim_step_length=float(getattr(env, "sim_step_length", 0.1)),
                    enforce_red_light_stop=bool(getattr(env, "enforce_red_light_stop", True)),
                    smooth_red_light=bool(getattr(env, "smooth_red_light", False)),
                    yield_decel=float(getattr(env, "yield_decel", -3.5)),
                )
            policy.reset(seed=ep_seed)
            obs, infos = env.reset(seed=ep_seed)
            if observer is not None:
                observer.sync_expected_cyclists(env)

            ep_returns: dict[str, float] = {a: 0.0 for a in env.possible_agents}
            rl_steps = 0
            infer_total_s = 0.0
            ep_metrics_main: dict[str, Any] | None = None

            while env.agents:
                d_step = rl_steps
                if observer is not None:
                    observer.record_decision_exposure(
                        decision_step=d_step,
                        env=env,
                        infos=infos,
                    )
                if collect_xai and (xai_limit == 0 or len(xai_frames) < xai_limit):
                    assert isinstance(policy, CheckpointPolicy)
                    actions = {}
                    pending_xai: list[tuple[str, dict[str, Any]]] = []
                    t0 = time.perf_counter()
                    for aid, a_obs in obs.items():
                        a_info = infos.get(aid, {})
                        a_active = bool(a_info.get("active", True))
                        if xai_limit == 0 or (len(xai_frames) + len(pending_xai)) < xai_limit:
                            xai_rec = policy.explain_step(
                                a_obs,
                                a_info.get("action_mask"),
                                shield_obs=a_info.get("shield_obs"),
                                m2=a_info.get("m2"),
                                cyclist_evidence=a_info.get("cyclist_evidence"),
                                snapshot_time=a_info.get("snapshot_time"),
                                agent_id=aid,
                                active=a_active,
                                action_names=env.action_names,
                            )
                            actions[aid] = int(xai_rec["action"])
                            if a_active:
                                pending_xai.append((aid, xai_rec))
                        else:
                            actions[aid] = policy.select_action(
                                a_obs,
                                a_info.get("action_mask"),
                                shield_obs=a_info.get("shield_obs"),
                                m2=a_info.get("m2"),
                                cyclist_evidence=a_info.get("cyclist_evidence"),
                                snapshot_time=a_info.get("snapshot_time"),
                                agent_id=aid,
                                active=a_active,
                            )
                    infer_total_s += time.perf_counter() - t0
                    for aid, xai_rec in pending_xai:
                        ctx = _collect_xai_context(env, aid, belief_dim=xai_belief_dim)
                        xai_frames.append(
                            {
                                "episode": ep_idx + 1,
                                "seed": ep_seed,
                                "step": rl_steps,
                                "agent_id": aid,
                                **ctx,
                                **xai_rec,
                            }
                        )
                else:
                    t0 = time.perf_counter()
                    actions = policy.select_actions(obs, infos)
                    infer_total_s += time.perf_counter() - t0
                if observer is not None:
                    observer.begin_decision_step(d_step, list(env.agents))
                obs, rewards, terminations, truncations, infos = env.step(actions)
                if observer is not None:
                    observer.end_decision_step()
                rl_steps += 1
                for aid, r in rewards.items():
                    ep_returns[aid] = ep_returns.get(aid, 0.0) + float(r)
                for agent_info in infos.values():
                    if "episode_metrics" in agent_info:
                        ep_metrics_main = dict(agent_info["episode_metrics"])
                        break
                if all(terminations.get(a, False) or truncations.get(a, False) for a in rewards):
                    break

            if ep_metrics_main is None:
                ep_metrics_main = env.get_episode_metrics().to_dict()

            av_timeout_flag = bool(ep_metrics_main.get("av_timeout", False))
            main_gridlock_flag = bool(ep_metrics_main.get("gridlock", False))
            speed_cmd_failures = int(getattr(env, "_speed_cmd_failures", 0))

            if drain_cyclists:
                if observer is not None:
                    observer.enter_drain_phase()
                ep_metrics = env.drain_remaining_cyclists().to_dict()
            else:
                ep_metrics = dict(ep_metrics_main)

            mean_av_ret = (
                float(np.mean(list(ep_returns.values()))) if ep_returns else 0.0
            )
            av_spawned_count = int(ep_metrics.get("av_spawned", 0))
            av_spawn_rate = (
                float(av_spawned_count) / float(num_avs) if num_avs > 0 else 0.0
            )
            mean_infer_ms = (1000.0 * infer_total_s / float(rl_steps)) if rl_steps > 0 else 0.0
            has_sh_stats = hasattr(policy, "get_episode_shield_stats")
            sh_stats = policy.get_episode_shield_stats() if has_sh_stats else {}
            record: dict[str, Any] = dict(ep_metrics)
            if getattr(env, "m2", None) and hasattr(policy, "shield"):
                record["m2"] = dict(
                    config=asdict(env.m2),
                    actuator=dict(env.m2_stats),
                    occ_stationary_ttc_speed_mps=env.occ_stationary_ttc_speed_mps,
                    projection=dict(policy.shield.m2.counts),
                    raw_preview_status=dict(policy.shield.m2.statuses),
                )
            record["episode"] = ep_idx + 1
            record["seed"] = ep_seed
            record["rl_steps"] = rl_steps
            record["num_avs"] = num_avs
            record["av_spawn_rate"] = av_spawn_rate
            record["mean_av_return"] = mean_av_ret
            record["mean_inference_ms"] = mean_infer_ms
            _attach_shield_m3_and_phase_fields(
                record,
                sh_stats,
                has_shield_stats=has_sh_stats,
                ep_metrics_main=ep_metrics_main,
                ep_metrics_final=ep_metrics,
                drain_cyclists=drain_cyclists,
                legacy_ttc_threshold_s=legacy_ttc_thr,
            )
            if observer is not None:
                cyc_drain_cens = bool(ep_metrics.get("cyclist_drain_censored", False))
                drain_gl_flag = bool(ep_metrics.get("gridlock", False)) and (not main_gridlock_flag)
                ev_rep, exp_obs, ep_int = observer.finalize_episode(
                    av_timeout=av_timeout_flag,
                    main_gridlock=main_gridlock_flag,
                    drain_enabled=bool(drain_cyclists),
                    cyclist_drain_censored=cyc_drain_cens,
                    drain_gridlock=drain_gl_flag,
                    speed_cmd_failures=speed_cmd_failures,
                )
                record["phase1_events"] = _build_phase1_episode_dict(
                    ev_rep, exp_obs, ep_int, observer
                )
                p1_bundles_sp.append(
                    {
                        "episode": ep_idx + 1,
                        "ev_report": ev_rep,
                        "exp_obs": exp_obs,
                        "integrity": ep_int,
                        "non_directed_spatial_pet": observer.last_non_directed_spatial_pet,
                        "tls_stop_line_crossings": observer.last_tls_stop_line_crossings,
                        "actuator_compliance": observer.last_actuator_compliance,
                        "meta": {
                            "exposure_distance_m": observer.exposure_distance_m,
                            "exposure_tls_buckets": observer.exposure_tls_buckets,
                            "pet_risk_threshold_s": observer.pet_config.risk_threshold_s,
                            "kinematic_tol_mps": observer.kinematic_tol_mps,
                            "tracking_tol_mps": observer.tracking_tol_mps,
                            "default_max_decel_mps2": observer.default_max_decel_mps2,
                            "default_max_accel_mps2": observer.default_max_accel_mps2,
                        },
                    }
                )
            episode_records.append(record)

            if record.get("collision_occurred", False):
                coll_eps += 1
            if record.get("cyclist_collision_occurred", False):
                cyc_coll_eps += 1
            if record.get("gridlock", False):
                gl_eps += 1
            av_pass_sum += 100.0 * float(record["av_passing_rate"])
            cyc_pass_sum += 100.0 * float(record["cyclist_passing_rate"])

            if print_episode_rows:
                av_spwn_str = f"{av_spawned_count}/{num_avs}"
                to_str = "Y" if record.get("av_timeout", False) else "N"
                gl_str = "Y" if record.get("gridlock", False) else "N"
                print(
                    f"{ep_idx + 1:3d} | {ep_seed:5d} | {rl_steps:5d} | {to_str:>2s} | {gl_str:>2s} | {av_spwn_str:>6s} | "
                    f"{int(record['total_collisions']):4d} | {int(record['cyclist_collisions']):4d} | "
                    f"{_format_min_ttc(float(record['min_ttc'])):>9s} | "
                    f"{100.0 * float(record['ttc_risk_rate']):9.2f} | "
                    f"{_format_min_ttc(float(record.get('av_cyclist_min_ttc', float('inf')))):>12s} | "
                    f"{100.0 * float(record.get('av_cyclist_ttc_risk_rate', 0.0)):12.2f} | "
                    f"{100.0 * float(record['av_passing_rate']):9.2f} | "
                    f"{100.0 * float(record['cyclist_passing_rate']):10.2f} | "
                    f"{float(record['av_mean_speed']):10.2f} | "
                    f"{float(record.get('av_mean_stop_time', 0.0)):8.2f} | "
                    f"{float(record['cyclist_mean_speed']):11.2f} | "
                    f"{int(record['max_connector_queue']):8d} | "
                    f"{mean_av_ret:8.2f}"
                )
            elif use_progress_bar:
                done_n = ep_idx + 1
                bar.update(
                    1,
                    postfix=(
                        f"Coll={coll_eps} CycC={cyc_coll_eps} GL={gl_eps} "
                        f"AVPass={av_pass_sum / done_n:.1f}% CycPass={cyc_pass_sum / done_n:.1f}%"
                    ),
                )

            if keep_open and interactive_gui and ep_idx < episodes - 1:
                try:
                    input(f"Episode {ep_idx + 1} finished. Press Enter to start episode {ep_idx + 2}...")
                except (EOFError, KeyboardInterrupt):
                    break

        if keep_open and interactive_gui:
            try:
                input("\nPress Enter to close SUMO-GUI...")
            except (EOFError, KeyboardInterrupt):
                pass
    finally:
        bar.close()
        if observer is not None:
            try:
                observer.detach()
            except Exception:
                pass
        env.close()

    if export_xai_path is not None and collect_xai:
        x_path = Path(export_xai_path)
        x_path.parent.mkdir(parents=True, exist_ok=True)
        x_payload = {
            "policy": policy_name,
            "checkpoint": str(checkpoint_path) if checkpoint_path else None,
            "scenario": str(scenario_cfg.get("name", "unknown")),
            "episodes": episodes,
            "seed": seed,
            "belief_dim": xai_belief_dim,
            "xai_max_frames": int(xai_max_frames),
            "truncated": bool(xai_limit > 0 and len(xai_frames) >= xai_limit),
            "action_names": list(env.action_names),
            "frames": xai_frames,
        }
        x_path.write_text(json.dumps(x_payload, indent=2), encoding="utf-8")

    summary = aggregate_metrics(episode_records)
    if phase1_events and p1_bundles_sp:
        p1_bundles_sp.sort(key=lambda b: int(b["episode"]))
        summary["phase1_events"] = _aggregate_phase1_bundles(p1_bundles_sp)

    if verbose and episode_records:
        _print_aggregated_summary(
            episode_records=episode_records,
            summary=summary,
            policy_name=policy_name,
            num_avs=num_avs,
        )

    return episode_records, summary


def _print_aggregated_summary(
    *,
    episode_records: list[dict[str, Any]],
    summary: dict[str, Any],
    policy_name: str,
    num_avs: int,
) -> None:
    valid_records = [r for r in episode_records if not r.get("gridlock", False)]
    valid_av_passing_rate = [
        100.0 * float(r["av_passing_rate"]) for r in valid_records
    ]
    valid_cyclist_passing_rate = [
        100.0 * float(r["cyclist_passing_rate"]) for r in valid_records
    ]
    print()
    print("=== Aggregated Metrics (mean ± std) ===")
    finite_ttcs = [
        float(r["min_ttc"]) for r in episode_records if math.isfinite(float(r["min_ttc"]))
    ]
    min_ttc_str = (
        f"{_format_mean_std(finite_ttcs, precision=2, suffix=' s')} "
        f"({len(finite_ttcs)}/{len(episode_records)} finite)"
        if finite_ttcs
        else "inf (no finite TTC events within horizon)"
    )
    finite_cyc_ttcs = [
        float(r["av_cyclist_min_ttc"])
        for r in episode_records
        if "av_cyclist_min_ttc" in r and math.isfinite(float(r["av_cyclist_min_ttc"]))
    ]
    cyc_min_ttc_str = (
        f"{_format_mean_std(finite_cyc_ttcs, precision=2, suffix=' s')} "
        f"({len(finite_cyc_ttcs)}/{len(episode_records)} finite)"
        if finite_cyc_ttcs
        else "inf (no finite AV-cyclist TTC events within horizon)"
    )
    av_spwn_counts = [float(r.get("av_spawned", 0)) for r in episode_records]
    av_spwn_pcts = [100.0 * float(r["av_spawn_rate"]) for r in episode_records]
    max_q_vals = [float(r["max_connector_queue"]) for r in episode_records]
    max_q_overall = int(max(max_q_vals)) if max_q_vals else 0

    ttc_thr_disp = summary.get("legacy_ttc_threshold_s")
    ttc_thr_str = f"<{float(ttc_thr_disp):g}s" if ttc_thr_disp is not None else "<thr"
    rows = [
        (
            "AV Spawned (AVSpwn)",
            f"{_format_mean_std(av_spwn_counts, precision=2)} / {num_avs} "
            f"({_format_mean_std(av_spwn_pcts, precision=2, suffix='%')})",
        ),
        (
            "Collision Rate (%)",
            _format_mean_std(
                [100.0 if r["collision_occurred"] else 0.0 for r in episode_records],
                precision=2,
                suffix="%",
            ),
        ),
        (
            "AV-Involved Collision Rate (%)",
            f"{summary.get('av_involved_collision_rate_pct', {}).get('mean', 0.0):.2f} ± "
            f"{summary.get('av_involved_collision_rate_pct', {}).get('std', 0.0):.2f}%",
        ),
        (
            "Cyclist Collision Rate (%)",
            _format_mean_std(
                [100.0 if r["cyclist_collision_occurred"] else 0.0 for r in episode_records],
                precision=2,
                suffix="%",
            ),
        ),
        (
            "Collision Pair Counts",
            ", ".join(
                f"{k}={v}"
                for k, v in summary.get("collision_pair_totals", {}).items()
                if v > 0
            )
            or "none",
        ),
        ("Min TTC (s)", min_ttc_str),
        (
            f"TTC{ttc_thr_str} Risk Rate (%)",
            _format_mean_std(
                [100.0 * float(r["ttc_risk_rate"]) for r in episode_records],
                precision=2,
                suffix="%",
            ),
        ),
        ("CycMinTTC (s)", cyc_min_ttc_str),
        (
            f"CycTTC{ttc_thr_str} (%)",
            _format_mean_std(
                [100.0 * float(r.get("av_cyclist_ttc_risk_rate", 0.0)) for r in episode_records],
                precision=2,
                suffix="%",
            ),
        ),
        (
            "Max DRAC (m/s^2)",
            _format_mean_std(
                [float(r.get("max_drac", 0.0)) for r in episode_records],
                precision=2,
                suffix=" m/s^2",
            ),
        ),
        (
            "Cyc Max DRAC (m/s^2)",
            _format_mean_std(
                [float(r.get("av_cyclist_max_drac", 0.0)) for r in episode_records],
                precision=2,
                suffix=" m/s^2",
            ),
        ),
        (
            "Cyc PET<1.5s Ep / MinPET",
            f"{_format_mean_std([100.0 if r.get('av_cyclist_pet_risk_occurred', False) else 0.0 for r in episode_records], precision=2, suffix='%')} / "
            f"{_format_mean_std([float(r['av_cyclist_min_pet']) for r in episode_records if 'av_cyclist_min_pet' in r and math.isfinite(float(r['av_cyclist_min_pet']))], precision=2, suffix=' s')}",
        ),
        (
            "AV Mean / p95 |Jerk| (m/s^3)",
            f"{_format_mean_std([float(r.get('av_mean_abs_jerk', 0.0)) for r in episode_records], precision=2)} / "
            f"{_format_mean_std([float(r.get('av_p95_abs_jerk', 0.0)) for r in episode_records], precision=2, suffix=' m/s^3')}",
        ),
        (
            "AV Speed Std (m/s)",
            _format_mean_std(
                [float(r.get("av_speed_std", 0.0)) for r in episode_records],
                precision=2,
                suffix=" m/s",
            ),
        ),
        (
            "Shield Intervention Rate (%)",
            _format_mean_std(
                [100.0 * float(r.get("shield_intervention_rate", 0.0)) for r in episode_records],
                precision=2,
                suffix="%",
            ),
        ),
        (
            "AV Passing Rate (%)",
            _format_mean_std(
                [100.0 * float(r["av_passing_rate"]) for r in episode_records],
                precision=2,
                suffix="%",
            ),
        ),
        (
            "Cyclist Passing Rate (%)",
            _format_mean_std(
                [100.0 * float(r["cyclist_passing_rate"]) for r in episode_records],
                precision=2,
                suffix="%",
            ),
        ),
        (
            "AV Mean Speed (m/s)",
            _format_mean_std(
                [float(r["av_mean_speed"]) for r in episode_records],
                precision=2,
                suffix=" m/s",
            ),
        ),
        (
            "Cyclist Mean Speed (m/s)",
            _format_mean_std(
                [float(r["cyclist_mean_speed"]) for r in episode_records],
                precision=2,
                suffix=" m/s",
            ),
        ),
        (
            "AV Mean Stop Time (s)",
            _format_mean_std(
                [float(r.get("av_mean_stop_time", 0.0)) for r in episode_records],
                precision=2,
                suffix=" s",
            ),
        ),
        (
            "AV In-Junction / Stopline Stop (s)",
            f"{_format_mean_std([float(r.get('av_in_junction_stop_time', 0.0)) for r in episode_records], precision=2, suffix=' s')} / "
            f"{_format_mean_std([float(r.get('av_stopline_stop_time', 0.0)) for r in episode_records], precision=2, suffix=' s')}",
        ),
        (
            "AV Timeout Rate (%)",
            _format_mean_std(
                [100.0 if r.get("av_timeout", False) else 0.0 for r in episode_records],
                precision=2,
                suffix="%",
            ),
        ),
        (
            "AVPass (non-timeout)",
            f"{_format_mean_std([100.0 * float(r['av_passing_rate']) for r in episode_records if not r.get('av_timeout', False)], precision=2, suffix='%')} "
            f"({sum(1 for r in episode_records if not r.get('av_timeout', False))}/{len(episode_records)})",
        ),
        (
            "Cyclist Drain Censored (%)",
            _format_mean_std(
                [
                    100.0 if r.get("cyclist_drain_censored", False) else 0.0
                    for r in episode_records
                ],
                precision=2,
                suffix="%",
            ),
        ),
        (
            "Gridlock Rate (%)",
            _format_mean_std(
                [100.0 if r.get("gridlock", False) else 0.0 for r in episode_records],
                precision=2,
                suffix="%",
            ),
        ),
        (
            "Valid Episodes (non-gridlock)",
            f"{len(valid_records)}/{len(episode_records)}",
        ),
        (
            "AVPass (valid, non-gridlock)",
            _format_mean_std(valid_av_passing_rate, precision=2, suffix="%"),
        ),
        (
            "CycPass (valid, non-gridlock)",
            _format_mean_std(valid_cyclist_passing_rate, precision=2, suffix="%"),
        ),
        (
            "Mean Inference Time (ms)",
            _format_mean_std(
                [float(r.get("mean_inference_ms", 0.0)) for r in episode_records],
                precision=4,
                suffix=" ms",
            ),
        ),
        (
            "Max Connector Queue",
            f"{_format_mean_std(max_q_vals, precision=2)} (overall max={max_q_overall})",
        ),
        (
            "Mean AV Episode Return",
            _format_mean_std(
                [float(r["mean_av_return"]) for r in episode_records],
                precision=2,
            ),
        ),
    ]
    if summary.get("safety_diag_available"):
        p_du = summary.get("pooled_raw_unsafe_prob_mass")
        p_as = summary.get("pooled_autonomous_safe_selection_rate")
        p_div = summary.get("pooled_m3_target_divergence_rate")
        p_mr = summary.get("pooled_recovery_excluded_prob_mass")
        ne_tot = summary.get("safety_nonempty_decision_count")
        em_tot = summary.get("safety_empty_decision_count")
        div_tot = summary.get("m3_target_divergence_count")
        rows.append(
            (
                "M3 Pooled D_unsafe / A_safe",
                (
                    f"{100.0 * float(p_du):.2f}% / {100.0 * float(p_as):.2f}% "
                    f"(nonempty={ne_tot}, empty={em_tot})"
                    if (p_du is not None and p_as is not None)
                    else f"N/A (nonempty={ne_tot}, empty={em_tot})"
                ),
            )
        )
        if p_div is not None and p_mr is not None:
            rows.append(
                (
                    "M3 Divergence rho_diff / M_R",
                    f"{100.0 * float(p_div):.3f}% ({div_tot}/{ne_tot}) / {100.0 * float(p_mr):.4f}%",
                )
            )
    if policy_name == "occluded_idm":
        rows.append(
            (
                "Occluded-IDM Blind Substeps",
                _format_mean_std(
                    [float(r.get("occluded_idm_blind_substeps", 0.0)) for r in episode_records],
                    precision=2,
                ),
            )
        )
    label_width = max(len(label) for label, _ in rows)
    for label, value in rows:
        print(f"  {label:<{label_width}s} : {value}")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.split is not None:
        from marl_decision.protocol import validate_eval_split

        validate_eval_split(
            args.split,
            seed=args.seed,
            env_config_path=args.env_config,
            episodes=args.episodes,
        )
    cfg_path = Path(args.env_config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Environment config not found: {cfg_path}")

    sh_motor_override: bool | None = None
    if args.shield_motor_gating == "true":
        sh_motor_override = True
    elif args.shield_motor_gating == "false":
        sh_motor_override = False

    env_cfg = load_config(cfg_path)
    episode_records, summary = evaluate_baseline(
        env_config=env_cfg,
        policy_name=args.policy,
        episodes=args.episodes,
        seed=args.seed,
        backend=args.backend,
        gui=args.gui,
        delay_ms=args.delay,
        wait_start=args.wait_start,
        keep_open=args.keep_open,
        max_steps=args.max_steps,
        drain_cyclists=args.drain_cyclists,
        checkpoint_path=args.checkpoint,
        stochastic=args.stochastic,
        shield_motor_vehicle_gating=sh_motor_override,
        use_shield_override=args.use_shield_override,
        allow_slot_order_change=args.allow_slot_order_change,
        export_xai_path=args.export_xai_json,
        xai_max_frames=args.xai_max_frames,
        verbose=True,
        show_episodes=args.show_episodes,
        show_progress=args.progress,
        num_workers=args.num_workers,
        phase1_events=bool(args.phase1_events),
    )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        inferred_train_seed = args.training_seed
        algo_signature: dict[str, Any] | None = None
        train_config_hash: str | None = None
        if args.checkpoint:
            ckpt_p = Path(args.checkpoint)
            if ckpt_p.is_file():
                try:
                    import torch

                    ckpt_obj = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
                    if isinstance(ckpt_obj, dict):
                        if isinstance(ckpt_obj.get("algo_config"), dict):
                            algo_signature = extract_algo_signature(ckpt_obj["algo_config"])
                        ckpt_extra = ckpt_obj.get("extra")
                        if isinstance(ckpt_extra, dict) and ckpt_extra.get("config_hash"):
                            train_config_hash = str(ckpt_extra["config_hash"])
                except Exception:
                    pass
            ckpt_dir = ckpt_p.parent
            if inferred_train_seed is None:
                for meta_fn, meta_key in (
                    ("run_manifest.json", "training_seed"),
                    ("resolved_config.json", "seed"),
                ):
                    meta_p = ckpt_dir / meta_fn
                    if meta_p.is_file():
                        try:
                            meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
                            if meta_obj.get(meta_key) is not None:
                                inferred_train_seed = int(meta_obj[meta_key])
                                break
                        except Exception:
                            pass
            if algo_signature is None:
                rcfg_p = ckpt_dir / "resolved_config.json"
                if rcfg_p.is_file():
                    try:
                        rcfg_obj = json.loads(rcfg_p.read_text(encoding="utf-8"))
                        if isinstance(rcfg_obj.get("algo"), dict):
                            algo_signature = extract_algo_signature(rcfg_obj["algo"])
                        if train_config_hash is None and rcfg_obj.get("config_hash"):
                            train_config_hash = str(rcfg_obj["config_hash"])
                    except Exception:
                        pass
        scenario_name = str(env_cfg.get("scenario", {}).get("name", ""))
        eval_cfg_obj = build_eval_config_obj(
            env_cfg,
            policy=args.policy,
            drain_cyclists=bool(args.drain_cyclists),
            stochastic=bool(args.stochastic),
            shield_motor_vehicle_gating=sh_motor_override,
            use_shield_override=args.use_shield_override,
        )
        if args.allow_slot_order_change:
            eval_cfg_obj["allow_slot_order_change"] = True
        manifest = build_experiment_manifest(
            config_obj=eval_cfg_obj,
            training_seed=inferred_train_seed,
            evaluation_seed=args.seed,
            num_episodes=args.episodes,
            checkpoint_path=args.checkpoint,
            repo_root=REPO_ROOT,
            extra={
                "scenario": scenario_name,
                "env_config_path": str(cfg_path),
                "env_config_hash": compute_config_hash(env_cfg),
                "policy": str(args.policy),
                "drain_cyclists": bool(args.drain_cyclists),
                "stochastic": bool(args.stochastic),
                "shield_motor_vehicle_gating": sh_motor_override,
                "use_shield_override": args.use_shield_override,
                "allow_slot_order_change": args.allow_slot_order_change,
                "phase1_events": bool(args.phase1_events),
                "algo_signature": algo_signature,
                "train_config_hash": train_config_hash,
            },
        )
        payload = {
            "env_config": str(cfg_path),
            "policy": args.policy,
            "checkpoint": args.checkpoint,
            "training_seed": inferred_train_seed,
            "backend": args.backend or env_cfg.get("sim", {}).get("backend", "traci"),
            "episodes": args.episodes,
            "seed": args.seed,
            "drain_cyclists": bool(args.drain_cyclists),
            "phase1_events": bool(args.phase1_events),
            "provenance": manifest,
            "summary": summary,
            "episode_records": episode_records,
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
