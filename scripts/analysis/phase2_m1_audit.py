"""Phase 2 M1 read-only shadow audit, legacy regression checker, and leakage verifier.

Reuses the Phase 1 side-channel runner, proxy, and exposure/TTC machinery from
``scripts/analysis/phase1_sidechannel_audit.py``, ``marl_decision.envs.conflicts``,
and ``marl_decision.envs.events`` without duplicating conflict geometry, exposure
aggregation, or swept-OBB TTC math.

Important:
    Ordering comparisons (``nearest`` vs ``relevance``) reported by this script are
    **shadow statistics only, NOT policy performance**. During the rollout the policy
    always receives legacy 110-dim nearest-ordered observations under ``south_9a``.
    Shadow M1 ``m1_row`` (``nearest``) and ``m1_row_rel`` (``relevance``) observations
    are built strictly inside the read-only observer and never fed to the policy.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Collection, Mapping, Sequence
import copy
from dataclasses import dataclass, fields as dataclass_fields, replace as dataclass_replace
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marl_decision.envs.conflicts import (
    DEFAULT_EXPOSURE_DISTANCE_M,
    SCHEMA_VERSION as CONFLICTS_SCHEMA_VERSION,
    ConflictExtractionResult,
    ExposureObservation,
    NetTopology,
    extract_conflicts,
    parse_net_topology,
    summarize_exposure_and_missed_selection,
)
from marl_decision.envs.events import (
    SCHEMA_VERSION as EVENTS_SCHEMA_VERSION,
    OBBKinematics,
    PETMatchingConfig,
    SmoothnessConfig,
    TTCConfig,
    compute_swept_obb_ttc,
    passes_direction_filter,
    validate_ratio,
)
from marl_decision.envs.observation import (
    ObservationBuilder,
    ObservationConfig,
    SimSnapshot,
    VehicleState,
    collect_snapshot,
)
from marl_decision.provenance import (
    compute_config_hash,
    compute_file_sha256,
    get_git_provenance,
)
from marl_decision.utils.config import load_config
from scripts.analysis.phase1_sidechannel_audit import (
    DEFAULT_CHECKPOINT,
    DEFAULT_ENV_CONFIG,
    DEFAULT_NEAR_JUNCTION_DISTANCE_M,
    DEFAULT_SEEDS,
    PARITY_FLOAT_TOL,
    EpisodeRolloutTrace,
    Phase1SideChannelObserver,
    ReadOnlyBackendProxy,
    RealSubstepSnapshot,
    SnapshotIntegrityTracker,
    _build_policy,
    _json_sanitize,
    _resolve_repo_path,
    _resolve_seeds,
    aggregate_parity_reports,
    compare_parity_traces,
    compute_selected_cyclist_ids,
    run_single_episode_rollout,
    write_audit_json,
)


AUDIT_SCHEMA_VERSION: str = "solid_next_phase2_m1_audit_v2"
DEFAULT_BASELINE_JSON: str = "outputs/audits/phase1_sidechannel_audit_smooth9.json"
DEFAULT_OUTPUT_PATH: str = "outputs/audits/phase2_m1_audit_smooth9.json"
DEFAULT_TLS_CATEGORIES: tuple[str, ...] = (
    "G",
    "g",
    "y",
    "r",
    "off",
    "no_light",
    "query_failed",
)
DEFAULT_EGO_ROW_DIM: int = 15
DEFAULT_CYC_ROW_DIM: int = 9
DEFAULT_DECOUPLING_ALGO_CONFIG: str = "configs/algo/ours_south_nolag.yaml"
MUTATED_CYCLIST_ROUTE: tuple[str, ...] = ("__MUTATED_FAKE_EDGE_A__", "__MUTATED_FAKE_EDGE_B__")
MUTATED_CYCLIST_ROUTE_INDEX: int = 1
INTERPRETATION_NOTICE: str = (
    "Only legacy nearest observations drive SUMO. The shadow checkpoint receives "
    "m1_rel to verify the select_actions path. Its actions are discarded. The 224-dim "
    "variants are measured separately. These comparisons do not evaluate M1 performance."
)


# ---------------------------------------------------------------------------
# Lazy import helpers for Phase 2 row_features module
# ---------------------------------------------------------------------------


def _load_row_features_module() -> Any:
    from marl_decision.envs import row_features

    return row_features


def _snapshot_supports_tls_link_states() -> bool:
    return any(f.name == "tls_link_states" for f in dataclass_fields(SimSnapshot))


def _construct_shadow_builder(
    obs_cfg: ObservationConfig,
    row_context: Any,
) -> ObservationBuilder:
    sig = inspect.signature(ObservationBuilder.__init__)
    if "row_context" in sig.parameters:
        return ObservationBuilder(obs_cfg, row_context=row_context)
    builder = ObservationBuilder(obs_cfg)
    if row_context is not None and hasattr(builder, "row_context"):
        setattr(builder, "row_context", row_context)
    return builder


def _build_m1_obs_config(
    base_obs_cfg: ObservationConfig,
    *,
    row_features: bool = True,
    cyclist_slot_order: str,
    shield_cyclist_slot_order: str = "nearest",
) -> ObservationConfig:
    if cyclist_slot_order not in ("nearest", "relevance"):
        raise ValueError(
            f"Unsupported cyclist_slot_order {cyclist_slot_order!r}; expected 'nearest' or 'relevance'."
        )
    if shield_cyclist_slot_order not in ("nearest", "relevance"):
        raise ValueError(
            f"Unsupported shield_cyclist_slot_order {shield_cyclist_slot_order!r}; "
            "expected 'nearest' or 'relevance'."
        )
    updates: dict[str, Any] = {
        "row_features": bool(row_features),
        "cyclist_slot_order": cyclist_slot_order,
    }
    if any(f.name == "shield_cyclist_slot_order" for f in dataclass_fields(ObservationConfig)):
        updates["shield_cyclist_slot_order"] = shield_cyclist_slot_order
    return dataclass_replace(base_obs_cfg, **updates)


def _make_decoupling_shield(
    base_obs_cfg: ObservationConfig,
    *,
    num_actions: int,
    algo_cfg: Any = None,
    repo_root: Path = REPO_ROOT,
) -> tuple[Any, str]:
    """Construct an independent enabled ``PreSamplingShield`` using the legacy observation layout."""
    from marl_decision.algos.config import AlgoConfig
    from marl_decision.algos.shield.shield import PreSamplingShield

    legacy_builder = ObservationBuilder(base_obs_cfg)
    if algo_cfg is not None:
        eff_algo_cfg = algo_cfg
        source = "policy.algo_cfg"
    else:
        cfg_path = repo_root / DEFAULT_DECOUPLING_ALGO_CONFIG
        eff_algo_cfg = AlgoConfig.from_dict(load_config(cfg_path))
        source = DEFAULT_DECOUPLING_ALGO_CONFIG
    shield = PreSamplingShield(
        eff_algo_cfg,
        enabled=True,
        obs_dim=legacy_builder.obs_dim,
        num_actions=int(num_actions),
        ego_dim=legacy_builder.ego_dim,
        max_cyclists=base_obs_cfg.max_cyclists,
        max_vehicles=base_obs_cfg.max_vehicles,
        max_speed=base_obs_cfg.max_speed,
        perception_range=base_obs_cfg.perception_range,
        ttc_horizon=base_obs_cfg.ttc_horizon,
    )
    return shield, source


# ---------------------------------------------------------------------------
# TraCI getRoute / getRouteIndex leakage instrumentation
# ---------------------------------------------------------------------------


class RouteLeakageTracker:
    """Counts ``vehicle.getRoute`` and ``vehicle.getRouteIndex`` calls per context and vehicle ID."""

    def __init__(self) -> None:
        self._counts: dict[str, dict[str, dict[str, int]]] = {}

    def record(self, context: str, method: str, veh_id: str) -> None:
        ctx_map = self._counts.setdefault(str(context), {})
        meth_map = ctx_map.setdefault(str(method), {})
        vid = str(veh_id)
        meth_map[vid] = meth_map.get(vid, 0) + 1

    def merge_from(self, other: RouteLeakageTracker) -> None:
        for ctx, ctx_map in other._counts.items():
            dst_ctx = self._counts.setdefault(ctx, {})
            for meth, meth_map in ctx_map.items():
                dst_meth = dst_ctx.setdefault(meth, {})
                for vid, cnt in meth_map.items():
                    dst_meth[vid] = dst_meth.get(vid, 0) + int(cnt)

    def summarize(
        self,
        *,
        av_ids: Collection[str] = (),
        cyclist_ids: Collection[str] = (),
        role_by_vid: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        av_set = {str(v) for v in av_ids}
        cyc_set = {str(v) for v in cyclist_ids}
        roles = role_by_vid or {}

        def _classify(vid: str) -> str:
            if vid in cyc_set:
                return "cyclist"
            if vid in av_set:
                return "av"
            r = roles.get(vid)
            if r in ("av", "cyclist", "motor", "other"):
                return r
            return "unknown"

        def _build_bucket() -> dict[str, Any]:
            return {
                "total_calls": 0,
                "getRoute_calls": 0,
                "getRouteIndex_calls": 0,
                "by_role": {
                    role: {"getRoute": 0, "getRouteIndex": 0, "total": 0}
                    for role in ("av", "cyclist", "motor", "other", "unknown")
                },
                "cyclist_ids_queried": set(),
            }

        def _finalize_bucket(b: dict[str, Any]) -> dict[str, Any]:
            cyc = b["by_role"]["cyclist"]
            return {
                "total_calls": int(b["total_calls"]),
                "getRoute_calls": int(b["getRoute_calls"]),
                "getRouteIndex_calls": int(b["getRouteIndex_calls"]),
                "cyclist_get_route_calls": int(cyc["getRoute"]),
                "cyclist_get_route_index_calls": int(cyc["getRouteIndex"]),
                "cyclist_total_route_calls": int(cyc["total"]),
                "cyclist_ids_queried": sorted(b["cyclist_ids_queried"]),
                "by_role": {
                    role: {
                        "getRoute": int(vals["getRoute"]),
                        "getRouteIndex": int(vals["getRouteIndex"]),
                        "total": int(vals["total"]),
                    }
                    for role, vals in b["by_role"].items()
                },
                "passed": int(cyc["total"]) == 0,
            }

        overall = _build_bucket()
        by_context: dict[str, dict[str, Any]] = {}
        for ctx in sorted(self._counts.keys()):
            cb = _build_bucket()
            for meth, vid_counts in self._counts[ctx].items():
                for vid, cnt in vid_counts.items():
                    c = int(cnt)
                    role = _classify(vid)
                    for target in (cb, overall):
                        target["total_calls"] += c
                        if meth == "getRoute":
                            target["getRoute_calls"] += c
                        elif meth == "getRouteIndex":
                            target["getRouteIndex_calls"] += c
                        if meth in ("getRoute", "getRouteIndex"):
                            target["by_role"][role][meth] += c
                        target["by_role"][role]["total"] += c
                        if role == "cyclist" and c > 0:
                            target["cyclist_ids_queried"].add(vid)
            by_context[ctx] = _finalize_bucket(cb)

        fin_overall = _finalize_bucket(overall)
        return {
            "overall": fin_overall,
            "by_context": by_context,
            "passed": bool(fin_overall["passed"]),
        }


class _RouteAuditVehicleAPIProxy:
    """Transparent proxy around ``conn.vehicle`` logging ``setSpeed``, ``getRoute``, and ``getRouteIndex``."""

    def __init__(
        self,
        vehicle_api: Any,
        *,
        on_set_speed: Callable[[str, float, bool, str | None], None] | None,
        route_tracker: RouteLeakageTracker | None,
        context: str,
    ) -> None:
        object.__setattr__(self, "_wrapped_vehicle", vehicle_api)
        object.__setattr__(self, "_on_set_speed", on_set_speed)
        object.__setattr__(self, "_route_tracker", route_tracker)
        object.__setattr__(self, "_context", str(context))

    def setSpeed(self, vehID: str, speed: float) -> Any:
        veh_api = object.__getattribute__(self, "_wrapped_vehicle")
        cb = object.__getattribute__(self, "_on_set_speed")
        try:
            res = veh_api.setSpeed(vehID, speed)
        except Exception as exc:
            if cb is not None:
                msg = str(exc).strip()
                reason = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
                cb(str(vehID), float(speed), False, reason)
            raise
        if cb is not None:
            cb(str(vehID), float(speed), True, None)
        return res

    def getRoute(self, vehID: str) -> Any:
        tracker = object.__getattribute__(self, "_route_tracker")
        if tracker is not None:
            tracker.record(object.__getattribute__(self, "_context"), "getRoute", str(vehID))
        return object.__getattribute__(self, "_wrapped_vehicle").getRoute(vehID)

    def getRouteIndex(self, vehID: str) -> Any:
        tracker = object.__getattribute__(self, "_route_tracker")
        if tracker is not None:
            tracker.record(object.__getattribute__(self, "_context"), "getRouteIndex", str(vehID))
        return object.__getattribute__(self, "_wrapped_vehicle").getRouteIndex(vehID)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_wrapped_vehicle"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_wrapped_vehicle"), name, value)


class _RouteAuditConnObserver:
    """Transparent read-only wrapper around a TraCI/libsumo connection."""

    def __init__(
        self,
        conn: Any,
        *,
        on_set_speed: Callable[[str, float, bool, str | None], None] | None = None,
        route_tracker: RouteLeakageTracker | None = None,
        context: str = "env_legacy_obs_or_step",
    ) -> None:
        object.__setattr__(self, "_wrapped_conn", conn)
        object.__setattr__(self, "_on_set_speed", on_set_speed)
        object.__setattr__(self, "_route_tracker", route_tracker)
        object.__setattr__(self, "_context", str(context))
        object.__setattr__(self, "_vehicle_proxy", None)

    @property
    def vehicle(self) -> Any:
        vp = object.__getattribute__(self, "_vehicle_proxy")
        if vp is None:
            raw_veh = object.__getattribute__(self, "_wrapped_conn").vehicle
            vp = _RouteAuditVehicleAPIProxy(
                raw_veh,
                on_set_speed=object.__getattribute__(self, "_on_set_speed"),
                route_tracker=object.__getattribute__(self, "_route_tracker"),
                context=object.__getattribute__(self, "_context"),
            )
            object.__setattr__(self, "_vehicle_proxy", vp)
        return vp

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_wrapped_conn"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_wrapped_conn"), name, value)


class RouteAuditBackendProxy(ReadOnlyBackendProxy):
    """Phase 1 backend proxy extended to count env-initiated ``getRoute``/``getRouteIndex`` calls.

    ``step()`` still passes the unwrapped ``backend.conn`` to ``on_after_substep`` so the
    side-channel's ground-truth exposure reads are never counted as env/obs leakage.
    """

    def __init__(
        self,
        backend: Any,
        on_after_step: Callable[[Any], None],
        *,
        on_set_speed: Callable[[str, float, bool, str | None], None] | None = None,
        route_tracker: RouteLeakageTracker | None = None,
        context: str = "env_legacy_obs_or_step",
    ) -> None:
        super().__init__(backend, on_after_step, on_set_speed=on_set_speed)
        object.__setattr__(self, "_route_tracker", route_tracker)
        object.__setattr__(self, "_route_context", str(context))

    def _wrap_conn(self, real_conn: Any) -> Any:
        cb = object.__getattribute__(self, "_on_set_speed")
        tracker = object.__getattribute__(self, "_route_tracker")
        if (cb is None and tracker is None) or real_conn is None:
            return real_conn
        cached_raw = object.__getattribute__(self, "_cached_raw_conn")
        cached_wrapped = object.__getattribute__(self, "_cached_wrapped_conn")
        if cached_raw is real_conn and cached_wrapped is not None:
            return cached_wrapped
        wrapped = _RouteAuditConnObserver(
            real_conn,
            on_set_speed=cb,
            route_tracker=tracker,
            context=object.__getattribute__(self, "_route_context"),
        )
        object.__setattr__(self, "_cached_raw_conn", real_conn)
        object.__setattr__(self, "_cached_wrapped_conn", wrapped)
        return wrapped


# ---------------------------------------------------------------------------
# TTC < 3 s missed-selection metrics (reusing events.py swept-OBB TTC)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TTCMissedObservation:
    """One qualifying ``(AV, cyclist)`` pair at a decision step with finite swept-OBB TTC."""

    run_id: str
    env_id: str
    episode_id: str
    decision_step: int
    substep: int | None
    av_id: str
    bike_id: str
    ttc_s: float
    euclid_dist_m: float
    in_perception_range: bool
    selected: bool

    @property
    def instance_key(self) -> tuple[str, str, str, int, str, str]:
        return (
            self.run_id,
            self.env_id,
            self.episode_id,
            self.decision_step,
            self.av_id,
            self.bike_id,
        )

    @property
    def decision_key(self) -> tuple[str, str, str, int, str]:
        return (
            self.run_id,
            self.env_id,
            self.episode_id,
            self.decision_step,
            self.av_id,
        )

    @property
    def episode_key(self) -> tuple[str, str, str]:
        return (self.run_id, self.env_id, self.episode_id)


def summarize_ttc_missed_selection(
    observations: Sequence[TTCMissedObservation],
    *,
    lt_threshold_s: float = 3.0,
) -> dict[str, Any]:
    """Summarize missed-selection rates for strict ``TTC < lt_threshold_s`` cyclists.

    Uses the exact same three-level keys (object instance, AV decision, episode) as
    ``conflicts.summarize_exposure_and_missed_selection`` and strict ``validate_ratio``
    so zero denominators always yield ``None``.
    """
    thr = float(lt_threshold_s)
    if not math.isfinite(thr) or thr <= 0.0:
        raise ValueError(f"lt_threshold_s must be finite and > 0, got {lt_threshold_s!r}")

    qual_records = 0
    inst_selected: dict[tuple[str, str, str, int, str, str], bool] = {}
    inst_in_range: dict[tuple[str, str, str, int, str, str], bool] = {}
    dec_missed: dict[tuple[str, str, str, int, str], bool] = {}
    ep_missed: dict[tuple[str, str, str], bool] = {}

    for rec in observations:
        if not (math.isfinite(rec.ttc_s) and rec.ttc_s < thr):
            continue
        qual_records += 1
        ik = rec.instance_key
        inst_selected[ik] = inst_selected.get(ik, False) or bool(rec.selected)
        inst_in_range[ik] = inst_in_range.get(ik, False) or bool(rec.in_perception_range)
        dk = rec.decision_key
        dec_missed.setdefault(dk, False)
        ek = rec.episode_key
        ep_missed.setdefault(ek, False)
        if not rec.selected:
            dec_missed[dk] = True
            ep_missed[ek] = True

    qual_inst = len(inst_selected)
    missed_inst = sum(1 for sel in inst_selected.values() if not sel)
    in_range_inst = sum(1 for in_r in inst_in_range.values() if in_r)
    in_range_missed = sum(
        1 for ik, sel in inst_selected.items() if (not sel) and inst_in_range[ik]
    )
    out_of_range_inst = qual_inst - in_range_inst
    qual_dec = len(dec_missed)
    missed_dec = sum(1 for m in dec_missed.values() if m)
    qual_ep = len(ep_missed)
    missed_ep = sum(1 for m in ep_missed.values() if m)

    return {
        "threshold_s": thr,
        "strict_inequality": True,
        "qualifying_records": qual_records,
        "qualifying_instances": qual_inst,
        "missed_instances": missed_inst,
        "instance_missed_rate": validate_ratio(
            "ttc_missed.instance_missed_rate", missed_inst, qual_inst
        ),
        "qualifying_decisions": qual_dec,
        "missed_decisions": missed_dec,
        "decision_missed_rate": validate_ratio(
            "ttc_missed.decision_missed_rate", missed_dec, qual_dec
        ),
        "qualifying_episodes": qual_ep,
        "missed_episodes": missed_ep,
        "episode_missed_rate": validate_ratio(
            "ttc_missed.episode_missed_rate", missed_ep, qual_ep
        ),
        "in_range_qualifying_instances": in_range_inst,
        "in_range_missed_instances": in_range_missed,
        "in_range_instance_missed_rate": validate_ratio(
            "ttc_missed.in_range_instance_missed_rate", in_range_missed, in_range_inst
        ),
        "out_of_range_instances": out_of_range_inst,
    }


def _compute_exposure_delta(
    nearest_summary: Mapping[str, Any],
    relevance_summary: Mapping[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in ("approaching", "approaching_or_inside"):
        n_ov = nearest_summary[mode]["overall"]
        r_ov = relevance_summary[mode]["overall"]
        out[mode] = {
            "missed_instances_delta": int(r_ov["missed_instances"]) - int(n_ov["missed_instances"]),
            "missed_decisions_delta": int(r_ov["missed_decisions"]) - int(n_ov["missed_decisions"]),
            "missed_episodes_delta": int(r_ov["missed_episodes"]) - int(n_ov["missed_episodes"]),
            "instance_missed_rate_delta": (
                None
                if (n_ov["instance_missed_rate"] is None or r_ov["instance_missed_rate"] is None)
                else float(r_ov["instance_missed_rate"]) - float(n_ov["instance_missed_rate"])
            ),
            "decision_missed_rate_delta": (
                None
                if (n_ov["decision_missed_rate"] is None or r_ov["decision_missed_rate"] is None)
                else float(r_ov["decision_missed_rate"]) - float(n_ov["decision_missed_rate"])
            ),
            "episode_missed_rate_delta": (
                None
                if (n_ov["episode_missed_rate"] is None or r_ov["episode_missed_rate"] is None)
                else float(r_ov["episode_missed_rate"]) - float(n_ov["episode_missed_rate"])
            ),
        }
    return out


def _compute_ttc_delta(
    nearest_summary: Mapping[str, Any],
    relevance_summary: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "missed_instances_delta": int(relevance_summary["missed_instances"])
        - int(nearest_summary["missed_instances"]),
        "missed_decisions_delta": int(relevance_summary["missed_decisions"])
        - int(nearest_summary["missed_decisions"]),
        "missed_episodes_delta": int(relevance_summary["missed_episodes"])
        - int(nearest_summary["missed_episodes"]),
        "instance_missed_rate_delta": (
            None
            if (
                nearest_summary["instance_missed_rate"] is None
                or relevance_summary["instance_missed_rate"] is None
            )
            else float(relevance_summary["instance_missed_rate"])
            - float(nearest_summary["instance_missed_rate"])
        ),
        "decision_missed_rate_delta": (
            None
            if (
                nearest_summary["decision_missed_rate"] is None
                or relevance_summary["decision_missed_rate"] is None
            )
            else float(relevance_summary["decision_missed_rate"])
            - float(nearest_summary["decision_missed_rate"])
        ),
        "episode_missed_rate_delta": (
            None
            if (
                nearest_summary["episode_missed_rate"] is None
                or relevance_summary["episode_missed_rate"] is None
            )
            else float(relevance_summary["episode_missed_rate"])
            - float(nearest_summary["episode_missed_rate"])
        ),
    }


# ---------------------------------------------------------------------------
# M1 feature validity statistics (from built m1_row / m1_row_rel vectors)
# ---------------------------------------------------------------------------


class RowFeatureValidityTracker:
    """Aggregates validity statistics directly from built M1 ``row_features=True`` vectors."""

    def __init__(
        self,
        *,
        legacy_ego_dim: int,
        legacy_cyc_dim: int,
        max_cyclists: int,
        ego_row_dim: int = DEFAULT_EGO_ROW_DIM,
        cyc_row_dim: int = DEFAULT_CYC_ROW_DIM,
        tls_categories: Sequence[str] = DEFAULT_TLS_CATEGORIES,
    ) -> None:
        self.legacy_ego_dim = int(legacy_ego_dim)
        self.legacy_cyc_dim = int(legacy_cyc_dim)
        self.max_cyclists = int(max_cyclists)
        self.ego_row_dim = int(ego_row_dim)
        self.cyc_row_dim = int(cyc_row_dim)
        self.tls_categories: tuple[str, ...] = tuple(str(c) for c in tls_categories)
        if len(self.tls_categories) != 7:
            raise ValueError(
                f"Expected 7 TLS categories, got {len(self.tls_categories)}: {self.tls_categories}"
            )

        self.ego_decisions: int = 0
        self.non_finite_obs_count: int = 0
        self.invalid_tls_onehot_count: int = 0
        self.tls_category_counts: dict[str, int] = {cat: 0 for cat in self.tls_categories}
        self.next_zone_valid_count: int = 0
        self.zone_row_valid_count: int = 0
        self.zone_row_invalid_given_next_zone_count: int = 0
        self.zone_row_valid_when_next_zone_invalid_count: int = 0
        self.zone_is_crossing_count: int = 0
        self.zone_is_merge_count: int = 0
        self.ego_must_yield_count: int = 0
        self.ego_inside_zone_count: int = 0

        self.populated_cyclist_slots: int = 0
        self.conflict_relevant_slots: int = 0
        self.interval_valid_0_slots: int = 0
        self.interval_valid_0_given_relevant: int = 0
        self.interval_valid_0_given_irrelevant: int = 0
        self.cyclist_inside_zone_slots: int = 0
        self.cyclist_has_priority_given_relevant: int = 0
        self.priority_valid_given_relevant: int = 0
        self.priority_invalid_given_relevant: int = 0
        self.priority_valid_when_irrelevant: int = 0

    def record(self, obs: np.ndarray) -> None:
        arr = np.asarray(obs, dtype=np.float32)
        if not bool(np.isfinite(arr).all()):
            self.non_finite_obs_count += 1
        self.ego_decisions += 1

        if self.ego_row_dim < 15:
            raise ValueError(
                f"Expected ego_row_dim >= 15 (including zone_row_valid at [14]), got {self.ego_row_dim}"
            )
        if self.cyc_row_dim < 9:
            raise ValueError(
                f"Expected cyc_row_dim >= 9 (including priority_valid at [8]), got {self.cyc_row_dim}"
            )
        ego_row = arr[self.legacy_ego_dim : self.legacy_ego_dim + self.ego_row_dim]
        if ego_row.shape[0] != self.ego_row_dim:
            raise ValueError(
                f"Observation too short for ego RoW block: got {arr.shape[0]}, "
                f"need >= {self.legacy_ego_dim + self.ego_row_dim}"
            )

        tls_oh = ego_row[0:7]
        oh_sum = float(np.sum(tls_oh))
        max_idx = int(np.argmax(tls_oh))
        if abs(oh_sum - 1.0) > 1e-4 or float(tls_oh[max_idx]) < 0.99:
            self.invalid_tls_onehot_count += 1
        else:
            cat = self.tls_categories[max_idx]
            self.tls_category_counts[cat] += 1

        zone_row_valid = float(ego_row[14]) > 0.5
        if float(ego_row[7]) > 0.5:
            self.next_zone_valid_count += 1
            if zone_row_valid:
                self.zone_row_valid_count += 1
            else:
                self.zone_row_invalid_given_next_zone_count += 1
            if float(ego_row[8]) > 0.5:
                self.zone_is_crossing_count += 1
            if float(ego_row[9]) > 0.5:
                self.zone_is_merge_count += 1
            if float(ego_row[10]) > 0.5:
                self.ego_must_yield_count += 1
            if float(ego_row[13]) > 0.5:
                self.ego_inside_zone_count += 1
        elif zone_row_valid:
            self.zone_row_valid_when_next_zone_invalid_count += 1

        cyc_offset = self.legacy_ego_dim + self.ego_row_dim
        cyc_stride = self.legacy_cyc_dim + self.cyc_row_dim
        for slot_idx in range(self.max_cyclists):
            base = cyc_offset + slot_idx * cyc_stride
            if float(arr[base + 0]) <= 0.0:
                continue
            self.populated_cyclist_slots += 1
            cyc_row = arr[base + self.legacy_cyc_dim : base + cyc_stride]
            is_rel = float(cyc_row[0]) > 0.5
            is_valid_iv = float(cyc_row[6]) > 0.5
            is_prio_valid = float(cyc_row[8]) > 0.5
            if not is_valid_iv:
                self.interval_valid_0_slots += 1
            if is_rel:
                self.conflict_relevant_slots += 1
                if not is_valid_iv:
                    self.interval_valid_0_given_relevant += 1
                if float(cyc_row[3]) > 0.5:
                    self.cyclist_inside_zone_slots += 1
                if float(cyc_row[7]) > 0.5:
                    self.cyclist_has_priority_given_relevant += 1
                if is_prio_valid:
                    self.priority_valid_given_relevant += 1
                else:
                    self.priority_invalid_given_relevant += 1
            else:
                if not is_valid_iv:
                    self.interval_valid_0_given_irrelevant += 1
                if is_prio_valid:
                    self.priority_valid_when_irrelevant += 1

    def merge_from(self, other: RowFeatureValidityTracker) -> None:
        self.ego_decisions += other.ego_decisions
        self.non_finite_obs_count += other.non_finite_obs_count
        self.invalid_tls_onehot_count += other.invalid_tls_onehot_count
        for cat in self.tls_categories:
            self.tls_category_counts[cat] += other.tls_category_counts.get(cat, 0)
        self.next_zone_valid_count += other.next_zone_valid_count
        self.zone_row_valid_count += other.zone_row_valid_count
        self.zone_row_invalid_given_next_zone_count += other.zone_row_invalid_given_next_zone_count
        self.zone_row_valid_when_next_zone_invalid_count += (
            other.zone_row_valid_when_next_zone_invalid_count
        )
        self.zone_is_crossing_count += other.zone_is_crossing_count
        self.zone_is_merge_count += other.zone_is_merge_count
        self.ego_must_yield_count += other.ego_must_yield_count
        self.ego_inside_zone_count += other.ego_inside_zone_count
        self.populated_cyclist_slots += other.populated_cyclist_slots
        self.conflict_relevant_slots += other.conflict_relevant_slots
        self.interval_valid_0_slots += other.interval_valid_0_slots
        self.interval_valid_0_given_relevant += other.interval_valid_0_given_relevant
        self.interval_valid_0_given_irrelevant += other.interval_valid_0_given_irrelevant
        self.cyclist_inside_zone_slots += other.cyclist_inside_zone_slots
        self.cyclist_has_priority_given_relevant += other.cyclist_has_priority_given_relevant
        self.priority_valid_given_relevant += other.priority_valid_given_relevant
        self.priority_invalid_given_relevant += other.priority_invalid_given_relevant
        self.priority_valid_when_irrelevant += other.priority_valid_when_irrelevant

    def to_dict(self) -> dict[str, Any]:
        n_ego = self.ego_decisions
        n_nz = self.next_zone_valid_count
        n_cyc = self.populated_cyclist_slots
        n_rel = self.conflict_relevant_slots
        n_irrel = n_cyc - n_rel
        qf_cnt = self.tls_category_counts.get("query_failed", 0)
        nl_cnt = self.tls_category_counts.get("no_light", 0)
        return {
            "ego_decisions": n_ego,
            "non_finite_obs_count": self.non_finite_obs_count,
            "invalid_tls_onehot_count": self.invalid_tls_onehot_count,
            "tls_category_counts": dict(self.tls_category_counts),
            "tls_category_rates": {
                cat: validate_ratio(f"validity.tls.{cat}", cnt, n_ego)
                for cat, cnt in self.tls_category_counts.items()
            },
            "query_failed_count": qf_cnt,
            "query_failed_rate": validate_ratio("validity.query_failed_rate", qf_cnt, n_ego),
            "no_light_count": nl_cnt,
            "no_light_rate": validate_ratio("validity.no_light_rate", nl_cnt, n_ego),
            "next_zone_valid_count": n_nz,
            "next_zone_valid_rate": validate_ratio("validity.next_zone_valid_rate", n_nz, n_ego),
            "zone_row_valid_count": self.zone_row_valid_count,
            "zone_row_invalid_given_next_zone_count": self.zone_row_invalid_given_next_zone_count,
            "zone_row_valid_rate_given_next_zone": validate_ratio(
                "validity.zone_row_valid_given_next_zone", self.zone_row_valid_count, n_nz
            ),
            "zone_row_valid_when_next_zone_invalid_count": (
                self.zone_row_valid_when_next_zone_invalid_count
            ),
            "zone_is_crossing_count": self.zone_is_crossing_count,
            "zone_is_crossing_rate_given_valid": validate_ratio(
                "validity.zone_is_crossing_given_valid", self.zone_is_crossing_count, n_nz
            ),
            "zone_is_merge_count": self.zone_is_merge_count,
            "zone_is_merge_rate_given_valid": validate_ratio(
                "validity.zone_is_merge_given_valid", self.zone_is_merge_count, n_nz
            ),
            "ego_must_yield_count": self.ego_must_yield_count,
            "ego_must_yield_rate_given_valid": validate_ratio(
                "validity.ego_must_yield_given_valid", self.ego_must_yield_count, n_nz
            ),
            "ego_inside_zone_count": self.ego_inside_zone_count,
            "ego_inside_zone_rate_given_valid": validate_ratio(
                "validity.ego_inside_zone_given_valid", self.ego_inside_zone_count, n_nz
            ),
            "populated_cyclist_slots": n_cyc,
            "conflict_relevant_slots": n_rel,
            "conflict_relevant_rate": validate_ratio(
                "validity.conflict_relevant_rate", n_rel, n_cyc
            ),
            "interval_valid_0_count": self.interval_valid_0_slots,
            "interval_valid_0_rate": validate_ratio(
                "validity.interval_valid_0_rate", self.interval_valid_0_slots, n_cyc
            ),
            "interval_valid_0_given_relevant_count": self.interval_valid_0_given_relevant,
            "interval_valid_0_given_relevant_rate": validate_ratio(
                "validity.interval_valid_0_given_relevant_rate",
                self.interval_valid_0_given_relevant,
                n_rel,
            ),
            "interval_valid_0_given_irrelevant_count": self.interval_valid_0_given_irrelevant,
            "interval_valid_0_given_irrelevant_rate": validate_ratio(
                "validity.interval_valid_0_given_irrelevant_rate",
                self.interval_valid_0_given_irrelevant,
                n_irrel,
            ),
            "cyclist_inside_zone_given_relevant_count": self.cyclist_inside_zone_slots,
            "cyclist_has_priority_given_relevant_count": self.cyclist_has_priority_given_relevant,
            "priority_valid_given_relevant_count": self.priority_valid_given_relevant,
            "priority_invalid_given_relevant_count": self.priority_invalid_given_relevant,
            "priority_valid_given_relevant_rate": validate_ratio(
                "validity.priority_valid_given_relevant_rate",
                self.priority_valid_given_relevant,
                n_rel,
            ),
            "priority_valid_when_irrelevant_count": self.priority_valid_when_irrelevant,
        }


# ---------------------------------------------------------------------------
# Shadow snapshot construction, slot ordering, & route-mutation invariance
# ---------------------------------------------------------------------------


def _clone_vehicle_state(
    vs: VehicleState,
    *,
    road_id: str | None = None,
    lane_id: str | None = None,
    lane_pos: float | None = None,
    lane_length: float | None = None,
    route: tuple[str, ...] | None = None,
    route_index: int | None = None,
) -> VehicleState:
    return VehicleState(
        veh_id=vs.veh_id,
        x=vs.x,
        y=vs.y,
        speed=vs.speed,
        angle_deg=vs.angle_deg,
        vx=vs.vx,
        vy=vs.vy,
        accel=vs.accel,
        vclass=vs.vclass,
        is_av=vs.is_av,
        road_id=vs.road_id if road_id is None else road_id,
        lane_id=vs.lane_id if lane_id is None else lane_id,
        lane_index=vs.lane_index,
        num_lanes=vs.num_lanes,
        lane_pos=vs.lane_pos if lane_pos is None else lane_pos,
        lane_length=vs.lane_length if lane_length is None else lane_length,
        route_progress=vs.route_progress,
        distance_traveled=vs.distance_traveled,
        dist_to_junction=vs.dist_to_junction,
        is_in_junction=vs.is_in_junction,
        tls_dist=vs.tls_dist,
        tls_state=vs.tls_state,
        tls_is_green_or_none=vs.tls_is_green_or_none,
        length=vs.length,
        width=vs.width,
        max_speed=vs.max_speed,
        remaining_distance=vs.remaining_distance,
        next_turn_intent=vs.next_turn_intent,
        leader_gap=vs.leader_gap,
        allowed_speed=vs.allowed_speed,
        route=vs.route if route is None else route,
        route_index=vs.route_index if route_index is None else route_index,
    )


def build_shadow_m1_snapshot(
    obs_snapshot: SimSnapshot,
    real_snap: RealSubstepSnapshot,
    *,
    cyclist_vclass: str = "bicycle",
) -> SimSnapshot:
    """Build a strictly decoupled M1 shadow ``SimSnapshot`` with real cyclist lane state and zero cyclist routes."""
    vehicles: dict[str, VehicleState] = {}
    for vid, vs in obs_snapshot.vehicles.items():
        if vs.vclass == cyclist_vclass:
            real_vs = real_snap.vehicles.get(vid)
            if real_vs is not None and real_vs.lane_id is not None:
                eff_lane_id = str(real_vs.lane_id)
                eff_lane_pos = (
                    float(real_vs.lane_pos)
                    if real_vs.lane_pos is not None and math.isfinite(real_vs.lane_pos)
                    else 0.0
                )
                eff_lane_length = (
                    float(real_vs.lane_length)
                    if real_vs.lane_length is not None and math.isfinite(real_vs.lane_length)
                    else 0.0
                )
                eff_road_id = (
                    eff_lane_id.rsplit("_", 1)[0]
                    if (eff_lane_id and not eff_lane_id.startswith(":") and "_" in eff_lane_id)
                    else vs.road_id
                )
            else:
                eff_lane_id = ""
                eff_lane_pos = 0.0
                eff_lane_length = 0.0
                eff_road_id = vs.road_id
            # Strip cyclist route / route_index so future cyclist routes cannot enter shadow obs.
            vehicles[vid] = _clone_vehicle_state(
                vs,
                road_id=eff_road_id,
                lane_id=eff_lane_id,
                lane_pos=eff_lane_pos,
                lane_length=eff_lane_length,
                route=(),
                route_index=0,
            )
        else:
            vehicles[vid] = _clone_vehicle_state(vs)

    kwargs: dict[str, Any] = {
        "sim_time": obs_snapshot.sim_time,
        "vehicles": vehicles,
        "av_ids": obs_snapshot.av_ids,
        "cyclist_ids": obs_snapshot.cyclist_ids,
        "collisions": obs_snapshot.collisions,
        "departed_ids": obs_snapshot.departed_ids,
        "arrived_ids": obs_snapshot.arrived_ids,
        "edge_vehicle_counts": dict(obs_snapshot.edge_vehicle_counts),
        "tls_states": dict(obs_snapshot.tls_states),
    }
    if not _snapshot_supports_tls_link_states():
        raise RuntimeError(
            "SimSnapshot does not expose `tls_link_states`; Phase 2 observation.py update is required."
        )
    kwargs["tls_link_states"] = dict(real_snap.live_tls_states)
    return SimSnapshot(**kwargs)


def mutate_cyclist_routes(
    snapshot: SimSnapshot,
    *,
    cyclist_vclass: str = "bicycle",
    cyclist_routes: Mapping[str, tuple[tuple[str, ...], int]] | None = None,
    default_route: tuple[str, ...] = MUTATED_CYCLIST_ROUTE,
    default_route_index: int = MUTATED_CYCLIST_ROUTE_INDEX,
) -> SimSnapshot:
    """Return a cloned ``SimSnapshot`` with mutated cyclist ``route`` and ``route_index``."""
    vehicles: dict[str, VehicleState] = {}
    for vid, vs in snapshot.vehicles.items():
        if vs.vclass == cyclist_vclass:
            if cyclist_routes is not None and vid in cyclist_routes:
                r, ri = cyclist_routes[vid]
                vehicles[vid] = _clone_vehicle_state(vs, route=tuple(r), route_index=int(ri))
            else:
                vehicles[vid] = _clone_vehicle_state(
                    vs, route=tuple(default_route), route_index=int(default_route_index)
                )
        else:
            vehicles[vid] = _clone_vehicle_state(vs)

    kwargs: dict[str, Any] = {
        "sim_time": snapshot.sim_time,
        "vehicles": vehicles,
        "av_ids": snapshot.av_ids,
        "cyclist_ids": snapshot.cyclist_ids,
        "collisions": snapshot.collisions,
        "departed_ids": snapshot.departed_ids,
        "arrived_ids": snapshot.arrived_ids,
        "edge_vehicle_counts": dict(snapshot.edge_vehicle_counts),
        "tls_states": dict(snapshot.tls_states),
    }
    if _snapshot_supports_tls_link_states():
        raw_tls = getattr(snapshot, "tls_link_states", None)
        kwargs["tls_link_states"] = dict(raw_tls) if raw_tls is not None else None
    return SimSnapshot(**kwargs)


def check_route_mutation_invariance(
    builder: ObservationBuilder,
    shadow_snap: SimSnapshot,
    agent_id: str,
    *,
    cyclist_vclass: str = "bicycle",
    real_cyclist_routes: Mapping[str, tuple[tuple[str, ...], int]] | None = None,
) -> tuple[bool, str | None]:
    """Assert bit-exact obs invariance when cyclist ``route`` and ``route_index`` are mutated."""
    obs_empty = builder.build_obs(shadow_snap, agent_id)
    if not bool(np.isfinite(obs_empty).all()):
        return False, "non_finite_obs_in_empty_route_snapshot"

    mutated_snap = mutate_cyclist_routes(
        shadow_snap,
        cyclist_vclass=cyclist_vclass,
    )
    obs_mut = builder.build_obs(mutated_snap, agent_id)
    if not np.array_equal(obs_empty, obs_mut):
        diff = np.abs(obs_empty - obs_mut)
        idx = int(np.argmax(diff))
        return False, (
            f"obs_changed_on_fake_route_mutation idx={idx} "
            f"empty={float(obs_empty[idx])} mutated={float(obs_mut[idx])}"
        )

    if real_cyclist_routes:
        real_snap = mutate_cyclist_routes(
            shadow_snap,
            cyclist_vclass=cyclist_vclass,
            cyclist_routes=real_cyclist_routes,
        )
        obs_real = builder.build_obs(real_snap, agent_id)
        if not np.array_equal(obs_empty, obs_real):
            diff = np.abs(obs_empty - obs_real)
            idx = int(np.argmax(diff))
            return False, (
                f"obs_changed_on_real_route_injection idx={idx} "
                f"empty={float(obs_empty[idx])} real={float(obs_real[idx])}"
            )
    return True, None


def compute_shadow_selected_cyclists_ordered(
    snapshot: SimSnapshot,
    agent_id: str,
    obs_config: ObservationConfig,
    *,
    cyclist_slot_order: str,
    row_context: Any = None,
    relevance_key_fn: Callable[..., tuple[Any, ...]] | None = None,
    prepared_occluders: Any = None,
) -> tuple[str, ...]:
    """Read-only exact replica of cyclist slot selection returning ordered selected IDs."""
    vehicles = getattr(snapshot, "vehicles", None)
    if not vehicles or agent_id not in vehicles:
        return ()
    ego = vehicles[agent_id]
    ego_x = getattr(ego, "x", None)
    ego_y = getattr(ego, "y", None)
    if ego_x is None or ego_y is None:
        return ()
    ego_xf = float(ego_x)
    ego_yf = float(ego_y)

    r_range = max(float(getattr(obs_config, "perception_range", 60.0)), 1e-6)
    r_sq = r_range * r_range
    ttc_h = max(float(getattr(obs_config, "ttc_horizon", 5.0)), 1e-6)
    cyc_vclass = str(getattr(obs_config, "cyclist_vclass", "bicycle"))
    max_cyclists = int(getattr(obs_config, "max_cyclists", 6))
    use_los = bool(getattr(obs_config, "cyclist_los_occlusion", False))

    prep = prepared_occluders
    compute_vis = None
    if use_los:
        from marl_decision.envs.visibility import (
            compute_cyclist_visibility_prepared,
            prepare_occluders,
        )

        compute_vis = compute_cyclist_visibility_prepared
        if prep is None:
            prep = prepare_occluders(vehicles.values(), cyclist_vclass=cyc_vclass)

    candidates: list[tuple[float, str, VehicleState]] = []
    for vid, other in vehicles.items():
        if vid == agent_id:
            continue
        if str(getattr(other, "vclass", "")) != cyc_vclass:
            continue
        ox = getattr(other, "x", None)
        oy = getattr(other, "y", None)
        if ox is None or oy is None:
            continue
        dx = float(ox) - ego_xf
        dy = float(oy) - ego_yf
        if dx * dx + dy * dy > r_sq:
            continue
        if use_los and compute_vis is not None:
            vis = compute_vis(
                ego,
                other,
                prep,
                perception_range=r_range,
                min_vis_ratio=float(getattr(obs_config, "los_min_vis_ratio", 0.3)),
                num_rays=int(getattr(obs_config, "los_num_rays", 5)),
            )
            if not vis.visible:
                continue
        candidates.append((math.hypot(dx, dy), str(vid), other))

    if cyclist_slot_order == "nearest":
        candidates.sort(key=lambda item: (item[0], item[1]))
    elif cyclist_slot_order == "relevance":
        key_fn = relevance_key_fn
        if key_fn is None:
            rf = _load_row_features_module()
            key_fn = rf.cyclist_relevance_key
        tls_link_states = getattr(snapshot, "tls_link_states", None)
        candidates.sort(
            key=lambda item: key_fn(
                row_context,
                ego,
                item[2],
                tls_link_states,
                euclid_dist=item[0],
                horizon_s=ttc_h,
            )
        )
    else:
        raise ValueError(
            f"Unsupported cyclist_slot_order {cyclist_slot_order!r}; expected 'nearest' or 'relevance'."
        )
    return tuple(vid for _, vid, _ in candidates[:max_cyclists])


def _probe_m1_collect_snapshot(
    raw_conn: Any,
    *,
    env: Any,
    route_tracker: RouteLeakageTracker,
    context: str = "direct_m1_collect_snapshot_probe",
) -> None:
    """Call ``collect_snapshot`` directly with M1 flags on a fresh read-only counting proxy.

    Uses fresh temporary caches so ``env`` state and caches are never mutated.
    """
    sig = inspect.signature(collect_snapshot)
    params = sig.parameters
    obs_cfg = env.obs_config
    probe_conn = _RouteAuditConnObserver(
        raw_conn,
        on_set_speed=None,
        route_tracker=route_tracker,
        context=context,
    )
    kwargs: dict[str, Any] = {
        "av_ids": tuple(env.possible_agents),
        "cyclist_vclass": obs_cfg.cyclist_vclass,
        "net": getattr(env, "_net", None),
        "perception_range": obs_cfg.perception_range,
        "vclass_cache": {},
        "route_cache": {},
        "static_cache": None,
        "only_av_allowed_speed": True,
        "collect_tls_states": True,
        "collect_cyclist_lane_state": True,
        "collect_tls_link_states": True,
    }
    if "row_features" in params:
        kwargs["row_features"] = True
    if "include_cyclist_lane_state" in params:
        kwargs["include_cyclist_lane_state"] = True
    filtered = {k: v for k, v in kwargs.items() if k in params}
    collect_snapshot(probe_conn, **filtered)


# ---------------------------------------------------------------------------
# Phase 2 Shadow M1 Observer (subclasses Phase 1 observer directly)
# ---------------------------------------------------------------------------


class _PolicyMaskAudit:
    """Compare two real batched inference paths while only legacy actions drive SUMO."""

    def __init__(self, controller: Any, observer: Phase2ShadowM1Observer, env: Any) -> None:
        self.controller = controller
        self.observer = observer
        self.probe = copy.deepcopy(controller)
        self.probe.stochastic = False  # Never advance the controller's sampling RNG.
        self.probe.configure_env(env, allow_slot_order_change=True)
        self.checked = self.input_diffs = self.safety_diffs = self.effective_diffs = 0
        self.first_failure: dict[str, Any] | None = None

    def reset(self, *, seed: int) -> None:
        self.controller.reset(seed=seed)
        self.probe.reset()

    def select_actions(self, obs: Mapping[str, np.ndarray], infos: Mapping[str, Any]) -> dict[str, int]:
        actions = self.controller.select_actions(obs, infos)
        active = [a for a in obs if infos[a].get("active", True)]
        if not active:
            return actions
        snap = self.observer.shadow_snapshot
        if snap is None:
            raise RuntimeError("Missing current shadow snapshot for active actors")
        builder = self.observer.shadow_builder_m1_rel
        rows = {a: builder.build_obs(snap, a) for a in active}
        shadow_infos = {
            a: {**infos[a], "shield_obs": builder.build_shield_obs(snap, a)}
            for a in active
        }
        self.probe.select_actions(rows, shadow_infos)
        left, right = self.controller.shield, self.probe.shield
        env_masks = np.stack([infos[a]["action_mask"] for a in active]).astype(bool)
        different_input = np.any(left.last_obs != right.last_obs, axis=1)
        different_safety = np.any(left.last_safety_mask != right.last_safety_mask, axis=1)
        left_allowed = env_masks & left.last_safety_mask & left.last_recovery_mask
        right_allowed = env_masks & right.last_safety_mask & right.last_recovery_mask
        different_effective = np.any(left_allowed != right_allowed, axis=1)
        self.checked += len(active)
        self.input_diffs += int(different_input.sum())
        self.safety_diffs += int(different_safety.sum())
        self.effective_diffs += int(different_effective.sum())
        bad = np.flatnonzero(different_input | different_safety | different_effective)
        if bad.size and self.first_failure is None:
            i = int(bad[0])
            self.first_failure = {
                "episode_id": self.observer._episode_id, "sim_time": snap.sim_time,
                "agent_id": active[i], "nearest": np.flatnonzero(left_allowed[i]).tolist(),
                "relevance": np.flatnonzero(right_allowed[i]).tolist(),
            }
        return actions

    def summary(self, expected: int) -> dict[str, Any]:
        return {
            "decisions_checked": self.checked,
            "shield_input_diffs": self.input_diffs,
            "safety_mask_diffs": self.safety_diffs,
            "effective_mask_diffs": self.effective_diffs,
            "first_failure": self.first_failure,
            "passed": self.checked == expected and self.checked > 0 and self.first_failure is None,
        }


class Phase2ShadowM1Observer(Phase1SideChannelObserver):
    """Phase 1 side-channel observer extended with read-only shadow M1 auditing and leakage checks."""

    def __init__(
        self,
        *,
        topology: NetTopology,
        extraction: ConflictExtractionResult,
        row_context: Any,
        base_obs_config: ObservationConfig,
        shadow_builder_nearest: ObservationBuilder | None = None,
        shadow_builder_relevance: ObservationBuilder | None = None,
        shadow_builder_m1_rel: ObservationBuilder | None = None,
        decoupling_shields: tuple[Any, Any, Any] | None = None,
        decoupling_shield_source: str = "unconfigured",
        decoupling_num_actions: int = 9,
        relevance_key_fn: Callable[..., tuple[Any, ...]] | None = None,
        tls_categories: Sequence[str] | None = None,
        ego_row_dim: int | None = None,
        cyc_row_dim: int | None = None,
        route_mutation_check_interval: int = 1,
        probe_m1_collect_snapshot: bool = True,
        probe_m1_collect_snapshot_interval: int = 25,
        cyclist_vclass: str = "bicycle",
        exposure_distance_m: float = DEFAULT_EXPOSURE_DISTANCE_M,
        near_junction_distance_m: float = DEFAULT_NEAR_JUNCTION_DISTANCE_M,
        exposure_tls_buckets: tuple[str, ...] | None = ("g/G",),
        pet_config: PETMatchingConfig | None = None,
        ttc_config: TTCConfig | None = None,
        smoothness_config: SmoothnessConfig | None = None,
    ) -> None:
        super().__init__(
            topology=topology,
            extraction=extraction,
            cyclist_vclass=cyclist_vclass,
            exposure_distance_m=exposure_distance_m,
            near_junction_distance_m=near_junction_distance_m,
            exposure_tls_buckets=exposure_tls_buckets,
            pet_config=pet_config,
            ttc_config=ttc_config,
            smoothness_config=smoothness_config,
        )
        self.row_context = row_context
        self.base_obs_config = base_obs_config
        self.legacy_builder = ObservationBuilder(base_obs_config)
        if shadow_builder_nearest is not None:
            self.shadow_obs_cfg_nearest = getattr(shadow_builder_nearest, "config", base_obs_config)
            self.shadow_builder_nearest = shadow_builder_nearest
        else:
            self.shadow_obs_cfg_nearest = _build_m1_obs_config(
                base_obs_config,
                row_features=True,
                cyclist_slot_order="nearest",
                shield_cyclist_slot_order="nearest",
            )
            self.shadow_builder_nearest = _construct_shadow_builder(
                self.shadow_obs_cfg_nearest, row_context
            )
        if shadow_builder_relevance is not None:
            self.shadow_obs_cfg_relevance = getattr(
                shadow_builder_relevance, "config", base_obs_config
            )
            self.shadow_builder_relevance = shadow_builder_relevance
        else:
            self.shadow_obs_cfg_relevance = _build_m1_obs_config(
                base_obs_config,
                row_features=True,
                cyclist_slot_order="relevance",
                shield_cyclist_slot_order="nearest",
            )
            self.shadow_builder_relevance = _construct_shadow_builder(
                self.shadow_obs_cfg_relevance, row_context
            )
        if shadow_builder_m1_rel is not None:
            self.shadow_obs_cfg_m1_rel = getattr(
                shadow_builder_m1_rel, "config", base_obs_config
            )
            self.shadow_builder_m1_rel = shadow_builder_m1_rel
        else:
            self.shadow_obs_cfg_m1_rel = _build_m1_obs_config(
                base_obs_config,
                row_features=False,
                cyclist_slot_order="relevance",
                shield_cyclist_slot_order="nearest",
            )
            self.shadow_builder_m1_rel = _construct_shadow_builder(
                self.shadow_obs_cfg_m1_rel, row_context
            )
        self.decoupling_shields = decoupling_shields
        self.decoupling_shield_source = str(decoupling_shield_source)
        self.decoupling_num_actions = int(decoupling_num_actions)
        self.relevance_key_fn = relevance_key_fn
        self.tls_categories: tuple[str, ...] = (
            tuple(tls_categories) if tls_categories is not None else DEFAULT_TLS_CATEGORIES
        )
        self.ego_row_dim = int(ego_row_dim) if ego_row_dim is not None else DEFAULT_EGO_ROW_DIM
        self.cyc_row_dim = int(cyc_row_dim) if cyc_row_dim is not None else DEFAULT_CYC_ROW_DIM
        self.route_mutation_check_interval = max(1, int(route_mutation_check_interval))
        self.probe_m1_collect_snapshot = bool(probe_m1_collect_snapshot)
        self.probe_m1_collect_snapshot_interval = max(1, int(probe_m1_collect_snapshot_interval))

        self.shadow_snapshot: SimSnapshot | None = None
        # Per-episode shadow state initialized in begin_episode
        self._route_tracker = RouteLeakageTracker()
        self._exposure_observations_rel: list[ExposureObservation] = []
        self._ttc_missed_nearest: list[TTCMissedObservation] = []
        self._ttc_missed_relevance: list[TTCMissedObservation] = []
        self._validity_nearest = self._new_validity_tracker()
        self._validity_relevance = self._new_validity_tracker()
        self._decisions_evaluated: int = 0
        self._decisions_with_cyclists_in_snap: int = 0
        self._set_changed_decisions: int = 0
        self._order_changed_decisions: int = 0
        self._decouple_stats: dict[str, Any] = self._new_decouple_stats()
        self._mutation_checks_run: int = 0
        self._mutation_checks_passed: int = 0
        self._mutation_checks_failed: int = 0
        self._first_mutation_failure: dict[str, Any] | None = None
        self._m1_probe_calls: int = 0
        self._m1_probe_errors: list[str] = []
        self._last_shadow_episode_data: dict[str, Any] = {}

    @staticmethod
    def _new_decouple_stats() -> dict[str, Any]:
        return {
            "decisions_checked": 0,
            "decisions_with_set_changed": 0,
            "decisions_with_order_changed": 0,
            "legacy_shadow_vs_obs_byte_diffs": 0,
            "m1_rel_shield_obs_byte_diffs": 0,
            "m1_row_rel_shield_obs_byte_diffs": 0,
            "m1_rel_shield_mask_diffs": 0,
            "m1_row_rel_shield_mask_diffs": 0,
            "m1_rel_shield_mask_diffs_on_set_changed": 0,
            "m1_row_rel_shield_mask_diffs_on_set_changed": 0,
            "m1_rel_shield_mask_diffs_on_order_changed": 0,
            "m1_row_rel_shield_mask_diffs_on_order_changed": 0,
            "first_failure": None,
        }

    def set_decoupling_shields(
        self,
        shields: tuple[Any, Any, Any],
        *,
        source: str,
    ) -> None:
        self.decoupling_shields = shields
        self.decoupling_shield_source = str(source)

    def _new_validity_tracker(self) -> RowFeatureValidityTracker:
        return RowFeatureValidityTracker(
            legacy_ego_dim=self.legacy_builder.ego_dim,
            legacy_cyc_dim=self.legacy_builder.cyclist_slot_dim,
            max_cyclists=self.base_obs_config.max_cyclists,
            ego_row_dim=self.ego_row_dim,
            cyc_row_dim=self.cyc_row_dim,
            tls_categories=self.tls_categories,
        )

    def attach(self, env: Any) -> ReadOnlyBackendProxy:
        """Attach ``RouteAuditBackendProxy`` around ``env._backend`` cleanly."""
        if self._attached_env is not None:
            self.detach()
        original = env._backend
        if isinstance(original, ReadOnlyBackendProxy):
            original = original.wrapped_backend
        proxy = RouteAuditBackendProxy(
            original,
            self._on_after_substep,
            on_set_speed=self._on_set_speed,
            route_tracker=self._route_tracker,
            context="env_legacy_obs_or_step",
        )
        env._backend = proxy
        self._attached_env = env
        self._original_backend = original
        self.sync_env_config(env)
        return proxy

    def begin_episode(
        self,
        *,
        run_id: str,
        env_id: str,
        episode_id: str,
        possible_agents: Sequence[str],
        control_mode: str = "rl",
        sim_step_length: float = 0.1,
        enforce_red_light_stop: bool | None = None,
        smooth_red_light: bool | None = None,
        yield_decel: float | None = None,
    ) -> None:
        super().begin_episode(
            run_id=run_id,
            env_id=env_id,
            episode_id=episode_id,
            possible_agents=possible_agents,
            control_mode=control_mode,
            sim_step_length=sim_step_length,
            enforce_red_light_stop=enforce_red_light_stop,
            smooth_red_light=smooth_red_light,
            yield_decel=yield_decel,
        )
        self._route_tracker = RouteLeakageTracker()
        # Update proxy's tracker reference to the fresh per-episode tracker.
        if self._attached_env is not None and isinstance(
            getattr(self._attached_env, "_backend", None), RouteAuditBackendProxy
        ):
            object.__setattr__(self._attached_env._backend, "_route_tracker", self._route_tracker)
            object.__setattr__(self._attached_env._backend, "_cached_raw_conn", None)
            object.__setattr__(self._attached_env._backend, "_cached_wrapped_conn", None)

        self._exposure_observations_rel = []
        self._ttc_missed_nearest = []
        self._ttc_missed_relevance = []
        self._validity_nearest = self._new_validity_tracker()
        self._validity_relevance = self._new_validity_tracker()
        self._decisions_evaluated = 0
        self._decisions_with_cyclists_in_snap = 0
        self._set_changed_decisions = 0
        self._order_changed_decisions = 0
        self._decouple_stats = self._new_decouple_stats()
        if self.decoupling_shields is not None:
            for sh in self.decoupling_shields:
                if hasattr(sh, "reset_hysteresis"):
                    sh.reset_hysteresis()
        self._mutation_checks_run = 0
        self._mutation_checks_passed = 0
        self._mutation_checks_failed = 0
        self._first_mutation_failure = None
        self._m1_probe_calls = 0
        self._m1_probe_errors = []
        self._last_shadow_episode_data = {}

    def record_decision_exposure(
        self,
        *,
        decision_step: int,
        env: Any,
        infos: Mapping[str, Mapping[str, Any]],
    ) -> None:
        self.shadow_snapshot = None
        # 1. Exact Phase 1 nearest exposure observations (unchanged).
        start_exp_idx = len(self._exposure_observations)
        super().record_decision_exposure(
            decision_step=decision_step,
            env=env,
            infos=infos,
        )
        new_nearest_exp = self._exposure_observations[start_exp_idx:]

        real_snap = self._last_real_snap
        obs_snapshot = getattr(env, "_last_snapshot", None)
        if real_snap is None or obs_snapshot is None:
            return

        active_decision_avs = [
            aid
            for aid in real_snap.active_av_ids
            if aid in infos and bool(infos[aid].get("active", True)) and aid in obs_snapshot.vehicles
        ]
        if not active_decision_avs:
            return

        # Optional direct M1 collect_snapshot leakage probe on the raw read-only conn.
        if (
            self.probe_m1_collect_snapshot
            and self._original_backend is not None
            and getattr(self._original_backend, "is_running", False)
            and (decision_step % self.probe_m1_collect_snapshot_interval == 0)
        ):
            raw_conn = getattr(self._original_backend, "conn", None)
            if raw_conn is not None:
                try:
                    _probe_m1_collect_snapshot(
                        raw_conn,
                        env=env,
                        route_tracker=self._route_tracker,
                    )
                    self._m1_probe_calls += 1
                except Exception as exc:
                    if len(self._m1_probe_errors) < 5:
                        self._m1_probe_errors.append(f"{type(exc).__name__}: {exc}")

        # 2. Construct decoupled shadow SimSnapshot (real cyclist lane state, NO cyclist routes).
        shadow_snap = build_shadow_m1_snapshot(
            obs_snapshot,
            real_snap,
            cyclist_vclass=self.cyclist_vclass,
        )
        self.shadow_snapshot = shadow_snap
        obs_cfg = getattr(env, "obs_config", self.base_obs_config)
        prepared_occ = None
        if bool(getattr(obs_cfg, "cyclist_los_occlusion", False)):
            from marl_decision.envs.visibility import prepare_occluders

            prepared_occ = prepare_occluders(
                shadow_snap.vehicles.values(),
                cyclist_vclass=self.cyclist_vclass,
            )

        has_cycs_in_snap = any(
            v.vclass == self.cyclist_vclass for v in shadow_snap.vehicles.values()
        )
        real_cyc_routes: dict[str, tuple[tuple[str, ...], int]] = {}
        if has_cycs_in_snap:
            for bid in real_snap.active_cyclist_ids:
                rvs = real_snap.vehicles.get(bid)
                if rvs is not None and rvs.route and rvs.route_index is not None:
                    real_cyc_routes[bid] = (tuple(rvs.route), int(rvs.route_index))

        nearest_sel_sets: dict[str, frozenset[str]] = {}
        rel_sel_sets: dict[str, frozenset[str]] = {}
        do_mutation_check = (
            has_cycs_in_snap and (decision_step % self.route_mutation_check_interval == 0)
        )

        # 3. Build shadow m1_row (nearest) and m1_row_rel (relevance) obs for every active AV.
        for aid in active_decision_avs:
            obs_n = self.shadow_builder_nearest.build_obs(shadow_snap, aid)
            obs_r = self.shadow_builder_relevance.build_obs(shadow_snap, aid)
            self._validity_nearest.record(obs_n)
            self._validity_relevance.record(obs_r)
            self._decisions_evaluated += 1
            if has_cycs_in_snap:
                self._decisions_with_cyclists_in_snap += 1

            near_ord = compute_shadow_selected_cyclists_ordered(
                shadow_snap,
                aid,
                obs_cfg,
                cyclist_slot_order="nearest",
                row_context=self.row_context,
                relevance_key_fn=self.relevance_key_fn,
                prepared_occluders=prepared_occ,
            )
            rel_ord = compute_shadow_selected_cyclists_ordered(
                shadow_snap,
                aid,
                obs_cfg,
                cyclist_slot_order="relevance",
                row_context=self.row_context,
                relevance_key_fn=self.relevance_key_fn,
                prepared_occluders=prepared_occ,
            )
            near_set = frozenset(near_ord)
            rel_set = frozenset(rel_ord)
            nearest_sel_sets[aid] = near_set
            rel_sel_sets[aid] = rel_set
            order_changed = near_ord != rel_ord
            set_changed = near_set != rel_set
            if order_changed:
                self._order_changed_decisions += 1
            if set_changed:
                self._set_changed_decisions += 1

            # Actor-vs-Shield decoupling check (shadow m1_rel and m1_row_rel with default shield nearest).
            ds = self._decouple_stats
            ds["decisions_checked"] += 1
            if set_changed:
                ds["decisions_with_set_changed"] += 1
            if order_changed:
                ds["decisions_with_order_changed"] += 1
            leg_obs_shadow = self.legacy_builder.build_obs(shadow_snap, aid)
            leg_obs_raw = self.legacy_builder.build_obs(obs_snapshot, aid)
            if leg_obs_shadow.tobytes() != leg_obs_raw.tobytes():
                ds["legacy_shadow_vs_obs_byte_diffs"] += 1
                if ds["first_failure"] is None:
                    ds["first_failure"] = {
                        "episode_id": self._episode_id,
                        "decision_step": int(decision_step),
                        "av_id": aid,
                        "reason": "legacy_shadow_vs_obs_byte_diff",
                    }
            sh_obs_rel = self.shadow_builder_m1_rel.build_shield_obs(shadow_snap, aid)
            sh_obs_row_rel = self.shadow_builder_relevance.build_shield_obs(shadow_snap, aid)
            if sh_obs_rel.tobytes() != leg_obs_shadow.tobytes():
                ds["m1_rel_shield_obs_byte_diffs"] += 1
                if ds["first_failure"] is None:
                    ds["first_failure"] = {
                        "episode_id": self._episode_id,
                        "decision_step": int(decision_step),
                        "av_id": aid,
                        "reason": "m1_rel_shield_obs_byte_diff",
                    }
            if sh_obs_row_rel.tobytes() != leg_obs_shadow.tobytes():
                ds["m1_row_rel_shield_obs_byte_diffs"] += 1
                if ds["first_failure"] is None:
                    ds["first_failure"] = {
                        "episode_id": self._episode_id,
                        "decision_step": int(decision_step),
                        "av_id": aid,
                        "reason": "m1_row_rel_shield_obs_byte_diff",
                    }
            if self.decoupling_shields is not None:
                raw_mask = infos[aid].get("action_mask")
                if raw_mask is None:
                    env_mask = np.ones(self.decoupling_num_actions, dtype=bool)
                else:
                    env_mask = np.asarray(raw_mask, dtype=bool)
                sh_leg, sh_rel, sh_row_rel = self.decoupling_shields
                m_leg = sh_leg.get_shield_mask(
                    leg_obs_shadow[None, :],
                    env_mask[None, :],
                    active_mask=np.array([True], dtype=bool),
                    agent_ids=[aid],
                )[0]
                m_rel = sh_rel.get_shield_mask(
                    sh_obs_rel[None, :],
                    env_mask[None, :],
                    active_mask=np.array([True], dtype=bool),
                    agent_ids=[aid],
                )[0]
                m_row_rel = sh_row_rel.get_shield_mask(
                    sh_obs_row_rel[None, :],
                    env_mask[None, :],
                    active_mask=np.array([True], dtype=bool),
                    agent_ids=[aid],
                )[0]
                if not np.array_equal(m_leg, m_rel):
                    ds["m1_rel_shield_mask_diffs"] += 1
                    if set_changed:
                        ds["m1_rel_shield_mask_diffs_on_set_changed"] += 1
                    if order_changed:
                        ds["m1_rel_shield_mask_diffs_on_order_changed"] += 1
                    if ds["first_failure"] is None:
                        ds["first_failure"] = {
                            "episode_id": self._episode_id,
                            "decision_step": int(decision_step),
                            "av_id": aid,
                            "reason": "m1_rel_shield_mask_diff",
                        }
                if not np.array_equal(m_leg, m_row_rel):
                    ds["m1_row_rel_shield_mask_diffs"] += 1
                    if set_changed:
                        ds["m1_row_rel_shield_mask_diffs_on_set_changed"] += 1
                    if order_changed:
                        ds["m1_row_rel_shield_mask_diffs_on_order_changed"] += 1
                    if ds["first_failure"] is None:
                        ds["first_failure"] = {
                            "episode_id": self._episode_id,
                            "decision_step": int(decision_step),
                            "av_id": aid,
                            "reason": "m1_row_rel_shield_mask_diff",
                        }

            if do_mutation_check:
                for mode_name, builder in (
                    ("m1_row", self.shadow_builder_nearest),
                    ("m1_row_rel", self.shadow_builder_relevance),
                ):
                    self._mutation_checks_run += 1
                    ok, reason = check_route_mutation_invariance(
                        builder,
                        shadow_snap,
                        aid,
                        cyclist_vclass=self.cyclist_vclass,
                        real_cyclist_routes=real_cyc_routes,
                    )
                    if ok:
                        self._mutation_checks_passed += 1
                    else:
                        self._mutation_checks_failed += 1
                        if self._first_mutation_failure is None:
                            self._first_mutation_failure = {
                                "episode_id": self._episode_id,
                                "decision_step": int(decision_step),
                                "av_id": aid,
                                "mode": mode_name,
                                "reason": reason,
                            }

        # 4. Reuse exact Phase 1 ExposureObservation records for relevance ordering.
        for rec in new_nearest_exp:
            self._exposure_observations_rel.append(
                ExposureObservation(
                    episode_id=rec.episode_id,
                    decision_step=rec.decision_step,
                    av_id=rec.av_id,
                    bike_id=rec.bike_id,
                    conflict_id=rec.conflict_id,
                    junction_id=rec.junction_id,
                    conflict_kind=rec.conflict_kind,
                    av_state=rec.av_state,
                    bike_state=rec.bike_state,
                    tls_state=rec.tls_state,
                    selected=(rec.bike_id in rel_sel_sets.get(rec.av_id, frozenset())),
                    distance_window_m=rec.distance_window_m,
                    run_id=rec.run_id,
                    env_id=rec.env_id,
                    substep=rec.substep,
                )
            )

        # 5. Swept-OBB TTC < 3 s (and < 2 s) cyclist missed-selection using events.py.
        if real_snap.active_cyclist_ids:
            r_range = max(float(getattr(obs_cfg, "perception_range", 60.0)), 1e-6)
            for aid in active_decision_avs:
                avs = real_snap.vehicles.get(aid)
                if avs is None or any(
                    v is None
                    for v in (avs.x, avs.y, avs.heading_rad, avs.length, avs.width, avs.speed)
                ):
                    continue
                av_kin = OBBKinematics(
                    veh_id=aid,
                    x=float(avs.x),
                    y=float(avs.y),
                    heading_rad=float(avs.heading_rad),
                    length=float(avs.length),
                    width=float(avs.width),
                    speed=max(0.0, float(avs.speed)),
                    heading_convention="math_ccw",
                    role="av",
                )
                n_set = nearest_sel_sets.get(aid, frozenset())
                r_set = rel_sel_sets.get(aid, frozenset())
                for bid in real_snap.active_cyclist_ids:
                    bvs = real_snap.vehicles.get(bid)
                    if bvs is None or any(
                        v is None
                        for v in (bvs.x, bvs.y, bvs.heading_rad, bvs.length, bvs.width, bvs.speed)
                    ):
                        continue
                    cyc_kin = OBBKinematics(
                        veh_id=bid,
                        x=float(bvs.x),
                        y=float(bvs.y),
                        heading_rad=float(bvs.heading_rad),
                        length=float(bvs.length),
                        width=float(bvs.width),
                        speed=max(0.0, float(bvs.speed)),
                        heading_convention="math_ccw",
                        role="cyclist",
                    )
                    included, _ = passes_direction_filter(av_kin, cyc_kin, self.ttc_config)
                    if not included:
                        continue
                    ttc_s = compute_swept_obb_ttc(
                        av_kin,
                        cyc_kin,
                        margin_m=self.ttc_config.margin_m,
                        horizon_s=self.ttc_config.prediction_horizon_s,
                        require_closing=self.ttc_config.require_closing,
                    )
                    if ttc_s is None or not (ttc_s < self.ttc_config.lt_3s_threshold_s):
                        continue
                    dist_m = math.hypot(float(bvs.x) - float(avs.x), float(bvs.y) - float(avs.y))
                    in_range = dist_m <= r_range
                    self._ttc_missed_nearest.append(
                        TTCMissedObservation(
                            run_id=self._run_id,
                            env_id=self._env_id,
                            episode_id=self._episode_id,
                            decision_step=int(decision_step),
                            substep=real_snap.substep,
                            av_id=aid,
                            bike_id=bid,
                            ttc_s=float(ttc_s),
                            euclid_dist_m=dist_m,
                            in_perception_range=in_range,
                            selected=(bid in n_set),
                        )
                    )
                    self._ttc_missed_relevance.append(
                        TTCMissedObservation(
                            run_id=self._run_id,
                            env_id=self._env_id,
                            episode_id=self._episode_id,
                            decision_step=int(decision_step),
                            substep=real_snap.substep,
                            av_id=aid,
                            bike_id=bid,
                            ttc_s=float(ttc_s),
                            euclid_dist_m=dist_m,
                            in_perception_range=in_range,
                            selected=(bid in r_set),
                        )
                    )

    def finalize_episode(
        self,
        *,
        av_timeout: bool,
        main_gridlock: bool,
        drain_enabled: bool,
        cyclist_drain_censored: bool,
        drain_gridlock: bool,
        speed_cmd_failures: int = 0,
    ) -> tuple[Any, list[ExposureObservation], SnapshotIntegrityTracker]:
        ev_report, exp_nearest, integrity = super().finalize_episode(
            av_timeout=av_timeout,
            main_gridlock=main_gridlock,
            drain_enabled=drain_enabled,
            cyclist_drain_censored=cyclist_drain_censored,
            drain_gridlock=drain_gridlock,
            speed_cmd_failures=speed_cmd_failures,
        )
        role_map: dict[str, str] = {}
        for vid, vc in self._vclass_cache.items():
            if vid in self._av_id_set:
                role_map[vid] = "av"
            elif vc == self.cyclist_vclass or vid in self._known_cyclists:
                role_map[vid] = "cyclist"
            elif vc == "passenger":
                role_map[vid] = "motor"
            elif vc:
                role_map[vid] = "other"

        leak_summary = self._route_tracker.summarize(
            av_ids=self._known_avs | self._av_id_set,
            cyclist_ids=self._known_cyclists | self._expected_cyclists,
            role_by_vid=role_map,
        )
        self._last_shadow_episode_data = {
            "exposure_observations_rel": list(self._exposure_observations_rel),
            "ttc_missed_nearest": list(self._ttc_missed_nearest),
            "ttc_missed_relevance": list(self._ttc_missed_relevance),
            "validity_nearest": self._validity_nearest,
            "validity_relevance": self._validity_relevance,
            "selection_changes": {
                "decisions_evaluated": self._decisions_evaluated,
                "decisions_with_cyclists_in_snap": self._decisions_with_cyclists_in_snap,
                "set_changed_decisions": self._set_changed_decisions,
                "order_changed_decisions": self._order_changed_decisions,
                "set_changed_rate": validate_ratio(
                    "selection.set_changed_rate",
                    self._set_changed_decisions,
                    self._decisions_evaluated,
                ),
                "order_changed_rate": validate_ratio(
                    "selection.order_changed_rate",
                    self._order_changed_decisions,
                    self._decisions_evaluated,
                ),
            },
            "actor_shield_decoupling": dict(self._decouple_stats),
            "route_mutation_invariance": {
                "checks_run": self._mutation_checks_run,
                "checks_passed": self._mutation_checks_passed,
                "checks_failed": self._mutation_checks_failed,
                "passed": self._mutation_checks_failed == 0 and self._mutation_checks_run > 0,
                "first_failure": self._first_mutation_failure,
            },
            "traci_route_calls": leak_summary,
            "route_tracker": self._route_tracker,
            "role_map": role_map,
            "known_avs": set(self._known_avs | self._av_id_set),
            "known_cyclists": set(self._known_cyclists | self._expected_cyclists),
            "m1_collect_snapshot_probe": {
                "enabled": self.probe_m1_collect_snapshot,
                "calls": self._m1_probe_calls,
                "errors": list(self._m1_probe_errors),
            },
        }
        return ev_report, exp_nearest, integrity

    @property
    def last_shadow_episode_data(self) -> dict[str, Any]:
        return self._last_shadow_episode_data


# ---------------------------------------------------------------------------
# Legacy regression comparison vs archived Phase 1 JSON
# ---------------------------------------------------------------------------


def compare_against_phase1_baseline(
    *,
    baseline_payload: Mapping[str, Any],
    on_traces: Sequence[EpisodeRolloutTrace],
    exposure_nearest_overall: Mapping[str, Any],
    parity_report: Mapping[str, Any] | None = None,
    float_tol: float = PARITY_FLOAT_TOL,
) -> dict[str, Any]:
    """Compare current legacy rollout against ``outputs/audits/phase1_sidechannel_audit_smooth9.json``."""
    mismatches: list[str] = []
    base_seeds = [int(s) for s in baseline_payload.get("metadata", {}).get("seeds", ())]
    curr_seeds = [int(t.seed) for t in on_traces]
    if base_seeds != curr_seeds:
        mismatches.append(f"seeds mismatch: baseline={base_seeds} current={curr_seeds}")

    base_eps = {
        int(ep["seed"]): ep
        for ep in baseline_payload.get("legacy_eval_summary", {}).get("per_episode", ())
    }
    base_parity_eps = {
        int(ps["seed"]): ps
        for ps in (baseline_payload.get("parity_verification") or {}).get("per_seed", ())
    }
    curr_parity_eps = {
        int(ps["seed"]): ps for ps in (parity_report or {}).get("per_seed", ())
    }

    per_seed_out: list[dict[str, Any]] = []
    total_curr_decisions = 0
    total_base_decisions = int(
        ((baseline_payload.get("parity_verification") or {}).get("summary") or {}).get(
            "total_action_decisions_compared", 0
        )
    )
    max_abs_return_diff = 0.0
    max_abs_mean_ret_diff = 0.0
    max_abs_pass_rate_diff = 0.0

    for trace in on_traces:
        s = int(trace.seed)
        b_ep = base_eps.get(s)
        seed_mismatches: list[str] = []
        curr_dec = sum(len(a) for a in trace.step_actions)
        total_curr_decisions += curr_dec
        b_par = base_parity_eps.get(s)
        c_par = curr_parity_eps.get(s)
        base_dec = int(b_par["actions"]["decisions_compared"]) if b_par is not None else None

        if b_ep is None:
            seed_mismatches.append(f"seed {s} missing from baseline legacy_eval_summary")
            per_seed_out.append(
                {
                    "seed": s,
                    "episode_id": trace.episode_id,
                    "passed": False,
                    "mismatches": seed_mismatches,
                }
            )
            mismatches.extend(seed_mismatches)
            continue

        if int(b_ep["rl_steps"]) != trace.rl_steps:
            seed_mismatches.append(
                f"rl_steps mismatch: baseline={b_ep['rl_steps']} current={trace.rl_steps}"
            )
        if base_dec is not None and base_dec != curr_dec:
            seed_mismatches.append(
                f"decision_count mismatch: baseline={base_dec} current={curr_dec}"
            )
        if c_par is not None and int(c_par["actions"]["mismatch_count"]) != 0:
            seed_mismatches.append(
                f"live OFF-vs-ON action mismatches={c_par['actions']['mismatch_count']}"
            )

        mean_diff = abs(float(b_ep["mean_av_return"]) - float(trace.mean_av_return))
        max_abs_mean_ret_diff = max(max_abs_mean_ret_diff, mean_diff)
        if mean_diff > float_tol:
            seed_mismatches.append(
                f"mean_av_return diff={mean_diff:.3e} > tol={float_tol:.3e}"
            )

        b_rets = b_ep.get("episode_returns") or {}
        if set(b_rets.keys()) != set(trace.episode_returns.keys()):
            seed_mismatches.append("episode_returns AV key mismatch")
        ep_max_ret_diff = 0.0
        for aid in set(b_rets.keys()) & set(trace.episode_returns.keys()):
            d = abs(float(b_rets[aid]) - float(trace.episode_returns[aid]))
            ep_max_ret_diff = max(ep_max_ret_diff, d)
        max_abs_return_diff = max(max_abs_return_diff, ep_max_ret_diff)
        if ep_max_ret_diff > float_tol:
            seed_mismatches.append(
                f"episode_returns max_abs_diff={ep_max_ret_diff:.3e} > tol={float_tol:.3e}"
            )

        bm = b_ep.get("legacy_metrics") or {}
        cm = trace.legacy_metrics or {}
        for int_key in (
            "total_collisions",
            "cyclist_collisions",
            "av_arrived_safely",
            "cyclist_arrived_safely",
        ):
            if int(bm.get(int_key, 0)) != int(cm.get(int_key, 0)):
                seed_mismatches.append(
                    f"{int_key} mismatch: baseline={bm.get(int_key)} current={cm.get(int_key)}"
                )
        if dict(bm.get("collision_pair_counts") or {}) != dict(
            cm.get("collision_pair_counts") or {}
        ):
            seed_mismatches.append("collision_pair_counts mismatch")

        for rate_key in ("av_passing_rate", "cyclist_passing_rate"):
            rd = abs(float(bm.get(rate_key, 0.0)) - float(cm.get(rate_key, 0.0)))
            max_abs_pass_rate_diff = max(max_abs_pass_rate_diff, rd)
            if rd > float_tol:
                seed_mismatches.append(f"{rate_key} diff={rd:.3e} > tol={float_tol:.3e}")

        per_seed_out.append(
            {
                "seed": s,
                "episode_id": trace.episode_id,
                "passed": len(seed_mismatches) == 0,
                "baseline_rl_steps": int(b_ep["rl_steps"]),
                "current_rl_steps": int(trace.rl_steps),
                "baseline_decisions": base_dec,
                "current_decisions": curr_dec,
                "baseline_mean_av_return": float(b_ep["mean_av_return"]),
                "current_mean_av_return": float(trace.mean_av_return),
                "max_abs_return_diff": ep_max_ret_diff,
                "baseline_total_collisions": int(bm.get("total_collisions", 0)),
                "current_total_collisions": int(cm.get("total_collisions", 0)),
                "baseline_cyclist_collisions": int(bm.get("cyclist_collisions", 0)),
                "current_cyclist_collisions": int(cm.get("cyclist_collisions", 0)),
                "baseline_av_passing_rate": float(bm.get("av_passing_rate", 0.0)),
                "current_av_passing_rate": float(cm.get("av_passing_rate", 0.0)),
                "baseline_cyclist_passing_rate": float(bm.get("cyclist_passing_rate", 0.0)),
                "current_cyclist_passing_rate": float(cm.get("cyclist_passing_rate", 0.0)),
                "mismatches": seed_mismatches,
            }
        )
        mismatches.extend([f"seed={s}: {msg}" for msg in seed_mismatches])

    if total_base_decisions and total_curr_decisions != total_base_decisions:
        mismatches.append(
            f"total_decisions mismatch: baseline={total_base_decisions} current={total_curr_decisions}"
        )

    base_exp = (baseline_payload.get("exposure_summary") or {}).get("overall") or {}
    exp_mismatches: list[str] = []
    if base_exp:
        for mode in ("approaching", "approaching_or_inside"):
            b_ov = (base_exp.get(mode) or {}).get("overall") or {}
            c_ov = (exposure_nearest_overall.get(mode) or {}).get("overall") or {}
            for k in (
                "qualifying_instances",
                "missed_instances",
                "qualifying_decisions",
                "missed_decisions",
                "qualifying_episodes",
                "missed_episodes",
            ):
                if int(b_ov.get(k, -1)) != int(c_ov.get(k, -2)):
                    exp_mismatches.append(
                        f"exposure.{mode}.{k}: baseline={b_ov.get(k)} current={c_ov.get(k)}"
                    )
        mismatches.extend(exp_mismatches)

    return {
        "passed": len(mismatches) == 0,
        "note": (
            "Cross-commit comparison against archived Phase 1 JSON checks seeds, rl_steps, "
            "decision counts, per-AV returns, mean returns, collisions, passing rates, and "
            "legacy nearest 35 m exposure counts. Because phase1_sidechannel_audit_smooth9.json "
            "does not archive raw per-step action arrays, exact 0-diff per-decision action and "
            "step-reward equality is verified by the live OFF-vs-ON parity pass."
        ),
        "baseline_git_commit": (baseline_payload.get("metadata") or {}).get("git_commit"),
        "summary": {
            "baseline_total_decisions": total_base_decisions,
            "current_total_decisions": total_curr_decisions,
            "max_abs_return_diff": max_abs_return_diff,
            "max_abs_mean_return_diff": max_abs_mean_ret_diff,
            "max_abs_passing_rate_diff": max_abs_pass_rate_diff,
            "exposure_exact_match": len(exp_mismatches) == 0,
            "live_parity_verified": (
                None if parity_report is None else bool(parity_report.get("verified", False))
            ),
        },
        "per_seed": per_seed_out,
        "mismatches": mismatches,
    }


# ---------------------------------------------------------------------------
# End-to-end Phase 2 M1 audit orchestrator
# ---------------------------------------------------------------------------


def run_phase2_m1_audit(
    *,
    env_config: Mapping[str, Any],
    seeds: Sequence[int],
    policy_name: str = "checkpoint",
    checkpoint_path: str | Path | None = None,
    env_config_path: str | Path | None = None,
    baseline_json_path: str | Path | None = DEFAULT_BASELINE_JSON,
    backend: str | None = None,
    max_steps: int | None = None,
    drain_cyclists: bool = True,
    stochastic: bool = False,
    verify_parity: bool = True,
    include_event_windows: bool = False,
    run_id: str | None = None,
    env_id: str = "env_0",
    conflict_tls_filter: str = "g/G",
    exposure_distance_m: float = DEFAULT_EXPOSURE_DISTANCE_M,
    near_junction_distance_m: float = DEFAULT_NEAR_JUNCTION_DISTANCE_M,
    route_mutation_check_interval: int = 1,
    probe_m1_collect_snapshot: bool = True,
    probe_m1_collect_snapshot_interval: int = 25,
    pet_config: PETMatchingConfig | None = None,
    ttc_config: TTCConfig | None = None,
    smoothness_config: SmoothnessConfig | None = None,
    repo_root: Path = REPO_ROOT,
    # Optional dependency injection hooks for fast offline unit tests:
    topology: NetTopology | None = None,
    extraction: ConflictExtractionResult | None = None,
    row_context: Any = None,
    shadow_builder_nearest: ObservationBuilder | None = None,
    shadow_builder_relevance: ObservationBuilder | None = None,
    shadow_builder_m1_rel: ObservationBuilder | None = None,
    decoupling_shields: tuple[Any, Any, Any] | None = None,
    relevance_key_fn: Callable[..., tuple[Any, ...]] | None = None,
    tls_categories: Sequence[str] | None = None,
    ego_row_dim: int | None = None,
    cyc_row_dim: int | None = None,
    baseline_payload: Mapping[str, Any] | None = None,
    env_factory: Callable[[dict[str, Any]], Any] | None = None,
    policy_factory: Callable[[Any, int], Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the Phase 2 legacy regression + shadow M1 audit + leakage verification."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer seed.")

    cfg = copy.deepcopy(dict(env_config))
    obs_yaml = cfg.get("observation", {}) or {}
    if bool(obs_yaml.get("row_features", False)) or (
        str(obs_yaml.get("cyclist_slot_order", "nearest")) != "nearest"
    ):
        raise ValueError(
            "Phase 2 shadow audit must run under the legacy south_9a observation config "
            "(row_features=False, cyclist_slot_order='nearest')."
        )

    sim_cfg = cfg.setdefault("sim", {})
    if backend is not None:
        sim_cfg["backend"] = str(backend)
    if max_steps is not None:
        cfg.setdefault("scenario", {})["max_steps"] = int(max_steps)

    eff_backend = str(sim_cfg.get("backend", "traci"))
    scenario_name = str(cfg.get("scenario", {}).get("name", "unknown"))
    eff_run_id = run_id or f"phase2_m1_audit_{policy_name}_{scenario_name}"
    eff_pet_cfg = pet_config if pet_config is not None else PETMatchingConfig()
    eff_ttc_cfg = ttc_config if ttc_config is not None else TTCConfig()
    eff_smooth_cfg = smoothness_config if smoothness_config is not None else SmoothnessConfig()

    resolved_env_cfg_path = _resolve_repo_path(env_config_path, repo_root)
    resolved_ckpt_path = (
        _resolve_repo_path(checkpoint_path, repo_root)
        if policy_name == "checkpoint" and checkpoint_path is not None
        else None
    )
    resolved_net_path = _resolve_repo_path(sim_cfg.get("net_file"), repo_root)
    resolved_baseline_path = _resolve_repo_path(baseline_json_path, repo_root)

    if conflict_tls_filter == "g/G":
        tls_buckets_for_extract: tuple[str, ...] | None = ("g/G",)
    elif conflict_tls_filter == "all":
        tls_buckets_for_extract = None
    else:
        raise ValueError(
            f"Unsupported conflict_tls_filter {conflict_tls_filter!r}; expected 'g/G' or 'all'."
        )

    if topology is None:
        if resolved_net_path is None or not resolved_net_path.is_file():
            raise FileNotFoundError(f"SUMO network file not found: {resolved_net_path}")
        topology = parse_net_topology(resolved_net_path)

    if extraction is None:
        from marl_decision.envs.route_generator import RouteGenerator

        route_gen = RouteGenerator.from_env_config(cfg, repo_root=repo_root)
        extraction = extract_conflicts(
            topology,
            [r.edges for r in route_gen.passenger_routes],
            [r.edges for r in route_gen.bicycle_routes],
            tls_phase_buckets=tls_buckets_for_extract,
        )

    if row_context is None:
        rf = _load_row_features_module()
        if resolved_net_path is None or not resolved_net_path.is_file():
            raise FileNotFoundError(f"SUMO network file not found: {resolved_net_path}")
        row_context = rf.RowContext.from_net_file(resolved_net_path)
        if tls_categories is None:
            tls_categories = tuple(rf.TLS_STATE_CATEGORIES)
        if ego_row_dim is None:
            ego_row_dim = int(rf.EGO_ROW_DIM)
        if cyc_row_dim is None:
            cyc_row_dim = int(rf.CYC_ROW_DIM)
        if relevance_key_fn is None:
            relevance_key_fn = rf.cyclist_relevance_key

    max_speed = float(cfg.get("action", {}).get("max_speed", 13.89))
    base_obs_cfg = ObservationConfig.from_dict(obs_yaml, max_speed=max_speed)

    def _make_env() -> Any:
        if env_factory is not None:
            return env_factory(copy.deepcopy(cfg))
        from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv

        return AVCyclistParallelEnv(
            copy.deepcopy(cfg),
            backend=sim_cfg.get("backend"),
            control_mode="rl",
            repo_root=repo_root,
        )

    def _make_policy(env_obj: Any, base_seed: int) -> Any:
        if policy_factory is not None:
            return policy_factory(env_obj, base_seed)
        return _build_policy(
            env_obj,
            policy_name=policy_name,
            seed=base_seed,
            checkpoint_path=resolved_ckpt_path,
            stochastic=stochastic,
        )

    # Pass A: Legacy OFF baseline for exact per-decision action & reward parity.
    off_traces_by_seed: dict[int, EpisodeRolloutTrace] = {}
    if verify_parity:
        env_off = _make_env()
        try:
            pol_off = _make_policy(env_off, seed_list[0])
            for idx, ep_seed in enumerate(seed_list):
                ep_id = f"ep_{idx + 1}_seed_{ep_seed}"
                if verbose:
                    print(f"[parity OFF] seed={ep_seed} ({idx + 1}/{len(seed_list)}) ...")
                trace_off, _, _, _ = run_single_episode_rollout(
                    env_off,
                    pol_off,
                    seed=ep_seed,
                    run_id=eff_run_id,
                    env_id=env_id,
                    episode_id=ep_id,
                    drain_cyclists=drain_cyclists,
                    observer=None,
                )
                off_traces_by_seed[ep_seed] = trace_off
        finally:
            env_off.close()

    # Pass B: Shadow M1 observer ON (legacy observations fed to policy unchanged).
    observer = Phase2ShadowM1Observer(
        topology=topology,
        extraction=extraction,
        row_context=row_context,
        base_obs_config=base_obs_cfg,
        shadow_builder_nearest=shadow_builder_nearest,
        shadow_builder_relevance=shadow_builder_relevance,
        shadow_builder_m1_rel=shadow_builder_m1_rel,
        decoupling_shields=decoupling_shields,
        decoupling_shield_source="injected" if decoupling_shields is not None else "pending",
        decoupling_num_actions=len(cfg.get("action", {}).get("actions", ())) or 9,
        relevance_key_fn=relevance_key_fn,
        tls_categories=tls_categories,
        ego_row_dim=ego_row_dim,
        cyc_row_dim=cyc_row_dim,
        route_mutation_check_interval=route_mutation_check_interval,
        probe_m1_collect_snapshot=probe_m1_collect_snapshot,
        probe_m1_collect_snapshot_interval=probe_m1_collect_snapshot_interval,
        cyclist_vclass=base_obs_cfg.cyclist_vclass,
        exposure_distance_m=exposure_distance_m,
        near_junction_distance_m=near_junction_distance_m,
        exposure_tls_buckets=tls_buckets_for_extract,
        pet_config=eff_pet_cfg,
        ttc_config=eff_ttc_cfg,
        smoothness_config=eff_smooth_cfg,
    )

    on_traces: list[EpisodeRolloutTrace] = []
    episode_reports: list[Any] = []
    all_exp_nearest: list[ExposureObservation] = []
    all_exp_rel: list[ExposureObservation] = []
    all_ttc_nearest: list[TTCMissedObservation] = []
    all_ttc_rel: list[TTCMissedObservation] = []
    per_ep_exp_nearest: dict[str, dict[str, Any]] = {}
    per_ep_exp_rel: dict[str, dict[str, Any]] = {}
    per_ep_ttc_nearest: dict[str, dict[str, Any]] = {}
    per_ep_ttc_rel: dict[str, dict[str, Any]] = {}
    per_ep_validity_nearest: dict[str, dict[str, Any]] = {}
    per_ep_validity_rel: dict[str, dict[str, Any]] = {}
    per_ep_sel_changes: dict[str, dict[str, Any]] = {}
    per_ep_decouple: dict[str, dict[str, Any]] = {}
    per_ep_mutation: dict[str, dict[str, Any]] = {}
    per_ep_route_calls: dict[str, dict[str, Any]] = {}
    per_ep_probe: dict[str, dict[str, Any]] = {}
    per_ep_integrity: dict[str, dict[str, Any]] = {}
    per_seed_parity: list[dict[str, Any]] = []

    total_validity_nearest = observer._new_validity_tracker()
    total_validity_rel = observer._new_validity_tracker()
    total_route_tracker = RouteLeakageTracker()
    total_role_map: dict[str, str] = {}
    total_known_avs: set[str] = set()
    total_known_cycs: set[str] = set()
    total_integrity = SnapshotIntegrityTracker()

    tot_dec_eval = 0
    tot_dec_cyc = 0
    tot_set_chg = 0
    tot_ord_chg = 0
    tot_decouple = Phase2ShadowM1Observer._new_decouple_stats()
    tot_mut_run = 0
    tot_mut_pass = 0
    tot_mut_fail = 0
    first_mut_fail: dict[str, Any] | None = None
    tot_probe_calls = 0
    tot_probe_errors: list[str] = []

    env_on = _make_env()
    observer.attach(env_on)
    try:
        pol_on = _make_policy(env_on, seed_list[0])
        policy_audit = None
        if policy_name == "checkpoint" and policy_factory is None:
            from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv

            if not pol_on.shield.enabled:
                raise ValueError("Phase 2 checkpoint audit requires an enabled shield")
            probe_cfg = copy.deepcopy(cfg)
            probe_cfg.setdefault("observation", {})["cyclist_slot_order"] = "relevance"
            # Bind the actual M1 layout without starting a second simulator.
            probe_env = AVCyclistParallelEnv(probe_cfg, control_mode="rl", repo_root=repo_root)
            try:
                policy_audit = _PolicyMaskAudit(pol_on, observer, probe_env)
            finally:
                probe_env.close()
        if observer.decoupling_shields is None:
            pol_algo_cfg = getattr(pol_on, "algo_cfg", None)
            num_acts = int(getattr(env_on, "num_actions", len(cfg.get("action", {}).get("actions", ())) or 9))
            sh_leg, sh_src = _make_decoupling_shield(
                base_obs_cfg, num_actions=num_acts, algo_cfg=pol_algo_cfg, repo_root=repo_root
            )
            sh_rel, _ = _make_decoupling_shield(
                base_obs_cfg, num_actions=num_acts, algo_cfg=pol_algo_cfg, repo_root=repo_root
            )
            sh_row_rel, _ = _make_decoupling_shield(
                base_obs_cfg, num_actions=num_acts, algo_cfg=pol_algo_cfg, repo_root=repo_root
            )
            observer.set_decoupling_shields((sh_leg, sh_rel, sh_row_rel), source=sh_src)
        for idx, ep_seed in enumerate(seed_list):
            ep_id = f"ep_{idx + 1}_seed_{ep_seed}"
            if verbose:
                print(f"[shadow ON ] seed={ep_seed} ({idx + 1}/{len(seed_list)}) ...")
            trace_on, ev_rep, exp_near, ep_int = run_single_episode_rollout(
                env_on,
                policy_audit or pol_on,
                seed=ep_seed,
                run_id=eff_run_id,
                env_id=env_id,
                episode_id=ep_id,
                drain_cyclists=drain_cyclists,
                observer=observer,
            )
            assert ev_rep is not None and ep_int is not None
            sd = observer.last_shadow_episode_data
            exp_rel = sd["exposure_observations_rel"]
            ttc_near = sd["ttc_missed_nearest"]
            ttc_rel = sd["ttc_missed_relevance"]

            on_traces.append(trace_on)
            episode_reports.append(ev_rep)
            all_exp_nearest.extend(exp_near)
            all_exp_rel.extend(exp_rel)
            all_ttc_nearest.extend(ttc_near)
            all_ttc_rel.extend(ttc_rel)

            per_ep_exp_nearest[ep_id] = summarize_exposure_and_missed_selection(
                exp_near, distance_window_m=exposure_distance_m, tls_buckets=tls_buckets_for_extract
            ).to_dict()
            per_ep_exp_rel[ep_id] = summarize_exposure_and_missed_selection(
                exp_rel, distance_window_m=exposure_distance_m, tls_buckets=tls_buckets_for_extract
            ).to_dict()
            per_ep_ttc_nearest[ep_id] = summarize_ttc_missed_selection(
                ttc_near, lt_threshold_s=eff_ttc_cfg.lt_3s_threshold_s
            )
            per_ep_ttc_rel[ep_id] = summarize_ttc_missed_selection(
                ttc_rel, lt_threshold_s=eff_ttc_cfg.lt_3s_threshold_s
            )
            per_ep_validity_nearest[ep_id] = sd["validity_nearest"].to_dict()
            per_ep_validity_rel[ep_id] = sd["validity_relevance"].to_dict()
            per_ep_sel_changes[ep_id] = sd["selection_changes"]
            per_ep_decouple[ep_id] = sd["actor_shield_decoupling"]
            per_ep_mutation[ep_id] = sd["route_mutation_invariance"]
            per_ep_route_calls[ep_id] = sd["traci_route_calls"]
            per_ep_probe[ep_id] = sd["m1_collect_snapshot_probe"]
            per_ep_integrity[ep_id] = ep_int.to_dict()

            total_validity_nearest.merge_from(sd["validity_nearest"])
            total_validity_rel.merge_from(sd["validity_relevance"])
            total_route_tracker.merge_from(sd["route_tracker"])
            total_role_map.update(sd["role_map"])
            total_known_avs.update(sd["known_avs"])
            total_known_cycs.update(sd["known_cyclists"])
            total_integrity.merge_from(ep_int)

            sc = sd["selection_changes"]
            tot_dec_eval += int(sc["decisions_evaluated"])
            tot_dec_cyc += int(sc["decisions_with_cyclists_in_snap"])
            tot_set_chg += int(sc["set_changed_decisions"])
            tot_ord_chg += int(sc["order_changed_decisions"])
            ep_ds = sd["actor_shield_decoupling"]
            for dk in (
                "decisions_checked",
                "decisions_with_set_changed",
                "decisions_with_order_changed",
                "legacy_shadow_vs_obs_byte_diffs",
                "m1_rel_shield_obs_byte_diffs",
                "m1_row_rel_shield_obs_byte_diffs",
                "m1_rel_shield_mask_diffs",
                "m1_row_rel_shield_mask_diffs",
                "m1_rel_shield_mask_diffs_on_set_changed",
                "m1_row_rel_shield_mask_diffs_on_set_changed",
                "m1_rel_shield_mask_diffs_on_order_changed",
                "m1_row_rel_shield_mask_diffs_on_order_changed",
            ):
                tot_decouple[dk] += int(ep_ds[dk])
            if tot_decouple["first_failure"] is None and ep_ds["first_failure"] is not None:
                tot_decouple["first_failure"] = ep_ds["first_failure"]
            mi = sd["route_mutation_invariance"]
            tot_mut_run += int(mi["checks_run"])
            tot_mut_pass += int(mi["checks_passed"])
            tot_mut_fail += int(mi["checks_failed"])
            if first_mut_fail is None and mi["first_failure"] is not None:
                first_mut_fail = mi["first_failure"]
            pb = sd["m1_collect_snapshot_probe"]
            tot_probe_calls += int(pb["calls"])
            tot_probe_errors.extend(pb["errors"])

            if verify_parity:
                parity_rec = compare_parity_traces(off_traces_by_seed[ep_seed], trace_on)
                per_seed_parity.append(parity_rec)
    finally:
        observer.detach()
        env_on.close()

    from marl_decision.envs.events import aggregate_episode_reports

    exp_nearest_overall = summarize_exposure_and_missed_selection(
        all_exp_nearest, distance_window_m=exposure_distance_m, tls_buckets=tls_buckets_for_extract
    ).to_dict()
    exp_rel_overall = summarize_exposure_and_missed_selection(
        all_exp_rel, distance_window_m=exposure_distance_m, tls_buckets=tls_buckets_for_extract
    ).to_dict()
    ttc3_nearest_overall = summarize_ttc_missed_selection(
        all_ttc_nearest, lt_threshold_s=eff_ttc_cfg.lt_3s_threshold_s
    )
    ttc3_rel_overall = summarize_ttc_missed_selection(
        all_ttc_rel, lt_threshold_s=eff_ttc_cfg.lt_3s_threshold_s
    )
    ttc2_nearest_overall = summarize_ttc_missed_selection(
        all_ttc_nearest, lt_threshold_s=eff_ttc_cfg.lt_2s_threshold_s
    )
    ttc2_rel_overall = summarize_ttc_missed_selection(
        all_ttc_rel, lt_threshold_s=eff_ttc_cfg.lt_2s_threshold_s
    )

    events_report = aggregate_episode_reports(
        episode_reports, include_event_windows=include_event_windows
    )
    parity_report = aggregate_parity_reports(per_seed_parity) if verify_parity else None

    if baseline_payload is None and resolved_baseline_path is not None and resolved_baseline_path.is_file():
        baseline_payload = json.loads(resolved_baseline_path.read_text(encoding="utf-8"))
    regression_report = (
        compare_against_phase1_baseline(
            baseline_payload=baseline_payload,
            on_traces=on_traces,
            exposure_nearest_overall=exp_nearest_overall,
            parity_report=parity_report,
        )
        if baseline_payload is not None
        else None
    )

    traci_leak_overall = total_route_tracker.summarize(
        av_ids=total_known_avs,
        cyclist_ids=total_known_cycs,
        role_by_vid=total_role_map,
    )
    mutation_overall = {
        "checks_run": tot_mut_run,
        "checks_passed": tot_mut_pass,
        "checks_failed": tot_mut_fail,
        "passed": tot_mut_fail == 0 and tot_mut_run > 0,
        "first_failure": first_mut_fail,
        "per_episode": per_ep_mutation,
    }
    probe_overall = {
        "enabled": bool(probe_m1_collect_snapshot),
        "interval_steps": int(probe_m1_collect_snapshot_interval),
        "calls": tot_probe_calls,
        "errors": tot_probe_errors[:10],
        "per_episode": per_ep_probe,
    }
    leakage_passed = bool(
        traci_leak_overall["passed"]
        and mutation_overall["passed"]
        and (len(tot_probe_errors) == 0)
    )

    git_info = get_git_provenance(repo_root)
    metadata: dict[str, Any] = {
        "git_commit": git_info["git_commit"],
        "git_branch": git_info["git_branch"],
        "git_dirty": git_info["git_dirty"],
        "env_config_path": str(resolved_env_cfg_path) if resolved_env_cfg_path else None,
        "env_config_sha256": compute_file_sha256(resolved_env_cfg_path),
        "resolved_env_config_hash": compute_config_hash(cfg),
        "net_file_path": str(resolved_net_path) if resolved_net_path else None,
        "net_file_sha256": compute_file_sha256(resolved_net_path),
        "checkpoint_path": str(resolved_ckpt_path) if resolved_ckpt_path else None,
        "checkpoint_sha256": compute_file_sha256(resolved_ckpt_path),
        "baseline_json_path": str(resolved_baseline_path) if resolved_baseline_path else None,
        "policy": policy_name,
        "stochastic": bool(stochastic),
        "backend": eff_backend,
        "seeds": seed_list,
        "max_steps": int(cfg.get("scenario", {}).get("max_steps", 600)),
        "drain_cyclists": bool(drain_cyclists),
        "conflict_tls_filter": conflict_tls_filter,
        "exposure_distance_m": float(exposure_distance_m),
        "near_junction_distance_m": float(near_junction_distance_m),
        "legacy_obs_version": getattr(observer.legacy_builder, "obs_version", "legacy"),
        "shadow_nearest_obs_version": getattr(
            observer.shadow_builder_nearest, "obs_version", "m1_row"
        ),
        "shadow_relevance_obs_version": getattr(
            observer.shadow_builder_relevance, "obs_version", "m1_row_rel"
        ),
        "shadow_m1_rel_obs_version": getattr(
            observer.shadow_builder_m1_rel, "obs_version", "m1_rel"
        ),
        "legacy_obs_dim": int(observer.legacy_builder.obs_dim),
        "shadow_obs_dim": int(observer.shadow_builder_nearest.obs_dim),
        "shadow_m1_rel_obs_dim": int(observer.shadow_builder_m1_rel.obs_dim),
        "ego_row_dim": int(observer.ego_row_dim),
        "cyc_row_dim": int(observer.cyc_row_dim),
        "resolved_env_config": cfg,
    }

    payload: dict[str, Any] = {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "interpretation_notice": INTERPRETATION_NOTICE,
        "conflicts_schema_version": CONFLICTS_SCHEMA_VERSION,
        "events_schema_version": EVENTS_SCHEMA_VERSION,
        "run_id": eff_run_id,
        "env_id": env_id,
        "metadata": metadata,
        "legacy_regression_vs_phase1": regression_report,
        "parity_verification": parity_report,
        "shadow_m1_exposure_35m": {
            "is_shadow_only": True,
            "nearest": exp_nearest_overall,
            "relevance": exp_rel_overall,
            "delta_relevance_minus_nearest": _compute_exposure_delta(
                exp_nearest_overall, exp_rel_overall
            ),
            "per_episode": {
                "nearest": per_ep_exp_nearest,
                "relevance": per_ep_exp_rel,
            },
        },
        "shadow_m1_ttc_lt_3s": {
            "is_shadow_only": True,
            "nearest": ttc3_nearest_overall,
            "relevance": ttc3_rel_overall,
            "delta_relevance_minus_nearest": _compute_ttc_delta(
                ttc3_nearest_overall, ttc3_rel_overall
            ),
            "ttc_lt_2s": {
                "nearest": ttc2_nearest_overall,
                "relevance": ttc2_rel_overall,
                "delta_relevance_minus_nearest": _compute_ttc_delta(
                    ttc2_nearest_overall, ttc2_rel_overall
                ),
            },
            "per_episode": {
                "nearest": per_ep_ttc_nearest,
                "relevance": per_ep_ttc_rel,
            },
        },
        "shadow_m1_selection_changes": {
            "is_shadow_only": True,
            "decisions_evaluated": tot_dec_eval,
            "decisions_with_cyclists_in_snap": tot_dec_cyc,
            "set_changed_decisions": tot_set_chg,
            "order_changed_decisions": tot_ord_chg,
            "set_changed_rate": validate_ratio(
                "selection.set_changed_rate", tot_set_chg, tot_dec_eval
            ),
            "order_changed_rate": validate_ratio(
                "selection.order_changed_rate", tot_ord_chg, tot_dec_eval
            ),
            "per_episode": per_ep_sel_changes,
        },
        "shadow_m1_feature_validity": {
            "is_shadow_only": True,
            "nearest": total_validity_nearest.to_dict(),
            "relevance": total_validity_rel.to_dict(),
            "per_episode": {
                "nearest": per_ep_validity_nearest,
                "relevance": per_ep_validity_rel,
            },
        },
        "shadow_m1_actor_shield_decoupling": {
            "is_shadow_only": True,
            "shield_config_source": observer.decoupling_shield_source,
            "shields_checked": observer.decoupling_shields is not None,
            "m1_rel_actor_obs_dim": int(observer.shadow_builder_m1_rel.obs_dim),
            "m1_row_rel_actor_obs_dim": int(observer.shadow_builder_relevance.obs_dim),
            "legacy_obs_dim": int(observer.legacy_builder.obs_dim),
            "checkpoint_select_actions": (
                policy_audit.summary(tot_decouple["decisions_checked"]) if policy_audit else None
            ),
            "passed": bool(
                (policy_audit is None or policy_audit.summary(tot_decouple["decisions_checked"])["passed"])
                and tot_decouple["decisions_checked"] > 0
                and tot_decouple["legacy_shadow_vs_obs_byte_diffs"] == 0
                and tot_decouple["m1_rel_shield_obs_byte_diffs"] == 0
                and tot_decouple["m1_row_rel_shield_obs_byte_diffs"] == 0
                and tot_decouple["m1_rel_shield_mask_diffs"] == 0
                and tot_decouple["m1_row_rel_shield_mask_diffs"] == 0
            ),
            **tot_decouple,
            "per_episode": per_ep_decouple,
        },
        "leakage_audit": {
            "passed": leakage_passed,
            "traci_route_calls": {
                "overall": traci_leak_overall["overall"],
                "by_context": traci_leak_overall["by_context"],
                "passed": traci_leak_overall["passed"],
                "per_episode": per_ep_route_calls,
            },
            "m1_collect_snapshot_probe": probe_overall,
            "route_mutation_invariance": mutation_overall,
        },
        "snapshot_integrity": {
            "overall": total_integrity.to_dict(),
            "per_episode": per_ep_integrity,
        },
        "events_report": events_report,
        "legacy_eval_summary": {
            "per_episode": [t.to_summary_dict() for t in on_traces],
        },
    }
    return _json_sanitize(payload)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2 M1 read-only shadow audit: legacy regression vs Phase 1, "
            "shadow m1_row nearest vs relevance missed-selection & feature validity, "
            "and TraCI/route-mutation leakage verification."
        )
    )
    parser.add_argument("--env-config", type=str, default=DEFAULT_ENV_CONFIG)
    parser.add_argument(
        "--policy",
        type=str,
        choices=("checkpoint", "idm", "occluded_idm", "random"),
        default="checkpoint",
    )
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--baseline-json", type=str, default=DEFAULT_BASELINE_JSON)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--backend", type=str, choices=("traci", "libsumo"), default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--drain-cyclists", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--verify-parity", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--include-event-windows", action="store_true")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--env-id", type=str, default="env_0")
    parser.add_argument(
        "--conflict-tls-filter", type=str, choices=("g/G", "all"), default="g/G"
    )
    parser.add_argument(
        "--exposure-distance-m", type=float, default=DEFAULT_EXPOSURE_DISTANCE_M
    )
    parser.add_argument(
        "--near-junction-distance-m", type=float, default=DEFAULT_NEAR_JUNCTION_DISTANCE_M
    )
    parser.add_argument("--route-mutation-check-interval", type=int, default=1)
    parser.add_argument(
        "--probe-m1-collect-snapshot", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--probe-m1-collect-snapshot-interval", type=int, default=25)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def _print_compact_summary(payload: Mapping[str, Any], out_path: Path) -> None:
    print("\n=== Phase 2 M1 Shadow Audit Summary ===")
    print(f"  NOTE: {payload['interpretation_notice']}")
    reg = payload.get("legacy_regression_vs_phase1")
    if reg is not None:
        rs = reg["summary"]
        print(
            f"  legacy regression vs P1   : passed={reg['passed']} "
            f"(decisions={rs['current_total_decisions']}/{rs['baseline_total_decisions']}, "
            f"max_ret_diff={rs['max_abs_return_diff']:.2e}, "
            f"exp_match={rs['exposure_exact_match']})"
        )
    par = payload.get("parity_verification")
    if par is not None:
        ps = par["summary"]
        print(
            f"  live OFF-vs-ON parity     : verified={par['verified']} "
            f"(decisions={ps['total_action_decisions_compared']}, "
            f"action_mismatches={ps['total_action_mismatches']}, "
            f"max_step_rew_diff={ps['max_abs_step_reward_diff']:.2e})"
        )
    exp = payload["shadow_m1_exposure_35m"]
    for mode in ("approaching", "approaching_or_inside"):
        n_ov = exp["nearest"][mode]["overall"]
        r_ov = exp["relevance"][mode]["overall"]
        print(
            f"  [SHADOW] 35m {mode:21s} nearest miss={n_ov['missed_instances']}/{n_ov['qualifying_instances']} "
            f"(dec={n_ov['missed_decisions']}/{n_ov['qualifying_decisions']}, ep={n_ov['missed_episodes']}/{n_ov['qualifying_episodes']}) | "
            f"rel miss={r_ov['missed_instances']}/{r_ov['qualifying_instances']} "
            f"(dec={r_ov['missed_decisions']}/{r_ov['qualifying_decisions']}, ep={r_ov['missed_episodes']}/{r_ov['qualifying_episodes']})"
        )
    t3 = payload["shadow_m1_ttc_lt_3s"]
    tn, tr = t3["nearest"], t3["relevance"]
    print(
        f"  [SHADOW] TTC<3s           nearest miss={tn['missed_instances']}/{tn['qualifying_instances']} "
        f"(dec={tn['missed_decisions']}/{tn['qualifying_decisions']}, ep={tn['missed_episodes']}/{tn['qualifying_episodes']}) | "
        f"rel miss={tr['missed_instances']}/{tr['qualifying_instances']} "
        f"(dec={tr['missed_decisions']}/{tr['qualifying_decisions']}, ep={tr['missed_episodes']}/{tr['qualifying_episodes']})"
    )
    vn = payload["shadow_m1_feature_validity"]["nearest"]
    vr = payload["shadow_m1_feature_validity"]["relevance"]
    print(
        f"  [SHADOW] validity nearest : ego_dec={vn['ego_decisions']}, "
        f"query_failed={vn['query_failed_count']} ({vn['query_failed_rate']}), "
        f"no_light={vn['no_light_count']} ({vn['no_light_rate']}), "
        f"next_zone_valid={vn['next_zone_valid_count']} ({vn['next_zone_valid_rate']}), "
        f"zone_row_valid|nz={vn['zone_row_valid_count']}/{vn['next_zone_valid_count']} ({vn['zone_row_valid_rate_given_next_zone']}), "
        f"iv0={vn['interval_valid_0_count']}/{vn['populated_cyclist_slots']} ({vn['interval_valid_0_rate']}), "
        f"iv0|rel={vn['interval_valid_0_given_relevant_count']}/{vn['conflict_relevant_slots']} ({vn['interval_valid_0_given_relevant_rate']}), "
        f"prio_valid|rel={vn['priority_valid_given_relevant_count']}/{vn['conflict_relevant_slots']} ({vn['priority_valid_given_relevant_rate']})"
    )
    print(
        f"  [SHADOW] validity rel     : conflict_rel={vr['conflict_relevant_slots']}/{vr['populated_cyclist_slots']}, "
        f"iv0|rel={vr['interval_valid_0_given_relevant_count']}/{vr['conflict_relevant_slots']} ({vr['interval_valid_0_given_relevant_rate']}), "
        f"prio_valid|rel={vr['priority_valid_given_relevant_count']}/{vr['conflict_relevant_slots']} ({vr['priority_valid_given_relevant_rate']})"
    )
    dc = payload["shadow_m1_actor_shield_decoupling"]
    if dc["checkpoint_select_actions"] is not None:
        print(f"  [SHADOW] select_actions   : {dc['checkpoint_select_actions']}")
    print(
        f"  [SHADOW] decoupling       : passed={dc['passed']} "
        f"(checked={dc['decisions_checked']}, set_chg={dc['decisions_with_set_changed']}, "
        f"ord_chg={dc['decisions_with_order_changed']}, "
        f"obs_byte_diffs=[rel={dc['m1_rel_shield_obs_byte_diffs']}, row_rel={dc['m1_row_rel_shield_obs_byte_diffs']}, leg={dc['legacy_shadow_vs_obs_byte_diffs']}], "
        f"mask_diffs=[rel={dc['m1_rel_shield_mask_diffs']}, row_rel={dc['m1_row_rel_shield_mask_diffs']}])"
    )
    lk = payload["leakage_audit"]
    rc = lk["traci_route_calls"]["overall"]
    mi = lk["route_mutation_invariance"]
    print(
        f"  leakage audit             : passed={lk['passed']} "
        f"(cyc_getRoute={rc['cyclist_get_route_calls']}, "
        f"cyc_getRouteIndex={rc['cyclist_get_route_index_calls']}, "
        f"mut_passed={mi['checks_passed']}/{mi['checks_run']}, "
        f"probe_calls={lk['m1_collect_snapshot_probe']['calls']}, "
        f"probe_errs={len(lk['m1_collect_snapshot_probe']['errors'])})"
    )
    print(f"  Saved JSON report         : {out_path}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    cfg_path = _resolve_repo_path(args.env_config, REPO_ROOT)
    if cfg_path is None or not cfg_path.is_file():
        raise FileNotFoundError(f"Environment config not found: {args.env_config}")
    env_cfg = load_config(cfg_path)
    seeds = _resolve_seeds(args)

    payload = run_phase2_m1_audit(
        env_config=env_cfg,
        seeds=seeds,
        policy_name=args.policy,
        checkpoint_path=args.checkpoint if args.policy == "checkpoint" else None,
        env_config_path=cfg_path,
        baseline_json_path=args.baseline_json,
        backend=args.backend,
        max_steps=args.max_steps,
        drain_cyclists=bool(args.drain_cyclists),
        stochastic=bool(args.stochastic),
        verify_parity=bool(args.verify_parity),
        include_event_windows=bool(args.include_event_windows),
        run_id=args.run_id,
        env_id=args.env_id,
        conflict_tls_filter=args.conflict_tls_filter,
        exposure_distance_m=float(args.exposure_distance_m),
        near_junction_distance_m=float(args.near_junction_distance_m),
        route_mutation_check_interval=int(args.route_mutation_check_interval),
        probe_m1_collect_snapshot=bool(args.probe_m1_collect_snapshot),
        probe_m1_collect_snapshot_interval=int(args.probe_m1_collect_snapshot_interval),
        verbose=not bool(args.quiet),
    )
    out_path = _resolve_repo_path(args.output, REPO_ROOT)
    assert out_path is not None
    write_audit_json(payload, out_path)
    if not args.quiet:
        _print_compact_summary(payload, out_path)

    reg = payload.get("legacy_regression_vs_phase1")
    par = payload.get("parity_verification")
    lk = payload.get("leakage_audit")
    dc = payload.get("shadow_m1_actor_shield_decoupling")
    ok = (
        (reg is None or bool(reg.get("passed", False)))
        and (par is None or bool(par.get("verified", False)))
        and bool(lk and lk.get("passed", False))
        and bool(dc and dc.get("passed", False))
    )
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
