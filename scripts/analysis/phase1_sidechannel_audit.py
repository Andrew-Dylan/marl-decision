"""Phase 1 P1-04 read-only side-channel audit runner and OFF-vs-ON parity verifier.

Attaches externally to ``AVCyclistParallelEnv`` (zero edits to environment, observation,
reward, policy, shield, or legacy metrics) via a strictly read-only backend proxy around
``env._backend`` so every 0.1 s physical substep and every 0.2 s decision step is observed
across separated ``main`` and ``drain`` phases without mutating SUMO, RNG, actions, or
rewards.

Key guarantees:
1. Reads REAL, complete AV AND cyclist fields directly from TraCI/libsumo
   (``lane_id``, ``lane_pos``, ``lane_length``, ``route``, ``route_index``, ``x``, ``y``,
   ``angle_deg`` -> math CCW ``heading_rad``, ``speed``, ``length``, ``width``), NEVER
   trusting ``observation.py#L1127``'s simplified cyclist placeholders (``0`` / ``1`` / ``()``).
2. Reads live TLS ``RedYellowGreenState`` directly per target junction ``tl_id`` from
   ``extract_conflicts(...)`` — never inferring downstream or cyclist phase from an AV's
   nearest signal.
3. Measures which cyclist IDs were selected into each AV's observation slots using an
   exact read-only replica of ``ObservationBuilder`` selection without mutating ``obs`` or
   snapshot caches.
4. Wires ``conflicts.py`` (P1-01 multi-env identity keys + P1-02 merging clear boundary)
   and ``events.py`` (P1-02 PET main/drain/cross_phase + overlap + valid interaction
   window + merging rear-past-clear-line, P1-03 full-config TTC pair-instance vs physical
   substep risk rates + independent ``av_cyclist`` TTC, substep jerk smoothness,
   completeness invariants, versioned schema) end-to-end.
5. Provides ``--verify-parity`` mode to run identical fixed seeds with side-channel OFF
   vs ON and assert exact equality on step-by-step AV actions, collisions, throughput,
   and original returns/rewards.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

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
    ConflictRecord,
    ExposureObservation,
    NetTopology,
    VehicleConflictState,
    VehicleSnapshot,
    evaluate_vehicle_conflict_state,
    extract_conflicts,
    parse_net_topology,
    read_conflict_tls_state,
    summarize_exposure_and_missed_selection,
    validate_snapshot,
)
from marl_decision.envs.events import (
    DEFAULT_MAX_INTERACTION_GAP_S,
    DEFAULT_PET_RISK_THRESHOLD_S,
    SCHEMA_VERSION as EVENTS_SCHEMA_VERSION,
    EpisodeEventReport,
    EventWindowRecord,
    OBB2D,
    OBBKinematics,
    OccupancyInterval,
    OccupancySample,
    PETEvent,
    PETMatchingConfig,
    PhaseCompleteness,
    PhaseName,
    SmoothnessConfig,
    SpeedSample,
    TTCAccumulator,
    TTCConfig,
    ZoneClearanceEvent,
    ZoneSpec,
    aggregate_episode_reports,
    compute_episode_smoothness,
    evaluate_zone_occupancy,
    extract_occupancy_intervals_from_samples,
    match_zone_pet_events,
    passes_direction_filter,
    sumo_angle_deg_to_math_heading_rad,
    validate_ratio,
    zone_from_mapping,
)
from marl_decision.provenance import (
    compute_config_hash,
    compute_file_sha256,
    get_git_provenance,
)
from marl_decision.utils.config import load_config


AUDIT_SCHEMA_VERSION: str = "solid_next_phase1_audit_v1"
DEFAULT_ENV_CONFIG: str = "configs/env/south_9a.yaml"
DEFAULT_CHECKPOINT: str = "outputs/runs/south_av_cyc10_smooth9/ours_s0/best_model.pt"
DEFAULT_OUTPUT_PATH: str = "outputs/audits/phase1_sidechannel_audit.json"
DEFAULT_SEEDS: tuple[int, ...] = (2000, 2001, 2034)
DEFAULT_NEAR_JUNCTION_DISTANCE_M: float = 15.0
DEFAULT_MAX_DECEL_MPS2: float = 4.5
DEFAULT_MAX_ACCEL_MPS2: float = 2.5
DEFAULT_KINEMATIC_TOL_MPS: float = 1e-6
DEFAULT_TRACKING_TOL_MPS: float = 0.01
PARITY_FLOAT_TOL: float = 1e-12


# ---------------------------------------------------------------------------
# JSON sanitization (strict RFC-8259, zero NaN/Infinity leaks)
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert non-JSON types and non-finite floats to strict JSON values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_json_sanitize(v) for v in obj]
    # Handle NumPy scalars/arrays cleanly without requiring numpy import at top-level.
    if hasattr(obj, "item") and callable(obj.item) and getattr(obj, "ndim", None) == 0:
        return _json_sanitize(obj.item())
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _json_sanitize(obj.tolist())
    return str(obj)


# ---------------------------------------------------------------------------
# Strictly read-only backend & connection proxies
# ---------------------------------------------------------------------------


class _ReadOnlyVehicleAPIProxy:
    """Transparent read-only observer around ``conn.vehicle`` that logs ``setSpeed`` calls.

    Never alters arguments, return values, or raised exceptions.
    """

    def __init__(
        self,
        vehicle_api: Any,
        on_set_speed: Callable[[str, float, bool, str | None], None],
    ) -> None:
        object.__setattr__(self, "_wrapped_vehicle", vehicle_api)
        object.__setattr__(self, "_on_set_speed", on_set_speed)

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

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_wrapped_vehicle"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_wrapped_vehicle"), name, value)


class _ReadOnlyConnObserver:
    """Transparent read-only observer around a TraCI/libsumo connection handle."""

    def __init__(
        self,
        conn: Any,
        on_set_speed: Callable[[str, float, bool, str | None], None],
    ) -> None:
        object.__setattr__(self, "_wrapped_conn", conn)
        object.__setattr__(self, "_on_set_speed", on_set_speed)
        object.__setattr__(self, "_vehicle_proxy", None)

    @property
    def vehicle(self) -> Any:
        vp = object.__getattribute__(self, "_vehicle_proxy")
        if vp is None:
            raw_veh = object.__getattribute__(self, "_wrapped_conn").vehicle
            cb = object.__getattribute__(self, "_on_set_speed")
            vp = _ReadOnlyVehicleAPIProxy(raw_veh, cb)
            object.__setattr__(self, "_vehicle_proxy", vp)
        return vp

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_wrapped_conn"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_wrapped_conn"), name, value)


class ReadOnlyBackendProxy:
    """Transparent delegating proxy around ``env._backend`` that observes post-step state.

    Delegates every attribute/property/method directly to the wrapped backend instance so
    ``libsumo`` singleton ownership (keyed on ``id(real_backend)``) and TraCI handles
    remain completely unaltered. Optionally wraps ``conn`` in :class:`_ReadOnlyConnObserver`
    to log ``vehicle.setSpeed(vehID, speed)`` calls without altering SUMO, RNG, or state.
    """

    def __init__(
        self,
        backend: Any,
        on_after_step: Callable[[Any], None],
        *,
        on_set_speed: Callable[[str, float, bool, str | None], None] | None = None,
    ) -> None:
        object.__setattr__(self, "_wrapped_backend", backend)
        object.__setattr__(self, "_on_after_step", on_after_step)
        object.__setattr__(self, "_on_set_speed", on_set_speed)
        object.__setattr__(self, "_cached_raw_conn", None)
        object.__setattr__(self, "_cached_wrapped_conn", None)

    @property
    def wrapped_backend(self) -> Any:
        return object.__getattribute__(self, "_wrapped_backend")

    def _wrap_conn(self, real_conn: Any) -> Any:
        cb = object.__getattribute__(self, "_on_set_speed")
        if cb is None or real_conn is None:
            return real_conn
        cached_raw = object.__getattribute__(self, "_cached_raw_conn")
        cached_wrapped = object.__getattribute__(self, "_cached_wrapped_conn")
        if cached_raw is real_conn and cached_wrapped is not None:
            return cached_wrapped
        wrapped = _ReadOnlyConnObserver(real_conn, cb)
        object.__setattr__(self, "_cached_raw_conn", real_conn)
        object.__setattr__(self, "_cached_wrapped_conn", wrapped)
        return wrapped

    @property
    def conn(self) -> Any:
        backend = object.__getattribute__(self, "_wrapped_backend")
        return object.__getattribute__(self, "_wrap_conn")(backend.conn)

    def start(self, *args: Any, **kwargs: Any) -> Any:
        backend = object.__getattribute__(self, "_wrapped_backend")
        real_conn = backend.start(*args, **kwargs)
        return object.__getattribute__(self, "_wrap_conn")(real_conn)

    def step(self, step: float = 0.0) -> None:
        backend = object.__getattribute__(self, "_wrapped_backend")
        backend.step(step)
        cb = object.__getattribute__(self, "_on_after_step")
        if cb is not None:
            cb(backend.conn)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_wrapped_backend"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_wrapped_backend"), name, value)

    def __enter__(self) -> ReadOnlyBackendProxy:
        object.__getattribute__(self, "_wrapped_backend").__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return object.__getattribute__(self, "_wrapped_backend").__exit__(exc_type, exc, tb)


# ---------------------------------------------------------------------------
# Pure read-only snapshot capture and diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawCollisionInfo:
    """Read-only collision tuple captured directly from TraCI/libsumo."""

    collider: str
    victim: str
    collider_vclass: str
    victim_vclass: str
    lane_id: str
    collision_type: str


@dataclass(frozen=True)
class RealSubstepSnapshot:
    """Complete read-only physical-substep capture directly from SUMO/TraCI."""

    sim_time: float
    phase: PhaseName
    decision_step: int
    substep: int
    vehicles: dict[str, VehicleSnapshot]
    live_tls_states: dict[str, str]
    departed_ids: tuple[str, ...]
    arrived_ids: tuple[str, ...]
    collisions: tuple[RawCollisionInfo, ...]
    active_av_ids: tuple[str, ...]
    active_cyclist_ids: tuple[str, ...]


class SnapshotIntegrityTracker:
    """Tracks real vs missing/invalid/placeholder snapshot fields separately per role."""

    def __init__(self) -> None:
        self._by_role: dict[str, dict[str, Any]] = {}
        self.traci_read_errors: dict[str, int] = {}
        self.tls_read_errors: dict[str, int] = {}

    def _bucket(self, role: str) -> dict[str, Any]:
        b = self._by_role.get(role)
        if b is None:
            b = {
                "total_samples": 0,
                "valid_samples": 0,
                "missing_field_samples": 0,
                "invalid_field_samples": 0,
                "placeholder_suspected_samples": 0,
                "missing_field_counts": {},
                "invalid_field_counts": {},
                "placeholder_reason_counts": {},
            }
            self._by_role[role] = b
        return b

    def record_snapshot(self, snap: VehicleSnapshot) -> None:
        b = self._bucket(snap.role)
        b["total_samples"] += 1
        if snap.is_route_snapshot_valid:
            b["valid_samples"] += 1
        if snap.missing_fields:
            b["missing_field_samples"] += 1
            for fld in snap.missing_fields:
                b["missing_field_counts"][fld] = b["missing_field_counts"].get(fld, 0) + 1
        if snap.invalid_fields:
            b["invalid_field_samples"] += 1
            for fld in snap.invalid_fields:
                b["invalid_field_counts"][fld] = b["invalid_field_counts"].get(fld, 0) + 1
        if snap.placeholder_suspected:
            b["placeholder_suspected_samples"] += 1
            for reason in snap.placeholder_reasons:
                b["placeholder_reason_counts"][reason] = (
                    b["placeholder_reason_counts"].get(reason, 0) + 1
                )

    def record_traci_error(self, key: str) -> None:
        self.traci_read_errors[key] = self.traci_read_errors.get(key, 0) + 1

    def record_tls_error(self, tl_id: str) -> None:
        self.tls_read_errors[tl_id] = self.tls_read_errors.get(tl_id, 0) + 1

    def merge_from(self, other: SnapshotIntegrityTracker) -> None:
        for role, ob in other._by_role.items():
            tb = self._bucket(role)
            for k in (
                "total_samples",
                "valid_samples",
                "missing_field_samples",
                "invalid_field_samples",
                "placeholder_suspected_samples",
            ):
                tb[k] += int(ob[k])
            for map_key in (
                "missing_field_counts",
                "invalid_field_counts",
                "placeholder_reason_counts",
            ):
                for fk, fv in ob[map_key].items():
                    tb[map_key][fk] = tb[map_key].get(fk, 0) + int(fv)
        for k, v in other.traci_read_errors.items():
            self.traci_read_errors[k] = self.traci_read_errors.get(k, 0) + int(v)
        for k, v in other.tls_read_errors.items():
            self.tls_read_errors[k] = self.tls_read_errors.get(k, 0) + int(v)

    @property
    def cyclist_all_real_non_placeholder(self) -> bool:
        cyc = self._by_role.get("cyclist")
        if cyc is None or cyc["total_samples"] <= 0:
            return False
        return (
            cyc["placeholder_suspected_samples"] == 0
            and cyc["missing_field_samples"] == 0
            and cyc["invalid_field_samples"] == 0
            and cyc["valid_samples"] == cyc["total_samples"]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "by_role": {
                role: {
                    "total_samples": int(b["total_samples"]),
                    "valid_samples": int(b["valid_samples"]),
                    "missing_field_samples": int(b["missing_field_samples"]),
                    "invalid_field_samples": int(b["invalid_field_samples"]),
                    "placeholder_suspected_samples": int(b["placeholder_suspected_samples"]),
                    "missing_field_counts": dict(sorted(b["missing_field_counts"].items())),
                    "invalid_field_counts": dict(sorted(b["invalid_field_counts"].items())),
                    "placeholder_reason_counts": dict(
                        sorted(b["placeholder_reason_counts"].items())
                    ),
                }
                for role, b in sorted(self._by_role.items())
            },
            "traci_read_errors": dict(sorted(self.traci_read_errors.items())),
            "tls_read_errors": dict(sorted(self.tls_read_errors.items())),
            "cyclist_snapshots_all_real_non_placeholder": self.cyclist_all_real_non_placeholder,
        }


def _infer_vclass_fallback(vtype: str, cyclist_vclass: str) -> str:
    lower = vtype.lower()
    if any(tok in lower for tok in ("bike", "bicycle", "cyclist")):
        return cyclist_vclass
    return "passenger" if lower else ""


def collect_real_substep_snapshot(
    conn: Any,
    *,
    phase: PhaseName,
    decision_step: int,
    substep: int,
    av_id_set: frozenset[str],
    cyclist_vclass: str,
    target_tls_ids: Sequence[str],
    topology: NetTopology,
    integrity: SnapshotIntegrityTracker,
    vclass_cache: dict[str, str],
    geom_cache: dict[str, tuple[float | None, float | None]],
    route_cache: dict[str, tuple[str, ...]],
    lane_length_cache: dict[str, float],
) -> RealSubstepSnapshot:
    """Read complete, non-placeholder AV and cyclist states directly from SUMO/TraCI.

    Never reads or mutates ``env._vclass_cache`` / ``env._route_cache`` /
    ``env._last_snapshot`` and never substitutes placeholder ``0`` / ``1`` / ``()`` values
    when a TraCI getter fails.
    """
    sim_time = float(conn.simulation.getTime())
    try:
        departed_ids = tuple(str(v) for v in conn.simulation.getDepartedIDList())
    except Exception:
        integrity.record_traci_error("simulation.getDepartedIDList")
        departed_ids = ()
    try:
        arrived_ids = tuple(str(v) for v in conn.simulation.getArrivedIDList())
    except Exception:
        integrity.record_traci_error("simulation.getArrivedIDList")
        arrived_ids = ()
    try:
        active_ids = tuple(str(v) for v in conn.vehicle.getIDList())
    except Exception:
        integrity.record_traci_error("vehicle.getIDList")
        active_ids = ()

    veh_api = conn.vehicle
    lane_api = conn.lane

    vehicles: dict[str, VehicleSnapshot] = {}
    active_avs: list[str] = []
    active_cycs: list[str] = []

    for vid in active_ids:
        is_av = vid in av_id_set
        vclass = vclass_cache.get(vid)
        if vclass is None:
            try:
                vclass = str(veh_api.getVehicleClass(vid))
                vclass_cache[vid] = vclass
            except Exception:
                integrity.record_traci_error("vehicle.getVehicleClass")
                vclass = ""

        is_cyc = (not is_av) and (vclass == cyclist_vclass)
        role = "av" if is_av else ("cyclist" if is_cyc else ("motor" if vclass == "passenger" else "other"))

        # Position (front bumper in SUMO -> geometric center via 0.5 * length shift)
        front_x: float | None = None
        front_y: float | None = None
        try:
            pos = veh_api.getPosition(vid)
            front_x = float(pos[0])
            front_y = float(pos[1])
        except Exception:
            integrity.record_traci_error("vehicle.getPosition")

        speed: float | None = None
        try:
            speed = float(veh_api.getSpeed(vid))
        except Exception:
            integrity.record_traci_error("vehicle.getSpeed")

        heading_rad: float | None = None
        try:
            angle_deg = float(veh_api.getAngle(vid))
            heading_rad = sumo_angle_deg_to_math_heading_rad(angle_deg)
        except Exception:
            integrity.record_traci_error("vehicle.getAngle")

        if vid in geom_cache:
            length, width = geom_cache[vid]
        else:
            length = None
            width = None
            try:
                length = float(veh_api.getLength(vid))
            except Exception:
                integrity.record_traci_error("vehicle.getLength")
            try:
                width = float(veh_api.getWidth(vid))
            except Exception:
                integrity.record_traci_error("vehicle.getWidth")
            if length is not None and width is not None:
                geom_cache[vid] = (length, width)

        cx: float | None = None
        cy: float | None = None
        if (
            front_x is not None
            and front_y is not None
            and heading_rad is not None
            and length is not None
            and math.isfinite(front_x)
            and math.isfinite(front_y)
            and math.isfinite(heading_rad)
            and math.isfinite(length)
        ):
            hl = 0.5 * max(0.0, length)
            cx = front_x - hl * math.cos(heading_rad)
            cy = front_y - hl * math.sin(heading_rad)

        # REAL lane_id, lane_pos, lane_length, route, route_index for BOTH AVs and cyclists!
        lane_id: str | None = None
        try:
            raw_lane = str(veh_api.getLaneID(vid))
            lane_id = raw_lane if raw_lane else None
        except Exception:
            integrity.record_traci_error("vehicle.getLaneID")

        lane_pos: float | None = None
        try:
            lane_pos = float(veh_api.getLanePosition(vid))
        except Exception:
            integrity.record_traci_error("vehicle.getLanePosition")

        lane_length: float | None = None
        if lane_id is not None:
            cached_ll = lane_length_cache.get(lane_id)
            if cached_ll is not None:
                lane_length = cached_ll
            else:
                try:
                    ll = float(lane_api.getLength(lane_id))
                    lane_length = ll
                    if math.isfinite(ll) and ll > 0.0:
                        lane_length_cache[lane_id] = ll
                except Exception:
                    integrity.record_traci_error("lane.getLength")

        route: tuple[str, ...] | None = route_cache.get(vid)
        if route is None:
            try:
                raw_route = tuple(str(e) for e in veh_api.getRoute(vid))
                if raw_route:
                    route = raw_route
                    route_cache[vid] = raw_route
            except Exception:
                integrity.record_traci_error("vehicle.getRoute")

        route_index: int | None = None
        try:
            route_index = int(veh_api.getRouteIndex(vid))
        except Exception:
            integrity.record_traci_error("vehicle.getRouteIndex")

        snap = validate_snapshot(
            vid,
            lane_id=lane_id,
            lane_pos=lane_pos,
            lane_length=lane_length,
            route=route,
            route_index=route_index,
            x=cx,
            y=cy,
            heading_rad=heading_rad,
            length=length,
            width=width,
            speed=speed,
            role=role,
            vclass=vclass,
            topology=topology,
        )
        integrity.record_snapshot(snap)
        vehicles[vid] = snap
        if is_av:
            active_avs.append(vid)
        elif is_cyc:
            active_cycs.append(vid)

    # Read live TLS state string per target junction directly from SUMO.
    live_tls_states: dict[str, str] = {}
    tls_api = getattr(conn, "trafficlight", None)
    if tls_api is not None:
        for tl_id in target_tls_ids:
            try:
                live_tls_states[tl_id] = str(tls_api.getRedYellowGreenState(tl_id))
            except Exception:
                integrity.record_tls_error(tl_id)

    # Read raw collisions directly from SUMO.
    collisions: list[RawCollisionInfo] = []
    try:
        raw_cols = conn.simulation.getCollisions()
    except Exception:
        integrity.record_traci_error("simulation.getCollisions")
        raw_cols = ()
    for col in raw_cols:
        collider = str(getattr(col, "collider", ""))
        victim = str(getattr(col, "victim", ""))
        collider_type = str(getattr(col, "colliderType", ""))
        victim_type = str(getattr(col, "victimType", ""))
        c_vc = (
            vehicles[collider].vclass
            if collider in vehicles
            else vclass_cache.get(collider, _infer_vclass_fallback(collider_type, cyclist_vclass))
        )
        v_vc = (
            vehicles[victim].vclass
            if victim in vehicles
            else vclass_cache.get(victim, _infer_vclass_fallback(victim_type, cyclist_vclass))
        )
        collisions.append(
            RawCollisionInfo(
                collider=collider,
                victim=victim,
                collider_vclass=c_vc,
                victim_vclass=v_vc,
                lane_id=str(getattr(col, "lane", "")),
                collision_type=str(getattr(col, "type", "")),
            )
        )

    return RealSubstepSnapshot(
        sim_time=sim_time,
        phase=phase,
        decision_step=decision_step,
        substep=substep,
        vehicles=vehicles,
        live_tls_states=live_tls_states,
        departed_ids=departed_ids,
        arrived_ids=arrived_ids,
        collisions=tuple(collisions),
        active_av_ids=tuple(sorted(active_avs)),
        active_cyclist_ids=tuple(sorted(active_cycs)),
    )


def _make_readonly_obs_snapshot(snapshot: Any) -> Any:
    """Return a shallow read-only view/copy of ``snapshot`` with fresh private caches.

    ``ObservationBuilder._local_candidates()`` writes visibility results into
    ``snapshot._cyc_vis_cache`` when ``cyclist_los_occlusion=True``. Replacing private
    cache dicts on a shallow copy guarantees zero mutation to ``env._last_snapshot``.
    """
    if hasattr(snapshot, "_cyc_vis_cache"):
        try:
            snap_copy = copy.copy(snapshot)
            snap_copy._cyc_vis_cache = {}
            if hasattr(snap_copy, "_av_ttc_cache"):
                snap_copy._av_ttc_cache = {}
            return snap_copy
        except Exception:
            pass
    return SimpleNamespace(
        vehicles=getattr(snapshot, "vehicles", {}),
        tls_link_states=getattr(snapshot, "tls_link_states", {}),
        _cyc_vis_cache={},
        _av_ttc_cache={},
    )


def compute_selected_cyclist_ids(
    snapshot: Any,
    agent_id: str,
    obs_config: Any = None,
    *,
    prepared_occluders: Any = None,
    obs_builder: Any = None,
) -> frozenset[str]:
    """Read-only determination of the cyclist IDs selected into the Actor's observation slots.

    When ``obs_builder`` is provided, delegates to ``obs_builder.select_visible_cyclists(...)``
    using the Actor's exact ``cyclist_slot_order`` (e.g. M1 ``"relevance"`` or ``"nearest"``)
    and ``max_cyclists`` — never substituting the shield's nearest-ordered slots — on a
    cache-isolated shallow copy of ``snapshot`` so ``env._last_snapshot`` (including
    ``_cyc_vis_cache``) and ``obs_builder`` are strictly unmutated.

    When ``obs_builder`` is ``None``, preserves backward-compatible nearest-distance selection
    using ``obs_config`` without mutating ``snapshot``.
    """
    vehicles = getattr(snapshot, "vehicles", None)
    if not vehicles or agent_id not in vehicles:
        return frozenset()

    if obs_builder is not None and callable(getattr(obs_builder, "select_visible_cyclists", None)):
        builder_cfg = getattr(obs_builder, "config", None)
        eff_cfg = builder_cfg if builder_cfg is not None else obs_config
        actor_slot_order = str(getattr(eff_cfg, "cyclist_slot_order", "nearest"))
        actor_max_cyclists = int(getattr(eff_cfg, "max_cyclists", 6))
        if actor_max_cyclists <= 0:
            return frozenset()
        ro_snapshot = _make_readonly_obs_snapshot(snapshot)
        selected = obs_builder.select_visible_cyclists(
            ro_snapshot,
            agent_id,
            slot_order=actor_slot_order,
            max_cyclists=actor_max_cyclists,
            _prepared_occluders=prepared_occluders,
        )
        return frozenset(str(vid) for _, vid, _, _ in selected)

    ego = vehicles[agent_id]
    ego_x = getattr(ego, "x", None)
    ego_y = getattr(ego, "y", None)
    if ego_x is None or ego_y is None:
        return frozenset()
    ego_xf = float(ego_x)
    ego_yf = float(ego_y)

    r_range = max(float(getattr(obs_config, "perception_range", 60.0)), 1e-6)
    r_sq = r_range * r_range
    cyc_vclass = str(getattr(obs_config, "cyclist_vclass", "bicycle"))
    max_cyclists = int(getattr(obs_config, "max_cyclists", 6))
    if max_cyclists <= 0:
        return frozenset()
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

    candidates: list[tuple[float, str]] = []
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
        candidates.append((math.hypot(dx, dy), str(vid)))

    candidates.sort(key=lambda item: (item[0], item[1]))
    return frozenset(vid for _, vid in candidates[:max_cyclists])


def dist_to_upcoming_junction_from_topology(
    snap: VehicleSnapshot,
    topology: NetTopology,
    *,
    max_lookahead_m: float = 60.0,
) -> float | None:
    """Compute along-route distance to the next signalized or multi-link junction."""
    if snap.lane_id is None or snap.lane_pos is None or snap.lane_length is None:
        return None
    if snap.lane_id.startswith(":"):
        return 0.0

    rem = max(0.0, snap.lane_length - snap.lane_pos)
    edge_id = (
        topology.lanes[snap.lane_id].edge_id
        if snap.lane_id in topology.lanes
        else snap.lane_id.rsplit("_", 1)[0]
    )

    def _is_conflict_node(node_id: str) -> bool:
        if not node_id:
            return False
        if node_id in topology.tls_logics:
            return True
        jtype = topology.junction_types.get(node_id, "")
        if jtype == "dead_end":
            return False
        if jtype == "traffic_light":
            return True
        reqs = topology.junction_requests.get(node_id, ())
        return len(reqs) > 1

    edge_spec = topology.edges.get(edge_id)
    if edge_spec is not None and _is_conflict_node(edge_spec.to_node):
        return rem

    if snap.route is None or snap.route_index is None:
        return None
    dist = rem
    n_edges = len(snap.route)
    for idx in range(snap.route_index, n_edges - 1):
        if dist > max_lookahead_m:
            return max_lookahead_m
        cur_e = snap.route[idx]
        nxt_e = snap.route[idx + 1]
        via_len = topology.resolve_edge_pair_via_length(cur_e, nxt_e)
        if via_len is not None:
            dist += via_len
        nxt_spec = topology.edges.get(nxt_e)
        if nxt_spec is None:
            break
        dist += nxt_spec.length
        if _is_conflict_node(nxt_spec.to_node):
            return dist
    return None


def _route_contains_edge_pair(route: tuple[str, ...], from_edge: str, to_edge: str) -> bool:
    for i in range(len(route) - 1):
        if route[i] == from_edge and route[i + 1] == to_edge:
            return True
    return False


# ---------------------------------------------------------------------------
# Internal helpers for TLS stop-line crossings, non-directed PET, & actuator P2
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RouteTLSConnection:
    """One TLS-controlled edge-pair transition along a vehicle's route."""

    edge_idx_from: int
    from_edge: str
    to_edge: str
    links: tuple[Any, ...]
    via_to_link: Mapping[str, Any]
    from_lane_to_link: Mapping[int, Any]
    to_lane_to_link: Mapping[int, Any]


@dataclass(frozen=True)
class _PendingSpeedCommand:
    """Read-only record of a positive ``setSpeed(vid, cmd_speed)`` command before step."""

    veh_id: str
    cmd_speed: float
    v_prev: float | None
    red_light_cap_mps: float | None
    phase: PhaseName
    decision_step: int


RED_LIGHT_SUBSTEP_CLASSES = (
    "strict_red",
    "yellow_to_red_boundary",
    "other_to_red_transition",
    "unknown_prev_signal",
)


def _classify_red_light_crossing_substep(prev_char: str | None) -> str:
    """Classify a red-light stop-line crossing by pre-substep signal state.

    Preserves the total ``red_light_crossings`` count (``curr_char in {'r', 'R'}``)
    while distinguishing genuine red-to-red entries from ``y -> r`` substep boundaries.
    """
    if prev_char is None:
        return "unknown_prev_signal"
    if prev_char in ("r", "R"):
        return "strict_red"
    if prev_char in ("y", "Y"):
        return "yellow_to_red_boundary"
    return "other_to_red_transition"


def _empty_red_substep_class_counts() -> dict[str, int]:
    return {k: 0 for k in RED_LIGHT_SUBSTEP_CLASSES}


def _empty_tls_crossing_bucket() -> dict[str, Any]:
    return {
        "opportunities": 0,
        "red_light_crossings": 0,
        "red_light_crossings_by_substep_class": _empty_red_substep_class_counts(),
        "by_signal_char": {},
        "by_transition_kind": {},
        "by_tl_id": {},
        "prev_curr_signal_diff_count": 0,
    }


def _summarize_tls_crossing_bucket(bucket: Mapping[str, Any]) -> dict[str, Any]:
    opp = int(bucket["opportunities"])
    red = int(bucket["red_light_crossings"])
    raw_sub = bucket.get("red_light_crossings_by_substep_class") or {}
    sub_cls = {k: int(raw_sub.get(k, 0)) for k in RED_LIGHT_SUBSTEP_CLASSES}
    return {
        "opportunities": opp,
        "red_light_crossings": red,
        "red_light_crossing_rate": validate_ratio("tls_red_light_crossing_rate", red, opp),
        "strict_red_light_crossings": sub_cls["strict_red"],
        "yellow_to_red_boundary_crossings": sub_cls["yellow_to_red_boundary"],
        "red_light_crossings_by_substep_class": sub_cls,
        "by_signal_char": {k: int(v) for k, v in sorted(bucket["by_signal_char"].items())},
        "by_transition_kind": {
            k: int(v) for k, v in sorted(bucket["by_transition_kind"].items())
        },
        "by_tl_id": {
            tl_id: {
                "opportunities": int(tb["opportunities"]),
                "red_light_crossings": int(tb["red_light_crossings"]),
                "red_light_crossings_by_substep_class": {
                    k: int((tb.get("red_light_crossings_by_substep_class") or {}).get(k, 0))
                    for k in RED_LIGHT_SUBSTEP_CLASSES
                },
                "by_signal_char": {
                    ck: int(cv) for ck, cv in sorted(tb["by_signal_char"].items())
                },
            }
            for tl_id, tb in sorted(bucket["by_tl_id"].items())
        },
        "prev_curr_signal_diff_count": int(bucket["prev_curr_signal_diff_count"]),
    }


def _aggregate_tls_crossing_summaries(
    per_episode: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ph in ("main", "drain"):
        merged = _empty_tls_crossing_bucket()
        for ep in per_episode:
            b = ep.get(ph)
            if not isinstance(b, Mapping):
                continue
            merged["opportunities"] += int(b.get("opportunities", 0))
            ep_red = int(b.get("red_light_crossings", 0))
            merged["red_light_crossings"] += ep_red
            b_sub = b.get("red_light_crossings_by_substep_class")
            if isinstance(b_sub, Mapping):
                for sk in RED_LIGHT_SUBSTEP_CLASSES:
                    merged["red_light_crossings_by_substep_class"][sk] += int(b_sub.get(sk, 0))
            elif ep_red > 0:
                merged["red_light_crossings_by_substep_class"]["unknown_prev_signal"] += ep_red
            merged["prev_curr_signal_diff_count"] += int(
                b.get("prev_curr_signal_diff_count", 0)
            )
            for ck, cv in (b.get("by_signal_char") or {}).items():
                merged["by_signal_char"][ck] = merged["by_signal_char"].get(ck, 0) + int(cv)
            for tk, tv in (b.get("by_transition_kind") or {}).items():
                merged["by_transition_kind"][tk] = (
                    merged["by_transition_kind"].get(tk, 0) + int(tv)
                )
            for tl_id, tb in (b.get("by_tl_id") or {}).items():
                dst = merged["by_tl_id"].setdefault(
                    tl_id,
                    {
                        "opportunities": 0,
                        "red_light_crossings": 0,
                        "red_light_crossings_by_substep_class": _empty_red_substep_class_counts(),
                        "by_signal_char": {},
                    },
                )
                dst["opportunities"] += int(tb.get("opportunities", 0))
                tb_red = int(tb.get("red_light_crossings", 0))
                dst["red_light_crossings"] += tb_red
                tb_sub = tb.get("red_light_crossings_by_substep_class")
                if isinstance(tb_sub, Mapping):
                    for sk in RED_LIGHT_SUBSTEP_CLASSES:
                        dst["red_light_crossings_by_substep_class"][sk] += int(tb_sub.get(sk, 0))
                elif tb_red > 0:
                    dst["red_light_crossings_by_substep_class"]["unknown_prev_signal"] += tb_red
                for ck, cv in (tb.get("by_signal_char") or {}).items():
                    dst["by_signal_char"][ck] = dst["by_signal_char"].get(ck, 0) + int(cv)
        out[ph] = _summarize_tls_crossing_bucket(merged)
    return out


def _empty_actuator_compliance_bucket() -> dict[str, Any]:
    return {
        "send_attempts": 0,
        "send_failures": 0,
        "evaluated_commands": 0,
        "infeasible_commands": 0,
        "command_kinematically_infeasible_count": 0,
        "command_decel_infeasible_count": 0,
        "max_decel_excess_mps": 0.0,
        "command_accel_infeasible_count": 0,
        "max_accel_excess_mps": 0.0,
        "actual_speed_tracked_commands": 0,
        "actual_speed_exceeds_command_count": 0,
        "max_actual_over_cmd_mps": 0.0,
        "red_light_cap_active_commands": 0,
        "red_light_cap_infeasible_count": 0,
        "command_exceeds_red_light_cap_count": 0,
        "actual_speed_exceeds_red_light_cap_count": 0,
        "max_actual_over_red_light_cap_mps": 0.0,
    }


def _summarize_actuator_compliance_bucket(
    bucket: Mapping[str, Any],
    *,
    kinematic_tol_mps: float,
    tracking_tol_mps: float,
    default_max_decel_mps2: float,
    default_max_accel_mps2: float,
) -> dict[str, Any]:
    send_att = int(bucket["send_attempts"])
    send_fail = int(bucket["send_failures"])
    eval_cmds = int(bucket["evaluated_commands"])
    infeas = int(bucket["infeasible_commands"])
    kin_infeas = int(bucket["command_kinematically_infeasible_count"])
    tracked = int(bucket["actual_speed_tracked_commands"])
    over_cmd = int(bucket["actual_speed_exceeds_command_count"])
    red_active = int(bucket["red_light_cap_active_commands"])
    red_infeas = int(bucket["red_light_cap_infeasible_count"])
    cmd_over_red = int(bucket["command_exceeds_red_light_cap_count"])
    act_over_red = int(bucket["actual_speed_exceeds_red_light_cap_count"])
    return {
        "send_attempts": send_att,
        "send_failures": send_fail,
        "send_failure_rate": validate_ratio("actuator.send_failure_rate", send_fail, send_att),
        "evaluated_commands": eval_cmds,
        "infeasible_commands": infeas,
        "infeasible_command_rate": validate_ratio(
            "actuator.infeasible_command_rate", infeas, eval_cmds
        ),
        "command_kinematically_infeasible_count": kin_infeas,
        "command_kinematically_infeasible_rate": validate_ratio(
            "actuator.command_kinematically_infeasible_rate", kin_infeas, eval_cmds
        ),
        "command_decel_infeasible_count": int(bucket["command_decel_infeasible_count"]),
        "max_decel_excess_mps": float(bucket["max_decel_excess_mps"]),
        "command_accel_infeasible_count": int(bucket["command_accel_infeasible_count"]),
        "max_accel_excess_mps": float(bucket["max_accel_excess_mps"]),
        "actual_speed_tracked_commands": tracked,
        "actual_speed_exceeds_command_count": over_cmd,
        "actual_speed_exceeds_command_rate": validate_ratio(
            "actuator.actual_speed_exceeds_command_rate", over_cmd, tracked
        ),
        "max_actual_over_cmd_mps": float(bucket["max_actual_over_cmd_mps"]),
        "red_light_cap_active_commands": red_active,
        "red_light_cap_infeasible_count": red_infeas,
        "command_exceeds_red_light_cap_count": cmd_over_red,
        "actual_speed_exceeds_red_light_cap_count": act_over_red,
        "max_actual_over_red_light_cap_mps": float(
            bucket["max_actual_over_red_light_cap_mps"]
        ),
        "kinematic_tol_mps": float(kinematic_tol_mps),
        "tracking_tol_mps": float(tracking_tol_mps),
        "default_max_decel_mps2": float(default_max_decel_mps2),
        "default_max_accel_mps2": float(default_max_accel_mps2),
    }


def _aggregate_actuator_compliance_summaries(
    per_episode: Sequence[Mapping[str, Any]],
    *,
    kinematic_tol_mps: float = DEFAULT_KINEMATIC_TOL_MPS,
    tracking_tol_mps: float = DEFAULT_TRACKING_TOL_MPS,
    default_max_decel_mps2: float = DEFAULT_MAX_DECEL_MPS2,
    default_max_accel_mps2: float = DEFAULT_MAX_ACCEL_MPS2,
) -> dict[str, Any]:
    sum_keys = (
        "send_attempts",
        "send_failures",
        "evaluated_commands",
        "infeasible_commands",
        "command_kinematically_infeasible_count",
        "command_decel_infeasible_count",
        "command_accel_infeasible_count",
        "actual_speed_tracked_commands",
        "actual_speed_exceeds_command_count",
        "red_light_cap_active_commands",
        "red_light_cap_infeasible_count",
        "command_exceeds_red_light_cap_count",
        "actual_speed_exceeds_red_light_cap_count",
    )
    max_keys = (
        "max_decel_excess_mps",
        "max_accel_excess_mps",
        "max_actual_over_cmd_mps",
        "max_actual_over_red_light_cap_mps",
    )
    out: dict[str, Any] = {}
    for ph in ("main", "drain"):
        merged = _empty_actuator_compliance_bucket()
        for ep in per_episode:
            b = ep.get(ph)
            if not isinstance(b, Mapping):
                continue
            for sk in sum_keys:
                merged[sk] += int(b.get(sk, 0))
            for mk in max_keys:
                val = float(b.get(mk, 0.0))
                if val > merged[mk]:
                    merged[mk] = val
        out[ph] = _summarize_actuator_compliance_bucket(
            merged,
            kinematic_tol_mps=kinematic_tol_mps,
            tracking_tol_mps=tracking_tol_mps,
            default_max_decel_mps2=default_max_decel_mps2,
            default_max_accel_mps2=default_max_accel_mps2,
        )
    return out


def _summarize_non_directed_spatial_pet(
    events: Sequence[Mapping[str, Any]],
    *,
    risk_threshold_s: float,
) -> dict[str, Any]:
    by_phase: dict[str, dict[str, int]] = {
        ps: {
            "total": 0,
            "valid": 0,
            "overlap": 0,
            "short_non_overlap": 0,
            "expired_gap": 0,
            "timeout_uncleared": 0,
        }
        for ps in ("main", "drain", "cross_phase")
    }
    by_zone: dict[str, dict[str, int]] = {}
    non_overlap_count = 0
    overlap_count = 0
    short_non_overlap_count = 0
    expired_gap_count = 0
    timeout_uncleared_count = 0

    for ev in events:
        status = str(ev.get("status", ""))
        ps = str(ev.get("phase_scope", "main"))
        zid = str(ev.get("zone_id", ""))
        pet_s = ev.get("pet_s")

        pb = by_phase.setdefault(
            ps,
            {
                "total": 0,
                "valid": 0,
                "overlap": 0,
                "short_non_overlap": 0,
                "expired_gap": 0,
                "timeout_uncleared": 0,
            },
        )
        zb = by_zone.setdefault(
            zid,
            {
                "total": 0,
                "valid": 0,
                "overlap": 0,
                "short_non_overlap": 0,
                "expired_gap": 0,
                "timeout_uncleared": 0,
            },
        )
        pb["total"] += 1
        zb["total"] += 1

        if status == "valid":
            non_overlap_count += 1
            pb["valid"] += 1
            zb["valid"] += 1
            if pet_s is not None and float(pet_s) < risk_threshold_s:
                short_non_overlap_count += 1
                pb["short_non_overlap"] += 1
                zb["short_non_overlap"] += 1
        elif status == "overlap":
            overlap_count += 1
            pb["overlap"] += 1
            zb["overlap"] += 1
        elif status == "expired_gap":
            expired_gap_count += 1
            pb["expired_gap"] += 1
            zb["expired_gap"] += 1
        elif status == "timeout_uncleared":
            timeout_uncleared_count += 1
            pb["timeout_uncleared"] += 1
            zb["timeout_uncleared"] += 1

    return {
        "total_events": len(events),
        "valid_encounter_count": non_overlap_count + overlap_count,
        "non_overlap_count": non_overlap_count,
        "overlap_count": overlap_count,
        "short_non_overlap_pet_count": short_non_overlap_count,
        "expired_gap_count": expired_gap_count,
        "timeout_uncleared_count": timeout_uncleared_count,
        "by_phase_scope": by_phase,
        "by_zone": dict(sorted(by_zone.items())),
        "events": [dict(ev) for ev in events],
    }


def _aggregate_non_directed_spatial_pet(
    per_episode: Sequence[Mapping[str, Any]],
    *,
    risk_threshold_s: float,
) -> dict[str, Any]:
    all_events: list[Mapping[str, Any]] = []
    for ep in per_episode:
        all_events.extend(ep.get("events") or ())
    return _summarize_non_directed_spatial_pet(
        all_events,
        risk_threshold_s=risk_threshold_s,
    )


# ---------------------------------------------------------------------------
# Phase 1 Side-Channel Observer (wires conflicts.py + events.py end-to-end)
# ---------------------------------------------------------------------------


class Phase1SideChannelObserver:
    """External read-only side-channel wiring ``conflicts.py`` and ``events.py``.

    Attached via :meth:`attach` (wrapping ``env._backend`` in :class:`ReadOnlyBackendProxy`)
    and removed cleanly in :meth:`detach`. Records:
    - Real non-placeholder AV & cyclist snapshots on every physical substep (0.1 s)
    - Live target-junction TLS states per substep
    - Strictly directed-route event-level PET (separated ``main`` / ``drain`` /
      ``cross_phase``, real merging ``rear_past_clear_line`` boundaries, explicit
      interaction window), with non-matching spatial zone overlaps logged separately
    - Full-config TTC (both pair-instance and physical substep rates, independent
      ``av_cyclist`` TTC, separated ``main`` vs ``drain``)
    - Substep actual-speed jerk smoothness across separated ``global`` /
      ``near_junction`` / ``potential_interaction_35m`` / ``interaction`` scopes
    - Candidate exposure & real missed-selection diagnostics (with ``run_id``, ``env_id``)
    - Completeness invariants (``main`` vs ``drain``, including route-topology TLS
      stop-line crossings and real actuator kinematic feasibility / tracking compliance)
    """

    def __init__(
        self,
        *,
        topology: NetTopology,
        extraction: ConflictExtractionResult,
        cyclist_vclass: str = "bicycle",
        exposure_distance_m: float = DEFAULT_EXPOSURE_DISTANCE_M,
        near_junction_distance_m: float = DEFAULT_NEAR_JUNCTION_DISTANCE_M,
        exposure_tls_buckets: tuple[str, ...] | None = ("g/G",),
        pet_config: PETMatchingConfig | None = None,
        ttc_config: TTCConfig | None = None,
        smoothness_config: SmoothnessConfig | None = None,
        default_max_decel_mps2: float = DEFAULT_MAX_DECEL_MPS2,
        default_max_accel_mps2: float = DEFAULT_MAX_ACCEL_MPS2,
        kinematic_tol_mps: float = DEFAULT_KINEMATIC_TOL_MPS,
        tracking_tol_mps: float = DEFAULT_TRACKING_TOL_MPS,
    ) -> None:
        self.topology = topology
        self.extraction = extraction
        self.conflicts: tuple[ConflictRecord, ...] = extraction.conflicts
        self.zones: dict[str, ZoneSpec] = {
            c.zone.zone_id: zone_from_mapping(c.zone.to_dict()) for c in self.conflicts
        }
        self.conflict_by_zone: dict[str, ConflictRecord] = {
            c.zone.zone_id: c for c in self.conflicts
        }
        tls_ids: set[str] = set(topology.tls_logics.keys())
        for c in self.conflicts:
            if c.tls.tl_id:
                tls_ids.add(c.tls.tl_id)
            if c.tls.av_tl_id:
                tls_ids.add(c.tls.av_tl_id)
            if c.tls.bike_tl_id:
                tls_ids.add(c.tls.bike_tl_id)
        self.target_tls_ids: tuple[str, ...] = tuple(sorted(tls_ids))

        self.cyclist_vclass = str(cyclist_vclass)
        self.exposure_distance_m = float(exposure_distance_m)
        self.near_junction_distance_m = float(near_junction_distance_m)
        self.exposure_tls_buckets: tuple[str, ...] | None = (
            tuple(exposure_tls_buckets) if exposure_tls_buckets is not None else None
        )
        self.pet_config = pet_config if pet_config is not None else PETMatchingConfig()
        self.ttc_config = ttc_config if ttc_config is not None else TTCConfig()
        self.smoothness_config = (
            smoothness_config if smoothness_config is not None else SmoothnessConfig()
        )
        self.default_max_decel_mps2 = float(default_max_decel_mps2)
        self.default_max_accel_mps2 = float(default_max_accel_mps2)
        self.kinematic_tol_mps = float(kinematic_tol_mps)
        self.tracking_tol_mps = float(tracking_tol_mps)

        self._attached_env: Any = None
        self._original_backend: Any = None

        # Per-episode mutable state (reset in begin_episode)
        self._run_id: str = "default_run"
        self._env_id: str = "env_0"
        self._episode_id: str = "ep_0"
        self._phase: PhaseName = "main"
        self._decision_step: int = 0
        self._substep_counter: int = 0
        self._in_rl_step: bool = False
        self._current_step_agents: frozenset[str] = frozenset()
        self._rl_control_active: bool = False
        self._av_id_set: frozenset[str] = frozenset()
        self._expected_cyclists: set[str] = set()
        self._sim_step_length: float = 0.1
        self._enforce_red_light_stop: bool = True
        self._smooth_red_light: bool = False
        self._yield_decel: float = -3.5

        self._vclass_cache: dict[str, str] = {}
        self._geom_cache: dict[str, tuple[float | None, float | None]] = {}
        self._route_cache: dict[str, tuple[str, ...]] = {}
        self._lane_length_cache: dict[str, float] = {}
        self._route_match_cache: dict[tuple[tuple[str, ...], str, str], bool] = {}
        self._route_tls_conns_cache: dict[tuple[str, ...], tuple[_RouteTLSConnection, ...]] = {}
        self._kinematic_limits_cache: dict[str, tuple[float, float]] = {}

        self._integrity: SnapshotIntegrityTracker = SnapshotIntegrityTracker()
        self._last_real_snap: RealSubstepSnapshot | None = None
        self._prev_real_snap: RealSubstepSnapshot | None = None
        self._last_sim_time_by_veh: dict[str, float] = {}
        self._av_last_lane: dict[str, str] = {}
        self._av_max_slot: dict[str, int] = {}
        self._av_crossed_tls_occurrences: set[tuple[str, int]] = set()
        self._av_crossed_tls_fallback: set[tuple[str, str, int]] = set()
        self._prev_tls_states: dict[str, str] = {}

        self._ttc_acc: TTCAccumulator = TTCAccumulator(self.ttc_config)
        self._zone_occ_state: dict[tuple[str, str], bool] = {}
        self._zone_occ_samples: dict[str, dict[str, list[OccupancySample]]] = {}
        self._speed_samples: list[SpeedSample] = []
        self._exposure_observations: list[ExposureObservation] = []
        self._event_windows: list[EventWindowRecord] = []

        # Route-matched candidate sets per zone for directed AV-cyclist PET matching
        self._zone_route_avs: dict[str, set[str]] = {}
        self._zone_route_bikes: dict[str, set[str]] = {}
        self._zone_wrong_via_vehicles: dict[str, set[str]] = {}

        # Per-phase completeness & diagnostics tracking
        self._known_avs: set[str] = set()
        self._known_cyclists: set[str] = set()
        self._spawned_avs: dict[PhaseName, set[str]] = {"main": set(), "drain": set()}
        self._spawned_cyclists: dict[PhaseName, set[str]] = {"main": set(), "drain": set()}
        self._arrived_avs: dict[PhaseName, set[str]] = {"main": set(), "drain": set()}
        self._arrived_cyclists: dict[PhaseName, set[str]] = {"main": set(), "drain": set()}
        self._collided_vehicles_all: set[str] = set()
        self._collided_vehicles_main: set[str] = set()
        self._active_collision_pairs: set[frozenset[str]] = set()
        self._collisions: dict[PhaseName, dict[str, int]] = {}
        self._red_light_crossings: dict[PhaseName, int] = {"main": 0, "drain": 0}
        self._red_light_opportunities: dict[PhaseName, int] = {"main": 0, "drain": 0}
        self._tls_crossing_stats: dict[PhaseName, dict[str, Any]] = {
            "main": _empty_tls_crossing_bucket(),
            "drain": _empty_tls_crossing_bucket(),
        }
        self._pending_speed_cmds: dict[str, _PendingSpeedCommand] = {}
        self._actuator_stats: dict[PhaseName, dict[str, Any]] = {
            "main": _empty_actuator_compliance_bucket(),
            "drain": _empty_actuator_compliance_bucket(),
        }
        self._send_attempts_main_fallback: int = 0
        self._drain_substeps: int = 0
        self._drain_start_time: float | None = None
        self._drain_end_time: float | None = None
        self._unfinished_avs_at_drain: set[str] = set()
        self._unfinished_cycs_at_drain: set[str] = set()
        self._removed_on_last_substep: set[str] = set()

        # Episode diagnostic summaries populated by finalize_episode
        self._last_non_directed_spatial_pet: dict[str, Any] = _summarize_non_directed_spatial_pet(
            (), risk_threshold_s=self.pet_config.risk_threshold_s
        )
        self._last_tls_stop_line_crossings: dict[str, Any] = {
            "main": _summarize_tls_crossing_bucket(_empty_tls_crossing_bucket()),
            "drain": _summarize_tls_crossing_bucket(_empty_tls_crossing_bucket()),
        }
        self._last_actuator_compliance: dict[str, Any] = {
            "main": _summarize_actuator_compliance_bucket(
                _empty_actuator_compliance_bucket(),
                kinematic_tol_mps=self.kinematic_tol_mps,
                tracking_tol_mps=self.tracking_tol_mps,
                default_max_decel_mps2=self.default_max_decel_mps2,
                default_max_accel_mps2=self.default_max_accel_mps2,
            ),
            "drain": _summarize_actuator_compliance_bucket(
                _empty_actuator_compliance_bucket(),
                kinematic_tol_mps=self.kinematic_tol_mps,
                tracking_tol_mps=self.tracking_tol_mps,
                default_max_decel_mps2=self.default_max_decel_mps2,
                default_max_accel_mps2=self.default_max_accel_mps2,
            ),
        }

    @property
    def last_non_directed_spatial_pet(self) -> dict[str, Any]:
        return copy.deepcopy(self._last_non_directed_spatial_pet)

    @property
    def last_tls_stop_line_crossings(self) -> dict[str, Any]:
        return copy.deepcopy(self._last_tls_stop_line_crossings)

    @property
    def last_actuator_compliance(self) -> dict[str, Any]:
        return copy.deepcopy(self._last_actuator_compliance)

    def attach(self, env: Any) -> ReadOnlyBackendProxy:
        """Attach strictly read-only proxy around ``env._backend`` without mutating logic."""
        if self._attached_env is not None:
            self.detach()
        original = env._backend
        if isinstance(original, ReadOnlyBackendProxy):
            original = original.wrapped_backend
        proxy = ReadOnlyBackendProxy(
            original,
            self._on_after_substep,
            on_set_speed=self._on_set_speed,
        )
        env._backend = proxy
        self._attached_env = env
        self._original_backend = original
        self.sync_env_config(env)
        return proxy

    def detach(self) -> None:
        """Restore the unwrapped ``env._backend`` cleanly."""
        if self._attached_env is not None and self._original_backend is not None:
            self._attached_env._backend = self._original_backend
        self._attached_env = None
        self._original_backend = None

    def sync_env_config(self, env: Any) -> None:
        """Read immutable actuator/red-light envelope parameters from ``env`` read-only."""
        self._enforce_red_light_stop = bool(getattr(env, "enforce_red_light_stop", True))
        self._smooth_red_light = bool(getattr(env, "smooth_red_light", False))
        self._yield_decel = float(getattr(env, "yield_decel", -3.5))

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
        """Reset per-episode side-channel accumulators prior to ``env.reset()``."""
        self._run_id = str(run_id)
        self._env_id = str(env_id)
        self._episode_id = str(episode_id)
        self._phase = "main"
        self._decision_step = 0
        self._substep_counter = 0
        self._in_rl_step = False
        self._current_step_agents = frozenset()
        self._rl_control_active = str(control_mode).strip().lower() == "rl"
        self._av_id_set = frozenset(str(a) for a in possible_agents)
        self._expected_cyclists = set()
        self._sim_step_length = float(sim_step_length)
        if enforce_red_light_stop is not None:
            self._enforce_red_light_stop = bool(enforce_red_light_stop)
        if smooth_red_light is not None:
            self._smooth_red_light = bool(smooth_red_light)
        if yield_decel is not None:
            self._yield_decel = float(yield_decel)

        self._vclass_cache = {}
        self._geom_cache = {}
        self._route_cache = {}
        self._lane_length_cache = {}
        self._route_match_cache = {}
        self._route_tls_conns_cache = {}
        self._kinematic_limits_cache = {}

        self._integrity = SnapshotIntegrityTracker()
        self._last_real_snap = None
        self._prev_real_snap = None
        self._last_sim_time_by_veh = {}
        self._av_last_lane = {}
        self._av_max_slot = {}
        self._av_crossed_tls_occurrences = set()
        self._av_crossed_tls_fallback = set()
        self._prev_tls_states = {}

        self._ttc_acc = TTCAccumulator(
            self.ttc_config,
            run_id=self._run_id,
            env_id=self._env_id,
            episode_id=self._episode_id,
        )
        self._zone_occ_state = {}
        self._zone_occ_samples = {zid: {} for zid in self.zones}
        self._speed_samples = []
        self._exposure_observations = []
        self._event_windows = []

        self._zone_route_avs = {zid: set() for zid in self.zones}
        self._zone_route_bikes = {zid: set() for zid in self.zones}
        self._zone_wrong_via_vehicles = {zid: set() for zid in self.zones}

        self._known_avs = set(self._av_id_set)
        self._known_cyclists = set()
        self._spawned_avs = {"main": set(), "drain": set()}
        self._spawned_cyclists = {"main": set(), "drain": set()}
        self._arrived_avs = {"main": set(), "drain": set()}
        self._arrived_cyclists = {"main": set(), "drain": set()}
        self._collided_vehicles_all = set()
        self._collided_vehicles_main = set()
        self._active_collision_pairs = set()
        self._collisions = {
            "main": {"total": 0, "av_cyclist": 0, "av_motor": 0, "other": 0},
            "drain": {"total": 0, "av_cyclist": 0, "av_motor": 0, "other": 0},
        }
        self._red_light_crossings = {"main": 0, "drain": 0}
        self._red_light_opportunities = {"main": 0, "drain": 0}
        self._tls_crossing_stats = {
            "main": _empty_tls_crossing_bucket(),
            "drain": _empty_tls_crossing_bucket(),
        }
        self._pending_speed_cmds = {}
        self._actuator_stats = {
            "main": _empty_actuator_compliance_bucket(),
            "drain": _empty_actuator_compliance_bucket(),
        }
        self._send_attempts_main_fallback = 0
        self._drain_substeps = 0
        self._drain_start_time = None
        self._drain_end_time = None
        self._unfinished_avs_at_drain = set()
        self._unfinished_cycs_at_drain = set()
        self._removed_on_last_substep = set()

    def sync_expected_cyclists(self, env: Any) -> None:
        """Read expected cyclist IDs and actuator config from ``env`` read-only after reset."""
        self.sync_env_config(env)
        exp = getattr(env, "_expected_cyclists", None)
        if exp:
            self._expected_cyclists = {str(cid) for cid in exp}
            self._known_cyclists.update(self._expected_cyclists)

    def begin_decision_step(
        self,
        decision_step: int,
        step_agents: Sequence[str],
    ) -> None:
        """Mark the active decision step right before ``env.step(actions)``."""
        self._decision_step = int(decision_step)
        self._in_rl_step = True
        self._current_step_agents = frozenset(str(a) for a in step_agents)

    def end_decision_step(self) -> None:
        self._in_rl_step = False
        self._current_step_agents = frozenset()

    def enter_drain_phase(self) -> None:
        """Switch side-channel capture from ``main`` to ``drain`` phase."""
        self._phase = "drain"
        self._in_rl_step = False
        self._current_step_agents = frozenset()
        self._pending_speed_cmds = {}
        self._drain_start_time = (
            self._last_real_snap.sim_time if self._last_real_snap is not None else 0.0
        )
        self._drain_end_time = self._drain_start_time
        self._unfinished_avs_at_drain = (
            (self._known_avs | self._spawned_avs["main"])
            - self._arrived_avs["main"]
            - self._collided_vehicles_main
        )
        self._unfinished_cycs_at_drain = (
            (self._expected_cyclists | self._known_cyclists | self._spawned_cyclists["main"])
            - self._arrived_cyclists["main"]
            - self._collided_vehicles_main
        )

    def _route_matches_conflict(
        self,
        route: tuple[str, ...] | None,
        conflict: ConflictRecord,
        side: str,
    ) -> bool:
        if not route:
            return False
        key = (route, conflict.conflict_id, side)
        cached = self._route_match_cache.get(key)
        if cached is not None:
            return cached
        conn = conflict.av_connection if side == "av" else conflict.bike_connection
        hit = _route_contains_edge_pair(route, conn.from_edge, conn.to_edge)
        self._route_match_cache[key] = hit
        return hit

    def _vehicle_matches_conflict_connection(
        self,
        vs: VehicleSnapshot,
        conflict: ConflictRecord,
        side: str,
    ) -> bool:
        """Match vehicle route & directed connection without drifting from ``conflicts.py``."""
        if not vs.route or not self._route_matches_conflict(vs.route, conflict, side):
            return False
        conn = conflict.av_connection if side == "av" else conflict.bike_connection
        if vs.lane_id and vs.lane_id.startswith(":"):
            fe = self.topology.internal_lane_to_from_edge.get(vs.lane_id)
            te = self.topology.internal_lane_to_to_edge.get(vs.lane_id)
            if fe == conn.from_edge and te == conn.to_edge:
                return vs.lane_id in conn.via_chain
        return True

    def _get_route_tls_connections(
        self, route: tuple[str, ...]
    ) -> tuple[_RouteTLSConnection, ...]:
        """Precompute ordered TLS-controlled edge-pair transitions along ``route``."""
        cached = self._route_tls_conns_cache.get(route)
        if cached is not None:
            return cached
        out: list[_RouteTLSConnection] = []
        for i in range(len(route) - 1):
            fe = route[i]
            te = route[i + 1]
            req_refs = self.topology.conn_edge_to_requests.get((fe, te), ())
            tls_links: list[Any] = []
            via_map: dict[str, Any] = {}
            fl_map: dict[int, Any] = {}
            tl_map: dict[int, Any] = {}
            for jid, ridx in req_refs:
                link = self.topology.get_request_link(jid, ridx)
                if (
                    link is not None
                    and link.tl_id is not None
                    and link.tls_link_index is not None
                ):
                    tls_links.append(link)
                    for vl in link.via_chain:
                        via_map.setdefault(vl, link)
                    fl_map.setdefault(link.from_lane, link)
                    tl_map.setdefault(link.to_lane, link)
            if tls_links:
                out.append(
                    _RouteTLSConnection(
                        edge_idx_from=i,
                        from_edge=fe,
                        to_edge=te,
                        links=tuple(tls_links),
                        via_to_link=via_map,
                        from_lane_to_link=fl_map,
                        to_lane_to_link=tl_map,
                    )
                )
        result = tuple(out)
        self._route_tls_conns_cache[route] = result
        return result

    def _resolve_route_slot(
        self,
        vs: VehicleSnapshot,
        prev_slot: int | None,
    ) -> int | None:
        """Map ``(lane_id, route_index)`` to monotonic topological cursor along ``vs.route``.

        Normal edge ``route[i]`` maps to ``2 * i``; internal lane(s) connecting
        ``route[i] -> route[i + 1]`` (including multi-hop ``via_chain``) map to ``2 * i + 1``.
        """
        if not vs.lane_id or not vs.route:
            return None
        route = vs.route
        lane_id = vs.lane_id
        r_idx = vs.route_index

        if lane_id.startswith(":"):
            from_e = self.topology.internal_lane_to_from_edge.get(lane_id, "")
            to_e = self.topology.internal_lane_to_to_edge.get(lane_id, "")
            if not from_e or not to_e:
                req_link = self.topology.get_request_by_via(lane_id)
                if req_link is not None:
                    from_e = req_link.from_edge
                    to_e = req_link.to_edge
            if not from_e or not to_e:
                return None
            if r_idx is not None:
                if (
                    0 <= r_idx < len(route) - 1
                    and route[r_idx] == from_e
                    and route[r_idx + 1] == to_e
                ):
                    return 2 * r_idx + 1
                if (
                    0 < r_idx < len(route)
                    and route[r_idx - 1] == from_e
                    and route[r_idx] == to_e
                ):
                    return 2 * (r_idx - 1) + 1
            occs = [
                i
                for i in range(len(route) - 1)
                if route[i] == from_e and route[i + 1] == to_e
            ]
            if not occs:
                return None
            if prev_slot is not None:
                fwd = [i for i in occs if 2 * i + 1 >= prev_slot]
                chosen = fwd[0] if fwd else occs[-1]
            elif r_idx is not None:
                chosen = min(occs, key=lambda i: abs(i - r_idx))
            else:
                chosen = occs[0]
            return 2 * chosen + 1

        edge_id = (
            self.topology.lanes[lane_id].edge_id
            if lane_id in self.topology.lanes
            else lane_id.rsplit("_", 1)[0]
        )
        if r_idx is not None and 0 <= r_idx < len(route) and route[r_idx] == edge_id:
            return 2 * r_idx
        occs = [i for i, e in enumerate(route) if e == edge_id]
        if not occs:
            return None
        if prev_slot is not None:
            fwd = [i for i in occs if 2 * i >= prev_slot]
            chosen = fwd[0] if fwd else occs[-1]
        elif r_idx is not None:
            chosen = min(occs, key=lambda i: abs(i - r_idx))
        else:
            chosen = occs[0]
        return 2 * chosen

    def _pick_tls_link_for_crossing(
        self,
        tls_conn: _RouteTLSConnection,
        *,
        prev_lane: str | None,
        curr_lane: str | None,
    ) -> Any:
        if curr_lane and curr_lane in tls_conn.via_to_link:
            return tls_conn.via_to_link[curr_lane]
        if prev_lane and not prev_lane.startswith(":"):
            prev_spec = self.topology.lanes.get(prev_lane)
            if prev_spec is not None and prev_spec.edge_id == tls_conn.from_edge:
                hit = tls_conn.from_lane_to_link.get(prev_spec.index)
                if hit is not None:
                    return hit
            elif prev_lane.rsplit("_", 1)[0] == tls_conn.from_edge:
                try:
                    hit = tls_conn.from_lane_to_link.get(int(prev_lane.rsplit("_", 1)[1]))
                    if hit is not None:
                        return hit
                except (ValueError, IndexError):
                    pass
        if curr_lane and not curr_lane.startswith(":"):
            curr_spec = self.topology.lanes.get(curr_lane)
            if curr_spec is not None and curr_spec.edge_id == tls_conn.to_edge:
                hit = tls_conn.to_lane_to_link.get(curr_spec.index)
                if hit is not None:
                    return hit
            elif curr_lane.rsplit("_", 1)[0] == tls_conn.to_edge:
                try:
                    hit = tls_conn.to_lane_to_link.get(int(curr_lane.rsplit("_", 1)[1]))
                    if hit is not None:
                        return hit
                except (ValueError, IndexError):
                    pass
        return tls_conn.links[0]

    def _compute_red_light_cap_from_snapshot(
        self,
        prev_snap: RealSubstepSnapshot | None,
        veh_id: str,
    ) -> float | None:
        """Pure read-only replica of red/yellow-light stopping cap using ``prev_snap``."""
        if not self._enforce_red_light_stop or prev_snap is None:
            return None
        vs = prev_snap.vehicles.get(veh_id)
        if vs is None:
            return None
        if (
            vs.lane_id is None
            or vs.lane_id.startswith(":")
            or vs.lane_pos is None
            or vs.lane_length is None
            or vs.speed is None
            or not vs.route
            or vs.route_index is None
        ):
            return None
        r_idx = int(vs.route_index)
        if not (0 <= r_idx < len(vs.route)):
            return None
        tls_conns = self._get_route_tls_connections(vs.route)
        upcoming = next((tc for tc in tls_conns if tc.edge_idx_from >= r_idx), None)
        if upcoming is None:
            return None

        dist = max(0.0, float(vs.lane_length) - float(vs.lane_pos))
        for k in range(r_idx, upcoming.edge_idx_from):
            via_len = self.topology.resolve_edge_pair_via_length(vs.route[k], vs.route[k + 1])
            nxt_len = self.topology.edge_lengths.get(vs.route[k + 1])
            if via_len is None or nxt_len is None:
                return None
            dist += via_len + nxt_len
        if dist > 45.0:
            return None

        req_link = self._pick_tls_link_for_crossing(
            upcoming,
            prev_lane=vs.lane_id if upcoming.edge_idx_from == r_idx else None,
            curr_lane=None,
        )
        raw_state = prev_snap.live_tls_states.get(req_link.tl_id)
        if raw_state is None or not (0 <= req_link.tls_link_index < len(raw_state)):
            return None
        sig_char = raw_state[req_link.tls_link_index]
        if sig_char in ("g", "G", "o", "O"):
            return None

        v0 = max(0.0, float(vs.speed))
        stop_margin = 0.5 if self._smooth_red_light else 1.5
        red_decel = 2.0 if self._smooth_red_light else 3.0
        safe_stop_v = math.sqrt(2.0 * red_decel * max(0.0, dist - stop_margin))
        stop_trigger_dist = max(
            8.0,
            (v0 * v0) / (2.0 * red_decel) + (4.5 if self._smooth_red_light else 4.0),
        )
        if sig_char in ("y", "Y"):
            max_brake = max(0.5, abs(self._yield_decel))
            d_min_stop = (v0 * v0) / (2.0 * max_brake) + stop_margin
            if d_min_stop <= dist <= stop_trigger_dist:
                return safe_stop_v
            return None
        if sig_char in ("r", "R"):
            if self._smooth_red_light:
                return safe_stop_v if dist <= 45.0 else None
            return safe_stop_v if dist <= stop_trigger_dist else None
        return safe_stop_v if dist <= stop_trigger_dist else None

    def _on_set_speed(
        self,
        veh_id: str,
        cmd_speed: float,
        succeeded: bool,
        err_reason: str | None,
    ) -> None:
        """Read-only observer invoked on every ``conn.vehicle.setSpeed(veh_id, speed)``."""
        del err_reason
        if veh_id not in self._av_id_set:
            return
        # Negative speed (e.g. -1.0) releases control to SUMO's native model, not a speed target.
        if not math.isfinite(cmd_speed) or cmd_speed < 0.0:
            return
        phase = self._phase
        bucket = self._actuator_stats[phase]
        bucket["send_attempts"] += 1
        if not succeeded:
            bucket["send_failures"] += 1
            return

        prev_snap = self._last_real_snap
        v_prev: float | None = None
        if prev_snap is not None and veh_id in prev_snap.vehicles:
            raw_v = prev_snap.vehicles[veh_id].speed
            if raw_v is not None and math.isfinite(raw_v) and raw_v >= 0.0:
                v_prev = float(raw_v)
        red_cap = self._compute_red_light_cap_from_snapshot(prev_snap, veh_id)
        self._pending_speed_cmds[veh_id] = _PendingSpeedCommand(
            veh_id=veh_id,
            cmd_speed=float(cmd_speed),
            v_prev=v_prev,
            red_light_cap_mps=red_cap,
            phase=phase,
            decision_step=self._decision_step,
        )

    def _cache_av_kinematic_limits(
        self,
        conn: Any,
        active_av_ids: Sequence[str],
    ) -> None:
        """Read static vType ``decel`` / ``accel`` once per AV (pure read-only getters)."""
        veh_api = getattr(conn, "vehicle", None)
        get_decel = getattr(veh_api, "getDecel", None) if veh_api is not None else None
        get_accel = getattr(veh_api, "getAccel", None) if veh_api is not None else None
        for av_id in active_av_ids:
            if av_id in self._kinematic_limits_cache:
                continue
            max_decel = self.default_max_decel_mps2
            max_accel = self.default_max_accel_mps2
            if callable(get_decel):
                try:
                    raw_d = float(get_decel(av_id))
                    if math.isfinite(raw_d) and raw_d > 0.0:
                        max_decel = raw_d
                except Exception:
                    pass
            if callable(get_accel):
                try:
                    raw_a = float(get_accel(av_id))
                    if math.isfinite(raw_a) and raw_a > 0.0:
                        max_accel = raw_a
                except Exception:
                    pass
            self._kinematic_limits_cache[av_id] = (max_decel, max_accel)

    def _evaluate_pending_speed_commands(
        self,
        pending_cmds: Mapping[str, _PendingSpeedCommand],
        prev_snap: RealSubstepSnapshot | None,
        snap: RealSubstepSnapshot,
    ) -> None:
        """Evaluate kinematic feasibility and post-step actual-speed tracking for sent commands."""
        if not pending_cmds:
            return
        dt = self._sim_step_length
        if prev_snap is not None:
            raw_dt = snap.sim_time - prev_snap.sim_time
            if math.isfinite(raw_dt) and raw_dt > 1e-9:
                dt = float(raw_dt)
        if dt <= 0.0:
            return

        kin_tol = self.kinematic_tol_mps
        trk_tol = self.tracking_tol_mps
        for vid, cmd in pending_cmds.items():
            if cmd.v_prev is None:
                continue
            bucket = self._actuator_stats[cmd.phase]
            max_decel, max_accel = self._kinematic_limits_cache.get(
                vid,
                (self.default_max_decel_mps2, self.default_max_accel_mps2),
            )
            v_prev = cmd.v_prev
            v_cmd = cmd.cmd_speed
            v_min_reach = max(0.0, v_prev - max_decel * dt)
            v_max_reach = v_prev + max_accel * dt

            decel_excess = max(0.0, v_min_reach - v_cmd)
            accel_excess = max(0.0, v_cmd - v_max_reach)
            decel_infeas = decel_excess > kin_tol
            accel_infeas = accel_excess > kin_tol
            kin_infeas = decel_infeas or accel_infeas

            red_cap = cmd.red_light_cap_mps
            red_cap_infeas = False
            cmd_over_red = False
            if red_cap is not None:
                bucket["red_light_cap_active_commands"] += 1
                if red_cap < v_min_reach - kin_tol:
                    red_cap_infeas = True
                    bucket["red_light_cap_infeasible_count"] += 1
                if v_cmd > red_cap + trk_tol:
                    cmd_over_red = True
                    bucket["command_exceeds_red_light_cap_count"] += 1

            bucket["evaluated_commands"] += 1
            if decel_infeas:
                bucket["command_decel_infeasible_count"] += 1
                if decel_excess > bucket["max_decel_excess_mps"]:
                    bucket["max_decel_excess_mps"] = decel_excess
            if accel_infeas:
                bucket["command_accel_infeasible_count"] += 1
                if accel_excess > bucket["max_accel_excess_mps"]:
                    bucket["max_accel_excess_mps"] = accel_excess
            if kin_infeas:
                bucket["command_kinematically_infeasible_count"] += 1

            is_infeas = bool(kin_infeas or red_cap_infeas)
            if is_infeas:
                bucket["infeasible_commands"] += 1

            v_after: float | None = None
            post_vs = snap.vehicles.get(vid)
            if post_vs is not None and post_vs.speed is not None and math.isfinite(post_vs.speed):
                v_after = float(post_vs.speed)
                bucket["actual_speed_tracked_commands"] += 1
                over_cmd = v_after - v_cmd
                if over_cmd > trk_tol:
                    bucket["actual_speed_exceeds_command_count"] += 1
                    if over_cmd > bucket["max_actual_over_cmd_mps"]:
                        bucket["max_actual_over_cmd_mps"] = over_cmd
                    if not is_infeas:
                        self._event_windows.append(
                            EventWindowRecord(
                                run_id=self._run_id,
                                env_id=self._env_id,
                                episode_id=self._episode_id,
                                vehicle_id=vid,
                                decision_step=cmd.decision_step,
                                substep=snap.substep,
                                sim_time=snap.sim_time,
                                phase=cmd.phase,
                                event_type="actual_speed_exceeds_command",
                                is_failure=False,
                                payload={
                                    "v_prev": v_prev,
                                    "v_cmd": v_cmd,
                                    "v_after": v_after,
                                    "over_cmd_mps": over_cmd,
                                    "max_decel_mps2": max_decel,
                                    "max_accel_mps2": max_accel,
                                },
                            )
                        )
                if red_cap is not None:
                    over_red = v_after - red_cap
                    if over_red > trk_tol:
                        bucket["actual_speed_exceeds_red_light_cap_count"] += 1
                        if over_red > bucket["max_actual_over_red_light_cap_mps"]:
                            bucket["max_actual_over_red_light_cap_mps"] = over_red

            if is_infeas:
                self._event_windows.append(
                    EventWindowRecord(
                        run_id=self._run_id,
                        env_id=self._env_id,
                        episode_id=self._episode_id,
                        vehicle_id=vid,
                        decision_step=cmd.decision_step,
                        substep=snap.substep,
                        sim_time=snap.sim_time,
                        phase=cmd.phase,
                        event_type="infeasible_command",
                        is_failure=True,
                        payload={
                            "v_prev": v_prev,
                            "v_cmd": v_cmd,
                            "v_after": v_after,
                            "dt_s": dt,
                            "max_decel_mps2": max_decel,
                            "max_accel_mps2": max_accel,
                            "v_min_reachable": v_min_reach,
                            "v_max_reachable": v_max_reach,
                            "decel_excess_mps": decel_excess,
                            "accel_excess_mps": accel_excess,
                            "red_light_cap_mps": red_cap,
                            "red_light_cap_infeasible": red_cap_infeas,
                            "cmd_exceeds_red_light_cap": cmd_over_red,
                        },
                    )
                )

    def _on_after_substep(self, conn: Any) -> None:
        """Callback invoked immediately after every 0.1 s ``backend.step()``."""
        phase = self._phase
        d_step = self._decision_step
        substep = self._substep_counter
        self._substep_counter += 1

        pending_cmds = self._pending_speed_cmds
        self._pending_speed_cmds = {}

        # Fallback send-attempt count for stubs that never invoke conn.vehicle.setSpeed.
        if (
            phase == "main"
            and self._in_rl_step
            and self._rl_control_active
            and self._last_real_snap is not None
        ):
            pre_active_avs = (
                set(self._last_real_snap.active_av_ids) - self._removed_on_last_substep
            )
            self._send_attempts_main_fallback += len(self._current_step_agents & pre_active_avs)

        prev_snap = self._last_real_snap
        snap = collect_real_substep_snapshot(
            conn,
            phase=phase,
            decision_step=d_step,
            substep=substep,
            av_id_set=self._av_id_set,
            cyclist_vclass=self.cyclist_vclass,
            target_tls_ids=self.target_tls_ids,
            topology=self.topology,
            integrity=self._integrity,
            vclass_cache=self._vclass_cache,
            geom_cache=self._geom_cache,
            route_cache=self._route_cache,
            lane_length_cache=self._lane_length_cache,
        )

        # Cache static AV decel/accel limits read-only and evaluate pending speed commands.
        self._cache_av_kinematic_limits(conn, snap.active_av_ids)
        self._evaluate_pending_speed_commands(pending_cmds, prev_snap, snap)

        if phase == "drain":
            self._drain_substeps += 1
            if self._drain_start_time is None:
                self._drain_start_time = snap.sim_time
            self._drain_end_time = snap.sim_time

        self._prev_real_snap = prev_snap
        self._last_real_snap = snap

        # Track lifecycle (spawned/arrived) per phase
        for vid in snap.active_av_ids:
            self._known_avs.add(vid)
            self._spawned_avs[phase].add(vid)
        for vid in snap.active_cyclist_ids:
            self._known_cyclists.add(vid)
            self._spawned_cyclists[phase].add(vid)
        for vid in snap.departed_ids:
            if vid in self._known_avs:
                self._spawned_avs[phase].add(vid)
            if vid in self._known_cyclists or vid in self._expected_cyclists:
                self._known_cyclists.add(vid)
                self._spawned_cyclists[phase].add(vid)
        for vid in snap.arrived_ids:
            if vid in self._known_avs:
                self._spawned_avs[phase].add(vid)
                self._arrived_avs[phase].add(vid)
            if vid in self._known_cyclists or vid in self._expected_cyclists:
                self._known_cyclists.add(vid)
                self._spawned_cyclists[phase].add(vid)
                self._arrived_cyclists[phase].add(vid)

        # Deduplicated collision tracking separated by phase
        self._ingest_collisions(snap)

        # Track AV TLS stop-line crossings via monotonic route-topology transitions
        self._ingest_red_light_crossings(snap)

        # Track route-matched AV/bike IDs per conflict zone + strictly per-zone occupancy
        zone_occupied_avs_by_zone: dict[str, set[str]] = {zid: set() for zid in self.zones}
        zone_occupied_bikes_by_zone: dict[str, set[str]] = {zid: set() for zid in self.zones}
        strict_inc_ids: set[str] = set()
        for vid, vs in snap.vehicles.items():
            if vs.role not in ("av", "cyclist"):
                continue
            prev_t = self._last_sim_time_by_veh.get(vid)
            strict_inc = prev_t is None or snap.sim_time > prev_t
            if strict_inc:
                self._last_sim_time_by_veh[vid] = snap.sim_time
                strict_inc_ids.add(vid)

            side = "av" if vs.role == "av" else "bike"
            matched_zones_for_vid: set[str] = set()
            if vs.route:
                for c in self.conflicts:
                    zid = c.zone.zone_id
                    if self._route_matches_conflict(vs.route, c, side):
                        if self._vehicle_matches_conflict_connection(vs, c, side):
                            matched_zones_for_vid.add(zid)
                            if side == "av":
                                self._zone_route_avs[zid].add(vid)
                            else:
                                self._zone_route_bikes[zid].add(vid)
                        else:
                            # Vehicle traversed a non-matching via_lane for the same edge pair
                            self._zone_wrong_via_vehicles[zid].add(vid)

            if (
                strict_inc
                and vs.x is not None
                and vs.y is not None
                and vs.heading_rad is not None
                and vs.length is not None
                and vs.width is not None
            ):
                obb = OBB2D(
                    x=vs.x,
                    y=vs.y,
                    heading_rad=vs.heading_rad,
                    length=vs.length,
                    width=vs.width,
                    heading_convention="math_ccw",
                )
                for zid, zone_spec in self.zones.items():
                    occ_key = (zid, vid)
                    was_occ = self._zone_occ_state.get(occ_key, False)
                    occ = evaluate_zone_occupancy(zone_spec, obb, was_occupied=was_occ)
                    self._zone_occ_state[occ_key] = occ
                    self._zone_occ_samples[zid].setdefault(vid, []).append(
                        OccupancySample(
                            sim_time=snap.sim_time,
                            occupied=occ,
                            phase=phase,
                            decision_step=d_step,
                            substep=substep,
                        )
                    )
                    if occ and zid in matched_zones_for_vid:
                        if vs.role == "av":
                            zone_occupied_avs_by_zone[zid].add(vid)
                        else:
                            zone_occupied_bikes_by_zone[zid].add(vid)

        # Pairwise swept OBB/SAT TTC on every physical substep (AV ego vs all other vehicles)
        kin_by_id: dict[str, OBBKinematics] = {}
        for vid, vs in snap.vehicles.items():
            if (
                vs.x is not None
                and vs.y is not None
                and vs.heading_rad is not None
                and vs.length is not None
                and vs.width is not None
                and vs.speed is not None
                and vs.speed >= 0.0
            ):
                kin_role: Any = vs.role if vs.role in ("av", "cyclist", "motor") else "other"
                kin_by_id[vid] = OBBKinematics(
                    veh_id=vid,
                    x=vs.x,
                    y=vs.y,
                    heading_rad=vs.heading_rad,
                    length=vs.length,
                    width=vs.width,
                    speed=vs.speed,
                    heading_convention="math_ccw",
                    role=kin_role,
                )

        av_ttc_interaction_ids: set[str] = set()
        for av_id in snap.active_av_ids:
            av_kin = kin_by_id.get(av_id)
            if av_kin is None:
                continue
            for other_id, other_kin in kin_by_id.items():
                if other_id == av_id:
                    continue
                if other_kin.role == "av":
                    # Deduplicate unordered AV-AV pairs while preserving directional
                    # car-following where only the follower passes the direction filter.
                    if other_id < av_id:
                        continue
                    fwd_ok, _ = passes_direction_filter(av_kin, other_kin, self.ttc_config)
                    if fwd_ok:
                        ego_kin, target_kin = av_kin, other_kin
                    else:
                        rev_ok, _ = passes_direction_filter(other_kin, av_kin, self.ttc_config)
                        if rev_ok:
                            ego_kin, target_kin = other_kin, av_kin
                        else:
                            ego_kin, target_kin = av_kin, other_kin
                else:
                    ego_kin, target_kin = av_kin, other_kin

                res = self._ttc_acc.record_pair(
                    ego_kin,
                    target_kin,
                    sim_time=snap.sim_time,
                    phase=phase,
                    run_id=self._run_id,
                    env_id=self._env_id,
                    episode_id=self._episode_id,
                    decision_step=d_step,
                    substep=substep,
                )
                if res.included and res.lt_3s:
                    if res.pair_type == "av_cyclist":
                        av_ttc_interaction_ids.add(ego_kin.veh_id)
                    if res.lt_2s:
                        self._event_windows.append(
                            EventWindowRecord(
                                run_id=self._run_id,
                                env_id=self._env_id,
                                episode_id=self._episode_id,
                                vehicle_id=ego_kin.veh_id,
                                decision_step=d_step,
                                substep=substep,
                                sim_time=snap.sim_time,
                                phase=phase,
                                event_type="ttc_lt_2s",
                                is_failure=True,
                                payload={
                                    "other_id": target_kin.veh_id,
                                    "pair_type": res.pair_type,
                                    "ttc_s": res.ttc_s,
                                },
                            )
                        )
                    else:
                        self._event_windows.append(
                            EventWindowRecord(
                                run_id=self._run_id,
                                env_id=self._env_id,
                                episode_id=self._episode_id,
                                vehicle_id=ego_kin.veh_id,
                                decision_step=d_step,
                                substep=substep,
                                sim_time=snap.sim_time,
                                phase=phase,
                                event_type="ttc_2s_to_3s",
                                is_failure=False,
                                payload={
                                    "other_id": target_kin.veh_id,
                                    "pair_type": res.pair_type,
                                    "ttc_s": res.ttc_s,
                                },
                            )
                        )

        # Separate 35 m potential interaction (qualifying candidate conflict exposure on a
        # shared ConflictRecord) from actual conflict interaction (same-zone route-matched
        # co-occupancy OR pairwise AV-cyclist TTC < 3.0 s).
        av_potential_interaction_35m_ids: set[str] = set()
        if snap.active_av_ids and snap.active_cyclist_ids and self.conflicts:
            for c in self.conflicts:
                cand_avs = [
                    aid
                    for aid in snap.active_av_ids
                    if self._vehicle_matches_conflict_connection(snap.vehicles[aid], c, "av")
                ]
                if not cand_avs:
                    continue
                cand_bikes = [
                    bid
                    for bid in snap.active_cyclist_ids
                    if self._vehicle_matches_conflict_connection(snap.vehicles[bid], c, "bike")
                ]
                if not cand_bikes:
                    continue
                if (
                    self.exposure_tls_buckets is not None
                    and c.tls.av_tl_id is not None
                    and c.tls.bike_tl_id is not None
                ):
                    tls_st = read_conflict_tls_state(c, snap.live_tls_states)
                    if tls_st.bucket not in self.exposure_tls_buckets:
                        continue
                active_bikes_in_win = False
                for bid in cand_bikes:
                    bst = evaluate_vehicle_conflict_state(
                        snap.vehicles[bid], c, self.topology, side="bike"
                    )
                    if bst.route_contains_connection is not True:
                        continue
                    if bst.route_progress == "inside" or (
                        bst.route_progress == "approaching"
                        and bst.dist_to_connection_entry_m is not None
                        and 0.0 <= bst.dist_to_connection_entry_m <= self.exposure_distance_m
                    ):
                        active_bikes_in_win = True
                        break
                if not active_bikes_in_win:
                    continue
                for aid in cand_avs:
                    if aid in av_potential_interaction_35m_ids:
                        continue
                    ast = evaluate_vehicle_conflict_state(
                        snap.vehicles[aid], c, self.topology, side="av"
                    )
                    if ast.route_contains_connection is not True:
                        continue
                    if ast.route_progress == "inside" or (
                        ast.route_progress == "approaching"
                        and ast.dist_to_connection_entry_m is not None
                        and 0.0 <= ast.dist_to_connection_entry_m <= self.exposure_distance_m
                    ):
                        av_potential_interaction_35m_ids.add(aid)

        # Record AV actual substep speeds for jerk / stop / restart smoothness metrics
        for av_id in snap.active_av_ids:
            if av_id not in strict_inc_ids:
                continue
            vs = snap.vehicles[av_id]
            if vs.speed is None or vs.speed < 0.0:
                continue
            d_junc = dist_to_upcoming_junction_from_topology(
                vs, self.topology, max_lookahead_m=self.near_junction_distance_m + 5.0
            )
            near_junc = bool(
                (vs.lane_id is not None and vs.lane_id.startswith(":"))
                or (d_junc is not None and d_junc <= self.near_junction_distance_m)
            )
            in_same_zone_co_occ = any(
                (av_id in zone_occupied_avs_by_zone[zid])
                and bool(zone_occupied_bikes_by_zone[zid])
                for zid in self.zones
            )
            in_inter = bool(in_same_zone_co_occ or (av_id in av_ttc_interaction_ids))
            in_pot35 = bool(av_id in av_potential_interaction_35m_ids)
            self._speed_samples.append(
                SpeedSample(
                    run_id=self._run_id,
                    env_id=self._env_id,
                    episode_id=self._episode_id,
                    vehicle_id=av_id,
                    decision_step=d_step,
                    substep=substep,
                    sim_time=snap.sim_time,
                    speed_mps=max(0.0, float(vs.speed)),
                    phase=phase,
                    near_junction=near_junc,
                    in_potential_interaction_35m=in_pot35,
                    in_interaction=in_inter,
                )
            )

        self._prev_tls_states = dict(snap.live_tls_states)

    def _ingest_collisions(self, snap: RealSubstepSnapshot) -> None:
        phase = snap.phase
        current_pairs: set[frozenset[str]] = set()
        unique_cols: list[tuple[frozenset[str], bool, RawCollisionInfo]] = []
        removed_now: set[str] = set()
        for col in snap.collisions:
            if not col.collider and not col.victim:
                continue
            if col.collider:
                removed_now.add(col.collider)
            if col.victim:
                removed_now.add(col.victim)
            pair = frozenset((col.collider, col.victim))
            if pair in current_pairs:
                continue
            current_pairs.add(pair)
            c_av = col.collider in self._known_avs
            v_av = col.victim in self._known_avs
            c_cyc = (col.collider in self._known_cyclists) or (
                col.collider_vclass == self.cyclist_vclass
            )
            v_cyc = (col.victim in self._known_cyclists) or (
                col.victim_vclass == self.cyclist_vclass
            )
            is_av_cyc = (c_av and v_cyc) or (v_av and c_cyc)
            unique_cols.append((pair, is_av_cyc, col))

        self._removed_on_last_substep = removed_now
        unique_cols.sort(key=lambda item: not item[1])

        for pair, is_av_cyc, col in unique_cols:
            c_seen = bool(col.collider) and (col.collider in self._collided_vehicles_all)
            v_seen = bool(col.victim) and (col.victim in self._collided_vehicles_all)
            already = pair in self._active_collision_pairs or c_seen or v_seen
            if col.collider:
                self._collided_vehicles_all.add(col.collider)
                if phase == "main":
                    self._collided_vehicles_main.add(col.collider)
            if col.victim:
                self._collided_vehicles_all.add(col.victim)
                if phase == "main":
                    self._collided_vehicles_main.add(col.victim)
            if already:
                continue

            c_av = col.collider in self._known_avs
            v_av = col.victim in self._known_avs
            c_cyc = (col.collider in self._known_cyclists) or (
                col.collider_vclass == self.cyclist_vclass
            )
            v_cyc = (col.victim in self._known_cyclists) or (
                col.victim_vclass == self.cyclist_vclass
            )
            bucket = self._collisions[phase]
            bucket["total"] += 1
            if is_av_cyc:
                bucket["av_cyclist"] += 1
                pair_type = "av_cyclist"
            elif (c_av and not v_cyc) or (v_av and not c_cyc):
                bucket["av_motor"] += 1
                pair_type = "av_motor"
            else:
                bucket["other"] += 1
                pair_type = "other"

            primary_veh = (
                col.collider
                if col.collider in self._known_avs
                else (col.victim or col.collider or "unknown")
            )
            self._event_windows.append(
                EventWindowRecord(
                    run_id=self._run_id,
                    env_id=self._env_id,
                    episode_id=self._episode_id,
                    vehicle_id=primary_veh,
                    decision_step=snap.decision_step,
                    substep=snap.substep,
                    sim_time=snap.sim_time,
                    phase=phase,
                    event_type="collision",
                    is_failure=True,
                    payload={
                        "collider": col.collider,
                        "victim": col.victim,
                        "pair_type": pair_type,
                        "lane_id": col.lane_id,
                        "collision_type": col.collision_type,
                    },
                )
            )
        self._active_collision_pairs = current_pairs

    def _record_tls_stop_line_crossing(
        self,
        *,
        snap: RealSubstepSnapshot,
        av_id: str,
        req_link: Any,
        prev_lane: str | None,
        curr_lane: str | None,
        edge_idx_from: int | None,
    ) -> None:
        """Record one deduplicated TLS stop-line entry using crossing-substep live TLS."""
        phase = snap.phase
        tl_id = req_link.tl_id
        link_idx = req_link.tls_link_index
        if tl_id is None or link_idx is None:
            return
        raw_state = snap.live_tls_states.get(tl_id)
        if raw_state is None or not (0 <= link_idx < len(raw_state)):
            return
        sig_char = raw_state[link_idx]

        prev_raw = self._prev_tls_states.get(tl_id)
        prev_char = (
            prev_raw[link_idx]
            if (prev_raw is not None and 0 <= link_idx < len(prev_raw))
            else None
        )

        prev_is_int = bool(prev_lane and prev_lane.startswith(":"))
        curr_is_int = bool(curr_lane and curr_lane.startswith(":"))
        if (not prev_is_int) and curr_is_int:
            trans_kind = "normal_to_internal"
        elif prev_is_int and curr_is_int:
            trans_kind = "internal_to_internal"
        elif (not prev_is_int) and (not curr_is_int):
            trans_kind = "normal_to_normal_skip"
        else:
            trans_kind = "internal_to_normal_skip"

        self._red_light_opportunities[phase] += 1
        tb_phase = self._tls_crossing_stats[phase]
        tb_phase["opportunities"] += 1
        tb_phase["by_signal_char"][sig_char] = tb_phase["by_signal_char"].get(sig_char, 0) + 1
        tb_phase["by_transition_kind"][trans_kind] = (
            tb_phase["by_transition_kind"].get(trans_kind, 0) + 1
        )
        tl_bucket = tb_phase["by_tl_id"].setdefault(
            tl_id,
            {
                "opportunities": 0,
                "red_light_crossings": 0,
                "red_light_crossings_by_substep_class": _empty_red_substep_class_counts(),
                "by_signal_char": {},
            },
        )
        tl_bucket["opportunities"] += 1
        tl_bucket["by_signal_char"][sig_char] = tl_bucket["by_signal_char"].get(sig_char, 0) + 1
        if prev_char is not None and prev_char != sig_char:
            tb_phase["prev_curr_signal_diff_count"] += 1

        if sig_char in ("r", "R"):
            red_sub_cls = _classify_red_light_crossing_substep(prev_char)
            self._red_light_crossings[phase] += 1
            tb_phase["red_light_crossings"] += 1
            tb_phase["red_light_crossings_by_substep_class"][red_sub_cls] += 1
            tl_bucket["red_light_crossings"] += 1
            tl_bucket["red_light_crossings_by_substep_class"][red_sub_cls] += 1
            self._event_windows.append(
                EventWindowRecord(
                    run_id=self._run_id,
                    env_id=self._env_id,
                    episode_id=self._episode_id,
                    vehicle_id=av_id,
                    decision_step=snap.decision_step,
                    substep=snap.substep,
                    sim_time=snap.sim_time,
                    phase=phase,
                    event_type="red_light_crossing",
                    is_failure=True,
                    payload={
                        "from_lane": prev_lane,
                        "curr_lane": curr_lane,
                        "via_lane": req_link.via_lane,
                        "from_edge": req_link.from_edge,
                        "to_edge": req_link.to_edge,
                        "route_edge_idx": edge_idx_from,
                        "transition_kind": trans_kind,
                        "tl_id": tl_id,
                        "tls_link_index": link_idx,
                        "tls_char": sig_char,
                        "prev_tls_char": prev_char,
                        "substep_class": red_sub_cls,
                    },
                )
            )

    def _ingest_red_light_crossings(self, snap: RealSubstepSnapshot) -> None:
        """Detect AV stop-line crossings along each AV's route topology.

        Handles ``normal -> internal``, ``internal -> internal`` across short ``0.20 m``
        connectors, ``normal -> normal`` skipping short ``0.10 m``–``0.26 m`` controlled
        internal lanes, and multi-hop ``via_chain`` transitions without double-counting.
        """
        for av_id in snap.active_av_ids:
            vs = snap.vehicles[av_id]
            curr_lane = vs.lane_id
            prev_lane = self._av_last_lane.get(av_id)
            prev_max_slot = self._av_max_slot.get(av_id)

            if curr_lane is not None and vs.route:
                curr_slot = self._resolve_route_slot(vs, prev_max_slot)
                if curr_slot is not None:
                    if prev_max_slot is None:
                        self._av_max_slot[av_id] = curr_slot
                        self._av_last_lane[av_id] = curr_lane
                        if curr_slot % 2 == 1:
                            self._av_crossed_tls_occurrences.add((av_id, curr_slot // 2))
                        continue

                    if curr_slot > prev_max_slot:
                        for tls_conn in self._get_route_tls_connections(vs.route):
                            target_slot = 2 * tls_conn.edge_idx_from + 1
                            if prev_max_slot < target_slot <= curr_slot:
                                occ_key = (av_id, tls_conn.edge_idx_from)
                                if occ_key in self._av_crossed_tls_occurrences:
                                    continue
                                self._av_crossed_tls_occurrences.add(occ_key)
                                req_link = self._pick_tls_link_for_crossing(
                                    tls_conn,
                                    prev_lane=prev_lane,
                                    curr_lane=curr_lane,
                                )
                                self._record_tls_stop_line_crossing(
                                    snap=snap,
                                    av_id=av_id,
                                    req_link=req_link,
                                    prev_lane=prev_lane,
                                    curr_lane=curr_lane,
                                    edge_idx_from=tls_conn.edge_idx_from,
                                )
                        self._av_max_slot[av_id] = curr_slot
                    self._av_last_lane[av_id] = curr_lane
                    continue

            # Degenerate fallback when route metadata is unavailable on a stub snapshot.
            if curr_lane is not None:
                if curr_lane.startswith(":") and prev_lane is not None and curr_lane != prev_lane:
                    req_link = self.topology.get_request_by_via(curr_lane)
                    if (
                        req_link is not None
                        and req_link.tl_id is not None
                        and req_link.tls_link_index is not None
                    ):
                        fb_key = (av_id, req_link.junction_id, req_link.request_index)
                        if fb_key not in self._av_crossed_tls_fallback:
                            self._av_crossed_tls_fallback.add(fb_key)
                            self._record_tls_stop_line_crossing(
                                snap=snap,
                                av_id=av_id,
                                req_link=req_link,
                                prev_lane=prev_lane,
                                curr_lane=curr_lane,
                                edge_idx_from=None,
                            )
                self._av_last_lane[av_id] = curr_lane

        # Also catch any AV that crossed a final short TLS connection and arrived in 1 substep.
        for av_id in snap.arrived_ids:
            if (
                av_id not in self._av_id_set
                or av_id in snap.vehicles
                or av_id in self._collided_vehicles_all
            ):
                continue
            route = self._route_cache.get(av_id)
            prev_max_slot = self._av_max_slot.get(av_id)
            prev_lane = self._av_last_lane.get(av_id)
            if not route or prev_max_slot is None:
                continue
            final_slot = 2 * (len(route) - 1)
            if final_slot <= prev_max_slot:
                continue
            for tls_conn in self._get_route_tls_connections(route):
                target_slot = 2 * tls_conn.edge_idx_from + 1
                if prev_max_slot < target_slot <= final_slot:
                    occ_key = (av_id, tls_conn.edge_idx_from)
                    if occ_key in self._av_crossed_tls_occurrences:
                        continue
                    self._av_crossed_tls_occurrences.add(occ_key)
                    req_link = self._pick_tls_link_for_crossing(
                        tls_conn,
                        prev_lane=prev_lane,
                        curr_lane=None,
                    )
                    self._record_tls_stop_line_crossing(
                        snap=snap,
                        av_id=av_id,
                        req_link=req_link,
                        prev_lane=prev_lane,
                        curr_lane=None,
                        edge_idx_from=tls_conn.edge_idx_from,
                    )
            self._av_max_slot[av_id] = final_slot

    def record_decision_exposure(
        self,
        *,
        decision_step: int,
        env: Any,
        infos: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """Record candidate exposure and real slot selection at a decision step.

        Uses the side-channel's REAL non-placeholder vehicle snapshots and live target-node
        TLS states, paired with the exact cyclist IDs selected into each active AV's
        observation slots.
        """
        snap = self._last_real_snap
        if snap is None or not self.conflicts:
            return

        obs_builder = getattr(env, "obs_builder", None)
        obs_config = getattr(env, "obs_config", None)
        if obs_config is None and obs_builder is not None:
            obs_config = getattr(obs_builder, "config", None)
        obs_snapshot = getattr(env, "_last_snapshot", None)
        sel_source = obs_snapshot if obs_snapshot is not None else snap
        use_obs_builder = (
            obs_builder
            if (
                obs_builder is not None
                and obs_snapshot is not None
                and callable(getattr(obs_builder, "select_visible_cyclists", None))
            )
            else None
        )
        eff_obs_cfg = (
            getattr(use_obs_builder, "config", None) or obs_config
            if use_obs_builder is not None
            else obs_config
        )

        active_decision_avs = [
            aid
            for aid in snap.active_av_ids
            if aid in infos and bool(infos[aid].get("active", True))
        ]
        if not active_decision_avs or not snap.active_cyclist_ids:
            return

        prepared_occ = None
        if eff_obs_cfg is not None and bool(getattr(eff_obs_cfg, "cyclist_los_occlusion", False)):
            from marl_decision.envs.visibility import prepare_occluders

            src_vehicles = getattr(sel_source, "vehicles", {})
            prepared_occ = prepare_occluders(
                src_vehicles.values(),
                cyclist_vclass=str(getattr(eff_obs_cfg, "cyclist_vclass", self.cyclist_vclass)),
            )

        selected_by_av: dict[str, frozenset[str]] = {}
        for aid in active_decision_avs:
            if eff_obs_cfg is not None or use_obs_builder is not None:
                selected_by_av[aid] = compute_selected_cyclist_ids(
                    sel_source,
                    aid,
                    eff_obs_cfg,
                    prepared_occluders=prepared_occ,
                    obs_builder=use_obs_builder,
                )
            else:
                selected_by_av[aid] = frozenset(snap.active_cyclist_ids)

        for conflict in self.conflicts:
            cand_avs = [
                aid
                for aid in active_decision_avs
                if self._route_matches_conflict(snap.vehicles[aid].route, conflict, "av")
            ]
            if not cand_avs:
                continue
            cand_bikes = [
                bid
                for bid in snap.active_cyclist_ids
                if self._route_matches_conflict(snap.vehicles[bid].route, conflict, "bike")
            ]
            if not cand_bikes:
                continue

            tls_state = read_conflict_tls_state(conflict, snap.live_tls_states)
            av_states: dict[str, VehicleConflictState] = {
                aid: evaluate_vehicle_conflict_state(
                    snap.vehicles[aid], conflict, self.topology, side="av"
                )
                for aid in cand_avs
            }
            bike_states: dict[str, VehicleConflictState] = {
                bid: evaluate_vehicle_conflict_state(
                    snap.vehicles[bid], conflict, self.topology, side="bike"
                )
                for bid in cand_bikes
            }

            for aid in cand_avs:
                a_st = av_states[aid]
                if a_st.route_contains_connection is not True:
                    continue
                sel_set = selected_by_av[aid]
                for bid in cand_bikes:
                    b_st = bike_states[bid]
                    if b_st.route_contains_connection is not True:
                        continue
                    is_sel = bid in sel_set
                    obs_rec = ExposureObservation(
                        episode_id=self._episode_id,
                        decision_step=int(decision_step),
                        av_id=aid,
                        bike_id=bid,
                        conflict_id=conflict.conflict_id,
                        junction_id=conflict.junction_id,
                        conflict_kind=conflict.conflict_kind,
                        av_state=a_st,
                        bike_state=b_st,
                        tls_state=tls_state,
                        selected=is_sel,
                        distance_window_m=self.exposure_distance_m,
                        run_id=self._run_id,
                        env_id=self._env_id,
                        substep=snap.substep,
                    )
                    self._exposure_observations.append(obs_rec)
                    if (not is_sel) and obs_rec.qualifies(
                        mode="approaching_or_inside",
                        distance_window_m=self.exposure_distance_m,
                        tls_buckets=self.exposure_tls_buckets,
                    ):
                        self._event_windows.append(
                            EventWindowRecord(
                                run_id=self._run_id,
                                env_id=self._env_id,
                                episode_id=self._episode_id,
                                vehicle_id=aid,
                                decision_step=int(decision_step),
                                substep=snap.substep,
                                sim_time=snap.sim_time,
                                phase="main",
                                event_type="missed_selection",
                                is_failure=False,
                                payload={
                                    "bike_id": bid,
                                    "conflict_id": conflict.conflict_id,
                                    "conflict_kind": conflict.conflict_kind,
                                    "av_dist_to_entry_m": a_st.dist_to_connection_entry_m,
                                    "bike_dist_to_entry_m": b_st.dist_to_connection_entry_m,
                                    "tls_bucket": tls_state.bucket,
                                },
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
    ) -> tuple[EpisodeEventReport, list[ExposureObservation], SnapshotIntegrityTracker]:
        """Finalize PET, TTC, smoothness, completeness, and exposure outputs for the episode."""
        last_sim_time = self._last_real_snap.sim_time if self._last_real_snap is not None else None
        ended_by_timeout = bool(av_timeout or cyclist_drain_censored)

        # 1. Extract per-zone occupancy intervals and match STRICTLY directed AV-cyclist PET.
        # Non-matching geometric zone co-occupancies are separated into non_directed_spatial_pet
        # and NEVER folded into main EpisodeEventReport PET denominators or risk rates.
        all_pet_events: list[PETEvent] = []
        non_directed_records: list[dict[str, Any]] = []
        interval_lookup: dict[tuple[str, str, int], OccupancyInterval] = {}
        for zid, zone_spec in self.zones.items():
            samples_by_veh = self._zone_occ_samples.get(zid, {})
            intervals_by_veh: dict[str, tuple[OccupancyInterval, ...]] = {}
            occ_avs: set[str] = set()
            occ_bikes: set[str] = set()
            for vid, s_list in samples_by_veh.items():
                ivs = extract_occupancy_intervals_from_samples(
                    zone_spec,
                    vid,
                    s_list,
                    ended_by_timeout=ended_by_timeout,
                )
                if ivs:
                    intervals_by_veh[vid] = ivs
                    for iv in ivs:
                        interval_lookup[(zid, vid, iv.entry_index)] = iv
                    if vid in self._known_avs:
                        occ_avs.add(vid)
                    elif vid in self._known_cyclists:
                        occ_bikes.add(vid)

            wrong_vias = self._zone_wrong_via_vehicles.get(zid, set())
            route_avs = self._zone_route_avs.get(zid, set()) - wrong_vias
            route_bikes = self._zone_route_bikes.get(zid, set()) - wrong_vias

            directed_pairs: set[tuple[str, str]] = {
                (aid, bid)
                for aid in sorted(route_avs)
                for bid in sorted(route_bikes)
            }
            if directed_pairs:
                zone_pets = match_zone_pet_events(
                    zone_spec,
                    intervals_by_veh,
                    candidate_pairs=sorted(directed_pairs),
                    include_no_encounter=True,
                    include_unmatched_entries=True,
                    observation_end_time=last_sim_time,
                    config=self.pet_config,
                )
                all_pet_events.extend(zone_pets)

            # Separate non-directed spatial pairs (both occupied polygon, >=1 route mismatch).
            non_directed_pairs: set[tuple[str, str]] = {
                (aid, bid)
                for aid in sorted(occ_avs)
                for bid in sorted(occ_bikes)
                if (aid, bid) not in directed_pairs
            }
            if non_directed_pairs:
                nd_pets = match_zone_pet_events(
                    zone_spec,
                    intervals_by_veh,
                    candidate_pairs=sorted(non_directed_pairs),
                    include_no_encounter=False,
                    include_unmatched_entries=False,
                    observation_end_time=last_sim_time,
                    config=self.pet_config,
                )
                for ev in nd_pets:
                    if ev.leader_id is None or ev.follower_id is None:
                        continue
                    av_pair_id = (
                        ev.entity_pair[0]
                        if ev.entity_pair[0] in self._known_avs
                        else ev.entity_pair[1]
                    )
                    bike_pair_id = (
                        ev.entity_pair[1]
                        if av_pair_id == ev.entity_pair[0]
                        else ev.entity_pair[0]
                    )
                    non_directed_records.append(
                        {
                            "episode_id": self._episode_id,
                            "zone_id": ev.zone_id,
                            "zone_kind": ev.zone_kind,
                            "av_id": av_pair_id,
                            "bike_id": bike_pair_id,
                            "pair_id": ev.pair_id,
                            "entry_index": ev.entry_index,
                            "av_route_matches": av_pair_id in route_avs,
                            "bike_route_matches": bike_pair_id in route_bikes,
                            "status": ev.status,
                            "leader_id": ev.leader_id,
                            "follower_id": ev.follower_id,
                            "leader_entry_time": ev.leader_entry_time,
                            "leader_clear_time": ev.leader_clear_time,
                            "follower_entry_time": ev.follower_entry_time,
                            "follower_clear_time": ev.follower_clear_time,
                            "pet_s": ev.pet_s,
                            "overlap_duration_s": ev.overlap_duration_s,
                            "phase_scope": ev.phase_scope,
                        }
                    )

        self._last_non_directed_spatial_pet = _summarize_non_directed_spatial_pet(
            non_directed_records,
            risk_threshold_s=self.pet_config.risk_threshold_s,
        )

        # Derive ZoneClearanceEvents for post-clear AV restart delay (main phase, directed only).
        clearance_events: list[ZoneClearanceEvent] = []
        seen_clearances: set[tuple[str, str, float]] = set()
        for ev in all_pet_events:
            if (
                ev.phase_scope == "main"
                and ev.status in ("valid", "overlap")
                and ev.leader_id in self._known_cyclists
                and ev.follower_id in self._known_avs
                and ev.leader_clear_time is not None
            ):
                ckey = (ev.follower_id, ev.zone_id, round(ev.leader_clear_time, 6))
                if ckey not in seen_clearances:
                    seen_clearances.add(ckey)
                    clearance_events.append(
                        ZoneClearanceEvent(
                            vehicle_id=ev.follower_id,
                            zone_id=ev.zone_id,
                            clear_time=ev.leader_clear_time,
                            phase="main",
                            near_junction=True,
                            in_potential_interaction_35m=True,
                            in_interaction=True,
                        )
                    )

            # Record failure / opt-in PET event windows with exact 6-tuple lineage
            if ev.status in ("overlap", "valid", "timeout_uncleared"):
                ref_iv: OccupancyInterval | None = None
                if ev.follower_id is not None and ev.follower_entry_index is not None:
                    ref_iv = interval_lookup.get((ev.zone_id, ev.follower_id, ev.follower_entry_index))
                if ref_iv is None and ev.leader_id is not None and ev.leader_entry_index is not None:
                    ref_iv = interval_lookup.get((ev.zone_id, ev.leader_id, ev.leader_entry_index))
                ev_phase: PhaseName = ref_iv.entry_phase if ref_iv is not None else "main"
                ev_dstep = (
                    ref_iv.entry_decision_step
                    if (ref_iv is not None and ref_iv.entry_decision_step is not None)
                    else 0
                )
                ev_sub = (
                    ref_iv.entry_substep
                    if (ref_iv is not None and ref_iv.entry_substep is not None)
                    else 0
                )
                ev_time = (
                    ev.follower_entry_time
                    if ev.follower_entry_time is not None
                    else (ev.leader_entry_time if ev.leader_entry_time is not None else 0.0)
                )
                av_vid = (
                    ev.entity_pair[0]
                    if ev.entity_pair[0] in self._known_avs
                    else ev.entity_pair[1]
                )
                if ev.status == "overlap":
                    self._event_windows.append(
                        EventWindowRecord(
                            run_id=self._run_id,
                            env_id=self._env_id,
                            episode_id=self._episode_id,
                            vehicle_id=av_vid,
                            decision_step=ev_dstep,
                            substep=ev_sub,
                            sim_time=ev_time,
                            phase=ev_phase,
                            event_type="pet_overlap",
                            is_failure=True,
                            payload={
                                "zone_id": ev.zone_id,
                                "pair_id": ev.pair_id,
                                "pet_s": ev.pet_s,
                                "overlap_duration_s": ev.overlap_duration_s,
                                "phase_scope": ev.phase_scope,
                            },
                        )
                    )
                elif ev.status == "timeout_uncleared":
                    self._event_windows.append(
                        EventWindowRecord(
                            run_id=self._run_id,
                            env_id=self._env_id,
                            episode_id=self._episode_id,
                            vehicle_id=av_vid,
                            decision_step=ev_dstep,
                            substep=ev_sub,
                            sim_time=ev_time,
                            phase=ev_phase,
                            event_type="pet_timeout_uncleared",
                            is_failure=True,
                            payload={
                                "zone_id": ev.zone_id,
                                "pair_id": ev.pair_id,
                                "phase_scope": ev.phase_scope,
                            },
                        )
                    )
                elif ev.status == "valid" and ev.pet_s is not None:
                    is_short = ev.pet_s < self.pet_config.risk_threshold_s
                    self._event_windows.append(
                        EventWindowRecord(
                            run_id=self._run_id,
                            env_id=self._env_id,
                            episode_id=self._episode_id,
                            vehicle_id=av_vid,
                            decision_step=ev_dstep,
                            substep=ev_sub,
                            sim_time=ev_time,
                            phase=ev_phase,
                            event_type="pet_short" if is_short else "pet_valid",
                            is_failure=is_short,
                            payload={
                                "zone_id": ev.zone_id,
                                "pair_id": ev.pair_id,
                                "pet_s": ev.pet_s,
                                "phase_scope": ev.phase_scope,
                            },
                        )
                    )

        # 2. Smoothness (main phase, actual substep speed diffs -> m/s^3 jerk)
        smooth_cfg = self.smoothness_config
        if smooth_cfg.max_step_gap_s is None and self._sim_step_length > 0.0:
            smooth_cfg = SmoothnessConfig(
                harsh_brake_threshold_mps2=smooth_cfg.harsh_brake_threshold_mps2,
                stop_speed_threshold_mps=smooth_cfg.stop_speed_threshold_mps,
                restart_speed_threshold_mps=smooth_cfg.restart_speed_threshold_mps,
                max_step_gap_s=2.5 * self._sim_step_length,
            )
        smoothness_main = compute_episode_smoothness(
            self._speed_samples,
            clearance_events=clearance_events,
            config=smooth_cfg,
            phase="main",
        )
        for hb in smoothness_main.harsh_brake_onsets:
            self._event_windows.append(
                EventWindowRecord(
                    run_id=self._run_id,
                    env_id=self._env_id,
                    episode_id=self._episode_id,
                    vehicle_id=hb.vehicle_id,
                    decision_step=hb.decision_step,
                    substep=hb.substep,
                    sim_time=hb.sim_time,
                    phase="main",
                    event_type="harsh_brake_onset",
                    is_failure=False,
                    payload={
                        "accel_mps2": hb.accel_mps2,
                        "near_junction": hb.near_junction,
                        "in_potential_interaction_35m": hb.in_potential_interaction_35m,
                        "in_interaction": hb.in_interaction,
                    },
                )
            )

        # 3. TTC summaries (main + optional drain, always preserving independent av_cyclist)
        ttc_main = self._ttc_acc.summarize(phase="main", pair_type="all")
        ttc_by_pair_main = {
            "av_cyclist": self._ttc_acc.summarize(phase="main", pair_type="av_cyclist"),
            "av_motor": self._ttc_acc.summarize(phase="main", pair_type="av_motor"),
        }
        ttc_drain = (
            self._ttc_acc.summarize(phase="drain", pair_type="all") if drain_enabled else None
        )
        ttc_by_pair_drain = (
            {
                "av_cyclist": self._ttc_acc.summarize(phase="drain", pair_type="av_cyclist"),
                "av_motor": self._ttc_acc.summarize(phase="drain", pair_type="av_motor"),
            }
            if drain_enabled
            else {}
        )

        # 4. Completeness (strictly separated main vs drain, real actuator feasibility)
        safe_av_main = self._arrived_avs["main"] - self._collided_vehicles_main
        av_denom_main = max(
            len(self._known_avs),
            len(self._spawned_avs["main"] | self._arrived_avs["main"]),
        )
        safe_cyc_main = self._arrived_cyclists["main"] - self._collided_vehicles_main
        cyc_denom_main = max(
            len(self._expected_cyclists),
            len(self._spawned_cyclists["main"] | self._arrived_cyclists["main"]),
        )
        col_main = self._collisions["main"]

        act_main = dict(self._actuator_stats["main"])
        if act_main["send_attempts"] > 0:
            send_fail_main = max(int(act_main["send_failures"]), max(0, int(speed_cmd_failures)))
            send_att_main = max(int(act_main["send_attempts"]), send_fail_main)
        elif self._rl_control_active:
            send_fail_main = max(0, int(speed_cmd_failures))
            send_att_main = max(self._send_attempts_main_fallback, send_fail_main)
        else:
            send_fail_main = 0
            send_att_main = 0
        act_main["send_attempts"] = send_att_main
        act_main["send_failures"] = send_fail_main

        act_drain = dict(self._actuator_stats["drain"])
        send_fail_drain = int(act_drain["send_failures"])
        send_att_drain = max(int(act_drain["send_attempts"]), send_fail_drain)
        act_drain["send_attempts"] = send_att_drain
        act_drain["send_failures"] = send_fail_drain

        self._last_tls_stop_line_crossings = {
            "main": _summarize_tls_crossing_bucket(self._tls_crossing_stats["main"]),
            "drain": _summarize_tls_crossing_bucket(self._tls_crossing_stats["drain"]),
        }
        self._last_actuator_compliance = {
            "main": _summarize_actuator_compliance_bucket(
                act_main,
                kinematic_tol_mps=self.kinematic_tol_mps,
                tracking_tol_mps=self.tracking_tol_mps,
                default_max_decel_mps2=self.default_max_decel_mps2,
                default_max_accel_mps2=self.default_max_accel_mps2,
            ),
            "drain": _summarize_actuator_compliance_bucket(
                act_drain,
                kinematic_tol_mps=self.kinematic_tol_mps,
                tracking_tol_mps=self.tracking_tol_mps,
                default_max_decel_mps2=self.default_max_decel_mps2,
                default_max_accel_mps2=self.default_max_accel_mps2,
            ),
        }

        completeness_main = PhaseCompleteness(
            phase="main",
            av_arrived_safely=len(safe_av_main),
            av_denominator=av_denom_main,
            cyclist_arrived_safely=len(safe_cyc_main),
            cyclist_denominator=cyc_denom_main,
            collisions_total=col_main["total"],
            collisions_av_cyclist=col_main["av_cyclist"],
            collisions_av_motor=col_main["av_motor"],
            collisions_other=col_main["other"],
            timeouts=1 if av_timeout else 0,
            timeout_denominator=1,
            deadlocks=1 if main_gridlock else 0,
            deadlock_denominator=1,
            red_light_crossings=self._red_light_crossings["main"],
            red_light_opportunities=self._red_light_opportunities["main"],
            infeasible_commands=int(act_main["infeasible_commands"]),
            commands_total=int(act_main["evaluated_commands"]),
            send_failures=send_fail_main,
            send_attempts=send_att_main,
            drain_entered=False,
            drain_substeps=0,
            drain_duration_s=0.0,
        )

        completeness_drain: PhaseCompleteness | None = None
        if drain_enabled:
            drain_entered = self._drain_substeps > 0
            col_drain = self._collisions["drain"]
            if drain_entered:
                safe_av_drain = self._arrived_avs["drain"] - self._collided_vehicles_all
                av_denom_drain = len(
                    self._unfinished_avs_at_drain
                    | self._spawned_avs["drain"]
                    | self._arrived_avs["drain"]
                )
                safe_cyc_drain = self._arrived_cyclists["drain"] - self._collided_vehicles_all
                cyc_denom_drain = len(
                    self._unfinished_cycs_at_drain
                    | self._spawned_cyclists["drain"]
                    | self._arrived_cyclists["drain"]
                )
                drain_dur_s = (
                    max(0.0, self._drain_end_time - self._drain_start_time)
                    if (self._drain_start_time is not None and self._drain_end_time is not None)
                    else self._drain_substeps * self._sim_step_length
                )
                completeness_drain = PhaseCompleteness(
                    phase="drain",
                    av_arrived_safely=len(safe_av_drain),
                    av_denominator=av_denom_drain,
                    cyclist_arrived_safely=len(safe_cyc_drain),
                    cyclist_denominator=cyc_denom_drain,
                    collisions_total=col_drain["total"],
                    collisions_av_cyclist=col_drain["av_cyclist"],
                    collisions_av_motor=col_drain["av_motor"],
                    collisions_other=col_drain["other"],
                    timeouts=1 if cyclist_drain_censored else 0,
                    timeout_denominator=1,
                    deadlocks=1 if drain_gridlock else 0,
                    deadlock_denominator=1,
                    red_light_crossings=self._red_light_crossings["drain"],
                    red_light_opportunities=self._red_light_opportunities["drain"],
                    infeasible_commands=int(act_drain["infeasible_commands"]),
                    commands_total=int(act_drain["evaluated_commands"]),
                    send_failures=send_fail_drain,
                    send_attempts=send_att_drain,
                    drain_entered=True,
                    drain_substeps=self._drain_substeps,
                    drain_duration_s=drain_dur_s,
                )
            else:
                completeness_drain = PhaseCompleteness(
                    phase="drain",
                    av_arrived_safely=0,
                    av_denominator=0,
                    cyclist_arrived_safely=0,
                    cyclist_denominator=0,
                    collisions_total=0,
                    collisions_av_cyclist=0,
                    collisions_av_motor=0,
                    collisions_other=0,
                    timeouts=0,
                    timeout_denominator=0,
                    deadlocks=0,
                    deadlock_denominator=0,
                    red_light_crossings=0,
                    red_light_opportunities=0,
                    infeasible_commands=0,
                    commands_total=0,
                    send_failures=0,
                    send_attempts=0,
                    drain_entered=False,
                    drain_substeps=0,
                    drain_duration_s=0.0,
                )

        report = EpisodeEventReport(
            run_id=self._run_id,
            env_id=self._env_id,
            episode_id=self._episode_id,
            pet_events=tuple(all_pet_events),
            ttc_main=ttc_main,
            smoothness_main=smoothness_main,
            completeness_main=completeness_main,
            completeness_drain=completeness_drain,
            ttc_drain=ttc_drain,
            ttc_by_pair_type_main=ttc_by_pair_main,
            ttc_by_pair_type_drain=ttc_by_pair_drain,
            event_windows=tuple(self._event_windows),
            pet_risk_threshold_s=self.pet_config.risk_threshold_s,
            pet_max_interaction_gap_s=self.pet_config.max_interaction_gap_s,
        )
        return report, list(self._exposure_observations), self._integrity


# ---------------------------------------------------------------------------
# Rollout trace & OFF-vs-ON parity verification
# ---------------------------------------------------------------------------


@dataclass
class EpisodeRolloutTrace:
    """Exact deterministic trace captured for OFF-vs-ON parity comparison."""

    seed: int
    episode_id: str
    rl_steps: int
    step_actions: list[dict[str, int]]
    step_rewards: list[dict[str, float]]
    episode_returns: dict[str, float]
    mean_av_return: float
    legacy_metrics: dict[str, Any]
    wall_time_s: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "episode_id": self.episode_id,
            "rl_steps": self.rl_steps,
            "mean_av_return": self.mean_av_return,
            "episode_returns": dict(self.episode_returns),
            "legacy_metrics": _json_sanitize(self.legacy_metrics),
            "wall_time_s": round(self.wall_time_s, 4),
        }


def compare_parity_traces(
    off_trace: EpisodeRolloutTrace,
    on_trace: EpisodeRolloutTrace,
    *,
    float_tol: float = PARITY_FLOAT_TOL,
) -> dict[str, Any]:
    """Compare side-channel OFF vs ON traces for exact action/collision/throughput/return parity."""
    # 1. Step-by-step, AV-by-AV exact discrete action comparison
    step_count_match = (len(off_trace.step_actions) == len(on_trace.step_actions)) and (
        off_trace.rl_steps == on_trace.rl_steps
    )
    max_steps = max(len(off_trace.step_actions), len(on_trace.step_actions))
    decisions_compared = 0
    action_mismatches = 0
    first_action_mismatch: dict[str, Any] | None = None

    for step_idx in range(max_steps):
        a_off = off_trace.step_actions[step_idx] if step_idx < len(off_trace.step_actions) else None
        a_on = on_trace.step_actions[step_idx] if step_idx < len(on_trace.step_actions) else None
        if a_off is None or a_on is None:
            present = a_off if a_off is not None else (a_on or {})
            cnt = max(1, len(present))
            decisions_compared += cnt
            action_mismatches += cnt
            if first_action_mismatch is None:
                first_action_mismatch = {
                    "decision_step": step_idx,
                    "agent_id": None,
                    "off_action": a_off,
                    "on_action": a_on,
                    "reason": "step_count_mismatch",
                }
            continue
        all_aids = sorted(set(a_off.keys()) | set(a_on.keys()))
        for aid in all_aids:
            decisions_compared += 1
            v_off = a_off.get(aid)
            v_on = a_on.get(aid)
            if v_off != v_on:
                action_mismatches += 1
                if first_action_mismatch is None:
                    first_action_mismatch = {
                        "decision_step": step_idx,
                        "agent_id": aid,
                        "off_action": v_off,
                        "on_action": v_on,
                        "reason": "action_value_mismatch",
                    }
    action_exact_match = bool(step_count_match and action_mismatches == 0)

    # 2. Exact collision parity (total, av_av, av_cyclist, full pair counts)
    m_off = off_trace.legacy_metrics
    m_on = on_trace.legacy_metrics
    pc_off = dict(m_off.get("collision_pair_counts") or {})
    pc_on = dict(m_on.get("collision_pair_counts") or {})
    off_col_total = int(m_off.get("total_collisions", 0))
    on_col_total = int(m_on.get("total_collisions", 0))
    off_col_av_av = int(pc_off.get("av_av", 0))
    on_col_av_av = int(pc_on.get("av_av", 0))
    off_col_av_cyc = int(pc_off.get("av_cyclist", m_off.get("cyclist_collisions", 0)))
    on_col_av_cyc = int(pc_on.get("av_cyclist", m_on.get("cyclist_collisions", 0)))
    off_cyc_col = int(m_off.get("cyclist_collisions", 0))
    on_cyc_col = int(m_on.get("cyclist_collisions", 0))
    collisions_exact_match = (
        off_col_total == on_col_total
        and off_col_av_av == on_col_av_av
        and off_col_av_cyc == on_col_av_cyc
        and off_cyc_col == on_cyc_col
        and pc_off == pc_on
    )

    # 3. Exact throughput / arrival rate parity
    off_av_pass = float(m_off.get("av_passing_rate", 0.0))
    on_av_pass = float(m_on.get("av_passing_rate", 0.0))
    off_cyc_pass = float(m_off.get("cyclist_passing_rate", 0.0))
    on_cyc_pass = float(m_on.get("cyclist_passing_rate", 0.0))
    av_pass_diff = abs(off_av_pass - on_av_pass)
    cyc_pass_diff = abs(off_cyc_pass - on_cyc_pass)
    off_av_arr = int(m_off.get("av_arrived_safely", 0))
    on_av_arr = int(m_on.get("av_arrived_safely", 0))
    off_cyc_arr = int(m_off.get("cyclist_arrived_safely", 0))
    on_cyc_arr = int(m_on.get("cyclist_arrived_safely", 0))
    off_av_spwn = int(m_off.get("av_spawned", 0))
    on_av_spwn = int(m_on.get("av_spawned", 0))
    off_cyc_spwn = int(m_off.get("cyclist_spawned", 0))
    on_cyc_spwn = int(m_on.get("cyclist_spawned", 0))
    throughput_exact_match = (
        av_pass_diff <= float_tol
        and cyc_pass_diff <= float_tol
        and off_av_arr == on_av_arr
        and off_cyc_arr == on_cyc_arr
        and off_av_spwn == on_av_spwn
        and off_cyc_spwn == on_cyc_spwn
    )

    # 4. Exact original returns & per-step rewards parity
    max_abs_step_reward_diff = 0.0
    step_reward_key_mismatch = len(off_trace.step_rewards) != len(on_trace.step_rewards)
    for step_idx in range(min(len(off_trace.step_rewards), len(on_trace.step_rewards))):
        r_off = off_trace.step_rewards[step_idx]
        r_on = on_trace.step_rewards[step_idx]
        if set(r_off.keys()) != set(r_on.keys()):
            step_reward_key_mismatch = True
        for aid in set(r_off.keys()) & set(r_on.keys()):
            diff = abs(float(r_off[aid]) - float(r_on[aid]))
            if diff > max_abs_step_reward_diff:
                max_abs_step_reward_diff = diff

    ret_keys_match = set(off_trace.episode_returns.keys()) == set(on_trace.episode_returns.keys())
    max_abs_return_diff = 0.0
    for aid in set(off_trace.episode_returns.keys()) & set(on_trace.episode_returns.keys()):
        diff = abs(float(off_trace.episode_returns[aid]) - float(on_trace.episode_returns[aid]))
        if diff > max_abs_return_diff:
            max_abs_return_diff = diff
    abs_mean_return_diff = abs(float(off_trace.mean_av_return) - float(on_trace.mean_av_return))
    returns_exact_match = (
        ret_keys_match
        and (not step_reward_key_mismatch)
        and max_abs_step_reward_diff <= float_tol
        and max_abs_return_diff <= float_tol
        and abs_mean_return_diff <= float_tol
    )

    all_exact_match = bool(
        action_exact_match
        and collisions_exact_match
        and throughput_exact_match
        and returns_exact_match
    )

    return {
        "seed": off_trace.seed,
        "episode_id": off_trace.episode_id,
        "all_exact_match": all_exact_match,
        "actions": {
            "exact_match": action_exact_match,
            "step_count_match": step_count_match,
            "off_rl_steps": off_trace.rl_steps,
            "on_rl_steps": on_trace.rl_steps,
            "decisions_compared": decisions_compared,
            "mismatch_count": action_mismatches,
            "first_mismatch": first_action_mismatch,
        },
        "collisions": {
            "exact_match": collisions_exact_match,
            "off_total": off_col_total,
            "on_total": on_col_total,
            "off_av_av": off_col_av_av,
            "on_av_av": on_col_av_av,
            "off_av_cyclist": off_col_av_cyc,
            "on_av_cyclist": on_col_av_cyc,
            "off_cyclist_collisions": off_cyc_col,
            "on_cyclist_collisions": on_cyc_col,
            "off_pair_counts": pc_off,
            "on_pair_counts": pc_on,
        },
        "throughput": {
            "exact_match": throughput_exact_match,
            "off_av_passing_rate": off_av_pass,
            "on_av_passing_rate": on_av_pass,
            "av_passing_rate_abs_diff": av_pass_diff,
            "off_cyclist_passing_rate": off_cyc_pass,
            "on_cyclist_passing_rate": on_cyc_pass,
            "cyclist_passing_rate_abs_diff": cyc_pass_diff,
            "off_av_arrived_safely": off_av_arr,
            "on_av_arrived_safely": on_av_arr,
            "off_cyclist_arrived_safely": off_cyc_arr,
            "on_cyclist_arrived_safely": on_cyc_arr,
        },
        "returns": {
            "exact_match": returns_exact_match,
            "off_mean_av_return": float(off_trace.mean_av_return),
            "on_mean_av_return": float(on_trace.mean_av_return),
            "mean_return_abs_diff": abs_mean_return_diff,
            "max_abs_return_diff": max_abs_return_diff,
            "max_abs_step_reward_diff": max_abs_step_reward_diff,
            "float_tol": float_tol,
        },
    }


def aggregate_parity_reports(per_seed_reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed OFF-vs-ON parity reports into an overall verdict."""
    action_ok = all(bool(r["actions"]["exact_match"]) for r in per_seed_reports)
    col_ok = all(bool(r["collisions"]["exact_match"]) for r in per_seed_reports)
    thr_ok = all(bool(r["throughput"]["exact_match"]) for r in per_seed_reports)
    ret_ok = all(bool(r["returns"]["exact_match"]) for r in per_seed_reports)
    all_ok = bool(per_seed_reports) and action_ok and col_ok and thr_ok and ret_ok
    return {
        "verified": all_ok,
        "seeds_verified": len(per_seed_reports),
        "seeds": [int(r["seed"]) for r in per_seed_reports],
        "summary": {
            "all_exact_match": all_ok,
            "action_exact_match": action_ok,
            "collisions_exact_match": col_ok,
            "throughput_exact_match": thr_ok,
            "returns_exact_match": ret_ok,
            "total_action_decisions_compared": sum(
                int(r["actions"]["decisions_compared"]) for r in per_seed_reports
            ),
            "total_action_mismatches": sum(
                int(r["actions"]["mismatch_count"]) for r in per_seed_reports
            ),
            "max_abs_step_reward_diff": max(
                (float(r["returns"]["max_abs_step_reward_diff"]) for r in per_seed_reports),
                default=0.0,
            ),
            "max_abs_return_diff": max(
                (float(r["returns"]["max_abs_return_diff"]) for r in per_seed_reports),
                default=0.0,
            ),
            "max_abs_throughput_diff": max(
                (
                    max(
                        float(r["throughput"]["av_passing_rate_abs_diff"]),
                        float(r["throughput"]["cyclist_passing_rate_abs_diff"]),
                    )
                    for r in per_seed_reports
                ),
                default=0.0,
            ),
        },
        "per_seed": list(per_seed_reports),
    }


# ---------------------------------------------------------------------------
# Rollout execution (OFF and ON)
# ---------------------------------------------------------------------------


def run_single_episode_rollout(
    env: Any,
    policy: Any,
    *,
    seed: int,
    run_id: str,
    env_id: str,
    episode_id: str,
    drain_cyclists: bool = True,
    observer: Phase1SideChannelObserver | None = None,
) -> tuple[
    EpisodeRolloutTrace,
    EpisodeEventReport | None,
    list[ExposureObservation],
    SnapshotIntegrityTracker | None,
]:
    """Execute one episode with optional read-only side-channel attached."""
    t_start = time.perf_counter()
    if observer is not None:
        observer.begin_episode(
            run_id=run_id,
            env_id=env_id,
            episode_id=episode_id,
            possible_agents=env.possible_agents,
            control_mode=getattr(env, "control_mode", "rl"),
            sim_step_length=float(getattr(env, "sim_step_length", 0.1)),
            enforce_red_light_stop=bool(getattr(env, "enforce_red_light_stop", True)),
            smooth_red_light=bool(getattr(env, "smooth_red_light", False)),
            yield_decel=float(getattr(env, "yield_decel", -3.5)),
        )

    policy.reset(seed=int(seed))
    obs, infos = env.reset(seed=int(seed))
    if observer is not None:
        observer.sync_expected_cyclists(env)

    ep_returns: dict[str, float] = {str(a): 0.0 for a in env.possible_agents}
    step_actions: list[dict[str, int]] = []
    step_rewards: list[dict[str, float]] = []
    rl_steps = 0
    ep_metrics_main: dict[str, Any] | None = None

    while env.agents:
        d_step = rl_steps
        if observer is not None:
            observer.record_decision_exposure(
                decision_step=d_step,
                env=env,
                infos=infos,
            )

        actions = policy.select_actions(obs, infos)
        step_actions.append({str(aid): int(act) for aid, act in sorted(actions.items())})

        if observer is not None:
            observer.begin_decision_step(d_step, list(env.agents))
        obs, rewards, terminations, truncations, infos = env.step(actions)
        if observer is not None:
            observer.end_decision_step()

        rl_steps += 1
        step_rewards.append({str(aid): float(r) for aid, r in sorted(rewards.items())})
        for aid, r in rewards.items():
            ep_returns[str(aid)] = ep_returns.get(str(aid), 0.0) + float(r)
        for agent_info in infos.values():
            if "episode_metrics" in agent_info:
                ep_metrics_main = dict(agent_info["episode_metrics"])
                break
        if all(terminations.get(a, False) or truncations.get(a, False) for a in rewards):
            break

    if ep_metrics_main is None:
        ep_metrics_main = env.get_episode_metrics().to_dict()

    av_timeout = bool(ep_metrics_main.get("av_timeout", False))
    main_gridlock = bool(ep_metrics_main.get("gridlock", False))
    speed_cmd_failures = int(getattr(env, "_speed_cmd_failures", 0))

    if drain_cyclists:
        if observer is not None:
            observer.enter_drain_phase()
        ep_metrics_final = env.drain_remaining_cyclists().to_dict()
    else:
        ep_metrics_final = dict(ep_metrics_main)

    cyclist_drain_censored = bool(ep_metrics_final.get("cyclist_drain_censored", False))
    drain_gridlock = bool(ep_metrics_final.get("gridlock", False)) and (not main_gridlock)

    mean_av_ret = (
        sum(ep_returns.values()) / float(len(ep_returns)) if ep_returns else 0.0
    )
    trace = EpisodeRolloutTrace(
        seed=int(seed),
        episode_id=episode_id,
        rl_steps=rl_steps,
        step_actions=step_actions,
        step_rewards=step_rewards,
        episode_returns=ep_returns,
        mean_av_return=mean_av_ret,
        legacy_metrics=ep_metrics_final,
        wall_time_s=time.perf_counter() - t_start,
    )

    if observer is None:
        return trace, None, [], None

    ev_report, exp_obs, integrity = observer.finalize_episode(
        av_timeout=av_timeout,
        main_gridlock=main_gridlock,
        drain_enabled=bool(drain_cyclists),
        cyclist_drain_censored=cyclist_drain_censored,
        drain_gridlock=drain_gridlock,
        speed_cmd_failures=speed_cmd_failures,
    )
    return trace, ev_report, exp_obs, integrity


# ---------------------------------------------------------------------------
# Policy / environment construction helpers
# ---------------------------------------------------------------------------


def _resolve_repo_path(raw: str | Path | None, repo_root: Path = REPO_ROOT) -> Path | None:
    if raw is None:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (repo_root / p).resolve()


def _build_policy(
    env: Any,
    *,
    policy_name: str,
    seed: int,
    checkpoint_path: Path | None = None,
    stochastic: bool = False,
    shield_motor_vehicle_gating: bool | None = None,
    use_shield_override: bool | None = None,
) -> Any:
    if policy_name == "random":
        from marl_decision.baselines.random_policy import RandomPolicy

        pol: Any = RandomPolicy(num_actions=env.num_actions, seed=seed)
    elif policy_name == "idm":
        from marl_decision.baselines.idm_policy import IDMPolicy

        pol = IDMPolicy(env=env, num_actions=env.num_actions, seed=seed)
    elif policy_name == "occluded_idm":
        from marl_decision.baselines.occluded_idm_policy import OccludedIDMPolicy

        pol = OccludedIDMPolicy(env=env, num_actions=env.num_actions, seed=seed)
    elif policy_name == "checkpoint":
        if checkpoint_path is None or not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found for --policy checkpoint: {checkpoint_path}"
            )
        import torch
        from marl_decision.algos.ppo import CheckpointPolicy

        torch.set_num_threads(1)
        pol = CheckpointPolicy.from_path(
            checkpoint_path,
            stochastic=stochastic,
            device="cpu",
            shield_motor_vehicle_gating=shield_motor_vehicle_gating,
            use_shield=use_shield_override,
        )
    else:
        raise ValueError(
            f"Unsupported policy {policy_name!r}; expected 'checkpoint', 'idm', 'occluded_idm', or 'random'."
        )
    pol.configure_env(env)
    return pol


# ---------------------------------------------------------------------------
# End-to-end audit orchestrator (works with real SUMO or injected factories)
# ---------------------------------------------------------------------------


def run_phase1_audit(
    *,
    env_config: Mapping[str, Any],
    seeds: Sequence[int],
    policy_name: str = "checkpoint",
    checkpoint_path: str | Path | None = None,
    env_config_path: str | Path | None = None,
    backend: str | None = None,
    max_steps: int | None = None,
    drain_cyclists: bool = True,
    stochastic: bool = False,
    shield_motor_vehicle_gating: bool | None = None,
    use_shield_override: bool | None = None,
    verify_parity: bool = False,
    include_event_windows: bool = False,
    run_id: str | None = None,
    env_id: str = "env_0",
    conflict_tls_filter: str = "g/G",
    exposure_distance_m: float = DEFAULT_EXPOSURE_DISTANCE_M,
    near_junction_distance_m: float = DEFAULT_NEAR_JUNCTION_DISTANCE_M,
    pet_config: PETMatchingConfig | None = None,
    ttc_config: TTCConfig | None = None,
    smoothness_config: SmoothnessConfig | None = None,
    repo_root: Path = REPO_ROOT,
    # Optional dependency injection hooks for fast headless unit tests:
    topology: NetTopology | None = None,
    extraction: ConflictExtractionResult | None = None,
    env_factory: Callable[[dict[str, Any]], Any] | None = None,
    policy_factory: Callable[[Any, int], Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the Phase 1 read-only side-channel audit (and optional OFF-vs-ON parity check)."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer seed.")

    cfg = copy.deepcopy(dict(env_config))
    sim_cfg = cfg.setdefault("sim", {})
    if backend is not None:
        sim_cfg["backend"] = str(backend)
    if max_steps is not None:
        cfg.setdefault("scenario", {})["max_steps"] = int(max_steps)

    eff_backend = str(sim_cfg.get("backend", "traci"))
    scenario_name = str(cfg.get("scenario", {}).get("name", "unknown"))
    eff_run_id = run_id or f"phase1_audit_{policy_name}_{scenario_name}"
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

    if conflict_tls_filter == "g/G":
        tls_buckets_for_extract: tuple[str, ...] | None = ("g/G",)
    elif conflict_tls_filter == "all":
        tls_buckets_for_extract = None
    else:
        raise ValueError(
            f"Unsupported conflict_tls_filter {conflict_tls_filter!r}; expected 'g/G' or 'all'."
        )

    # 1. Static conflict extraction (topology + candidate routes)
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

    control_mode = policy_name if policy_name in ("idm", "occluded_idm") else "rl"

    def _make_env() -> Any:
        if env_factory is not None:
            return env_factory(copy.deepcopy(cfg))
        from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv

        return AVCyclistParallelEnv(
            copy.deepcopy(cfg),
            backend=sim_cfg.get("backend"),
            control_mode=control_mode,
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
            shield_motor_vehicle_gating=shield_motor_vehicle_gating,
            use_shield_override=use_shield_override,
        )

    # 2. Optional Pass A: Side-channel OFF baseline pass (strictly unwrapped env)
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

    # 3. Pass B (main audit pass): Side-channel ON (strictly read-only proxy attached)
    cyc_vclass = str(cfg.get("observation", {}).get("cyclist_vclass", "bicycle"))
    observer = Phase1SideChannelObserver(
        topology=topology,
        extraction=extraction,
        cyclist_vclass=cyc_vclass,
        exposure_distance_m=exposure_distance_m,
        near_junction_distance_m=near_junction_distance_m,
        exposure_tls_buckets=tls_buckets_for_extract,
        pet_config=eff_pet_cfg,
        ttc_config=eff_ttc_cfg,
        smoothness_config=eff_smooth_cfg,
    )

    on_traces: list[EpisodeRolloutTrace] = []
    episode_reports: list[EpisodeEventReport] = []
    all_exposure_obs: list[ExposureObservation] = []
    per_episode_exposure: dict[str, dict[str, Any]] = {}
    per_episode_integrity: dict[str, dict[str, Any]] = {}
    per_episode_non_directed_pet: dict[str, dict[str, Any]] = {}
    per_episode_tls_crossings: dict[str, dict[str, Any]] = {}
    per_episode_actuator_compliance: dict[str, dict[str, Any]] = {}
    total_integrity = SnapshotIntegrityTracker()
    per_seed_parity: list[dict[str, Any]] = []

    env_on = _make_env()
    observer.attach(env_on)
    try:
        pol_on = _make_policy(env_on, seed_list[0])
        for idx, ep_seed in enumerate(seed_list):
            ep_id = f"ep_{idx + 1}_seed_{ep_seed}"
            if verbose:
                tag = "[parity ON ]" if verify_parity else "[audit  ON ]"
                print(f"{tag} seed={ep_seed} ({idx + 1}/{len(seed_list)}) ...")
            trace_on, ev_rep, exp_obs, ep_int = run_single_episode_rollout(
                env_on,
                pol_on,
                seed=ep_seed,
                run_id=eff_run_id,
                env_id=env_id,
                episode_id=ep_id,
                drain_cyclists=drain_cyclists,
                observer=observer,
            )
            assert ev_rep is not None and ep_int is not None
            on_traces.append(trace_on)
            episode_reports.append(ev_rep)
            all_exposure_obs.extend(exp_obs)
            per_episode_exposure[ep_id] = summarize_exposure_and_missed_selection(
                exp_obs,
                distance_window_m=exposure_distance_m,
                tls_buckets=tls_buckets_for_extract,
            ).to_dict()
            per_episode_integrity[ep_id] = ep_int.to_dict()
            per_episode_non_directed_pet[ep_id] = observer.last_non_directed_spatial_pet
            per_episode_tls_crossings[ep_id] = observer.last_tls_stop_line_crossings
            per_episode_actuator_compliance[ep_id] = observer.last_actuator_compliance
            total_integrity.merge_from(ep_int)

            if verify_parity:
                parity_rec = compare_parity_traces(off_traces_by_seed[ep_seed], trace_on)
                per_seed_parity.append(parity_rec)
                if verbose:
                    status = "PASS" if parity_rec["all_exact_match"] else "FAIL"
                    print(
                        f"  -> parity seed={ep_seed}: {status} "
                        f"(actions={parity_rec['actions']['decisions_compared']}, "
                        f"mismatches={parity_rec['actions']['mismatch_count']}, "
                        f"max_step_rew_diff={parity_rec['returns']['max_abs_step_reward_diff']:.2e})"
                    )
    finally:
        observer.detach()
        env_on.close()

    # 4. Aggregate exposure, event metrics, diagnostics, and parity reports
    exposure_summary = summarize_exposure_and_missed_selection(
        all_exposure_obs,
        distance_window_m=exposure_distance_m,
        tls_buckets=tls_buckets_for_extract,
    ).to_dict()
    events_report = aggregate_episode_reports(
        episode_reports,
        include_event_windows=include_event_windows,
    )
    non_directed_pet_overall = _aggregate_non_directed_spatial_pet(
        list(per_episode_non_directed_pet.values()),
        risk_threshold_s=eff_pet_cfg.risk_threshold_s,
    )
    tls_crossings_overall = _aggregate_tls_crossing_summaries(
        list(per_episode_tls_crossings.values())
    )
    actuator_compliance_overall = _aggregate_actuator_compliance_summaries(
        list(per_episode_actuator_compliance.values()),
        kinematic_tol_mps=observer.kinematic_tol_mps,
        tracking_tol_mps=observer.tracking_tol_mps,
        default_max_decel_mps2=observer.default_max_decel_mps2,
        default_max_accel_mps2=observer.default_max_accel_mps2,
    )
    parity_report = aggregate_parity_reports(per_seed_parity) if verify_parity else None

    git_info = get_git_provenance(repo_root)
    act_cfg = cfg.get("action", {})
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
        "policy": policy_name,
        "stochastic": bool(stochastic),
        "shield_motor_vehicle_gating": shield_motor_vehicle_gating,
        "use_shield_override": use_shield_override,
        "backend": eff_backend,
        "seeds": seed_list,
        "max_steps": int(cfg.get("scenario", {}).get("max_steps", 600)),
        "drain_cyclists": bool(drain_cyclists),
        "occ_stationary_ttc_speed_mps": float(
            act_cfg.get("occ_stationary_ttc_speed_mps", 2.5)
        ),
        "occ_stationary_ttc_speed_mps_explicit": "occ_stationary_ttc_speed_mps" in act_cfg,
        "conflict_tls_filter": conflict_tls_filter,
        "exposure_distance_m": float(exposure_distance_m),
        "near_junction_distance_m": float(near_junction_distance_m),
        "pet_matching_config": {
            "max_interaction_gap_s": eff_pet_cfg.max_interaction_gap_s,
            "risk_threshold_s": eff_pet_cfg.risk_threshold_s,
        },
        "ttc_config": {
            "prediction_horizon_s": eff_ttc_cfg.prediction_horizon_s,
            "margin_m": eff_ttc_cfg.margin_m,
            "direction_filter": eff_ttc_cfg.direction_filter,
            "min_active_speed_mps": eff_ttc_cfg.min_active_speed_mps,
            "rear_align_cos_threshold": eff_ttc_cfg.rear_align_cos_threshold,
            "lt_2s_threshold_s": eff_ttc_cfg.lt_2s_threshold_s,
            "lt_3s_threshold_s": eff_ttc_cfg.lt_3s_threshold_s,
            "require_closing": eff_ttc_cfg.require_closing,
        },
        "smoothness_config": {
            "harsh_brake_threshold_mps2": eff_smooth_cfg.harsh_brake_threshold_mps2,
            "stop_speed_threshold_mps": eff_smooth_cfg.stop_speed_threshold_mps,
            "restart_speed_threshold_mps": eff_smooth_cfg.restart_speed_threshold_mps,
            "max_step_gap_s": eff_smooth_cfg.max_step_gap_s,
        },
        "resolved_env_config": cfg,
    }

    payload: dict[str, Any] = {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "conflicts_schema_version": CONFLICTS_SCHEMA_VERSION,
        "events_schema_version": EVENTS_SCHEMA_VERSION,
        "run_id": eff_run_id,
        "env_id": env_id,
        "metadata": metadata,
        "static_conflicts": {
            "extraction": extraction.to_dict(),
            "zone_specs": [z.to_dict() for z in observer.zones.values()],
        },
        "snapshot_integrity": {
            "overall": total_integrity.to_dict(),
            "per_episode": per_episode_integrity,
        },
        "exposure_summary": {
            "overall": exposure_summary,
            "per_episode": per_episode_exposure,
        },
        "events_report": events_report,
        "non_directed_spatial_pet": {
            "overall": non_directed_pet_overall,
            "per_episode": per_episode_non_directed_pet,
        },
        "tls_stop_line_crossings": {
            "overall": tls_crossings_overall,
            "per_episode": per_episode_tls_crossings,
        },
        "actuator_compliance_summary": {
            "overall": actuator_compliance_overall,
            "per_episode": per_episode_actuator_compliance,
        },
        "legacy_eval_summary": {
            "per_episode": [t.to_summary_dict() for t in on_traces],
        },
        "parity_verification": parity_report,
    }
    return _json_sanitize(payload)


def write_audit_json(payload: Mapping[str, Any], output_path: str | Path) -> Path:
    """Write strict RFC-8259 JSON report (``allow_nan=False``) creating parent dirs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean = _json_sanitize(payload)
    text = json.dumps(clean, indent=2, allow_nan=False)
    out.write_text(text + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 1 read-only side-channel audit runner (conflicts.py + events.py) "
            "with built-in OFF-vs-ON parity verification."
        )
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default=DEFAULT_ENV_CONFIG,
        help="Path to environment YAML configuration (default: configs/env/south_9a.yaml).",
    )
    parser.add_argument(
        "--policy",
        type=str,
        choices=("checkpoint", "idm", "occluded_idm", "random"),
        default="checkpoint",
        help="Policy to evaluate (default: checkpoint).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help=(
            "Path to trained .pt checkpoint when --policy checkpoint "
            "(default: outputs/runs/south_av_cyc10_smooth9/ours_s0/best_model.pt)."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit list of episode seeds (default: 2000 2001 2034).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base seed when using --episodes instead of explicit --seeds.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Episode count when using --seed instead of explicit --seeds.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=("traci", "libsumo"),
        default=None,
        help="Override SUMO backend ('traci' or 'libsumo').",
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
        help="Advance SUMO after AV completion to drain remaining cyclists (default: True).",
    )
    parser.add_argument(
        "--verify-parity",
        action="store_true",
        help="Run identical seeds with side-channel OFF vs ON and assert exact parity.",
    )
    parser.add_argument(
        "--include-event-windows",
        action="store_true",
        help="Include full non-failure event windows in JSON output (default: stats + failures only).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional run_id for multi-env lineage keys.",
    )
    parser.add_argument(
        "--env-id",
        type=str,
        default="env_0",
        help="env_id for multi-env lineage keys (default: env_0).",
    )
    parser.add_argument(
        "--conflict-tls-filter",
        type=str,
        choices=("g/G", "all"),
        default="g/G",
        help="Static conflict extraction TLS filter: 'g/G' (§1 concurrent-green) or 'all' (default: g/G).",
    )
    parser.add_argument(
        "--exposure-distance-m",
        type=float,
        default=DEFAULT_EXPOSURE_DISTANCE_M,
        help="Along-route exposure distance window in meters (default: 35.0).",
    )
    parser.add_argument(
        "--near-junction-distance-m",
        type=float,
        default=DEFAULT_NEAR_JUNCTION_DISTANCE_M,
        help="Along-route near-junction smoothness threshold in meters (default: 15.0).",
    )
    parser.add_argument(
        "--pet-risk-threshold-s",
        type=float,
        default=DEFAULT_PET_RISK_THRESHOLD_S,
        help="Short non-overlap PET risk threshold in seconds (default: 1.5).",
    )
    parser.add_argument(
        "--pet-max-interaction-gap-s",
        type=float,
        default=DEFAULT_MAX_INTERACTION_GAP_S,
        help="Maximum valid PET interaction gap in seconds before expired_gap (default: 15.0).",
    )
    parser.add_argument(
        "--ttc-horizon-s",
        type=float,
        default=3.0,
        help="TTC prediction horizon in seconds (>= 3.0, default: 3.0).",
    )
    parser.add_argument(
        "--ttc-margin-m",
        type=float,
        default=0.0,
        help="TTC OBB inflation margin in meters (default: 0.0).",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample stochastically from checkpoint policy (not recommended for parity).",
    )
    parser.add_argument(
        "--shield-motor-gating",
        type=str,
        choices=("auto", "true", "false"),
        default="auto",
        help="Optional override for PreSamplingShield motor-vehicle gating.",
    )
    parser.add_argument(
        "--no-shield",
        dest="use_shield_override",
        action="store_false",
        default=None,
        help="Disable PreSamplingShield when evaluating a checkpoint policy.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress/summary stdout output.",
    )
    return parser.parse_args(argv)


def _resolve_seeds(args: argparse.Namespace) -> list[int]:
    if args.seeds is not None:
        return [int(s) for s in args.seeds]
    if args.seed is not None or args.episodes is not None:
        base = int(args.seed) if args.seed is not None else 2000
        count = int(args.episodes) if args.episodes is not None else 3
        if count <= 0:
            raise ValueError(f"--episodes must be positive, got {count}")
        return [base + i for i in range(count)]
    return list(DEFAULT_SEEDS)


def _print_compact_summary(payload: Mapping[str, Any], out_path: Path) -> None:
    snap_ok = payload["snapshot_integrity"]["overall"]["cyclist_snapshots_all_real_non_placeholder"]
    cyc_int = payload["snapshot_integrity"]["overall"]["by_role"].get("cyclist", {})
    exp_ai = payload["exposure_summary"]["overall"]["approaching_or_inside"]["overall"]
    ext = payload["events_report"]["external_selection_summary"]
    pet_main = ext["pet_summary"]
    ttc_cyc = ext["ttc_av_cyclist_main"]
    ttc_all = ext["ttc_main"]
    smooth_g = ext["smoothness_main"]["global"]["pooled"]
    smooth_pot35 = ext["smoothness_main"].get("potential_interaction_35m", {}).get("pooled", {})
    smooth_int = ext["smoothness_main"].get("interaction", {}).get("pooled", {})
    nd_pet = payload.get("non_directed_spatial_pet", {}).get("overall", {})
    tls_main = payload.get("tls_stop_line_crossings", {}).get("overall", {}).get("main", {})
    act_main = payload.get("actuator_compliance_summary", {}).get("overall", {}).get("main", {})
    print("\n=== Phase 1 Side-Channel Audit Summary ===")
    print(f"  run_id / env_id           : {payload['run_id']} / {payload['env_id']}")
    print(f"  seeds                     : {payload['metadata']['seeds']}")
    print(f"  static conflicts          : {len(payload['static_conflicts']['extraction']['conflicts'])}")
    print(
        f"  cyclist snapshots real    : {snap_ok} "
        f"(valid={cyc_int.get('valid_samples', 0)}/{cyc_int.get('total_samples', 0)}, "
        f"placeholder={cyc_int.get('placeholder_suspected_samples', 0)})"
    )
    print(
        f"  g/G exposure (app|inside) : instances={exp_ai['qualifying_instances']}, "
        f"missed={exp_ai['missed_instances']} (rate={exp_ai['instance_missed_rate']}), "
        f"decisions={exp_ai['qualifying_decisions']}"
    )
    print(
        f"  PET directed (main)       : valid={pet_main['valid_encounter_count']}, "
        f"non_ov={pet_main['non_overlap_count']}, ov={pet_main['overlap_count']}, "
        f"combined_risk_rate={pet_main['combined_risk_rate']}, "
        f"expired_gap={pet_main['expired_gap_count']}"
    )
    print(
        f"  PET non-directed spatial  : total={nd_pet.get('total_events', 0)}, "
        f"valid={nd_pet.get('non_overlap_count', 0)}, ov={nd_pet.get('overlap_count', 0)}, "
        f"expired_gap={nd_pet.get('expired_gap_count', 0)}"
    )
    print(
        f"  TTC av_cyclist (main)     : pairs={ttc_cyc['evaluated_pair_instances']} "
        f"(<2s={ttc_cyc['pair_instance_ttc_lt_2s_rate']}, <3s={ttc_cyc['pair_instance_ttc_lt_3s_rate']}) | "
        f"substeps={ttc_cyc['evaluated_substeps']} "
        f"(<2s={ttc_cyc['substep_ttc_lt_2s_rate']}, <3s={ttc_cyc['substep_ttc_lt_3s_rate']})"
    )
    print(
        f"  TTC all (main)            : pairs={ttc_all['evaluated_pair_instances']}, "
        f"substeps={ttc_all['evaluated_substeps']}, min_ttc={ttc_all['min_ttc_s']}"
    )
    print(
        f"  Jerk global pooled (m/s^3): n={smooth_g['sample_count']}, "
        f"mean={smooth_g['abs_jerk_mean']}, p95={smooth_g['abs_jerk_p95']}, p99={smooth_g['abs_jerk_p99']}"
    )
    print(
        f"  Jerk pot35m / actual int  : pot35m(n={smooth_pot35.get('sample_count', 0)}, "
        f"p99={smooth_pot35.get('abs_jerk_p99')}) | "
        f"interaction(n={smooth_int.get('sample_count', 0)}, p99={smooth_int.get('abs_jerk_p99')})"
    )
    print(
        f"  TLS stop-lines (main)     : red={tls_main.get('red_light_crossings', 0)}/"
        f"{tls_main.get('opportunities', 0)} "
        f"(signals={tls_main.get('by_signal_char', {})}, "
        f"transitions={tls_main.get('by_transition_kind', {})})"
    )
    print(
        f"  Actuator (main)           : infeasible={act_main.get('infeasible_commands', 0)}/"
        f"{act_main.get('evaluated_commands', 0)} "
        f"(max_decel_exc={act_main.get('max_decel_excess_mps', 0.0):.4f}), "
        f"v_act>v_cmd={act_main.get('actual_speed_exceeds_command_count', 0)}/"
        f"{act_main.get('actual_speed_tracked_commands', 0)}, "
        f"send_fail={act_main.get('send_failures', 0)}/{act_main.get('send_attempts', 0)}"
    )
    parity = payload.get("parity_verification")
    if parity is not None:
        ps = parity["summary"]
        print(
            f"  OFF-vs-ON parity          : verified={parity['verified']} "
            f"(actions={ps['action_exact_match']}, collisions={ps['collisions_exact_match']}, "
            f"throughput={ps['throughput_exact_match']}, returns={ps['returns_exact_match']}, "
            f"decisions={ps['total_action_decisions_compared']}, "
            f"mismatches={ps['total_action_mismatches']})"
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
    sh_motor_override: bool | None = None
    if args.shield_motor_gating == "true":
        sh_motor_override = True
    elif args.shield_motor_gating == "false":
        sh_motor_override = False

    payload = run_phase1_audit(
        env_config=env_cfg,
        seeds=seeds,
        policy_name=args.policy,
        checkpoint_path=args.checkpoint if args.policy == "checkpoint" else None,
        env_config_path=cfg_path,
        backend=args.backend,
        max_steps=args.max_steps,
        drain_cyclists=bool(args.drain_cyclists),
        stochastic=bool(args.stochastic),
        shield_motor_vehicle_gating=sh_motor_override,
        use_shield_override=args.use_shield_override,
        verify_parity=bool(args.verify_parity),
        include_event_windows=bool(args.include_event_windows),
        run_id=args.run_id,
        env_id=args.env_id,
        conflict_tls_filter=args.conflict_tls_filter,
        exposure_distance_m=float(args.exposure_distance_m),
        near_junction_distance_m=float(args.near_junction_distance_m),
        pet_config=PETMatchingConfig(
            max_interaction_gap_s=float(args.pet_max_interaction_gap_s),
            risk_threshold_s=float(args.pet_risk_threshold_s),
        ),
        ttc_config=TTCConfig(
            prediction_horizon_s=float(args.ttc_horizon_s),
            margin_m=float(args.ttc_margin_m),
        ),
        verbose=not bool(args.quiet),
    )

    out_path = _resolve_repo_path(args.output, REPO_ROOT)
    assert out_path is not None
    write_audit_json(payload, out_path)
    if not args.quiet:
        _print_compact_summary(payload, out_path)

    parity = payload.get("parity_verification")
    if args.verify_parity and (parity is None or not bool(parity.get("verified", False))):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
