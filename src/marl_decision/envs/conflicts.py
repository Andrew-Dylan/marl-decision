"""Static SUMO conflict extraction, real along-route progress, and exposure diagnostics.

Phase 1 side-channel module (pure Python + stdlib only; no TraCI, sumolib, NumPy,
or cross-imports with ``events.py``). Keeps all map/route identifiers strictly
external so no scenario-specific IDs or route indices are hardcoded here.

Separates three measurement layers explicitly:
1. **Route intersection** (``route_contains_connection``): whether both candidate
   routes traverse conflicting directed connections of a junction.
2. **Candidate exposure** (``qualifies_approaching`` / ``qualifies_approaching_or_inside``):
   both sides approaching (or inside), within a configurable along-route window
   (default ``35.0`` m), under the target junction's live TLS phase classification.
3. **Physical body occupancy** (``body_occupancy``): whether the vehicle's actual
   2D oriented bounding box intersects the conflict zone polygon, tracked
   independently from ``route_progress`` so head-past-exit / tail-still-inside
   overhangs and missing geometry remain explicit.

Separates SUMO junction ``request`` indices (LSB-0 bit positions in ``<request>``
``foes`` / ``response`` bitstrings and positions in ``intLanes``) from TLS
``linkIndex`` values (0-based positions from the left in ``<tlLogic><phase state>``).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


SCHEMA_VERSION = "solid_next_conflicts_v1"
DEFAULT_EXPOSURE_DISTANCE_M = 35.0
DEFAULT_LANE_WIDTH_M = 3.2
ROUTE_PROGRESS_VALUES = ("approaching", "inside", "passed", "unknown")
BODY_OCCUPANCY_VALUES = ("not_occupied", "occupied", "unknown")
TLS_BUCKET_VALUES = ("g/G", "g/y", "other", "unknown")
CONFLICT_KINDS = ("crossing", "merging")
VALID_SUMO_TLS_CHARS = frozenset({"G", "g", "y", "Y", "r", "R", "s", "o", "O", "u"})
_EPS = 1e-9

Point2D = tuple[float, float]


@dataclass(frozen=True)
class ConflictDiagnostic:
    """Validation issue surfaced during net parsing, chain tracing, or foes/TLS checks."""

    code: str
    severity: str  # "error" | "warning" | "info"
    message: str
    junction_id: str | None = None
    tl_id: str | None = None
    phase_index: int | None = None
    request_indices: tuple[int, ...] = ()
    tls_link_indices: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "junction_id": self.junction_id,
            "tl_id": self.tl_id,
            "phase_index": self.phase_index,
            "request_indices": list(self.request_indices),
            "tls_link_indices": list(self.tls_link_indices),
        }


@dataclass(frozen=True)
class LaneSpec:
    """Parsed SUMO ``<lane>`` metadata."""

    lane_id: str
    edge_id: str
    index: int
    length: float
    width: float
    width_explicit: bool
    speed: float
    shape: tuple[Point2D, ...]
    allow: frozenset[str]
    disallow: frozenset[str]

    def allows_vclass(self, vclass: str) -> bool:
        if self.allow:
            return (vclass in self.allow) or ("all" in self.allow)
        return (vclass not in self.disallow) and ("all" not in self.disallow)


@dataclass(frozen=True)
class EdgeSpec:
    """Parsed SUMO ``<edge>`` metadata."""

    edge_id: str
    from_node: str
    to_node: str
    is_internal: bool
    function: str
    lanes: tuple[LaneSpec, ...]
    length: float


@dataclass(frozen=True)
class ConnectionSpec:
    """Parsed SUMO ``<connection>`` element."""

    from_edge: str
    to_edge: str
    from_lane: int
    to_lane: int
    via: str
    tl_id: str | None
    tls_link_index: int | None
    direction: str
    state: str
    cont_pos: float | None


@dataclass(frozen=True)
class TLSPhase:
    """Single phase of a SUMO ``<tlLogic>`` program."""

    index: int
    duration: float
    state: str


@dataclass(frozen=True)
class TLSLogic:
    """Parsed SUMO ``<tlLogic>`` program."""

    tl_id: str
    tls_type: str
    program_id: str
    offset: float
    phases: tuple[TLSPhase, ...]


@dataclass(frozen=True)
class JunctionRequestLink:
    """One junction ``<request>`` row linked to its directed connection and TLS index.

    ``request_index`` is strictly the junction ``intLanes`` / ``<request index>``
    index (LSB-0 in ``foes`` / ``response`` bitstrings). ``tls_link_index`` is
    strictly the ``<connection linkIndex>`` position in ``tlLogic`` phase state
    strings. The two indices are allowed and expected to differ on general nets.
    """

    junction_id: str
    junction_type: str
    request_index: int
    via_lane: str
    via_chain: tuple[str, ...]
    from_edge: str
    from_lane: int
    to_edge: str
    to_lane: int
    tl_id: str | None
    tls_link_index: int | None
    direction: str
    state: str
    cont: bool
    response_request_indices: frozenset[int]
    foe_request_indices: frozenset[int]
    shape: tuple[Point2D, ...]
    width: float
    length: float
    allows_passenger: bool
    allows_bicycle: bool
    request_explicit: bool = False
    conflict_bitstrings_valid: bool = False
    connection_matched: bool = False

    def allows_vclass(self, vclass: str, lane_lookup: Mapping[str, LaneSpec]) -> bool:
        lane = lane_lookup.get(self.via_lane)
        if lane is not None:
            return lane.allows_vclass(vclass)
        if vclass == "passenger":
            return self.allows_passenger
        if vclass == "bicycle":
            return self.allows_bicycle
        return True


@dataclass(frozen=True)
class NetTopology:
    """Parsed static topology of a SUMO ``.net.xml`` file."""

    edges: dict[str, EdgeSpec]
    lanes: dict[str, LaneSpec]
    normal_connections: tuple[ConnectionSpec, ...]
    internal_connections: tuple[ConnectionSpec, ...]
    tls_logics: dict[str, TLSLogic]
    tls_programs_by_id: dict[str, tuple[TLSLogic, ...]]
    junction_types: dict[str, str]
    junction_int_lanes: dict[str, tuple[str, ...]]
    junction_requests: dict[str, tuple[JunctionRequestLink, ...]]
    via_to_request: dict[str, tuple[str, int]]
    via_to_junction: dict[str, str]
    internal_lane_to_edge: dict[str, str]
    internal_lane_to_from_edge: dict[str, str]
    internal_lane_to_to_edge: dict[str, str]
    internal_lane_to_chain: dict[str, tuple[str, ...]]
    internal_lane_to_chain_offset: dict[str, float]
    conn_lane_to_chain: dict[tuple[str, int, str], tuple[str, ...]]
    conn_edge_to_chains: dict[tuple[str, str], tuple[tuple[str, ...], ...]]
    conn_lane_to_request: dict[tuple[str, int, str], tuple[str, int]]
    conn_edge_to_requests: dict[tuple[str, str], tuple[tuple[str, int], ...]]
    edge_lengths: dict[str, float]
    lane_lengths: dict[str, float]
    diagnostics: tuple[ConflictDiagnostic, ...]
    junction_request_complete: dict[str, bool] = field(default_factory=dict)

    def get_request_link(
        self, junction_id: str, request_index: int
    ) -> JunctionRequestLink | None:
        links = self.junction_requests.get(junction_id)
        if not links:
            return None
        for link in links:
            if link.request_index == request_index:
                return link
        return None

    def get_request_by_via(self, via_lane_id: str) -> JunctionRequestLink | None:
        hit = self.via_to_request.get(via_lane_id)
        if hit is None:
            return None
        return self.get_request_link(hit[0], hit[1])

    def has_edge_pair_connection(self, from_edge: str, to_edge: str) -> bool:
        return (from_edge, to_edge) in self.conn_edge_to_chains

    def resolve_edge_pair_chain(
        self, from_edge: str, to_edge: str, from_lane: int | None = None
    ) -> tuple[str, ...]:
        if from_lane is not None:
            exact = self.conn_lane_to_chain.get((from_edge, int(from_lane), to_edge))
            if exact is not None:
                return exact
        chains = self.conn_edge_to_chains.get((from_edge, to_edge))
        if not chains:
            return ()
        return chains[0]

    def resolve_edge_pair_via_length(
        self, from_edge: str, to_edge: str, from_lane: int | None = None
    ) -> float | None:
        if not self.has_edge_pair_connection(from_edge, to_edge):
            return None
        chain = self.resolve_edge_pair_chain(from_edge, to_edge, from_lane=from_lane)
        return sum(self.lane_lengths.get(v, 0.0) for v in chain)


@dataclass(frozen=True)
class DirectedConnection:
    """Directed lane-level connection for one side of a conflict record."""

    from_edge: str
    from_lane: int
    to_edge: str
    to_lane: int
    via_lane: str
    via_chain: tuple[str, ...]
    direction: str
    request_index: int
    tl_id: str | None
    tls_link_index: int | None
    length_m: float
    width_m: float
    shape: tuple[Point2D, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_edge": self.from_edge,
            "from_lane": self.from_lane,
            "to_edge": self.to_edge,
            "to_lane": self.to_lane,
            "via_lane": self.via_lane,
            "via_chain": list(self.via_chain),
            "direction": self.direction,
            "request_index": self.request_index,
            "tl_id": self.tl_id,
            "tls_link_index": self.tls_link_index,
            "length_m": self.length_m,
            "width_m": self.width_m,
            "shape": [[x, y] for x, y in self.shape],
        }


@dataclass(frozen=True)
class ConflictZone:
    """Geometric conflict zone with explicit boundary metadata (events-compatible)."""

    zone_id: str
    junction_id: str
    kind: str  # "crossing" | "merging"
    polygon: tuple[Point2D, ...]
    center_xy: Point2D
    boundary_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "junction_id": self.junction_id,
            "kind": self.kind,
            "polygon": [[x, y] for x, y in self.polygon],
            "center_xy": [self.center_xy[0], self.center_xy[1]],
            "boundary_metadata": dict(self.boundary_metadata),
        }


@dataclass(frozen=True)
class ConflictTLSInfo:
    """TLS identifiers and link indices kept distinct from junction request indices."""

    tl_id: str | None
    av_tl_id: str | None
    bike_tl_id: str | None
    av_link_index: int | None
    bike_link_index: int | None
    av_request_index: int
    bike_request_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tl_id": self.tl_id,
            "av_tl_id": self.av_tl_id,
            "bike_tl_id": self.bike_tl_id,
            "av_link_index": self.av_link_index,
            "bike_link_index": self.bike_link_index,
            "av_request_index": self.av_request_index,
            "bike_request_index": self.bike_request_index,
        }


@dataclass(frozen=True)
class ConflictRecord:
    """Structured conflict between two directed connections matched to candidate routes."""

    conflict_id: str
    junction_id: str
    conflict_kind: str  # "crossing" | "merging"
    av_connection: DirectedConnection
    bike_connection: DirectedConnection
    zone: ConflictZone
    tls: ConflictTLSInfo
    av_route_indices: tuple[int, ...]
    bike_route_indices: tuple[int, ...]
    route_pairs: tuple[tuple[int, int], ...]
    diagnostics: tuple[ConflictDiagnostic, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "junction_id": self.junction_id,
            "conflict_kind": self.conflict_kind,
            "av_connection": self.av_connection.to_dict(),
            "bike_connection": self.bike_connection.to_dict(),
            "zone": self.zone.to_dict(),
            "tls": self.tls.to_dict(),
            "av_route_indices": list(self.av_route_indices),
            "bike_route_indices": list(self.bike_route_indices),
            "route_pairs": [[a, b] for a, b in self.route_pairs],
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


@dataclass(frozen=True)
class ConflictExtractionResult:
    """Output of matching parsed network conflicts against candidate AV/bike routes."""

    schema_version: str
    conflicts: tuple[ConflictRecord, ...]
    total_av_routes: int
    total_bike_routes: int
    matched_av_route_indices: frozenset[int]
    matched_bike_route_indices: frozenset[int]
    total_conflict_route_pairs: int
    unique_route_pairs: int
    diagnostics: tuple[ConflictDiagnostic, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "conflicts": [c.to_dict() for c in self.conflicts],
            "total_av_routes": self.total_av_routes,
            "total_bike_routes": self.total_bike_routes,
            "matched_av_route_indices": sorted(self.matched_av_route_indices),
            "matched_bike_route_indices": sorted(self.matched_bike_route_indices),
            "total_conflict_route_pairs": self.total_conflict_route_pairs,
            "unique_route_pairs": self.unique_route_pairs,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


@dataclass(frozen=True)
class VehicleSnapshot:
    """Read-only per-vehicle snapshot with explicit missing/placeholder diagnostics.

    ``heading_rad`` follows standard math convention (radians CCW from ``+x``).
    When converting from SUMO's clockwise-from-North ``angle_deg``,
    ``heading_rad = pi / 2 - radians(angle_deg)``.
    """

    veh_id: str
    lane_id: str | None = None
    lane_pos: float | None = None
    lane_length: float | None = None
    route: tuple[str, ...] | None = None
    route_index: int | None = None
    x: float | None = None
    y: float | None = None
    heading_rad: float | None = None
    length: float | None = None
    width: float | None = None
    speed: float | None = None
    role: str = "unknown"
    vclass: str = ""
    missing_fields: tuple[str, ...] = ()
    invalid_fields: tuple[str, ...] = ()
    placeholder_suspected: bool = False
    placeholder_reasons: tuple[str, ...] = ()

    @property
    def is_route_snapshot_valid(self) -> bool:
        return (
            not self.missing_fields
            and not self.invalid_fields
            and not self.placeholder_suspected
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "veh_id": self.veh_id,
            "lane_id": self.lane_id,
            "lane_pos": self.lane_pos,
            "lane_length": self.lane_length,
            "route": list(self.route) if self.route is not None else None,
            "route_index": self.route_index,
            "x": self.x,
            "y": self.y,
            "heading_rad": self.heading_rad,
            "length": self.length,
            "width": self.width,
            "speed": self.speed,
            "role": self.role,
            "vclass": self.vclass,
            "missing_fields": list(self.missing_fields),
            "invalid_fields": list(self.invalid_fields),
            "placeholder_suspected": self.placeholder_suspected,
            "placeholder_reasons": list(self.placeholder_reasons),
        }


@dataclass(frozen=True)
class VehicleConflictState:
    """Route progress and physical body occupancy separated explicitly."""

    veh_id: str
    conflict_id: str
    side: str  # "av" | "bike"
    route_contains_connection: bool | None
    route_progress: str  # "approaching" | "inside" | "passed" | "unknown"
    dist_to_connection_entry_m: float | None
    dist_to_connection_exit_m: float | None
    dist_to_zone_entry_m: float | None
    dist_to_zone_exit_m: float | None
    dist_past_connection_exit_m: float | None
    body_occupancy: str  # "not_occupied" | "occupied" | "unknown"
    occupancy_source: str
    polygon_intersects_zone: bool | None
    head_in_zone: bool | None
    tail_in_zone: bool | None
    along_route_body_occupancy: str  # "not_occupied" | "occupied" | "unknown"
    head_past_exit: bool | None
    tail_overhangs_zone: bool | None
    body_polygon: tuple[Point2D, ...] | None
    reason: str | None = None
    missing_fields: tuple[str, ...] = ()
    invalid_fields: tuple[str, ...] = ()
    placeholder_suspected: bool = False
    placeholder_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "veh_id": self.veh_id,
            "conflict_id": self.conflict_id,
            "side": self.side,
            "route_contains_connection": self.route_contains_connection,
            "route_progress": self.route_progress,
            "dist_to_connection_entry_m": self.dist_to_connection_entry_m,
            "dist_to_connection_exit_m": self.dist_to_connection_exit_m,
            "dist_to_zone_entry_m": self.dist_to_zone_entry_m,
            "dist_to_zone_exit_m": self.dist_to_zone_exit_m,
            "dist_past_connection_exit_m": self.dist_past_connection_exit_m,
            "body_occupancy": self.body_occupancy,
            "occupancy_source": self.occupancy_source,
            "polygon_intersects_zone": self.polygon_intersects_zone,
            "head_in_zone": self.head_in_zone,
            "tail_in_zone": self.tail_in_zone,
            "along_route_body_occupancy": self.along_route_body_occupancy,
            "head_past_exit": self.head_past_exit,
            "tail_overhangs_zone": self.tail_overhangs_zone,
            "body_polygon": (
                [[x, y] for x, y in self.body_polygon]
                if self.body_polygon is not None
                else None
            ),
            "reason": self.reason,
            "missing_fields": list(self.missing_fields),
            "invalid_fields": list(self.invalid_fields),
            "placeholder_suspected": self.placeholder_suspected,
            "placeholder_reasons": list(self.placeholder_reasons),
        }


@dataclass(frozen=True)
class LiveTLSState:
    """Live TLS signal characters and bucket classification for one conflict pair."""

    av_tl_id: str | None
    bike_tl_id: str | None
    av_link_index: int | None
    bike_link_index: int | None
    av_char: str | None
    bike_char: str | None
    av_raw_state: str | None
    bike_raw_state: str | None
    bucket: str  # "g/G" | "g/y" | "other" | "unknown"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "av_tl_id": self.av_tl_id,
            "bike_tl_id": self.bike_tl_id,
            "av_link_index": self.av_link_index,
            "bike_link_index": self.bike_link_index,
            "av_char": self.av_char,
            "bike_char": self.bike_char,
            "av_raw_state": self.av_raw_state,
            "bike_raw_state": self.bike_raw_state,
            "bucket": self.bucket,
            "error": self.error,
        }


@dataclass(frozen=True)
class ExposureObservation:
    """One evaluated (AV, bike, conflict) pair at a single decision step."""

    episode_id: str
    decision_step: int
    av_id: str
    bike_id: str
    conflict_id: str
    junction_id: str
    conflict_kind: str  # "crossing" | "merging"
    av_state: VehicleConflictState
    bike_state: VehicleConflictState
    tls_state: LiveTLSState
    selected: bool
    distance_window_m: float = DEFAULT_EXPOSURE_DISTANCE_M
    run_id: str = "default_run"
    env_id: str = "env_0"
    substep: int | None = None
    layer: str = "candidate_exposure"

    def __post_init__(self) -> None:
        for field_name in ("run_id", "env_id", "episode_id", "av_id", "bike_id"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"ExposureObservation.{field_name} must be a non-empty string, got {val!r}."
                )
        if isinstance(self.decision_step, bool) or not isinstance(self.decision_step, int):
            raise ValueError(
                f"ExposureObservation.decision_step must be an int, got {self.decision_step!r}."
            )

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

    def _within_window(self, state: VehicleConflictState, window_m: float) -> bool:
        if state.route_progress == "inside":
            return True
        if state.route_progress == "approaching":
            d = state.dist_to_connection_entry_m
            return d is not None and math.isfinite(d) and 0.0 <= d <= window_m
        return False

    def qualifies(
        self,
        *,
        mode: str = "approaching_or_inside",
        distance_window_m: float | None = None,
        tls_buckets: Collection[str] | None = ("g/G",),
    ) -> bool:
        window = self.distance_window_m if distance_window_m is None else float(distance_window_m)
        if mode == "approaching":
            allowed_progress = ("approaching",)
        elif mode == "approaching_or_inside":
            allowed_progress = ("approaching", "inside")
        else:
            raise ValueError(
                f"Unsupported exposure mode {mode!r}; expected 'approaching' or 'approaching_or_inside'."
            )
        if self.av_state.route_contains_connection is not True:
            return False
        if self.bike_state.route_contains_connection is not True:
            return False
        if self.av_state.route_progress not in allowed_progress:
            return False
        if self.bike_state.route_progress not in allowed_progress:
            return False
        if not (self._within_window(self.av_state, window) and self._within_window(self.bike_state, window)):
            return False
        if tls_buckets is not None and self.tls_state.bucket not in tls_buckets:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "run_id": self.run_id,
            "env_id": self.env_id,
            "episode_id": self.episode_id,
            "decision_step": self.decision_step,
            "substep": self.substep,
            "av_id": self.av_id,
            "bike_id": self.bike_id,
            "conflict_id": self.conflict_id,
            "junction_id": self.junction_id,
            "conflict_kind": self.conflict_kind,
            "av_progress": self.av_state.route_progress,
            "bike_progress": self.bike_state.route_progress,
            "av_dist_to_entry_m": self.av_state.dist_to_connection_entry_m,
            "bike_dist_to_entry_m": self.bike_state.dist_to_connection_entry_m,
            "av_body_occupancy": self.av_state.body_occupancy,
            "bike_body_occupancy": self.bike_state.body_occupancy,
            "tls_bucket": self.tls_state.bucket,
            "tls_av_char": self.tls_state.av_char,
            "tls_bike_char": self.tls_state.bike_char,
            "selected": self.selected,
            "distance_window_m": self.distance_window_m,
        }


@dataclass(frozen=True)
class MissedSelectionRates:
    """Missed-selection counts and rates across instances, AV decisions, and episodes."""

    qualifying_records: int
    qualifying_instances: int
    missed_instances: int
    instance_missed_rate: float | None
    qualifying_decisions: int
    missed_decisions: int
    decision_missed_rate: float | None
    qualifying_episodes: int
    missed_episodes: int
    episode_missed_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "qualifying_records": self.qualifying_records,
            "qualifying_instances": self.qualifying_instances,
            "missed_instances": self.missed_instances,
            "instance_missed_rate": self.instance_missed_rate,
            "qualifying_decisions": self.qualifying_decisions,
            "missed_decisions": self.missed_decisions,
            "decision_missed_rate": self.decision_missed_rate,
            "qualifying_episodes": self.qualifying_episodes,
            "missed_episodes": self.missed_episodes,
            "episode_missed_rate": self.episode_missed_rate,
        }


@dataclass(frozen=True)
class ExposureModeSummary:
    """Exposure and missed-selection summary for one progress filter mode."""

    mode: str  # "approaching" | "approaching_or_inside"
    distance_window_m: float
    tls_buckets_filter: tuple[str, ...] | None
    overall: MissedSelectionRates
    by_kind: dict[str, MissedSelectionRates]
    by_tls_bucket_records: dict[str, int]
    by_tls_bucket_instances: dict[str, int]
    by_tls_bucket_decisions: dict[str, int]
    by_tls_bucket_episodes: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "distance_window_m": self.distance_window_m,
            "tls_buckets_filter": (
                list(self.tls_buckets_filter)
                if self.tls_buckets_filter is not None
                else None
            ),
            "overall": self.overall.to_dict(),
            "by_kind": {k: v.to_dict() for k, v in self.by_kind.items()},
            "by_tls_bucket_records": dict(self.by_tls_bucket_records),
            "by_tls_bucket_instances": dict(self.by_tls_bucket_instances),
            "by_tls_bucket_decisions": dict(self.by_tls_bucket_decisions),
            "by_tls_bucket_episodes": dict(self.by_tls_bucket_episodes),
        }


@dataclass(frozen=True)
class ExposureSummary:
    """Combined summary reporting both approaching-only and approaching-or-inside."""

    schema_version: str
    layer: str
    distance_window_m: float
    tls_buckets_filter: tuple[str, ...] | None
    approaching: ExposureModeSummary
    approaching_or_inside: ExposureModeSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "layer": self.layer,
            "distance_window_m": self.distance_window_m,
            "tls_buckets_filter": (
                list(self.tls_buckets_filter)
                if self.tls_buckets_filter is not None
                else None
            ),
            "approaching": self.approaching.to_dict(),
            "approaching_or_inside": self.approaching_or_inside.to_dict(),
        }


# ---------------------------------------------------------------------------
# Geometry helpers (pure Python)
# ---------------------------------------------------------------------------


def _parse_shape(raw: str) -> tuple[Point2D, ...]:
    pts: list[Point2D] = []
    for tok in raw.split():
        if "," not in tok:
            continue
        xs, ys = tok.split(",", 1)
        try:
            pts.append((float(xs), float(ys)))
        except ValueError:
            continue
    return tuple(pts)


def _dedup_polyline(pts: Sequence[Point2D]) -> tuple[Point2D, ...]:
    out: list[Point2D] = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-6:
            out.append((float(p[0]), float(p[1])))
    return tuple(out)


def _polyline_length(pts: Sequence[Point2D]) -> float:
    return sum(
        math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])
    )


def _cumulative_lengths(pts: Sequence[Point2D]) -> list[float]:
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return cum


def _unit_dir(a: Point2D, b: Point2D) -> Point2D:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    n = math.hypot(dx, dy)
    if n <= _EPS:
        return (1.0, 0.0)
    return (dx / n, dy / n)


def _cross2(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _segment_intersection(
    a1: Point2D, a2: Point2D, b1: Point2D, b2: Point2D
) -> tuple[Point2D, float, float] | None:
    dax = a2[0] - a1[0]
    day = a2[1] - a1[1]
    dbx = b2[0] - b1[0]
    dby = b2[1] - b1[1]
    denom = _cross2(dax, day, dbx, dby)
    if abs(denom) <= _EPS:
        return None
    qpx = b1[0] - a1[0]
    qpy = b1[1] - a1[1]
    t = _cross2(qpx, qpy, dbx, dby) / denom
    u = _cross2(qpx, qpy, dax, day) / denom
    if -_EPS <= t <= 1.0 + _EPS and -_EPS <= u <= 1.0 + _EPS:
        t_c = max(0.0, min(1.0, t))
        u_c = max(0.0, min(1.0, u))
        return ((a1[0] + t_c * dax, a1[1] + t_c * day), t_c, u_c)
    return None


def _point_to_segment_projection(
    p: Point2D, a: Point2D, b: Point2D
) -> tuple[float, Point2D, float]:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    len2 = dx * dx + dy * dy
    if len2 <= _EPS * _EPS:
        return math.hypot(p[0] - a[0], p[1] - a[1]), a, 0.0
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2
    t = max(0.0, min(1.0, t))
    proj = (a[0] + t * dx, a[1] + t * dy)
    return math.hypot(p[0] - proj[0], p[1] - proj[1]), proj, t


def _closest_points_on_segments(
    a1: Point2D, a2: Point2D, b1: Point2D, b2: Point2D
) -> tuple[float, Point2D, Point2D, float, float]:
    hit = _segment_intersection(a1, a2, b1, b2)
    if hit is not None:
        return 0.0, hit[0], hit[0], hit[1], hit[2]
    candidates: list[tuple[float, Point2D, Point2D, float, float]] = []
    d, proj, u = _point_to_segment_projection(a1, b1, b2)
    candidates.append((d, a1, proj, 0.0, u))
    d, proj, u = _point_to_segment_projection(a2, b1, b2)
    candidates.append((d, a2, proj, 1.0, u))
    d, proj, t = _point_to_segment_projection(b1, a1, a2)
    candidates.append((d, proj, b1, t, 0.0))
    d, proj, t = _point_to_segment_projection(b2, a1, a2)
    candidates.append((d, proj, b2, t, 1.0))
    return min(candidates, key=lambda c: c[0])


def _sample_polyline(pts: Sequence[Point2D], step_m: float = 0.25) -> list[tuple[float, Point2D, Point2D]]:
    """Return ``[(arc_s, xy, unit_dir), ...]`` including all original vertices."""
    if not pts:
        return []
    if len(pts) == 1:
        return [(0.0, pts[0], (1.0, 0.0))]
    out: list[tuple[float, Point2D, Point2D]] = []
    cum = 0.0
    for a, b in zip(pts, pts[1:]):
        seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
        u = _unit_dir(a, b)
        if seg_len <= _EPS:
            continue
        n_steps = max(1, int(math.ceil(seg_len / max(step_m, 0.05))))
        for i in range(n_steps):
            frac = i / n_steps
            out.append((cum + frac * seg_len, (a[0] + frac * (b[0] - a[0]), a[1] + frac * (b[1] - a[1])), u))
        cum += seg_len
    last_u = _unit_dir(pts[-2], pts[-1])
    out.append((cum, pts[-1], last_u))
    return out


def _distance_to_polyline(p: Point2D, pts: Sequence[Point2D]) -> tuple[float, float]:
    """Return ``(min_dist, arc_s_on_polyline)``."""
    if not pts:
        return float("inf"), 0.0
    if len(pts) == 1:
        return math.hypot(p[0] - pts[0][0], p[1] - pts[0][1]), 0.0
    best_d = float("inf")
    best_s = 0.0
    cum = 0.0
    for a, b in zip(pts, pts[1:]):
        seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
        d, _proj, t = _point_to_segment_projection(p, a, b)
        if d < best_d:
            best_d = d
            best_s = cum + t * seg_len
        cum += seg_len
    return best_d, best_s


def _convex_hull(points: Sequence[Point2D]) -> tuple[Point2D, ...]:
    unique = sorted({(round(p[0], 6), round(p[1], 6)) for p in points})
    if len(unique) <= 2:
        return tuple(unique)

    def cross(o: Point2D, a: Point2D, b: Point2D) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Point2D] = []
    for p in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= _EPS:
            lower.pop()
        lower.append(p)
    upper: list[Point2D] = []
    for p in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= _EPS:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return tuple(hull)


def _polygon_centroid(poly: Sequence[Point2D]) -> Point2D:
    if not poly:
        return (0.0, 0.0)
    if len(poly) < 3:
        return (
            sum(p[0] for p in poly) / len(poly),
            sum(p[1] for p in poly) / len(poly),
        )
    area2 = 0.0
    cx = 0.0
    cy = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        c = x1 * y2 - x2 * y1
        area2 += c
        cx += (x1 + x2) * c
        cy += (y1 + y2) * c
    if abs(area2) <= _EPS:
        return (
            sum(p[0] for p in poly) / n,
            sum(p[1] for p in poly) / n,
        )
    return (cx / (3.0 * area2), cy / (3.0 * area2))


def _point_in_polygon(pt: Point2D, poly: Sequence[Point2D], tol: float = 1e-7) -> bool:
    n = len(poly)
    if n < 3:
        return False
    for i in range(n):
        d, _proj, _t = _point_to_segment_projection(pt, poly[i], poly[(i + 1) % n])
        if d <= tol:
            return True
    inside = False
    px, py = pt
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > py) != (yj > py):
            x_int = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px <= x_int + tol:
                inside = not inside
        j = i
    return inside


def _convex_polygons_intersect(poly_a: Sequence[Point2D], poly_b: Sequence[Point2D]) -> bool:
    if len(poly_a) < 3 or len(poly_b) < 3:
        return False
    for poly in (poly_a, poly_b):
        n = len(poly)
        for i in range(n):
            p1 = poly[i]
            p2 = poly[(i + 1) % n]
            ex = p2[0] - p1[0]
            ey = p2[1] - p1[1]
            norm = math.hypot(ex, ey)
            if norm <= _EPS:
                continue
            ax = -ey / norm
            ay = ex / norm
            min_a = min(p[0] * ax + p[1] * ay for p in poly_a)
            max_a = max(p[0] * ax + p[1] * ay for p in poly_a)
            min_b = min(p[0] * ax + p[1] * ay for p in poly_b)
            max_b = max(p[0] * ax + p[1] * ay for p in poly_b)
            if max_a < min_b - _EPS or max_b < min_a - _EPS:
                return False
    return True


def _strip_intersection_parallelogram(
    center: Point2D, u_a: Point2D, half_a: float, u_b: Point2D, half_b: float
) -> tuple[Point2D, ...] | None:
    na = (-u_a[1], u_a[0])
    nb = (-u_b[1], u_b[0])
    denom_a = u_b[0] * na[0] + u_b[1] * na[1]
    denom_b = u_a[0] * nb[0] + u_a[1] * nb[1]
    if abs(denom_a) < 0.08 or abs(denom_b) < 0.08:
        return None
    corners: list[Point2D] = []
    for sa in (-1.0, 1.0):
        s = sa * half_b / denom_b
        for sb in (-1.0, 1.0):
            t = sb * half_a / denom_a
            corners.append(
                (
                    center[0] + s * u_a[0] + t * u_b[0],
                    center[1] + s * u_a[1] + t * u_b[1],
                )
            )
    hull = _convex_hull(corners)
    return hull if len(hull) >= 3 else None


def _span_along_polyline(
    pts: Sequence[Point2D],
    poly: Sequence[Point2D],
    fallback_s: float,
    total_length: float,
) -> tuple[tuple[float, float], str]:
    if len(pts) < 2 or len(poly) < 3:
        clamped = max(0.0, min(total_length, fallback_s))
        return (clamped, clamped), "fallback_closest_approach"
    cum = _cumulative_lengths(pts)
    hits: list[float] = []
    n_poly = len(poly)
    for idx, (a, b) in enumerate(zip(pts, pts[1:])):
        seg_len = cum[idx + 1] - cum[idx]
        if _point_in_polygon(a, poly):
            hits.append(cum[idx])
        if _point_in_polygon(b, poly):
            hits.append(cum[idx + 1])
        for j in range(n_poly):
            hit = _segment_intersection(a, b, poly[j], poly[(j + 1) % n_poly])
            if hit is not None:
                hits.append(cum[idx] + hit[1] * seg_len)
    if hits:
        s0 = max(0.0, min(total_length, min(hits)))
        s1 = max(s0, min(total_length, max(hits)))
        return (round(s0, 6), round(s1, 6)), "exact_polygon_intersection"
    clamped = max(0.0, min(total_length, fallback_s))
    return (round(clamped, 6), round(clamped, 6)), "fallback_closest_approach"


def _build_conflict_zone(
    zone_id: str,
    junction_id: str,
    kind: str,
    av_link: JunctionRequestLink,
    bike_link: JunctionRequestLink,
    *,
    shared_exit_lane: str | None = None,
    exit_lane_shape: Sequence[Point2D] = (),
) -> ConflictZone:
    shape_a = av_link.shape
    shape_b = bike_link.shape
    len_a = av_link.length if av_link.length > 0.0 else _polyline_length(shape_a)
    len_b = bike_link.length if bike_link.length > 0.0 else _polyline_length(shape_b)
    half_a = 0.5 * max(0.2, av_link.width)
    half_b = 0.5 * max(0.2, bike_link.width)
    overlap_thresh = half_a + half_b

    if kind == "merging":
        samples_a = _sample_polyline(shape_a, step_m=0.25)
        samples_b = _sample_polyline(shape_b, step_m=0.25)
        overlap_a = [
            (s, pt, u)
            for s, pt, u in samples_a
            if _distance_to_polyline(pt, shape_b)[0] <= overlap_thresh
        ]
        overlap_b = [
            (s, pt, u)
            for s, pt, u in samples_b
            if _distance_to_polyline(pt, shape_a)[0] <= overlap_thresh
        ]
        if overlap_a:
            s_start_a = overlap_a[0][0]
            merge_pt = overlap_a[0][1]
        elif samples_a:
            s_start_a = max(0.0, len_a - overlap_thresh)
            merge_pt = samples_a[-1][1]
        else:
            s_start_a = 0.0
            merge_pt = (0.0, 0.0)
        if overlap_b:
            s_start_b = overlap_b[0][0]
        elif samples_b:
            s_start_b = max(0.0, len_b - overlap_thresh)
        else:
            s_start_b = 0.0

        hull_pts: list[Point2D] = []
        for s, pt, u in samples_a:
            if s + 1e-6 >= s_start_a:
                n = (-u[1], u[0])
                hull_pts.append((pt[0] + half_a * n[0], pt[1] + half_a * n[1]))
                hull_pts.append((pt[0] - half_a * n[0], pt[1] - half_a * n[1]))
        for s, pt, u in samples_b:
            if s + 1e-6 >= s_start_b:
                n = (-u[1], u[0])
                hull_pts.append((pt[0] + half_b * n[0], pt[1] + half_b * n[1]))
                hull_pts.append((pt[0] - half_b * n[0], pt[1] - half_b * n[1]))
        polygon = _convex_hull(hull_pts)
        center = _polygon_centroid(polygon)
        if len(exit_lane_shape) >= 2:
            exit_dir = _unit_dir(exit_lane_shape[0], exit_lane_shape[1])
        elif len(shape_a) >= 2:
            exit_dir = _unit_dir(shape_a[-2], shape_a[-1])
        elif len(shape_b) >= 2:
            exit_dir = _unit_dir(shape_b[-2], shape_b[-1])
        else:
            exit_dir = (1.0, 0.0)
        exit_n = (-exit_dir[1], exit_dir[0])
        if polygon:
            s_vals = [p[0] * exit_dir[0] + p[1] * exit_dir[1] for p in polygon]
            lat_vals = [p[0] * exit_n[0] + p[1] * exit_n[1] for p in polygon]
            s_min, s_max = min(s_vals), max(s_vals)
            lat_min, lat_max = min(lat_vals), max(lat_vals)

            def _line_pt(s_coord: float, lat_coord: float) -> tuple[float, float]:
                return (
                    round(s_coord * exit_dir[0] + lat_coord * exit_n[0], 6),
                    round(s_coord * exit_dir[1] + lat_coord * exit_n[1], 6),
                )

            upstream_entry_line: tuple[tuple[float, float], tuple[float, float]] | None = (
                _line_pt(s_min, lat_min),
                _line_pt(s_min, lat_max),
            )
            downstream_clear_line: tuple[tuple[float, float], tuple[float, float]] | None = (
                _line_pt(s_max, lat_min),
                _line_pt(s_max, lat_max),
            )
            exit_direction_xy: tuple[float, float] | None = (
                round(exit_dir[0], 8),
                round(exit_dir[1], 8),
            )
        else:
            upstream_entry_line = None
            downstream_clear_line = None
            exit_direction_xy = None
        meta = {
            "boundary_type": "merging_convergence_hull",
            "upstream_rule": "first_lateral_overlap_point",
            "downstream_rule": "shared_exit_edge_entry",
            "clearance_mode": "rear_past_clear_line",
            "upstream_entry_line": upstream_entry_line,
            "downstream_clear_line": downstream_clear_line,
            "exit_direction_xy": exit_direction_xy,
            "shared_exit_edge": av_link.to_edge,
            "shared_exit_lane": shared_exit_lane,
            "downstream_extension_m": 0.0,
            "merge_point_xy": [round(merge_pt[0], 6), round(merge_pt[1], 6)],
            "intersection_point_xy": None,
            "av_width_m": av_link.width,
            "bike_width_m": bike_link.width,
            "av_internal_span_m": [round(s_start_a, 6), round(len_a, 6)],
            "bike_internal_span_m": [round(s_start_b, 6), round(len_b, 6)],
            "av_span_source": "merging_lateral_overlap" if overlap_a else "fallback_exit_buffer",
            "bike_span_source": "merging_lateral_overlap" if overlap_b else "fallback_exit_buffer",
        }
        return ConflictZone(
            zone_id=zone_id,
            junction_id=junction_id,
            kind=kind,
            polygon=polygon,
            center_xy=center,
            boundary_metadata=meta,
        )

    # Crossing zone: find exact segment intersection (or closest approach fallback).
    cum_a = _cumulative_lengths(shape_a)
    cum_b = _cumulative_lengths(shape_b)
    hit_info: tuple[Point2D, float, float, Point2D, Point2D] | None = None
    for ia, (a1, a2) in enumerate(zip(shape_a, shape_a[1:])):
        seg_a = cum_a[ia + 1] - cum_a[ia]
        ua = _unit_dir(a1, a2)
        for ib, (b1, b2) in enumerate(zip(shape_b, shape_b[1:])):
            seg_b = cum_b[ib + 1] - cum_b[ib]
            ub = _unit_dir(b1, b2)
            hit = _segment_intersection(a1, a2, b1, b2)
            if hit is not None:
                hit_info = (
                    hit[0],
                    cum_a[ia] + hit[1] * seg_a,
                    cum_b[ib] + hit[2] * seg_b,
                    ua,
                    ub,
                )
                break
        if hit_info is not None:
            break

    if hit_info is not None:
        cross_pt, s_a, s_b, ua, ub = hit_info
        upstream_rule = "lane_strip_intersection"
        downstream_rule = "lane_strip_intersection"
    else:
        best: tuple[float, Point2D, float, float, Point2D, Point2D] | None = None
        for ia, (a1, a2) in enumerate(zip(shape_a, shape_a[1:])):
            seg_a = cum_a[ia + 1] - cum_a[ia]
            ua = _unit_dir(a1, a2)
            for ib, (b1, b2) in enumerate(zip(shape_b, shape_b[1:])):
                seg_b = cum_b[ib + 1] - cum_b[ib]
                ub = _unit_dir(b1, b2)
                d, pa, pb, ta, tb = _closest_points_on_segments(a1, a2, b1, b2)
                mid = (0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]))
                cand = (d, mid, cum_a[ia] + ta * seg_a, cum_b[ib] + tb * seg_b, ua, ub)
                if best is None or cand[0] < best[0]:
                    best = cand
        if best is not None:
            _, cross_pt, s_a, s_b, ua, ub = best
        else:
            cross_pt, s_a, s_b, ua, ub = (0.0, 0.0), 0.0, 0.0, (1.0, 0.0), (0.0, 1.0)
        upstream_rule = "closest_approach_buffer"
        downstream_rule = "closest_approach_buffer"

    polygon_opt = _strip_intersection_parallelogram(cross_pt, ua, half_a, ub, half_b)
    if polygon_opt is not None:
        polygon = polygon_opt
        boundary_type = "crossing_intersection_parallelogram"
    else:
        na = (-ua[1], ua[0])
        nb = (-ub[1], ub[0])
        pts = [
            (cross_pt[0] + sa * half_b * ua[0] + sb * half_a * na[0],
             cross_pt[1] + sa * half_b * ua[1] + sb * half_a * na[1])
            for sa in (-1.0, 1.0)
            for sb in (-1.0, 1.0)
        ] + [
            (cross_pt[0] + sa * half_a * ub[0] + sb * half_b * nb[0],
             cross_pt[1] + sa * half_a * ub[1] + sb * half_b * nb[1])
            for sa in (-1.0, 1.0)
            for sb in (-1.0, 1.0)
        ]
        polygon = _convex_hull(pts)
        boundary_type = "crossing_buffered_hull"

    span_a, src_a = _span_along_polyline(shape_a, polygon, s_a, len_a)
    span_b, src_b = _span_along_polyline(shape_b, polygon, s_b, len_b)
    center = _polygon_centroid(polygon)
    meta = {
        "boundary_type": boundary_type,
        "upstream_rule": upstream_rule,
        "downstream_rule": downstream_rule,
        "shared_exit_edge": None,
        "downstream_extension_m": 0.0,
        "merge_point_xy": None,
        "intersection_point_xy": [round(cross_pt[0], 6), round(cross_pt[1], 6)],
        "av_width_m": av_link.width,
        "bike_width_m": bike_link.width,
        "av_internal_span_m": [span_a[0], span_a[1]],
        "bike_internal_span_m": [span_b[0], span_b[1]],
        "av_span_source": src_a,
        "bike_span_source": src_b,
    }
    return ConflictZone(
        zone_id=zone_id,
        junction_id=junction_id,
        kind=kind,
        polygon=polygon,
        center_xy=center,
        boundary_metadata=meta,
    )


def _body_obb_polygon(
    x: float, y: float, heading_rad: float, length: float, width: float
) -> tuple[Point2D, ...]:
    ux = math.cos(heading_rad)
    uy = math.sin(heading_rad)
    nx = -uy
    ny = ux
    hl = 0.5 * length
    hw = 0.5 * width
    return (
        (x - hl * ux - hw * nx, y - hl * uy - hw * ny),
        (x + hl * ux - hw * nx, y + hl * uy - hw * ny),
        (x + hl * ux + hw * nx, y + hl * uy + hw * ny),
        (x - hl * ux + hw * nx, y - hl * uy + hw * ny),
    )


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


# ---------------------------------------------------------------------------
# Net XML parsing, internal link chains, and foes/TLS cross-checks
# ---------------------------------------------------------------------------


def _decode_sumo_bitstring(bits: str, num_links: int) -> frozenset[int]:
    """Decode SUMO ``<request>`` LSB-0 bitstring (bit 0 is the rightmost char)."""
    n = min(len(bits), int(num_links))
    return frozenset(k for k in range(n) if bits[len(bits) - 1 - k] == "1")


def _is_valid_sumo_bitstring(bits: str | None, num_links: int) -> bool:
    """Confirm an explicit binary ``<request>`` bitstring of exact ``num_links`` width."""
    return (
        bits is not None
        and num_links > 0
        and len(bits) == num_links
        and all(ch in ("0", "1") for ch in bits)
    )


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _trace_via_chain(
    start_via: str,
    primary_to_edge: str,
    internal_conns_by_from: Mapping[str, list[ConnectionSpec]],
    lanes: Mapping[str, LaneSpec],
    internal_lane_to_edge: Mapping[str, str],
) -> tuple[tuple[str, ...], str, bool]:
    """Trace multi-hop internal via lanes from ``start_via`` to the final normal exit edge.

    Returns ``(via_chain, resolved_to_edge, cycle_detected)``.
    """
    if not start_via:
        return (), primary_to_edge, False
    chain: list[str] = [start_via]
    seen: set[str] = {start_via}
    cur_via = start_via
    resolved_to = primary_to_edge
    cycle = False

    while True:
        cur_edge = internal_lane_to_edge.get(cur_via) or cur_via.rsplit("_", 1)[0]
        cur_lane_spec = lanes.get(cur_via)
        cur_lidx = cur_lane_spec.index if cur_lane_spec is not None else _parse_optional_int(
            cur_via.rsplit("_", 1)[-1]
        )
        candidates = internal_conns_by_from.get(cur_edge, [])
        if not candidates:
            break
        exact_lane = [c for c in candidates if cur_lidx is not None and c.from_lane == cur_lidx]
        pool = exact_lane if exact_lane else candidates
        same_exit = [c for c in pool if c.to_edge == primary_to_edge]
        chosen = same_exit[0] if same_exit else pool[0]

        next_via = ""
        if chosen.via:
            next_via = chosen.via
        elif chosen.to_edge.startswith(":"):
            cand_id = f"{chosen.to_edge}_{chosen.to_lane}"
            if cand_id in lanes:
                next_via = cand_id
        else:
            resolved_to = chosen.to_edge
            break

        if not next_via:
            break
        if next_via in seen:
            cycle = True
            break
        chain.append(next_via)
        seen.add(next_via)
        cur_via = next_via
        if not chosen.to_edge.startswith(":"):
            resolved_to = chosen.to_edge

    return tuple(chain), resolved_to, cycle


def validate_foes_vs_tls(
    junction_requests: Mapping[str, tuple[JunctionRequestLink, ...]],
    tls_logics: Mapping[str, TLSLogic],
) -> list[ConflictDiagnostic]:
    """Cross-check junction ``foes`` bitstrings against ``<tlLogic>`` phase states."""
    diags: list[ConflictDiagnostic] = []
    for jid in sorted(junction_requests):
        links = junction_requests[jid]
        by_req = {lnk.request_index: lnk for lnk in links}

        # 1. Request foes validity & symmetry.
        for a in links:
            for b_idx in sorted(a.foe_request_indices):
                if b_idx == a.request_index:
                    diags.append(
                        ConflictDiagnostic(
                            code="self_foe",
                            severity="warning",
                            message=f"Junction {jid} request {a.request_index} lists itself as a foe.",
                            junction_id=jid,
                            request_indices=(a.request_index,),
                        )
                    )
                elif b_idx not in by_req:
                    diags.append(
                        ConflictDiagnostic(
                            code="foe_index_out_of_range",
                            severity="error",
                            message=f"Junction {jid} request {a.request_index} references missing foe request {b_idx}.",
                            junction_id=jid,
                            request_indices=(a.request_index, b_idx),
                        )
                    )
                elif a.request_index not in by_req[b_idx].foe_request_indices:
                    diags.append(
                        ConflictDiagnostic(
                            code="asymmetric_foes",
                            severity="warning",
                            message=(
                                f"Junction {jid} foes asymmetric: request {a.request_index} "
                                f"lists {b_idx}, but {b_idx} does not list {a.request_index}."
                            ),
                            junction_id=jid,
                            request_indices=(a.request_index, b_idx),
                        )
                    )

        # 2. Per-link TLS program and linkIndex checks.
        invalid_link_reqs: set[int] = set()
        for a in links:
            if a.tl_id is None:
                continue
            tls = tls_logics.get(a.tl_id)
            if tls is None:
                invalid_link_reqs.add(a.request_index)
                diags.append(
                    ConflictDiagnostic(
                        code="missing_tls_logic",
                        severity="error",
                        message=f"Junction {jid} request {a.request_index} references unknown tlLogic {a.tl_id!r}.",
                        junction_id=jid,
                        tl_id=a.tl_id,
                        request_indices=(a.request_index,),
                        tls_link_indices=(() if a.tls_link_index is None else (a.tls_link_index,)),
                    )
                )
                continue
            if a.tls_link_index is None or a.tls_link_index < 0:
                invalid_link_reqs.add(a.request_index)
                diags.append(
                    ConflictDiagnostic(
                        code="invalid_tls_link_index",
                        severity="error",
                        message=f"Junction {jid} request {a.request_index} has invalid TLS linkIndex {a.tls_link_index!r}.",
                        junction_id=jid,
                        tl_id=a.tl_id,
                        request_indices=(a.request_index,),
                    )
                )
                continue
            for phase in tls.phases:
                if a.tls_link_index >= len(phase.state):
                    invalid_link_reqs.add(a.request_index)
                    diags.append(
                        ConflictDiagnostic(
                            code="phase_state_length_mismatch",
                            severity="error",
                            message=(
                                f"Junction {jid} tlLogic {a.tl_id!r} phase {phase.index} state "
                                f"length {len(phase.state)} <= linkIndex {a.tls_link_index}."
                            ),
                            junction_id=jid,
                            tl_id=a.tl_id,
                            phase_index=phase.index,
                            request_indices=(a.request_index,),
                            tls_link_indices=(a.tls_link_index,),
                        )
                    )

        # 3. Pairwise foes vs TLS phase consistency.
        ordered = sorted(links, key=lambda lnk: lnk.request_index)
        for idx_a in range(len(ordered)):
            a = ordered[idx_a]
            if a.tl_id is None or a.tls_link_index is None or a.request_index in invalid_link_reqs:
                continue
            tls = tls_logics.get(a.tl_id)
            if tls is None:
                continue
            for idx_b in range(idx_a + 1, len(ordered)):
                b = ordered[idx_b]
                if b.tl_id != a.tl_id or b.tls_link_index is None or b.request_index in invalid_link_reqs:
                    continue
                is_foe = (
                    b.request_index in a.foe_request_indices
                    or a.request_index in b.foe_request_indices
                )
                if not is_foe:
                    continue
                for phase in tls.phases:
                    if a.tls_link_index >= len(phase.state) or b.tls_link_index >= len(phase.state):
                        continue
                    ca = phase.state[a.tls_link_index]
                    cb = phase.state[b.tls_link_index]
                    if ca == "G" and cb == "G":
                        diags.append(
                            ConflictDiagnostic(
                                code="foes_both_protected_green",
                                severity="error",
                                message=(
                                    f"Junction {jid} tlLogic {a.tl_id!r} phase {phase.index} ({phase.state}): "
                                    f"conflicting requests {a.request_index}/{b.request_index} "
                                    f"(TLS linkIndex {a.tls_link_index}/{b.tls_link_index}) both have 'G'."
                                ),
                                junction_id=jid,
                                tl_id=a.tl_id,
                                phase_index=phase.index,
                                request_indices=(a.request_index, b.request_index),
                                tls_link_indices=(a.tls_link_index, b.tls_link_index),
                            )
                        )
                    elif (ca == "G" and cb == "Y") or (ca == "Y" and cb == "G"):
                        diags.append(
                            ConflictDiagnostic(
                                code="foes_protected_green_vs_priority_yellow",
                                severity="error",
                                message=(
                                    f"Junction {jid} tlLogic {a.tl_id!r} phase {phase.index} ({phase.state}): "
                                    f"conflicting requests {a.request_index}/{b.request_index} "
                                    f"(TLS linkIndex {a.tls_link_index}/{b.tls_link_index}) have {ca!r}/{cb!r}."
                                ),
                                junction_id=jid,
                                tl_id=a.tl_id,
                                phase_index=phase.index,
                                request_indices=(a.request_index, b.request_index),
                                tls_link_indices=(a.tls_link_index, b.tls_link_index),
                            )
                        )
                    elif ca == "Y" and cb == "Y":
                        diags.append(
                            ConflictDiagnostic(
                                code="foes_both_priority_yellow",
                                severity="error",
                                message=(
                                    f"Junction {jid} tlLogic {a.tl_id!r} phase {phase.index} ({phase.state}): "
                                    f"conflicting requests {a.request_index}/{b.request_index} "
                                    f"(TLS linkIndex {a.tls_link_index}/{b.tls_link_index}) both have 'Y'."
                                ),
                                junction_id=jid,
                                tl_id=a.tl_id,
                                phase_index=phase.index,
                                request_indices=(a.request_index, b.request_index),
                                tls_link_indices=(a.tls_link_index, b.tls_link_index),
                            )
                        )
                    elif (ca == "G" and cb == "y") or (ca == "y" and cb == "G"):
                        diags.append(
                            ConflictDiagnostic(
                                code="foes_protected_green_vs_yellow",
                                severity="warning",
                                message=(
                                    f"Junction {jid} tlLogic {a.tl_id!r} phase {phase.index} ({phase.state}): "
                                    f"conflicting requests {a.request_index}/{b.request_index} "
                                    f"(TLS linkIndex {a.tls_link_index}/{b.tls_link_index}) have {ca!r}/{cb!r}."
                                ),
                                junction_id=jid,
                                tl_id=a.tl_id,
                                phase_index=phase.index,
                                request_indices=(a.request_index, b.request_index),
                                tls_link_indices=(a.tls_link_index, b.tls_link_index),
                            )
                        )
                    elif ca == "g" and cb == "g":
                        diags.append(
                            ConflictDiagnostic(
                                code="foes_both_permissive_green",
                                severity="warning",
                                message=(
                                    f"Junction {jid} tlLogic {a.tl_id!r} phase {phase.index} ({phase.state}): "
                                    f"conflicting requests {a.request_index}/{b.request_index} "
                                    f"(TLS linkIndex {a.tls_link_index}/{b.tls_link_index}) both have 'g'."
                                ),
                                junction_id=jid,
                                tl_id=a.tl_id,
                                phase_index=phase.index,
                                request_indices=(a.request_index, b.request_index),
                                tls_link_indices=(a.tls_link_index, b.tls_link_index),
                            )
                        )
    return diags


def _parse_net_root(root: ET.Element) -> NetTopology:
    diagnostics: list[ConflictDiagnostic] = []

    edges: dict[str, EdgeSpec] = {}
    lanes: dict[str, LaneSpec] = {}
    internal_lane_to_edge: dict[str, str] = {}
    edge_lengths: dict[str, float] = {}
    lane_lengths: dict[str, float] = {}

    for edge_el in root.findall("edge"):
        eid = str(edge_el.attrib.get("id", ""))
        if not eid:
            continue
        func = str(edge_el.attrib.get("function", ""))
        is_internal = eid.startswith(":") or func == "internal"
        edge_allow = frozenset(str(edge_el.attrib.get("allow", "")).split())
        edge_disallow = frozenset(str(edge_el.attrib.get("disallow", "")).split())
        edge_lanes: list[LaneSpec] = []
        for pos, lane_el in enumerate(edge_el.findall("lane")):
            lid = str(lane_el.attrib.get("id", ""))
            lidx = _parse_optional_int(lane_el.attrib.get("index"))
            if lidx is None:
                lidx = pos
            llen = _parse_optional_float(lane_el.attrib.get("length"))
            if llen is None or llen < 0.0:
                diagnostics.append(
                    ConflictDiagnostic(
                        code="invalid_lane_length",
                        severity="warning",
                        message=f"Lane {lid!r} on edge {eid!r} has missing/invalid length.",
                    )
                )
                llen = 0.0
            raw_w = lane_el.attrib.get("width")
            parsed_w = _parse_optional_float(raw_w)
            width_explicit = parsed_w is not None and parsed_w > 0.0
            width = parsed_w if width_explicit and parsed_w is not None else DEFAULT_LANE_WIDTH_M
            speed = _parse_optional_float(lane_el.attrib.get("speed"))
            shape = _parse_shape(str(lane_el.attrib.get("shape", "")))
            if "allow" in lane_el.attrib:
                allow = frozenset(str(lane_el.attrib.get("allow", "")).split())
            else:
                allow = edge_allow
            if "disallow" in lane_el.attrib:
                disallow = frozenset(str(lane_el.attrib.get("disallow", "")).split())
            else:
                disallow = edge_disallow
            spec = LaneSpec(
                lane_id=lid,
                edge_id=eid,
                index=lidx,
                length=llen,
                width=width,
                width_explicit=width_explicit,
                speed=0.0 if speed is None else speed,
                shape=shape,
                allow=allow,
                disallow=disallow,
            )
            edge_lanes.append(spec)
            if lid:
                lanes[lid] = spec
                lane_lengths[lid] = llen
                if is_internal:
                    internal_lane_to_edge[lid] = eid
        first_len = edge_lanes[0].length if edge_lanes else 0.0
        edges[eid] = EdgeSpec(
            edge_id=eid,
            from_node=str(edge_el.attrib.get("from", "")),
            to_node=str(edge_el.attrib.get("to", "")),
            is_internal=is_internal,
            function=func,
            lanes=tuple(edge_lanes),
            length=first_len,
        )
        if not is_internal:
            edge_lengths[eid] = first_len

    # Parse <tlLogic> programs.
    tls_programs_mut: dict[str, list[TLSLogic]] = {}
    for tl_el in root.findall("tlLogic"):
        tl_id = str(tl_el.attrib.get("id", ""))
        if not tl_id:
            continue
        phases: list[TLSPhase] = []
        for pidx, p_el in enumerate(tl_el.findall("phase")):
            dur = _parse_optional_float(p_el.attrib.get("duration"))
            phases.append(
                TLSPhase(
                    index=pidx,
                    duration=0.0 if dur is None else dur,
                    state=str(p_el.attrib.get("state", "")),
                )
            )
        prog = TLSLogic(
            tl_id=tl_id,
            tls_type=str(tl_el.attrib.get("type", "")),
            program_id=str(tl_el.attrib.get("programID", "0")),
            offset=0.0 if _parse_optional_float(tl_el.attrib.get("offset")) is None else float(tl_el.attrib.get("offset", "0")),
            phases=tuple(phases),
        )
        tls_programs_mut.setdefault(tl_id, []).append(prog)
    tls_programs_by_id = {k: tuple(v) for k, v in tls_programs_mut.items()}
    tls_logics: dict[str, TLSLogic] = {}
    for tl_id, progs in tls_programs_by_id.items():
        preferred = next((p for p in progs if p.program_id == "0"), progs[0])
        tls_logics[tl_id] = preferred

    # Parse <connection> elements.
    normal_conns: list[ConnectionSpec] = []
    internal_conns: list[ConnectionSpec] = []
    internal_conns_by_from: dict[str, list[ConnectionSpec]] = {}
    for c_el in root.findall("connection"):
        c_from = str(c_el.attrib.get("from", ""))
        c_to = str(c_el.attrib.get("to", ""))
        if not c_from or not c_to:
            continue
        c_fl = _parse_optional_int(c_el.attrib.get("fromLane"))
        c_tl_lane = _parse_optional_int(c_el.attrib.get("toLane"))
        c_via = str(c_el.attrib.get("via", ""))
        c_tl_id = c_el.attrib.get("tl")
        c_tl_id_norm = str(c_tl_id) if c_tl_id else None
        raw_li = c_el.attrib.get("linkIndex")
        c_link_idx = _parse_optional_int(raw_li) if raw_li is not None else None
        if raw_li is not None and c_link_idx is None:
            diagnostics.append(
                ConflictDiagnostic(
                    code="invalid_tls_link_index",
                    severity="error",
                    message=f"Connection {c_from}->{c_to} has non-integer linkIndex {raw_li!r}.",
                    tl_id=c_tl_id_norm,
                )
            )
        spec = ConnectionSpec(
            from_edge=c_from,
            to_edge=c_to,
            from_lane=0 if c_fl is None else c_fl,
            to_lane=0 if c_tl_lane is None else c_tl_lane,
            via=c_via,
            tl_id=c_tl_id_norm,
            tls_link_index=c_link_idx,
            direction=str(c_el.attrib.get("dir", "")),
            state=str(c_el.attrib.get("state", "")),
            cont_pos=_parse_optional_float(c_el.attrib.get("contPos")),
        )
        if c_from.startswith(":"):
            internal_conns.append(spec)
            internal_conns_by_from.setdefault(c_from, []).append(spec)
        else:
            normal_conns.append(spec)

    # Trace internal link chains for every normal connection.
    conn_lane_to_chain: dict[tuple[str, int, str], tuple[str, ...]] = {}
    conn_edge_to_chains_mut: dict[tuple[str, str], list[tuple[str, ...]]] = {}
    internal_lane_to_chain: dict[str, tuple[str, ...]] = {}
    internal_lane_to_chain_offset: dict[str, float] = {}
    internal_lane_to_from_edge: dict[str, str] = {}
    internal_lane_to_to_edge: dict[str, str] = {}
    via_to_conns: dict[str, list[tuple[ConnectionSpec, tuple[str, ...], str]]] = {}

    for conn in normal_conns:
        chain, resolved_to, cycle = _trace_via_chain(
            conn.via, conn.to_edge, internal_conns_by_from, lanes, internal_lane_to_edge
        )
        if cycle:
            diagnostics.append(
                ConflictDiagnostic(
                    code="internal_chain_cycle",
                    severity="error",
                    message=f"Cycle detected while tracing internal chain for {conn.from_edge}->{conn.to_edge} starting at {conn.via!r}.",
                )
            )
        conn_lane_to_chain[(conn.from_edge, conn.from_lane, conn.to_edge)] = chain
        edge_chains = conn_edge_to_chains_mut.setdefault((conn.from_edge, conn.to_edge), [])
        if chain not in edge_chains:
            edge_chains.append(chain)
        offset = 0.0
        for v_lane in chain:
            internal_lane_to_chain.setdefault(v_lane, chain)
            internal_lane_to_chain_offset.setdefault(v_lane, offset)
            internal_lane_to_from_edge.setdefault(v_lane, conn.from_edge)
            internal_lane_to_to_edge.setdefault(v_lane, resolved_to)
            via_to_conns.setdefault(v_lane, []).append((conn, chain, resolved_to))
            offset += lane_lengths.get(v_lane, 0.0)

    conn_edge_to_chains = {k: tuple(v) for k, v in conn_edge_to_chains_mut.items()}

    # Parse <junction> and <request> elements (strictly preserving request_index).
    junction_types: dict[str, str] = {}
    junction_int_lanes: dict[str, tuple[str, ...]] = {}
    junction_requests: dict[str, tuple[JunctionRequestLink, ...]] = {}
    junction_request_complete: dict[str, bool] = {}
    via_to_request: dict[str, tuple[str, int]] = {}
    via_to_junction: dict[str, str] = {}
    conn_lane_to_request: dict[tuple[str, int, str], tuple[str, int]] = {}
    conn_edge_to_requests_mut: dict[tuple[str, str], list[tuple[str, int]]] = {}

    for j_el in root.findall("junction"):
        jid = str(j_el.attrib.get("id", ""))
        if not jid or jid.startswith(":"):
            continue
        jtype = str(j_el.attrib.get("type", ""))
        int_lanes = tuple(tok for tok in str(j_el.attrib.get("intLanes", "")).split() if tok)
        junction_types[jid] = jtype
        junction_int_lanes[jid] = int_lanes

        for v_lane in int_lanes:
            via_to_junction[v_lane] = jid
            for v_member in internal_lane_to_chain.get(v_lane, (v_lane,)):
                via_to_junction[v_member] = jid

        reqs = j_el.findall("request")
        if not reqs and not int_lanes:
            continue
        if len(reqs) != len(int_lanes):
            diagnostics.append(
                ConflictDiagnostic(
                    code="request_count_mismatch",
                    severity="error",
                    message=f"Junction {jid} has {len(int_lanes)} intLanes but {len(reqs)} <request> elements.",
                    junction_id=jid,
                )
            )

        num_links = len(int_lanes)
        junc_req_parse_ok = num_links > 0 and len(reqs) == num_links
        req_by_idx: dict[int, ET.Element] = {}
        for pos, req_el in enumerate(reqs):
            raw_ridx = req_el.attrib.get("index")
            ridx = _parse_optional_int(raw_ridx) if raw_ridx is not None else pos
            if ridx is None or ridx < 0 or ridx >= num_links:
                junc_req_parse_ok = False
                diagnostics.append(
                    ConflictDiagnostic(
                        code="invalid_request_index",
                        severity="error",
                        message=f"Junction {jid} <request> at position {pos} has invalid index {raw_ridx!r} (expected 0..{max(0, num_links - 1)}).",
                        junction_id=jid,
                    )
                )
                continue
            if ridx in req_by_idx:
                junc_req_parse_ok = False
                diagnostics.append(
                    ConflictDiagnostic(
                        code="duplicate_request_index",
                        severity="error",
                        message=f"Junction {jid} has duplicate <request index={ridx}>.",
                        junction_id=jid,
                        request_indices=(ridx,),
                    )
                )
                continue
            req_by_idx[ridx] = req_el

        links_list: list[JunctionRequestLink] = []
        for ridx, via_lane in enumerate(int_lanes):
            req_el = req_by_idx.get(ridx)
            if req_el is None:
                resp_bits = ""
                foes_bits = ""
                cont = False
                request_explicit = False
                conflict_bitstrings_valid = False
            else:
                raw_resp = req_el.attrib.get("response")
                raw_foes = req_el.attrib.get("foes")
                resp_bits = "" if raw_resp is None else str(raw_resp)
                foes_bits = "" if raw_foes is None else str(raw_foes)
                cont = str(req_el.attrib.get("cont", "0")) in ("1", "true", "True")
                request_explicit = True
                conflict_bitstrings_valid = (
                    _is_valid_sumo_bitstring(raw_resp, num_links)
                    and _is_valid_sumo_bitstring(raw_foes, num_links)
                )
                if resp_bits and len(resp_bits) != num_links:
                    diagnostics.append(
                        ConflictDiagnostic(
                            code="bitstring_length_mismatch",
                            severity="warning",
                            message=f"Junction {jid} request {ridx} response length {len(resp_bits)} != {num_links}.",
                            junction_id=jid,
                            request_indices=(ridx,),
                        )
                    )
                if foes_bits and len(foes_bits) != num_links:
                    diagnostics.append(
                        ConflictDiagnostic(
                            code="bitstring_length_mismatch",
                            severity="warning",
                            message=f"Junction {jid} request {ridx} foes length {len(foes_bits)} != {num_links}.",
                            junction_id=jid,
                            request_indices=(ridx,),
                        )
                    )
            resp_set = _decode_sumo_bitstring(resp_bits, num_links)
            foe_set = _decode_sumo_bitstring(foes_bits, num_links)

            matched = via_to_conns.get(via_lane, [])
            connection_matched = bool(matched)
            if matched:
                # Prefer a connection that carries explicit TLS metadata, deterministic tiebreak.
                matched_sorted = sorted(
                    matched,
                    key=lambda item: (
                        0 if item[0].tl_id is not None else 1,
                        item[0].from_edge,
                        item[0].from_lane,
                        item[0].to_edge,
                    ),
                )
                conn, via_chain, resolved_to = matched_sorted[0]
                c_from = conn.from_edge
                c_fl = conn.from_lane
                c_to = resolved_to
                c_to_lane = conn.to_lane
                c_tl_id = conn.tl_id
                c_li = conn.tls_link_index
                c_dir = conn.direction
                c_state = conn.state
            else:
                via_chain = internal_lane_to_chain.get(via_lane, (via_lane,))
                c_from = internal_lane_to_from_edge.get(via_lane, "")
                c_fl = 0
                c_to = internal_lane_to_to_edge.get(via_lane, "")
                c_to_lane = 0
                c_tl_id = None
                c_li = None
                c_dir = ""
                c_state = ""

            chain_pts: list[Point2D] = []
            chain_len = 0.0
            for v_member in via_chain:
                vl = lanes.get(v_member)
                if vl is not None:
                    chain_pts.extend(vl.shape)
                    chain_len += vl.length
            via_spec = lanes.get(via_lane)
            shape = _dedup_polyline(chain_pts)
            width = via_spec.width if via_spec is not None else DEFAULT_LANE_WIDTH_M
            allows_pass = via_spec.allows_vclass("passenger") if via_spec is not None else True
            allows_bike = via_spec.allows_vclass("bicycle") if via_spec is not None else True

            req_link = JunctionRequestLink(
                junction_id=jid,
                junction_type=jtype,
                request_index=ridx,
                via_lane=via_lane,
                via_chain=via_chain,
                from_edge=c_from,
                from_lane=c_fl,
                to_edge=c_to,
                to_lane=c_to_lane,
                tl_id=c_tl_id,
                tls_link_index=c_li,
                direction=c_dir,
                state=c_state,
                cont=cont,
                response_request_indices=resp_set,
                foe_request_indices=foe_set,
                shape=shape,
                width=width,
                length=chain_len,
                allows_passenger=allows_pass,
                allows_bicycle=allows_bike,
                request_explicit=request_explicit,
                conflict_bitstrings_valid=conflict_bitstrings_valid,
                connection_matched=connection_matched,
            )
            links_list.append(req_link)

        junction_requests[jid] = tuple(links_list)
        junction_request_complete[jid] = bool(
            junc_req_parse_ok
            and len(req_by_idx) == num_links
            and len(links_list) == num_links
            and all(
                rl.request_explicit
                and rl.conflict_bitstrings_valid
                and rl.connection_matched
                and rl.via_lane in lanes
                and all(vm in lanes for vm in rl.via_chain)
                for rl in links_list
            )
        )
        for req_link in links_list:
            for v_member in req_link.via_chain:
                via_to_request[v_member] = (jid, req_link.request_index)
            if req_link.from_edge and req_link.to_edge:
                conn_lane_to_request[
                    (req_link.from_edge, req_link.from_lane, req_link.to_edge)
                ] = (jid, req_link.request_index)
                bucket = conn_edge_to_requests_mut.setdefault(
                    (req_link.from_edge, req_link.to_edge), []
                )
                pair_ref = (jid, req_link.request_index)
                if pair_ref not in bucket:
                    bucket.append(pair_ref)

    conn_edge_to_requests = {k: tuple(v) for k, v in conn_edge_to_requests_mut.items()}
    diagnostics.extend(validate_foes_vs_tls(junction_requests, tls_logics))

    return NetTopology(
        edges=edges,
        lanes=lanes,
        normal_connections=tuple(normal_conns),
        internal_connections=tuple(internal_conns),
        tls_logics=tls_logics,
        tls_programs_by_id=tls_programs_by_id,
        junction_types=junction_types,
        junction_int_lanes=junction_int_lanes,
        junction_requests=junction_requests,
        via_to_request=via_to_request,
        via_to_junction=via_to_junction,
        internal_lane_to_edge=internal_lane_to_edge,
        internal_lane_to_from_edge=internal_lane_to_from_edge,
        internal_lane_to_to_edge=internal_lane_to_to_edge,
        internal_lane_to_chain=internal_lane_to_chain,
        internal_lane_to_chain_offset=internal_lane_to_chain_offset,
        conn_lane_to_chain=conn_lane_to_chain,
        conn_edge_to_chains=conn_edge_to_chains,
        conn_lane_to_request=conn_lane_to_request,
        conn_edge_to_requests=conn_edge_to_requests,
        edge_lengths=edge_lengths,
        lane_lengths=lane_lengths,
        diagnostics=tuple(diagnostics),
        junction_request_complete=junction_request_complete,
    )


def parse_net_topology(net_path: str | Path) -> NetTopology:
    """Parse a SUMO ``.net.xml`` file into a :class:`NetTopology`."""
    tree = ET.parse(str(net_path))
    return _parse_net_root(tree.getroot())


def parse_net_topology_from_string(xml_text: str) -> NetTopology:
    """Parse SUMO ``.net.xml`` XML text (useful for synthetic unit-test fixtures)."""
    return _parse_net_root(ET.fromstring(xml_text))


# ---------------------------------------------------------------------------
# Candidate-route conflict extraction
# ---------------------------------------------------------------------------


def _extract_route_edges(route_obj: Sequence[str] | Any) -> tuple[str, ...]:
    if hasattr(route_obj, "edges"):
        return tuple(str(e) for e in route_obj.edges)
    return tuple(str(e) for e in route_obj)


def _to_directed_connection(link: JunctionRequestLink) -> DirectedConnection:
    return DirectedConnection(
        from_edge=link.from_edge,
        from_lane=link.from_lane,
        to_edge=link.to_edge,
        to_lane=link.to_lane,
        via_lane=link.via_lane,
        via_chain=link.via_chain,
        direction=link.direction,
        request_index=link.request_index,
        tl_id=link.tl_id,
        tls_link_index=link.tls_link_index,
        length_m=round(link.length, 6),
        width_m=link.width,
        shape=link.shape,
    )


def _format_idx(val: int | None) -> str:
    return "none" if val is None else str(val)


def _conflict_tls_phase_buckets(
    av_link: JunctionRequestLink,
    bike_link: JunctionRequestLink,
    topology: NetTopology,
) -> frozenset[str]:
    """Return the set of TLS phase buckets observed across the node's program."""
    if (
        av_link.tl_id is None
        or bike_link.tl_id is None
        or av_link.tl_id != bike_link.tl_id
        or av_link.tls_link_index is None
        or bike_link.tls_link_index is None
    ):
        return frozenset({"unknown"})
    tls = topology.tls_logics.get(av_link.tl_id)
    if tls is None or not tls.phases:
        return frozenset({"unknown"})
    av_li = av_link.tls_link_index
    bike_li = bike_link.tls_link_index
    buckets: set[str] = set()
    for phase in tls.phases:
        if 0 <= av_li < len(phase.state) and 0 <= bike_li < len(phase.state):
            buckets.add(classify_tls_pair(phase.state[av_li], phase.state[bike_li]))
        else:
            buckets.add("unknown")
    return frozenset(buckets)


def extract_conflicts(
    net_or_topology: str | Path | NetTopology,
    av_routes: Sequence[Sequence[str] | Any],
    bike_routes: Sequence[Sequence[str] | Any],
    *,
    av_vclass: str = "passenger",
    bike_vclass: str = "bicycle",
    tls_phase_buckets: Collection[str] | None = None,
    strict: bool = False,
) -> ConflictExtractionResult:
    """Extract directed AV-vs-bike conflicts matched against candidate routes.

    By default (``tls_phase_buckets=None``) returns all topological ``foes``
    conflicts, including signal-protected pairs that never share a green phase.
    Pass ``tls_phase_buckets=("g/G",)`` to restrict extraction to conflicts
    whose ``tlLogic`` program contains at least one matching phase bucket.
    """
    topology = (
        net_or_topology
        if isinstance(net_or_topology, NetTopology)
        else parse_net_topology(net_or_topology)
    )
    bucket_filter = (
        frozenset(tls_phase_buckets) if tls_phase_buckets is not None else None
    )
    if strict:
        errs = [d for d in topology.diagnostics if d.severity == "error"]
        if errs:
            summary = "; ".join(f"[{d.code}] {d.message}" for d in errs)
            raise ValueError(f"Net topology validation failed: {summary}")

    av_edge_lists = [_extract_route_edges(r) for r in av_routes]
    bike_edge_lists = [_extract_route_edges(r) for r in bike_routes]

    av_pair_to_routes: dict[tuple[str, str], list[int]] = {}
    for ridx, edges in enumerate(av_edge_lists):
        for e1, e2 in zip(edges, edges[1:]):
            lst = av_pair_to_routes.setdefault((e1, e2), [])
            if not lst or lst[-1] != ridx:
                lst.append(ridx)
    bike_pair_to_routes: dict[tuple[str, str], list[int]] = {}
    for ridx, edges in enumerate(bike_edge_lists):
        for e1, e2 in zip(edges, edges[1:]):
            lst = bike_pair_to_routes.setdefault((e1, e2), [])
            if not lst or lst[-1] != ridx:
                lst.append(ridx)

    conflicts: list[ConflictRecord] = []
    matched_av: set[int] = set()
    matched_bike: set[int] = set()
    unique_pairs: set[tuple[int, int]] = set()
    total_conflict_pairs = 0

    for jid in sorted(topology.junction_requests):
        links = topology.junction_requests[jid]
        av_links = [
            lnk
            for lnk in links
            if lnk.from_edge
            and lnk.to_edge
            and lnk.allows_vclass(av_vclass, topology.lanes)
            and (lnk.from_edge, lnk.to_edge) in av_pair_to_routes
        ]
        bike_links = [
            lnk
            for lnk in links
            if lnk.from_edge
            and lnk.to_edge
            and lnk.allows_vclass(bike_vclass, topology.lanes)
            and (lnk.from_edge, lnk.to_edge) in bike_pair_to_routes
        ]
        if not av_links or not bike_links:
            continue

        for av_lnk in sorted(av_links, key=lambda l: l.request_index):
            av_ridxs = tuple(sorted(set(av_pair_to_routes[(av_lnk.from_edge, av_lnk.to_edge)])))
            for bike_lnk in sorted(bike_links, key=lambda l: l.request_index):
                if av_lnk.request_index == bike_lnk.request_index:
                    continue
                is_foe = (
                    bike_lnk.request_index in av_lnk.foe_request_indices
                    or av_lnk.request_index in bike_lnk.foe_request_indices
                )
                if not is_foe:
                    continue
                if bucket_filter is not None:
                    observed_buckets = _conflict_tls_phase_buckets(av_lnk, bike_lnk, topology)
                    if observed_buckets.isdisjoint(bucket_filter):
                        continue
                bike_ridxs = tuple(
                    sorted(set(bike_pair_to_routes[(bike_lnk.from_edge, bike_lnk.to_edge)]))
                )
                kind = "merging" if av_lnk.to_edge == bike_lnk.to_edge else "crossing"
                zone_id = (
                    f"{jid}:av_r{av_lnk.request_index}_l{_format_idx(av_lnk.tls_link_index)}"
                    f":bike_r{bike_lnk.request_index}_l{_format_idx(bike_lnk.tls_link_index)}:{kind}"
                )
                exit_lane_id: str | None = None
                exit_lane_shape: tuple[Point2D, ...] = ()
                if kind == "merging":
                    cand_lane_id = f"{av_lnk.to_edge}_{av_lnk.to_lane}"
                    exit_lane_spec = topology.lanes.get(cand_lane_id)
                    if exit_lane_spec is None:
                        exit_edge_spec = topology.edges.get(av_lnk.to_edge)
                        if exit_edge_spec and exit_edge_spec.lanes:
                            exit_lane_spec = exit_edge_spec.lanes[0]
                    if exit_lane_spec is not None:
                        exit_lane_id = exit_lane_spec.lane_id
                        exit_lane_shape = exit_lane_spec.shape
                zone = _build_conflict_zone(
                    zone_id,
                    jid,
                    kind,
                    av_lnk,
                    bike_lnk,
                    shared_exit_lane=exit_lane_id,
                    exit_lane_shape=exit_lane_shape,
                )
                shared_tl = av_lnk.tl_id if av_lnk.tl_id == bike_lnk.tl_id else None
                tls_info = ConflictTLSInfo(
                    tl_id=shared_tl,
                    av_tl_id=av_lnk.tl_id,
                    bike_tl_id=bike_lnk.tl_id,
                    av_link_index=av_lnk.tls_link_index,
                    bike_link_index=bike_lnk.tls_link_index,
                    av_request_index=av_lnk.request_index,
                    bike_request_index=bike_lnk.request_index,
                )
                pair_list = tuple(
                    (a_i, b_i) for a_i in av_ridxs for b_i in bike_ridxs
                )
                matched_av.update(av_ridxs)
                matched_bike.update(bike_ridxs)
                unique_pairs.update(pair_list)
                total_conflict_pairs += len(pair_list)
                pair_req_set = {av_lnk.request_index, bike_lnk.request_index}
                rel_diags = tuple(
                    d
                    for d in topology.diagnostics
                    if d.junction_id == jid
                    and (
                        not d.request_indices
                        or set(d.request_indices).issubset(pair_req_set)
                    )
                )
                conflicts.append(
                    ConflictRecord(
                        conflict_id=zone_id,
                        junction_id=jid,
                        conflict_kind=kind,
                        av_connection=_to_directed_connection(av_lnk),
                        bike_connection=_to_directed_connection(bike_lnk),
                        zone=zone,
                        tls=tls_info,
                        av_route_indices=av_ridxs,
                        bike_route_indices=bike_ridxs,
                        route_pairs=pair_list,
                        diagnostics=rel_diags,
                    )
                )

    return ConflictExtractionResult(
        schema_version=SCHEMA_VERSION,
        conflicts=tuple(conflicts),
        total_av_routes=len(av_edge_lists),
        total_bike_routes=len(bike_edge_lists),
        matched_av_route_indices=frozenset(matched_av),
        matched_bike_route_indices=frozenset(matched_bike),
        total_conflict_route_pairs=total_conflict_pairs,
        unique_route_pairs=len(unique_pairs),
        diagnostics=topology.diagnostics,
    )


# ---------------------------------------------------------------------------
# Snapshot validation (explicit placeholder/missing rejection)
# ---------------------------------------------------------------------------


def validate_snapshot(
    raw_veh_id: str,
    *,
    lane_id: Any = None,
    lane_pos: Any = None,
    lane_length: Any = None,
    route: Any = None,
    route_index: Any = None,
    x: Any = None,
    y: Any = None,
    heading_rad: Any = None,
    length: Any = None,
    width: Any = None,
    speed: Any = None,
    role: str = "unknown",
    vclass: str = "",
    topology: NetTopology | None = None,
) -> VehicleSnapshot:
    """Build a validated read-only :class:`VehicleSnapshot` without fake defaults."""
    missing: list[str] = []
    invalid: list[str] = []
    placeholder_reasons: list[str] = []

    lane_id_val: str | None = None
    if lane_id is None or str(lane_id).strip() == "":
        missing.append("lane_id")
    else:
        lane_id_val = str(lane_id).strip()

    lane_pos_val: float | None = None
    if lane_pos is None:
        missing.append("lane_pos")
    elif not _is_finite_number(lane_pos) or float(lane_pos) < 0.0:
        invalid.append("lane_pos")
    else:
        lane_pos_val = float(lane_pos)

    lane_len_val: float | None = None
    if lane_length is None:
        missing.append("lane_length")
    elif not _is_finite_number(lane_length) or float(lane_length) <= 0.0:
        invalid.append("lane_length")
    else:
        lane_len_val = float(lane_length)

    route_val: tuple[str, ...] | None = None
    if route is None:
        missing.append("route")
    elif isinstance(route, (str, bytes)):
        invalid.append("route")
    else:
        try:
            r_tuple = tuple(str(e).strip() for e in route if str(e).strip())
        except TypeError:
            invalid.append("route")
            r_tuple = ()
        if "route" not in invalid:
            if not r_tuple:
                missing.append("route")
            else:
                route_val = r_tuple

    route_idx_val: int | None = None
    if route_index is None:
        missing.append("route_index")
    elif isinstance(route_index, bool) or not isinstance(route_index, int):
        invalid.append("route_index")
    elif route_index < 0:
        invalid.append("route_index")
    else:
        route_idx_val = int(route_index)
        if route_val is not None and route_idx_val >= len(route_val):
            invalid.append("route_index")

    # Detect placeholder values characteristic of observation.py#L1127 (0 / 1 / empty route).
    if lane_pos_val == 0.0 and lane_len_val == 1.0:
        net_len = topology.lane_lengths.get(lane_id_val) if (topology is not None and lane_id_val) else None
        if route_val is None or (net_len is not None and abs(net_len - 1.0) > 1e-2):
            placeholder_reasons.append("placeholder_lane_pos_0_lane_length_1")

    if topology is not None and lane_id_val is not None:
        if lane_id_val not in topology.lane_lengths:
            invalid.append("lane_id")
        elif lane_len_val is not None:
            net_len = topology.lane_lengths[lane_id_val]
            tol = max(0.05, 0.02 * net_len)
            if abs(lane_len_val - net_len) > tol:
                placeholder_reasons.append(
                    f"lane_length_mismatch_net({lane_len_val}!={net_len})"
                )
                if "lane_length" not in invalid:
                    invalid.append("lane_length")

    if lane_pos_val is not None and lane_len_val is not None:
        if lane_pos_val > lane_len_val + 0.05:
            if "lane_pos" not in invalid:
                invalid.append("lane_pos")

    # Verify lane_id consistency with route[route_index].
    if lane_id_val is not None and route_val is not None and route_idx_val is not None and "route_index" not in invalid:
        if lane_id_val.startswith(":"):
            if topology is not None:
                from_e = topology.internal_lane_to_from_edge.get(lane_id_val)
                to_e = topology.internal_lane_to_to_edge.get(lane_id_val)
                if from_e is None or to_e is None:
                    if "lane_id" not in invalid:
                        invalid.append("lane_id")
                else:
                    match_cur = (
                        route_idx_val + 1 < len(route_val)
                        and route_val[route_idx_val] == from_e
                        and route_val[route_idx_val + 1] == to_e
                    )
                    match_prev = (
                        route_idx_val > 0
                        and route_val[route_idx_val - 1] == from_e
                        and route_val[route_idx_val] == to_e
                    )
                    if not (match_cur or match_prev):
                        if "route_index" not in invalid:
                            invalid.append("route_index")
        else:
            edge_id = (
                topology.lanes[lane_id_val].edge_id
                if (topology is not None and lane_id_val in topology.lanes)
                else lane_id_val.rsplit("_", 1)[0]
            )
            if route_val[route_idx_val] != edge_id:
                if "route_index" not in invalid:
                    invalid.append("route_index")

    x_val = float(x) if _is_finite_number(x) else None
    y_val = float(y) if _is_finite_number(y) else None
    heading_val = float(heading_rad) if _is_finite_number(heading_rad) else None
    length_val = float(length) if (_is_finite_number(length) and float(length) > 0.0) else None
    width_val = float(width) if (_is_finite_number(width) and float(width) > 0.0) else None
    speed_val = float(speed) if _is_finite_number(speed) else None

    return VehicleSnapshot(
        veh_id=str(raw_veh_id),
        lane_id=lane_id_val,
        lane_pos=lane_pos_val,
        lane_length=lane_len_val,
        route=route_val,
        route_index=route_idx_val,
        x=x_val,
        y=y_val,
        heading_rad=heading_val,
        length=length_val,
        width=width_val,
        speed=speed_val,
        role=str(role),
        vclass=str(vclass),
        missing_fields=tuple(missing),
        invalid_fields=tuple(invalid),
        placeholder_suspected=bool(placeholder_reasons),
        placeholder_reasons=tuple(placeholder_reasons),
    )


def snapshot_from_mapping(
    data: Mapping[str, Any],
    *,
    topology: NetTopology | None = None,
) -> VehicleSnapshot:
    """Build a :class:`VehicleSnapshot` from a plain dict/mapping."""
    heading_rad = data.get("heading_rad")
    if heading_rad is None and _is_finite_number(data.get("angle_deg")):
        heading_rad = math.pi * 0.5 - math.radians(float(data["angle_deg"]))
    veh_id = data.get("veh_id", data.get("vehicle_id", ""))
    return validate_snapshot(
        str(veh_id),
        lane_id=data.get("lane_id"),
        lane_pos=data.get("lane_pos"),
        lane_length=data.get("lane_length"),
        route=data.get("route"),
        route_index=data.get("route_index"),
        x=data.get("x"),
        y=data.get("y"),
        heading_rad=heading_rad,
        length=data.get("length"),
        width=data.get("width"),
        speed=data.get("speed"),
        role=str(data.get("role", "unknown")),
        vclass=str(data.get("vclass", "")),
        topology=topology,
    )


def snapshot_from_vehicle_state(
    veh: Any,
    *,
    topology: NetTopology | None = None,
    role: str | None = None,
) -> VehicleSnapshot:
    """Adapt an existing ``VehicleState``-like object into a validated snapshot.

    Never trusts placeholder ``0`` / ``1`` / empty ``route`` values produced when
    simplified cyclist collection is active.
    """
    angle_deg = getattr(veh, "angle_deg", None)
    heading_rad = (
        math.pi * 0.5 - math.radians(float(angle_deg))
        if _is_finite_number(angle_deg)
        else getattr(veh, "heading_rad", None)
    )
    inferred_role = role
    if inferred_role is None:
        if getattr(veh, "is_av", False):
            inferred_role = "av"
        elif str(getattr(veh, "vclass", "")) == "bicycle":
            inferred_role = "cyclist"
        else:
            inferred_role = "other"
    return validate_snapshot(
        str(getattr(veh, "veh_id", "")),
        lane_id=getattr(veh, "lane_id", None),
        lane_pos=getattr(veh, "lane_pos", None),
        lane_length=getattr(veh, "lane_length", None),
        route=getattr(veh, "route", None),
        route_index=getattr(veh, "route_index", None),
        x=getattr(veh, "x", None),
        y=getattr(veh, "y", None),
        heading_rad=heading_rad,
        length=getattr(veh, "length", None),
        width=getattr(veh, "width", None),
        speed=getattr(veh, "speed", None),
        role=inferred_role,
        vclass=str(getattr(veh, "vclass", "")),
        topology=topology,
    )


# ---------------------------------------------------------------------------
# Along-route progress vs physical body occupancy
# ---------------------------------------------------------------------------


def _find_edge_pair_occurrences(
    route: Sequence[str], from_edge: str, to_edge: str
) -> list[int]:
    return [
        i
        for i in range(len(route) - 1)
        if route[i] == from_edge and route[i + 1] == to_edge
    ]


def _pick_target_occurrence(occurrences: Sequence[int], cur_idx: int) -> int:
    upcoming = [i for i in occurrences if i >= cur_idx]
    return upcoming[0] if upcoming else occurrences[-1]


def _unknown_vehicle_state(
    snapshot: VehicleSnapshot,
    conflict_id: str,
    side: str,
    *,
    route_contains: bool | None,
    reason: str,
    zone: ConflictZone | None = None,
) -> VehicleConflictState:
    body_occ = "unknown"
    occ_source = "missing_geometry"
    poly_hit: bool | None = None
    head_in: bool | None = None
    tail_in: bool | None = None
    body_poly: tuple[Point2D, ...] | None = None
    if (
        zone is not None
        and len(zone.polygon) >= 3
        and snapshot.x is not None
        and snapshot.y is not None
        and snapshot.heading_rad is not None
        and snapshot.length is not None
        and snapshot.width is not None
    ):
        body_poly = _body_obb_polygon(
            snapshot.x, snapshot.y, snapshot.heading_rad, snapshot.length, snapshot.width
        )
        poly_hit = _convex_polygons_intersect(body_poly, zone.polygon)
        ux = math.cos(snapshot.heading_rad)
        uy = math.sin(snapshot.heading_rad)
        hl = 0.5 * snapshot.length
        head_pt = (snapshot.x + hl * ux, snapshot.y + hl * uy)
        tail_pt = (snapshot.x - hl * ux, snapshot.y - hl * uy)
        head_in = _point_in_polygon(head_pt, zone.polygon)
        tail_in = _point_in_polygon(tail_pt, zone.polygon)
        body_occ = "occupied" if poly_hit else "not_occupied"
        occ_source = "obb_2d_polygon"
    elif snapshot.length is None:
        occ_source = "missing_length"

    return VehicleConflictState(
        veh_id=snapshot.veh_id,
        conflict_id=conflict_id,
        side=side,
        route_contains_connection=route_contains,
        route_progress="unknown",
        dist_to_connection_entry_m=None,
        dist_to_connection_exit_m=None,
        dist_to_zone_entry_m=None,
        dist_to_zone_exit_m=None,
        dist_past_connection_exit_m=None,
        body_occupancy=body_occ,
        occupancy_source=occ_source,
        polygon_intersects_zone=poly_hit,
        head_in_zone=head_in,
        tail_in_zone=tail_in,
        along_route_body_occupancy="unknown",
        head_past_exit=None,
        tail_overhangs_zone=None,
        body_polygon=body_poly,
        reason=reason,
        missing_fields=snapshot.missing_fields,
        invalid_fields=snapshot.invalid_fields,
        placeholder_suspected=snapshot.placeholder_suspected,
        placeholder_reasons=snapshot.placeholder_reasons,
    )


def _sum_route_edges_and_vias(
    route: Sequence[str],
    start_edge_idx: int,
    end_edge_idx_inclusive: int,
    topology: NetTopology,
    *,
    include_start_edge: bool = True,
    include_end_edge: bool = True,
) -> float | None:
    """Sum edge lengths and interconnecting internal via-chain lengths."""
    total = 0.0
    if start_edge_idx > end_edge_idx_inclusive:
        return 0.0
    for idx in range(start_edge_idx, end_edge_idx_inclusive + 1):
        should_add_edge = (idx != start_edge_idx or include_start_edge) and (
            idx != end_edge_idx_inclusive or include_end_edge
        )
        if should_add_edge:
            elen = topology.edge_lengths.get(route[idx])
            if elen is None:
                return None
            total += elen
        if idx < end_edge_idx_inclusive:
            via_len = topology.resolve_edge_pair_via_length(route[idx], route[idx + 1])
            if via_len is None:
                return None
            total += via_len
    return total


def evaluate_vehicle_conflict_state(
    snapshot: VehicleSnapshot,
    conflict: ConflictRecord,
    topology: NetTopology,
    *,
    side: str,
) -> VehicleConflictState:
    """Evaluate route exclusion, along-route progress, and body occupancy separately."""
    if side == "av":
        target_conn = conflict.av_connection
        raw_span = conflict.zone.boundary_metadata.get("av_internal_span_m")
    elif side == "bike":
        target_conn = conflict.bike_connection
        raw_span = conflict.zone.boundary_metadata.get("bike_internal_span_m")
    else:
        raise ValueError(f"Unsupported side {side!r}; expected 'av' or 'bike'.")

    zone_span: tuple[float, float] | None = None
    if isinstance(raw_span, (list, tuple)) and len(raw_span) == 2:
        if _is_finite_number(raw_span[0]) and _is_finite_number(raw_span[1]):
            zone_span = (float(raw_span[0]), float(raw_span[1]))

    # Step 1: Validate snapshot before trusting any route/lane progress numbers.
    if snapshot.placeholder_suspected:
        return _unknown_vehicle_state(
            snapshot,
            conflict.conflict_id,
            side,
            route_contains=None,
            reason="placeholder_snapshot_rejected",
            zone=conflict.zone,
        )
    if snapshot.missing_fields:
        return _unknown_vehicle_state(
            snapshot,
            conflict.conflict_id,
            side,
            route_contains=None,
            reason=f"missing_fields:{','.join(snapshot.missing_fields)}",
            zone=conflict.zone,
        )
    if snapshot.invalid_fields:
        return _unknown_vehicle_state(
            snapshot,
            conflict.conflict_id,
            side,
            route_contains=None,
            reason=f"invalid_fields:{','.join(snapshot.invalid_fields)}",
            zone=conflict.zone,
        )

    assert snapshot.lane_id is not None
    assert snapshot.lane_pos is not None
    assert snapshot.lane_length is not None
    assert snapshot.route is not None
    assert snapshot.route_index is not None

    route = snapshot.route
    r_idx = snapshot.route_index
    lane_id = snapshot.lane_id
    lane_pos = snapshot.lane_pos
    lane_len = snapshot.lane_length
    rem_on_lane = max(0.0, lane_len - lane_pos)

    # Step 2: Exclude routes that do not contain the target directed connection.
    occurrences = _find_edge_pair_occurrences(
        route, target_conn.from_edge, target_conn.to_edge
    )
    if not occurrences:
        return _unknown_vehicle_state(
            snapshot,
            conflict.conflict_id,
            side,
            route_contains=False,
            reason="route_missing_target_connection",
            zone=conflict.zone,
        )

    target_len = target_conn.length_m
    route_progress = "unknown"
    dist_entry: float | None = None
    dist_exit: float | None = None
    dist_past_exit: float | None = None
    head_s_rel: float | None = None  # relative to target connection entry (0.0)
    reason: str | None = None

    if lane_id.startswith(":"):
        chain = topology.internal_lane_to_chain.get(lane_id)
        if not chain:
            return _unknown_vehicle_state(
                snapshot,
                conflict.conflict_id,
                side,
                route_contains=True,
                reason="unknown_internal_lane",
                zone=conflict.zone,
            )
        cur_pos_in_chain = chain.index(lane_id)
        rem_vias_after = sum(
            topology.lane_lengths.get(v, 0.0) for v in chain[cur_pos_in_chain + 1 :]
        )
        offset_in_chain = topology.internal_lane_to_chain_offset.get(lane_id, 0.0)

        if lane_id in target_conn.via_chain:
            route_progress = "inside"
            pos_in_target = offset_in_chain + lane_pos
            dist_entry = 0.0
            dist_exit = rem_on_lane + rem_vias_after
            head_s_rel = pos_in_target
        else:
            from_e = topology.internal_lane_to_from_edge.get(lane_id, "")
            to_e = topology.internal_lane_to_to_edge.get(lane_id, "")
            if r_idx + 1 < len(route) and route[r_idx] == from_e and route[r_idx + 1] == to_e:
                cur_edge_pair_idx = r_idx
            elif r_idx > 0 and route[r_idx - 1] == from_e and route[r_idx] == to_e:
                cur_edge_pair_idx = r_idx - 1
            else:
                return _unknown_vehicle_state(
                    snapshot,
                    conflict.conflict_id,
                    side,
                    route_contains=True,
                    reason="internal_lane_route_mismatch",
                    zone=conflict.zone,
                )

            t_idx = _pick_target_occurrence(occurrences, cur_edge_pair_idx)
            if cur_edge_pair_idx == t_idx:
                return _unknown_vehicle_state(
                    snapshot,
                    conflict.conflict_id,
                    side,
                    route_contains=False,
                    reason="different_connection_for_edge_pair",
                    zone=conflict.zone,
                )
            if cur_edge_pair_idx < t_idx:
                downstream_sum = _sum_route_edges_and_vias(
                    route,
                    cur_edge_pair_idx + 1,
                    t_idx,
                    topology,
                    include_start_edge=True,
                    include_end_edge=True,
                )
                if downstream_sum is None:
                    return _unknown_vehicle_state(
                        snapshot,
                        conflict.conflict_id,
                        side,
                        route_contains=True,
                        reason="missing_intermediate_topology_length",
                        zone=conflict.zone,
                    )
                route_progress = "approaching"
                dist_entry = round(rem_on_lane + rem_vias_after + downstream_sum, 6)
                dist_exit = round(dist_entry + target_len, 6)
                head_s_rel = -dist_entry
            else:
                upstream_sum = _sum_route_edges_and_vias(
                    route,
                    t_idx + 1,
                    cur_edge_pair_idx,
                    topology,
                    include_start_edge=True,
                    include_end_edge=True,
                )
                if upstream_sum is None:
                    return _unknown_vehicle_state(
                        snapshot,
                        conflict.conflict_id,
                        side,
                        route_contains=True,
                        reason="missing_intermediate_topology_length",
                        zone=conflict.zone,
                    )
                route_progress = "passed"
                dist_past_exit = round(upstream_sum + offset_in_chain + lane_pos, 6)
                head_s_rel = target_len + dist_past_exit
    else:
        t_idx = _pick_target_occurrence(occurrences, r_idx)
        if r_idx <= t_idx:
            if r_idx == t_idx:
                mid_sum: float | None = 0.0
            else:
                mid_sum = _sum_route_edges_and_vias(
                    route,
                    r_idx,
                    t_idx,
                    topology,
                    include_start_edge=False,
                    include_end_edge=True,
                )
            if mid_sum is None:
                return _unknown_vehicle_state(
                    snapshot,
                    conflict.conflict_id,
                    side,
                    route_contains=True,
                    reason="missing_intermediate_topology_length",
                    zone=conflict.zone,
                )
            route_progress = "approaching"
            dist_entry = round(rem_on_lane + mid_sum, 6)
            dist_exit = round(dist_entry + target_len, 6)
            head_s_rel = -dist_entry
        else:
            if r_idx == t_idx + 1:
                past_sum: float | None = 0.0
            else:
                past_sum = _sum_route_edges_and_vias(
                    route,
                    t_idx + 1,
                    r_idx,
                    topology,
                    include_start_edge=True,
                    include_end_edge=False,
                )
            if past_sum is None:
                return _unknown_vehicle_state(
                    snapshot,
                    conflict.conflict_id,
                    side,
                    route_contains=True,
                    reason="missing_intermediate_topology_length",
                    zone=conflict.zone,
                )
            route_progress = "passed"
            dist_past_exit = round(past_sum + lane_pos, 6)
            head_s_rel = target_len + dist_past_exit

    # Compute zone-entry/exit distances along route when span metadata exists.
    dist_zone_entry: float | None = None
    dist_zone_exit: float | None = None
    if zone_span is not None and head_s_rel is not None:
        s0, s1 = zone_span
        if head_s_rel <= s0:
            dist_zone_entry = round(s0 - head_s_rel, 6)
        else:
            dist_zone_entry = 0.0 if head_s_rel <= s1 else None
        if head_s_rel <= s1:
            dist_zone_exit = round(s1 - head_s_rel, 6)
        else:
            dist_zone_exit = None

    # Step 3: Physical body occupancy (separate from route_progress).
    along_occ = "unknown"
    head_past_exit: bool | None = None
    tail_overhangs_zone: bool | None = None
    if zone_span is not None and head_s_rel is not None and snapshot.length is not None:
        s0, s1 = zone_span
        tail_s_rel = head_s_rel - snapshot.length
        head_past_exit = head_s_rel > s1 + _EPS
        overlaps = (head_s_rel >= s0 - _EPS) and (tail_s_rel <= s1 + _EPS)
        tail_overhangs_zone = head_past_exit and (tail_s_rel <= s1 + _EPS)
        along_occ = "occupied" if overlaps else "not_occupied"

    body_occ = "unknown"
    occ_source = "missing_geometry"
    poly_hit: bool | None = None
    head_in: bool | None = None
    tail_in: bool | None = None
    body_poly: tuple[Point2D, ...] | None = None

    if snapshot.length is None:
        occ_source = "missing_length"
    elif (
        len(conflict.zone.polygon) >= 3
        and snapshot.x is not None
        and snapshot.y is not None
        and snapshot.heading_rad is not None
        and snapshot.width is not None
    ):
        body_poly = _body_obb_polygon(
            snapshot.x,
            snapshot.y,
            snapshot.heading_rad,
            snapshot.length,
            snapshot.width,
        )
        poly_hit = _convex_polygons_intersect(body_poly, conflict.zone.polygon)
        ux = math.cos(snapshot.heading_rad)
        uy = math.sin(snapshot.heading_rad)
        hl = 0.5 * snapshot.length
        head_pt = (snapshot.x + hl * ux, snapshot.y + hl * uy)
        tail_pt = (snapshot.x - hl * ux, snapshot.y - hl * uy)
        head_in = _point_in_polygon(head_pt, conflict.zone.polygon)
        tail_in = _point_in_polygon(tail_pt, conflict.zone.polygon)
        body_occ = "occupied" if poly_hit else "not_occupied"
        occ_source = "obb_2d_polygon"

    return VehicleConflictState(
        veh_id=snapshot.veh_id,
        conflict_id=conflict.conflict_id,
        side=side,
        route_contains_connection=True,
        route_progress=route_progress,
        dist_to_connection_entry_m=dist_entry,
        dist_to_connection_exit_m=dist_exit,
        dist_to_zone_entry_m=dist_zone_entry,
        dist_to_zone_exit_m=dist_zone_exit,
        dist_past_connection_exit_m=dist_past_exit,
        body_occupancy=body_occ,
        occupancy_source=occ_source,
        polygon_intersects_zone=poly_hit,
        head_in_zone=head_in,
        tail_in_zone=tail_in,
        along_route_body_occupancy=along_occ,
        head_past_exit=head_past_exit,
        tail_overhangs_zone=tail_overhangs_zone,
        body_polygon=body_poly,
        reason=reason,
        missing_fields=snapshot.missing_fields,
        invalid_fields=snapshot.invalid_fields,
        placeholder_suspected=snapshot.placeholder_suspected,
        placeholder_reasons=snapshot.placeholder_reasons,
    )


def distance_along_route_to_connection(
    route: Sequence[str],
    target_from_edge: str,
    target_to_edge: str,
    topology: NetTopology,
    *,
    lane_id: str | None = None,
    lane_pos: float = 0.0,
    lane_length: float | None = None,
    route_index: int = 0,
) -> float | None:
    """Compute exact along-route distance to the entry of ``(target_from_edge, target_to_edge)``.

    Accumulates upstream internal connection lengths along ``route``. When
    ``lane_id`` is an internal lane, counts only its remaining length.
    Returns ``None`` if the route does not contain the target connection or if
    the snapshot position is missing/invalid.
    """
    edges = tuple(str(e) for e in route)
    if not edges or route_index < 0 or route_index >= len(edges):
        return None
    if lane_id is None:
        eff_lane_id = f"{edges[route_index]}_0"
    else:
        eff_lane_id = str(lane_id)
    eff_len = lane_length if lane_length is not None else topology.lane_lengths.get(eff_lane_id)
    if eff_len is None or not math.isfinite(eff_len) or eff_len <= 0.0:
        return None
    if not math.isfinite(lane_pos) or lane_pos < 0.0 or lane_pos > eff_len + 0.05:
        return None

    occurrences = _find_edge_pair_occurrences(edges, target_from_edge, target_to_edge)
    if not occurrences:
        return None

    rem_on_lane = max(0.0, eff_len - lane_pos)
    if eff_lane_id.startswith(":"):
        chain = topology.internal_lane_to_chain.get(eff_lane_id)
        if not chain:
            return None
        from_e = topology.internal_lane_to_from_edge.get(eff_lane_id, "")
        to_e = topology.internal_lane_to_to_edge.get(eff_lane_id, "")
        if route_index + 1 < len(edges) and edges[route_index] == from_e and edges[route_index + 1] == to_e:
            cur_pair_idx = route_index
        elif route_index > 0 and edges[route_index - 1] == from_e and edges[route_index] == to_e:
            cur_pair_idx = route_index - 1
        else:
            return None
        if cur_pair_idx in occurrences:
            return 0.0
        t_idx = _pick_target_occurrence(occurrences, cur_pair_idx)
        if cur_pair_idx > t_idx:
            return None
        pos_in_chain = chain.index(eff_lane_id)
        rem_vias_after = sum(topology.lane_lengths.get(v, 0.0) for v in chain[pos_in_chain + 1 :])
        downstream = _sum_route_edges_and_vias(
            edges,
            cur_pair_idx + 1,
            t_idx,
            topology,
            include_start_edge=True,
            include_end_edge=True,
        )
        if downstream is None:
            return None
        return round(rem_on_lane + rem_vias_after + downstream, 6)

    edge_id = (
        topology.lanes[eff_lane_id].edge_id
        if eff_lane_id in topology.lanes
        else eff_lane_id.rsplit("_", 1)[0]
    )
    if edges[route_index] != edge_id:
        return None
    t_idx = _pick_target_occurrence(occurrences, route_index)
    if route_index > t_idx:
        return None
    if route_index == t_idx:
        return round(rem_on_lane, 6)
    mid = _sum_route_edges_and_vias(
        edges,
        route_index,
        t_idx,
        topology,
        include_start_edge=False,
        include_end_edge=True,
    )
    if mid is None:
        return None
    return round(rem_on_lane + mid, 6)


# ---------------------------------------------------------------------------
# Live TLS phase reading and classification
# ---------------------------------------------------------------------------


def classify_tls_pair(av_char: str | None, bike_char: str | None) -> str:
    """Classify a target node's ``(av_char, bike_char)`` strictly into 4 buckets."""
    if not av_char or not bike_char or len(av_char) != 1 or len(bike_char) != 1:
        return "unknown"
    if av_char not in VALID_SUMO_TLS_CHARS or bike_char not in VALID_SUMO_TLS_CHARS:
        return "unknown"
    if av_char == "g" and bike_char == "G":
        return "g/G"
    if av_char == "g" and bike_char == "y":
        return "g/y"
    return "other"


def read_conflict_tls_state(
    conflict: ConflictRecord,
    live_tls_states: Mapping[str, str] | None,
) -> LiveTLSState:
    """Read live phase chars at the conflict's target node and per-side ``linkIndex``.

    Never infers a downstream node or cyclist phase from an AV's nearest signal.
    """
    av_tl = conflict.tls.av_tl_id
    bike_tl = conflict.tls.bike_tl_id
    av_li = conflict.tls.av_link_index
    bike_li = conflict.tls.bike_link_index

    if live_tls_states is None:
        return LiveTLSState(
            av_tl_id=av_tl,
            bike_tl_id=bike_tl,
            av_link_index=av_li,
            bike_link_index=bike_li,
            av_char=None,
            bike_char=None,
            av_raw_state=None,
            bike_raw_state=None,
            bucket="unknown",
            error="missing_live_tls_states",
        )

    errors: list[str] = []
    av_raw: str | None = None
    bike_raw: str | None = None
    av_char: str | None = None
    bike_char: str | None = None

    if av_tl is None or av_li is None or av_li < 0:
        errors.append("missing_av_tls_mapping")
    elif av_tl not in live_tls_states:
        errors.append(f"missing_av_tls_phase:{av_tl}")
    else:
        av_raw = str(live_tls_states[av_tl])
        if av_li >= len(av_raw):
            errors.append(f"av_link_index_oob:{av_li}>={len(av_raw)}")
        else:
            av_char = av_raw[av_li]

    if bike_tl is None or bike_li is None or bike_li < 0:
        errors.append("missing_bike_tls_mapping")
    elif bike_tl not in live_tls_states:
        errors.append(f"missing_bike_tls_phase:{bike_tl}")
    else:
        bike_raw = str(live_tls_states[bike_tl])
        if bike_li >= len(bike_raw):
            errors.append(f"bike_link_index_oob:{bike_li}>={len(bike_raw)}")
        else:
            bike_char = bike_raw[bike_li]

    bucket = classify_tls_pair(av_char, bike_char)
    if bucket == "unknown" and not errors:
        errors.append(f"invalid_tls_chars:{av_char!r}/{bike_char!r}")

    return LiveTLSState(
        av_tl_id=av_tl,
        bike_tl_id=bike_tl,
        av_link_index=av_li,
        bike_link_index=bike_li,
        av_char=av_char,
        bike_char=bike_char,
        av_raw_state=av_raw,
        bike_raw_state=bike_raw,
        bucket=bucket,
        error=";".join(errors) if errors else None,
    )


# ---------------------------------------------------------------------------
# Candidate exposure & missed-selection diagnostics
# ---------------------------------------------------------------------------


def _compute_rates_from_records(records: Sequence[ExposureObservation]) -> MissedSelectionRates:
    # Aggregate by multi-env object instance:
    #   (run_id, env_id, episode_id, decision_step, av_id, bike_id)
    # If multiple conflict records share the same instance in one decision
    # (e.g., overlapping crossing + merging), the instance counts once and is treated
    # as selected if selected for that cyclist in that decision.
    instance_selected: dict[tuple[str, str, str, int, str, str], bool] = {}
    for rec in records:
        inst_key = rec.instance_key
        prev = instance_selected.get(inst_key)
        instance_selected[inst_key] = rec.selected if prev is None else (prev or rec.selected)

    decision_missed: dict[tuple[str, str, str, int, str], bool] = {}
    for (run_id, env_id, ep_id, d_step, av_id, _bike_id), is_sel in instance_selected.items():
        dec_key = (run_id, env_id, ep_id, d_step, av_id)
        decision_missed[dec_key] = decision_missed.get(dec_key, False) or (not is_sel)

    episode_missed: dict[tuple[str, str, str], bool] = {}
    for (run_id, env_id, ep_id, _d_step, _av_id), dec_has_miss in decision_missed.items():
        ep_key = (run_id, env_id, ep_id)
        episode_missed[ep_key] = episode_missed.get(ep_key, False) or dec_has_miss

    q_inst = len(instance_selected)
    m_inst = sum(1 for is_sel in instance_selected.values() if not is_sel)
    q_dec = len(decision_missed)
    m_dec = sum(1 for has_miss in decision_missed.values() if has_miss)
    q_ep = len(episode_missed)
    m_ep = sum(1 for has_miss in episode_missed.values() if has_miss)

    return MissedSelectionRates(
        qualifying_records=len(records),
        qualifying_instances=q_inst,
        missed_instances=m_inst,
        instance_missed_rate=(m_inst / q_inst) if q_inst > 0 else None,
        qualifying_decisions=q_dec,
        missed_decisions=m_dec,
        decision_missed_rate=(m_dec / q_dec) if q_dec > 0 else None,
        qualifying_episodes=q_ep,
        missed_episodes=m_ep,
        episode_missed_rate=(m_ep / q_ep) if q_ep > 0 else None,
    )


def _summarize_exposure_mode(
    observations: Sequence[ExposureObservation],
    *,
    mode: str,
    distance_window_m: float,
    tls_buckets: tuple[str, ...] | None,
) -> ExposureModeSummary:
    qualifying = [
        obs
        for obs in observations
        if obs.qualifies(
            mode=mode,
            distance_window_m=distance_window_m,
            tls_buckets=tls_buckets,
        )
    ]
    overall = _compute_rates_from_records(qualifying)

    # Crossing and merging are evaluated independently so overlap is preserved.
    by_kind: dict[str, MissedSelectionRates] = {}
    for kind in CONFLICT_KINDS:
        kind_recs = [obs for obs in qualifying if obs.conflict_kind == kind]
        by_kind[kind] = _compute_rates_from_records(kind_recs)

    # TLS bucket distribution ignoring the TLS filter (same progress + window condition).
    window_matched = [
        obs
        for obs in observations
        if obs.qualifies(
            mode=mode,
            distance_window_m=distance_window_m,
            tls_buckets=None,
        )
    ]
    bucket_records: dict[str, int] = {b: 0 for b in TLS_BUCKET_VALUES}
    bucket_instances: dict[str, set[tuple[str, str, str, int, str, str]]] = {
        b: set() for b in TLS_BUCKET_VALUES
    }
    bucket_decisions: dict[str, set[tuple[str, str, str, int, str]]] = {
        b: set() for b in TLS_BUCKET_VALUES
    }
    bucket_episodes: dict[str, set[tuple[str, str, str]]] = {
        b: set() for b in TLS_BUCKET_VALUES
    }
    for obs in window_matched:
        b = obs.tls_state.bucket if obs.tls_state.bucket in bucket_records else "unknown"
        bucket_records[b] += 1
        bucket_instances[b].add(obs.instance_key)
        bucket_decisions[b].add(obs.decision_key)
        bucket_episodes[b].add(obs.episode_key)

    return ExposureModeSummary(
        mode=mode,
        distance_window_m=distance_window_m,
        tls_buckets_filter=tls_buckets,
        overall=overall,
        by_kind=by_kind,
        by_tls_bucket_records=bucket_records,
        by_tls_bucket_instances={b: len(s) for b, s in bucket_instances.items()},
        by_tls_bucket_decisions={b: len(s) for b, s in bucket_decisions.items()},
        by_tls_bucket_episodes={b: len(s) for b, s in bucket_episodes.items()},
    )


def summarize_exposure_and_missed_selection(
    observations: Sequence[ExposureObservation],
    *,
    distance_window_m: float = DEFAULT_EXPOSURE_DISTANCE_M,
    tls_buckets: Collection[str] | None = ("g/G",),
) -> ExposureSummary:
    """Summarize candidate exposure and missed-selection rates for both filter modes.

    Always returns both ``approaching`` (approaching-only) and
    ``approaching_or_inside`` (approaching or inside zone) summaries, using the
    exact same ``distance_window_m`` and ``tls_buckets`` condition for qualifying
    counts and missed-selection denominators. Zero-denominator rates are ``None``.
    """
    window = float(distance_window_m)
    if not math.isfinite(window) or window < 0.0:
        raise ValueError(f"distance_window_m must be finite and >= 0, got {distance_window_m!r}.")
    buckets_tuple = tuple(sorted(set(tls_buckets))) if tls_buckets is not None else None
    return ExposureSummary(
        schema_version=SCHEMA_VERSION,
        layer="candidate_exposure",
        distance_window_m=window,
        tls_buckets_filter=buckets_tuple,
        approaching=_summarize_exposure_mode(
            observations,
            mode="approaching",
            distance_window_m=window,
            tls_buckets=buckets_tuple,
        ),
        approaching_or_inside=_summarize_exposure_mode(
            observations,
            mode="approaching_or_inside",
            distance_window_m=window,
            tls_buckets=buckets_tuple,
        ),
    )


def evaluate_exposure_observation(
    *,
    episode_id: str,
    decision_step: int,
    av_snapshot: VehicleSnapshot,
    bike_snapshot: VehicleSnapshot,
    conflict: ConflictRecord,
    topology: NetTopology,
    live_tls_states: Mapping[str, str] | None,
    selected: bool,
    distance_window_m: float = DEFAULT_EXPOSURE_DISTANCE_M,
    run_id: str = "default_run",
    env_id: str = "env_0",
    substep: int | None = None,
) -> ExposureObservation:
    """Evaluate one ``(AV, bike, conflict)`` tuple across all three layers."""
    av_state = evaluate_vehicle_conflict_state(av_snapshot, conflict, topology, side="av")
    bike_state = evaluate_vehicle_conflict_state(bike_snapshot, conflict, topology, side="bike")
    tls_state = read_conflict_tls_state(conflict, live_tls_states)
    return ExposureObservation(
        episode_id=str(episode_id),
        decision_step=int(decision_step),
        av_id=av_snapshot.veh_id,
        bike_id=bike_snapshot.veh_id,
        conflict_id=conflict.conflict_id,
        junction_id=conflict.junction_id,
        conflict_kind=conflict.conflict_kind,
        av_state=av_state,
        bike_state=bike_state,
        tls_state=tls_state,
        selected=bool(selected),
        distance_window_m=float(distance_window_m),
        run_id=run_id,
        env_id=env_id,
        substep=substep,
    )


__all__ = [
    "BODY_OCCUPANCY_VALUES",
    "CONFLICT_KINDS",
    "ConflictDiagnostic",
    "ConflictExtractionResult",
    "ConflictRecord",
    "ConflictTLSInfo",
    "ConflictZone",
    "ConnectionSpec",
    "DEFAULT_EXPOSURE_DISTANCE_M",
    "DEFAULT_LANE_WIDTH_M",
    "DirectedConnection",
    "EdgeSpec",
    "ExposureModeSummary",
    "ExposureObservation",
    "ExposureSummary",
    "JunctionRequestLink",
    "LaneSpec",
    "LiveTLSState",
    "MissedSelectionRates",
    "NetTopology",
    "ROUTE_PROGRESS_VALUES",
    "SCHEMA_VERSION",
    "TLSLogic",
    "TLSPhase",
    "TLS_BUCKET_VALUES",
    "VehicleConflictState",
    "VehicleSnapshot",
    "classify_tls_pair",
    "distance_along_route_to_connection",
    "evaluate_exposure_observation",
    "evaluate_vehicle_conflict_state",
    "extract_conflicts",
    "parse_net_topology",
    "parse_net_topology_from_string",
    "read_conflict_tls_state",
    "snapshot_from_mapping",
    "snapshot_from_vehicle_state",
    "summarize_exposure_and_missed_selection",
    "validate_foes_vs_tls",
    "validate_snapshot",
]
