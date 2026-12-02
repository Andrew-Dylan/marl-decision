"""Fixed-length pure-relative observation builder, CTDE state builder, and snapshot collector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from marl_decision.envs.visibility import (
    DEFAULT_LOS_MIN_VIS_RATIO,
    DEFAULT_LOS_NUM_RAYS,
    PreparedOccluder,
    compute_cyclist_visibility_prepared,
    prepare_occluders,
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else (hi if value > hi else value)

_GREEN_OR_OFF_TLS_STATES = frozenset({"G", "g", "O", "o"})


@dataclass
class ObservationConfig:
    cyclist_vclass: str = "bicycle"
    include_tls_features: bool = True
    max_cyclists: int = 2
    max_vehicles: int = 5
    perception_range: float = 60.0
    max_global_avs: int = 12
    max_global_cyclists: int = 6
    max_speed: float = 13.89
    global_state_scale: float = 200.0
    ttc_horizon: float = 5.0
    ttc_margin: float = 0.30
    include_turn_intent: bool = True
    max_remaining_dist_m: float = 200.0
    max_global_hdvs: int = 20
    max_global_tls: int = 10
    cyclist_los_occlusion: bool = False
    include_neighbor_heading_accel: bool = False
    los_min_vis_ratio: float = DEFAULT_LOS_MIN_VIS_RATIO
    los_num_rays: int = DEFAULT_LOS_NUM_RAYS

    @classmethod
    def from_dict(
        cls,
        obs_cfg: Mapping[str, Any],
        *,
        max_speed: float = 13.89,
    ) -> ObservationConfig:
        """Build ``ObservationConfig`` from an ``observation:`` YAML dictionary."""
        return cls(
            cyclist_vclass=str(obs_cfg.get("cyclist_vclass", "bicycle")),
            include_tls_features=bool(obs_cfg.get("include_tls_features", True)),
            max_cyclists=int(obs_cfg.get("max_cyclists", 2)),
            max_vehicles=int(obs_cfg.get("max_vehicles", 5)),
            perception_range=float(obs_cfg.get("perception_range", 60.0)),
            max_global_avs=int(obs_cfg.get("max_global_avs", 12)),
            max_global_cyclists=int(obs_cfg.get("max_global_cyclists", 6)),
            max_speed=float(obs_cfg.get("max_speed", max_speed)),
            global_state_scale=float(obs_cfg.get("global_state_scale", 200.0)),
            ttc_horizon=float(obs_cfg.get("ttc_horizon", 5.0)),
            ttc_margin=float(obs_cfg.get("ttc_margin", 0.30)),
            include_turn_intent=bool(obs_cfg.get("include_turn_intent", True)),
            max_remaining_dist_m=float(obs_cfg.get("max_remaining_dist_m", 200.0)),
            max_global_hdvs=int(obs_cfg.get("max_global_hdvs", 20)),
            max_global_tls=int(obs_cfg.get("max_global_tls", 10)),
            cyclist_los_occlusion=bool(obs_cfg.get("cyclist_los_occlusion", False)),
            include_neighbor_heading_accel=bool(
                obs_cfg.get("include_neighbor_heading_accel", False)
            ),
            los_min_vis_ratio=float(
                obs_cfg.get("los_min_vis_ratio", DEFAULT_LOS_MIN_VIS_RATIO)
            ),
            los_num_rays=int(obs_cfg.get("los_num_rays", DEFAULT_LOS_NUM_RAYS)),
        )


@dataclass(frozen=True)
class CollisionRecord:
    """Single collision reported by SUMO on a 0.1s physics sub-step."""

    collider: str
    victim: str
    collider_vclass: str = ""
    victim_vclass: str = ""
    collider_type: str = ""
    victim_type: str = ""
    lane_id: str = ""
    pos: float = 0.0
    collision_type: str = ""


@dataclass
class VehicleState:
    """Pure-Python per-vehicle snapshot decoupled from TraCI/libsumo.

    Coordinates ``(x, y)`` represent the vehicle's 2D **geometric center** (shifted
    backward by ``0.5 * length`` along the heading vector from SUMO's front-bumper
    ``getPosition`` in :func:`collect_snapshot`).

    Uses SUMO's heading convention: ``angle_deg == 0`` points North ``(+y)`` and
    increases clockwise (``90`` = East ``+x``, ``180`` = South ``-y``, ``270`` = West ``-x``),
    giving unit heading vector ``(sin(rad), cos(rad))``.
    If ``vx`` or ``vy`` are omitted, they are computed from ``speed`` and ``angle_deg``.
    """

    veh_id: str
    x: float
    y: float
    speed: float
    angle_deg: float = 0.0
    vx: float | None = None
    vy: float | None = None
    accel: float = 0.0
    vclass: str = "passenger"
    is_av: bool = False
    road_id: str = ""
    lane_id: str = ""
    lane_index: int = 0
    num_lanes: int = 1
    lane_pos: float = 0.0
    lane_length: float = 1.0
    route_progress: float = 0.0
    distance_traveled: float = 0.0
    dist_to_junction: float = 60.0
    is_in_junction: bool = False
    tls_dist: float = 60.0
    tls_state: str = ""
    tls_is_green_or_none: bool = True
    length: float = 4.5
    width: float = 1.8
    max_speed: float = 13.89
    remaining_distance: float = 0.0
    next_turn_intent: tuple[float, float, float] = (0.0, 1.0, 0.0)
    leader_gap: float = 60.0
    allowed_speed: float = 13.89
    route: tuple[str, ...] = ()
    route_index: int = 0

    def __post_init__(self) -> None:
        rad = math.radians(float(self.angle_deg))
        if self.vx is None:
            self.vx = float(self.speed) * math.sin(rad)
        else:
            self.vx = float(self.vx)
        if self.vy is None:
            self.vy = float(self.speed) * math.cos(rad)
        else:
            self.vy = float(self.vy)
        if len(self.next_turn_intent) == 3:
            self.next_turn_intent = (
                float(self.next_turn_intent[0]),
                float(self.next_turn_intent[1]),
                float(self.next_turn_intent[2]),
            )
        else:
            self.next_turn_intent = (0.0, 1.0, 0.0)


@dataclass
class SimSnapshot:
    """Pure-Python simulation state for one 0.1s physics sub-step."""

    sim_time: float
    vehicles: dict[str, VehicleState] = field(default_factory=dict)
    av_ids: tuple[str, ...] = ()
    cyclist_ids: tuple[str, ...] = ()
    collisions: tuple[CollisionRecord, ...] = ()
    departed_ids: tuple[str, ...] = ()
    arrived_ids: tuple[str, ...] = ()
    edge_vehicle_counts: dict[str, int] = field(default_factory=dict)
    tls_states: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.av_ids = tuple(self.av_ids)
        self.cyclist_ids = tuple(self.cyclist_ids)
        self.collisions = tuple(self.collisions)
        self.departed_ids = tuple(self.departed_ids)
        self.arrived_ids = tuple(self.arrived_ids)

        if not self.av_ids and self.vehicles:
            self.av_ids = tuple(sorted(vid for vid, v in self.vehicles.items() if v.is_av))
        if not self.cyclist_ids and self.vehicles:
            self.cyclist_ids = tuple(
                sorted(vid for vid, v in self.vehicles.items() if v.vclass == "bicycle")
            )
        if not self.edge_vehicle_counts and self.vehicles:
            counts: dict[str, int] = {}
            for v in self.vehicles.values():
                if v.road_id:
                    counts[v.road_id] = counts.get(v.road_id, 0) + 1
            self.edge_vehicle_counts = counts


def compute_2d_ttc(
    p1: tuple[float, float],
    v1: tuple[float, float],
    p2: tuple[float, float],
    v2: tuple[float, float],
    radius_sum: float = 3.0,
    horizon: float = 5.0,
) -> float:
    """Compute continuous 2D time-to-collision (circle-entry time) within ``horizon``.

    Models two agents at ``p1``, ``p2`` with constant velocities ``v1``, ``v2`` as
    circles whose combined collision radius is ``radius_sum``.

    Returns:
        - ``0.0`` if already overlapping and closing in (or coincident within ``1e-6`` m).
        - Earliest contact time ``t_hit in [0.0, horizon]`` when closing in and predicted
          closest-approach distance is ``<= radius_sum``.
        - ``float(horizon)`` otherwise (not closing in, passing outside ``radius_sum``,
          or contact occurs beyond ``horizon``).
    """
    rx = float(p2[0]) - float(p1[0])
    ry = float(p2[1]) - float(p1[1])
    wx = float(v2[0]) - float(v1[0])
    wy = float(v2[1]) - float(v1[1])

    dist_sq = rx * rx + ry * ry
    if dist_sq <= 1e-12:
        return 0.0

    r_dot_w = rx * wx + ry * wy
    if r_dot_w >= 0.0:
        # Moving apart or parallel: distance is non-decreasing for t >= 0.
        return float(horizon)

    r_sq = float(radius_sum) * float(radius_sum)
    c = dist_sq - r_sq
    if c <= 0.0:
        # Already inside combined collision envelope and closing in.
        return 0.0

    a = wx * wx + wy * wy
    if a <= 1e-12:
        return float(horizon)

    b = 2.0 * r_dot_w
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        # Closest approach stays outside radius_sum.
        return float(horizon)

    t_hit = (-b - math.sqrt(disc)) / (2.0 * a)
    if t_hit < 0.0:
        return 0.0
    if t_hit <= horizon:
        return float(t_hit)
    return float(horizon)


def compute_obb_distance(v1: VehicleState, v2: VehicleState) -> float:
    """Compute exact 2D Euclidean surface-to-surface distance between two vehicle OBBs.

    Returns ``0.0`` if the two oriented bounding boxes touch or overlap; otherwise
    returns the exact minimum Euclidean distance in meters between their boundaries.
    Invariant to translation, rigid rotation, and argument order.
    """
    hl1 = 0.5 * max(0.0, float(v1.length))
    hw1 = 0.5 * max(0.0, float(v1.width))
    hl2 = 0.5 * max(0.0, float(v2.length))
    hw2 = 0.5 * max(0.0, float(v2.width))

    rad1 = math.radians(float(v1.angle_deg))
    u1x = math.sin(rad1)
    u1y = math.cos(rad1)
    n1x = -u1y
    n1y = u1x

    rad2 = math.radians(float(v2.angle_deg))
    u2x = math.sin(rad2)
    u2y = math.cos(rad2)
    n2x = -u2y
    n2y = u2x

    rx = float(v2.x) - float(v1.x)
    ry = float(v2.y) - float(v1.y)

    c12 = abs(u1x * u2x + u1y * u2y)
    s12 = abs(u1x * n2x + u1y * n2y)

    separated = (
        abs(rx * u1x + ry * u1y) > hl1 + hl2 * c12 + hw2 * s12
        or abs(rx * n1x + ry * n1y) > hw1 + hl2 * s12 + hw2 * c12
        or abs(rx * u2x + ry * u2y) > hl1 * c12 + hw1 * s12 + hl2
        or abs(rx * n2x + ry * n2y) > hl1 * s12 + hw1 * c12 + hw2
    )
    if not separated:
        return 0.0

    min_dist_sq = math.inf

    for sl in (-1.0, 1.0):
        for sw in (-1.0, 1.0):
            dx = rx + sl * hl2 * u2x + sw * hw2 * n2x
            dy = ry + sl * hl2 * u2y + sw * hw2 * n2y
            ex = max(0.0, abs(dx * u1x + dy * u1y) - hl1)
            ey = max(0.0, abs(dx * n1x + dy * n1y) - hw1)
            d_sq = ex * ex + ey * ey
            if d_sq < min_dist_sq:
                min_dist_sq = d_sq

    for sl in (-1.0, 1.0):
        for sw in (-1.0, 1.0):
            dx = -rx + sl * hl1 * u1x + sw * hw1 * n1x
            dy = -ry + sl * hl1 * u1y + sw * hw1 * n1y
            ex = max(0.0, abs(dx * u2x + dy * u2y) - hl2)
            ey = max(0.0, abs(dx * n2x + dy * n2y) - hw2)
            d_sq = ex * ex + ey * ey
            if d_sq < min_dist_sq:
                min_dist_sq = d_sq

    return math.sqrt(min_dist_sq)


def compute_obb_ttc(
    v1: VehicleState,
    v2: VehicleState,
    *,
    margin: float = 0.30,
    horizon: float = 5.0,
) -> float:
    """Compute exact continuous 2D swept OBB/SAT time-to-collision within ``horizon``.

    Models each vehicle as an oriented bounding box centered at ``(x, y)`` with
    heading unit vector ``u = (sin(angle), cos(angle))``, lateral unit vector
    ``n = (-cos(angle), sin(angle))``, and inflated half-extents
    ``(0.5 * length + margin / 2, 0.5 * width + margin / 2)`` moving at constant
    velocity ``(vx, vy)``.

    Uses the Separating Axis Theorem (SAT) over the 4 unit axes ``(u1, n1, u2, n2)``
    to intersect the per-axis overlap intervals with ``[0.0, horizon]``.

    Returns:
        - ``0.0`` if the inflated OBBs already overlap at ``t = 0`` and are closing in
          (``(p2 - p1) · (v2 - v1) < 0``) or coincident (``dist_sq <= 1e-12``).
        - Exact earliest contact time ``t_enter in (0.0, horizon]`` when the boxes
          first touch within ``horizon``.
        - ``float(horizon)`` otherwise (separated on at least one axis over
          ``[0.0, horizon]``, or overlapping at ``t = 0`` while moving apart / stationary).
    """
    h = max(0.0, float(horizon))
    half_margin = 0.5 * max(0.0, float(margin))

    hl1 = 0.5 * max(0.0, float(v1.length)) + half_margin
    hw1 = 0.5 * max(0.0, float(v1.width)) + half_margin
    hl2 = 0.5 * max(0.0, float(v2.length)) + half_margin
    hw2 = 0.5 * max(0.0, float(v2.width)) + half_margin

    rad1 = math.radians(float(v1.angle_deg))
    u1x = math.sin(rad1)
    u1y = math.cos(rad1)
    n1x = -u1y
    n1y = u1x

    rad2 = math.radians(float(v2.angle_deg))
    u2x = math.sin(rad2)
    u2y = math.cos(rad2)
    n2x = -u2y
    n2y = u2x

    v1x = float(v1.vx) if v1.vx is not None else float(v1.speed) * u1x
    v1y = float(v1.vy) if v1.vy is not None else float(v1.speed) * u1y
    v2x = float(v2.vx) if v2.vx is not None else float(v2.speed) * u2x
    v2y = float(v2.vy) if v2.vy is not None else float(v2.speed) * u2y

    rx = float(v2.x) - float(v1.x)
    ry = float(v2.y) - float(v1.y)
    wx = v2x - v1x
    wy = v2y - v1y

    c12 = abs(u1x * u2x + u1y * u2y)
    s12 = abs(u1x * n2x + u1y * n2y)

    t_enter = 0.0
    t_exit = h

    for ax, ay, r in (
        (u1x, u1y, hl1 + hl2 * c12 + hw2 * s12),
        (n1x, n1y, hw1 + hl2 * s12 + hw2 * c12),
        (u2x, u2y, hl1 * c12 + hw1 * s12 + hl2),
        (n2x, n2y, hl1 * s12 + hw1 * c12 + hw2),
    ):
        d0 = rx * ax + ry * ay
        dv = wx * ax + wy * ay
        if abs(dv) <= 1e-12:
            if abs(d0) > r:
                return h
            continue

        t0 = (-r - d0) / dv
        t1 = (r - d0) / dv
        if t0 > t1:
            t0, t1 = t1, t0

        if t0 > t_enter:
            t_enter = t0
        if t1 < t_exit:
            t_exit = t1
        if t_enter > t_exit:
            return h

    if t_enter <= 0.0:
        dist_sq = rx * rx + ry * ry
        if dist_sq <= 1e-12:
            return 0.0
        r_dot_w = rx * wx + ry * wy
        return 0.0 if r_dot_w < 0.0 else h

    return float(t_enter)


def is_forward_or_crossing_conflict(ego: VehicleState, other: VehicleState) -> bool:
    """Return True if ``other`` represents an active forward, oncoming, or crossing conflict.

    Filters out two non-conflict regimes that otherwise pollute AV TTC metrics & rewards:
    1. Nearly stationary queues: both ``ego.speed < 0.25`` and ``other.speed < 0.25`` m/s.
    2. Rear parallel followers / passed vehicles: ``other`` is strictly behind ``ego``
       (``rel_long < -0.5 * ego.length`` in ego heading frame) and aligned in heading
       (``cos_hdg > 0.7``).

    Invariant to translation and rigid rotation.
    """
    if float(ego.speed) < 0.25 and float(other.speed) < 0.25:
        return False

    rad_ego = math.radians(float(ego.angle_deg))
    hx_ego = math.sin(rad_ego)
    hy_ego = math.cos(rad_ego)

    rad_other = math.radians(float(other.angle_deg))
    hx_other = math.sin(rad_other)
    hy_other = math.cos(rad_other)

    dx = float(other.x) - float(ego.x)
    dy = float(other.y) - float(ego.y)
    rel_long = dx * hx_ego + dy * hy_ego
    cos_hdg = hx_ego * hx_other + hy_ego * hy_other

    if rel_long < -0.5 * max(0.0, float(ego.length)) and cos_hdg > 0.7:
        return False

    return True


def _direction_to_turn_intent(direction: str) -> tuple[float, float, float]:
    """Map SUMO link direction code to ``(turn_left, turn_straight, turn_right)`` one-hot."""
    d = str(direction).strip()
    if d in ("l", "L", "t"):
        return (1.0, 0.0, 0.0)
    if d in ("r", "R"):
        return (0.0, 0.0, 1.0)
    return (0.0, 1.0, 0.0)


def _connection_direction_between(
    net: Any,
    from_edge_id: str,
    to_edge_id: str,
    *,
    via_lane_id: str | None = None,
    via_road_id: str | None = None,
) -> str | None:
    """Return SUMO connection direction ('l'/'r'/'s'/'t'/...) from ``from_edge_id`` to ``to_edge_id``."""
    try:
        from_edge = net.getEdge(from_edge_id)
        to_edge = net.getEdge(to_edge_id)
    except Exception:
        return None
    conns = from_edge.getOutgoing().get(to_edge, ())
    if not conns:
        return None
    if via_lane_id:
        for c in conns:
            try:
                if str(c.getViaLaneID()) == via_lane_id:
                    return str(c.getDirection())
            except Exception:
                continue
    if via_road_id:
        prefix = f"{via_road_id}_"
        for c in conns:
            try:
                v_lane = str(c.getViaLaneID())
                if v_lane.startswith(prefix) or v_lane == via_road_id:
                    return str(c.getDirection())
            except Exception:
                continue
    try:
        return str(conns[0].getDirection())
    except Exception:
        return None


def _extract_next_turn_intent(
    conn: Any,
    vid: str,
    net: Any = None,
    *,
    route: Sequence[str] | None = None,
    route_index: int = -1,
    road_id: str = "",
    lane_id: str = "",
    is_in_junction: bool = False,
    rem_on_lane: float = 0.0,
    perception_range: float = 60.0,
) -> tuple[float, float, float]:
    """Extract route-aware turn intent, holding active turn direction while inside a junction."""
    if net is not None and route and 0 <= route_index < len(route):
        # Case 1: Vehicle is currently traversing an internal junction lane `:J_...`.
        # Match the active route transition (route[i] -> route[i+1]) via its internal lane/road ID
        # so left/right turn intent does NOT prematurely flip back to straight mid-junction.
        if is_in_junction or road_id.startswith(":"):
            candidate_pairs: list[tuple[str, str]] = []
            for idx in (route_index, route_index - 1, route_index + 1):
                if 0 <= idx < len(route) - 1:
                    candidate_pairs.append((str(route[idx]), str(route[idx + 1])))
            for fe_id, te_id in candidate_pairs:
                d_exact = _connection_direction_between(
                    net, fe_id, te_id, via_lane_id=lane_id or None, via_road_id=road_id or None
                )
                if d_exact is not None:
                    # Prefer exact via-lane/via-road match
                    try:
                        conns = net.getEdge(fe_id).getOutgoing().get(net.getEdge(te_id), ())
                        if any(
                            str(c.getViaLaneID()) == lane_id
                            or (road_id and str(c.getViaLaneID()).startswith(f"{road_id}_"))
                            for c in conns
                        ):
                            return _direction_to_turn_intent(d_exact)
                    except Exception:
                        pass
            if 0 <= route_index < len(route) - 1:
                d_cur = _connection_direction_between(
                    net, str(route[route_index]), str(route[route_index + 1])
                )
                if d_cur is not None:
                    return _direction_to_turn_intent(d_cur)
        else:
            # Case 2: Approaching along normal route edges. Walk forward along the vehicle's
            # actual route within perception_range and report the first turning connection or
            # true multi-arm passenger junction (skipping straight micro bike-crossing split stubs).
            dist_ahead = max(0.0, float(rem_on_lane))
            first_branch_dir: str | None = None
            for idx in range(route_index, len(route) - 1):
                if idx > route_index and dist_ahead > float(perception_range):
                    break
                fe_id = str(route[idx])
                te_id = str(route[idx + 1])
                d = _connection_direction_between(net, fe_id, te_id)
                if d is not None:
                    if d in ("l", "L", "r", "R", "t"):
                        return _direction_to_turn_intent(d)
                    try:
                        node = net.getEdge(fe_id).getToNode()
                        pass_in = sum(1 for e in node.getIncoming() if e.allows("passenger"))
                        pass_out = sum(1 for e in node.getOutgoing() if e.allows("passenger"))
                        if pass_in >= 2 or pass_out >= 2:
                            if first_branch_dir is None:
                                first_branch_dir = d
                            # Only commit to straight at a real passenger junction if no turn
                            # occurs immediately after a <5m micro-stub of the same cluster.
                            try:
                                te_len = float(net.getEdge(te_id).getLength())
                            except Exception:
                                te_len = 10.0
                            if te_len >= 5.0 or idx == len(route) - 2:
                                return _direction_to_turn_intent(d)
                    except Exception:
                        pass
                try:
                    dist_ahead += float(net.getEdge(te_id).getLength())
                except Exception:
                    break
            if first_branch_dir is not None:
                return _direction_to_turn_intent(first_branch_dir)
            return (0.0, 1.0, 0.0)

    # Fallback when net/route is unavailable (e.g., synthetic mock tests)
    try:
        next_links = conn.vehicle.getNextLinks(vid)
    except Exception:
        return (0.0, 1.0, 0.0)
    if not next_links:
        return (0.0, 1.0, 0.0)

    if net is not None:
        for link in next_links:
            if len(link) <= 6:
                continue
            to_lane = str(link[0])
            direction = str(link[6])
            to_edge_id = to_lane.rsplit("_", 1)[0] if "_" in to_lane else to_lane
            try:
                from_node = net.getEdge(to_edge_id).getFromNode()
            except Exception:
                from_node = None
            if from_node is not None and (
                len(from_node.getIncoming()) > 1 or len(from_node.getOutgoing()) > 1
            ):
                return _direction_to_turn_intent(direction)

    first = next_links[0]
    if len(first) > 6:
        return _direction_to_turn_intent(str(first[6]))
    return (0.0, 1.0, 0.0)


def _infer_vclass_from_type(vtype: str, cyclist_vclass: str) -> str:
    lower = vtype.lower()
    if any(token in lower for token in ("bike", "bicycle", "cyclist")):
        return cyclist_vclass
    return "passenger" if lower else ""


def _edge_length(conn: Any, net: Any, edge_id: str, cache: dict[str, float]) -> float:
    if edge_id in cache:
        return cache[edge_id]
    length = 0.0
    if net is not None:
        try:
            length = float(net.getEdge(edge_id).getLength())
        except Exception:
            length = 0.0
    if length <= 0.0:
        try:
            length = float(conn.lane.getLength(f"{edge_id}_0"))
        except Exception:
            length = 0.0
    cache[edge_id] = length
    return length


def _dist_to_upcoming_junction(
    road_id: str,
    lane_pos: float,
    lane_length: float,
    route: Sequence[str],
    route_index: int,
    net: Any,
    perception_range: float,
) -> float:
    if road_id.startswith(":"):
        return 0.0

    remaining = max(0.0, lane_length - lane_pos)
    if net is None or not road_id:
        return min(remaining, perception_range)

    try:
        edge = net.getEdge(road_id)
    except Exception:
        return min(remaining, perception_range)

    def _is_conflict_junction(node: Any) -> bool:
        if node is None:
            return False
        ntype = str(node.getType())
        if ntype == "dead_end":
            return False
        if ntype == "traffic_light":
            return True
        return len(node.getIncoming()) > 1 or len(node.getOutgoing()) > 1

    if _is_conflict_junction(edge.getToNode()):
        return min(remaining, perception_range)

    dist = remaining
    if route and 0 <= route_index < len(route):
        for next_edge_id in route[route_index + 1 :]:
            if dist >= perception_range:
                return float(perception_range)
            try:
                next_edge = net.getEdge(next_edge_id)
            except Exception:
                break
            dist += float(next_edge.getLength())
            if _is_conflict_junction(next_edge.getToNode()):
                return min(dist, perception_range)

    return min(dist, perception_range)


def _route_suffix_lengths(
    conn: Any,
    net: Any,
    route: tuple[str, ...],
    edge_len_cache: dict[str, float],
    suffix_cache: dict[tuple[str, ...], tuple[float, ...]],
) -> tuple[float, ...]:
    cached = suffix_cache.get(route)
    if cached is not None:
        return cached
    n = len(route)
    suf = [0.0] * (n + 1)
    acc = 0.0
    for k in range(n - 1, -1, -1):
        acc += _edge_length(conn, net, route[k], edge_len_cache)
        suf[k] = acc
    out = tuple(suf)
    suffix_cache[route] = out
    return out


def collect_snapshot(
    conn: Any,
    av_ids: Sequence[str],
    cyclist_vclass: str = "bicycle",
    net: Any = None,
    *,
    perception_range: float = 60.0,
    monitored_edges: Sequence[str] | None = None,
    vclass_cache: dict[str, str] | None = None,
    route_cache: dict[str, tuple[str, ...]] | None = None,
) -> SimSnapshot:
    """Collect a pure-Python ``SimSnapshot`` from an active ``traci``/``libsumo`` connection."""
    sim_time = float(conn.simulation.getTime())
    departed_ids = tuple(str(v) for v in conn.simulation.getDepartedIDList())
    arrived_ids = tuple(str(v) for v in conn.simulation.getArrivedIDList())
    active_ids = tuple(str(v) for v in conn.vehicle.getIDList())

    av_id_tuple = tuple(str(a) for a in av_ids)
    av_id_set = set(av_id_tuple)

    edge_len_cache: dict[str, float] = {}
    route_suffix_cache: dict[tuple[str, ...], tuple[float, ...]] = {}
    vehicles: dict[str, VehicleState] = {}
    cyclist_ids_list: list[str] = []
    edge_counts: dict[str, int] = {str(e): 0 for e in (monitored_edges or ())}

    for vid in active_ids:
        is_av = vid in av_id_set
        pos = conn.vehicle.getPosition(vid)
        front_x, front_y = float(pos[0]), float(pos[1])
        speed = float(conn.vehicle.getSpeed(vid))
        angle_deg = float(conn.vehicle.getAngle(vid))
        rad = math.radians(angle_deg)
        hx = math.sin(rad)
        hy = math.cos(rad)
        vx = speed * hx
        vy = speed * hy
        raw_accel = float(conn.vehicle.getAcceleration(vid))
        if not math.isfinite(raw_accel):
            accel = 0.0
        else:
            # Clamp to physical bounds to protect against Unity MoveToXY teleport spikes.
            accel = max(-6.0, min(4.0, raw_accel))
        if vclass_cache is not None and vid in vclass_cache:
            vclass = vclass_cache[vid]
        else:
            vclass = str(conn.vehicle.getVehicleClass(vid))
            if vclass_cache is not None:
                vclass_cache[vid] = vclass

        road_id = str(conn.vehicle.getRoadID(vid))
        lane_id = str(conn.vehicle.getLaneID(vid))
        lane_index = int(conn.vehicle.getLaneIndex(vid))
        lane_pos = float(conn.vehicle.getLanePosition(vid))
        dist_traveled = max(0.0, float(conn.vehicle.getDistance(vid))) if is_av else 0.0
        length = float(conn.vehicle.getLength(vid))
        width = float(conn.vehicle.getWidth(vid))
        max_speed = float(conn.vehicle.getMaxSpeed(vid))
        allowed_speed = max_speed
        try:
            raw_allowed = float(conn.vehicle.getAllowedSpeed(vid))
            if math.isfinite(raw_allowed) and raw_allowed > 0.0:
                allowed_speed = raw_allowed
        except Exception:
            allowed_speed = max_speed
        is_in_junction = road_id.startswith(":")

        # SUMO getPosition() returns the front bumper center; shift backward along the
        # unit heading (sin(rad), cos(rad)) by 0.5 * length to get the geometric center.
        x = front_x - 0.5 * length * hx
        y = front_y - 0.5 * length * hy

        num_lanes = 1
        lane_length = 1.0
        if net is not None and road_id and not is_in_junction:
            try:
                edge = net.getEdge(road_id)
                if is_av:
                    num_lanes = int(edge.getLaneNumber())
                lane_length = max(1e-3, float(edge.getLength()))
                edge_len_cache[road_id] = lane_length
            except Exception:
                num_lanes = 1
                lane_length = 1.0
        else:
            if lane_id:
                try:
                    lane_length = max(1e-3, float(conn.lane.getLength(lane_id)))
                except Exception:
                    lane_length = 1.0
            if is_av and road_id and not is_in_junction:
                try:
                    num_lanes = max(1, int(conn.edge.getLaneNumber(road_id)))
                except Exception:
                    num_lanes = 1

        route: tuple[str, ...] = ()
        route_idx = 0
        if route_cache is not None and vid in route_cache:
            route = route_cache[vid]
            try:
                route_idx = int(conn.vehicle.getRouteIndex(vid))
            except Exception:
                route_idx = 0
        else:
            try:
                route = tuple(str(e) for e in conn.vehicle.getRoute(vid))
                route_idx = int(conn.vehicle.getRouteIndex(vid))
                if route_cache is not None and route:
                    route_cache[vid] = route
            except Exception:
                route = ()
                route_idx = 0

        rem_on_lane = max(0.0, lane_length - lane_pos)
        if route:
            suf = _route_suffix_lengths(conn, net, route, edge_len_cache, route_suffix_cache)
            total_route_len = suf[0]
            if is_av and total_route_len > 1e-3:
                if dist_traveled > 0.0:
                    route_progress = min(max(dist_traveled / total_route_len, 0.0), 1.0)
                else:
                    clamped_idx = max(0, min(route_idx, len(route)))
                    completed = (total_route_len - suf[clamped_idx]) + (
                        0.0 if is_in_junction else lane_pos
                    )
                    route_progress = min(max(completed / total_route_len, 0.0), 1.0)
            else:
                route_progress = 0.0

            if 0 <= route_idx < len(route):
                remaining_distance = rem_on_lane + suf[route_idx + 1]
            else:
                remaining_distance = max(0.0, total_route_len - dist_traveled)
        else:
            route_progress = 0.0
            remaining_distance = rem_on_lane

        if is_av:
            next_turn_intent = _extract_next_turn_intent(
                conn,
                vid,
                net=net,
                route=route,
                route_index=route_idx,
                road_id=road_id,
                lane_id=lane_id,
                is_in_junction=is_in_junction,
                rem_on_lane=rem_on_lane,
                perception_range=perception_range,
            )

            leader_gap = float(perception_range)
            try:
                leader_info = conn.vehicle.getLeader(vid, float(perception_range))
            except Exception:
                leader_info = None
            if leader_info is not None and len(leader_info) >= 2:
                leader_id = str(leader_info[0]) if leader_info[0] is not None else ""
                raw_gap = float(leader_info[1])
                if leader_id and math.isfinite(raw_gap) and raw_gap >= 0.0:
                    leader_gap = raw_gap

            dist_to_junction = _dist_to_upcoming_junction(
                road_id=road_id,
                lane_pos=lane_pos,
                lane_length=lane_length,
                route=route,
                route_index=route_idx,
                net=net,
                perception_range=perception_range,
            )
        else:
            next_turn_intent = (0.0, 1.0, 0.0)
            leader_gap = float(perception_range)
            dist_to_junction = float(perception_range)

        tls_dist = float(perception_range)
        tls_state = ""
        tls_is_green_or_none = True
        if is_av or vclass == cyclist_vclass:
            try:
                next_tls = conn.vehicle.getNextTLS(vid)
            except Exception:
                next_tls = ()
            if next_tls:
                _, _, raw_dist, raw_state = next_tls[0]
                tls_dist = max(0.0, float(raw_dist))
                tls_state = str(raw_state)
                tls_is_green_or_none = (tls_dist > perception_range) or (
                    tls_state in _GREEN_OR_OFF_TLS_STATES
                )

        if vclass == cyclist_vclass:
            cyclist_ids_list.append(vid)

        if road_id:
            edge_counts[road_id] = edge_counts.get(road_id, 0) + 1

        vehicles[vid] = VehicleState(
            veh_id=vid,
            x=x,
            y=y,
            speed=speed,
            angle_deg=angle_deg,
            vx=vx,
            vy=vy,
            accel=accel,
            vclass=vclass,
            is_av=is_av,
            road_id=road_id,
            lane_id=lane_id,
            lane_index=lane_index,
            num_lanes=num_lanes,
            lane_pos=lane_pos,
            lane_length=lane_length,
            route_progress=route_progress,
            distance_traveled=dist_traveled,
            dist_to_junction=dist_to_junction,
            is_in_junction=is_in_junction,
            tls_dist=tls_dist,
            tls_state=tls_state,
            tls_is_green_or_none=tls_is_green_or_none,
            length=length,
            width=width,
            max_speed=max_speed,
            remaining_distance=remaining_distance,
            next_turn_intent=next_turn_intent,
            leader_gap=leader_gap,
            allowed_speed=allowed_speed,
            route=route,
            route_index=route_idx,
        )

    tls_states: dict[str, tuple[float, float]] = {}
    tls_api = getattr(conn, "trafficlight", None)
    if tls_api is not None:
        try:
            tls_ids = sorted(str(tid) for tid in tls_api.getIDList())
        except Exception:
            tls_ids = []
        for tls_id in tls_ids:
            try:
                ryg_state = str(tls_api.getRedYellowGreenState(tls_id))
                green_count = sum(1 for ch in ryg_state if ch in ("G", "g"))
                green_ratio = float(green_count) / float(max(1, len(ryg_state)))
                next_switch = float(tls_api.getNextSwitch(tls_id))
                norm_rem_phase = max(0.0, min(1.0, (next_switch - sim_time) / 45.0))
                tls_states[tls_id] = (green_ratio, norm_rem_phase)
            except Exception:
                continue

    collisions: list[CollisionRecord] = []
    try:
        raw_collisions = conn.simulation.getCollisions()
    except Exception:
        raw_collisions = ()

    for col in raw_collisions:
        collider = str(getattr(col, "collider", ""))
        victim = str(getattr(col, "victim", ""))
        collider_type = str(getattr(col, "colliderType", ""))
        victim_type = str(getattr(col, "victimType", ""))

        if collider in vehicles:
            collider_vclass = vehicles[collider].vclass
        elif vclass_cache is not None and collider in vclass_cache:
            collider_vclass = vclass_cache[collider]
        else:
            collider_vclass = _infer_vclass_from_type(collider_type, cyclist_vclass)

        if victim in vehicles:
            victim_vclass = vehicles[victim].vclass
        elif vclass_cache is not None and victim in vclass_cache:
            victim_vclass = vclass_cache[victim]
        else:
            victim_vclass = _infer_vclass_from_type(victim_type, cyclist_vclass)

        collisions.append(
            CollisionRecord(
                collider=collider,
                victim=victim,
                collider_vclass=collider_vclass,
                victim_vclass=victim_vclass,
                collider_type=collider_type,
                victim_type=victim_type,
                lane_id=str(getattr(col, "lane", "")),
                pos=float(getattr(col, "pos", 0.0)),
                collision_type=str(getattr(col, "type", "")),
            )
        )

    return SimSnapshot(
        sim_time=sim_time,
        vehicles=vehicles,
        av_ids=av_id_tuple,
        cyclist_ids=tuple(sorted(cyclist_ids_list)),
        collisions=tuple(collisions),
        departed_ids=departed_ids,
        arrived_ids=arrived_ids,
        edge_vehicle_counts=edge_counts,
        tls_states=tls_states,
    )


class ObservationBuilder:
    """Builds fixed-size ego-centric local observations and zone-relative global CTDE states.

    - Local ``obs`` (53 dims with defaults) is 100% ego-centric relative with ZERO
      absolute map ``(x, y)`` coordinates, guaranteeing translation & rotation invariance
      for zero-shot cross-intersection transfer.
    - Global ``state`` (228 dims with defaults) encodes fixed-capacity AV (12x6),
      cyclist (6x6), HDV (20x5), and TLS phase (10x2) slots strictly relative to
      ``zone_center_xy``.
    - Cyclists are identified uniformly by ``vClass == config.cyclist_vclass`` (``"bicycle"``),
      ensuring zero-change compatibility between offline proxy ``bike`` flows and online
      Unity VR ``Playerbike`` (``player_bike`` driven via ``MoveToXY``).
    """

    BASE_EGO_FEATURES: int = 6
    TURN_INTENT_FEATURES: int = 3  # [turn_left, turn_straight, turn_right]
    TLS_FEATURES: int = 2          # [min(tls_dist / R, 1.0), tls_is_green_or_none]
    CYCLIST_FEATURES: int = 6
    VEHICLE_FEATURES: int = 6
    NEIGHBOR_KINEMATIC_EXTRA_FEATURES: int = 3  # [cos_dtheta, sin_dtheta, clip(accel/5.0, -1, 1)]
    GLOBAL_AV_FEATURES: int = 6
    GLOBAL_CYCLIST_FEATURES: int = 6
    GLOBAL_HDV_FEATURES: int = 5   # [exists, (x - cx)/scale, (y - cy)/scale, vx/15.0, vy/15.0]
    GLOBAL_TLS_FEATURES: int = 2   # [green_ratio, norm_remaining_phase]

    def __init__(self, config: ObservationConfig) -> None:
        self.config = config

    @property
    def ego_dim(self) -> int:
        return (
            self.BASE_EGO_FEATURES
            + (self.TURN_INTENT_FEATURES if self.config.include_turn_intent else 0)
            + (self.TLS_FEATURES if self.config.include_tls_features else 0)
        )

    @property
    def cyclist_slot_dim(self) -> int:
        extra = (
            self.NEIGHBOR_KINEMATIC_EXTRA_FEATURES
            if self.config.include_neighbor_heading_accel
            else 0
        )
        return self.CYCLIST_FEATURES + extra

    @property
    def vehicle_slot_dim(self) -> int:
        extra = (
            self.NEIGHBOR_KINEMATIC_EXTRA_FEATURES
            if self.config.include_neighbor_heading_accel
            else 0
        )
        return self.VEHICLE_FEATURES + extra

    @property
    def obs_dim(self) -> int:
        """Local per-AV observation dimension (53 in v1 defaults; 92 in v2 defaults)."""
        return (
            self.ego_dim
            + self.config.max_cyclists * self.cyclist_slot_dim
            + self.config.max_vehicles * self.vehicle_slot_dim
        )

    @property
    def state_dim(self) -> int:
        """Fixed-capacity global CTDE state dimension invariant across easy/medium/hard (228 default)."""
        return (
            self.config.max_global_avs * self.GLOBAL_AV_FEATURES
            + self.config.max_global_cyclists * self.GLOBAL_CYCLIST_FEATURES
            + self.config.max_global_hdvs * self.GLOBAL_HDV_FEATURES
            + self.config.max_global_tls * self.GLOBAL_TLS_FEATURES
        )

    def build_obs(
        self,
        snapshot: SimSnapshot,
        agent_id: str,
        *,
        _prepared_occluders: tuple[PreparedOccluder, ...] | None = None,
    ) -> np.ndarray:
        """Build 100% ego-centric relative local observation for ``agent_id``.

        Returns a zero vector of shape ``(obs_dim,)`` if ``agent_id`` is not currently
        present in ``snapshot.vehicles`` (e.g., waiting for staggered departure or finished).
        """
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        ego = snapshot.vehicles.get(agent_id)
        if ego is None:
            return obs

        r_range = max(float(self.config.perception_range), 1e-6)
        max_spd = max(float(self.config.max_speed), 1e-6)
        max_rem_dist = max(float(self.config.max_remaining_dist_m), 1e-6)
        ttc_h = max(float(self.config.ttc_horizon), 1e-6)

        norm_lane_idx = (
            float(ego.lane_index) / float(ego.num_lanes - 1) if ego.num_lanes > 1 else 0.0
        )

        # Ego features (6 base + 3 optional turn intent + 2 optional TLS) — strictly ego-relative!
        obs[0] = _clamp(ego.speed / max_spd, 0.0, 1.5)
        obs[1] = _clamp(ego.accel / 5.0, -1.0, 1.0)
        obs[2] = _clamp(float(ego.remaining_distance) / max_rem_dist, 0.0, 1.0)
        obs[3] = _clamp(norm_lane_idx, 0.0, 1.0)
        obs[4] = _clamp(ego.dist_to_junction / r_range, 0.0, 1.0)
        obs[5] = 1.0 if ego.is_in_junction else 0.0

        offset = self.BASE_EGO_FEATURES
        if self.config.include_turn_intent:
            tl, ts, tr = ego.next_turn_intent
            obs[offset + 0] = float(tl)
            obs[offset + 1] = float(ts)
            obs[offset + 2] = float(tr)
            offset += self.TURN_INTENT_FEATURES
        if self.config.include_tls_features:
            obs[offset] = _clamp(ego.tls_dist / r_range, 0.0, 1.0)
            obs[offset + 1] = 1.0 if ego.tls_is_green_or_none else 0.0
            offset += self.TLS_FEATURES

        # Ego heading frame basis vectors:
        # SUMO angle_deg: 0 = North (+y), 90 = East (+x), clockwise.
        rad = math.radians(ego.angle_deg)
        fx = math.sin(rad)
        fy = math.cos(rad)
        lx = -fy
        ly = fx

        ego_vx = float(ego.vx) if ego.vx is not None else ego.speed * fx
        ego_vy = float(ego.vy) if ego.vy is not None else ego.speed * fy

        cyclist_candidates: list[tuple[float, str, VehicleState, float]] = []
        vehicle_candidates: list[tuple[float, str, VehicleState]] = []
        prepared_occ: tuple[PreparedOccluder, ...] = ()
        if self.config.cyclist_los_occlusion:
            prepared_occ = (
                prepare_occluders(
                    snapshot.vehicles.values(),
                    cyclist_vclass=self.config.cyclist_vclass,
                )
                if _prepared_occluders is None
                else _prepared_occluders
            )

        r_sq = r_range * r_range
        ego_x = ego.x
        ego_y = ego.y
        cyc_vclass = self.config.cyclist_vclass
        for vid, other in snapshot.vehicles.items():
            if vid == agent_id:
                continue
            dx = other.x - ego_x
            dy = other.y - ego_y
            if dx * dx + dy * dy > r_sq:
                continue
            dist = math.hypot(dx, dy)
            if other.vclass == cyc_vclass:
                vis_ratio_val = 1.0
                if self.config.cyclist_los_occlusion:
                    vis = compute_cyclist_visibility_prepared(
                        ego,
                        other,
                        prepared_occ,
                        perception_range=r_range,
                        min_vis_ratio=self.config.los_min_vis_ratio,
                        num_rays=self.config.los_num_rays,
                    )
                    if not vis.visible:
                        continue
                    vis_ratio_val = float(vis.vis_ratio)
                cyclist_candidates.append((dist, vid, other, vis_ratio_val))
            else:
                vehicle_candidates.append((dist, vid, other))

        cyclist_candidates.sort(key=lambda item: (item[0], item[1]))
        vehicle_candidates.sort(key=lambda item: (item[0], item[1]))

        cyc_stride = self.cyclist_slot_dim
        veh_stride = self.vehicle_slot_dim
        include_extra = self.config.include_neighbor_heading_accel

        # Top-Kc nearest visible cyclists: 6 dims in v1, 9 dims in v2 (+ cos_dtheta, sin_dtheta, accel/5.0)
        for slot_idx, (_, _, cyc, vis_ratio_val) in enumerate(
            cyclist_candidates[: self.config.max_cyclists]
        ):
            dx = cyc.x - ego.x
            dy = cyc.y - ego.y
            cyc_vx = float(cyc.vx) if cyc.vx is not None else 0.0
            cyc_vy = float(cyc.vy) if cyc.vy is not None else 0.0
            dvx = cyc_vx - ego_vx
            dvy = cyc_vy - ego_vy

            rel_long = dx * fx + dy * fy
            rel_lat = dx * lx + dy * ly
            rel_vlong = dvx * fx + dvy * fy
            rel_vlat = dvx * lx + dvy * ly

            ttc = compute_obb_ttc(
                ego,
                cyc,
                margin=self.config.ttc_margin,
                horizon=ttc_h,
            )

            base = offset + slot_idx * cyc_stride
            obs[base + 0] = vis_ratio_val
            obs[base + 1] = rel_long / r_range
            obs[base + 2] = rel_lat / r_range
            obs[base + 3] = rel_vlong / 15.0
            obs[base + 4] = rel_vlat / 15.0
            obs[base + 5] = min(ttc / ttc_h, 1.0)
            if include_extra:
                o_rad = math.radians(float(cyc.angle_deg))
                ofx = math.sin(o_rad)
                ofy = math.cos(o_rad)
                obs[base + 6] = ofx * fx + ofy * fy
                obs[base + 7] = ofx * lx + ofy * ly
                obs[base + 8] = _clamp(cyc.accel / 5.0, -1.0, 1.0)

        offset += self.config.max_cyclists * cyc_stride

        # Top-Kv nearest other vehicles: 6 dims in v1, 9 dims in v2 (+ cos_dtheta, sin_dtheta, accel/5.0)
        for slot_idx, (_, _, veh) in enumerate(vehicle_candidates[: self.config.max_vehicles]):
            dx = veh.x - ego.x
            dy = veh.y - ego.y
            veh_vx = float(veh.vx) if veh.vx is not None else 0.0
            veh_vy = float(veh.vy) if veh.vy is not None else 0.0
            dvx = veh_vx - ego_vx
            dvy = veh_vy - ego_vy

            rel_long = dx * fx + dy * fy
            rel_lat = dx * lx + dy * ly
            rel_vlong = dvx * fx + dvy * fy
            rel_vlat = dvx * lx + dvy * ly

            base = offset + slot_idx * veh_stride
            obs[base + 0] = 1.0
            obs[base + 1] = rel_long / r_range
            obs[base + 2] = rel_lat / r_range
            obs[base + 3] = rel_vlong / 15.0
            obs[base + 4] = rel_vlat / 15.0
            obs[base + 5] = 1.0 if veh.is_av else 0.0
            if include_extra:
                o_rad = math.radians(float(veh.angle_deg))
                ofx = math.sin(o_rad)
                ofy = math.cos(o_rad)
                obs[base + 6] = ofx * fx + ofy * fy
                obs[base + 7] = ofx * lx + ofy * ly
                obs[base + 8] = _clamp(veh.accel / 5.0, -1.0, 1.0)

        return obs

    def build_all_obs(
        self, snapshot: SimSnapshot, agent_ids: Sequence[str]
    ) -> dict[str, np.ndarray]:
        """Build local observations for all specified ``agent_ids``."""
        prepared_occ: tuple[PreparedOccluder, ...] | None = None
        if self.config.cyclist_los_occlusion and snapshot.vehicles:
            prepared_occ = prepare_occluders(
                snapshot.vehicles.values(),
                cyclist_vclass=self.config.cyclist_vclass,
            )
        return {
            aid: self.build_obs(snapshot, aid, _prepared_occluders=prepared_occ)
            for aid in agent_ids
        }

    def build_state(
        self,
        snapshot: SimSnapshot,
        zone_center_xy: tuple[float, float],
        *,
        av_ids: Sequence[str] | None = None,
        cyclist_ids: Sequence[str] | None = None,
        hdv_ids: Sequence[str] | None = None,
        scale: float | None = None,
    ) -> np.ndarray:
        """Build zone-center-relative global CTDE state vector of shape ``(state_dim,)``.

        Encodes fixed-capacity slots (228 dims default):
        - ``max_global_avs`` (12) AV slots x 6:
          ``[exists, (x - cx)/scale, (y - cy)/scale, vx/15.0, vy/15.0, speed/15.0]``
        - ``max_global_cyclists`` (6) cyclist slots x 6:
          ``[exists, (x - cx)/scale, (y - cy)/scale, vx/15.0, vy/15.0, speed/15.0]``
        - ``max_global_hdvs`` (20) HDV slots x 5 (sorted by distance to ``zone_center_xy``):
          ``[exists, (x - cx)/scale, (y - cy)/scale, vx/15.0, vy/15.0]``
        - ``max_global_tls`` (10) TLS phase slots x 2 (sorted by TLS ID):
          ``[green_ratio, norm_remaining_phase]``
        """
        state = np.zeros(self.state_dim, dtype=np.float32)
        cx, cy = float(zone_center_xy[0]), float(zone_center_xy[1])
        pos_scale = max(float(self.config.global_state_scale if scale is None else scale), 1e-6)

        ordered_avs: Sequence[str]
        if av_ids is not None:
            ordered_avs = av_ids
        elif snapshot.av_ids:
            ordered_avs = snapshot.av_ids
        else:
            ordered_avs = sorted(vid for vid, v in snapshot.vehicles.items() if v.is_av)

        for slot_idx, aid in enumerate(ordered_avs[: self.config.max_global_avs]):
            veh = snapshot.vehicles.get(aid)
            if veh is None:
                continue
            vx = float(veh.vx) if veh.vx is not None else 0.0
            vy = float(veh.vy) if veh.vy is not None else 0.0
            base = slot_idx * self.GLOBAL_AV_FEATURES
            state[base + 0] = 1.0
            state[base + 1] = (veh.x - cx) / pos_scale
            state[base + 2] = (veh.y - cy) / pos_scale
            state[base + 3] = vx / 15.0
            state[base + 4] = vy / 15.0
            state[base + 5] = veh.speed / 15.0

        cyc_offset = self.config.max_global_avs * self.GLOBAL_AV_FEATURES

        if cyclist_ids is not None:
            ordered_cyclists: list[str] = list(cyclist_ids)
        else:
            # Preserve any explicit snapshot.cyclist_ids order, then include any remaining matching cyclists.
            seen: set[str] = set()
            ordered_cyclists = []
            for cid in snapshot.cyclist_ids:
                veh = snapshot.vehicles.get(cid)
                if veh is not None and veh.vclass == self.config.cyclist_vclass:
                    ordered_cyclists.append(cid)
                    seen.add(cid)
            for vid in sorted(snapshot.vehicles):
                if vid not in seen and snapshot.vehicles[vid].vclass == self.config.cyclist_vclass:
                    ordered_cyclists.append(vid)
                    seen.add(vid)

        for slot_idx, cid in enumerate(ordered_cyclists[: self.config.max_global_cyclists]):
            cyc = snapshot.vehicles.get(cid)
            if cyc is None:
                continue
            vx = float(cyc.vx) if cyc.vx is not None else 0.0
            vy = float(cyc.vy) if cyc.vy is not None else 0.0
            base = cyc_offset + slot_idx * self.GLOBAL_CYCLIST_FEATURES
            state[base + 0] = 1.0
            state[base + 1] = (cyc.x - cx) / pos_scale
            state[base + 2] = (cyc.y - cy) / pos_scale
            state[base + 3] = vx / 15.0
            state[base + 4] = vy / 15.0
            state[base + 5] = cyc.speed / 15.0

        hdv_offset = cyc_offset + self.config.max_global_cyclists * self.GLOBAL_CYCLIST_FEATURES
        if hdv_ids is not None:
            ordered_hdvs: list[str] = list(hdv_ids)
        else:
            av_id_set = set(ordered_avs) | {
                vid for vid, v in snapshot.vehicles.items() if v.is_av
            }
            cyclist_id_set = set(ordered_cyclists) | {
                vid
                for vid, v in snapshot.vehicles.items()
                if v.vclass == self.config.cyclist_vclass
            }
            hdv_candidates = [
                (math.hypot(veh.x - cx, veh.y - cy), vid)
                for vid, veh in snapshot.vehicles.items()
                if vid not in av_id_set and vid not in cyclist_id_set
            ]
            hdv_candidates.sort(key=lambda item: (item[0], item[1]))
            ordered_hdvs = [vid for _, vid in hdv_candidates]

        for slot_idx, hid in enumerate(ordered_hdvs[: self.config.max_global_hdvs]):
            hdv = snapshot.vehicles.get(hid)
            if hdv is None:
                continue
            vx = float(hdv.vx) if hdv.vx is not None else 0.0
            vy = float(hdv.vy) if hdv.vy is not None else 0.0
            base = hdv_offset + slot_idx * self.GLOBAL_HDV_FEATURES
            state[base + 0] = 1.0
            state[base + 1] = (hdv.x - cx) / pos_scale
            state[base + 2] = (hdv.y - cy) / pos_scale
            state[base + 3] = vx / 15.0
            state[base + 4] = vy / 15.0

        tls_offset = hdv_offset + self.config.max_global_hdvs * self.GLOBAL_HDV_FEATURES
        for slot_idx, tls_id in enumerate(sorted(snapshot.tls_states)[: self.config.max_global_tls]):
            green_ratio, norm_rem_phase = snapshot.tls_states[tls_id]
            base = tls_offset + slot_idx * self.GLOBAL_TLS_FEATURES
            state[base + 0] = np.clip(float(green_ratio), 0.0, 1.0)
            state[base + 1] = np.clip(float(norm_rem_phase), 0.0, 1.0)

        return state
