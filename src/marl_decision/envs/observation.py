"""Fixed-length pure-relative observation builder, CTDE state builder, and snapshot collector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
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
VALID_OBS_VERSIONS: tuple[str, ...] = ("legacy", "m1_row", "m1_rel", "m1_row_rel")
VALID_CYCLIST_SLOT_ORDERS: tuple[str, ...] = ("nearest", "relevance")
EGO_ROW_FEATURE_DIM: int = 15
CYC_ROW_FEATURE_DIM: int = 9


def _validate_cyclist_slot_order(order: Any) -> str:
    normalized = str(order).strip().lower()
    if normalized not in VALID_CYCLIST_SLOT_ORDERS:
        raise ValueError(
            f"Unsupported cyclist_slot_order '{order}'. "
            f"Expected one of {VALID_CYCLIST_SLOT_ORDERS}."
        )
    return normalized


def _validate_shield_max_cyclists(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(
            f"shield_max_cyclists must be a positive int or None, got bool {val!r}."
        )
    if isinstance(val, float) and (not math.isfinite(val) or val != math.trunc(val)):
        raise ValueError(
            f"shield_max_cyclists must be a positive int or None, got {val!r}."
        )
    parsed = int(val)
    if parsed <= 0:
        raise ValueError(
            f"shield_max_cyclists must be > 0 or None, got {val!r}."
        )
    return parsed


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
    row_features: bool = False
    cyclist_slot_order: str = "nearest"
    shield_cyclist_slot_order: str = "nearest"
    shield_max_cyclists: int | None = None

    def __post_init__(self) -> None:
        self.row_features = bool(self.row_features)
        self.cyclist_slot_order = _validate_cyclist_slot_order(self.cyclist_slot_order)
        self.shield_cyclist_slot_order = _validate_cyclist_slot_order(
            self.shield_cyclist_slot_order
        )
        self.shield_max_cyclists = _validate_shield_max_cyclists(self.shield_max_cyclists)

    @property
    def resolved_shield_max_cyclists(self) -> int:
        return (
            self.max_cyclists
            if self.shield_max_cyclists is None
            else int(self.shield_max_cyclists)
        )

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
            row_features=bool(obs_cfg.get("row_features", False)),
            cyclist_slot_order=_validate_cyclist_slot_order(
                obs_cfg.get("cyclist_slot_order", "nearest")
            ),
            shield_cyclist_slot_order=_validate_cyclist_slot_order(
                obs_cfg.get("shield_cyclist_slot_order", "nearest")
            ),
            shield_max_cyclists=_validate_shield_max_cyclists(
                obs_cfg.get("shield_max_cyclists", None)
            ),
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


@dataclass(slots=True)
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
    _ux: float = field(default=0.0, init=False, repr=False)
    _uy: float = field(default=1.0, init=False, repr=False)
    _hl: float = field(default=2.25, init=False, repr=False)
    _hw: float = field(default=0.9, init=False, repr=False)
    _radius: float = field(default=2.4233241632105268, init=False, repr=False)
    _leader_id: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        rad = math.radians(float(self.angle_deg))
        ux = math.sin(rad)
        uy = math.cos(rad)
        hl = 0.5 * max(0.0, float(self.length))
        hw = 0.5 * max(0.0, float(self.width))
        self._ux = ux
        self._uy = uy
        self._hl = hl
        self._hw = hw
        self._radius = math.hypot(hl, hw)
        self._leader_id = None
        if self.vx is None:
            self.vx = float(self.speed) * ux
        else:
            self.vx = float(self.vx)
        if self.vy is None:
            self.vy = float(self.speed) * uy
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


@dataclass(slots=True)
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
    tls_link_states: dict[str, str] = field(default_factory=dict)
    _av_ttc_cache: dict[tuple[float, float], dict[str, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    _cyc_vis_cache: dict[tuple[float, float, int, str], dict[tuple[str, str], bool]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self._av_ttc_cache = {}
        self._cyc_vis_cache = {}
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


def _obb_distance_raw(
    x1: float,
    y1: float,
    u1x: float,
    u1y: float,
    hl1: float,
    hw1: float,
    x2: float,
    y2: float,
    u2x: float,
    u2y: float,
    hl2: float,
    hw2: float,
) -> float:
    """Fast pure-float 2D Euclidean surface-to-surface distance between two OBBs."""
    n1x = -u1y
    n1y = u1x
    n2x = -u2y
    n2y = u2x

    rx = x2 - x1
    ry = y2 - y1

    c12 = abs(u1x * u2x + u1y * u2y)
    s12 = abs(u1x * n2x + u1y * n2y)

    if not (
        abs(rx * u1x + ry * u1y) > hl1 + hl2 * c12 + hw2 * s12
        or abs(rx * n1x + ry * n1y) > hw1 + hl2 * s12 + hw2 * c12
        or abs(rx * u2x + ry * u2y) > hl1 * c12 + hw1 * s12 + hl2
        or abs(rx * n2x + ry * n2y) > hl1 * s12 + hw1 * c12 + hw2
    ):
        return 0.0

    min_dist_sq = math.inf

    # 4 corners of box 2 projected into box 1 frame
    l2x = hl2 * u2x
    l2y = hl2 * u2y
    w2x = hw2 * n2x
    w2y = hw2 * n2y
    for dx, dy in (
        (rx - l2x - w2x, ry - l2y - w2y),
        (rx - l2x + w2x, ry - l2y + w2y),
        (rx + l2x - w2x, ry + l2y - w2y),
        (rx + l2x + w2x, ry + l2y + w2y),
    ):
        ex = abs(dx * u1x + dy * u1y) - hl1
        if ex < 0.0:
            ex = 0.0
        ey = abs(dx * n1x + dy * n1y) - hw1
        if ey < 0.0:
            ey = 0.0
        d_sq = ex * ex + ey * ey
        if d_sq < min_dist_sq:
            min_dist_sq = d_sq

    # 4 corners of box 1 projected into box 2 frame
    l1x = hl1 * u1x
    l1y = hl1 * u1y
    w1x = hw1 * n1x
    w1y = hw1 * n1y
    nrx = -rx
    nry = -ry
    for dx, dy in (
        (nrx - l1x - w1x, nry - l1y - w1y),
        (nrx - l1x + w1x, nry - l1y + w1y),
        (nrx + l1x - w1x, nry + l1y - w1y),
        (nrx + l1x + w1x, nry + l1y + w1y),
    ):
        ex = abs(dx * u2x + dy * u2y) - hl2
        if ex < 0.0:
            ex = 0.0
        ey = abs(dx * n2x + dy * n2y) - hw2
        if ey < 0.0:
            ey = 0.0
        d_sq = ex * ex + ey * ey
        if d_sq < min_dist_sq:
            min_dist_sq = d_sq

    return math.sqrt(min_dist_sq)


def compute_obb_distance(v1: VehicleState, v2: VehicleState) -> float:
    """Compute exact 2D Euclidean surface-to-surface distance between two vehicle OBBs.

    Returns ``0.0`` if the two oriented bounding boxes touch or overlap; otherwise
    returns the exact minimum Euclidean distance in meters between their boundaries.
    Invariant to translation, rigid rotation, and argument order.
    """
    return _obb_distance_raw(
        v1.x,
        v1.y,
        v1._ux,
        v1._uy,
        v1._hl,
        v1._hw,
        v2.x,
        v2.y,
        v2._ux,
        v2._uy,
        v2._hl,
        v2._hw,
    )


def _obb_ttc_raw(
    x1: float,
    y1: float,
    v1x: float,
    v1y: float,
    u1x: float,
    u1y: float,
    hl1: float,
    hw1: float,
    r1: float,
    x2: float,
    y2: float,
    v2x: float,
    v2y: float,
    u2x: float,
    u2y: float,
    hl2: float,
    hw2: float,
    r2: float,
    half_margin: float,
    h: float,
) -> float:
    """Fast pure-float continuous 2D swept OBB/SAT TTC with exact circumcircle broad-phase."""
    rx = x2 - x1
    ry = y2 - y1
    wx = v2x - v1x
    wy = v2y - v1y

    # Exact circumcircle broad-phase: if inflated bounding circles stay strictly
    # separated over all t in [0, h], exact SAT is guaranteed to return h.
    r_bound = r1 + r2 + half_margin * 2.84
    rb_sq = r_bound * r_bound
    dist_sq = rx * rx + ry * ry
    if dist_sq > rb_sq:
        r_dot_w = rx * wx + ry * wy
        if r_dot_w >= 0.0:
            return h
        v_rel_sq = wx * wx + wy * wy
        if v_rel_sq <= 1e-12:
            return h
        t_star = -r_dot_w / v_rel_sq
        if t_star > h:
            t_star = h
        cx = rx + wx * t_star
        cy = ry + wy * t_star
        if cx * cx + cy * cy > rb_sq:
            return h

    ihl1 = hl1 + half_margin
    ihw1 = hw1 + half_margin
    ihl2 = hl2 + half_margin
    ihw2 = hw2 + half_margin

    n1x = -u1y
    n1y = u1x
    n2x = -u2y
    n2y = u2x

    c12 = abs(u1x * u2x + u1y * u2y)
    s12 = abs(u1x * n2x + u1y * n2y)

    t_enter = 0.0
    t_exit = h

    # Axis 1: u1
    r = ihl1 + ihl2 * c12 + ihw2 * s12
    d0 = rx * u1x + ry * u1y
    dv = wx * u1x + wy * u1y
    if abs(dv) <= 1e-12:
        if abs(d0) > r:
            return h
    else:
        inv_dv = 1.0 / dv
        t0 = (-r - d0) * inv_dv
        t1 = (r - d0) * inv_dv
        if t0 > t1:
            t0, t1 = t1, t0
        if t0 > t_enter:
            t_enter = t0
        if t1 < t_exit:
            t_exit = t1
        if t_enter > t_exit:
            return h

    # Axis 2: n1
    r = ihw1 + ihl2 * s12 + ihw2 * c12
    d0 = rx * n1x + ry * n1y
    dv = wx * n1x + wy * n1y
    if abs(dv) <= 1e-12:
        if abs(d0) > r:
            return h
    else:
        inv_dv = 1.0 / dv
        t0 = (-r - d0) * inv_dv
        t1 = (r - d0) * inv_dv
        if t0 > t1:
            t0, t1 = t1, t0
        if t0 > t_enter:
            t_enter = t0
        if t1 < t_exit:
            t_exit = t1
        if t_enter > t_exit:
            return h

    # Axis 3: u2
    r = ihl1 * c12 + ihw1 * s12 + ihl2
    d0 = rx * u2x + ry * u2y
    dv = wx * u2x + wy * u2y
    if abs(dv) <= 1e-12:
        if abs(d0) > r:
            return h
    else:
        inv_dv = 1.0 / dv
        t0 = (-r - d0) * inv_dv
        t1 = (r - d0) * inv_dv
        if t0 > t1:
            t0, t1 = t1, t0
        if t0 > t_enter:
            t_enter = t0
        if t1 < t_exit:
            t_exit = t1
        if t_enter > t_exit:
            return h

    # Axis 4: n2
    r = ihl1 * s12 + ihw1 * c12 + ihw2
    d0 = rx * n2x + ry * n2y
    dv = wx * n2x + wy * n2y
    if abs(dv) <= 1e-12:
        if abs(d0) > r:
            return h
    else:
        inv_dv = 1.0 / dv
        t0 = (-r - d0) * inv_dv
        t1 = (r - d0) * inv_dv
        if t0 > t1:
            t0, t1 = t1, t0
        if t0 > t_enter:
            t_enter = t0
        if t1 < t_exit:
            t_exit = t1
        if t_enter > t_exit:
            return h

    if t_enter <= 0.0:
        if dist_sq <= 1e-12:
            return 0.0
        return 0.0 if (rx * wx + ry * wy) < 0.0 else h

    return t_enter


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
    h = 0.0 if horizon < 0.0 else float(horizon)
    half_margin = 0.0 if margin < 0.0 else 0.5 * float(margin)
    v1x = v1.vx if v1.vx is not None else v1.speed * v1._ux
    v1y = v1.vy if v1.vy is not None else v1.speed * v1._uy
    v2x = v2.vx if v2.vx is not None else v2.speed * v2._ux
    v2y = v2.vy if v2.vy is not None else v2.speed * v2._uy
    return _obb_ttc_raw(
        v1.x,
        v1.y,
        v1x,
        v1y,
        v1._ux,
        v1._uy,
        v1._hl,
        v1._hw,
        v1._radius,
        v2.x,
        v2.y,
        v2x,
        v2y,
        v2._ux,
        v2._uy,
        v2._hl,
        v2._hw,
        v2._radius,
        half_margin,
        h,
    )


def is_forward_or_crossing_conflict(ego: VehicleState, other: VehicleState) -> bool:
    """Return True if ``other`` represents an active forward, oncoming, or crossing conflict.

    Filters out two non-conflict regimes that otherwise pollute AV TTC metrics & rewards:
    1. Nearly stationary queues: both ``ego.speed < 0.25`` and ``other.speed < 0.25`` m/s.
    2. Rear parallel followers / passed vehicles: ``other`` is strictly behind ``ego``
       (``rel_long < -0.5 * ego.length`` in ego heading frame) and aligned in heading
       (``cos_hdg > 0.7``).

    Invariant to translation and rigid rotation.
    """
    if ego.speed < 0.25 and other.speed < 0.25:
        return False

    hx_ego = ego._ux
    hy_ego = ego._uy
    dx = other.x - ego.x
    dy = other.y - ego.y
    rel_long = dx * hx_ego + dy * hy_ego
    if rel_long < -ego._hl and (hx_ego * other._ux + hy_ego * other._uy) > 0.7:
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


class SnapshotStaticCache:
    """Persistent static network and per-episode vehicle metadata cache for :func:`collect_snapshot`.

    Network geometry (edge/lane lengths, lane counts, conflict junctions, connection directions,
    route suffix lengths) is immutable across episodes for a given SUMO ``.net.xml``; per-episode
    vehicle dimensions and TLS IDs are cleared via :meth:`reset_episode`.
    """

    def __init__(self, net: Any = None) -> None:
        self.net = net
        self.edge_lengths: dict[str, float] = {}
        self.lane_lengths: dict[str, float] = {}
        self.edge_num_lanes: dict[str, int] = {}
        self.edge_to_conflict: dict[str, bool] = {}
        self.edge_to_branch: dict[str, bool] = {}
        self.conn_dir: dict[tuple[str, str], str | None] = {}
        self.conn_via_dir: dict[tuple[str, str, str, str], tuple[str | None, bool]] = {}
        self.route_suffix: dict[tuple[str, ...], tuple[float, ...]] = {}
        # Per-episode resettable metadata
        self.veh_geom: dict[str, tuple[float, float, float]] = {}
        self.tls_ids: tuple[str, ...] | None = None

        if net is not None:
            try:
                for edge in net.getEdges():
                    eid = str(edge.getID())
                    elen = max(0.0, float(edge.getLength()))
                    self.edge_lengths[eid] = elen
                    self.edge_num_lanes[eid] = max(1, int(edge.getLaneNumber()))
                    to_node = edge.getToNode()
                    if to_node is None:
                        self.edge_to_conflict[eid] = False
                        self.edge_to_branch[eid] = False
                    else:
                        ntype = str(to_node.getType())
                        if ntype == "dead_end":
                            self.edge_to_conflict[eid] = False
                        elif ntype == "traffic_light":
                            self.edge_to_conflict[eid] = True
                        else:
                            self.edge_to_conflict[eid] = (
                                len(to_node.getIncoming()) > 1 or len(to_node.getOutgoing()) > 1
                            )
                        pass_in = sum(1 for e in to_node.getIncoming() if e.allows("passenger"))
                        pass_out = sum(1 for e in to_node.getOutgoing() if e.allows("passenger"))
                        self.edge_to_branch[eid] = (pass_in >= 2) or (pass_out >= 2)
            except Exception:
                pass

    def reset_episode(self) -> None:
        """Clear per-episode vehicle metadata while preserving immutable map geometry caches."""
        self.veh_geom.clear()
        self.tls_ids = None

    def get_conn_dir(self, from_edge_id: str, to_edge_id: str) -> str | None:
        key = (from_edge_id, to_edge_id)
        if key in self.conn_dir:
            return self.conn_dir[key]
        val = (
            _connection_direction_between(self.net, from_edge_id, to_edge_id)
            if self.net is not None
            else None
        )
        self.conn_dir[key] = val
        return val

    def get_conn_via_dir(
        self, from_edge_id: str, to_edge_id: str, via_lane_id: str, via_road_id: str
    ) -> tuple[str | None, bool]:
        key = (from_edge_id, to_edge_id, via_lane_id, via_road_id)
        cached = self.conn_via_dir.get(key)
        if cached is not None:
            return cached
        if self.net is None:
            res = (None, False)
            self.conn_via_dir[key] = res
            return res
        d_exact = _connection_direction_between(
            self.net,
            from_edge_id,
            to_edge_id,
            via_lane_id=via_lane_id or None,
            via_road_id=via_road_id or None,
        )
        exact_via = False
        if d_exact is not None:
            try:
                conns = self.net.getEdge(from_edge_id).getOutgoing().get(
                    self.net.getEdge(to_edge_id), ()
                )
                prefix = f"{via_road_id}_" if via_road_id else ""
                exact_via = any(
                    str(c.getViaLaneID()) == via_lane_id
                    or (prefix and str(c.getViaLaneID()).startswith(prefix))
                    for c in conns
                )
            except Exception:
                exact_via = False
        res = (d_exact, exact_via)
        self.conn_via_dir[key] = res
        return res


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
    static_cache: SnapshotStaticCache | None = None,
) -> tuple[float, float, float]:
    """Extract route-aware turn intent, holding active turn direction while inside a junction."""
    if net is not None and route and 0 <= route_index < len(route):
        if is_in_junction or road_id.startswith(":"):
            n_r = len(route)
            for idx in (route_index, route_index - 1, route_index + 1):
                if 0 <= idx < n_r - 1:
                    fe_id = route[idx]
                    te_id = route[idx + 1]
                    if static_cache is not None:
                        d_exact, exact_via = static_cache.get_conn_via_dir(
                            fe_id, te_id, lane_id, road_id
                        )
                        if d_exact is not None and exact_via:
                            return _direction_to_turn_intent(d_exact)
                    else:
                        d_exact = _connection_direction_between(
                            net,
                            fe_id,
                            te_id,
                            via_lane_id=lane_id or None,
                            via_road_id=road_id or None,
                        )
                        if d_exact is not None:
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
            if 0 <= route_index < n_r - 1:
                fe_id = route[route_index]
                te_id = route[route_index + 1]
                d_cur = (
                    static_cache.get_conn_dir(fe_id, te_id)
                    if static_cache is not None
                    else _connection_direction_between(net, fe_id, te_id)
                )
                if d_cur is not None:
                    return _direction_to_turn_intent(d_cur)
        else:
            dist_ahead = 0.0 if rem_on_lane < 0.0 else float(rem_on_lane)
            first_branch_dir: str | None = None
            n_r = len(route)
            sc_elens = static_cache.edge_lengths if static_cache is not None else None
            sc_branch = static_cache.edge_to_branch if static_cache is not None else None
            for idx in range(route_index, n_r - 1):
                if idx > route_index and dist_ahead > perception_range:
                    break
                fe_id = route[idx]
                te_id = route[idx + 1]
                d = (
                    static_cache.get_conn_dir(fe_id, te_id)
                    if static_cache is not None
                    else _connection_direction_between(net, fe_id, te_id)
                )
                if d is not None:
                    if d in ("l", "L", "r", "R", "t"):
                        return _direction_to_turn_intent(d)
                    is_branch = False
                    if sc_branch is not None and fe_id in sc_branch:
                        is_branch = sc_branch[fe_id]
                    else:
                        try:
                            node = net.getEdge(fe_id).getToNode()
                            pass_in = sum(1 for e in node.getIncoming() if e.allows("passenger"))
                            pass_out = sum(1 for e in node.getOutgoing() if e.allows("passenger"))
                            is_branch = (pass_in >= 2) or (pass_out >= 2)
                        except Exception:
                            is_branch = False
                    if is_branch:
                        if first_branch_dir is None:
                            first_branch_dir = d
                        if sc_elens is not None and te_id in sc_elens:
                            te_len = sc_elens[te_id]
                        else:
                            try:
                                te_len = float(net.getEdge(te_id).getLength())
                            except Exception:
                                te_len = 10.0
                        if te_len >= 5.0 or idx == n_r - 2:
                            return _direction_to_turn_intent(d)
                if sc_elens is not None and te_id in sc_elens:
                    dist_ahead += sc_elens[te_id]
                else:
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
    *,
    static_cache: SnapshotStaticCache | None = None,
) -> float:
    if road_id.startswith(":"):
        return 0.0

    remaining = max(0.0, lane_length - lane_pos)
    if net is None or not road_id:
        return min(remaining, perception_range)

    if static_cache is not None and road_id in static_cache.edge_to_conflict:
        if static_cache.edge_to_conflict[road_id]:
            return min(remaining, perception_range)
        dist = remaining
        if route and 0 <= route_index < len(route):
            elens = static_cache.edge_lengths
            econf = static_cache.edge_to_conflict
            for next_edge_id in route[route_index + 1 :]:
                if dist >= perception_range:
                    return float(perception_range)
                elen = elens.get(next_edge_id)
                if elen is None:
                    try:
                        elen = float(net.getEdge(next_edge_id).getLength())
                    except Exception:
                        break
                dist += elen
                if econf.get(next_edge_id, False):
                    return min(dist, perception_range)
        return min(dist, perception_range)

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
    static_cache: SnapshotStaticCache | None = None,
    only_av_allowed_speed: bool = False,
    collect_tls_states: bool = True,
    collect_cyclist_lane_state: bool = False,
    collect_tls_link_states: bool = False,
) -> SimSnapshot:
    """Collect a pure-Python ``SimSnapshot`` from an active ``traci``/``libsumo`` connection."""
    sim_time = float(conn.simulation.getTime())
    departed_ids = tuple(str(v) for v in conn.simulation.getDepartedIDList())
    arrived_ids = tuple(str(v) for v in conn.simulation.getArrivedIDList())
    active_ids = tuple(str(v) for v in conn.vehicle.getIDList())

    av_id_tuple = tuple(str(a) for a in av_ids)
    av_id_set = set(av_id_tuple)

    if static_cache is not None:
        edge_len_cache = static_cache.edge_lengths
        lane_len_cache = static_cache.lane_lengths
        edge_num_lanes_cache = static_cache.edge_num_lanes
        route_suffix_cache = static_cache.route_suffix
        veh_geom_cache = static_cache.veh_geom
    else:
        edge_len_cache = {}
        lane_len_cache = {}
        edge_num_lanes_cache = {}
        route_suffix_cache = {}
        veh_geom_cache = None

    veh_api = conn.vehicle
    lane_api = conn.lane
    get_pos = veh_api.getPosition
    get_spd = veh_api.getSpeed
    get_ang = veh_api.getAngle
    get_acc = veh_api.getAcceleration
    get_vclass = veh_api.getVehicleClass
    get_road = veh_api.getRoadID
    get_lane = veh_api.getLaneID
    get_lidx = veh_api.getLaneIndex
    get_lpos = veh_api.getLanePosition
    get_dist = veh_api.getDistance
    get_len = veh_api.getLength
    get_wid = veh_api.getWidth
    get_mspd = veh_api.getMaxSpeed
    get_allowed = veh_api.getAllowedSpeed
    get_ridx = veh_api.getRouteIndex
    get_route = veh_api.getRoute
    get_ldr = veh_api.getLeader
    get_tls = veh_api.getNextTLS
    radians = math.radians
    sin = math.sin
    cos = math.cos
    hypot = math.hypot
    isfinite = math.isfinite
    vs_new = VehicleState.__new__
    vehicles: dict[str, VehicleState] = {}
    cyclist_ids_list: list[str] = []
    edge_counts: dict[str, int] = {str(e): 0 for e in (monitored_edges or ())}

    for vid in active_ids:
        is_av = vid in av_id_set
        pos = get_pos(vid)
        front_x, front_y = float(pos[0]), float(pos[1])
        speed = float(get_spd(vid))
        angle_deg = float(get_ang(vid))
        rad = radians(angle_deg)
        hx = sin(rad)
        hy = cos(rad)
        vx = speed * hx
        vy = speed * hy
        raw_accel = float(get_acc(vid))
        if not isfinite(raw_accel):
            accel = 0.0
        else:
            # Clamp to physical bounds to protect against Unity MoveToXY teleport spikes.
            accel = -6.0 if raw_accel < -6.0 else (4.0 if raw_accel > 4.0 else raw_accel)
        if vclass_cache is not None and vid in vclass_cache:
            vclass = vclass_cache[vid]
        else:
            vclass = str(get_vclass(vid))
            if vclass_cache is not None:
                vclass_cache[vid] = vclass
        is_cyc = vclass == cyclist_vclass

        road_id = str(get_road(vid))
        lane_id = str(get_lane(vid))
        skip_extra_cyc = only_av_allowed_speed and is_cyc
        lane_index = 0 if skip_extra_cyc else int(get_lidx(vid))
        lane_pos = (
            0.0
            if (skip_extra_cyc and not collect_cyclist_lane_state)
            else float(get_lpos(vid))
        )
        dist_traveled = max(0.0, float(get_dist(vid))) if is_av else 0.0
        if veh_geom_cache is not None and vid in veh_geom_cache:
            length, width, max_speed = veh_geom_cache[vid]
        else:
            length = float(get_len(vid))
            width = float(get_wid(vid))
            max_speed = float(get_mspd(vid))
            if veh_geom_cache is not None:
                veh_geom_cache[vid] = (length, width, max_speed)

        allowed_speed = max_speed
        if is_av or not only_av_allowed_speed:
            try:
                raw_allowed = float(get_allowed(vid))
                if isfinite(raw_allowed) and raw_allowed > 0.0:
                    allowed_speed = raw_allowed
            except Exception:
                allowed_speed = max_speed
        is_in_junction = road_id.startswith(":")

        # SUMO getPosition() returns the front bumper center; shift backward along the
        # unit heading (sin(rad), cos(rad)) by 0.5 * length to get the geometric center.
        hl = 0.5 * length if length > 0.0 else 0.0
        hw = 0.5 * width if width > 0.0 else 0.0
        x = front_x - hl * hx
        y = front_y - hl * hy

        num_lanes = 1
        lane_length = 1.0
        if skip_extra_cyc and not collect_cyclist_lane_state:
            pass
        elif skip_extra_cyc and collect_cyclist_lane_state:
            if lane_id:
                cached_ll = lane_len_cache.get(lane_id)
                if cached_ll is not None:
                    lane_length = cached_ll
                else:
                    try:
                        lane_length = max(1e-3, float(lane_api.getLength(lane_id)))
                        lane_len_cache[lane_id] = lane_length
                    except Exception:
                        lane_length = 1.0
        elif net is not None and road_id and not is_in_junction:
            cached_len = edge_len_cache.get(road_id)
            if cached_len is not None and cached_len > 0.0:
                lane_length = cached_len
                if is_av:
                    num_lanes = edge_num_lanes_cache.get(road_id, 1)
            else:
                try:
                    edge = net.getEdge(road_id)
                    nl = max(1, int(edge.getLaneNumber()))
                    edge_num_lanes_cache[road_id] = nl
                    if is_av:
                        num_lanes = nl
                    lane_length = max(1e-3, float(edge.getLength()))
                    edge_len_cache[road_id] = lane_length
                except Exception:
                    num_lanes = 1
                    lane_length = 1.0
        else:
            if lane_id:
                cached_ll = lane_len_cache.get(lane_id)
                if cached_ll is not None:
                    lane_length = cached_ll
                else:
                    try:
                        lane_length = max(1e-3, float(lane_api.getLength(lane_id)))
                        lane_len_cache[lane_id] = lane_length
                    except Exception:
                        lane_length = 1.0
            if is_av and road_id and not is_in_junction:
                cached_nl = edge_num_lanes_cache.get(road_id)
                if cached_nl is not None:
                    num_lanes = cached_nl
                else:
                    try:
                        num_lanes = max(1, int(conn.edge.getLaneNumber(road_id)))
                        edge_num_lanes_cache[road_id] = num_lanes
                    except Exception:
                        num_lanes = 1

        route: tuple[str, ...] = ()
        route_idx = 0
        if not (only_av_allowed_speed and is_cyc):
            if route_cache is not None and vid in route_cache:
                route = route_cache[vid]
                try:
                    route_idx = int(get_ridx(vid))
                except Exception:
                    route_idx = 0
            else:
                try:
                    route = tuple(str(e) for e in get_route(vid))
                    route_idx = int(get_ridx(vid))
                    if route_cache is not None and route:
                        route_cache[vid] = route
                except Exception:
                    route = ()
                    route_idx = 0

        rem_on_lane = lane_length - lane_pos
        if rem_on_lane < 0.0:
            rem_on_lane = 0.0
        if route and (is_av or not only_av_allowed_speed):
            suf = _route_suffix_lengths(conn, net, route, edge_len_cache, route_suffix_cache)
            total_route_len = suf[0]
            if is_av and total_route_len > 1e-3:
                if dist_traveled > 0.0:
                    rp = dist_traveled / total_route_len
                else:
                    clamped_idx = 0 if route_idx < 0 else (len(route) if route_idx > len(route) else route_idx)
                    completed = (total_route_len - suf[clamped_idx]) + (
                        0.0 if is_in_junction else lane_pos
                    )
                    rp = completed / total_route_len
                route_progress = 0.0 if rp < 0.0 else (1.0 if rp > 1.0 else rp)
            else:
                route_progress = 0.0

            if 0 <= route_idx < len(route):
                remaining_distance = rem_on_lane + suf[route_idx + 1]
            else:
                rd = total_route_len - dist_traveled
                remaining_distance = rd if rd > 0.0 else 0.0
        else:
            route_progress = 0.0
            remaining_distance = rem_on_lane

        leader_id_cached: str | None = None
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
                static_cache=static_cache,
            )

            leader_gap = float(perception_range)
            try:
                leader_info = get_ldr(vid, float(perception_range))
            except Exception:
                leader_info = None
            if leader_info is not None and len(leader_info) >= 2:
                leader_id = str(leader_info[0]) if leader_info[0] is not None else ""
                raw_gap = float(leader_info[1])
                if leader_id and isfinite(raw_gap) and raw_gap >= 0.0:
                    leader_gap = raw_gap
                    leader_id_cached = leader_id
                else:
                    leader_id_cached = ""
            else:
                leader_id_cached = ""

            dist_to_junction = _dist_to_upcoming_junction(
                road_id=road_id,
                lane_pos=lane_pos,
                lane_length=lane_length,
                route=route,
                route_index=route_idx,
                net=net,
                perception_range=perception_range,
                static_cache=static_cache,
            )
        else:
            next_turn_intent = (0.0, 1.0, 0.0)
            leader_gap = float(perception_range)
            dist_to_junction = float(perception_range)

        tls_dist = float(perception_range)
        tls_state = ""
        tls_is_green_or_none = True
        if is_av or (is_cyc and ((not only_av_allowed_speed) or accel < -1.95)):
            try:
                next_tls = get_tls(vid)
            except Exception:
                next_tls = ()
            if next_tls:
                _, _, raw_dist, raw_state = next_tls[0]
                tls_dist = max(0.0, float(raw_dist))
                tls_state = str(raw_state)
                tls_is_green_or_none = (tls_dist > perception_range) or (
                    tls_state in _GREEN_OR_OFF_TLS_STATES
                )

        if is_cyc:
            cyclist_ids_list.append(vid)

        if road_id:
            edge_counts[road_id] = edge_counts.get(road_id, 0) + 1

        # Construct VehicleState directly reusing already-computed (hx, hy, hl, hw)
        vs = vs_new(VehicleState)
        vs.veh_id = vid
        vs.x = x
        vs.y = y
        vs.speed = speed
        vs.angle_deg = angle_deg
        vs.vx = vx
        vs.vy = vy
        vs.accel = accel
        vs.vclass = vclass
        vs.is_av = is_av
        vs.road_id = road_id
        vs.lane_id = lane_id
        vs.lane_index = lane_index
        vs.num_lanes = num_lanes
        vs.lane_pos = lane_pos
        vs.lane_length = lane_length
        vs.route_progress = route_progress
        vs.distance_traveled = dist_traveled
        vs.dist_to_junction = dist_to_junction
        vs.is_in_junction = is_in_junction
        vs.tls_dist = tls_dist
        vs.tls_state = tls_state
        vs.tls_is_green_or_none = tls_is_green_or_none
        vs.length = length
        vs.width = width
        vs.max_speed = max_speed
        vs.remaining_distance = remaining_distance
        vs.next_turn_intent = next_turn_intent
        vs.leader_gap = leader_gap
        vs.allowed_speed = allowed_speed
        vs.route = route
        vs.route_index = route_idx
        vs._ux = hx
        vs._uy = hy
        vs._hl = hl
        vs._hw = hw
        vs._radius = hypot(hl, hw)
        vs._leader_id = leader_id_cached
        vehicles[vid] = vs

    tls_states: dict[str, tuple[float, float]] = {}
    tls_link_states: dict[str, str] = {}
    tls_api = (
        getattr(conn, "trafficlight", None)
        if (collect_tls_states or collect_tls_link_states)
        else None
    )
    if tls_api is not None:
        if static_cache is not None and static_cache.tls_ids is not None:
            tls_ids = static_cache.tls_ids
        else:
            try:
                tls_ids = tuple(sorted(str(tid) for tid in tls_api.getIDList()))
            except Exception:
                tls_ids = ()
            if static_cache is not None:
                static_cache.tls_ids = tls_ids
        for tls_id in tls_ids:
            try:
                ryg_state = str(tls_api.getRedYellowGreenState(tls_id))
            except Exception:
                # Omit failed TLS IDs so M1 row features encode them as "query_failed".
                continue
            if collect_tls_link_states:
                tls_link_states[tls_id] = ryg_state
            if collect_tls_states:
                try:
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
        tls_link_states=tls_link_states,
    )


@dataclass(frozen=True)
class ObservationLayout:
    """Actor and shield input contract. Pre-M1 checkpoints used shared nearest slots."""

    obs_dim: int
    ego_dim: int
    max_cyclists: int
    max_vehicles: int
    obs_version: str
    cyclist_slot_order: str
    shield_obs_dim: int
    shield_ego_dim: int
    shield_max_cyclists: int
    shield_cyclist_slot_order: str

    def __post_init__(self) -> None:
        if self.obs_version not in VALID_OBS_VERSIONS:
            raise ValueError(f"Unknown obs_version: {self.obs_version!r}")
        expected = "relevance" if self.obs_version in ("m1_rel", "m1_row_rel") else "nearest"
        if self.cyclist_slot_order != expected:
            raise ValueError(f"cyclist_slot_order inconsistent with obs_version={self.obs_version}")
        if self.shield_cyclist_slot_order not in VALID_CYCLIST_SLOT_ORDERS:
            raise ValueError("Invalid shield_cyclist_slot_order")

    @classmethod
    def legacy(cls, obs_dim: int, ego_dim: int, max_cyclists: int, max_vehicles: int) -> ObservationLayout:
        return cls(
            obs_dim, ego_dim, max_cyclists, max_vehicles, "legacy", "nearest",
            obs_dim, ego_dim, max_cyclists, "nearest",
        )

    @classmethod
    def from_checkpoint(cls, meta: Mapping[str, Any]) -> ObservationLayout:
        if "obs_version" not in meta and not any(
            k.startswith("shield_") or k == "cyclist_slot_order" for k in meta
        ):
            return cls.legacy(
                int(meta["obs_dim"]), int(meta.get("ego_dim", 11)),
                int(meta.get("max_cyclists", 4)), int(meta.get("max_vehicles", 5)),
            )
        try:
            return cls(**{f.name: meta[f.name] for f in fields(cls)})
        except KeyError as exc:
            raise ValueError(f"Incomplete checkpoint observation layout: missing {exc}") from exc

    @property
    def actor_dimensions(self) -> tuple[int, int, int, int]:
        return self.obs_dim, self.ego_dim, self.max_cyclists, self.max_vehicles

    @property
    def shared(self) -> bool:
        return (
            self.obs_dim == self.shield_obs_dim
            and self.ego_dim == self.shield_ego_dim
            and self.max_cyclists == self.shield_max_cyclists
            and self.cyclist_slot_order == self.shield_cyclist_slot_order
        )

    def check_compatible(self, other: ObservationLayout, *, allow_slot_order_change: bool = False) -> None:
        same_features = self.obs_version.startswith("m1_row") == other.obs_version.startswith("m1_row")
        for spec in fields(self):
            key = spec.name
            if allow_slot_order_change and same_features and key in ("obs_version", "cyclist_slot_order"):
                continue
            if getattr(self, key) != getattr(other, key):
                raise ValueError(
                    f"Observation layout mismatch: {key}={getattr(self, key)!r} "
                    f"vs {getattr(other, key)!r} ({self.obs_version} vs {other.obs_version})"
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
    EGO_ROW_FEATURES: int = EGO_ROW_FEATURE_DIM  # 15 right-of-way features (M1)
    CYC_ROW_FEATURES: int = CYC_ROW_FEATURE_DIM  # 9 cyclist right-of-way features (M1); vehicles zero-padded
    GLOBAL_AV_FEATURES: int = 6
    GLOBAL_CYCLIST_FEATURES: int = 6
    GLOBAL_HDV_FEATURES: int = 5   # [exists, (x - cx)/scale, (y - cy)/scale, vx/15.0, vy/15.0]
    GLOBAL_TLS_FEATURES: int = 2   # [green_ratio, norm_remaining_phase]

    def __init__(
        self,
        config: ObservationConfig,
        *,
        row_context: Any | None = None,
    ) -> None:
        self.config = config
        self.config.cyclist_slot_order = _validate_cyclist_slot_order(
            self.config.cyclist_slot_order
        )
        self.config.shield_cyclist_slot_order = _validate_cyclist_slot_order(
            self.config.shield_cyclist_slot_order
        )
        self.config.shield_max_cyclists = _validate_shield_max_cyclists(
            self.config.shield_max_cyclists
        )
        self.row_context = row_context

    @property
    def needs_row_context(self) -> bool:
        return bool(
            self.config.row_features
            or self.config.cyclist_slot_order == "relevance"
            or self.config.shield_cyclist_slot_order == "relevance"
        )

    @property
    def shield_ego_dim(self) -> int:
        """Kinematic + turn/TLS ego dimension passed to PreSamplingShield (no RoW)."""
        return (
            self.BASE_EGO_FEATURES
            + (self.TURN_INTENT_FEATURES if self.config.include_turn_intent else 0)
            + (self.TLS_FEATURES if self.config.include_tls_features else 0)
        )

    @property
    def shield_slot_dim(self) -> int:
        """Kinematic neighbor slot dimension passed to PreSamplingShield (no RoW)."""
        extra = (
            self.NEIGHBOR_KINEMATIC_EXTRA_FEATURES
            if self.config.include_neighbor_heading_accel
            else 0
        )
        return self.CYCLIST_FEATURES + extra

    @property
    def shield_max_cyclists(self) -> int:
        return self.config.resolved_shield_max_cyclists

    @property
    def shield_obs_dim(self) -> int:
        return (
            self.shield_ego_dim
            + self.shield_max_cyclists * self.shield_slot_dim
            + self.config.max_vehicles * self.shield_slot_dim
        )

    @property
    def obs_layout(self) -> ObservationLayout:
        return ObservationLayout(
            self.obs_dim, self.ego_dim, self.config.max_cyclists, self.config.max_vehicles,
            self.obs_version, self.config.cyclist_slot_order, self.shield_obs_dim,
            self.shield_ego_dim, self.shield_max_cyclists, self.config.shield_cyclist_slot_order,
        )

    @property
    def actor_and_shield_share_obs(self) -> bool:
        return self.obs_layout.shared

    @property
    def obs_version(self) -> str:
        order = _validate_cyclist_slot_order(self.config.cyclist_slot_order)
        if self.config.row_features and order == "relevance":
            return "m1_row_rel"
        if self.config.row_features:
            return "m1_row"
        if order == "relevance":
            return "m1_rel"
        return "legacy"

    @property
    def ego_dim(self) -> int:
        return (
            self.BASE_EGO_FEATURES
            + (self.TURN_INTENT_FEATURES if self.config.include_turn_intent else 0)
            + (self.TLS_FEATURES if self.config.include_tls_features else 0)
            + (self.EGO_ROW_FEATURES if self.config.row_features else 0)
        )

    @property
    def cyclist_slot_dim(self) -> int:
        extra = (
            self.NEIGHBOR_KINEMATIC_EXTRA_FEATURES
            if self.config.include_neighbor_heading_accel
            else 0
        )
        row_extra = self.CYC_ROW_FEATURES if self.config.row_features else 0
        return self.CYCLIST_FEATURES + extra + row_extra

    @property
    def vehicle_slot_dim(self) -> int:
        extra = (
            self.NEIGHBOR_KINEMATIC_EXTRA_FEATURES
            if self.config.include_neighbor_heading_accel
            else 0
        )
        row_extra = self.CYC_ROW_FEATURES if self.config.row_features else 0
        return self.VEHICLE_FEATURES + extra + row_extra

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

    def _require_row_features(self) -> tuple[Any, Any, Any]:
        if self.row_context is None:
            raise ValueError(
                f"obs_version='{self.obs_version}' requires row_context "
                "(pass RowContext.from_net_file(net_path) to ObservationBuilder)."
            )
        from marl_decision.envs.row_features import (
            CYC_ROW_DIM,
            EGO_ROW_DIM,
            cyclist_relevance_key,
            cyclist_row_features,
            ego_row_features,
        )

        if EGO_ROW_DIM != self.EGO_ROW_FEATURES or CYC_ROW_DIM != self.CYC_ROW_FEATURES:
            raise ValueError(
                f"Row feature dim mismatch: observation expects ({self.EGO_ROW_FEATURES}, "
                f"{self.CYC_ROW_FEATURES}), row_features provides ({EGO_ROW_DIM}, {CYC_ROW_DIM})."
            )
        return ego_row_features, cyclist_row_features, cyclist_relevance_key

    def select_visible_cyclists(
        self,
        snapshot: SimSnapshot,
        agent_id: str,
        *,
        slot_order: str | None = None,
        max_cyclists: int | None = None,
        _prepared_occluders: tuple[PreparedOccluder, ...] | None = None,
    ) -> list[tuple[float, str, VehicleState, float]]:
        """Filter in-range/visible cyclists and sort by ``slot_order`` (no truncation if max_cyclists=0)."""
        cyclists, _ = self._local_candidates(
            snapshot, agent_id, slot_order=slot_order, _prepared_occluders=_prepared_occluders
        )
        limit = self.config.max_cyclists if max_cyclists is None else int(max_cyclists)
        return cyclists[:limit] if limit > 0 else cyclists

    def _local_candidates(
        self,
        snapshot: SimSnapshot,
        agent_id: str,
        *,
        slot_order: str | None,
        _prepared_occluders: tuple[PreparedOccluder, ...] | None,
    ) -> tuple[list[tuple[float, str, VehicleState, float]], list[tuple[float, str, VehicleState]]]:
        """Reuse the same visibility, tie-breaks and slot ordering for actors, shields and XAI."""
        order = _validate_cyclist_slot_order(
            self.config.cyclist_slot_order if slot_order is None else slot_order
        )
        use_relevance = order == "relevance"
        cyc_rel_key_fn: Any = None
        if use_relevance:
            _, _, cyc_rel_key_fn = self._require_row_features()

        ego = snapshot.vehicles.get(agent_id)
        if ego is None:
            return [], []

        r_range = max(float(self.config.perception_range), 1e-6)
        ttc_h = max(float(self.config.ttc_horizon), 1e-6)
        r_sq = r_range * r_range
        ego_x = ego.x
        ego_y = ego.y
        cyc_vclass = self.config.cyclist_vclass

        prepared_occ: tuple[PreparedOccluder, ...] = ()
        vis_map: dict[tuple[str, str], bool] | None = None
        if self.config.cyclist_los_occlusion:
            prepared_occ = (
                prepare_occluders(
                    snapshot.vehicles.values(),
                    cyclist_vclass=cyc_vclass,
                )
                if _prepared_occluders is None
                else _prepared_occluders
            )
            vis_key = (
                r_range,
                float(self.config.los_min_vis_ratio),
                int(self.config.los_num_rays),
                cyc_vclass,
            )
            vis_map = snapshot._cyc_vis_cache.get(vis_key)
            if vis_map is None:
                vis_map = {}
                snapshot._cyc_vis_cache[vis_key] = vis_map

        cyclist_candidates: list[tuple[float, str, VehicleState, float]] = []
        vehicle_candidates: list[tuple[float, str, VehicleState]] = []
        for vid, other in snapshot.vehicles.items():
            if vid == agent_id:
                continue
            dx = other.x - ego_x
            dy = other.y - ego_y
            if dx * dx + dy * dy > r_sq:
                continue
            dist = math.hypot(dx, dy)
            if other.vclass != cyc_vclass:
                vehicle_candidates.append((dist, vid, other))
                continue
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
                if vis_map is not None:
                    vis_map[(agent_id, vid)] = bool(vis.visible)
                if not vis.visible:
                    continue
                vis_ratio_val = float(vis.vis_ratio)
            cyclist_candidates.append((dist, vid, other, vis_ratio_val))

        if use_relevance:
            cyclist_candidates.sort(
                key=lambda item: cyc_rel_key_fn(
                    self.row_context,
                    ego,
                    item[2],
                    snapshot.tls_link_states,
                    euclid_dist=item[0],
                    horizon_s=ttc_h,
                )
            )
        else:
            cyclist_candidates.sort(key=lambda item: (item[0], item[1]))
        vehicle_candidates.sort(key=lambda item: (item[0], item[1]))
        return cyclist_candidates, vehicle_candidates

    def _build_obs_vector(
        self,
        snapshot: SimSnapshot,
        agent_id: str,
        *,
        include_row_features: bool,
        cyc_slot_order: str,
        max_cyclists: int,
        _prepared_occluders: tuple[PreparedOccluder, ...] | None = None,
    ) -> np.ndarray:
        use_row_features = bool(include_row_features)
        if use_row_features:
            ego_row_fn, cyc_row_fn, _ = self._require_row_features()

        include_extra = self.config.include_neighbor_heading_accel
        ego_dim = self.shield_ego_dim + (self.EGO_ROW_FEATURES if use_row_features else 0)
        cyc_row_offset = self.CYCLIST_FEATURES + (
            self.NEIGHBOR_KINEMATIC_EXTRA_FEATURES if include_extra else 0
        )
        cyc_stride = cyc_row_offset + (self.CYC_ROW_FEATURES if use_row_features else 0)
        veh_stride = self.VEHICLE_FEATURES + (
            self.NEIGHBOR_KINEMATIC_EXTRA_FEATURES if include_extra else 0
        ) + (self.CYC_ROW_FEATURES if use_row_features else 0)
        out_dim = ego_dim + max_cyclists * cyc_stride + self.config.max_vehicles * veh_stride

        obs = np.zeros(out_dim, dtype=np.float32)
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
        if use_row_features:
            ego_row = ego_row_fn(
                self.row_context,
                ego,
                snapshot.tls_link_states,
                range_m=r_range,
            )
            obs[offset : offset + self.EGO_ROW_FEATURES] = ego_row
            offset += self.EGO_ROW_FEATURES

        # Ego heading frame basis vectors (precomputed in VehicleState.__post_init__)
        fx = ego._ux
        fy = ego._uy
        lx = -fy
        ly = fx

        ego_vx = float(ego.vx) if ego.vx is not None else ego.speed * fx
        ego_vy = float(ego.vy) if ego.vy is not None else ego.speed * fy

        cyclist_candidates, vehicle_candidates = self._local_candidates(
            snapshot, agent_id, slot_order=cyc_slot_order, _prepared_occluders=_prepared_occluders
        )

        # Top-Kc visible cyclists: 6 dims in v1, 9 dims in v2 (+ cos_dtheta, sin_dtheta, accel/5.0)
        for slot_idx, (_, _, cyc, vis_ratio_val) in enumerate(
            cyclist_candidates[:max_cyclists]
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
                ofx = cyc._ux
                ofy = cyc._uy
                obs[base + 6] = ofx * fx + ofy * fy
                obs[base + 7] = ofx * lx + ofy * ly
                obs[base + 8] = _clamp(cyc.accel / 5.0, -1.0, 1.0)
            if use_row_features:
                cyc_row = cyc_row_fn(
                    self.row_context,
                    ego,
                    cyc,
                    snapshot.tls_link_states,
                    range_m=r_range,
                    horizon_s=ttc_h,
                )
                obs[base + cyc_row_offset : base + cyc_row_offset + self.CYC_ROW_FEATURES] = cyc_row

        offset += max_cyclists * cyc_stride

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
                ofx = veh._ux
                ofy = veh._uy
                obs[base + 6] = ofx * fx + ofy * fy
                obs[base + 7] = ofx * lx + ofy * ly
                obs[base + 8] = _clamp(veh.accel / 5.0, -1.0, 1.0)

        return obs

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
        return self._build_obs_vector(
            snapshot,
            agent_id,
            include_row_features=bool(self.config.row_features),
            cyc_slot_order=self.config.cyclist_slot_order,
            max_cyclists=self.config.max_cyclists,
            _prepared_occluders=_prepared_occluders,
        )

    def get_shield_cyclist_slots(
        self,
        snapshot: SimSnapshot,
        agent_id: str,
        *,
        _prepared_occluders: tuple[PreparedOccluder, ...] | None = None,
    ) -> tuple[tuple[int, VehicleState], ...]:
        """Return ``(slot_idx, cyclist_state)`` pairs matching ``build_shield_obs`` order."""
        if agent_id not in snapshot.vehicles:
            return ()
        if self.actor_and_shield_share_obs:
            slot_order = self.config.cyclist_slot_order
            max_cyclists = int(self.config.max_cyclists)
        else:
            slot_order = self.config.shield_cyclist_slot_order
            max_cyclists = int(self.shield_max_cyclists)
        cyclist_candidates, _ = self._local_candidates(
            snapshot,
            agent_id,
            slot_order=slot_order,
            _prepared_occluders=_prepared_occluders,
        )
        return tuple(
            (slot_idx, item[2])
            for slot_idx, item in enumerate(cyclist_candidates[:max_cyclists])
        )

    def build_shield_obs(
        self,
        snapshot: SimSnapshot,
        agent_id: str,
        *,
        _prepared_occluders: tuple[PreparedOccluder, ...] | None = None,
    ) -> np.ndarray:
        """Build decoupled kinematic+TLS observation for ``PreSamplingShield`` (never includes RoW)."""
        if self.actor_and_shield_share_obs:
            return self.build_obs(
                snapshot,
                agent_id,
                _prepared_occluders=_prepared_occluders,
            )
        return self._build_obs_vector(
            snapshot,
            agent_id,
            include_row_features=False,
            cyc_slot_order=self.config.shield_cyclist_slot_order,
            max_cyclists=self.shield_max_cyclists,
            _prepared_occluders=_prepared_occluders,
        )

    def build_all_shield_obs(
        self,
        snapshot: SimSnapshot,
        agent_ids: Sequence[str],
        *,
        _prepared_occluders: tuple[PreparedOccluder, ...] | None = None,
    ) -> dict[str, np.ndarray]:
        """Build decoupled ``PreSamplingShield`` observations for all ``agent_ids``."""
        prepared_occ: tuple[PreparedOccluder, ...] | None = _prepared_occluders
        if prepared_occ is None and self.config.cyclist_los_occlusion and snapshot.vehicles:
            prepared_occ = prepare_occluders(
                snapshot.vehicles.values(),
                cyclist_vclass=self.config.cyclist_vclass,
            )
        return {
            aid: self.build_shield_obs(snapshot, aid, _prepared_occluders=prepared_occ)
            for aid in agent_ids
        }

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
