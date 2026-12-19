"""Independent Phase 1 §4.2 event-level metrics (pure Python + stdlib, side-channel only).

Schema version: ``solid_next_events_v1``.

Explicit separation from legacy modules (zero imports from ``metrics.py``, ``protocol.py``,
``observation.py``, ``reward.py``, or ``conflicts.py``):
- Legacy ``src/marl_decision/protocol.py`` labels ``av_cyclist_ttc_risk_rate_pct`` as
  ``cyc_ttc3`` / ``CycTTC3`` even when env configs set ``ttc_threshold: 2.0`` (e.g.
  ``configs/env/south_base.yaml``). This module NEVER reuses or renames ``cyc_ttc3``.
  It computes its own fixed swept OBB/SAT TTC over a horizon >= 3.0 s and reports strict
  ``< 2.0 s`` and strict ``< 3.0 s`` risk rates simultaneously from one shared denominator.
- Legacy ``src/marl_decision/envs/reward.py`` computes its ``smooth`` acceleration
  difference term ``abs(curr_a - prev_a)`` in ``m/s^2`` across decision steps. This module
  computes jerk ``(a_t - a_{t-1}) / dt`` in ``m/s^3`` from actual substep speed differences.
- Quantiles use deterministic linear interpolation (``linear_r7`` / NumPy ``"linear"``):
  for sorted values ``s[0..n-1]`` and ``q in [0, 1]``, ``pos = q * (n - 1)``,
  ``s[lo] + (pos - lo) * (s[hi] - s[lo])``. Empty samples return ``None``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, Literal

SCHEMA_VERSION: str = "solid_next_events_v1"
SCHEMA_ORIGIN: str = "solid_next_phase1_side_channel"
TTC_MODEL_ID: str = "swept_obb_sat_v1"
JERK_UNIT: str = "m/s^3"
LEGACY_REWARD_SMOOTH_UNIT: str = "m/s^2"
QUANTILE_METHOD: str = "linear_r7"
DEFAULT_PET_RISK_THRESHOLD_S: float = 1.5
DEFAULT_MAX_INTERACTION_GAP_S: float = 15.0
STRICT_TTC_THRESHOLDS_S: tuple[float, float] = (2.0, 3.0)

Point2D = tuple[float, float]
ZoneKind = Literal["crossing", "merging"]
HeadingConvention = Literal["math_ccw", "sumo_cw_north"]
PhaseName = Literal["main", "drain"]
PhaseScopeName = Literal["main", "drain", "cross_phase"]
ScopeName = Literal["global", "near_junction", "potential_interaction_35m", "interaction"]
MergingClearanceMode = Literal["rear_past_clear_line", "entry_to_clear_line", "polygon_exit"]
DirectionFilterName = Literal["forward_or_crossing", "none"]
PETStatus = Literal[
    "valid",
    "overlap",
    "expired_gap",
    "timeout_uncleared",
    "unmatched_entry",
    "no_encounter",
]
EndReason = Literal["cleared", "timeout_uncleared", "episode_end_uncleared"]

SCOPES: tuple[ScopeName, ...] = (
    "global",
    "near_junction",
    "potential_interaction_35m",
    "interaction",
)
PHASE_SCOPES: tuple[PhaseScopeName, ...] = ("main", "drain", "cross_phase")
_VALID_PHASES = frozenset({"main", "drain"})
_VALID_ZONE_KINDS = frozenset({"crossing", "merging"})
_VALID_HEADING_CONVENTIONS = frozenset({"math_ccw", "sumo_cw_north"})
_VALID_MERGING_MODES = frozenset({"rear_past_clear_line", "entry_to_clear_line", "polygon_exit"})
_VALID_DIRECTION_FILTERS = frozenset({"forward_or_crossing", "none"})


class MetricInvariantError(ValueError):
    """Raised when a metric denominator, count, rate, geometry, or schema invariant fails."""


# ---------------------------------------------------------------------------
# Strict scalar / invariant helpers
# ---------------------------------------------------------------------------


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MetricInvariantError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MetricInvariantError(f"{name} must be an int (not bool), got {value!r}")
    if value < 0:
        raise MetricInvariantError(f"{name} must be >= 0, got {value}")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetricInvariantError(f"{name} must be a finite number (not bool), got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise MetricInvariantError(f"{name} must be finite, got {value!r}")
    return out


def _require_nonneg_float(value: Any, name: str) -> float:
    out = _require_finite_float(value, name)
    if out < 0.0:
        raise MetricInvariantError(f"{name} must be >= 0.0, got {out}")
    return out


def _require_phase(phase: str) -> PhaseName:
    if phase not in _VALID_PHASES:
        raise MetricInvariantError(f"phase must be one of {sorted(_VALID_PHASES)}, got {phase!r}")
    return phase  # type: ignore[return-value]


def _require_heading_convention(convention: str) -> HeadingConvention:
    if convention not in _VALID_HEADING_CONVENTIONS:
        raise MetricInvariantError(
            f"heading_convention must be one of {sorted(_VALID_HEADING_CONVENTIONS)}, "
            f"got {convention!r}"
        )
    return convention  # type: ignore[return-value]


def _require_point2d(pt: Any, name: str) -> Point2D:
    if not isinstance(pt, Sequence) or isinstance(pt, (str, bytes)) or len(pt) != 2:
        raise MetricInvariantError(f"{name} must be a 2-tuple of finite floats, got {pt!r}")
    return (_require_finite_float(pt[0], f"{name}[0]"), _require_finite_float(pt[1], f"{name}[1]"))


def compute_quantile(values: Sequence[float], q: float) -> float | None:
    """Deterministic linear-interpolation quantile (``linear_r7`` / NumPy ``"linear"``).

    Returns ``None`` when ``values`` is empty. Raises :class:`MetricInvariantError` if
    ``q`` is outside ``[0, 1]`` or any value is non-finite.
    """
    qf = _require_finite_float(q, "q")
    if qf < 0.0 or qf > 1.0:
        raise MetricInvariantError(f"quantile q must be in [0, 1], got {qf}")
    if not values:
        return None
    clean = sorted(_require_finite_float(v, "quantile value") for v in values)
    n = len(clean)
    if n == 1:
        return clean[0]
    pos = qf * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return clean[lo]
    frac = pos - lo
    return clean[lo] + frac * (clean[hi] - clean[lo])


def validate_ratio(
    name: str,
    count: Any,
    denominator: Any,
    *,
    reported_rate: Any = None,
    tol: float = 1e-9,
) -> float | None:
    """Validate ``count / denominator`` strictly and return ``rate`` (or ``None`` if 0/0).

    Raises :class:`MetricInvariantError` on:
    - ``denominator is None`` (missing denominator)
    - ``bool``, non-integer, or negative ``count`` or ``denominator``
    - ``denominator == 0`` with ``count > 0``
    - ``count > denominator``
    - ``denominator == 0`` and ``count == 0`` with non-``None`` ``reported_rate`` (e.g. 0.0 or NaN)
    - ``reported_rate`` non-finite, bool, or contradicting ``count / denominator`` by ``> tol``
    """
    if denominator is None:
        raise MetricInvariantError(f"{name}: missing denominator (None)")
    cnt = _require_nonneg_int(count, f"{name}.count")
    den = _require_nonneg_int(denominator, f"{name}.denominator")
    tol_f = _require_nonneg_float(tol, f"{name}.tol")

    if den == 0:
        if cnt > 0:
            raise MetricInvariantError(
                f"{name}: positive count ({cnt}) with zero denominator"
            )
        if reported_rate is not None:
            raise MetricInvariantError(
                f"{name}: zero denominator with zero count must have None rate, "
                f"got {reported_rate!r}"
            )
        return None

    if cnt > den:
        raise MetricInvariantError(
            f"{name}: count ({cnt}) exceeds denominator ({den})"
        )

    computed = cnt / float(den)
    if reported_rate is not None:
        rep = _require_finite_float(reported_rate, f"{name}.reported_rate")
        if abs(rep - computed) > tol_f:
            raise MetricInvariantError(
                f"{name}: count/rate contradiction (count={cnt}, denominator={den}, "
                f"expected={computed:.12g}, reported={rep:.12g}, tol={tol_f:.3g})"
            )
    return computed


@dataclass(frozen=True)
class RatioMetric:
    """Self-checking count / denominator / rate record."""

    name: str
    count: int
    denominator: int | None
    rate: float | None = None
    _validated_rate: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.name, "RatioMetric.name")
        validated = validate_ratio(
            self.name,
            self.count,
            self.denominator,
            reported_rate=self.rate,
        )
        object.__setattr__(self, "rate", validated)
        object.__setattr__(self, "_validated_rate", validated)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": self.count,
            "denominator": self.denominator,
            "rate": self.rate,
        }


# ---------------------------------------------------------------------------
# 2D geometry: OBB, polygon, and merging-zone boundary semantics
# ---------------------------------------------------------------------------


def sumo_angle_deg_to_math_heading_rad(angle_deg: float) -> float:
    """Convert SUMO heading (0 deg = North/+y, CW) to math heading (0 rad = East/+x, CCW)."""
    return math.radians(90.0 - _require_finite_float(angle_deg, "angle_deg"))


def _heading_basis(heading_rad: float, convention: HeadingConvention) -> tuple[Point2D, Point2D]:
    h = _require_finite_float(heading_rad, "heading_rad")
    conv = _require_heading_convention(convention)
    if conv == "math_ccw":
        ux, uy = math.cos(h), math.sin(h)
        nx, ny = -uy, ux
    else:
        # Matches src/marl_decision/envs/observation.py VehicleState
        ux, uy = math.sin(h), math.cos(h)
        nx, ny = -uy, ux
    return (ux, uy), (nx, ny)


@dataclass(frozen=True)
class OBB2D:
    """Oriented 2D rectangle centered at ``(x, y)``."""

    x: float
    y: float
    heading_rad: float
    length: float
    width: float
    heading_convention: HeadingConvention = "math_ccw"

    def __post_init__(self) -> None:
        _require_finite_float(self.x, "OBB2D.x")
        _require_finite_float(self.y, "OBB2D.y")
        _require_finite_float(self.heading_rad, "OBB2D.heading_rad")
        _require_nonneg_float(self.length, "OBB2D.length")
        _require_nonneg_float(self.width, "OBB2D.width")
        _require_heading_convention(self.heading_convention)

    def basis(self) -> tuple[Point2D, Point2D]:
        return _heading_basis(self.heading_rad, self.heading_convention)

    def corners(self) -> tuple[Point2D, Point2D, Point2D, Point2D]:
        return obb_corners(
            self.x,
            self.y,
            self.heading_rad,
            self.length,
            self.width,
            heading_convention=self.heading_convention,
        )

    def inflated(self, margin_m: float) -> OBB2D:
        m = _require_nonneg_float(margin_m, "margin_m")
        return OBB2D(
            x=self.x,
            y=self.y,
            heading_rad=self.heading_rad,
            length=self.length + 2.0 * m,
            width=self.width + 2.0 * m,
            heading_convention=self.heading_convention,
        )


def obb_corners(
    x: float,
    y: float,
    heading_rad: float,
    length: float,
    width: float,
    *,
    heading_convention: HeadingConvention = "math_ccw",
) -> tuple[Point2D, Point2D, Point2D, Point2D]:
    """Return the 4 corners of an OBB in cyclic perimeter order (FL, RL, RR, FR)."""
    cx = _require_finite_float(x, "x")
    cy = _require_finite_float(y, "y")
    hl = 0.5 * _require_nonneg_float(length, "length")
    hw = 0.5 * _require_nonneg_float(width, "width")
    (ux, uy), (nx, ny) = _heading_basis(heading_rad, heading_convention)
    return (
        (cx + hl * ux + hw * nx, cy + hl * uy + hw * ny),
        (cx - hl * ux + hw * nx, cy - hl * uy + hw * ny),
        (cx - hl * ux - hw * nx, cy - hl * uy - hw * ny),
        (cx + hl * ux - hw * nx, cy + hl * uy - hw * ny),
    )


def _cross2(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _point_on_segment(p: Point2D, a: Point2D, b: Point2D, tol: float) -> bool:
    px, py = p
    ax, ay = a
    bx, by = b
    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    seg_len = math.hypot(abx, aby)
    if seg_len <= tol:
        return math.hypot(apx, apy) <= tol
    if abs(_cross2(abx, aby, apx, apy)) > tol * seg_len:
        return False
    dot = apx * abx + apy * aby
    return -tol * seg_len <= dot <= seg_len * seg_len + tol * seg_len


def _segments_intersect(a: Point2D, b: Point2D, c: Point2D, d: Point2D, tol: float) -> bool:
    if (
        _point_on_segment(a, c, d, tol)
        or _point_on_segment(b, c, d, tol)
        or _point_on_segment(c, a, b, tol)
        or _point_on_segment(d, a, b, tol)
    ):
        return True
    abx, aby = b[0] - a[0], b[1] - a[1]
    cdx, cdy = d[0] - c[0], d[1] - c[1]
    o1 = _cross2(abx, aby, c[0] - a[0], c[1] - a[1])
    o2 = _cross2(abx, aby, d[0] - a[0], d[1] - a[1])
    o3 = _cross2(cdx, cdy, a[0] - c[0], a[1] - c[1])
    o4 = _cross2(cdx, cdy, b[0] - c[0], b[1] - c[1])
    return (o1 > 0.0) != (o2 > 0.0) and (o3 > 0.0) != (o4 > 0.0)


def _point_in_polygon(p: Point2D, polygon: Sequence[Point2D], tol: float) -> bool:
    n = len(polygon)
    for i in range(n):
        if _point_on_segment(p, polygon[i], polygon[(i + 1) % n], tol):
            return True
    px, py = p
    inside = False
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > py) != (y2 > py):
            x_hit = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_hit:
                inside = not inside
    return inside


def _point_in_obb(p: Point2D, obb: OBB2D, tol: float) -> bool:
    (ux, uy), (nx, ny) = obb.basis()
    dx = p[0] - obb.x
    dy = p[1] - obb.y
    hl = 0.5 * obb.length
    hw = 0.5 * obb.width
    return abs(dx * ux + dy * uy) <= hl + tol and abs(dx * nx + dy * ny) <= hw + tol


def _normalize_polygon(polygon: Sequence[Point2D], name: str = "polygon") -> tuple[Point2D, ...]:
    if not isinstance(polygon, Sequence) or isinstance(polygon, (str, bytes)):
        raise MetricInvariantError(f"{name} must be a sequence of (x, y) vertices")
    pts = tuple(_require_point2d(p, f"{name}[{i}]") for i, p in enumerate(polygon))
    # Drop duplicate closing vertex if provided
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-12:
        pts = pts[:-1]
    if len(pts) < 3:
        raise MetricInvariantError(f"{name} must contain at least 3 distinct vertices, got {len(pts)}")
    return pts


def obb_intersects_polygon(
    obb: OBB2D | tuple[float, float, float, float, float],
    polygon: Sequence[Point2D],
    *,
    heading_convention: HeadingConvention = "math_ccw",
    tol: float = 1e-9,
) -> bool:
    """Return True iff an OBB rectangle intersects a simple polygon (convex or concave).

    Accepts either an :class:`OBB2D` or a plain 5-tuple
    ``(x, y, heading_rad, length, width)``. Boundary contact counts as occupied
    within ``tol``.
    """
    tol_f = _require_nonneg_float(tol, "tol")
    rect = (
        obb
        if isinstance(obb, OBB2D)
        else OBB2D(
            x=obb[0],
            y=obb[1],
            heading_rad=obb[2],
            length=obb[3],
            width=obb[4],
            heading_convention=heading_convention,
        )
    )
    poly = _normalize_polygon(polygon)
    corners = rect.corners()
    # 1. Any OBB corner inside or on polygon boundary
    for c in corners:
        if _point_in_polygon(c, poly, tol_f):
            return True
    # 2. Any polygon vertex inside or on OBB boundary
    for v in poly:
        if _point_in_obb(v, rect, tol_f):
            return True
    # 3. Any edge pair intersection
    np = len(poly)
    for i in range(4):
        a = corners[i]
        b = corners[(i + 1) % 4]
        for j in range(np):
            if _segments_intersect(a, b, poly[j], poly[(j + 1) % np], tol_f):
                return True
    return False


def _directed_line_normal(
    line: tuple[Point2D, Point2D],
    flow_vec: Point2D,
    name: str,
) -> Point2D:
    p0, p1 = line
    ex, ey = p1[0] - p0[0], p1[1] - p0[1]
    elen = math.hypot(ex, ey)
    if elen <= 1e-9:
        raise MetricInvariantError(f"{name} endpoints must be distinct")
    nx, ny = -ey / elen, ex / elen
    dot = nx * flow_vec[0] + ny * flow_vec[1]
    if abs(dot) <= 1e-9:
        raise MetricInvariantError(
            f"{name} must not be parallel to entry->clear flow direction"
        )
    if dot < 0.0:
        return (-nx, -ny)
    return (nx, ny)


@dataclass(frozen=True)
class MergingBoundary:
    """Explicit boundary definition for ``kind="merging"`` conflict zones.

    Distinct from crossing-zone intersection envelopes: in ``entry_to_clear_line`` mode,
    a vehicle enters when its body intersects the merge polygon (without already being
    completely past ``downstream_clear_line``) and remains occupying the merging zone until
    ALL four OBB corners are strictly past ``downstream_clear_line`` (or it retreats
    completely behind ``upstream_entry_line`` outside the polygon).
    """

    upstream_entry_line: tuple[Point2D, Point2D]
    downstream_clear_line: tuple[Point2D, Point2D]
    clearance_mode: MergingClearanceMode = "rear_past_clear_line"
    exit_direction_xy: Point2D | None = None
    lateral_margin_m: float = 0.0
    description: str = ""
    _entry_normal: Point2D = field(default=(1.0, 0.0), init=False, repr=False)
    _clear_normal: Point2D = field(default=(1.0, 0.0), init=False, repr=False)
    _lat_axis: Point2D = field(default=(0.0, 1.0), init=False, repr=False)
    _s_entry: float = field(default=0.0, init=False, repr=False)
    _s_clear: float = field(default=0.0, init=False, repr=False)
    _line_lat_min: float = field(default=0.0, init=False, repr=False)
    _line_lat_max: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.clearance_mode not in _VALID_MERGING_MODES:
            raise MetricInvariantError(
                f"clearance_mode must be one of {sorted(_VALID_MERGING_MODES)}, "
                f"got {self.clearance_mode!r}"
            )
        _require_nonneg_float(self.lateral_margin_m, "lateral_margin_m")
        in_p0 = _require_point2d(self.upstream_entry_line[0], "upstream_entry_line[0]")
        in_p1 = _require_point2d(self.upstream_entry_line[1], "upstream_entry_line[1]")
        cl_p0 = _require_point2d(self.downstream_clear_line[0], "downstream_clear_line[0]")
        cl_p1 = _require_point2d(self.downstream_clear_line[1], "downstream_clear_line[1]")
        object.__setattr__(self, "upstream_entry_line", (in_p0, in_p1))
        object.__setattr__(self, "downstream_clear_line", (cl_p0, cl_p1))

        m_in = (0.5 * (in_p0[0] + in_p1[0]), 0.5 * (in_p0[1] + in_p1[1]))
        m_cl = (0.5 * (cl_p0[0] + cl_p1[0]), 0.5 * (cl_p0[1] + cl_p1[1]))
        flow = (m_cl[0] - m_in[0], m_cl[1] - m_in[1])
        if math.hypot(flow[0], flow[1]) <= 1e-9:
            raise MetricInvariantError(
                "upstream_entry_line and downstream_clear_line midpoints must be distinct"
            )
        entry_n = _directed_line_normal((in_p0, in_p1), flow, "upstream_entry_line")
        if self.exit_direction_xy is not None:
            ex_raw = _require_point2d(self.exit_direction_xy, "exit_direction_xy")
            ex_len = math.hypot(ex_raw[0], ex_raw[1])
            if ex_len <= 1e-9:
                raise MetricInvariantError("exit_direction_xy must be non-zero")
            clear_n = (ex_raw[0] / ex_len, ex_raw[1] / ex_len)
            object.__setattr__(self, "exit_direction_xy", clear_n)
        else:
            clear_n = _directed_line_normal((cl_p0, cl_p1), flow, "downstream_clear_line")
        lat_axis = (-clear_n[1], clear_n[0])
        s_entry = min(
            in_p0[0] * clear_n[0] + in_p0[1] * clear_n[1],
            in_p1[0] * clear_n[0] + in_p1[1] * clear_n[1],
        )
        s_clear = max(
            cl_p0[0] * clear_n[0] + cl_p0[1] * clear_n[1],
            cl_p1[0] * clear_n[0] + cl_p1[1] * clear_n[1],
        )
        cl_lat0 = cl_p0[0] * lat_axis[0] + cl_p0[1] * lat_axis[1]
        cl_lat1 = cl_p1[0] * lat_axis[0] + cl_p1[1] * lat_axis[1]
        object.__setattr__(self, "_entry_normal", entry_n)
        object.__setattr__(self, "_clear_normal", clear_n)
        object.__setattr__(self, "_lat_axis", lat_axis)
        object.__setattr__(self, "_s_entry", s_entry)
        object.__setattr__(self, "_s_clear", s_clear)
        object.__setattr__(self, "_line_lat_min", min(cl_lat0, cl_lat1))
        object.__setattr__(self, "_line_lat_max", max(cl_lat0, cl_lat1))

    def all_corners_past_clear_line(self, obb: OBB2D, *, tol: float = 1e-9) -> bool:
        nx, ny = self._clear_normal
        return all(
            (cx * nx + cy * ny) >= self._s_clear - tol
            for cx, cy in obb.corners()
        )

    def all_corners_before_entry_line(self, obb: OBB2D, *, tol: float = 1e-9) -> bool:
        p0 = self.upstream_entry_line[0]
        nx, ny = self._entry_normal
        return all(
            (cx - p0[0]) * nx + (cy - p0[1]) * ny <= tol
            for cx, cy in obb.corners()
        )

    def is_inside_exit_corridor(self, obb: OBB2D, *, tol: float = 1e-9) -> bool:
        """True iff OBB overlaps ``downstream_clear_line`` laterally and has not exited upstream/downstream."""
        nx, ny = self._clear_normal
        tx, ty = self._lat_axis
        corners = obb.corners()
        s_vals = [cx * nx + cy * ny for cx, cy in corners]
        lat_vals = [cx * tx + cy * ty for cx, cy in corners]
        s_min, s_max = min(s_vals), max(s_vals)
        lat_min, lat_max = min(lat_vals), max(lat_vals)
        lat_tol = max(tol, 1e-6)
        in_lateral_span = (
            lat_max >= self._line_lat_min - lat_tol
            and lat_min <= self._line_lat_max + lat_tol
        )
        in_longitudinal_corridor = (
            s_min < self._s_clear - tol
            and s_max > self._s_entry + tol
        )
        return in_lateral_span and in_longitudinal_corridor

    def to_dict(self) -> dict[str, Any]:
        return {
            "upstream_entry_line": [list(self.upstream_entry_line[0]), list(self.upstream_entry_line[1])],
            "downstream_clear_line": [list(self.downstream_clear_line[0]), list(self.downstream_clear_line[1])],
            "clearance_mode": self.clearance_mode,
            "exit_direction_xy": (
                list(self.exit_direction_xy) if self.exit_direction_xy is not None else None
            ),
            "lateral_margin_m": self.lateral_margin_m,
            "description": self.description,
        }


@dataclass(frozen=True)
class ZoneSpec:
    """Conflict zone specification decoupled from ``conflicts.py``.

    For ``kind="merging"``, callers MUST supply either:
    - an explicit :class:`MergingBoundary` (with ``upstream_entry_line`` and
      ``downstream_clear_line`` for directed line-clearance semantics), or
    - a non-empty ``boundary_metadata`` dict containing ``boundary_type`` (matching
      ``conflicts.py`` ``ConflictZone.to_dict()`` where the polygon already encodes the
      merging envelope).
    """

    zone_id: str
    kind: ZoneKind
    polygon: tuple[Point2D, ...]
    merging_boundary: MergingBoundary | None = None
    boundary_semantics: str = ""
    boundary_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.zone_id, "ZoneSpec.zone_id")
        if self.kind not in _VALID_ZONE_KINDS:
            raise MetricInvariantError(
                f"ZoneSpec.kind must be one of {sorted(_VALID_ZONE_KINDS)}, got {self.kind!r}"
            )
        poly = _normalize_polygon(self.polygon, "ZoneSpec.polygon")
        object.__setattr__(self, "polygon", poly)
        meta = dict(self.boundary_metadata) if self.boundary_metadata else {}
        object.__setattr__(self, "boundary_metadata", meta)
        if self.kind == "crossing":
            if self.merging_boundary is not None:
                raise MetricInvariantError(
                    f"crossing zone {self.zone_id!r} must not carry merging_boundary"
                )
            sem = self.boundary_semantics or "crossing_polygon_body_intersection"
        else:
            if self.merging_boundary is not None:
                sem = self.boundary_semantics or f"merging_{self.merging_boundary.clearance_mode}"
            elif isinstance(meta.get("boundary_type"), str) and meta["boundary_type"].strip():
                sem = self.boundary_semantics or f"merging_{meta['boundary_type'].strip()}"
            else:
                raise MetricInvariantError(
                    f"merging zone {self.zone_id!r} requires explicit merging_boundary "
                    "or boundary_metadata with 'boundary_type'"
                )
        object.__setattr__(self, "boundary_semantics", sem)

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "kind": self.kind,
            "polygon": [list(pt) for pt in self.polygon],
            "boundary_semantics": self.boundary_semantics,
            "boundary_metadata": dict(self.boundary_metadata),
            "merging_boundary": (
                self.merging_boundary.to_dict() if self.merging_boundary is not None else None
            ),
        }


def _merging_boundary_from_mapping(raw_mb: Mapping[str, Any]) -> MergingBoundary:
    entry = raw_mb.get("upstream_entry_line")
    clear = raw_mb.get("downstream_clear_line")
    if entry is None or clear is None:
        raise MetricInvariantError(
            "merging_boundary mapping requires 'upstream_entry_line' and 'downstream_clear_line'"
        )
    raw_exit_dir = raw_mb.get("exit_direction_xy")
    exit_dir = (
        _require_point2d(raw_exit_dir, "exit_direction_xy")
        if raw_exit_dir is not None
        else None
    )
    return MergingBoundary(
        upstream_entry_line=(
            _require_point2d(entry[0], "entry[0]"),
            _require_point2d(entry[1], "entry[1]"),
        ),
        downstream_clear_line=(
            _require_point2d(clear[0], "clear[0]"),
            _require_point2d(clear[1], "clear[1]"),
        ),
        clearance_mode=raw_mb.get("clearance_mode", "rear_past_clear_line"),
        exit_direction_xy=exit_dir,
        lateral_margin_m=float(raw_mb.get("lateral_margin_m", 0.0)),
        description=str(raw_mb.get("description", "")),
    )


def zone_from_mapping(data: Mapping[str, Any]) -> ZoneSpec:
    """Adapt a plain dict (e.g. ``conflicts.py`` ``ConflictZone.to_dict()``) to :class:`ZoneSpec`."""
    if not isinstance(data, Mapping):
        raise MetricInvariantError(f"zone mapping expected, got {type(data).__name__}")
    zone_id = data.get("zone_id")
    kind = data.get("kind")
    polygon = data.get("polygon")
    raw_meta = data.get("boundary_metadata")
    meta: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    raw_mb = data.get("merging_boundary")
    mb: MergingBoundary | None = None
    if raw_mb is not None:
        if isinstance(raw_mb, MergingBoundary):
            mb = raw_mb
        elif isinstance(raw_mb, Mapping):
            mb = _merging_boundary_from_mapping(raw_mb)
        else:
            raise MetricInvariantError(
                f"merging_boundary must be MergingBoundary or mapping, got {type(raw_mb).__name__}"
            )
    elif kind == "merging" and (
        meta.get("upstream_entry_line") is not None
        and meta.get("downstream_clear_line") is not None
    ):
        # Construct concrete MergingBoundary directly from conflicts.py P1-02 boundary_metadata.
        mb = _merging_boundary_from_mapping(meta)
    return ZoneSpec(
        zone_id=zone_id,  # type: ignore[arg-type]
        kind=kind,  # type: ignore[arg-type]
        polygon=polygon,  # type: ignore[arg-type]
        merging_boundary=mb,
        boundary_semantics=str(data.get("boundary_semantics", "")),
        boundary_metadata=meta,
    )


def evaluate_zone_occupancy(
    zone: ZoneSpec,
    obb: OBB2D,
    *,
    was_occupied: bool = False,
    tol: float = 1e-9,
) -> bool:
    """Evaluate single-step body occupancy using zone-kind-specific boundary semantics."""
    if zone.kind == "crossing":
        return obb_intersects_polygon(obb, zone.polygon, tol=tol)

    mb = zone.merging_boundary
    if mb is None:
        # Envelope-only merging zone adapted from conflicts.py boundary_metadata.
        return obb_intersects_polygon(obb, zone.polygon, tol=tol)
    check_obb = obb.inflated(mb.lateral_margin_m) if mb.lateral_margin_m > 0.0 else obb
    hits_poly = obb_intersects_polygon(check_obb, zone.polygon, tol=tol)
    if mb.clearance_mode == "polygon_exit":
        return hits_poly

    # rear_past_clear_line / entry_to_clear_line:
    # - Release immediately once all 4 OBB corners reach/pass downstream_clear_line (s_min >= s_clear).
    # - Occupy whenever intersecting the merge polygon.
    # - If previously occupied and outside the polygon, hold occupancy ONLY while inside the
    #   merge exit corridor (lateral span overlaps downstream_clear_line AND s_min < s_clear AND
    #   s_max > s_entry). Lateral or upstream departures clear immediately.
    if mb.all_corners_past_clear_line(check_obb, tol=tol):
        return False
    if hits_poly:
        return True
    if not was_occupied:
        return False
    return mb.is_inside_exit_corridor(check_obb, tol=tol)


# ---------------------------------------------------------------------------
# 1. Event-level PET
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OccupancySample:
    """One boolean occupancy sample for a vehicle against a conflict zone."""

    sim_time: float
    occupied: bool
    phase: PhaseName = "main"
    decision_step: int | None = None
    substep: int | None = None

    def __post_init__(self) -> None:
        _require_finite_float(self.sim_time, "OccupancySample.sim_time")
        if not isinstance(self.occupied, bool):
            raise MetricInvariantError(
                f"OccupancySample.occupied must be bool, got {self.occupied!r}"
            )
        _require_phase(self.phase)
        if self.decision_step is not None:
            _require_nonneg_int(self.decision_step, "OccupancySample.decision_step")
        if self.substep is not None:
            _require_nonneg_int(self.substep, "OccupancySample.substep")


@dataclass(frozen=True)
class OBBSample:
    """One timed OBB pose sample for evaluating body-vs-zone occupancy."""

    sim_time: float
    obb: OBB2D
    phase: PhaseName = "main"
    decision_step: int | None = None
    substep: int | None = None

    def __post_init__(self) -> None:
        _require_finite_float(self.sim_time, "OBBSample.sim_time")
        if not isinstance(self.obb, OBB2D):
            raise MetricInvariantError(f"OBBSample.obb must be OBB2D, got {type(self.obb).__name__}")
        _require_phase(self.phase)
        if self.decision_step is not None:
            _require_nonneg_int(self.decision_step, "OBBSample.decision_step")
        if self.substep is not None:
            _require_nonneg_int(self.substep, "OBBSample.substep")


@dataclass(frozen=True)
class OccupancyInterval:
    """One contiguous zone-occupancy interval for a single vehicle."""

    zone_id: str
    zone_kind: ZoneKind
    boundary_semantics: str
    vehicle_id: str
    entry_index: int
    entry_time: float
    clear_time: float | None
    cleared: bool
    end_reason: EndReason
    entry_phase: PhaseName = "main"
    clear_phase: PhaseName | None = None
    entry_decision_step: int | None = None
    entry_substep: int | None = None
    clear_decision_step: int | None = None
    clear_substep: int | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.zone_id, "OccupancyInterval.zone_id")
        if self.zone_kind not in _VALID_ZONE_KINDS:
            raise MetricInvariantError(f"invalid zone_kind: {self.zone_kind!r}")
        _require_nonempty_str(self.boundary_semantics, "OccupancyInterval.boundary_semantics")
        _require_nonempty_str(self.vehicle_id, "OccupancyInterval.vehicle_id")
        idx = _require_nonneg_int(self.entry_index, "OccupancyInterval.entry_index")
        if idx < 1:
            raise MetricInvariantError(f"entry_index must be >= 1, got {idx}")
        t_in = _require_finite_float(self.entry_time, "OccupancyInterval.entry_time")
        _require_phase(self.entry_phase)
        if not isinstance(self.cleared, bool):
            raise MetricInvariantError("OccupancyInterval.cleared must be bool")
        if self.cleared:
            if self.clear_time is None:
                raise MetricInvariantError("cleared OccupancyInterval requires clear_time")
            t_out = _require_finite_float(self.clear_time, "OccupancyInterval.clear_time")
            if t_out < t_in:
                raise MetricInvariantError(
                    f"clear_time ({t_out}) must be >= entry_time ({t_in})"
                )
            if self.clear_phase is not None:
                _require_phase(self.clear_phase)
            if self.end_reason != "cleared":
                raise MetricInvariantError(
                    f"cleared interval must have end_reason='cleared', got {self.end_reason!r}"
                )
        else:
            if self.clear_time is not None:
                raise MetricInvariantError(
                    "uncleared OccupancyInterval must have clear_time=None (no fabricated exit)"
                )
            if self.end_reason == "cleared":
                raise MetricInvariantError("uncleared interval cannot have end_reason='cleared'")

    @property
    def phase_enter(self) -> PhaseName:
        return self.entry_phase

    @property
    def phase_clear(self) -> PhaseName | None:
        return self.clear_phase

    @property
    def interval_phase_scope(self) -> PhaseScopeName:
        return _resolve_phase_scope((self.entry_phase, self.clear_phase))

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "zone_kind": self.zone_kind,
            "boundary_semantics": self.boundary_semantics,
            "vehicle_id": self.vehicle_id,
            "entry_index": self.entry_index,
            "entry_time": self.entry_time,
            "clear_time": self.clear_time,
            "cleared": self.cleared,
            "end_reason": self.end_reason,
            "entry_phase": self.entry_phase,
            "clear_phase": self.clear_phase,
            "phase_enter": self.phase_enter,
            "phase_clear": self.phase_clear,
            "interval_phase_scope": self.interval_phase_scope,
            "entry_decision_step": self.entry_decision_step,
            "entry_substep": self.entry_substep,
            "clear_decision_step": self.clear_decision_step,
            "clear_substep": self.clear_substep,
        }


def extract_occupancy_intervals_from_samples(
    zone: ZoneSpec,
    vehicle_id: str,
    samples: Sequence[OccupancySample],
    *,
    ended_by_timeout: bool = False,
) -> tuple[OccupancyInterval, ...]:
    """Build contiguous occupancy intervals from strictly increasing boolean samples.

    - ``entry_time`` is the timestamp of the first ``True`` sample of an occupancy run.
    - ``clear_time`` is the timestamp of the first ``False`` sample following that run.
    - If the series ends while ``occupied=True``, ``clear_time`` is ``None`` and
      ``cleared=False`` (never fabricated).
    """
    vid = _require_nonempty_str(vehicle_id, "vehicle_id")
    intervals: list[OccupancyInterval] = []
    prev_t: float | None = None
    active: OccupancySample | None = None
    entry_idx = 0

    for sample in samples:
        if prev_t is not None and sample.sim_time <= prev_t:
            raise MetricInvariantError(
                f"occupancy sample timestamps for ({zone.zone_id!r}, {vid!r}) must be strictly "
                f"increasing: got {sample.sim_time} after {prev_t}"
            )
        prev_t = sample.sim_time
        if sample.occupied and active is None:
            active = sample
            entry_idx += 1
        elif (not sample.occupied) and active is not None:
            intervals.append(
                OccupancyInterval(
                    zone_id=zone.zone_id,
                    zone_kind=zone.kind,
                    boundary_semantics=zone.boundary_semantics,
                    vehicle_id=vid,
                    entry_index=entry_idx,
                    entry_time=active.sim_time,
                    clear_time=sample.sim_time,
                    cleared=True,
                    end_reason="cleared",
                    entry_phase=active.phase,
                    clear_phase=sample.phase,
                    entry_decision_step=active.decision_step,
                    entry_substep=active.substep,
                    clear_decision_step=sample.decision_step,
                    clear_substep=sample.substep,
                )
            )
            active = None

    if active is not None:
        end_reason: EndReason = "timeout_uncleared" if ended_by_timeout else "episode_end_uncleared"
        intervals.append(
            OccupancyInterval(
                zone_id=zone.zone_id,
                zone_kind=zone.kind,
                boundary_semantics=zone.boundary_semantics,
                vehicle_id=vid,
                entry_index=entry_idx,
                entry_time=active.sim_time,
                clear_time=None,
                cleared=False,
                end_reason=end_reason,
                entry_phase=active.phase,
                clear_phase=None,
                entry_decision_step=active.decision_step,
                entry_substep=active.substep,
                clear_decision_step=None,
                clear_substep=None,
            )
        )
    return tuple(intervals)


def extract_occupancy_intervals_from_obbs(
    zone: ZoneSpec,
    vehicle_id: str,
    obb_samples: Sequence[OBBSample],
    *,
    ended_by_timeout: bool = False,
    tol: float = 1e-9,
) -> tuple[OccupancyInterval, ...]:
    """Evaluate actual OBB-vs-zone occupancy time series and extract intervals."""
    occ_samples: list[OccupancySample] = []
    was_occ = False
    for s in obb_samples:
        occ = evaluate_zone_occupancy(zone, s.obb, was_occupied=was_occ, tol=tol)
        occ_samples.append(
            OccupancySample(
                sim_time=s.sim_time,
                occupied=occ,
                phase=s.phase,
                decision_step=s.decision_step,
                substep=s.substep,
            )
        )
        was_occ = occ
    return extract_occupancy_intervals_from_samples(
        zone, vehicle_id, occ_samples, ended_by_timeout=ended_by_timeout
    )


def _resolve_phase_scope(phases: Iterable[PhaseName | None]) -> PhaseScopeName:
    seen = {p for p in phases if p is not None}
    if not seen or seen == {"main"}:
        return "main"
    if seen == {"drain"}:
        return "drain"
    return "cross_phase"


@dataclass(frozen=True)
class PETMatchingConfig:
    """Explicit valid interaction window and risk threshold for event-level PET."""

    max_interaction_gap_s: float = DEFAULT_MAX_INTERACTION_GAP_S
    risk_threshold_s: float = DEFAULT_PET_RISK_THRESHOLD_S

    def __post_init__(self) -> None:
        _require_nonneg_float(self.max_interaction_gap_s, "PETMatchingConfig.max_interaction_gap_s")
        _require_nonneg_float(self.risk_threshold_s, "PETMatchingConfig.risk_threshold_s")


@dataclass(frozen=True)
class PETEvent:
    """Matched or explicit non-valid PET record keyed by ``(zone_id, entity_pair, entry_index)``."""

    zone_id: str
    zone_kind: ZoneKind
    boundary_semantics: str
    entity_pair: tuple[str, str]
    pair_id: str
    entry_index: int
    status: PETStatus
    leader_id: str | None
    follower_id: str | None
    order_relation: Literal["canonical", "reverse", "simultaneous", "none"]
    leader_entry_index: int | None
    follower_entry_index: int | None
    leader_entry_time: float | None
    leader_clear_time: float | None
    follower_entry_time: float | None
    follower_clear_time: float | None
    pet_s: float | None
    overlap_duration_s: float | None
    observed_overlap_s: float | None
    is_reentry: bool
    leader_cleared: bool | None
    follower_cleared: bool | None
    end_reason: str
    entry_phase: PhaseName | None = None
    clear_phase: PhaseName | None = None
    phase_scope: PhaseScopeName = "main"
    partner_uncleared_ids: tuple[str, ...] = ()

    @property
    def match_key(self) -> tuple[str, tuple[str, str], int]:
        return (self.zone_id, self.entity_pair, self.entry_index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "zone_kind": self.zone_kind,
            "boundary_semantics": self.boundary_semantics,
            "entity_pair": list(self.entity_pair),
            "pair_id": self.pair_id,
            "entry_index": self.entry_index,
            "match_key": [self.zone_id, list(self.entity_pair), self.entry_index],
            "status": self.status,
            "leader_id": self.leader_id,
            "follower_id": self.follower_id,
            "order_relation": self.order_relation,
            "leader_entry_index": self.leader_entry_index,
            "follower_entry_index": self.follower_entry_index,
            "leader_entry_time": self.leader_entry_time,
            "leader_clear_time": self.leader_clear_time,
            "follower_entry_time": self.follower_entry_time,
            "follower_clear_time": self.follower_clear_time,
            "pet_s": self.pet_s,
            "overlap_duration_s": self.overlap_duration_s,
            "observed_overlap_s": self.observed_overlap_s,
            "is_reentry": self.is_reentry,
            "leader_cleared": self.leader_cleared,
            "follower_cleared": self.follower_cleared,
            "end_reason": self.end_reason,
            "entry_phase": self.entry_phase,
            "clear_phase": self.clear_phase,
            "phase_scope": self.phase_scope,
            "partner_uncleared_ids": list(self.partner_uncleared_ids),
        }


def _build_pair_pet_event(
    zone: ZoneSpec,
    entity_pair: tuple[str, str],
    match_entry_index: int,
    leader: OccupancyInterval,
    follower: OccupancyInterval,
    *,
    max_interaction_gap_s: float,
    observation_end_time: float | None,
) -> PETEvent:
    pair_id = f"{entity_pair[0]}|{entity_pair[1]}"
    if leader.entry_time == follower.entry_time:
        order: Literal["canonical", "reverse", "simultaneous", "none"] = "simultaneous"
    elif leader.vehicle_id == entity_pair[0]:
        order = "canonical"
    else:
        order = "reverse"

    is_reentry = (
        match_entry_index > 1
        or leader.entry_index > 1
        or follower.entry_index > 1
    )
    phase_scope = _resolve_phase_scope(
        (leader.entry_phase, leader.clear_phase, follower.entry_phase, follower.clear_phase)
    )

    if leader.clear_time is None:
        # Never fabricate PET when leader never cleared the zone.
        obs_ov: float | None = None
        if follower.clear_time is not None:
            obs_ov = max(0.0, follower.clear_time - follower.entry_time)
        elif observation_end_time is not None and observation_end_time >= follower.entry_time:
            obs_ov = observation_end_time - follower.entry_time
        return PETEvent(
            zone_id=zone.zone_id,
            zone_kind=zone.kind,
            boundary_semantics=zone.boundary_semantics,
            entity_pair=entity_pair,
            pair_id=pair_id,
            entry_index=match_entry_index,
            status="timeout_uncleared",
            leader_id=leader.vehicle_id,
            follower_id=follower.vehicle_id,
            order_relation=order,
            leader_entry_index=leader.entry_index,
            follower_entry_index=follower.entry_index,
            leader_entry_time=leader.entry_time,
            leader_clear_time=None,
            follower_entry_time=follower.entry_time,
            follower_clear_time=follower.clear_time,
            pet_s=None,
            overlap_duration_s=None,
            observed_overlap_s=obs_ov,
            is_reentry=is_reentry,
            leader_cleared=False,
            follower_cleared=follower.cleared,
            end_reason=leader.end_reason,
            entry_phase=leader.entry_phase,
            clear_phase=None,
            phase_scope=phase_scope,
            partner_uncleared_ids=(
                (leader.vehicle_id, follower.vehicle_id)
                if not follower.cleared
                else (leader.vehicle_id,)
            ),
        )

    pet_s = follower.entry_time - leader.clear_time
    if pet_s < 0.0:
        ov_dur: float | None = None
        obs_ov = None
        if follower.clear_time is not None:
            ov_dur = max(0.0, min(leader.clear_time, follower.clear_time) - max(leader.entry_time, follower.entry_time))
            obs_ov = ov_dur
        elif observation_end_time is not None and observation_end_time >= follower.entry_time:
            obs_ov = max(0.0, min(leader.clear_time, observation_end_time) - max(leader.entry_time, follower.entry_time))
        end_r = "overlap" if follower.cleared else follower.end_reason
        return PETEvent(
            zone_id=zone.zone_id,
            zone_kind=zone.kind,
            boundary_semantics=zone.boundary_semantics,
            entity_pair=entity_pair,
            pair_id=pair_id,
            entry_index=match_entry_index,
            status="overlap",
            leader_id=leader.vehicle_id,
            follower_id=follower.vehicle_id,
            order_relation=order,
            leader_entry_index=leader.entry_index,
            follower_entry_index=follower.entry_index,
            leader_entry_time=leader.entry_time,
            leader_clear_time=leader.clear_time,
            follower_entry_time=follower.entry_time,
            follower_clear_time=follower.clear_time,
            pet_s=pet_s,
            overlap_duration_s=ov_dur,
            observed_overlap_s=obs_ov,
            is_reentry=is_reentry,
            leader_cleared=True,
            follower_cleared=follower.cleared,
            end_reason=end_r,
            entry_phase=leader.entry_phase,
            clear_phase=leader.clear_phase,
            phase_scope=phase_scope,
            partner_uncleared_ids=() if follower.cleared else (follower.vehicle_id,),
        )

    # Non-overlapping encounter: exclude multi-cycle gaps strictly beyond max_interaction_gap_s
    # from the valid interaction PET denominator.
    status: PETStatus = "expired_gap" if pet_s > max_interaction_gap_s else "valid"
    end_reason = (
        "expired_gap"
        if status == "expired_gap"
        else ("cleared" if follower.cleared else follower.end_reason)
    )
    return PETEvent(
        zone_id=zone.zone_id,
        zone_kind=zone.kind,
        boundary_semantics=zone.boundary_semantics,
        entity_pair=entity_pair,
        pair_id=pair_id,
        entry_index=match_entry_index,
        status=status,
        leader_id=leader.vehicle_id,
        follower_id=follower.vehicle_id,
        order_relation=order,
        leader_entry_index=leader.entry_index,
        follower_entry_index=follower.entry_index,
        leader_entry_time=leader.entry_time,
        leader_clear_time=leader.clear_time,
        follower_entry_time=follower.entry_time,
        follower_clear_time=follower.clear_time,
        pet_s=pet_s,
        overlap_duration_s=0.0,
        observed_overlap_s=0.0,
        is_reentry=is_reentry,
        leader_cleared=True,
        follower_cleared=follower.cleared,
        end_reason=end_reason,
        entry_phase=leader.entry_phase,
        clear_phase=follower.clear_phase if follower.clear_phase is not None else leader.clear_phase,
        phase_scope=phase_scope,
        partner_uncleared_ids=() if follower.cleared else (follower.vehicle_id,),
    )


def _unmatched_interval_event(
    zone: ZoneSpec,
    entity_pair: tuple[str, str],
    match_entry_index: int,
    interval: OccupancyInterval,
) -> PETEvent:
    pair_id = f"{entity_pair[0]}|{entity_pair[1]}"
    status: PETStatus = "timeout_uncleared" if not interval.cleared else "unmatched_entry"
    return PETEvent(
        zone_id=zone.zone_id,
        zone_kind=zone.kind,
        boundary_semantics=zone.boundary_semantics,
        entity_pair=entity_pair,
        pair_id=pair_id,
        entry_index=match_entry_index,
        status=status,
        leader_id=interval.vehicle_id,
        follower_id=None,
        order_relation="none",
        leader_entry_index=interval.entry_index,
        follower_entry_index=None,
        leader_entry_time=interval.entry_time,
        leader_clear_time=interval.clear_time,
        follower_entry_time=None,
        follower_clear_time=None,
        pet_s=None,
        overlap_duration_s=None,
        observed_overlap_s=None,
        is_reentry=interval.entry_index > 1,
        leader_cleared=interval.cleared,
        follower_cleared=None,
        end_reason=interval.end_reason,
        entry_phase=interval.entry_phase,
        clear_phase=interval.clear_phase,
        phase_scope=interval.interval_phase_scope,
        partner_uncleared_ids=() if interval.cleared else (interval.vehicle_id,),
    )


def match_zone_pet_events(
    zone: ZoneSpec,
    intervals_by_vehicle: Mapping[str, Sequence[OccupancyInterval]],
    *,
    candidate_pairs: Iterable[tuple[str, str]] | None = None,
    include_no_encounter: bool = True,
    include_unmatched_entries: bool = True,
    observation_end_time: float | None = None,
    config: PETMatchingConfig | None = None,
) -> tuple[PETEvent, ...]:
    """Match actual zone occupancy intervals by ``(zone_id, entity_pair, entry_index)``.

    Sweep rules:
    - Every overlapping re-entry against a still-active opposite-entity interval produces
      its own independent ``overlap`` (or ``timeout_uncleared``) event with distinct
      ``entry_index`` — long intervals never mask a 2nd/3rd overlapping re-entry.
    - Non-overlapping encounters with ``follower_entry - leader_clear >
      config.max_interaction_gap_s`` are emitted as ``status="expired_gap"`` and excluded
      from valid PET denominators (preventing multi-cycle dilution).
    - Each event carries ``phase_scope in {"main", "drain", "cross_phase"}``.
    """
    cfg = config if config is not None else PETMatchingConfig()
    if observation_end_time is not None:
        _require_finite_float(observation_end_time, "observation_end_time")

    # Normalize & validate intervals belong to this zone
    zone_intervals: dict[str, list[OccupancyInterval]] = {}
    for vid, seq in intervals_by_vehicle.items():
        if not seq:
            continue
        cleaned = [iv for iv in seq if iv.zone_id == zone.zone_id]
        for iv in cleaned:
            if iv.vehicle_id != vid:
                raise MetricInvariantError(
                    f"interval vehicle_id {iv.vehicle_id!r} != mapping key {vid!r}"
                )
        if cleaned:
            zone_intervals[vid] = sorted(
                cleaned,
                key=lambda iv: (iv.entry_time, iv.entry_index),
            )

    pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    if candidate_pairs is not None:
        for u, v in candidate_pairs:
            uu = _require_nonempty_str(u, "candidate_pair[0]")
            vv = _require_nonempty_str(v, "candidate_pair[1]")
            if uu == vv:
                raise MetricInvariantError(f"self-pair ({uu!r}, {vv!r}) is invalid for PET")
            canon = (uu, vv) if uu < vv else (vv, uu)
            if canon not in seen_pairs:
                seen_pairs.add(canon)
                pairs.append(canon)
    else:
        vids = sorted(zone_intervals.keys())
        for i in range(len(vids)):
            for j in range(i + 1, len(vids)):
                pairs.append((vids[i], vids[j]))

    events: list[PETEvent] = []
    for entity_pair in pairs:
        a, b = entity_pair
        ivs_a = zone_intervals.get(a, [])
        ivs_b = zone_intervals.get(b, [])
        if not ivs_a or not ivs_b:
            if include_no_encounter:
                uncleared = tuple(
                    iv.vehicle_id for iv in (*ivs_a, *ivs_b) if not iv.cleared
                )
                events.append(
                    PETEvent(
                        zone_id=zone.zone_id,
                        zone_kind=zone.kind,
                        boundary_semantics=zone.boundary_semantics,
                        entity_pair=entity_pair,
                        pair_id=f"{a}|{b}",
                        entry_index=0,
                        status="no_encounter",
                        leader_id=None,
                        follower_id=None,
                        order_relation="none",
                        leader_entry_index=None,
                        follower_entry_index=None,
                        leader_entry_time=None,
                        leader_clear_time=None,
                        follower_entry_time=None,
                        follower_clear_time=None,
                        pet_s=None,
                        overlap_duration_s=None,
                        observed_overlap_s=None,
                        is_reentry=False,
                        leader_cleared=None,
                        follower_cleared=None,
                        end_reason="no_encounter",
                        phase_scope=_resolve_phase_scope(
                            p
                            for iv in (*ivs_a, *ivs_b)
                            for p in (iv.entry_phase, iv.clear_phase)
                        ),
                        partner_uncleared_ids=uncleared,
                    )
                )
            continue

        merged = sorted(
            [*ivs_a, *ivs_b],
            key=lambda iv: (
                iv.entry_time,
                math.inf if iv.clear_time is None else iv.clear_time,
                0 if iv.vehicle_id == a else 1,
                iv.entry_index,
            ),
        )

        active_by_veh: dict[str, list[OccupancyInterval]] = {a: [], b: []}
        pending: OccupancyInterval | None = None
        match_idx = 0
        for iv in merged:
            # Prune intervals that already cleared at or before iv.entry_time.
            for side in (a, b):
                active_by_veh[side] = [
                    act
                    for act in active_by_veh[side]
                    if act.clear_time is None or act.clear_time > iv.entry_time
                ]
            opp_side = b if iv.vehicle_id == a else a
            opp_active = active_by_veh[opp_side]

            if opp_active:
                # Every overlapping re-entry against a still-active opposite-entity
                # interval emits its own independent overlap / timeout_uncleared event.
                for opp in opp_active:
                    match_idx += 1
                    events.append(
                        _build_pair_pet_event(
                            zone,
                            entity_pair,
                            match_idx,
                            opp,
                            iv,
                            max_interaction_gap_s=cfg.max_interaction_gap_s,
                            observation_end_time=observation_end_time,
                        )
                    )
                    if pending is opp:
                        pending = None
                if pending is not None and pending.vehicle_id == iv.vehicle_id:
                    if include_unmatched_entries or not pending.cleared:
                        match_idx += 1
                        events.append(_unmatched_interval_event(zone, entity_pair, match_idx, pending))
                    pending = None
            elif pending is None:
                pending = iv
            elif pending.vehicle_id == iv.vehicle_id:
                # Same entity entered again before partner appeared (no overlap): keep
                # fresher entry for matching and surface earlier entry without fabricating PET.
                if include_unmatched_entries or not pending.cleared:
                    match_idx += 1
                    events.append(_unmatched_interval_event(zone, entity_pair, match_idx, pending))
                pending = iv
            else:
                match_idx += 1
                events.append(
                    _build_pair_pet_event(
                        zone,
                        entity_pair,
                        match_idx,
                        pending,
                        iv,
                        max_interaction_gap_s=cfg.max_interaction_gap_s,
                        observation_end_time=observation_end_time,
                    )
                )
                pending = None

            active_by_veh[iv.vehicle_id].append(iv)

        if pending is not None and (include_unmatched_entries or not pending.cleared):
            match_idx += 1
            events.append(_unmatched_interval_event(zone, entity_pair, match_idx, pending))

    return tuple(events)


def partition_pet_events_by_phase(
    events: Sequence[PETEvent],
) -> dict[PhaseScopeName, tuple[PETEvent, ...]]:
    """Partition PET events strictly into ``main``, ``drain``, and ``cross_phase``."""
    buckets: dict[PhaseScopeName, list[PETEvent]] = {ps: [] for ps in PHASE_SCOPES}
    for ev in events:
        if ev.phase_scope not in buckets:
            raise MetricInvariantError(f"invalid PETEvent.phase_scope={ev.phase_scope!r}")
        buckets[ev.phase_scope].append(ev)
    return {ps: tuple(buckets[ps]) for ps in PHASE_SCOPES}


def _non_overlap_pet_stats(vals: Sequence[float]) -> dict[str, Any]:
    if not vals:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "p05": None,
            "p50": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": len(vals),
        "min": min(vals),
        "mean": sum(vals) / float(len(vals)),
        "p05": compute_quantile(vals, 0.05),
        "p50": compute_quantile(vals, 0.50),
        "p95": compute_quantile(vals, 0.95),
        "max": max(vals),
    }


def _overlap_duration_stats(vals: Sequence[float]) -> dict[str, Any]:
    if not vals:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": len(vals),
        "min": min(vals),
        "mean": sum(vals) / float(len(vals)),
        "p95": compute_quantile(vals, 0.95),
        "max": max(vals),
    }


@dataclass(frozen=True)
class PETSummary:
    """Separated PET summary: plain non-overlap PET, overlap duration, and combined risk rate."""

    phase_scope: PhaseScopeName | Literal["all_separated"]
    risk_threshold_s: float
    max_interaction_gap_s: float
    valid_encounter_count: int
    non_overlap_count: int
    non_overlap_pet_stats: Mapping[str, Any]
    short_non_overlap_pet_count: int
    short_non_overlap_pet_rate: float | None
    overlap_count: int
    overlap_uncleared_duration_count: int
    overlap_rate: float | None
    overlap_duration_stats: Mapping[str, Any]
    combined_risk_count: int
    combined_risk_rate: float | None
    expired_gap_count: int
    timeout_uncleared_count: int
    unmatched_entry_count: int
    no_encounter_count: int
    reentry_event_count: int
    reverse_order_count: int
    min_pet_s: float | None

    def __post_init__(self) -> None:
        _require_nonneg_float(self.risk_threshold_s, "PETSummary.risk_threshold_s")
        _require_nonneg_float(self.max_interaction_gap_s, "PETSummary.max_interaction_gap_s")
        if self.non_overlap_count + self.overlap_count != self.valid_encounter_count:
            raise MetricInvariantError(
                f"non_overlap_count ({self.non_overlap_count}) + overlap_count ({self.overlap_count}) "
                f"!= valid_encounter_count ({self.valid_encounter_count})"
            )
        if self.combined_risk_count != self.overlap_count + self.short_non_overlap_pet_count:
            raise MetricInvariantError(
                f"combined_risk_count ({self.combined_risk_count}) != "
                f"overlap_count ({self.overlap_count}) + "
                f"short_non_overlap_pet_count ({self.short_non_overlap_pet_count})"
            )
        r_short = validate_ratio(
            "short_non_overlap_pet_rate",
            self.short_non_overlap_pet_count,
            self.non_overlap_count,
            reported_rate=self.short_non_overlap_pet_rate,
        )
        r_ov = validate_ratio(
            "overlap_rate",
            self.overlap_count,
            self.valid_encounter_count,
            reported_rate=self.overlap_rate,
        )
        r_comb = validate_ratio(
            "combined_risk_rate",
            self.combined_risk_count,
            self.valid_encounter_count,
            reported_rate=self.combined_risk_rate,
        )
        object.__setattr__(self, "short_non_overlap_pet_rate", r_short)
        object.__setattr__(self, "overlap_rate", r_ov)
        object.__setattr__(self, "combined_risk_rate", r_comb)
        object.__setattr__(self, "non_overlap_pet_stats", dict(self.non_overlap_pet_stats))
        object.__setattr__(self, "overlap_duration_stats", dict(self.overlap_duration_stats))

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_scope": self.phase_scope,
            "risk_threshold_s": self.risk_threshold_s,
            "max_interaction_gap_s": self.max_interaction_gap_s,
            "valid_encounter_count": self.valid_encounter_count,
            "non_overlap": {
                "count": self.non_overlap_count,
                "pet_stats_s": dict(self.non_overlap_pet_stats),
                "short_pet_count": self.short_non_overlap_pet_count,
                "short_pet_rate": self.short_non_overlap_pet_rate,
                "denominator_name": "non_overlap_count",
            },
            "overlap": {
                "count": self.overlap_count,
                "uncleared_duration_count": self.overlap_uncleared_duration_count,
                "rate": self.overlap_rate,
                "duration_stats_s": dict(self.overlap_duration_stats),
                "denominator_name": "valid_encounter_count",
            },
            "combined_risk": {
                "count": self.combined_risk_count,
                "rate": self.combined_risk_rate,
                "denominator_name": "valid_encounter_count",
            },
            "non_overlap_count": self.non_overlap_count,
            "non_overlap_pet_stats": dict(self.non_overlap_pet_stats),
            "short_non_overlap_pet_count": self.short_non_overlap_pet_count,
            "short_non_overlap_pet_rate": self.short_non_overlap_pet_rate,
            "overlap_count": self.overlap_count,
            "overlap_uncleared_duration_count": self.overlap_uncleared_duration_count,
            "overlap_rate": self.overlap_rate,
            "overlap_duration_stats": dict(self.overlap_duration_stats),
            "combined_risk_count": self.combined_risk_count,
            "combined_risk_rate": self.combined_risk_rate,
            "expired_gap_count": self.expired_gap_count,
            "timeout_uncleared_count": self.timeout_uncleared_count,
            "unmatched_entry_count": self.unmatched_entry_count,
            "no_encounter_count": self.no_encounter_count,
            "reentry_event_count": self.reentry_event_count,
            "reverse_order_count": self.reverse_order_count,
            "min_pet_s": self.min_pet_s,
            # Back-compat summary aliases matching Phase 1 initial keys:
            "computed_event_count": self.valid_encounter_count,
            "valid_non_overlapping_count": self.non_overlap_count,
            "below_threshold_count": self.combined_risk_count,
            "below_threshold_rate": self.combined_risk_rate,
        }


def build_pet_summary(
    events: Sequence[PETEvent],
    *,
    risk_threshold_s: float = DEFAULT_PET_RISK_THRESHOLD_S,
    max_interaction_gap_s: float = DEFAULT_MAX_INTERACTION_GAP_S,
    phase_scope: PhaseScopeName | Literal["all_separated"] = "main",
) -> PETSummary:
    """Build a strictly separated :class:`PETSummary` excluding expired/uncleared/no-encounter."""
    thr = _require_nonneg_float(risk_threshold_s, "risk_threshold_s")
    max_gap = _require_nonneg_float(max_interaction_gap_s, "max_interaction_gap_s")
    if phase_scope != "all_separated":
        if phase_scope not in PHASE_SCOPES:
            raise MetricInvariantError(f"invalid phase_scope={phase_scope!r}")
        scoped_events = [e for e in events if e.phase_scope == phase_scope]
    else:
        scoped_events = list(events)

    non_overlap_pets = [
        e.pet_s
        for e in scoped_events
        if e.status == "valid" and e.pet_s is not None and e.pet_s >= 0.0 and e.pet_s <= max_gap
    ]
    expired_events = [
        e
        for e in scoped_events
        if e.status == "expired_gap"
        or (e.status == "valid" and e.pet_s is not None and e.pet_s > max_gap)
    ]
    overlap_events = [e for e in scoped_events if e.status == "overlap"]
    pos_overlap_durs = [
        e.overlap_duration_s
        for e in overlap_events
        if e.overlap_duration_s is not None and e.overlap_duration_s > 0.0
    ]
    ov_uncleared_cnt = sum(1 for e in overlap_events if e.overlap_duration_s is None)
    all_computed_pets = [
        *non_overlap_pets,
        *(e.pet_s for e in overlap_events if e.pet_s is not None),
    ]

    non_ov_cnt = len(non_overlap_pets)
    ov_cnt = len(overlap_events)
    valid_enc_cnt = non_ov_cnt + ov_cnt
    short_non_ov_cnt = sum(1 for p in non_overlap_pets if p < thr)
    comb_cnt = ov_cnt + short_non_ov_cnt

    return PETSummary(
        phase_scope=phase_scope,
        risk_threshold_s=thr,
        max_interaction_gap_s=max_gap,
        valid_encounter_count=valid_enc_cnt,
        non_overlap_count=non_ov_cnt,
        non_overlap_pet_stats=_non_overlap_pet_stats(non_overlap_pets),
        short_non_overlap_pet_count=short_non_ov_cnt,
        short_non_overlap_pet_rate=validate_ratio("short_non_overlap_pet_rate", short_non_ov_cnt, non_ov_cnt),
        overlap_count=ov_cnt,
        overlap_uncleared_duration_count=ov_uncleared_cnt,
        overlap_rate=validate_ratio("overlap_rate", ov_cnt, valid_enc_cnt),
        overlap_duration_stats=_overlap_duration_stats(pos_overlap_durs),
        combined_risk_count=comb_cnt,
        combined_risk_rate=validate_ratio("combined_risk_rate", comb_cnt, valid_enc_cnt),
        expired_gap_count=len(expired_events),
        timeout_uncleared_count=sum(1 for e in scoped_events if e.status == "timeout_uncleared"),
        unmatched_entry_count=sum(1 for e in scoped_events if e.status == "unmatched_entry"),
        no_encounter_count=sum(1 for e in scoped_events if e.status == "no_encounter"),
        reentry_event_count=sum(1 for e in scoped_events if e.is_reentry),
        reverse_order_count=sum(1 for e in scoped_events if e.order_relation == "reverse"),
        min_pet_s=min(all_computed_pets) if all_computed_pets else None,
    )


def summarize_pet_events(
    events: Sequence[PETEvent],
    *,
    risk_threshold_s: float = DEFAULT_PET_RISK_THRESHOLD_S,
    max_interaction_gap_s: float = DEFAULT_MAX_INTERACTION_GAP_S,
    phase_scope: PhaseScopeName | Literal["all_separated"] = "all_separated",
) -> dict[str, Any]:
    """Summarize PET events with separated non-overlap, overlap, and combined-risk blocks.

    When ``phase_scope="all_separated"`` (default), returns the overall summary dict plus
    a ``by_phase`` dict separating ``main``, ``drain``, and ``cross_phase``.
    """
    summary = build_pet_summary(
        events,
        risk_threshold_s=risk_threshold_s,
        max_interaction_gap_s=max_interaction_gap_s,
        phase_scope=phase_scope,
    )
    out = summary.to_dict()
    if phase_scope == "all_separated":
        out["by_phase"] = {
            ps: build_pet_summary(
                events,
                risk_threshold_s=risk_threshold_s,
                max_interaction_gap_s=max_interaction_gap_s,
                phase_scope=ps,
            ).to_dict()
            for ps in PHASE_SCOPES
        }
    return out


# ---------------------------------------------------------------------------
# 2. Independent swept OBB/SAT TTC (strict < 2.0 s and < 3.0 s, shared denom)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OBBKinematics:
    """Self-contained kinematic OBB state for independent TTC evaluation."""

    veh_id: str
    x: float
    y: float
    heading_rad: float
    length: float
    width: float
    vx: float | None = None
    vy: float | None = None
    speed: float | None = None
    heading_convention: HeadingConvention = "math_ccw"
    role: Literal["av", "cyclist", "motor", "other"] = "other"

    def __post_init__(self) -> None:
        _require_nonempty_str(self.veh_id, "OBBKinematics.veh_id")
        _require_finite_float(self.x, "OBBKinematics.x")
        _require_finite_float(self.y, "OBBKinematics.y")
        _require_finite_float(self.heading_rad, "OBBKinematics.heading_rad")
        _require_nonneg_float(self.length, "OBBKinematics.length")
        _require_nonneg_float(self.width, "OBBKinematics.width")
        _require_heading_convention(self.heading_convention)
        (ux, uy), _ = _heading_basis(self.heading_rad, self.heading_convention)
        if self.vx is None or self.vy is None:
            if self.speed is None:
                raise MetricInvariantError(
                    f"OBBKinematics({self.veh_id!r}) requires either (vx, vy) or speed"
                )
            spd = _require_nonneg_float(self.speed, "OBBKinematics.speed")
            vx_f = spd * ux if self.vx is None else _require_finite_float(self.vx, "vx")
            vy_f = spd * uy if self.vy is None else _require_finite_float(self.vy, "vy")
            object.__setattr__(self, "vx", vx_f)
            object.__setattr__(self, "vy", vy_f)
            object.__setattr__(self, "speed", math.hypot(vx_f, vy_f))
        else:
            vx_f = _require_finite_float(self.vx, "vx")
            vy_f = _require_finite_float(self.vy, "vy")
            object.__setattr__(self, "vx", vx_f)
            object.__setattr__(self, "vy", vy_f)
            spd_val = math.hypot(vx_f, vy_f) if self.speed is None else _require_nonneg_float(self.speed, "speed")
            object.__setattr__(self, "speed", spd_val)

    def basis(self) -> tuple[Point2D, Point2D]:
        return _heading_basis(self.heading_rad, self.heading_convention)


@dataclass(frozen=True)
class TTCConfig:
    """Fixed independent TTC specification; never borrows reward/shield/cyc_ttc3 thresholds."""

    prediction_horizon_s: float = 3.0
    margin_m: float = 0.0
    direction_filter: DirectionFilterName = "forward_or_crossing"
    min_active_speed_mps: float = 0.25
    rear_align_cos_threshold: float = 0.7
    lt_2s_threshold_s: float = 2.0
    lt_3s_threshold_s: float = 3.0
    require_closing: bool = True

    def __post_init__(self) -> None:
        h = _require_finite_float(self.prediction_horizon_s, "TTCConfig.prediction_horizon_s")
        if h < 3.0:
            raise MetricInvariantError(
                f"TTCConfig.prediction_horizon_s must be >= 3.0 to evaluate strict < 3.0 s "
                f"without truncation (legacy cyc_ttc3 bug guard), got {h}"
            )
        _require_nonneg_float(self.margin_m, "TTCConfig.margin_m")
        if self.direction_filter not in _VALID_DIRECTION_FILTERS:
            raise MetricInvariantError(
                f"direction_filter must be one of {sorted(_VALID_DIRECTION_FILTERS)}, "
                f"got {self.direction_filter!r}"
            )
        _require_nonneg_float(self.min_active_speed_mps, "TTCConfig.min_active_speed_mps")
        c = _require_finite_float(self.rear_align_cos_threshold, "TTCConfig.rear_align_cos_threshold")
        if c < -1.0 or c > 1.0:
            raise MetricInvariantError(
                f"rear_align_cos_threshold must be in [-1, 1], got {c}"
            )
        t2 = _require_finite_float(self.lt_2s_threshold_s, "TTCConfig.lt_2s_threshold_s")
        t3 = _require_finite_float(self.lt_3s_threshold_s, "TTCConfig.lt_3s_threshold_s")
        if not (0.0 < t2 < t3 <= h):
            raise MetricInvariantError(
                f"TTC thresholds must satisfy 0 < lt_2s ({t2}) < lt_3s ({t3}) <= horizon ({h})"
            )
        if not isinstance(self.require_closing, bool):
            raise MetricInvariantError(
                f"TTCConfig.require_closing must be bool, got {self.require_closing!r}"
            )

    def spec_key(self) -> tuple[Any, ...]:
        return (
            TTC_MODEL_ID,
            self.direction_filter,
            self.prediction_horizon_s,
            self.margin_m,
            self.min_active_speed_mps,
            self.rear_align_cos_threshold,
            self.lt_2s_threshold_s,
            self.lt_3s_threshold_s,
            self.require_closing,
        )


def passes_direction_filter(
    ego: OBBKinematics,
    other: OBBKinematics,
    config: TTCConfig,
) -> tuple[bool, str]:
    """Check whether ``(ego, other)`` enters the fixed TTC evaluation denominator."""
    if config.direction_filter == "none":
        return True, "included"

    ego_spd = ego.speed if ego.speed is not None else math.hypot(ego.vx or 0.0, ego.vy or 0.0)
    oth_spd = other.speed if other.speed is not None else math.hypot(other.vx or 0.0, other.vy or 0.0)
    if ego_spd < config.min_active_speed_mps and oth_spd < config.min_active_speed_mps:
        return False, "excluded_stationary"

    (ux_e, uy_e), _ = ego.basis()
    (ux_o, uy_o), _ = other.basis()
    dx = other.x - ego.x
    dy = other.y - ego.y
    rel_long = dx * ux_e + dy * uy_e
    cos_hdg = ux_e * ux_o + uy_e * uy_o
    if rel_long < -0.5 * ego.length and cos_hdg > config.rear_align_cos_threshold:
        return False, "excluded_rear_aligned"
    return True, "included"


def compute_swept_obb_ttc(
    ego: OBBKinematics,
    other: OBBKinematics,
    *,
    margin_m: float = 0.0,
    horizon_s: float = 3.0,
    require_closing: bool = True,
) -> float | None:
    """Exact continuous 2D swept OBB/SAT time-to-collision within ``[0, horizon_s]``.

    Returns:
        - ``0.0`` if inflated OBBs already overlap at ``t = 0`` and are closing in or coincident.
        - Exact earliest contact time ``t_enter in (0.0, horizon_s]`` (inclusive of ``horizon_s``).
        - ``None`` if separated across ``[0.0, horizon_s]``, moving apart/stationary while
          already overlapping, or first contact occurs strictly after ``horizon_s``.
    """
    h = _require_nonneg_float(horizon_s, "horizon_s")
    half_margin = 0.5 * _require_nonneg_float(margin_m, "margin_m")

    rx = other.x - ego.x
    ry = other.y - ego.y
    vx1 = ego.vx if ego.vx is not None else 0.0
    vy1 = ego.vy if ego.vy is not None else 0.0
    vx2 = other.vx if other.vx is not None else 0.0
    vy2 = other.vy if other.vy is not None else 0.0
    wx = vx2 - vx1
    wy = vy2 - vy1

    ihl1 = 0.5 * ego.length + half_margin
    ihw1 = 0.5 * ego.width + half_margin
    ihl2 = 0.5 * other.length + half_margin
    ihw2 = 0.5 * other.width + half_margin

    # Exact circumcircle broad-phase using exact inflated half-extents.
    r_bound = math.hypot(ihl1, ihw1) + math.hypot(ihl2, ihw2)
    rb_sq = r_bound * r_bound
    dist_sq = rx * rx + ry * ry
    if dist_sq > rb_sq:
        r_dot_w = rx * wx + ry * wy
        if r_dot_w >= 0.0:
            return None
        v_rel_sq = wx * wx + wy * wy
        if v_rel_sq <= 1e-12:
            return None
        t_star = -r_dot_w / v_rel_sq
        if t_star > h:
            t_star = h
        cx = rx + wx * t_star
        cy = ry + wy * t_star
        if cx * cx + cy * cy > rb_sq:
            return None

    (u1x, u1y), (n1x, n1y) = ego.basis()
    (u2x, u2y), (n2x, n2y) = other.basis()
    c12 = abs(u1x * u2x + u1y * u2y)
    s12 = abs(u1x * n2x + u1y * n2y)

    t_enter = 0.0
    t_exit = h

    axes = (
        (u1x, u1y, ihl1 + ihl2 * c12 + ihw2 * s12),
        (n1x, n1y, ihw1 + ihl2 * s12 + ihw2 * c12),
        (u2x, u2y, ihl1 * c12 + ihw1 * s12 + ihl2),
        (n2x, n2y, ihl1 * s12 + ihw1 * c12 + ihw2),
    )
    for ax, ay, radius in axes:
        d0 = rx * ax + ry * ay
        dv = wx * ax + wy * ay
        if abs(dv) <= 1e-12:
            if abs(d0) > radius:
                return None
        else:
            t0 = (-radius - d0) / dv
            t1 = (radius - d0) / dv
            if t0 > t1:
                t0, t1 = t1, t0
            if t0 > t_enter:
                t_enter = t0
            if t1 < t_exit:
                t_exit = t1
            if t_enter > t_exit:
                return None

    if t_enter <= 0.0:
        if dist_sq <= 1e-12:
            return 0.0
        if not require_closing:
            return 0.0
        return 0.0 if (rx * wx + ry * wy) < 0.0 else None
    if t_enter > h:
        return None
    return t_enter


@dataclass(frozen=True)
class TTCPairResult:
    """Single evaluated or excluded TTC pair record."""

    ego_id: str
    other_id: str
    pair_type: Literal["av_cyclist", "av_motor", "other"]
    phase: PhaseName
    sim_time: float
    included: bool
    filter_reason: str
    ttc_s: float | None
    lt_2s: bool
    lt_3s: bool
    decision_step: int | None = None
    substep: int | None = None


def _classify_pair_type(
    ego: OBBKinematics,
    other: OBBKinematics,
) -> Literal["av_cyclist", "av_motor", "other"]:
    roles = {ego.role, other.role}
    if "av" in roles and "cyclist" in roles:
        return "av_cyclist"
    if roles == {"av"} or roles == {"av", "motor"}:
        return "av_motor"
    return "other"


@dataclass(frozen=True)
class TTCSummary:
    """Simultaneous strict ``< 2.0 s`` and ``< 3.0 s`` TTC summary with full config provenance.

    Reports BOTH risk-rate definitions strictly separated:
    - Pair-instance risk rate (``evaluated_pair_instances`` denominator)
    - Physical substep risk rate (``evaluated_substeps`` denominator, keyed by
      ``(run_id, env_id, episode_id, decision_step, substep)``)
    """

    model_id: str
    legacy_cyc_ttc3_reused: bool
    direction_filter: DirectionFilterName
    prediction_horizon_s: float
    margin_m: float
    denominator_unit: str
    phase: PhaseName
    pair_type: str
    evaluated_pair_instances: int
    pair_instance_ttc_lt_2s_count: int
    pair_instance_ttc_lt_3s_count: int
    pair_instance_ttc_lt_2s_rate: float | None
    pair_instance_ttc_lt_3s_rate: float | None
    min_ttc_s: float | None
    beyond_horizon_pairs: int
    excluded_stationary_pairs: int
    excluded_rear_aligned_pairs: int
    min_active_speed_mps: float = 0.25
    rear_align_cos_threshold: float = 0.7
    lt_2s_threshold_s: float = 2.0
    lt_3s_threshold_s: float = 3.0
    require_closing: bool = True
    evaluated_substeps: int = 0
    substep_ttc_lt_2s_count: int = 0
    substep_ttc_lt_3s_count: int = 0
    substep_ttc_lt_2s_rate: float | None = None
    substep_ttc_lt_3s_rate: float | None = None

    def __post_init__(self) -> None:
        if self.legacy_cyc_ttc3_reused:
            raise MetricInvariantError("solid_next_events_v1 must never reuse legacy cyc_ttc3")
        _require_nonneg_float(self.min_active_speed_mps, "TTCSummary.min_active_speed_mps")
        c = _require_finite_float(self.rear_align_cos_threshold, "TTCSummary.rear_align_cos_threshold")
        if c < -1.0 or c > 1.0:
            raise MetricInvariantError(f"rear_align_cos_threshold must be in [-1, 1], got {c}")
        t2 = _require_finite_float(self.lt_2s_threshold_s, "TTCSummary.lt_2s_threshold_s")
        t3 = _require_finite_float(self.lt_3s_threshold_s, "TTCSummary.lt_3s_threshold_s")
        if not (0.0 < t2 < t3 <= self.prediction_horizon_s):
            raise MetricInvariantError(
                f"TTC thresholds must satisfy 0 < lt_2s ({t2}) < lt_3s ({t3}) <= horizon ({self.prediction_horizon_s})"
            )
        if not isinstance(self.require_closing, bool):
            raise MetricInvariantError("TTCSummary.require_closing must be bool")

        pr2 = validate_ratio(
            "pair_instance_ttc_lt_2s",
            self.pair_instance_ttc_lt_2s_count,
            self.evaluated_pair_instances,
            reported_rate=self.pair_instance_ttc_lt_2s_rate,
        )
        pr3 = validate_ratio(
            "pair_instance_ttc_lt_3s",
            self.pair_instance_ttc_lt_3s_count,
            self.evaluated_pair_instances,
            reported_rate=self.pair_instance_ttc_lt_3s_rate,
        )
        if self.pair_instance_ttc_lt_2s_count > self.pair_instance_ttc_lt_3s_count:
            raise MetricInvariantError(
                f"pair_instance_ttc_lt_2s_count ({self.pair_instance_ttc_lt_2s_count}) "
                f"cannot exceed pair_instance_ttc_lt_3s_count ({self.pair_instance_ttc_lt_3s_count})"
            )

        sr2 = validate_ratio(
            "substep_ttc_lt_2s",
            self.substep_ttc_lt_2s_count,
            self.evaluated_substeps,
            reported_rate=self.substep_ttc_lt_2s_rate,
        )
        sr3 = validate_ratio(
            "substep_ttc_lt_3s",
            self.substep_ttc_lt_3s_count,
            self.evaluated_substeps,
            reported_rate=self.substep_ttc_lt_3s_rate,
        )
        if self.substep_ttc_lt_2s_count > self.substep_ttc_lt_3s_count:
            raise MetricInvariantError(
                f"substep_ttc_lt_2s_count ({self.substep_ttc_lt_2s_count}) "
                f"cannot exceed substep_ttc_lt_3s_count ({self.substep_ttc_lt_3s_count})"
            )

        object.__setattr__(self, "pair_instance_ttc_lt_2s_rate", pr2)
        object.__setattr__(self, "pair_instance_ttc_lt_3s_rate", pr3)
        object.__setattr__(self, "substep_ttc_lt_2s_rate", sr2)
        object.__setattr__(self, "substep_ttc_lt_3s_rate", sr3)

    def spec_key(self) -> tuple[Any, ...]:
        return (
            self.model_id,
            self.direction_filter,
            self.prediction_horizon_s,
            self.margin_m,
            self.min_active_speed_mps,
            self.rear_align_cos_threshold,
            self.lt_2s_threshold_s,
            self.lt_3s_threshold_s,
            self.require_closing,
            self.denominator_unit,
        )

    @property
    def denominator(self) -> int:
        return self.evaluated_pair_instances

    @property
    def count_lt_2s(self) -> int:
        return self.pair_instance_ttc_lt_2s_count

    @property
    def count_lt_3s(self) -> int:
        return self.pair_instance_ttc_lt_3s_count

    @property
    def rate_lt_2s(self) -> float | None:
        return self.pair_instance_ttc_lt_2s_rate

    @property
    def rate_lt_3s(self) -> float | None:
        return self.pair_instance_ttc_lt_3s_rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "legacy_cyc_ttc3_reused": self.legacy_cyc_ttc3_reused,
            "direction_filter": self.direction_filter,
            "prediction_horizon_s": self.prediction_horizon_s,
            "margin_m": self.margin_m,
            "min_active_speed_mps": self.min_active_speed_mps,
            "rear_align_cos_threshold": self.rear_align_cos_threshold,
            "lt_2s_threshold_s": self.lt_2s_threshold_s,
            "lt_3s_threshold_s": self.lt_3s_threshold_s,
            "require_closing": self.require_closing,
            "denominator_unit": self.denominator_unit,
            "phase": self.phase,
            "pair_type": self.pair_type,
            "evaluated_pair_instances": self.evaluated_pair_instances,
            "pair_instance_ttc_lt_2s_count": self.pair_instance_ttc_lt_2s_count,
            "pair_instance_ttc_lt_3s_count": self.pair_instance_ttc_lt_3s_count,
            "pair_instance_ttc_lt_2s_rate": self.pair_instance_ttc_lt_2s_rate,
            "pair_instance_ttc_lt_3s_rate": self.pair_instance_ttc_lt_3s_rate,
            "evaluated_substeps": self.evaluated_substeps,
            "substep_ttc_lt_2s_count": self.substep_ttc_lt_2s_count,
            "substep_ttc_lt_3s_count": self.substep_ttc_lt_3s_count,
            "substep_ttc_lt_2s_rate": self.substep_ttc_lt_2s_rate,
            "substep_ttc_lt_3s_rate": self.substep_ttc_lt_3s_rate,
            "pair_instance": {
                "denominator": self.evaluated_pair_instances,
                "count_lt_2s": self.pair_instance_ttc_lt_2s_count,
                "count_lt_3s": self.pair_instance_ttc_lt_3s_count,
                "rate_lt_2s": self.pair_instance_ttc_lt_2s_rate,
                "rate_lt_3s": self.pair_instance_ttc_lt_3s_rate,
            },
            "physical_substep": {
                "denominator": self.evaluated_substeps,
                "count_lt_2s": self.substep_ttc_lt_2s_count,
                "count_lt_3s": self.substep_ttc_lt_3s_count,
                "rate_lt_2s": self.substep_ttc_lt_2s_rate,
                "rate_lt_3s": self.substep_ttc_lt_3s_rate,
            },
            # Back-compat pair-instance aliases
            "denominator": self.evaluated_pair_instances,
            "count_lt_2s": self.pair_instance_ttc_lt_2s_count,
            "count_lt_3s": self.pair_instance_ttc_lt_3s_count,
            "rate_lt_2s": self.pair_instance_ttc_lt_2s_rate,
            "rate_lt_3s": self.pair_instance_ttc_lt_3s_rate,
            "min_ttc_s": self.min_ttc_s,
            "beyond_horizon_pairs": self.beyond_horizon_pairs,
            "excluded_stationary_pairs": self.excluded_stationary_pairs,
            "excluded_rear_aligned_pairs": self.excluded_rear_aligned_pairs,
        }


class TTCAccumulator:
    """Accumulates independent OBB/SAT TTC evaluations separated by phase and pair type."""

    def __init__(
        self,
        config: TTCConfig | None = None,
        *,
        run_id: str = "default_run",
        env_id: str = "env_0",
        episode_id: str = "ep_0",
    ) -> None:
        self.config = config if config is not None else TTCConfig()
        self.run_id = _require_nonempty_str(run_id, "TTCAccumulator.run_id")
        self.env_id = _require_nonempty_str(env_id, "TTCAccumulator.env_id")
        self.episode_id = _require_nonempty_str(episode_id, "TTCAccumulator.episode_id")
        self._stats: dict[tuple[PhaseName, str], dict[str, Any]] = {}
        self.results: list[TTCPairResult] = []

    def _bucket(self, phase: PhaseName, pair_type: str) -> dict[str, Any]:
        key = (phase, pair_type)
        b = self._stats.get(key)
        if b is None:
            b = {
                "evaluated_pair_instances": 0,
                "pair_lt_2s": 0,
                "pair_lt_3s": 0,
                "eval_substeps": set(),
                "lt_2_substeps": set(),
                "lt_3_substeps": set(),
                "min_ttc_s": None,
                "beyond_horizon": 0,
                "excluded_stationary": 0,
                "excluded_rear_aligned": 0,
            }
            self._stats[key] = b
        return b

    def record_pair(
        self,
        ego: OBBKinematics,
        other: OBBKinematics,
        *,
        sim_time: float,
        phase: PhaseName = "main",
        run_id: str | None = None,
        env_id: str | None = None,
        episode_id: str | None = None,
        decision_step: int | None = None,
        substep: int | None = None,
        keep_record: bool = False,
    ) -> TTCPairResult:
        """Evaluate one ordered ``(ego, other)`` pair under the fixed TTC config."""
        if ego.veh_id == other.veh_id:
            raise MetricInvariantError(f"cannot evaluate TTC for vehicle {ego.veh_id!r} against itself")
        t = _require_finite_float(sim_time, "sim_time")
        ph = _require_phase(phase)
        r_id = self.run_id if run_id is None else _require_nonempty_str(run_id, "run_id")
        e_id = self.env_id if env_id is None else _require_nonempty_str(env_id, "env_id")
        ep_id = self.episode_id if episode_id is None else _require_nonempty_str(episode_id, "episode_id")
        if decision_step is not None:
            _require_nonneg_int(decision_step, "decision_step")
        if substep is not None:
            _require_nonneg_int(substep, "substep")
        pair_type = _classify_pair_type(ego, other)
        included, reason = passes_direction_filter(ego, other, self.config)

        buckets = (self._bucket(ph, "all"), self._bucket(ph, pair_type))
        if not included:
            for b in buckets:
                if reason == "excluded_stationary":
                    b["excluded_stationary"] += 1
                elif reason == "excluded_rear_aligned":
                    b["excluded_rear_aligned"] += 1
            res = TTCPairResult(
                ego_id=ego.veh_id,
                other_id=other.veh_id,
                pair_type=pair_type,
                phase=ph,
                sim_time=t,
                included=False,
                filter_reason=reason,
                ttc_s=None,
                lt_2s=False,
                lt_3s=False,
                decision_step=decision_step,
                substep=substep,
            )
            if keep_record:
                self.results.append(res)
            return res

        ttc_s = compute_swept_obb_ttc(
            ego,
            other,
            margin_m=self.config.margin_m,
            horizon_s=self.config.prediction_horizon_s,
            require_closing=self.config.require_closing,
        )
        # Strict inequalities: exact threshold value is NOT below threshold.
        lt_2 = ttc_s is not None and ttc_s < self.config.lt_2s_threshold_s
        lt_3 = ttc_s is not None and ttc_s < self.config.lt_3s_threshold_s
        substep_key = (
            (r_id, e_id, ep_id, decision_step, substep)
            if substep is not None
            else None
        )
        for b in buckets:
            b["evaluated_pair_instances"] += 1
            if ttc_s is None:
                b["beyond_horizon"] += 1
            else:
                if b["min_ttc_s"] is None or ttc_s < b["min_ttc_s"]:
                    b["min_ttc_s"] = ttc_s
            if lt_2:
                b["pair_lt_2s"] += 1
            if lt_3:
                b["pair_lt_3s"] += 1
            if substep_key is not None:
                b["eval_substeps"].add(substep_key)
                if lt_2:
                    b["lt_2_substeps"].add(substep_key)
                if lt_3:
                    b["lt_3_substeps"].add(substep_key)

        res = TTCPairResult(
            ego_id=ego.veh_id,
            other_id=other.veh_id,
            pair_type=pair_type,
            phase=ph,
            sim_time=t,
            included=True,
            filter_reason="included",
            ttc_s=ttc_s,
            lt_2s=lt_2,
            lt_3s=lt_3,
            decision_step=decision_step,
            substep=substep,
        )
        if keep_record:
            self.results.append(res)
        return res

    def _empty_summary(self, ph: PhaseName, pair_type: str) -> TTCSummary:
        return _empty_ttc_summary(self.config, ph, pair_type)

    def summarize(self, *, phase: PhaseName = "main", pair_type: str = "all") -> TTCSummary:
        ph = _require_phase(phase)
        b = self._stats.get((ph, pair_type))
        if b is None:
            return self._empty_summary(ph, pair_type)
        p_den = int(b["evaluated_pair_instances"])
        p_c2 = int(b["pair_lt_2s"])
        p_c3 = int(b["pair_lt_3s"])
        s_den = len(b["eval_substeps"])
        s_c2 = len(b["lt_2_substeps"])
        s_c3 = len(b["lt_3_substeps"])
        return TTCSummary(
            model_id=TTC_MODEL_ID,
            legacy_cyc_ttc3_reused=False,
            direction_filter=self.config.direction_filter,
            prediction_horizon_s=self.config.prediction_horizon_s,
            margin_m=self.config.margin_m,
            min_active_speed_mps=self.config.min_active_speed_mps,
            rear_align_cos_threshold=self.config.rear_align_cos_threshold,
            lt_2s_threshold_s=self.config.lt_2s_threshold_s,
            lt_3s_threshold_s=self.config.lt_3s_threshold_s,
            require_closing=self.config.require_closing,
            denominator_unit="pair_instance_and_physical_substep",
            phase=ph,
            pair_type=pair_type,
            evaluated_pair_instances=p_den,
            pair_instance_ttc_lt_2s_count=p_c2,
            pair_instance_ttc_lt_3s_count=p_c3,
            pair_instance_ttc_lt_2s_rate=validate_ratio("pair_instance_ttc_lt_2s", p_c2, p_den),
            pair_instance_ttc_lt_3s_rate=validate_ratio("pair_instance_ttc_lt_3s", p_c3, p_den),
            evaluated_substeps=s_den,
            substep_ttc_lt_2s_count=s_c2,
            substep_ttc_lt_3s_count=s_c3,
            substep_ttc_lt_2s_rate=validate_ratio("substep_ttc_lt_2s", s_c2, s_den),
            substep_ttc_lt_3s_rate=validate_ratio("substep_ttc_lt_3s", s_c3, s_den),
            min_ttc_s=b["min_ttc_s"],
            beyond_horizon_pairs=int(b["beyond_horizon"]),
            excluded_stationary_pairs=int(b["excluded_stationary"]),
            excluded_rear_aligned_pairs=int(b["excluded_rear_aligned"]),
        )


def _empty_ttc_summary(cfg: TTCConfig, phase: PhaseName, pair_type: str) -> TTCSummary:
    return TTCSummary(
        model_id=TTC_MODEL_ID,
        legacy_cyc_ttc3_reused=False,
        direction_filter=cfg.direction_filter,
        prediction_horizon_s=cfg.prediction_horizon_s,
        margin_m=cfg.margin_m,
        min_active_speed_mps=cfg.min_active_speed_mps,
        rear_align_cos_threshold=cfg.rear_align_cos_threshold,
        lt_2s_threshold_s=cfg.lt_2s_threshold_s,
        lt_3s_threshold_s=cfg.lt_3s_threshold_s,
        require_closing=cfg.require_closing,
        denominator_unit="pair_instance_and_physical_substep",
        phase=phase,
        pair_type=pair_type,
        evaluated_pair_instances=0,
        pair_instance_ttc_lt_2s_count=0,
        pair_instance_ttc_lt_3s_count=0,
        pair_instance_ttc_lt_2s_rate=None,
        pair_instance_ttc_lt_3s_rate=None,
        evaluated_substeps=0,
        substep_ttc_lt_2s_count=0,
        substep_ttc_lt_3s_count=0,
        substep_ttc_lt_2s_rate=None,
        substep_ttc_lt_3s_rate=None,
        min_ttc_s=None,
        beyond_horizon_pairs=0,
        excluded_stationary_pairs=0,
        excluded_rear_aligned_pairs=0,
    )


def _empty_ttc_summary_like(ref: TTCSummary, phase: PhaseName, pair_type: str) -> TTCSummary:
    return TTCSummary(
        model_id=ref.model_id,
        legacy_cyc_ttc3_reused=False,
        direction_filter=ref.direction_filter,
        prediction_horizon_s=ref.prediction_horizon_s,
        margin_m=ref.margin_m,
        min_active_speed_mps=ref.min_active_speed_mps,
        rear_align_cos_threshold=ref.rear_align_cos_threshold,
        lt_2s_threshold_s=ref.lt_2s_threshold_s,
        lt_3s_threshold_s=ref.lt_3s_threshold_s,
        require_closing=ref.require_closing,
        denominator_unit=ref.denominator_unit,
        phase=phase,
        pair_type=pair_type,
        evaluated_pair_instances=0,
        pair_instance_ttc_lt_2s_count=0,
        pair_instance_ttc_lt_3s_count=0,
        pair_instance_ttc_lt_2s_rate=None,
        pair_instance_ttc_lt_3s_rate=None,
        evaluated_substeps=0,
        substep_ttc_lt_2s_count=0,
        substep_ttc_lt_3s_count=0,
        substep_ttc_lt_2s_rate=None,
        substep_ttc_lt_3s_rate=None,
        min_ttc_s=None,
        beyond_horizon_pairs=0,
        excluded_stationary_pairs=0,
        excluded_rear_aligned_pairs=0,
    )


def combine_ttc_summaries(
    summaries: Sequence[TTCSummary],
    *,
    phase: PhaseName = "main",
    pair_type: str = "all",
    config: TTCConfig | None = None,
) -> TTCSummary:
    """Pool disjoint episode ``TTCSummary`` objects after asserting exact config parity."""
    ph = _require_phase(phase)
    if not summaries:
        return _empty_ttc_summary(config if config is not None else TTCConfig(), ph, pair_type)
    ref = summaries[0]
    if ref.phase != ph or ref.pair_type != pair_type:
        raise MetricInvariantError(
            f"combine_ttc_summaries scope mismatch: requested (phase={ph!r}, pair_type={pair_type!r}), "
            f"got (phase={ref.phase!r}, pair_type={ref.pair_type!r})"
        )
    ref_spec = ref.spec_key()
    for s in summaries[1:]:
        if s.spec_key() != ref_spec or s.phase != ref.phase or s.pair_type != ref.pair_type:
            raise MetricInvariantError(
                "cannot pool TTC summaries with mismatched model/filtering config/scope"
            )
    p_den = sum(s.evaluated_pair_instances for s in summaries)
    p_c2 = sum(s.pair_instance_ttc_lt_2s_count for s in summaries)
    p_c3 = sum(s.pair_instance_ttc_lt_3s_count for s in summaries)
    s_den = sum(s.evaluated_substeps for s in summaries)
    s_c2 = sum(s.substep_ttc_lt_2s_count for s in summaries)
    s_c3 = sum(s.substep_ttc_lt_3s_count for s in summaries)
    mins = [s.min_ttc_s for s in summaries if s.min_ttc_s is not None]
    return TTCSummary(
        model_id=ref.model_id,
        legacy_cyc_ttc3_reused=False,
        direction_filter=ref.direction_filter,
        prediction_horizon_s=ref.prediction_horizon_s,
        margin_m=ref.margin_m,
        min_active_speed_mps=ref.min_active_speed_mps,
        rear_align_cos_threshold=ref.rear_align_cos_threshold,
        lt_2s_threshold_s=ref.lt_2s_threshold_s,
        lt_3s_threshold_s=ref.lt_3s_threshold_s,
        require_closing=ref.require_closing,
        denominator_unit=ref.denominator_unit,
        phase=ref.phase,
        pair_type=ref.pair_type,
        evaluated_pair_instances=p_den,
        pair_instance_ttc_lt_2s_count=p_c2,
        pair_instance_ttc_lt_3s_count=p_c3,
        pair_instance_ttc_lt_2s_rate=validate_ratio("pair_instance_ttc_lt_2s", p_c2, p_den),
        pair_instance_ttc_lt_3s_rate=validate_ratio("pair_instance_ttc_lt_3s", p_c3, p_den),
        evaluated_substeps=s_den,
        substep_ttc_lt_2s_count=s_c2,
        substep_ttc_lt_3s_count=s_c3,
        substep_ttc_lt_2s_rate=validate_ratio("substep_ttc_lt_2s", s_c2, s_den),
        substep_ttc_lt_3s_rate=validate_ratio("substep_ttc_lt_3s", s_c3, s_den),
        min_ttc_s=min(mins) if mins else None,
        beyond_horizon_pairs=sum(s.beyond_horizon_pairs for s in summaries),
        excluded_stationary_pairs=sum(s.excluded_stationary_pairs for s in summaries),
        excluded_rear_aligned_pairs=sum(s.excluded_rear_aligned_pairs for s in summaries),
    )


# ---------------------------------------------------------------------------
# 3. Smoothness & efficiency (substep actual speed diff -> jerk in m/s^3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeedSample:
    """Actual simulator substep speed sample (never commanded speed)."""

    run_id: str
    env_id: str
    episode_id: str
    vehicle_id: str
    decision_step: int
    substep: int
    sim_time: float
    speed_mps: float
    phase: PhaseName = "main"
    near_junction: bool = False
    in_potential_interaction_35m: bool = False
    in_interaction: bool = False

    def __post_init__(self) -> None:
        _require_nonempty_str(self.run_id, "SpeedSample.run_id")
        _require_nonempty_str(self.env_id, "SpeedSample.env_id")
        _require_nonempty_str(self.episode_id, "SpeedSample.episode_id")
        _require_nonempty_str(self.vehicle_id, "SpeedSample.vehicle_id")
        _require_nonneg_int(self.decision_step, "SpeedSample.decision_step")
        _require_nonneg_int(self.substep, "SpeedSample.substep")
        _require_finite_float(self.sim_time, "SpeedSample.sim_time")
        _require_nonneg_float(self.speed_mps, "SpeedSample.speed_mps")
        _require_phase(self.phase)

    @property
    def window_key(self) -> tuple[str, str, str, str, int, int]:
        return (
            self.run_id,
            self.env_id,
            self.episode_id,
            self.vehicle_id,
            self.decision_step,
            self.substep,
        )


@dataclass(frozen=True)
class ZoneClearanceEvent:
    """Records when a conflicting vehicle cleared a zone relevant to ``vehicle_id``."""

    vehicle_id: str
    zone_id: str
    clear_time: float
    phase: PhaseName = "main"
    near_junction: bool = False
    in_potential_interaction_35m: bool = False
    in_interaction: bool = True

    def __post_init__(self) -> None:
        _require_nonempty_str(self.vehicle_id, "ZoneClearanceEvent.vehicle_id")
        _require_nonempty_str(self.zone_id, "ZoneClearanceEvent.zone_id")
        _require_finite_float(self.clear_time, "ZoneClearanceEvent.clear_time")
        _require_phase(self.phase)


@dataclass(frozen=True)
class SmoothnessConfig:
    """Thresholds for substep actual-speed smoothness & efficiency metrics."""

    harsh_brake_threshold_mps2: float = -3.0
    stop_speed_threshold_mps: float = 0.1
    restart_speed_threshold_mps: float = 0.5
    max_step_gap_s: float | None = None

    def __post_init__(self) -> None:
        hb = _require_finite_float(self.harsh_brake_threshold_mps2, "harsh_brake_threshold_mps2")
        if hb >= 0.0:
            raise MetricInvariantError(f"harsh_brake_threshold_mps2 must be < 0, got {hb}")
        _require_nonneg_float(self.stop_speed_threshold_mps, "stop_speed_threshold_mps")
        rs = _require_nonneg_float(self.restart_speed_threshold_mps, "restart_speed_threshold_mps")
        if rs < self.stop_speed_threshold_mps:
            raise MetricInvariantError(
                "restart_speed_threshold_mps must be >= stop_speed_threshold_mps"
            )
        if self.max_step_gap_s is not None:
            gap = _require_finite_float(self.max_step_gap_s, "max_step_gap_s")
            if gap <= 0.0:
                raise MetricInvariantError(f"max_step_gap_s must be > 0, got {gap}")


@dataclass(frozen=True)
class HarshBrakeOnset:
    vehicle_id: str
    decision_step: int
    substep: int
    sim_time: float
    accel_mps2: float
    near_junction: bool
    in_interaction: bool
    in_potential_interaction_35m: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "decision_step": self.decision_step,
            "substep": self.substep,
            "sim_time": self.sim_time,
            "accel_mps2": self.accel_mps2,
            "near_junction": self.near_junction,
            "in_potential_interaction_35m": self.in_potential_interaction_35m,
            "in_interaction": self.in_interaction,
        }


@dataclass(frozen=True)
class StopEvent:
    vehicle_id: str
    start_time: float
    end_time: float | None
    duration_s: float | None
    observed_duration_s: float
    cleared: bool
    near_junction: bool
    in_interaction: bool
    in_potential_interaction_35m: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_s": self.duration_s,
            "observed_duration_s": self.observed_duration_s,
            "cleared": self.cleared,
            "near_junction": self.near_junction,
            "in_potential_interaction_35m": self.in_potential_interaction_35m,
            "in_interaction": self.in_interaction,
        }


@dataclass(frozen=True)
class RestartEvent:
    vehicle_id: str
    zone_id: str
    clear_time: float
    restart_time: float | None
    restart_delay_s: float | None
    was_stopped_at_clear: bool | None
    status: Literal["restarted", "already_moving", "not_restarted", "unknown_pre_clear_state"]
    near_junction: bool
    in_interaction: bool
    in_potential_interaction_35m: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "zone_id": self.zone_id,
            "clear_time": self.clear_time,
            "restart_time": self.restart_time,
            "restart_delay_s": self.restart_delay_s,
            "was_stopped_at_clear": self.was_stopped_at_clear,
            "status": self.status,
            "near_junction": self.near_junction,
            "in_potential_interaction_35m": self.in_potential_interaction_35m,
            "in_interaction": self.in_interaction,
        }


@dataclass(frozen=True)
class ScopeSmoothnessSummary:
    """Episode smoothness & efficiency statistics for one scope."""

    scope: ScopeName
    jerk_unit: str
    legacy_reward_smooth_unit: str
    quantile_method: str
    sample_count: int
    abs_jerk_samples: tuple[float, ...]
    abs_jerk_mean: float | None
    abs_jerk_p95: float | None
    abs_jerk_p99: float | None
    harsh_brake_onset_count: int
    harsh_brake_onset_times: tuple[float, ...]
    stop_event_count: int
    cleared_stop_count: int
    censored_stop_count: int
    stop_durations_s: tuple[float, ...]
    mean_stop_duration_s: float | None
    total_observed_stop_time_s: float
    restart_delays_s: tuple[float, ...]
    stopped_restart_delays_s: tuple[float, ...]
    mean_stopped_restart_delay_s: float | None

    def to_dict(self, *, include_raw_samples: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "scope": self.scope,
            "jerk_unit": self.jerk_unit,
            "legacy_reward_smooth_unit": self.legacy_reward_smooth_unit,
            "quantile_method": self.quantile_method,
            "sample_count": self.sample_count,
            "abs_jerk_mean": self.abs_jerk_mean,
            "abs_jerk_p95": self.abs_jerk_p95,
            "abs_jerk_p99": self.abs_jerk_p99,
            "harsh_brake_onset_count": self.harsh_brake_onset_count,
            "harsh_brake_onset_times": list(self.harsh_brake_onset_times),
            "stop_event_count": self.stop_event_count,
            "cleared_stop_count": self.cleared_stop_count,
            "censored_stop_count": self.censored_stop_count,
            "stop_durations_s": list(self.stop_durations_s),
            "mean_stop_duration_s": self.mean_stop_duration_s,
            "total_observed_stop_time_s": self.total_observed_stop_time_s,
            "restart_delays_s": list(self.restart_delays_s),
            "stopped_restart_delays_s": list(self.stopped_restart_delays_s),
            "mean_stopped_restart_delay_s": self.mean_stopped_restart_delay_s,
        }
        if include_raw_samples:
            out["abs_jerk_samples"] = list(self.abs_jerk_samples)
        return out


@dataclass(frozen=True)
class EpisodeSmoothnessResult:
    """Complete episode smoothness & efficiency output separated by scope."""

    phase: PhaseName
    by_scope: dict[ScopeName, ScopeSmoothnessSummary]
    harsh_brake_onsets: tuple[HarshBrakeOnset, ...]
    stop_events: tuple[StopEvent, ...]
    restart_events: tuple[RestartEvent, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "by_scope": {k: v.to_dict() for k, v in self.by_scope.items()},
            "harsh_brake_onsets": [e.to_dict() for e in self.harsh_brake_onsets],
            "stop_events": [e.to_dict() for e in self.stop_events],
            "restart_events": [e.to_dict() for e in self.restart_events],
        }


def _sample_in_scope(
    near_junction: bool,
    in_interaction: bool,
    scope: ScopeName,
    *,
    in_potential_interaction_35m: bool = False,
) -> bool:
    if scope == "global":
        return True
    if scope == "near_junction":
        return near_junction
    if scope == "potential_interaction_35m":
        return in_potential_interaction_35m
    return in_interaction


def compute_episode_smoothness(
    samples: Sequence[SpeedSample],
    *,
    clearance_events: Sequence[ZoneClearanceEvent] = (),
    config: SmoothnessConfig | None = None,
    phase: PhaseName = "main",
) -> EpisodeSmoothnessResult:
    """Compute substep actual-speed jerk (``m/s^3``), harsh braking, stops, and restarts.

    Differencing is performed strictly on the continuous per-vehicle substep trajectory
    FIRST, and each derived sample is then stratified into ``"global"``,
    ``"near_junction"``, ``"potential_interaction_35m"``, and ``"interaction"``
    (actual conflict interaction) without corrupting ``dt``.

    Backward difference rule (matching ``MetricsTracker`` for uniform ``dt``):
        - ``a_i = (v_i - v_{i-1}) / (t_i - t_{i-1})``  [``m/s^2``]
        - ``j_i = (a_i - a_{i-1}) / (t_i - t_{i-1})``  [``m/s^3``]
    """
    cfg = config if config is not None else SmoothnessConfig()
    ph = _require_phase(phase)

    by_veh: dict[str, list[SpeedSample]] = {}
    for s in samples:
        if s.phase != ph:
            continue
        by_veh.setdefault(s.vehicle_id, []).append(s)

    jerk_by_scope: dict[ScopeName, list[float]] = {sc: [] for sc in SCOPES}
    onsets: list[HarshBrakeOnset] = []
    stops: list[StopEvent] = []

    for vid in sorted(by_veh.keys()):
        series = by_veh[vid]
        prev_s: SpeedSample | None = None
        prev_a: float | None = None
        active_stop_start: float | None = None
        active_stop_last: float | None = None
        active_stop_nj = False
        active_stop_pot35 = False
        active_stop_int = False

        for s in series:
            if prev_s is not None:
                dt = s.sim_time - prev_s.sim_time
                if dt <= 0.0:
                    raise MetricInvariantError(
                        f"speed sample timestamps for vehicle {vid!r} (phase={ph}) must be "
                        f"strictly increasing: got {s.sim_time} after {prev_s.sim_time}"
                    )
                if cfg.max_step_gap_s is not None and dt > cfg.max_step_gap_s:
                    # Break kinematic continuity across despawn/respawn or missing gap.
                    prev_a = None
                    if active_stop_start is not None and active_stop_last is not None:
                        stops.append(
                            StopEvent(
                                vehicle_id=vid,
                                start_time=active_stop_start,
                                end_time=None,
                                duration_s=None,
                                observed_duration_s=active_stop_last - active_stop_start,
                                cleared=False,
                                near_junction=active_stop_nj,
                                in_interaction=active_stop_int,
                                in_potential_interaction_35m=active_stop_pot35,
                            )
                        )
                        active_stop_start = None
                        active_stop_last = None
                        active_stop_nj = False
                        active_stop_pot35 = False
                        active_stop_int = False
                else:
                    curr_a = (s.speed_mps - prev_s.speed_mps) / dt
                    if curr_a < cfg.harsh_brake_threshold_mps2 and (
                        prev_a is None or prev_a >= cfg.harsh_brake_threshold_mps2
                    ):
                        onsets.append(
                            HarshBrakeOnset(
                                vehicle_id=vid,
                                decision_step=s.decision_step,
                                substep=s.substep,
                                sim_time=s.sim_time,
                                accel_mps2=curr_a,
                                near_junction=s.near_junction,
                                in_interaction=s.in_interaction,
                                in_potential_interaction_35m=s.in_potential_interaction_35m,
                            )
                        )
                    if prev_a is not None:
                        abs_j = abs((curr_a - prev_a) / dt)
                        for sc in SCOPES:
                            if _sample_in_scope(
                                s.near_junction,
                                s.in_interaction,
                                sc,
                                in_potential_interaction_35m=s.in_potential_interaction_35m,
                            ):
                                jerk_by_scope[sc].append(abs_j)
                    prev_a = curr_a

            # Stop-event detection from actual substep speed
            if s.speed_mps < cfg.stop_speed_threshold_mps:
                if active_stop_start is None:
                    active_stop_start = s.sim_time
                    active_stop_nj = s.near_junction
                    active_stop_pot35 = s.in_potential_interaction_35m
                    active_stop_int = s.in_interaction
                else:
                    active_stop_nj = active_stop_nj or s.near_junction
                    active_stop_pot35 = active_stop_pot35 or s.in_potential_interaction_35m
                    active_stop_int = active_stop_int or s.in_interaction
                active_stop_last = s.sim_time
            elif active_stop_start is not None:
                stops.append(
                    StopEvent(
                        vehicle_id=vid,
                        start_time=active_stop_start,
                        end_time=s.sim_time,
                        duration_s=s.sim_time - active_stop_start,
                        observed_duration_s=s.sim_time - active_stop_start,
                        cleared=True,
                        near_junction=active_stop_nj,
                        in_interaction=active_stop_int,
                        in_potential_interaction_35m=active_stop_pot35,
                    )
                )
                active_stop_start = None
                active_stop_last = None
                active_stop_nj = False
                active_stop_pot35 = False
                active_stop_int = False

            prev_s = s

        if active_stop_start is not None and active_stop_last is not None:
            stops.append(
                StopEvent(
                    vehicle_id=vid,
                    start_time=active_stop_start,
                    end_time=None,
                    duration_s=None,
                    observed_duration_s=active_stop_last - active_stop_start,
                    cleared=False,
                    near_junction=active_stop_nj,
                    in_interaction=active_stop_int,
                    in_potential_interaction_35m=active_stop_pot35,
                )
            )

    # Post-clear restart time evaluation
    restarts: list[RestartEvent] = []
    for cl in clearance_events:
        if cl.phase != ph:
            continue
        series = by_veh.get(cl.vehicle_id, [])
        pre_sample: SpeedSample | None = None
        for s in series:
            if s.sim_time <= cl.clear_time:
                pre_sample = s
            else:
                break
        if pre_sample is None:
            restarts.append(
                RestartEvent(
                    vehicle_id=cl.vehicle_id,
                    zone_id=cl.zone_id,
                    clear_time=cl.clear_time,
                    restart_time=None,
                    restart_delay_s=None,
                    was_stopped_at_clear=None,
                    status="unknown_pre_clear_state",
                    near_junction=cl.near_junction,
                    in_interaction=cl.in_interaction,
                    in_potential_interaction_35m=cl.in_potential_interaction_35m,
                )
            )
            continue

        was_stopped = pre_sample.speed_mps < cfg.stop_speed_threshold_mps
        if pre_sample.speed_mps >= cfg.restart_speed_threshold_mps:
            restarts.append(
                RestartEvent(
                    vehicle_id=cl.vehicle_id,
                    zone_id=cl.zone_id,
                    clear_time=cl.clear_time,
                    restart_time=cl.clear_time,
                    restart_delay_s=0.0,
                    was_stopped_at_clear=False,
                    status="already_moving",
                    near_junction=cl.near_junction,
                    in_interaction=cl.in_interaction,
                    in_potential_interaction_35m=cl.in_potential_interaction_35m,
                )
            )
            continue

        restart_s: SpeedSample | None = None
        for s in series:
            if s.sim_time >= cl.clear_time and s.speed_mps >= cfg.restart_speed_threshold_mps:
                restart_s = s
                break
        if restart_s is None:
            restarts.append(
                RestartEvent(
                    vehicle_id=cl.vehicle_id,
                    zone_id=cl.zone_id,
                    clear_time=cl.clear_time,
                    restart_time=None,
                    restart_delay_s=None,
                    was_stopped_at_clear=was_stopped,
                    status="not_restarted",
                    near_junction=cl.near_junction,
                    in_interaction=cl.in_interaction,
                    in_potential_interaction_35m=cl.in_potential_interaction_35m,
                )
            )
        else:
            restarts.append(
                RestartEvent(
                    vehicle_id=cl.vehicle_id,
                    zone_id=cl.zone_id,
                    clear_time=cl.clear_time,
                    restart_time=restart_s.sim_time,
                    restart_delay_s=restart_s.sim_time - cl.clear_time,
                    was_stopped_at_clear=was_stopped,
                    status="restarted",
                    near_junction=cl.near_junction,
                    in_interaction=cl.in_interaction,
                    in_potential_interaction_35m=cl.in_potential_interaction_35m,
                )
            )

    by_scope: dict[ScopeName, ScopeSmoothnessSummary] = {}
    for sc in SCOPES:
        jvals = tuple(jerk_by_scope[sc])
        sc_onsets = [
            o
            for o in onsets
            if _sample_in_scope(
                o.near_junction,
                o.in_interaction,
                sc,
                in_potential_interaction_35m=o.in_potential_interaction_35m,
            )
        ]
        sc_stops = [
            st
            for st in stops
            if _sample_in_scope(
                st.near_junction,
                st.in_interaction,
                sc,
                in_potential_interaction_35m=st.in_potential_interaction_35m,
            )
        ]
        sc_cleared_durs = tuple(st.duration_s for st in sc_stops if st.cleared and st.duration_s is not None)
        sc_censored = sum(1 for st in sc_stops if not st.cleared)
        sc_restarts = [
            r
            for r in restarts
            if _sample_in_scope(
                r.near_junction,
                r.in_interaction,
                sc,
                in_potential_interaction_35m=r.in_potential_interaction_35m,
            )
        ]
        r_delays = tuple(r.restart_delay_s for r in sc_restarts if r.restart_delay_s is not None)
        sr_delays = tuple(
            r.restart_delay_s
            for r in sc_restarts
            if r.was_stopped_at_clear is True and r.restart_delay_s is not None
        )
        by_scope[sc] = ScopeSmoothnessSummary(
            scope=sc,
            jerk_unit=JERK_UNIT,
            legacy_reward_smooth_unit=LEGACY_REWARD_SMOOTH_UNIT,
            quantile_method=QUANTILE_METHOD,
            sample_count=len(jvals),
            abs_jerk_samples=jvals,
            abs_jerk_mean=(sum(jvals) / float(len(jvals))) if jvals else None,
            abs_jerk_p95=compute_quantile(jvals, 0.95),
            abs_jerk_p99=compute_quantile(jvals, 0.99),
            harsh_brake_onset_count=len(sc_onsets),
            harsh_brake_onset_times=tuple(o.sim_time for o in sc_onsets),
            stop_event_count=len(sc_stops),
            cleared_stop_count=len(sc_cleared_durs),
            censored_stop_count=sc_censored,
            stop_durations_s=sc_cleared_durs,
            mean_stop_duration_s=(
                sum(sc_cleared_durs) / float(len(sc_cleared_durs)) if sc_cleared_durs else None
            ),
            total_observed_stop_time_s=sum(st.observed_duration_s for st in sc_stops),
            restart_delays_s=r_delays,
            stopped_restart_delays_s=sr_delays,
            mean_stopped_restart_delay_s=(
                sum(sr_delays) / float(len(sr_delays)) if sr_delays else None
            ),
        )

    return EpisodeSmoothnessResult(
        phase=ph,
        by_scope=by_scope,
        harsh_brake_onsets=tuple(onsets),
        stop_events=tuple(stops),
        restart_events=tuple(restarts),
    )


def _mean_or_none(values: Sequence[float]) -> float | None:
    return (sum(values) / float(len(values))) if values else None


def aggregate_smoothness(
    episodes: Sequence[EpisodeSmoothnessResult],
) -> dict[ScopeName, dict[str, Any]]:
    """Aggregate smoothness across episodes reporting BOTH pooled and episode-equal-weight."""
    total_eps = len(episodes)
    out: dict[ScopeName, dict[str, Any]] = {}
    for sc in SCOPES:
        pooled_jerk: list[float] = []
        ep_means: list[float] = []
        ep_p95s: list[float] = []
        ep_p99s: list[float] = []
        pooled_stop_durs: list[float] = []
        ep_mean_stop_durs: list[float] = []
        pooled_restart_delays: list[float] = []
        pooled_stopped_restart: list[float] = []
        ep_mean_stopped_restart: list[float] = []
        onset_counts: list[int] = []
        stop_counts: list[int] = []
        censored_stop_counts: list[int] = []

        for ep in episodes:
            ss = ep.by_scope[sc]
            pooled_jerk.extend(ss.abs_jerk_samples)
            if ss.abs_jerk_mean is not None:
                ep_means.append(ss.abs_jerk_mean)
            if ss.abs_jerk_p95 is not None:
                ep_p95s.append(ss.abs_jerk_p95)
            if ss.abs_jerk_p99 is not None:
                ep_p99s.append(ss.abs_jerk_p99)
            pooled_stop_durs.extend(ss.stop_durations_s)
            if ss.mean_stop_duration_s is not None:
                ep_mean_stop_durs.append(ss.mean_stop_duration_s)
            pooled_restart_delays.extend(ss.restart_delays_s)
            pooled_stopped_restart.extend(ss.stopped_restart_delays_s)
            if ss.mean_stopped_restart_delay_s is not None:
                ep_mean_stopped_restart.append(ss.mean_stopped_restart_delay_s)
            onset_counts.append(ss.harsh_brake_onset_count)
            stop_counts.append(ss.stop_event_count)
            censored_stop_counts.append(ss.censored_stop_count)

        out[sc] = {
            "scope": sc,
            "jerk_unit": JERK_UNIT,
            "quantile_method": QUANTILE_METHOD,
            "total_episodes": total_eps,
            "episodes_with_jerk_samples": len(ep_means),
            "pooled": {
                "sample_count": len(pooled_jerk),
                "abs_jerk_mean": _mean_or_none(pooled_jerk),
                "abs_jerk_p95": compute_quantile(pooled_jerk, 0.95),
                "abs_jerk_p99": compute_quantile(pooled_jerk, 0.99),
                "harsh_brake_onset_total": sum(onset_counts),
                "stop_event_total": sum(stop_counts),
                "censored_stop_total": sum(censored_stop_counts),
                "mean_stop_duration_s": _mean_or_none(pooled_stop_durs),
                "mean_restart_delay_s": _mean_or_none(pooled_restart_delays),
                "mean_stopped_restart_delay_s": _mean_or_none(pooled_stopped_restart),
            },
            "episode_equal_weight": {
                "episodes_with_jerk_samples": len(ep_means),
                "abs_jerk_mean": _mean_or_none(ep_means),
                "abs_jerk_p95": _mean_or_none(ep_p95s),
                "abs_jerk_p99": _mean_or_none(ep_p99s),
                "mean_harsh_brake_onsets_per_episode": _mean_or_none([float(c) for c in onset_counts]),
                "mean_stop_events_per_episode": _mean_or_none([float(c) for c in stop_counts]),
                "episodes_with_cleared_stops": len(ep_mean_stop_durs),
                "mean_stop_duration_s": _mean_or_none(ep_mean_stop_durs),
                "episodes_with_stopped_restarts": len(ep_mean_stopped_restart),
                "mean_stopped_restart_delay_s": _mean_or_none(ep_mean_stopped_restart),
            },
        }
    return out


# ---------------------------------------------------------------------------
# 4. Completeness & strict phase separation (main vs drain)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhaseCompleteness:
    """Completeness counters and self-validated rates for one phase (``main`` or ``drain``)."""

    phase: PhaseName
    av_arrived_safely: int
    av_denominator: int | None
    cyclist_arrived_safely: int
    cyclist_denominator: int | None
    collisions_total: int
    collisions_av_cyclist: int
    collisions_av_motor: int
    collisions_other: int
    timeouts: int
    timeout_denominator: int | None
    deadlocks: int
    deadlock_denominator: int | None
    red_light_crossings: int
    red_light_opportunities: int | None
    infeasible_commands: int
    commands_total: int | None
    send_failures: int
    send_attempts: int | None
    drain_entered: bool = False
    drain_substeps: int = 0
    drain_duration_s: float = 0.0
    # Optional reported rates for strict contradiction checking when loading external stats
    reported_av_arrival_rate: float | None = None
    reported_cyclist_arrival_rate: float | None = None
    reported_timeout_rate: float | None = None
    reported_deadlock_rate: float | None = None
    reported_red_light_crossing_rate: float | None = None
    reported_infeasible_command_rate: float | None = None
    reported_send_failure_rate: float | None = None

    def __post_init__(self) -> None:
        _require_phase(self.phase)
        c_tot = _require_nonneg_int(self.collisions_total, "collisions_total")
        c_ac = _require_nonneg_int(self.collisions_av_cyclist, "collisions_av_cyclist")
        c_am = _require_nonneg_int(self.collisions_av_motor, "collisions_av_motor")
        c_ot = _require_nonneg_int(self.collisions_other, "collisions_other")
        if c_ac + c_am + c_ot != c_tot:
            raise MetricInvariantError(
                f"phase={self.phase}: collision subtype sum ({c_ac}+{c_am}+{c_ot}) "
                f"!= collisions_total ({c_tot})"
            )
        if not isinstance(self.drain_entered, bool):
            raise MetricInvariantError("drain_entered must be bool")
        _require_nonneg_int(self.drain_substeps, "drain_substeps")
        _require_nonneg_float(self.drain_duration_s, "drain_duration_s")
        if self.phase == "main" and (self.drain_entered or self.drain_substeps > 0 or self.drain_duration_s > 0.0):
            raise MetricInvariantError(
                "main-phase PhaseCompleteness must not contain drain activity; record drain separately"
            )
        # Validate every ratio invariant eagerly.
        self.rates()

    def rates(self) -> dict[str, RatioMetric]:
        p = self.phase
        return {
            "av_arrival_rate": RatioMetric(
                f"{p}.av_arrival_rate",
                self.av_arrived_safely,
                self.av_denominator,
                self.reported_av_arrival_rate,
            ),
            "cyclist_arrival_rate": RatioMetric(
                f"{p}.cyclist_arrival_rate",
                self.cyclist_arrived_safely,
                self.cyclist_denominator,
                self.reported_cyclist_arrival_rate,
            ),
            "timeout_rate": RatioMetric(
                f"{p}.timeout_rate",
                self.timeouts,
                self.timeout_denominator,
                self.reported_timeout_rate,
            ),
            "deadlock_rate": RatioMetric(
                f"{p}.deadlock_rate",
                self.deadlocks,
                self.deadlock_denominator,
                self.reported_deadlock_rate,
            ),
            "red_light_crossing_rate": RatioMetric(
                f"{p}.red_light_crossing_rate",
                self.red_light_crossings,
                self.red_light_opportunities,
                self.reported_red_light_crossing_rate,
            ),
            "infeasible_command_rate": RatioMetric(
                f"{p}.infeasible_command_rate",
                self.infeasible_commands,
                self.commands_total,
                self.reported_infeasible_command_rate,
            ),
            "send_failure_rate": RatioMetric(
                f"{p}.send_failure_rate",
                self.send_failures,
                self.send_attempts,
                self.reported_send_failure_rate,
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "av_arrived_safely": self.av_arrived_safely,
            "av_denominator": self.av_denominator,
            "cyclist_arrived_safely": self.cyclist_arrived_safely,
            "cyclist_denominator": self.cyclist_denominator,
            "collisions_total": self.collisions_total,
            "collisions_av_cyclist": self.collisions_av_cyclist,
            "collisions_av_motor": self.collisions_av_motor,
            "collisions_other": self.collisions_other,
            "timeouts": self.timeouts,
            "timeout_denominator": self.timeout_denominator,
            "deadlocks": self.deadlocks,
            "deadlock_denominator": self.deadlock_denominator,
            "red_light_crossings": self.red_light_crossings,
            "red_light_opportunities": self.red_light_opportunities,
            "infeasible_commands": self.infeasible_commands,
            "commands_total": self.commands_total,
            "send_failures": self.send_failures,
            "send_attempts": self.send_attempts,
            "drain_entered": self.drain_entered,
            "drain_substeps": self.drain_substeps,
            "drain_duration_s": self.drain_duration_s,
            "rates": {k: v.to_dict() for k, v in self.rates().items()},
        }


def _pool_completeness(records: Sequence[PhaseCompleteness], phase: PhaseName) -> dict[str, Any]:
    if not records:
        return {"phase": phase, "episode_count": 0}
    for r in records:
        if r.phase != phase:
            raise MetricInvariantError(f"expected phase={phase!r}, got {r.phase!r}")

    def _sum_opt_denom(attr: str) -> int:
        total = 0
        for rec in records:
            val = getattr(rec, attr)
            if val is None:
                raise MetricInvariantError(f"phase={phase}: missing denominator {attr}")
            total += _require_nonneg_int(val, attr)
        return total

    specs = (
        ("av_arrival_rate", "av_arrived_safely", "av_denominator"),
        ("cyclist_arrival_rate", "cyclist_arrived_safely", "cyclist_denominator"),
        ("timeout_rate", "timeouts", "timeout_denominator"),
        ("deadlock_rate", "deadlocks", "deadlock_denominator"),
        ("red_light_crossing_rate", "red_light_crossings", "red_light_opportunities"),
        ("infeasible_command_rate", "infeasible_commands", "commands_total"),
        ("send_failure_rate", "send_failures", "send_attempts"),
    )
    pooled_rates: dict[str, Any] = {}
    for rate_name, cnt_attr, den_attr in specs:
        cnt = sum(_require_nonneg_int(getattr(r, cnt_attr), cnt_attr) for r in records)
        den = _sum_opt_denom(den_attr)
        pooled_rates[rate_name] = RatioMetric(f"{phase}.{rate_name}", cnt, den).to_dict()

    return {
        "phase": phase,
        "episode_count": len(records),
        "collisions_total": sum(r.collisions_total for r in records),
        "collisions_av_cyclist": sum(r.collisions_av_cyclist for r in records),
        "collisions_av_motor": sum(r.collisions_av_motor for r in records),
        "collisions_other": sum(r.collisions_other for r in records),
        "drain_entered_episodes": sum(1 for r in records if r.drain_entered),
        "drain_substeps_total": sum(r.drain_substeps for r in records),
        "drain_duration_total_s": sum(r.drain_duration_s for r in records),
        "rates": pooled_rates,
    }


# ---------------------------------------------------------------------------
# 5. Versioned schema, ID linkage, and optional event-window export
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventWindowRecord:
    """Optional event-window record keyed by full 6-tuple lineage ID."""

    run_id: str
    env_id: str
    episode_id: str
    vehicle_id: str
    decision_step: int
    substep: int
    sim_time: float
    phase: PhaseName
    event_type: str
    is_failure: bool
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.run_id, "EventWindowRecord.run_id")
        _require_nonempty_str(self.env_id, "EventWindowRecord.env_id")
        _require_nonempty_str(self.episode_id, "EventWindowRecord.episode_id")
        _require_nonempty_str(self.vehicle_id, "EventWindowRecord.vehicle_id")
        _require_nonneg_int(self.decision_step, "EventWindowRecord.decision_step")
        _require_nonneg_int(self.substep, "EventWindowRecord.substep")
        _require_finite_float(self.sim_time, "EventWindowRecord.sim_time")
        _require_phase(self.phase)
        _require_nonempty_str(self.event_type, "EventWindowRecord.event_type")
        if not isinstance(self.is_failure, bool):
            raise MetricInvariantError("EventWindowRecord.is_failure must be bool")
        object.__setattr__(self, "payload", dict(self.payload))

    @property
    def window_key(self) -> tuple[str, str, str, str, int, int]:
        return (
            self.run_id,
            self.env_id,
            self.episode_id,
            self.vehicle_id,
            self.decision_step,
            self.substep,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "env_id": self.env_id,
            "episode_id": self.episode_id,
            "vehicle_id": self.vehicle_id,
            "decision_step": self.decision_step,
            "substep": self.substep,
            "window_key": list(self.window_key),
            "sim_time": self.sim_time,
            "phase": self.phase,
            "event_type": self.event_type,
            "is_failure": self.is_failure,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class EpisodeEventReport:
    """Versioned per-episode external-metrics report with opt-in event-window export."""

    run_id: str
    env_id: str
    episode_id: str
    pet_events: tuple[PETEvent, ...]
    ttc_main: TTCSummary
    smoothness_main: EpisodeSmoothnessResult
    completeness_main: PhaseCompleteness
    completeness_drain: PhaseCompleteness | None = None
    ttc_drain: TTCSummary | None = None
    ttc_by_pair_type_main: Mapping[str, TTCSummary] = field(default_factory=dict)
    ttc_by_pair_type_drain: Mapping[str, TTCSummary] = field(default_factory=dict)
    event_windows: tuple[EventWindowRecord, ...] = ()
    schema_version: str = SCHEMA_VERSION
    pet_risk_threshold_s: float = DEFAULT_PET_RISK_THRESHOLD_S
    pet_max_interaction_gap_s: float = DEFAULT_MAX_INTERACTION_GAP_S

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise MetricInvariantError(
                f"unsupported schema_version={self.schema_version!r}, expected {SCHEMA_VERSION!r}"
            )
        _require_nonempty_str(self.run_id, "EpisodeEventReport.run_id")
        _require_nonempty_str(self.env_id, "EpisodeEventReport.env_id")
        _require_nonempty_str(self.episode_id, "EpisodeEventReport.episode_id")
        _require_nonneg_float(self.pet_risk_threshold_s, "EpisodeEventReport.pet_risk_threshold_s")
        _require_nonneg_float(self.pet_max_interaction_gap_s, "EpisodeEventReport.pet_max_interaction_gap_s")
        if self.completeness_main.phase != "main":
            raise MetricInvariantError("completeness_main must have phase='main'")
        if self.completeness_drain is not None and self.completeness_drain.phase != "drain":
            raise MetricInvariantError("completeness_drain must have phase='drain'")
        if self.ttc_main.phase != "main":
            raise MetricInvariantError("ttc_main must have phase='main'")
        if self.ttc_drain is not None and self.ttc_drain.phase != "drain":
            raise MetricInvariantError("ttc_drain must have phase='drain'")
        for pair_key, pair_summary in self.ttc_by_pair_type_main.items():
            if pair_summary.phase != "main" or pair_summary.pair_type != pair_key:
                raise MetricInvariantError(
                    f"ttc_by_pair_type_main[{pair_key!r}] mismatch: got "
                    f"(phase={pair_summary.phase!r}, pair_type={pair_summary.pair_type!r})"
                )
            if pair_summary.spec_key() != self.ttc_main.spec_key():
                raise MetricInvariantError(
                    f"ttc_by_pair_type_main[{pair_key!r}] config differs from ttc_main"
                )
        for pair_key, pair_summary in self.ttc_by_pair_type_drain.items():
            if pair_summary.phase != "drain" or pair_summary.pair_type != pair_key:
                raise MetricInvariantError(
                    f"ttc_by_pair_type_drain[{pair_key!r}] mismatch: got "
                    f"(phase={pair_summary.phase!r}, pair_type={pair_summary.pair_type!r})"
                )
            if self.ttc_drain is not None and pair_summary.spec_key() != self.ttc_drain.spec_key():
                raise MetricInvariantError(
                    f"ttc_by_pair_type_drain[{pair_key!r}] config differs from ttc_drain"
                )
        if self.smoothness_main.phase != "main":
            raise MetricInvariantError("smoothness_main must have phase='main'")
        for rec in self.event_windows:
            if (rec.run_id, rec.env_id, rec.episode_id) != (
                self.run_id,
                self.env_id,
                self.episode_id,
            ):
                raise MetricInvariantError(
                    f"event window lineage {(rec.run_id, rec.env_id, rec.episode_id)!r} "
                    f"does not match episode {(self.run_id, self.env_id, self.episode_id)!r}"
                )

    @property
    def ttc_av_cyclist_main(self) -> TTCSummary | None:
        return self.ttc_by_pair_type_main.get("av_cyclist")

    @property
    def failure_samples(self) -> tuple[EventWindowRecord, ...]:
        return tuple(r for r in self.event_windows if r.is_failure)

    def to_dict(self, *, include_event_windows: bool = False) -> dict[str, Any]:
        """Serialize episode stats + failure samples; full event windows require opt-in."""
        failures = [r.to_dict() for r in self.failure_samples]
        pet_by_phase = {
            ps: build_pet_summary(
                self.pet_events,
                risk_threshold_s=self.pet_risk_threshold_s,
                max_interaction_gap_s=self.pet_max_interaction_gap_s,
                phase_scope=ps,
            ).to_dict()
            for ps in PHASE_SCOPES
        }
        av_cyc_main = self.ttc_by_pair_type_main.get("av_cyclist")
        av_cyc_drain = self.ttc_by_pair_type_drain.get("av_cyclist")
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "schema_origin": SCHEMA_ORIGIN,
            "legacy_metrics_compatible": False,
            "legacy_cyc_ttc3_reused": False,
            "jerk_unit": JERK_UNIT,
            "legacy_reward_smooth_unit": LEGACY_REWARD_SMOOTH_UNIT,
            "quantile_method": QUANTILE_METHOD,
            "run_id": self.run_id,
            "env_id": self.env_id,
            "episode_id": self.episode_id,
            "episode_stats": {
                # Main-phase PET ONLY so drain/cross_phase never silently fold into main.
                "pet_summary": pet_by_phase["main"],
                "pet_by_phase": pet_by_phase,
                "pet_events": [e.to_dict() for e in self.pet_events],
                "ttc_main": self.ttc_main.to_dict(),
                "ttc_av_cyclist_main": av_cyc_main.to_dict() if av_cyc_main is not None else None,
                "ttc_main_by_pair_type": {
                    k: v.to_dict() for k, v in self.ttc_by_pair_type_main.items()
                },
                "ttc_drain": self.ttc_drain.to_dict() if self.ttc_drain is not None else None,
                "ttc_av_cyclist_drain": av_cyc_drain.to_dict() if av_cyc_drain is not None else None,
                "ttc_drain_by_pair_type": {
                    k: v.to_dict() for k, v in self.ttc_by_pair_type_drain.items()
                },
                "smoothness_main": self.smoothness_main.to_dict(),
                "completeness_main": self.completeness_main.to_dict(),
                "completeness_drain": (
                    self.completeness_drain.to_dict()
                    if self.completeness_drain is not None
                    else None
                ),
            },
            "failure_samples": failures,
            "event_windows_included": bool(include_event_windows),
        }
        if include_event_windows:
            out["event_windows"] = [r.to_dict() for r in self.event_windows]
        else:
            out["event_window_count_omitted"] = len(self.event_windows)
        return out


def aggregate_episode_reports(
    reports: Sequence[EpisodeEventReport],
    *,
    include_event_windows: bool = False,
) -> dict[str, Any]:
    """Aggregate multiple versioned episode reports into a reward-independent summary.

    Raises :class:`MetricInvariantError` on empty/mismatched schema versions, PET window
    mismatches, TTC filtering/model config mismatches, or any ratio invariant error.
    """
    if not reports:
        raise MetricInvariantError("aggregate_episode_reports requires at least one report")
    pet_thr = reports[0].pet_risk_threshold_s
    pet_max_gap = reports[0].pet_max_interaction_gap_s
    for rep in reports:
        if rep.schema_version != SCHEMA_VERSION:
            raise MetricInvariantError(
                f"schema version mismatch: got {rep.schema_version!r}, expected {SCHEMA_VERSION!r}"
            )
        if rep.pet_risk_threshold_s != pet_thr:
            raise MetricInvariantError(
                f"pet_risk_threshold_s mismatch: got {rep.pet_risk_threshold_s}, expected {pet_thr}"
            )
        if rep.pet_max_interaction_gap_s != pet_max_gap:
            raise MetricInvariantError(
                f"pet_max_interaction_gap_s mismatch: got {rep.pet_max_interaction_gap_s}, "
                f"expected {pet_max_gap}"
            )

    all_pets = [ev for rep in reports for ev in rep.pet_events]
    pet_by_phase = {
        ps: build_pet_summary(
            all_pets,
            risk_threshold_s=pet_thr,
            max_interaction_gap_s=pet_max_gap,
            phase_scope=ps,
        ).to_dict()
        for ps in PHASE_SCOPES
    }

    ttc_main_pooled = combine_ttc_summaries([rep.ttc_main for rep in reports], phase="main", pair_type="all")
    main_pair_keys = sorted(
        {"av_cyclist", *(k for rep in reports for k in rep.ttc_by_pair_type_main.keys())}
    )
    ttc_by_pair_main_pooled: dict[str, dict[str, Any]] = {"all": ttc_main_pooled.to_dict()}
    for pk in main_pair_keys:
        if pk == "all":
            continue
        p_sums = [
            rep.ttc_by_pair_type_main[pk]
            for rep in reports
            if pk in rep.ttc_by_pair_type_main
        ]
        if p_sums:
            pooled_pk = combine_ttc_summaries(p_sums, phase="main", pair_type=pk)
            if pooled_pk.spec_key() != ttc_main_pooled.spec_key():
                raise MetricInvariantError(
                    f"ttc_by_pair_type_main[{pk!r}] config differs from pooled ttc_main"
                )
        else:
            pooled_pk = _empty_ttc_summary_like(ttc_main_pooled, "main", pk)
        ttc_by_pair_main_pooled[pk] = pooled_pk.to_dict()

    drain_ttcs = [rep.ttc_drain for rep in reports if rep.ttc_drain is not None]
    ttc_drain_pooled = (
        combine_ttc_summaries(drain_ttcs, phase="drain", pair_type="all")
        if drain_ttcs
        else None
    )
    drain_pair_keys = sorted(
        {k for rep in reports for k in rep.ttc_by_pair_type_drain.keys()}
    )
    ttc_by_pair_drain_pooled: dict[str, dict[str, Any]] = {}
    if ttc_drain_pooled is not None:
        ttc_by_pair_drain_pooled["all"] = ttc_drain_pooled.to_dict()
    for pk in drain_pair_keys:
        if pk == "all":
            continue
        p_sums = [
            rep.ttc_by_pair_type_drain[pk]
            for rep in reports
            if pk in rep.ttc_by_pair_type_drain
        ]
        if p_sums:
            pooled_pk = combine_ttc_summaries(p_sums, phase="drain", pair_type=pk)
            if ttc_drain_pooled is not None and pooled_pk.spec_key() != ttc_drain_pooled.spec_key():
                raise MetricInvariantError(
                    f"ttc_by_pair_type_drain[{pk!r}] config differs from pooled ttc_drain"
                )
            ttc_by_pair_drain_pooled[pk] = pooled_pk.to_dict()

    smooth_agg = aggregate_smoothness([rep.smoothness_main for rep in reports])
    comp_main = _pool_completeness([rep.completeness_main for rep in reports], "main")
    drain_comps = [rep.completeness_drain for rep in reports if rep.completeness_drain is not None]
    comp_drain = _pool_completeness(drain_comps, "drain") if drain_comps else None

    return {
        "schema_version": SCHEMA_VERSION,
        "schema_origin": SCHEMA_ORIGIN,
        "legacy_metrics_compatible": False,
        "legacy_cyc_ttc3_reused": False,
        "reward_variant_comparable": True,
        "jerk_unit": JERK_UNIT,
        "legacy_reward_smooth_unit": LEGACY_REWARD_SMOOTH_UNIT,
        "quantile_method": QUANTILE_METHOD,
        "episode_count": len(reports),
        "episode_ids": [rep.episode_id for rep in reports],
        "ttc_av_cyclist_main": ttc_by_pair_main_pooled["av_cyclist"],
        "external_selection_summary": {
            # Strictly main-phase PET & TTC; drain/cross_phase remain separated below.
            "pet_summary": pet_by_phase["main"],
            "pet_by_phase": pet_by_phase,
            "ttc_main": ttc_main_pooled.to_dict(),
            "ttc_av_cyclist_main": ttc_by_pair_main_pooled["av_cyclist"],
            "ttc_by_pair_type_main": ttc_by_pair_main_pooled,
            "smoothness_main": smooth_agg,
            "completeness_main": comp_main,
        },
        "drain_summary": {
            "pet_drain": pet_by_phase["drain"],
            "pet_cross_phase": pet_by_phase["cross_phase"],
            "ttc_drain": ttc_drain_pooled.to_dict() if ttc_drain_pooled is not None else None,
            "ttc_av_cyclist_drain": ttc_by_pair_drain_pooled.get("av_cyclist"),
            "ttc_by_pair_type_drain": ttc_by_pair_drain_pooled,
            "completeness_drain": comp_drain,
        },
        "event_windows_included": bool(include_event_windows),
        "per_episode": [
            rep.to_dict(include_event_windows=include_event_windows) for rep in reports
        ],
    }
