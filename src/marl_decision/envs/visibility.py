"""Deterministic multi-ray 2D OBB visibility and polar hidden-cyclist risk-belief targets."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Iterable, Mapping

import numpy as np

if TYPE_CHECKING:
    from marl_decision.envs.observation import SimSnapshot, VehicleState

DEFAULT_LOS_NUM_RAYS: int = 5
DEFAULT_LOS_MIN_VIS_RATIO: float = 0.30

POLAR_ANGULAR_SECTORS_24: int = 8
POLAR_ANGULAR_SECTORS: int = POLAR_ANGULAR_SECTORS_24
# Actionable 270-deg arc [-157.5 deg, +112.5 deg): Front(0), FL(1), Left(2), Rear-Right(5), Right(6), FR(7).
# Drops non-conflict 3 (Rear-Left) and 4 (Pure Rear).
POLAR_ACTIONABLE_SECTORS_18: tuple[int, ...] = (0, 1, 2, 5, 6, 7)
_SECTOR8_TO_18: dict[int, int] = {
    s8: idx for idx, s8 in enumerate(POLAR_ACTIONABLE_SECTORS_18)
}

POLAR_DISTANCE_EDGES_M: tuple[float, float, float, float] = (0.0, 15.0, 35.0, 60.0)
POLAR_RADIAL_RINGS: int = len(POLAR_DISTANCE_EDGES_M) - 1
POLAR_BELIEF_DIM_24: int = POLAR_ANGULAR_SECTORS_24 * POLAR_RADIAL_RINGS  # 24
POLAR_BELIEF_DIM_18: int = len(POLAR_ACTIONABLE_SECTORS_18) * POLAR_RADIAL_RINGS  # 18
POLAR_BELIEF_DIM: int = POLAR_BELIEF_DIM_24


@dataclass(frozen=True)
class CyclistVisibility:
    """Line-of-sight visibility result for a single ego->cyclist pair."""

    visible: bool
    visible_rays: int
    total_rays: int = DEFAULT_LOS_NUM_RAYS
    primary_occluder_id: str | None = None

    @property
    def vis_ratio(self) -> float:
        return float(self.visible_rays) / float(max(self.total_rays, 1))


def cyclist_obb_sample_points(
    cyc: VehicleState,
    num_rays: int = DEFAULT_LOS_NUM_RAYS,
) -> tuple[tuple[float, float], ...]:
    """Return world-frame target points for a cyclist: center only (1) or center + 4 OBB corners (5)."""
    cx = float(cyc.x)
    cy = float(cyc.y)
    if num_rays == 1:
        return ((cx, cy),)
    if num_rays != 5:
        raise ValueError(f"Unsupported num_rays={num_rays}; expected 1 or 5.")

    rad = math.radians(float(cyc.angle_deg))
    fx = math.sin(rad)
    fy = math.cos(rad)
    lx = -fy
    ly = fx

    hl = 0.5 * max(0.0, float(cyc.length))
    hw = 0.5 * max(0.0, float(cyc.width))

    return (
        (cx, cy),
        (cx + hl * fx + hw * lx, cy + hl * fy + hw * ly),
        (cx + hl * fx - hw * lx, cy + hl * fy - hw * ly),
        (cx - hl * fx + hw * lx, cy - hl * fy + hw * ly),
        (cx - hl * fx - hw * lx, cy - hl * fy - hw * ly),
    )


def segment_intersects_obb(
    p0: tuple[float, float],
    p1: tuple[float, float],
    occ: VehicleState,
) -> bool:
    """Return True if closed 2D line segment ``p0 -> p1`` intersects ``occ``'s 2D OBB."""
    hl = 0.5 * max(0.0, float(occ.length))
    hw = 0.5 * max(0.0, float(occ.width))
    if hl <= 1e-9 or hw <= 1e-9:
        return False

    rad = math.radians(float(occ.angle_deg))
    fx = math.sin(rad)
    fy = math.cos(rad)
    lx = -fy
    ly = fx

    ox = float(occ.x)
    oy = float(occ.y)
    d0x = float(p0[0]) - ox
    d0y = float(p0[1]) - oy
    d1x = float(p1[0]) - ox
    d1y = float(p1[1]) - oy

    u0 = d0x * fx + d0y * fy
    v0 = d0x * lx + d0y * ly
    u1 = d1x * fx + d1y * fy
    v1 = d1x * lx + d1y * ly

    t0 = 0.0
    t1 = 1.0
    eps = 1e-12

    for s0, ds, s_min, s_max in (
        (u0, u1 - u0, -hl, hl),
        (v0, v1 - v0, -hw, hw),
    ):
        if abs(ds) <= eps:
            if s0 < s_min - eps or s0 > s_max + eps:
                return False
            continue
        inv = 1.0 / ds
        a = (s_min - s0) * inv
        b = (s_max - s0) * inv
        t_enter, t_exit = (a, b) if a <= b else (b, a)
        if t_enter > t0:
            t0 = t_enter
        if t_exit < t1:
            t1 = t_exit
        if t0 > t1 + eps:
            return False

    return t0 <= t1 + eps


def filter_occluders(
    vehicles: Mapping[str, VehicleState] | Iterable[VehicleState],
    *,
    ego_id: str,
    target_id: str,
    cyclist_vclass: str = "bicycle",
) -> tuple[VehicleState, ...]:
    """Extract motorized occluders (excluding ego, target, and bicycles)."""
    seq = vehicles.values() if isinstance(vehicles, Mapping) else vehicles
    return tuple(
        v
        for v in seq
        if v.veh_id != ego_id and v.veh_id != target_id and v.vclass != cyclist_vclass
    )


def compute_cyclist_visibility(
    ego: VehicleState,
    cyc: VehicleState,
    occluders: Mapping[str, VehicleState] | Iterable[VehicleState],
    *,
    perception_range: float = 60.0,
    cyclist_vclass: str = "bicycle",
    min_vis_ratio: float = DEFAULT_LOS_MIN_VIS_RATIO,
    num_rays: int = DEFAULT_LOS_NUM_RAYS,
) -> CyclistVisibility:
    """Evaluate multi-ray 2D OBB line-of-sight visibility from ``ego`` to ``cyc``.

    A cyclist inside ``perception_range`` is visible iff ``vis_ratio >= min_vis_ratio``
    (default 5 rays with ``min_vis_ratio = 0.30`` -> 0/5 and 1/5 grazing corner occluded;
    >= 2/5 visible).
    """
    ex = float(ego.x)
    ey = float(ego.y)
    cx = float(cyc.x)
    cy = float(cyc.y)
    dist = math.hypot(cx - ex, cy - ey)
    if dist > float(perception_range):
        return CyclistVisibility(
            visible=False,
            visible_rays=0,
            total_rays=num_rays,
            primary_occluder_id=None,
        )

    occ_tuple = filter_occluders(
        occluders,
        ego_id=ego.veh_id,
        target_id=cyc.veh_id,
        cyclist_vclass=cyclist_vclass,
    )
    mid_x = 0.5 * (ex + cx)
    mid_y = 0.5 * (ey + cy)
    cyc_half_diag = (
        0.5 * math.hypot(max(0.0, float(cyc.length)), max(0.0, float(cyc.width)))
        if num_rays > 1
        else 0.0
    )
    seg_half = 0.5 * dist + cyc_half_diag + 1e-3

    nearby_occ: list[tuple[float, VehicleState]] = []
    for occ in occ_tuple:
        occ_half_diag = 0.5 * math.hypot(max(0.0, float(occ.length)), max(0.0, float(occ.width)))
        if math.hypot(float(occ.x) - mid_x, float(occ.y) - mid_y) <= seg_half + occ_half_diag:
            occ_dist = math.hypot(float(occ.x) - ex, float(occ.y) - ey)
            nearby_occ.append((occ_dist, occ))

    if not nearby_occ:
        return CyclistVisibility(
            visible=True,
            visible_rays=num_rays,
            total_rays=num_rays,
            primary_occluder_id=None,
        )

    nearby_occ.sort(key=lambda item: (item[0], item[1].veh_id))
    sample_pts = cyclist_obb_sample_points(cyc, num_rays=num_rays)
    p0 = (ex, ey)

    visible_rays = 0
    blocker_counts: dict[str, int] = {}
    blocker_dists: dict[str, float] = {}

    for pt in sample_pts:
        hit_id: str | None = None
        for occ_dist, occ in nearby_occ:
            if segment_intersects_obb(p0, pt, occ):
                hit_id = occ.veh_id
                blocker_counts[hit_id] = blocker_counts.get(hit_id, 0) + 1
                if hit_id not in blocker_dists:
                    blocker_dists[hit_id] = occ_dist
                break
        if hit_id is None:
            visible_rays += 1

    primary_occ: str | None = None
    if blocker_counts:
        primary_occ = min(
            blocker_counts.keys(),
            key=lambda vid: (-blocker_counts[vid], blocker_dists[vid], vid),
        )

    vis_ratio = float(visible_rays) / float(max(len(sample_pts), 1))
    is_visible = (vis_ratio + 1e-9) >= float(min_vis_ratio)
    return CyclistVisibility(
        visible=is_visible,
        visible_rays=visible_rays,
        total_rays=len(sample_pts),
        primary_occluder_id=primary_occ,
    )


def polar_sector_and_ring(
    rel_long: float,
    rel_lat: float,
    *,
    perception_range: float = 60.0,
) -> tuple[int, int] | None:
    """Return ``(ring_idx in {0,1,2}, sector8_idx in {0..7})`` or ``None`` if beyond range."""
    dist = math.hypot(float(rel_long), float(rel_lat))
    r_max = float(perception_range)
    if dist > r_max:
        return None

    scale = r_max / 60.0
    ring1 = POLAR_DISTANCE_EDGES_M[1] * scale
    ring2 = POLAR_DISTANCE_EDGES_M[2] * scale
    if dist < ring1:
        ring_idx = 0
    elif dist < ring2:
        ring_idx = 1
    else:
        ring_idx = 2

    theta = math.atan2(float(rel_lat), float(rel_long))
    sector_width = (2.0 * math.pi) / float(POLAR_ANGULAR_SECTORS_24)
    shifted = (theta + 0.5 * sector_width) % (2.0 * math.pi)
    sector8_idx = int(shifted // sector_width) % POLAR_ANGULAR_SECTORS_24
    return ring_idx, sector8_idx


def polar_bin_index(
    rel_long: float,
    rel_lat: float,
    *,
    perception_range: float = 60.0,
    grid_dim: int = POLAR_BELIEF_DIM_24,
) -> int | None:
    """Map ego-centric ``(rel_long, rel_lat)`` into ``[0, grid_dim)`` for ``24`` or ``18`` grid."""
    sr = polar_sector_and_ring(rel_long, rel_lat, perception_range=perception_range)
    if sr is None:
        return None
    ring_idx, sector8_idx = sr
    if grid_dim == POLAR_BELIEF_DIM_24:
        return ring_idx * POLAR_ANGULAR_SECTORS_24 + sector8_idx
    if grid_dim == POLAR_BELIEF_DIM_18:
        mapped = _SECTOR8_TO_18.get(sector8_idx)
        if mapped is None:
            return None
        return ring_idx * len(POLAR_ACTIONABLE_SECTORS_18) + mapped
    raise ValueError(f"Unsupported grid_dim={grid_dim}; expected 24 or 18.")


def get_polar_region_masks(grid_dim: int = POLAR_BELIEF_DIM_24) -> dict[str, np.ndarray]:
    """Return disjoint boolean region masks partitioning the ``24`` or ``18`` polar belief grid.

    Regions:
    - ``front_near``: ring 0 ([0, 15)m), sectors {7, 0, 1}
    - ``front_mid``: ring 1 ([15, 35)m), sectors {7, 0, 1}
    - ``right_hook_lateral``: rings 0 & 1 ([0, 35)m), sectors {2, 5, 6} (Left, Rear-Right, Right)
    - ``far_ring``: ring 2 ([35, 60]m), all active sectors
    - ``rear_nonconflict`` (24d only): rings 0 & 1 ([0, 35)m), sectors {3, 4}
    """
    if grid_dim not in (POLAR_BELIEF_DIM_24, POLAR_BELIEF_DIM_18):
        raise ValueError(f"Unsupported grid_dim={grid_dim}; expected 24 or 18.")

    masks: dict[str, np.ndarray] = {
        "front_near": np.zeros(grid_dim, dtype=bool),
        "front_mid": np.zeros(grid_dim, dtype=bool),
        "right_hook_lateral": np.zeros(grid_dim, dtype=bool),
        "far_ring": np.zeros(grid_dim, dtype=bool),
    }
    if grid_dim == POLAR_BELIEF_DIM_24:
        masks["rear_nonconflict"] = np.zeros(grid_dim, dtype=bool)

    active_sectors = (
        tuple(range(POLAR_ANGULAR_SECTORS_24))
        if grid_dim == POLAR_BELIEF_DIM_24
        else POLAR_ACTIONABLE_SECTORS_18
    )
    stride = len(active_sectors)

    for ring_idx in range(POLAR_RADIAL_RINGS):
        for local_s_idx, s8 in enumerate(active_sectors):
            cell = ring_idx * stride + local_s_idx
            if ring_idx == 2:
                masks["far_ring"][cell] = True
            elif s8 in (7, 0, 1):
                if ring_idx == 0:
                    masks["front_near"][cell] = True
                else:
                    masks["front_mid"][cell] = True
            elif s8 in (2, 5, 6):
                masks["right_hook_lateral"][cell] = True
            else:
                masks["rear_nonconflict"][cell] = True

    return masks


def compute_polar_hidden_belief_target(
    snapshot: SimSnapshot,
    agent_id: str,
    *,
    perception_range: float = 60.0,
    cyclist_vclass: str = "bicycle",
    min_vis_ratio: float = DEFAULT_LOS_MIN_VIS_RATIO,
    num_rays: int = DEFAULT_LOS_NUM_RAYS,
    grid_dim: int = POLAR_BELIEF_DIM_24,
) -> np.ndarray:
    """Build ``24``- or ``18``-dim binary indicator of currently occluded cyclists per ego-polar cell."""
    if grid_dim not in (POLAR_BELIEF_DIM_24, POLAR_BELIEF_DIM_18):
        raise ValueError(f"Unsupported grid_dim={grid_dim}; expected 24 or 18.")

    target = np.zeros(grid_dim, dtype=np.float32)
    ego = snapshot.vehicles.get(agent_id)
    if ego is None:
        return target

    rad = math.radians(float(ego.angle_deg))
    fx = math.sin(rad)
    fy = math.cos(rad)
    lx = -fy
    ly = fx

    motorized = tuple(
        v
        for v in snapshot.vehicles.values()
        if v.veh_id != agent_id and v.vclass != cyclist_vclass
    )

    for veh in snapshot.vehicles.values():
        if veh.vclass != cyclist_vclass or veh.veh_id == agent_id:
            continue
        dx = float(veh.x) - float(ego.x)
        dy = float(veh.y) - float(ego.y)
        if math.hypot(dx, dy) > float(perception_range):
            continue
        vis = compute_cyclist_visibility(
            ego,
            veh,
            motorized,
            perception_range=perception_range,
            cyclist_vclass=cyclist_vclass,
            min_vis_ratio=min_vis_ratio,
            num_rays=num_rays,
        )
        if vis.visible:
            continue
        rel_long = dx * fx + dy * fy
        rel_lat = dx * lx + dy * ly
        bidx = polar_bin_index(
            rel_long,
            rel_lat,
            perception_range=perception_range,
            grid_dim=grid_dim,
        )
        if bidx is not None:
            target[bidx] = 1.0

    return target
