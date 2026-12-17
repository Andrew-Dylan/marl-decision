"""Shared constants, action-tier sets, and per-step context structs for the safety shield."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

# Discrete action indices shared across 7-action and 9-action policies
ACT_KEEP: int = 0
ACT_ACCEL: int = 1
ACT_STRONG_ACCEL: int = 2
ACT_DECEL: int = 3
ACT_YIELD_STOP: int = 4
ACT_LANE_LEFT: int = 5
ACT_LANE_RIGHT: int = 6
ACT_MILD_ACCEL: int = 7
ACT_MILD_DECEL: int = 8

# Precomputed OBB half-extents, circumradii, and heading (sin, cos) constants for
# zero-allocation pure-float safety shield queries.
EGO_HL: float = 2.25
EGO_HW: float = 0.90
EGO_R: float = math.hypot(EGO_HL, EGO_HW)
CYC_HL: float = 0.90
CYC_HW: float = 0.325
CYC_R: float = math.hypot(CYC_HL, CYC_HW)
VEH_HL: float = 2.35
VEH_HW: float = 0.95
VEH_R: float = math.hypot(VEH_HL, VEH_HW)

SHIELD_ANG_SC: dict[float, tuple[float, float]] = {
    deg: (math.sin(math.radians(deg)), math.cos(math.radians(deg)))
    for deg in (-68.0, -60.0, -48.0, -28.0, -22.0, -20.0, 20.0, 22.0, 28.0, 48.0, 68.0)
}


@dataclass(frozen=True)
class ActionSets:
    """Action index tuples for graduated longitudinal/lateral restriction tiers."""

    accel: tuple[int, ...]
    gentle_mod: tuple[int, ...]
    mod: tuple[int, ...]
    hard: tuple[int, ...]


def build_action_sets(num_actions: int) -> ActionSets:
    """Build tier action tuples for 7-action or 9-action discrete layouts."""
    if num_actions >= 9:
        return ActionSets(
            accel=(ACT_MILD_ACCEL, ACT_ACCEL, ACT_STRONG_ACCEL),
            gentle_mod=(
                ACT_KEEP,
                ACT_MILD_ACCEL,
                ACT_ACCEL,
                ACT_STRONG_ACCEL,
                ACT_LANE_LEFT,
                ACT_LANE_RIGHT,
            ),
            mod=(
                ACT_KEEP,
                ACT_MILD_ACCEL,
                ACT_ACCEL,
                ACT_STRONG_ACCEL,
                ACT_MILD_DECEL,
                ACT_LANE_LEFT,
                ACT_LANE_RIGHT,
            ),
            hard=(
                ACT_KEEP,
                ACT_MILD_ACCEL,
                ACT_ACCEL,
                ACT_STRONG_ACCEL,
                ACT_MILD_DECEL,
                ACT_DECEL,
                ACT_LANE_LEFT,
                ACT_LANE_RIGHT,
            ),
        )
    gentle_7 = (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL, ACT_LANE_LEFT, ACT_LANE_RIGHT)
    return ActionSets(
        accel=(ACT_ACCEL, ACT_STRONG_ACCEL),
        gentle_mod=gentle_7,
        mod=gentle_7,
        hard=(
            ACT_KEEP,
            ACT_ACCEL,
            ACT_STRONG_ACCEL,
            ACT_DECEL,
            ACT_LANE_LEFT,
            ACT_LANE_RIGHT,
        ),
    )


@dataclass
class EgoShieldContext:
    """Parsed ego state and speed-aware stopping thresholds for one agent decision."""

    ego_speed: float
    dist_junc: float
    in_junc: bool
    near_junc: bool
    turn_l: bool
    turn_r: bool
    tls_dist: float
    tls_green: bool
    v_surge: float
    v_strong: float
    t_warn: float
    t_mod: float
    t_hard: float
    ttc_horizon: float


@dataclass
class RiskFlags:
    """Aggregated conflict/proximity flags gathered across visible entity layers."""

    has_junc_foe: bool = False
    has_tight_foe: bool = False
    has_cyc_junc_foe: bool = False
    has_cyc_tight_foe: bool = False
    has_close_ahead_cyc: bool = False
    has_close_ahead_veh: bool = False
    has_occluder_35m: bool = False


def block_actions(mask_row: np.ndarray, action_indices: tuple[int, ...], num_actions: int) -> None:
    """In-place disable ``action_indices`` in a single agent's boolean mask row."""
    for a in action_indices:
        if 0 <= a < num_actions:
            mask_row[a] = False


def parse_ego_context(
    row: list[float],
    *,
    ego_dim: int,
    max_speed: float,
    perception_range: float,
    ttc_threshold: float,
    hard_ttc_threshold: float,
    ttc_horizon: float,
) -> EgoShieldContext | None:
    """Decode ego kinematics, turn intent, and TLS state from one observation row.

    Returns ``None`` if all ego features are zero (inactive / padded agent slot).
    """
    non_zero = False
    for j_e in range(ego_dim):
        v_e = row[j_e]
        if v_e > 1e-8 or v_e < -1e-8:
            non_zero = True
            break
    if not non_zero:
        return None

    ego_speed = row[0] * max_speed
    if ego_speed < 0.0:
        ego_speed = 0.0
    dist_junc = row[4] * perception_range
    in_junc = row[5] > 0.5
    turn_l = (ego_dim >= 9) and (row[6] > 0.5)
    turn_r = (ego_dim >= 9) and (row[8] > 0.5)
    if ego_dim >= 11:
        tls_dist = row[9] * perception_range
        tls_green = row[10] > 0.5
    elif ego_dim >= 8:
        tls_dist = row[6] * perception_range
        tls_green = row[7] > 0.5
    else:
        tls_dist = perception_range
        tls_green = True

    near_junc = in_junc or (dist_junc <= 22.0)
    v_surge = min(max_speed, max(ego_speed + 1.6, 1.2))
    v_strong = min(max_speed, max(ego_speed + 2.6, 2.2))

    # Speed-aware stopping thresholds
    t_warn = ttc_threshold
    t_hard = min(ttc_threshold, max(hard_ttc_threshold, (ego_speed - 3.0) / 3.2))
    t_mod = min(ttc_threshold, max(hard_ttc_threshold + 0.5, t_hard + 0.4))

    return EgoShieldContext(
        ego_speed=ego_speed,
        dist_junc=dist_junc,
        in_junc=in_junc,
        near_junc=near_junc,
        turn_l=turn_l,
        turn_r=turn_r,
        tls_dist=tls_dist,
        tls_green=tls_green,
        v_surge=v_surge,
        v_strong=v_strong,
        t_warn=t_warn,
        t_mod=t_mod,
        t_hard=t_hard,
        ttc_horizon=ttc_horizon,
    )
