"""Layer 1b: Motorized vehicle lane-change guards, OBB/TTC checks, and junction-entry speed cap."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from marl_decision.algos.shield.types import (
    ACT_ACCEL,
    ACT_KEEP,
    ACT_LANE_LEFT,
    ACT_LANE_RIGHT,
    ACT_STRONG_ACCEL,
    EGO_HL,
    EGO_HW,
    EGO_R,
    SHIELD_ANG_SC,
    VEH_HL,
    VEH_HW,
    VEH_R,
    ActionSets,
    EgoShieldContext,
    RiskFlags,
    block_actions,
)
from marl_decision.envs.observation import _obb_distance_raw, _obb_ttc_raw


def _block_with_audit(
    mask_row: np.ndarray,
    action_indices: tuple[int, ...],
    num_actions: int,
    audit_events: list[dict[str, Any]] | None,
    rule: str,
    meta: dict[str, Any] | None = None,
) -> None:
    """Apply ``block_actions`` unchanged; optionally append diagnostic attribution."""
    if audit_events is None:
        block_actions(mask_row, action_indices, num_actions)
        return
    valid = tuple(int(a) for a in action_indices if 0 <= a < num_actions)
    newly = tuple(a for a in valid if bool(mask_row[a]))
    block_actions(mask_row, action_indices, num_actions)
    entry: dict[str, Any] = {
        "rule": rule,
        "actions": valid,
        "newly_blocked": newly,
    }
    if meta:
        entry.update(meta)
    audit_events.append(entry)


def evaluate_visible_vehicle_risk(
    row: list[float],
    vis_mask_row: np.ndarray,
    ctx: EgoShieldContext,
    acts: ActionSets,
    flags: RiskFlags,
    *,
    veh_start: int,
    max_vehicles: int,
    slot_dim: int,
    obs_dim: int,
    perception_range: float,
    num_actions: int,
    min_headway_m: float,
    motor_vehicle_gating: bool,
    early_smooth_yield: bool,
    audit_events: list[dict[str, Any]] | None = None,
) -> None:
    """Apply Layer 1b visible motor-vehicle guards and junction-entry speed cap to ``vis_mask_row``."""
    ego_speed = ctx.ego_speed
    dist_junc = ctx.dist_junc
    in_junc = ctx.in_junc
    near_junc = ctx.near_junc
    turn_l = ctx.turn_l
    turn_r = ctx.turn_r
    v_surge = ctx.v_surge
    v_strong = ctx.v_strong
    t_warn = ctx.t_warn
    t_mod = ctx.t_mod
    t_hard = ctx.t_hard
    ttc_h = ctx.ttc_horizon

    for m in range(max_vehicles):
        base = veh_start + m * slot_dim
        if base + 6 > obs_dim:
            break
        if float(row[base]) <= 0.5:
            continue

        v_long = float(row[base + 1]) * perception_range
        v_lat = float(row[base + 2]) * perception_range
        v_dvlong = float(row[base + 3]) * 15.0
        v_dvlat = float(row[base + 4]) * 15.0
        v_dist = math.hypot(v_long, v_lat)
        if v_dist <= 35.0 and v_long > -5.0:
            flags.has_occluder_35m = True
        if 0.0 < v_long <= 14.0 and abs(v_lat) <= 2.3:
            flags.has_close_ahead_veh = True

        # Adjacent-lane side-swipe & junction stop-line lane-change guards
        if 1.2 <= v_lat <= 5.2 and (
            -9.0 <= v_long <= 12.0 or (-18.0 <= v_long < -9.0 and v_dvlong > 2.0)
        ):
            _block_with_audit(
                vis_mask_row, (ACT_LANE_LEFT,), num_actions, audit_events,
                "vehicle_risk.side_lane_left",
                {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                 "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "ttc_s": None}
                if audit_events is not None else None,
            )
        if -5.2 <= v_lat <= -1.2 and (
            -9.0 <= v_long <= 12.0 or (-18.0 <= v_long < -9.0 and v_dvlong > 2.0)
        ):
            _block_with_audit(
                vis_mask_row, (ACT_LANE_RIGHT,), num_actions, audit_events,
                "vehicle_risk.side_lane_right",
                {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                 "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "ttc_s": None}
                if audit_events is not None else None,
            )
        if (in_junc or dist_junc < 12.0) and v_dist < 20.0:
            _block_with_audit(
                vis_mask_row, (ACT_LANE_LEFT, ACT_LANE_RIGHT), num_actions, audit_events,
                "vehicle_risk.junc_lane_change",
                {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                 "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "dist_junc_m": dist_junc,
                 "in_junc": in_junc, "ttc_s": None}
                if audit_events is not None else None,
            )

        # When motorized low-level controller handles following & priority RoW, skip full motor OBB/TTC
        if not motor_vehicle_gating:
            if (
                early_smooth_yield
                and near_junc
                and ego_speed > 5.0
                and 0.0 < v_long <= 24.0
                and abs(v_lat) <= 4.0
                and slot_dim >= 9
                and base + 9 <= obs_dim
            ):
                cos_dt_x = float(row[base + 6])
                sin_dt_x = float(row[base + 7])
                is_opp_x = (cos_dt_x < -0.94) and (abs(sin_dt_x) < 0.12) and (abs(v_lat) > 2.5)
                if abs(sin_dt_x) > 0.30 and not is_opp_x:
                    norm_vx = math.hypot(cos_dt_x, sin_dt_x)
                    if norm_vx > 1e-4:
                        vux_x = -sin_dt_x / norm_vx
                        vuy_x = cos_dt_x / norm_vx
                        ttc_xm = _obb_ttc_raw(
                            0.0, 0.0, 0.0, ego_speed, 0.0, 1.0, EGO_HL, EGO_HW, EGO_R,
                            -v_lat, v_long, -v_dvlat, ego_speed + v_dvlong, vux_x, vuy_x,
                            VEH_HL, VEH_HW, VEH_R, 0.175, ttc_h,
                        )
                        _xm_meta = (
                            {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                             "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist,
                             "ttc_s": ttc_xm, "t_hard_s": t_hard, "t_mod_s": t_mod,
                             "t_warn_s": t_warn, "ego_speed_mps": ego_speed,
                             "dist_junc_m": dist_junc, "in_junc": in_junc,
                             "cos_dt": cos_dt_x, "sin_dt": sin_dt_x}
                            if audit_events is not None else None
                        )
                        if ttc_xm < t_hard:
                            _block_with_audit(
                                vis_mask_row, acts.hard, num_actions, audit_events,
                                "vehicle_risk.non_gating_crossing_hard", _xm_meta,
                            )
                        elif ttc_xm < t_mod:
                            _block_with_audit(
                                vis_mask_row, acts.mod, num_actions, audit_events,
                                "vehicle_risk.non_gating_crossing_mod", _xm_meta,
                            )
                        elif ttc_xm < t_warn:
                            _block_with_audit(
                                vis_mask_row, acts.accel, num_actions, audit_events,
                                "vehicle_risk.non_gating_crossing_accel", _xm_meta,
                            )
            continue

        if slot_dim >= 9 and base + 9 <= obs_dim:
            cos_dt = float(row[base + 6])
            sin_dt = float(row[base + 7])
            v_acc = float(row[base + 8]) * 5.0
        else:
            cos_dt, sin_dt, v_acc = 1.0, 0.0, 0.0

        if abs(cos_dt) + abs(sin_dt) <= 1e-4:
            vu_x, vu_y = 0.0, 1.0
            same_dir_ok = abs(v_lat) < 2.1
        else:
            norm_v = math.hypot(cos_dt, sin_dt)
            vu_x = -sin_dt / norm_v
            vu_y = cos_dt / norm_v
            same_dir_ok = cos_dt > 0.2

        vx_o = -v_dvlat
        vy_o = ego_speed + v_dvlong
        v_spd = math.hypot(vx_o, vy_o)
        vx_rel = -v_lat
        vy_rel = v_long
        is_pure_opp = (cos_dt < -0.94) and (abs(sin_dt) < 0.12) and (abs(v_lat) > 2.5)
        if (
            near_junc
            and not (v_long < -1.5 and abs(v_lat) < 2.2 and cos_dt > 0.7)
            and v_long > -1.0
            and v_dist <= 26.0
            and not is_pure_opp
        ):
            if (abs(sin_dt) > 0.18 and v_spd > 0.5) or (
                cos_dt < -0.5 and abs(v_lat) <= 10.0 and v_spd > 1.0
            ):
                flags.has_junc_foe = True
                if v_dist <= 16.0:
                    flags.has_tight_foe = True

        d_obb = _obb_distance_raw(
            0.0, 0.0, 0.0, 1.0, EGO_HL, EGO_HW,
            vx_rel, vy_rel, vu_x, vu_y, VEH_HL, VEH_HW,
        )

        # Same-corridor forward leader kinematics
        if v_long > 0.5 and abs(v_lat) < 2.1 and same_dir_ok:
            gap = max(0.0, d_obb)
            v_close = max(0.0, -v_dvlong)
            ldr_brake = max(0.0, -v_acc)
            ttc_long = gap / max(v_close, 1e-4)
            eff_gap = max(0.2, gap - 2.0)
            a_req = (v_close * v_close) / (2.0 * eff_gap) + 0.35 * ldr_brake
            d_warn = (v_close * v_close) / 4.2 + ego_speed * 1.05 + min_headway_m
            d_strong = (v_close * v_close) / 3.8 + ego_speed * 1.35 + min_headway_m + 1.5
            d_mod = (v_close * v_close) / 5.0 + ego_speed * 0.50 + max(2.6, min_headway_m - 1.2)
            if gap < (min_headway_m - 0.3) or gap < d_warn or ttc_long < t_warn:
                _block_with_audit(
                    vis_mask_row, acts.accel, num_actions, audit_events,
                    "vehicle_risk.leader_accel",
                    {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                     "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_long, "gap_m": gap, "a_req": a_req}
                    if audit_events is not None else None,
                )
            elif gap < d_strong or ttc_long < (t_warn + 0.6):
                _block_with_audit(
                    vis_mask_row, (ACT_STRONG_ACCEL,), num_actions, audit_events,
                    "vehicle_risk.leader_strong_accel",
                    {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                     "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_long, "gap_m": gap}
                    if audit_events is not None else None,
                )
            if ego_speed > 0.02 and (gap < 2.6 or gap < d_mod or ttc_long < t_mod):
                _block_with_audit(
                    vis_mask_row, (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL), num_actions, audit_events,
                    "vehicle_risk.leader_mod",
                    {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                     "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_long, "gap_m": gap}
                    if audit_events is not None else None,
                )
            if ego_speed > 0.35 and (a_req > 1.5 or gap < 2.0 or ttc_long < t_hard):
                _block_with_audit(
                    vis_mask_row, acts.hard, num_actions, audit_events,
                    "vehicle_risk.leader_hard",
                    {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                     "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_long, "gap_m": gap, "a_req": a_req}
                    if audit_events is not None else None,
                )
        elif v_long > -1.5:
            # Crossing / merging / opposite / angled vehicles via exact OBB TTC
            ttc_cur = _obb_ttc_raw(
                0.0, 0.0, 0.0, ego_speed, 0.0, 1.0, EGO_HL, EGO_HW, EGO_R,
                vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, VEH_HL, VEH_HW, VEH_R,
                0.175, ttc_h,
            )
            ttc_srg = _obb_ttc_raw(
                0.0, 0.0, 0.0, v_surge, 0.0, 1.0, EGO_HL, EGO_HW, EGO_R,
                vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, VEH_HL, VEH_HW, VEH_R,
                0.175, ttc_h,
            )
            ttc_sa_v = _obb_ttc_raw(
                0.0, 0.0, 0.0, v_strong, 0.0, 1.0, EGO_HL, EGO_HW, EGO_R,
                vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, VEH_HL, VEH_HW, VEH_R,
                0.175, ttc_h,
            )
            if (in_junc or dist_junc <= 10.0) and (turn_l or turn_r):
                ang_turn = -22.0 if turn_l else 22.0
                au_x, au_y = SHIELD_ANG_SC[ang_turn]
                ttc_srg = min(
                    ttc_srg,
                    _obb_ttc_raw(
                        0.0, 0.0, v_surge * au_x, v_surge * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
                        vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, VEH_HL, VEH_HW, VEH_R,
                        0.175, ttc_h,
                    ),
                )
                ttc_sa_v = min(
                    ttc_sa_v,
                    _obb_ttc_raw(
                        0.0, 0.0, v_strong * au_x, v_strong * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
                        vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, VEH_HL, VEH_HW, VEH_R,
                        0.175, ttc_h,
                    ),
                )
                if ego_speed > 0.2:
                    ttc_cur = min(
                        ttc_cur,
                        _obb_ttc_raw(
                            0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
                            vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, VEH_HL, VEH_HW, VEH_R,
                            0.175, ttc_h,
                        ),
                    )

            blocking_ahead = v_long > 0.0 and abs(v_lat) < 2.2 and d_obb < 2.6
            if (
                blocking_ahead
                or ttc_cur < t_warn
                or ((in_junc or dist_junc <= 25.0) and ttc_srg < 2.6)
            ):
                _block_with_audit(
                    vis_mask_row, acts.accel, num_actions, audit_events,
                    "vehicle_risk.crossing_accel",
                    {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                     "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_cur, "ttc_surge_s": ttc_srg, "blocking_ahead": blocking_ahead}
                    if audit_events is not None else None,
                )
            elif (in_junc or dist_junc <= 28.0) and ttc_sa_v < 3.2:
                _block_with_audit(
                    vis_mask_row, (ACT_STRONG_ACCEL,), num_actions, audit_events,
                    "vehicle_risk.crossing_strong_accel",
                    {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                     "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_cur, "ttc_strong_s": ttc_sa_v}
                    if audit_events is not None else None,
                )
            if ego_speed > 0.02 and (blocking_ahead or ttc_cur < t_mod):
                _block_with_audit(
                    vis_mask_row, acts.mod, num_actions, audit_events,
                    "vehicle_risk.crossing_mod",
                    {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                     "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_cur, "t_mod_s": t_mod, "blocking_ahead": blocking_ahead}
                    if audit_events is not None else None,
                )
            if ego_speed > 0.35 and ((blocking_ahead and d_obb < 1.8) or ttc_cur < t_hard):
                _block_with_audit(
                    vis_mask_row, acts.hard, num_actions, audit_events,
                    "vehicle_risk.crossing_hard",
                    {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                     "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_cur, "t_hard_s": t_hard, "blocking_ahead": blocking_ahead}
                    if audit_events is not None else None,
                )

        if in_junc and v_long > -0.5 and v_dist <= 20.0 and not is_pure_opp:
            closing = (v_long * v_dvlong + v_lat * v_dvlat) < -0.3
            if (
                v_long > 1.5
                and abs(v_lat) < 2.8
                and abs(sin_dt) > 0.22
                and d_obb < 3.4
                and (closing or d_obb < 2.0)
            ):
                _ij_meta = (
                    {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                     "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                     "ttc_s": None, "closing": closing}
                    if audit_events is not None else None
                )
                _block_with_audit(
                    vis_mask_row, acts.accel, num_actions, audit_events,
                    "vehicle_risk.in_junc_close_accel", _ij_meta,
                )
                if ego_speed > 0.02:
                    _block_with_audit(
                        vis_mask_row, acts.mod, num_actions, audit_events,
                        "vehicle_risk.in_junc_close_mod", _ij_meta,
                    )
                if ego_speed > 0.35 and d_obb < 2.4:
                    _block_with_audit(
                        vis_mask_row, acts.hard, num_actions, audit_events,
                        "vehicle_risk.in_junc_close_hard", _ij_meta,
                    )

            if (abs(sin_dt) > 0.15 or (cos_dt < -0.5 and abs(v_lat) < 4.5)) and (
                ego_speed > 2.5 or v_spd > 1.0
            ):
                for ang in (-20.0, 20.0):
                    au_x, au_y = SHIELD_ANG_SC[ang]
                    if ego_speed > 2.5:
                        t_es = _obb_ttc_raw(
                            0.0, 0.0, v_surge * au_x, v_surge * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
                            vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, VEH_HL, VEH_HW, VEH_R,
                            0.175, ttc_h,
                        )
                        if t_es < 2.2:
                            _block_with_audit(
                                vis_mask_row, acts.accel, num_actions, audit_events,
                                "vehicle_risk.in_junc_sweep_accel",
                                {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                                 "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                                 "ttc_s": t_es, "angle_deg": ang}
                                if audit_events is not None else None,
                            )
                    if ego_speed > 2.0:
                        tc = _obb_ttc_raw(
                            0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
                            vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, VEH_HL, VEH_HW, VEH_R,
                            0.175, ttc_h,
                        )
                        if tc < t_hard and ego_speed > 2.8:
                            _block_with_audit(
                                vis_mask_row, acts.hard, num_actions, audit_events,
                                "vehicle_risk.in_junc_sweep_hard",
                                {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                                 "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                                 "ttc_s": tc, "t_hard_s": t_hard, "angle_deg": ang}
                                if audit_events is not None else None,
                            )
                        elif tc < t_mod and ego_speed > 2.2:
                            _block_with_audit(
                                vis_mask_row, acts.mod, num_actions, audit_events,
                                "vehicle_risk.in_junc_sweep_mod",
                                {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                                 "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                                 "ttc_s": tc, "t_mod_s": t_mod, "angle_deg": ang}
                                if audit_events is not None else None,
                            )
                    elif v_spd > 1.5 and v_long > 1.0:
                        t_es = _obb_ttc_raw(
                            0.0, 0.0, v_surge * au_x, v_surge * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
                            vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, VEH_HL, VEH_HW, VEH_R,
                            0.175, ttc_h,
                        )
                        if t_es < 1.8:
                            _block_with_audit(
                                vis_mask_row, acts.accel, num_actions, audit_events,
                                "vehicle_risk.in_junc_sweep_accel",
                                {"obj_type": "vehicle", "slot": f"veh_slot_{m}", "slot_idx": m,
                                 "long_m": v_long, "lat_m": v_lat, "dist_m": v_dist, "d_obb_m": d_obb,
                                 "ttc_s": t_es, "angle_deg": ang}
                                if audit_events is not None else None,
                            )

    # Smooth junction-entry speed cap when turning or actively contested
    apply_junction_entry_speed_cap(
        vis_mask_row,
        ctx,
        acts,
        flags,
        num_actions=num_actions,
        motor_vehicle_gating=motor_vehicle_gating,
        audit_events=audit_events,
    )


def apply_junction_entry_speed_cap(
    vis_mask_row: np.ndarray,
    ctx: EgoShieldContext,
    acts: ActionSets,
    flags: RiskFlags,
    *,
    num_actions: int,
    motor_vehicle_gating: bool,
    audit_events: list[dict[str, Any]] | None = None,
) -> None:
    """Apply smooth junction-entry speed cap when turning or encountering active junction foes."""
    if motor_vehicle_gating:
        if ctx.near_junc and (ctx.turn_l or ctx.turn_r or flags.has_junc_foe):
            v_base = 5.5 if (ctx.turn_l or ctx.turn_r or flags.has_tight_foe) else 7.0
            v_cap = (
                v_base
                if ctx.in_junc
                else math.sqrt(v_base * v_base + 2.0 * 1.8 * max(0.0, ctx.dist_junc - 2.0))
            )
            _jc_meta = (
                {"obj_type": "junction", "slot": "junction_entry_cap", "slot_idx": -1,
                 "dist_m": ctx.dist_junc, "ttc_s": None, "v_cap_mps": v_cap,
                 "v_base_mps": v_base, "ego_speed_mps": ctx.ego_speed,
                 "turn_l": ctx.turn_l, "turn_r": ctx.turn_r, "in_junc": ctx.in_junc,
                 "has_junc_foe": flags.has_junc_foe, "has_tight_foe": flags.has_tight_foe}
                if audit_events is not None else None
            )
            if ctx.ego_speed > v_cap - 0.3:
                _block_with_audit(
                    vis_mask_row, acts.accel, num_actions, audit_events,
                    "vehicle_risk.junc_entry_speed_cap_accel", _jc_meta,
                )
            if ctx.ego_speed > v_cap + 1.2:
                _block_with_audit(
                    vis_mask_row, acts.mod, num_actions, audit_events,
                    "vehicle_risk.junc_entry_speed_cap_mod", _jc_meta,
                )
            if ctx.ego_speed > v_cap + 2.6:
                _block_with_audit(
                    vis_mask_row, acts.hard, num_actions, audit_events,
                    "vehicle_risk.junc_entry_speed_cap_hard", _jc_meta,
                )
    elif ctx.near_junc and flags.has_cyc_junc_foe:
        v_base = 5.5 if (ctx.turn_l or ctx.turn_r or flags.has_cyc_tight_foe) else 7.0
        v_cap = (
            v_base
            if ctx.in_junc
            else math.sqrt(v_base * v_base + 2.0 * 1.8 * max(0.0, ctx.dist_junc - 2.0))
        )
        _jc_meta = (
            {"obj_type": "junction", "slot": "junction_entry_cap", "slot_idx": -1,
             "dist_m": ctx.dist_junc, "ttc_s": None, "v_cap_mps": v_cap,
             "v_base_mps": v_base, "ego_speed_mps": ctx.ego_speed,
             "turn_l": ctx.turn_l, "turn_r": ctx.turn_r, "in_junc": ctx.in_junc,
             "has_cyc_junc_foe": flags.has_cyc_junc_foe,
             "has_cyc_tight_foe": flags.has_cyc_tight_foe}
            if audit_events is not None else None
        )
        if ctx.ego_speed > v_cap - 0.3:
            _block_with_audit(
                vis_mask_row, acts.accel, num_actions, audit_events,
                "vehicle_risk.junc_entry_speed_cap_accel", _jc_meta,
            )
        if ctx.ego_speed > v_cap + 1.2:
            _block_with_audit(
                vis_mask_row, acts.gentle_mod, num_actions, audit_events,
                "vehicle_risk.junc_entry_speed_cap_gentle_mod", _jc_meta,
            )
        if ctx.ego_speed > v_cap + 2.6:
            _block_with_audit(
                vis_mask_row, acts.hard, num_actions, audit_events,
                "vehicle_risk.junc_entry_speed_cap_hard", _jc_meta,
            )
