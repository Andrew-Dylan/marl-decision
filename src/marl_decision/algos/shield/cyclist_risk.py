"""Layer 1a: Visible cyclist kinematic, CPA, pre-stop-line, right/left-hook, and junction sweeps."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from marl_decision.algos.shield.types import (
    ACT_LANE_LEFT,
    ACT_LANE_RIGHT,
    ACT_STRONG_ACCEL,
    CYC_HL,
    CYC_HW,
    CYC_R,
    EGO_HL,
    EGO_HW,
    EGO_R,
    SHIELD_ANG_SC,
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


def evaluate_visible_cyclist_risk(
    row: list[float],
    vis_mask_row: np.ndarray,
    ctx: EgoShieldContext,
    acts: ActionSets,
    flags: RiskFlags,
    *,
    cyc_start: int,
    max_cyclists: int,
    slot_dim: int,
    obs_dim: int,
    perception_range: float,
    num_actions: int,
    early_smooth_yield: bool,
    audit_events: list[dict[str, Any]] | None = None,
) -> None:
    """Apply all Layer 1a visible-cyclist safety restrictions to ``vis_mask_row`` in place."""
    ego_speed = ctx.ego_speed
    dist_junc = ctx.dist_junc
    in_junc = ctx.in_junc
    near_junc = ctx.near_junc
    turn_l = ctx.turn_l
    turn_r = ctx.turn_r
    tls_green = ctx.tls_green
    v_surge = ctx.v_surge
    v_strong = ctx.v_strong
    t_warn = ctx.t_warn
    t_mod = ctx.t_mod
    t_hard = ctx.t_hard
    ttc_h = ctx.ttc_horizon

    for k in range(max_cyclists):
        base = cyc_start + k * slot_dim
        if base + 6 > obs_dim:
            break
        if float(row[base]) <= 0.05:
            continue

        c_long = float(row[base + 1]) * perception_range
        c_lat = float(row[base + 2]) * perception_range
        c_dvlong = float(row[base + 3]) * 15.0
        c_dvlat = float(row[base + 4]) * 15.0
        ttc_cyc = float(row[base + 5]) * ttc_h
        if slot_dim >= 9 and base + 8 <= obs_dim:
            cos_dt = float(row[base + 6])
            sin_dt = float(row[base + 7])
        else:
            cos_dt, sin_dt = 0.0, 0.0
        if (abs(cos_dt) + abs(sin_dt)) > 1e-4:
            norm_c = math.hypot(cos_dt, sin_dt)
            cu_x = -sin_dt / norm_c
            cu_y = cos_dt / norm_c
        else:
            cu_x, cu_y = 0.0, 1.0

        vx_c = -c_dvlat
        vy_c = ego_speed + c_dvlong
        c_dist = math.hypot(c_long, c_lat)
        c_spd = math.hypot(vx_c, vy_c)
        cx_rel = -c_lat
        cy_rel = c_long

        d_obb = _obb_distance_raw(
            0.0, 0.0, 0.0, 1.0, EGO_HL, EGO_HW,
            cx_rel, cy_rel, cu_x, cu_y, CYC_HL, CYC_HW,
        )
        ttc_s = _obb_ttc_raw(
            0.0, 0.0, 0.0, v_surge, 0.0, 1.0, EGO_HL, EGO_HW, EGO_R,
            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, CYC_HL, CYC_HW, CYC_R,
            0.225, ttc_h,
        )
        ttc_sa = _obb_ttc_raw(
            0.0, 0.0, 0.0, v_strong, 0.0, 1.0, EGO_HL, EGO_HW, EGO_R,
            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, CYC_HL, CYC_HW, CYC_R,
            0.225, ttc_h,
        )
        ttc_c = _obb_ttc_raw(
            0.0, 0.0, 0.0, ego_speed, 0.0, 1.0, EGO_HL, EGO_HW, EGO_R,
            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, CYC_HL, CYC_HW, CYC_R,
            0.225, ttc_h,
        )
        if c_long > -0.8:
            ttc_c = min(ttc_cyc, ttc_c)

        cyc_lat_receding = (abs(c_lat) > 3.5) and ((c_lat * c_dvlat) > 0.25)
        ego_turning_toward_cyc = (in_junc or dist_junc <= 18.0) and (
            (turn_r and c_lat <= 0.5) or (turn_l and c_lat >= -0.5)
        )
        cyc_conflict_relevant = (
            (not cyc_lat_receding)
            or ego_turning_toward_cyc
            or ttc_c < 4.0
            or ttc_s < 3.5
        )
        if -1.0 < c_long <= 12.0 and abs(c_lat) <= 3.0:
            flags.has_close_ahead_cyc = True

        cyc_stopped_side_clear = bool(
            c_spd < 0.25
            and d_obb >= 0.85
            and abs(c_lat) >= 1.6
            and ttc_s >= 3.5
            and ttc_c >= 3.5
        ) or bool(
            early_smooth_yield
            and in_junc
            and ego_speed < 0.15
            and c_spd < 0.15
            and d_obb >= 1.1
        )
        cyc_stopped_far_side = bool(
            c_spd < 0.30
            and d_obb >= 1.5
            and abs(c_lat) >= 2.2
            and ttc_s >= 3.5
            and ttc_c >= 3.5
        )
        cyc_stopped_side_yielding = bool(
            (in_junc or dist_junc <= 4.0) and ego_speed < 3.5 and cyc_stopped_side_clear
        )
        cyc_heading_parallel = (
            (abs(cos_dt) + abs(sin_dt) > 1e-4)
            and (abs(cos_dt) > 0.85)
            and (abs(sin_dt) < 0.45)
        )
        cyc_parallel_lane_clear = bool(
            cyc_heading_parallel
            and abs(c_lat) >= 2.35
            and (
                (
                    abs(c_dvlat) <= 0.65
                    and ttc_c >= 3.5
                    and ttc_s >= 3.2
                    and d_obb >= 0.90
                )
                or (
                    early_smooth_yield
                    and (not in_junc)
                    and dist_junc > 12.0
                    and abs(cos_dt) > 0.92
                    and abs(c_lat) >= 2.45
                    and abs(c_dvlat) <= 1.5
                    and d_obb >= 1.0
                )
            )
        )
        cyc_parallel_adjacent = bool(cyc_parallel_lane_clear and not ego_turning_toward_cyc)

        # Zone 30 narrow one-way contraflow cyclist
        cyc_narrow_contraflow = bool(
            (abs(cos_dt) + abs(sin_dt) > 1e-4)
            and (cos_dt < -0.85)
            and (abs(sin_dt) < 0.25)
            and (abs(c_dvlat) <= 0.45)
            and (vy_c < -0.5)
            and (1.35 <= abs(c_lat) < 2.25)
            and (d_obb >= 0.20)
            and not ego_turning_toward_cyc
        )
        if cyc_narrow_contraflow and 0.0 < c_long <= 28.0:
            if ego_speed > 5.8 and c_long <= 15.0:
                _block_with_audit(
                    vis_mask_row, acts.hard, num_actions, audit_events,
                    "cyclist_risk.narrow_contraflow_hard",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_c, "obj_speed_mps": c_spd} if audit_events is not None else None,
                )
            elif ego_speed > 4.0:
                _block_with_audit(
                    vis_mask_row, acts.mod, num_actions, audit_events,
                    "cyclist_risk.narrow_contraflow_mod",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_c, "obj_speed_mps": c_spd} if audit_events is not None else None,
                )
            elif ego_speed > 3.5:
                _block_with_audit(
                    vis_mask_row, acts.accel, num_actions, audit_events,
                    "cyclist_risk.narrow_contraflow_accel",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_c, "obj_speed_mps": c_spd} if audit_events is not None else None,
                )

        if (
            near_junc
            and c_long > -0.8
            and c_dist <= 24.0
            and abs(c_lat) <= 14.0
            and cyc_conflict_relevant
            and not cyc_parallel_adjacent
            and not (cyc_stopped_far_side and ego_speed < 5.0)
        ):
            flags.has_junc_foe = True
            flags.has_cyc_junc_foe = True
            if c_dist <= 14.0:
                flags.has_tight_foe = True
                flags.has_cyc_tight_foe = True

        cyc_lat_closing = (c_lat * c_dvlat) < (-0.45 * abs(c_lat))
        in_front_cone = c_long > -0.8 and abs(c_lat) < (
            1.6 if (in_junc and c_spd < 0.25) else 2.4
        )
        standstill_blocked = (in_front_cone and d_obb < 2.8) or (
            c_long > -0.8
            and d_obb < 1.4
            and (not cyc_stopped_side_clear)
            and (not cyc_parallel_adjacent)
        )
        if (
            early_smooth_yield
            and (in_junc or (dist_junc <= 12.0 and tls_green))
            and ego_speed < 0.25
            and c_spd < 0.20
            and d_obb >= 0.30
            and _obb_ttc_raw(
                0.0, 0.0, 0.0, 2.5, 0.0, 1.0, EGO_HL, EGO_HW, EGO_R,
                cx_rel, cy_rel, 0.0, 0.0, cu_x, cu_y, CYC_HL, CYC_HW, CYC_R,
                0.12, 1.5,
            )
            >= 1.5
        ):
            standstill_blocked = False
            ttc_s = max(ttc_s, 3.5)
            ttc_c = max(ttc_c, 3.5)
            ttc_sa = max(ttc_sa, 3.8)

        # Forward longitudinal / OBB-TTC checks
        if c_long > -0.8 and not (early_smooth_yield and cyc_parallel_adjacent):
            if (
                standstill_blocked
                or ttc_c < max(t_warn, 3.3)
                or (ego_speed > 5.0 and ttc_c < 3.85 and c_dist <= 36.0 and cyc_conflict_relevant)
                or (c_dist < 26.0 and ttc_s < 3.0)
                or (
                    0.0 < c_long <= 10.0
                    and abs(c_lat) <= 2.4
                    and c_spd > 1.5
                    and (c_dvlong <= 0.8 or (c_lat * c_dvlat) < -0.5)
                )
            ):
                if audit_events is not None:
                    reasons = []
                    if standstill_blocked:
                        reasons.append("standstill_blocked")
                    if ttc_c < max(t_warn, 3.3):
                        reasons.append(f"ttc_c<{max(t_warn, 3.3):.3f}")
                    if ego_speed > 5.0 and ttc_c < 3.85 and c_dist <= 36.0 and cyc_conflict_relevant:
                        reasons.append("ego>5_ttc_c<3.85")
                    if c_dist < 26.0 and ttc_s < 3.0:
                        reasons.append("ttc_s<3.0")
                    if (
                        0.0 < c_long <= 10.0
                        and abs(c_lat) <= 2.4
                        and c_spd > 1.5
                        and (c_dvlong <= 0.8 or (c_lat * c_dvlat) < -0.5)
                    ):
                        reasons.append("close_moving_front")
                    _meta = {
                        "obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                        "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                        "ttc_s": ttc_c, "ttc_surge_s": ttc_s, "obj_speed_mps": c_spd,
                        "ego_speed_mps": ego_speed, "dist_junc_m": dist_junc, "in_junc": in_junc,
                        "reasons": tuple(reasons),
                    }
                else:
                    _meta = None
                _block_with_audit(
                    vis_mask_row, acts.accel, num_actions, audit_events,
                    "cyclist_risk.forward_longitudinal_accel", _meta,
                )
            elif c_dist < 32.0 and ttc_sa < 3.5:
                _block_with_audit(
                    vis_mask_row, (ACT_STRONG_ACCEL,), num_actions, audit_events,
                    "cyclist_risk.forward_longitudinal_strong_accel",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_c, "ttc_strong_s": ttc_sa, "obj_speed_mps": c_spd}
                    if audit_events is not None else None,
                )
            if ego_speed > 0.02 and (
                standstill_blocked
                or ttc_c < t_mod
                or (
                    ego_speed > 2.5
                    and ttc_c < 3.25
                    and (in_junc or c_long <= (dist_junc + 6.0) or c_dist <= 18.0)
                )
            ):
                if audit_events is not None:
                    reasons = []
                    if standstill_blocked:
                        reasons.append("standstill_blocked")
                    if ttc_c < t_mod:
                        reasons.append(f"ttc_c<t_mod({t_mod:.3f})")
                    if (
                        ego_speed > 2.5
                        and ttc_c < 3.25
                        and (in_junc or c_long <= (dist_junc + 6.0) or c_dist <= 18.0)
                    ):
                        reasons.append("near_junc_ttc_c<3.25")
                    _meta = {
                        "obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                        "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                        "ttc_s": ttc_c, "t_mod_s": t_mod, "obj_speed_mps": c_spd,
                        "ego_speed_mps": ego_speed, "dist_junc_m": dist_junc, "in_junc": in_junc,
                        "reasons": tuple(reasons),
                    }
                else:
                    _meta = None
                _block_with_audit(
                    vis_mask_row, acts.mod, num_actions, audit_events,
                    "cyclist_risk.forward_longitudinal_mod", _meta,
                )
            elif (
                early_smooth_yield
                and ego_speed > 3.0
                and cyc_conflict_relevant
                and (not cyc_parallel_adjacent)
                and (not cyc_stopped_side_clear)
                and not (c_spd < 1.5 and c_dist > 8.0)
                and (
                    (ego_turning_toward_cyc and c_dist <= 18.0 and c_spd > 0.5)
                    or (c_dist <= 22.0 and (ttc_c < 3.8 or ttc_s < 3.4))
                )
            ):
                _block_with_audit(
                    vis_mask_row, acts.gentle_mod, num_actions, audit_events,
                    "cyclist_risk.forward_early_smooth_gentle_mod",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_c, "ttc_surge_s": ttc_s, "obj_speed_mps": c_spd,
                     "ego_speed_mps": ego_speed} if audit_events is not None else None,
                )
            if ego_speed > 0.35 and (
                (
                    d_obb < 1.8
                    and (not cyc_stopped_side_clear)
                    and (not cyc_parallel_adjacent)
                    and (not (cyc_parallel_lane_clear and not in_junc and dist_junc > 3.0))
                    and (not (cyc_narrow_contraflow and ego_speed <= 5.8))
                )
                or (ttc_c < t_hard and not (cyc_narrow_contraflow and ego_speed <= 5.8))
            ):
                if audit_events is not None:
                    reasons = []
                    if (
                        d_obb < 1.8
                        and (not cyc_stopped_side_clear)
                        and (not cyc_parallel_adjacent)
                        and (not (cyc_parallel_lane_clear and not in_junc and dist_junc > 3.0))
                        and (not (cyc_narrow_contraflow and ego_speed <= 5.8))
                    ):
                        reasons.append("d_obb<1.8")
                    if ttc_c < t_hard and not (cyc_narrow_contraflow and ego_speed <= 5.8):
                        reasons.append(f"ttc_c<t_hard({t_hard:.3f})")
                    _meta = {
                        "obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                        "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                        "ttc_s": ttc_c, "t_hard_s": t_hard, "ttc_cyc_obs_s": ttc_cyc,
                        "obj_speed_mps": c_spd, "ego_speed_mps": ego_speed,
                        "dist_junc_m": dist_junc, "in_junc": in_junc,
                        "reasons": tuple(reasons),
                    }
                else:
                    _meta = None
                _block_with_audit(
                    vis_mask_row, acts.hard, num_actions, audit_events,
                    "cyclist_risk.forward_longitudinal_hard", _meta,
                )

        # 2D Closest-Point-of-Approach (CPA) proactive moderation
        if (
            ego_speed > 5.5
            and c_long > 2.0
            and c_dist <= 38.0
            and 1.2 <= abs(c_lat) <= 24.0
            and (c_lat * c_dvlat) < -0.5
            and not (
                early_smooth_yield
                and (
                    cyc_parallel_adjacent
                    or (cyc_heading_parallel and abs(c_lat) >= 2.35 and not ego_turning_toward_cyc)
                )
            )
        ):
            rvx = vx_c
            rvy = vy_c - ego_speed
            rv2 = rvx * rvx + rvy * rvy
            if rv2 > 1.0:
                t_cpa = -(cx_rel * rvx + cy_rel * rvy) / rv2
                if 0.3 <= t_cpa <= 3.8:
                    d_cpa = math.hypot(cx_rel + rvx * t_cpa, cy_rel + rvy * t_cpa)
                    cpa_lat_lim = 3.2 if early_smooth_yield else 5.5
                    if d_cpa <= cpa_lat_lim:
                        v_cpa = math.sqrt(5.5 * 5.5 + 2.0 * 1.8 * max(0.0, c_long - 8.0))
                        if ego_speed > v_cpa + 2.5:
                            _block_with_audit(
                                vis_mask_row, acts.hard, num_actions, audit_events,
                                "cyclist_risk.cpa_hard",
                                {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                                 "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                                 "ttc_s": ttc_c, "t_cpa_s": t_cpa, "d_cpa_m": d_cpa, "v_cpa_mps": v_cpa,
                                 "ego_speed_mps": ego_speed} if audit_events is not None else None,
                            )
                        elif ego_speed > v_cpa + 0.8:
                            _block_with_audit(
                                vis_mask_row, acts.gentle_mod, num_actions, audit_events,
                                "cyclist_risk.cpa_gentle_mod",
                                {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                                 "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                                 "ttc_s": ttc_c, "t_cpa_s": t_cpa, "d_cpa_m": d_cpa, "v_cpa_mps": v_cpa,
                                 "ego_speed_mps": ego_speed} if audit_events is not None else None,
                            )
                        elif ego_speed > v_cpa - 0.2:
                            _block_with_audit(
                                vis_mask_row, acts.accel, num_actions, audit_events,
                                "cyclist_risk.cpa_accel",
                                {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                                 "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                                 "ttc_s": ttc_c, "t_cpa_s": t_cpa, "d_cpa_m": d_cpa, "v_cpa_mps": v_cpa,
                                 "ego_speed_mps": ego_speed} if audit_events is not None else None,
                            )

        # Pre-stop-line yielding envelope
        if (
            not in_junc
            and 0.0 <= dist_junc <= 38.0
            and c_long > -0.8
            and c_dist <= 40.0
            and abs(c_lat) <= 12.0
            and c_long <= (dist_junc + 6.0)
            and not (cyc_stopped_far_side and ego_speed < 5.0)
            and not cyc_parallel_adjacent
            and not cyc_narrow_contraflow
            and (
                ttc_c < 3.6
                or ttc_s < 3.2
                or (
                    dist_junc <= 20.0
                    and c_dist <= 24.0
                    and c_spd > 0.5
                    and abs(c_lat) <= 8.0
                    and (
                        abs(c_lat) <= 2.35
                        or cyc_lat_closing
                        or (not cyc_heading_parallel and not cyc_lat_receding)
                        or (
                            ego_turning_toward_cyc
                            and abs(c_lat) <= 6.5
                            and not cyc_lat_receding
                            and (vy_c > 0.5 or c_long > 0.0)
                        )
                    )
                )
            )
        ):
            _apply_stop_line_ramp(
                vis_mask_row, ego_speed, dist_junc, acts, num_actions,
                audit_events=audit_events,
                rule_prefix="cyclist_risk.stop_line_ramp",
                meta={"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                      "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                      "ttc_s": ttc_c, "ttc_surge_s": ttc_s, "dist_junc_m": dist_junc,
                      "ego_speed_mps": ego_speed, "obj_speed_mps": c_spd}
                if audit_events is not None else None,
            )

        # Right-hook & left-hook turning envelopes
        cyc_side_stationary_clear = bool(cyc_stopped_side_yielding or cyc_stopped_far_side)
        _evaluate_right_hook(
            vis_mask_row,
            ctx,
            acts,
            num_actions=num_actions,
            early_smooth_yield=early_smooth_yield,
            c_long=c_long,
            c_lat=c_lat,
            c_dvlat=c_dvlat,
            c_spd=c_spd,
            cx_rel=cx_rel,
            cy_rel=cy_rel,
            vx_c=vx_c,
            vy_c=vy_c,
            cu_x=cu_x,
            cu_y=cu_y,
            cyc_side_stationary_clear=cyc_side_stationary_clear,
            audit_events=audit_events,
            slot_idx=k,
            c_dist=c_dist,
            d_obb=d_obb,
        )
        _evaluate_left_hook(
            vis_mask_row,
            ctx,
            acts,
            num_actions=num_actions,
            c_long=c_long,
            c_lat=c_lat,
            c_spd=c_spd,
            cx_rel=cx_rel,
            cy_rel=cy_rel,
            vx_c=vx_c,
            vy_c=vy_c,
            cu_x=cu_x,
            cu_y=cu_y,
            cyc_side_stationary_clear=cyc_side_stationary_clear,
            audit_events=audit_events,
            slot_idx=k,
            c_dist=c_dist,
            d_obb=d_obb,
        )

        # Side lane-change guard against nearby cyclists
        if -6.0 <= c_long <= 10.0:
            if 1.0 <= c_lat <= 4.5:
                _block_with_audit(
                    vis_mask_row, (ACT_LANE_LEFT,), num_actions, audit_events,
                    "cyclist_risk.side_lane_left",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_c} if audit_events is not None else None,
                )
            if -4.5 <= c_lat <= -1.0:
                _block_with_audit(
                    vis_mask_row, (ACT_LANE_RIGHT,), num_actions, audit_events,
                    "cyclist_risk.side_lane_right",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": ttc_c} if audit_events is not None else None,
                )

        # In-junction multi-angle cyclist conflict sweeps
        if (
            in_junc
            and c_long > -0.5
            and c_dist <= 15.0
            and (ego_speed > 2.5 or c_spd > 0.8)
            and ego_speed > 1.5
            and not (c_spd < 0.25 and (not turn_l) and (not turn_r) and ttc_c >= 3.5 and d_obb >= 0.85)
        ):
            for ang in (-22.0, 22.0):
                au_x, au_y = SHIELD_ANG_SC[ang]
                tc = _obb_ttc_raw(
                    0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
                    cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, CYC_HL, CYC_HW, CYC_R,
                    0.225, ttc_h,
                )
                if tc < t_hard:
                    _block_with_audit(
                        vis_mask_row, acts.hard, num_actions, audit_events,
                        "cyclist_risk.in_junc_sweep_hard",
                        {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                         "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                         "ttc_s": tc, "t_hard_s": t_hard, "angle_deg": ang,
                         "ego_speed_mps": ego_speed, "obj_speed_mps": c_spd}
                        if audit_events is not None else None,
                    )
                elif tc < t_mod:
                    _block_with_audit(
                        vis_mask_row, acts.mod, num_actions, audit_events,
                        "cyclist_risk.in_junc_sweep_mod",
                        {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                         "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                         "ttc_s": tc, "t_mod_s": t_mod, "angle_deg": ang,
                         "ego_speed_mps": ego_speed, "obj_speed_mps": c_spd}
                        if audit_events is not None else None,
                    )
            if early_smooth_yield and c_spd > 0.8 and ego_speed > 2.2:
                for ang in (-48.0, -28.0, 28.0, 48.0):
                    au_x, au_y = SHIELD_ANG_SC[ang]
                    tc_w = _obb_ttc_raw(
                        0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
                        cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, CYC_HL, CYC_HW, CYC_R,
                        0.25, ttc_h,
                    )
                    if tc_w < 1.35 and ego_speed > 3.2:
                        _block_with_audit(
                            vis_mask_row, acts.hard, num_actions, audit_events,
                            "cyclist_risk.in_junc_wide_sweep_hard",
                            {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                             "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                             "ttc_s": tc_w, "angle_deg": ang,
                             "ego_speed_mps": ego_speed, "obj_speed_mps": c_spd}
                            if audit_events is not None else None,
                        )
                    elif tc_w < 2.6:
                        _block_with_audit(
                            vis_mask_row, acts.mod, num_actions, audit_events,
                            "cyclist_risk.in_junc_wide_sweep_mod",
                            {"obj_type": "cyclist", "slot": f"cyc_slot_{k}", "slot_idx": k,
                             "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                             "ttc_s": tc_w, "angle_deg": ang,
                             "ego_speed_mps": ego_speed, "obj_speed_mps": c_spd}
                            if audit_events is not None else None,
                        )


def _apply_stop_line_ramp(
    vis_mask_row: np.ndarray,
    ego_speed: float,
    dist_junc: float,
    acts: ActionSets,
    num_actions: int,
    *,
    audit_events: list[dict[str, Any]] | None = None,
    rule_prefix: str = "cyclist_risk.stop_line_ramp",
    meta: dict[str, Any] | None = None,
) -> None:
    d_stop = max(0.0, dist_junc - 1.5)
    v_hard = math.sqrt(2.0 * 2.2 * d_stop)
    v_gentle = math.sqrt(2.0 * 0.8 * d_stop)
    if ego_speed > v_hard + 1.5:
        _block_with_audit(
            vis_mask_row, acts.hard, num_actions, audit_events,
            f"{rule_prefix}_hard",
            {**(meta or {}), "v_hard_mps": v_hard, "v_gentle_mps": v_gentle, "d_stop_m": d_stop}
            if audit_events is not None else None,
        )
    elif ego_speed > v_gentle + 0.2:
        _block_with_audit(
            vis_mask_row, acts.mod, num_actions, audit_events,
            f"{rule_prefix}_mod",
            {**(meta or {}), "v_hard_mps": v_hard, "v_gentle_mps": v_gentle, "d_stop_m": d_stop}
            if audit_events is not None else None,
        )
    elif ego_speed >= max(0.0, v_gentle - 0.4):
        _block_with_audit(
            vis_mask_row, acts.accel, num_actions, audit_events,
            f"{rule_prefix}_accel",
            {**(meta or {}), "v_hard_mps": v_hard, "v_gentle_mps": v_gentle, "d_stop_m": d_stop}
            if audit_events is not None else None,
        )


def _evaluate_right_hook(
    vis_mask_row: np.ndarray,
    ctx: EgoShieldContext,
    acts: ActionSets,
    *,
    num_actions: int,
    early_smooth_yield: bool,
    c_long: float,
    c_lat: float,
    c_dvlat: float,
    c_spd: float,
    cx_rel: float,
    cy_rel: float,
    vx_c: float,
    vy_c: float,
    cu_x: float,
    cu_y: float,
    cyc_side_stationary_clear: bool,
    audit_events: list[dict[str, Any]] | None = None,
    slot_idx: int = -1,
    c_dist: float = 0.0,
    d_obb: float = 0.0,
) -> None:
    ego_speed = ctx.ego_speed
    dist_junc = ctx.dist_junc
    in_junc = ctx.in_junc
    v_surge = ctx.v_surge
    t_mod = ctx.t_mod
    t_hard = ctx.t_hard
    ttc_h = ctx.ttc_horizon

    rh_rear_ok = (
        c_long >= -0.5
        or (
            -5.5 <= c_long < -0.5
            and -6.0 <= c_lat <= -0.8
            and vy_c > max(min(ego_speed, 4.5) - 0.5, 2.2)
            and (not in_junc or c_long >= -2.5)
        )
        or (
            early_smooth_yield
            and in_junc
            and -7.5 <= c_long < -0.5
            and -7.0 <= c_lat <= -0.8
            and c_spd > 2.2
        )
        or (
            not in_junc
            and -7.5 <= c_long < -5.5
            and -5.5 <= c_lat <= -0.8
            and vy_c >= 5.5
        )
    )
    rh_oncoming = vy_c < -1.0
    rh_max_long = 36.0 if rh_oncoming else 14.0
    rh_slower_trailing = (
        (not in_junc)
        and (dist_junc > 3.0)
        and (c_long <= 0.5)
        and (0.0 <= vy_c < max(ego_speed - 1.0, 2.8))
    )
    if not (
        ctx.turn_r
        and (in_junc or (0.0 <= dist_junc <= (22.0 if rh_oncoming else 18.0)))
        and (-7.5 <= c_long <= rh_max_long)
        and (-8.5 <= c_lat <= -0.8)
        and not (0.0 <= vy_c < 0.3 and c_long < 1.0)
        and not (c_dvlat < -0.4 and c_lat < -2.5)
        and not rh_slower_trailing
        and rh_rear_ok
        and (c_spd > 0.35 or c_long > -1.5)
    ):
        return

    min_tc_rh = ttc_h
    min_ts_rh = ttc_h
    rh_angles = (28.0, 48.0, 68.0) if (early_smooth_yield and in_junc) else (28.0, 48.0)
    for ang in rh_angles:
        au_x, au_y = SHIELD_ANG_SC[ang]
        tc_rh = _obb_ttc_raw(
            0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, CYC_HL, CYC_HW, CYC_R,
            0.25, ttc_h,
        )
        ts_rh = _obb_ttc_raw(
            0.0, 0.0, v_surge * au_x, v_surge * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, CYC_HL, CYC_HW, CYC_R,
            0.25, ttc_h,
        )
        if tc_rh < min_tc_rh:
            min_tc_rh = tc_rh
        if ts_rh < min_ts_rh:
            min_ts_rh = ts_rh
        if ts_rh < 2.8 or tc_rh < 3.0:
            if cyc_side_stationary_clear:
                _block_with_audit(
                    vis_mask_row, (ACT_STRONG_ACCEL,), num_actions, audit_events,
                    "cyclist_risk.right_hook_strong_accel",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": tc_rh, "ttc_surge_s": ts_rh, "angle_deg": ang}
                    if audit_events is not None else None,
                )
            elif in_junc or dist_junc <= 3.0:
                _block_with_audit(
                    vis_mask_row, acts.accel, num_actions, audit_events,
                    "cyclist_risk.right_hook_accel",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": tc_rh, "ttc_surge_s": ts_rh, "angle_deg": ang}
                    if audit_events is not None else None,
                )
        if (
            (in_junc or dist_junc <= 3.0)
            and (not cyc_side_stationary_clear)
            and ego_speed > 0.02
            and tc_rh < max(t_mod, 2.4)
        ):
            _block_with_audit(
                vis_mask_row, acts.mod, num_actions, audit_events,
                "cyclist_risk.right_hook_mod",
                {"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
                 "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                 "ttc_s": tc_rh, "t_mod_s": max(t_mod, 2.4), "angle_deg": ang}
                if audit_events is not None else None,
            )
        if (
            (in_junc or dist_junc <= 3.0)
            and (not cyc_side_stationary_clear)
            and ego_speed > 0.35
            and tc_rh < max(t_hard, 1.8)
        ):
            _block_with_audit(
                vis_mask_row, acts.hard, num_actions, audit_events,
                "cyclist_risk.right_hook_hard",
                {"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
                 "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                 "ttc_s": tc_rh, "t_hard_s": max(t_hard, 1.8), "angle_deg": ang}
                if audit_events is not None else None,
            )

    rh_rear_catchup = bool(
        (not in_junc)
        and (-7.5 <= c_long < -0.5)
        and (-5.5 <= c_lat <= -0.8)
        and (vy_c > ego_speed + 0.8)
        and ((-c_long) / max(vy_c - ego_speed, 0.5)) <= (dist_junc / max(ego_speed, 1.0) + 1.2)
    )
    if (
        (not in_junc)
        and (not cyc_side_stationary_clear)
        and dist_junc <= (20.0 if rh_oncoming else 16.0)
        and (
            min_ts_rh < 2.8
            or min_tc_rh < 3.0
            or rh_rear_catchup
            or (
                rh_oncoming
                and c_long > dist_junc
                and abs(c_lat) <= 5.5
                and ((c_long - dist_junc) / max(-vy_c, 1.0)) <= 4.2
            )
        )
    ):
        _apply_stop_line_ramp(
            vis_mask_row, ego_speed, dist_junc, acts, num_actions,
            audit_events=audit_events,
            rule_prefix="cyclist_risk.right_hook_stop_line_ramp",
            meta={"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
                  "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                  "ttc_s": min_tc_rh, "ttc_surge_s": min_ts_rh, "dist_junc_m": dist_junc,
                  "rh_rear_catchup": rh_rear_catchup, "rh_oncoming": rh_oncoming,
                  "ego_speed_mps": ego_speed, "obj_speed_mps": c_spd}
            if audit_events is not None else None,
        )

    if (
        in_junc
        and (not cyc_side_stationary_clear)
        and ((-7.5 if early_smooth_yield else -2.5) <= c_long <= 8.0)
        and ((-7.0 if early_smooth_yield else -6.0) <= c_lat <= -0.8)
        and (
            min_tc_rh < 3.0
            or min_ts_rh < 2.8
            or (c_long > -0.5 and abs(c_lat) < 3.6 and vy_c > 0.8)
            or (early_smooth_yield and c_long >= -7.0 and c_spd > 2.5 and ego_speed > 3.5)
        )
    ):
        _rh_meta = (
            {"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
             "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
             "ttc_s": min_tc_rh, "ttc_surge_s": min_ts_rh,
             "ego_speed_mps": ego_speed, "obj_speed_mps": c_spd}
            if audit_events is not None else None
        )
        if ego_speed > 2.2:
            _block_with_audit(
                vis_mask_row, acts.accel, num_actions, audit_events,
                "cyclist_risk.right_hook_in_junc_accel", _rh_meta,
            )
        if ego_speed > 3.2:
            _block_with_audit(
                vis_mask_row, acts.mod, num_actions, audit_events,
                "cyclist_risk.right_hook_in_junc_mod", _rh_meta,
            )
        if ego_speed > 4.6 and (c_long > -3.5 or min_tc_rh < 1.8):
            _block_with_audit(
                vis_mask_row, acts.hard, num_actions, audit_events,
                "cyclist_risk.right_hook_in_junc_hard", _rh_meta,
            )


def _evaluate_left_hook(
    vis_mask_row: np.ndarray,
    ctx: EgoShieldContext,
    acts: ActionSets,
    *,
    num_actions: int,
    c_long: float,
    c_lat: float,
    c_spd: float,
    cx_rel: float,
    cy_rel: float,
    vx_c: float,
    vy_c: float,
    cu_x: float,
    cu_y: float,
    cyc_side_stationary_clear: bool,
    audit_events: list[dict[str, Any]] | None = None,
    slot_idx: int = -1,
    c_dist: float = 0.0,
    d_obb: float = 0.0,
) -> None:
    ego_speed = ctx.ego_speed
    dist_junc = ctx.dist_junc
    in_junc = ctx.in_junc
    v_surge = ctx.v_surge
    t_mod = ctx.t_mod
    t_hard = ctx.t_hard
    ttc_h = ctx.ttc_horizon

    lh_oncoming = vy_c < -1.0
    lh_max_long = 46.0 if lh_oncoming else 16.0
    lh_max_dist_j = 22.0 if lh_oncoming else 18.0
    if not (
        ctx.turn_l
        and (in_junc or (0.0 <= dist_junc <= lh_max_dist_j))
        and (-3.0 <= c_long <= lh_max_long)
        and (0.5 <= c_lat <= 9.0)
        and (c_spd > 0.5 or c_long > -1.0)
    ):
        return

    min_tc_lh = ttc_h
    min_ts_lh = ttc_h
    lh_angles = (-28.0, -48.0, -60.0) if lh_oncoming else (-28.0, -48.0)
    for ang in lh_angles:
        au_x, au_y = SHIELD_ANG_SC[ang]
        tc_lh = _obb_ttc_raw(
            0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, CYC_HL, CYC_HW, CYC_R,
            0.25, ttc_h,
        )
        ts_lh = _obb_ttc_raw(
            0.0, 0.0, v_surge * au_x, v_surge * au_y, au_x, au_y, EGO_HL, EGO_HW, EGO_R,
            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, CYC_HL, CYC_HW, CYC_R,
            0.25, ttc_h,
        )
        if tc_lh < min_tc_lh:
            min_tc_lh = tc_lh
        if ts_lh < min_ts_lh:
            min_ts_lh = ts_lh
        if ts_lh < 2.8 or tc_lh < 3.0:
            if cyc_side_stationary_clear:
                _block_with_audit(
                    vis_mask_row, (ACT_STRONG_ACCEL,), num_actions, audit_events,
                    "cyclist_risk.left_hook_strong_accel",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": tc_lh, "ttc_surge_s": ts_lh, "angle_deg": ang}
                    if audit_events is not None else None,
                )
            elif in_junc or dist_junc <= 3.0:
                _block_with_audit(
                    vis_mask_row, acts.accel, num_actions, audit_events,
                    "cyclist_risk.left_hook_accel",
                    {"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
                     "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                     "ttc_s": tc_lh, "ttc_surge_s": ts_lh, "angle_deg": ang}
                    if audit_events is not None else None,
                )
        if (
            (in_junc or dist_junc <= 3.0)
            and (not cyc_side_stationary_clear)
            and ego_speed > 0.02
            and tc_lh < t_mod
        ):
            _block_with_audit(
                vis_mask_row, acts.mod, num_actions, audit_events,
                "cyclist_risk.left_hook_mod",
                {"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
                 "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                 "ttc_s": tc_lh, "t_mod_s": t_mod, "angle_deg": ang}
                if audit_events is not None else None,
            )
        if (
            (in_junc or dist_junc <= 3.0)
            and (not cyc_side_stationary_clear)
            and ego_speed > 0.35
            and tc_lh < t_hard
        ):
            _block_with_audit(
                vis_mask_row, acts.hard, num_actions, audit_events,
                "cyclist_risk.left_hook_hard",
                {"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
                 "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                 "ttc_s": tc_lh, "t_hard_s": t_hard, "angle_deg": ang}
                if audit_events is not None else None,
            )

    lh_tc_thresh = 3.6 if lh_oncoming else 3.0
    lh_ts_thresh = 3.4 if lh_oncoming else 2.8
    if (
        (not in_junc)
        and (not cyc_side_stationary_clear)
        and dist_junc <= lh_max_dist_j
        and (
            min_ts_lh < lh_ts_thresh
            or min_tc_lh < lh_tc_thresh
            or (
                lh_oncoming
                and c_long > dist_junc
                and c_lat <= 5.0
                and ((c_long - dist_junc) / max(-vy_c, 1.0)) <= 4.0
            )
        )
    ):
        _apply_stop_line_ramp(
            vis_mask_row, ego_speed, dist_junc, acts, num_actions,
            audit_events=audit_events,
            rule_prefix="cyclist_risk.left_hook_stop_line_ramp",
            meta={"obj_type": "cyclist", "slot": f"cyc_slot_{slot_idx}", "slot_idx": slot_idx,
                  "long_m": c_long, "lat_m": c_lat, "dist_m": c_dist, "d_obb_m": d_obb,
                  "ttc_s": min_tc_lh, "ttc_surge_s": min_ts_lh, "dist_junc_m": dist_junc,
                  "lh_oncoming": lh_oncoming, "ego_speed_mps": ego_speed, "obj_speed_mps": c_spd}
            if audit_events is not None else None,
        )
