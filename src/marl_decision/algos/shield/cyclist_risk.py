"""Layer 1a: Visible cyclist kinematic, CPA, pre-stop-line, right/left-hook, and junction sweeps."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from marl_decision.algos.shield.types import (
    ACT_DECEL,
    ACT_KEEP,
    ACT_LANE_LEFT,
    ACT_LANE_RIGHT,
    ACT_MILD_DECEL,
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
from marl_decision.envs.risk_evidence import CyclistRiskEvidence, validate_slot_evidence

# Fix 3.1b: Red-light sustained-braking longitudinal risk coordination bounds.
_RED_BRAKE_MIN_DT_S: float = 0.05
_RED_BRAKE_MAX_DT_S: float = 0.35
_RED_BRAKE_HIST_TTL_S: float = 0.50
_RED_BRAKE_STOP_SPEED_MPS: float = 0.15
_RED_BRAKE_MAX_STOP_ACCEL_MPS2: float = 0.0
_RED_BRAKE_PREV_DECEL_MPS2: float = 0.50
_RED_BRAKE_CURR_DECEL_MPS2: float = 1.00
_RED_BRAKE_MIN_AVG_DECEL_MPS2: float = 0.80
_RED_BRAKE_MIN_DV_MPS: float = 0.05
_RED_BRAKE_CAP_MPS2: float = 3.50
_RED_BRAKE_CONS_DERATE: float = 0.85
_RED_BRAKE_TAU_S: float = 0.10
_RED_BRAKE_EPS_STOP_M: float = 0.30
_RED_BRAKE_EPS_ZONE_M: float = 0.30
_RED_BRAKE_SOFT_MIN_OBB_M: float = 2.20
_RED_BRAKE_CLEAR_MIN_OBB_M: float = 2.80
_RED_BRAKE_CLEAR_MIN_M_STOP_M: float = 0.20
_RED_BRAKE_CLEAR_MIN_M_ZONE_M: float = 0.25
_COORD_CLEAR_STATUSES: frozenset[str] = frozenset(
    ("disjoint", "inside_clear", "clear_first", "yield_gap", "following")
)


@dataclass(frozen=True, slots=True)
class CyclistBrakeHistoryEntry:
    """Mode-isolated per-(agent, cyclist) previous validated braking state."""

    snapshot_time: float
    speed_mps: float
    accel_mps2: float
    braking_streak: int


def _update_cyclist_brake_history(
    agent_hist: dict[str, CyclistBrakeHistoryEntry] | None,
    aligned_ev_by_slot: dict[int, CyclistRiskEvidence],
    expected_snapshot_time: float | None,
) -> dict[int, tuple[bool, int, float]]:
    """Verify multi-step sustained cyclist deceleration without future peeking.

    Returns ``slot_idx -> (sustained_braking, braking_streak, b_obs_mps2)``.
    Fails closed when history, clock, or consecutive ``dt`` is unavailable.
    """
    if (
        agent_hist is None
        or expected_snapshot_time is None
        or not math.isfinite(float(expected_snapshot_time))
    ):
        return {}
    snap_t = float(expected_snapshot_time)
    if any(entry.snapshot_time > snap_t + 1e-6 for entry in agent_hist.values()):
        agent_hist.clear()
    else:
        stale_cids = [
            cid for cid, entry in agent_hist.items()
            if (snap_t - entry.snapshot_time) > _RED_BRAKE_HIST_TTL_S
        ]
        for cid in stale_cids:
            agent_hist.pop(cid, None)

    prev_snapshot = dict(agent_hist)
    results: dict[int, tuple[bool, int, float]] = {}
    updates: dict[str, CyclistBrakeHistoryEntry | None] = {}

    for k, ev in aligned_ev_by_slot.items():
        cid = str(ev.cyclist_id)
        if (
            not ev.motion_valid
            or ev.speed_mps is None
            or ev.accel_mps2 is None
            or not math.isfinite(float(ev.speed_mps))
            or not math.isfinite(float(ev.accel_mps2))
            or float(ev.speed_mps) < 0.0
        ):
            updates[cid] = None
            results[k] = (False, 0, 0.0)
            continue

        v = float(ev.speed_mps)
        a = float(ev.accel_mps2)
        t = float(ev.snapshot_time)
        prev = prev_snapshot.get(cid)

        if prev is not None and abs(t - prev.snapshot_time) <= 1e-6:
            # Duplicate same-timestamp evaluation must never fabricate a second step.
            results[k] = (False, 0, 0.0)
            continue

        sustained = False
        streak = 0
        b_obs = 0.0

        if prev is not None and _RED_BRAKE_MIN_DT_S <= (t - prev.snapshot_time) <= _RED_BRAKE_MAX_DT_S:
            dt = t - prev.snapshot_time
            dv = v - prev.speed_mps
            avg_decel = -dv / dt
            if v <= _RED_BRAKE_STOP_SPEED_MPS:
                prev_braking_or_stopped = (
                    prev.braking_streak >= 1
                    or (
                        prev.speed_mps <= _RED_BRAKE_STOP_SPEED_MPS
                        and prev.accel_mps2 <= _RED_BRAKE_MAX_STOP_ACCEL_MPS2
                    )
                )
                if (
                    a <= _RED_BRAKE_MAX_STOP_ACCEL_MPS2
                    and v <= prev.speed_mps + 1e-6
                    and prev_braking_or_stopped
                ):
                    streak = max(2, prev.braking_streak + 1)
                    sustained = True
                    b_obs = max(1.0, min(_RED_BRAKE_CAP_MPS2, -a))
            else:
                if (
                    a <= -_RED_BRAKE_CURR_DECEL_MPS2
                    and prev.accel_mps2 <= -_RED_BRAKE_PREV_DECEL_MPS2
                    and dv <= -_RED_BRAKE_MIN_DV_MPS
                    and avg_decel >= _RED_BRAKE_MIN_AVG_DECEL_MPS2
                ):
                    streak = max(2, prev.braking_streak + 1)
                    sustained = True
                    b_obs = min(_RED_BRAKE_CAP_MPS2, -a, avg_decel)
                elif a <= -_RED_BRAKE_PREV_DECEL_MPS2 and dv <= 0.0:
                    streak = 1
        else:
            if (
                (v > _RED_BRAKE_STOP_SPEED_MPS and a <= -_RED_BRAKE_PREV_DECEL_MPS2)
                or (v <= _RED_BRAKE_STOP_SPEED_MPS and a <= _RED_BRAKE_MAX_STOP_ACCEL_MPS2)
            ):
                streak = 1

        updates[cid] = CyclistBrakeHistoryEntry(
            snapshot_time=t,
            speed_mps=v,
            accel_mps2=a,
            braking_streak=streak,
        )
        results[k] = (sustained, streak, b_obs)

    for cid, entry in updates.items():
        if entry is None:
            agent_hist.pop(cid, None)
        else:
            agent_hist[cid] = entry

    return results


def _candidate_unblocked_for_site(
    cand: Any,
    *,
    env_allowed: bool,
    site_id: str | None,
) -> tuple[bool, str | None]:
    """Check that an M2 candidate matches ``site_id`` and is unblocked by priority windows.

    Explicitly separates two distinct preview semantics:
    - ``"priority_windows_cleared"``: active priority conflict windows existed and M2
      verified finite clearance (``inside_clear`` with finite ``leave_s``, ``clear_first``,
      ``yield_gap``, or ``following`` with finite ``leave_s``).
    - ``"no_active_priority_window"``: M2 had no active priority conflict window on this
      site (``disjoint``, or ``following`` with empty ``active_windows``); note that an
      outside non-priority red-light cyclist is filtered from M2 windows, so safety against
      that cyclist rests conditionally on the dual stopping margins rather than an
      independent M2 clearance time proof.
    """
    if not env_allowed or cand is None:
        return False, None
    if site_id in (None, ""):
        return False, None
    z_id = getattr(cand, "zone_id", None)
    if z_id in (None, "") or str(z_id) != str(site_id):
        return False, None
    if bool(getattr(cand, "blocked", True)):
        return False, None
    status = getattr(cand, "status", None)
    if status not in _COORD_CLEAR_STATUSES:
        return False, None
    fm = getattr(cand, "following_margin_m", None)
    if fm is not None:
        if not math.isfinite(float(fm)) or float(fm) < 0.0:
            return False, None
    elif status == "following":
        return False, None
    leave_s = getattr(cand, "leave_s", None)
    has_finite_leave = leave_s is not None and math.isfinite(float(leave_s))
    if status == "disjoint":
        return True, "no_active_priority_window"
    if status == "inside_clear":
        return (True, "priority_windows_cleared") if has_finite_leave else (False, None)
    if status in ("clear_first", "yield_gap"):
        return True, "priority_windows_cleared"
    # status == "following" (safe following_margin_m >= 0 already verified above)
    active_wins = getattr(cand, "active_windows", ()) or ()
    if not active_wins:
        return True, "no_active_priority_window"
    if has_finite_leave:
        return True, "priority_windows_cleared"
    return False, None


def _assess_red_braking_coordination(
    ev: CyclistRiskEvidence | None,
    *,
    braking_info: tuple[bool, int, float] | None,
    m2_candidates: Sequence[Any] | None,
    env_mask_row: np.ndarray | None,
    num_actions: int,
    in_junc: bool,
    d_obb: float,
    ttc_c: float,
    c_long: float,
    c_lat: float,
    c_dist: float,
    c_spd: float,
    ego_speed: float,
    dist_junc: float,
    slot_idx: int,
    suppressed_rules: tuple[str, ...],
) -> tuple[str, dict[str, Any] | None]:
    """Per-cyclist Fix 3.1b risk coordination for red-light sustained-braking cyclists.

    Safety against the target outside non-priority red-light cyclist is conditional on
    sustained multi-step braking and positive dual stopping margins (``M_stop``, ``M_zone``);
    M2 preview additionally verifies exact ``site_id`` consistency, actuator feasibility,
    same-lane following margin, and absence of conflicting priority windows.

    Returns ``(tier, coord_meta)`` where ``tier`` is one of:
    - ``"hard"``: fail-closed, keep original ``forward_longitudinal_mod/hard``
    - ``"soft_decel"``: downgrade to ``acts.gentle_mod`` (``[3, 4, 8]`` / ``[3, 4]``)
    - ``"stable_clear"``: allow ``[0, 3, 4, 8]`` / ``[0, 3, 4]`` while keeping accel & lane-change blocked
    """
    if (
        ev is None
        or braking_info is None
        or m2_candidates is None
        or env_mask_row is None
        or len(m2_candidates) != num_actions
        or len(env_mask_row) != num_actions
    ):
        return "hard", None
    if d_obb < _RED_BRAKE_SOFT_MIN_OBB_M:
        return "hard", None
    if not (
        ev.evidence_valid
        and ev.site_valid
        and ev.site_id not in (None, "")
        and ev.topology_valid
        and ev.topology_unambiguous
        and (not ev.risk_ambiguous)
        and ev.conflict_relevant
        and (not ev.inside_zone)
        and ev.tls_valid
        and ev.tls_state == "r"
        and ev.priority_valid
        and (not ev.has_priority)
        and ev.motion_valid
    ):
        return "hard", None
    if (
        ev.dist_stopline_m is None
        or ev.dist_zone_entry_m is None
        or ev.speed_mps is None
        or ev.accel_mps2 is None
        or not math.isfinite(float(ev.dist_stopline_m))
        or not math.isfinite(float(ev.dist_zone_entry_m))
        or not math.isfinite(float(ev.speed_mps))
        or not math.isfinite(float(ev.accel_mps2))
    ):
        return "hard", None

    d_stop = float(ev.dist_stopline_m)
    d_zone = float(ev.dist_zone_entry_m)
    v_b = float(ev.speed_mps)
    a_b = float(ev.accel_mps2)
    if d_stop < _RED_BRAKE_EPS_STOP_M or d_zone < _RED_BRAKE_EPS_ZONE_M or v_b < 0.0:
        return "hard", None

    sustained, streak, b_obs = braking_info
    if (not sustained) or streak < 2 or b_obs <= 0.0:
        return "hard", None

    m_stop = d_stop - (v_b * v_b) / (2.0 * b_obs) - _RED_BRAKE_EPS_STOP_M
    b_cons = _RED_BRAKE_CONS_DERATE * b_obs
    m_zone = d_zone - v_b * _RED_BRAKE_TAU_S - (v_b * v_b) / (2.0 * b_cons) - _RED_BRAKE_EPS_ZONE_M
    if m_stop < 0.0 or m_zone < 0.0:
        return "hard", None

    soft_decel_acts = (ACT_DECEL, ACT_MILD_DECEL) if num_actions >= 9 else (ACT_DECEL,)
    legal_soft = [a for a in soft_decel_acts if a < num_actions and bool(env_mask_row[a])]
    if not legal_soft:
        return "hard", None
    soft_bases: list[str] = []
    for a in legal_soft:
        ok_a, basis_a = _candidate_unblocked_for_site(
            m2_candidates[a],
            env_allowed=True,
            site_id=ev.site_id,
        )
        if not ok_a or basis_a is None:
            return "hard", None
        soft_bases.append(basis_a)

    tier = "soft_decel"
    m2_preview_basis = (
        "no_active_priority_window"
        if "no_active_priority_window" in soft_bases
        else "priority_windows_cleared"
    )
    m2_keep_status: str | None = None
    m2_keep_leave_s: float | None = None
    if (
        in_junc
        and ev.ego_inside_zone
        and d_obb >= _RED_BRAKE_CLEAR_MIN_OBB_M
        and m_stop >= _RED_BRAKE_CLEAR_MIN_M_STOP_M
        and m_zone >= _RED_BRAKE_CLEAR_MIN_M_ZONE_M
        and ACT_KEEP < num_actions
    ):
        cand_keep = m2_candidates[ACT_KEEP]
        ok_k, basis_k = _candidate_unblocked_for_site(
            cand_keep,
            env_allowed=bool(env_mask_row[ACT_KEEP]),
            site_id=ev.site_id,
        )
        cmds_k = getattr(cand_keep, "commands", ()) if cand_keep is not None else ()
        keep_advancing = bool(cmds_k) and float(cmds_k[-1].speed) > 0.0
        if (
            ok_k
            and basis_k is not None
            and bool(getattr(cand_keep, "zone_inside", False))
            and keep_advancing
        ):
            tier = "stable_clear"
            m2_preview_basis = basis_k
            m2_keep_status = str(getattr(cand_keep, "status", ""))
            lv_k = getattr(cand_keep, "leave_s", None)
            m2_keep_leave_s = float(lv_k) if (lv_k is not None and math.isfinite(float(lv_k))) else None

    meta = {
        "obj_type": "cyclist",
        "slot": f"cyc_slot_{slot_idx}",
        "slot_idx": int(slot_idx),
        "cyclist_id": str(ev.cyclist_id),
        "site_id": str(ev.site_id),
        "tier": tier,
        "m2_preview_basis": m2_preview_basis,
        "m2_keep_status": m2_keep_status,
        "m2_keep_leave_s": m2_keep_leave_s,
        "target_cyclist_safety_basis": "dual_stopping_margin_red_braking",
        "suppressed_rules": suppressed_rules,
        "tls_state": str(ev.tls_state),
        "long_m": float(c_long),
        "lat_m": float(c_lat),
        "dist_m": float(c_dist),
        "d_obb_m": float(d_obb),
        "ttc_s": float(ttc_c),
        "obj_speed_mps": float(c_spd),
        "ev_speed_mps": v_b,
        "ev_accel_mps2": a_b,
        "b_obs_mps2": float(b_obs),
        "braking_streak": int(streak),
        "dist_stopline_m": d_stop,
        "dist_zone_entry_m": d_zone,
        "m_stop_m": float(m_stop),
        "m_zone_m": float(m_zone),
        "ego_speed_mps": float(ego_speed),
        "dist_junc_m": float(dist_junc),
        "in_junc": bool(in_junc),
        "ego_inside_zone": bool(ev.ego_inside_zone),
    }
    return tier, meta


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
    cyclist_evidence: Sequence[Any] | None = None,
    evidence_audit_out: list[dict[str, Any]] | None = None,
    expected_snapshot_time: float | None = None,
    require_evidence_audit: bool = False,
    require_snapshot_time: bool = False,
    evidence_batch_error: str | None = None,
    snapshot_time_batch_error: str | None = None,
    env_mask_row: np.ndarray | None = None,
    m2_candidates: Sequence[Any] | None = None,
    brake_history: dict[str, CyclistBrakeHistoryEntry] | None = None,
    coord_enabled: bool = False,
    coord_audit_out: list[dict[str, Any]] | None = None,
) -> None:
    """Apply all Layer 1a visible-cyclist safety restrictions to ``vis_mask_row`` in place."""
    aligned_ev_by_slot: dict[int, CyclistRiskEvidence] = {}
    need_evidence_pass = (
        (evidence_audit_out is not None or coord_enabled)
        and (
            require_evidence_audit
            or coord_enabled
            or cyclist_evidence is not None
            or evidence_batch_error is not None
            or snapshot_time_batch_error is not None
        )
    )
    if need_evidence_pass:
        if evidence_batch_error is not None:
            if evidence_audit_out is not None:
                for k in range(max_cyclists):
                    base = cyc_start + k * slot_dim
                    if base + 6 > obs_dim:
                        break
                    if float(row[base]) > 0.05:
                        evidence_audit_out.append({
                            "slot_idx": k,
                            "obs_present": True,
                            "aligned": False,
                            "reject_reason": evidence_batch_error,
                            "evidence": None,
                        })
                if not evidence_audit_out:
                    evidence_audit_out.append({
                        "slot_idx": -1,
                        "obs_present": False,
                        "aligned": False,
                        "reject_reason": evidence_batch_error,
                        "evidence": None,
                    })
        elif cyclist_evidence is None:
            # Whole-row cyclist_evidence missing under M2 shadow/enforce: audit every
            # populated observation slot as missing_evidence; ignore truly empty slots.
            if evidence_audit_out is not None:
                for k in range(max_cyclists):
                    base = cyc_start + k * slot_dim
                    if base + 6 > obs_dim:
                        break
                    if float(row[base]) > 0.05:
                        evidence_audit_out.append({
                            "slot_idx": k,
                            "obs_present": True,
                            "aligned": False,
                            "reject_reason": "missing_evidence",
                            "evidence": None,
                        })
        elif snapshot_time_batch_error is not None:
            if evidence_audit_out is not None:
                for k in range(max_cyclists):
                    base = cyc_start + k * slot_dim
                    if base + 6 > obs_dim:
                        break
                    obs_present = float(row[base]) > 0.05
                    ev_raw = cyclist_evidence[k] if k < len(cyclist_evidence) else None
                    if obs_present or ev_raw is not None:
                        evidence_audit_out.append({
                            "slot_idx": k,
                            "obs_present": obs_present,
                            "aligned": False,
                            "reject_reason": snapshot_time_batch_error,
                            "evidence": ev_raw.to_dict() if isinstance(ev_raw, CyclistRiskEvidence) else None,
                        })
                if not evidence_audit_out:
                    evidence_audit_out.append({
                        "slot_idx": -1,
                        "obs_present": False,
                        "aligned": False,
                        "reject_reason": snapshot_time_batch_error,
                        "evidence": None,
                    })
        else:
            ev_len_ok = isinstance(cyclist_evidence, (list, tuple)) and len(cyclist_evidence) == max_cyclists
            valid_times = (
                [
                    float(ev.snapshot_time)
                    for ev in cyclist_evidence
                    if isinstance(ev, CyclistRiskEvidence) and math.isfinite(float(ev.snapshot_time))
                ]
                if isinstance(cyclist_evidence, (list, tuple))
                else []
            )
            mixed_snap_time = bool(valid_times) and any(
                abs(t - valid_times[0]) > 1e-6 for t in valid_times[1:]
            )
            for k in range(max_cyclists):
                base = cyc_start + k * slot_dim
                if base + 6 > obs_dim:
                    break
                obs_present = float(row[base]) > 0.05
                ev_raw = (
                    cyclist_evidence[k]
                    if (isinstance(cyclist_evidence, (list, tuple)) and k < len(cyclist_evidence))
                    else None
                )
                if not ev_len_ok:
                    if evidence_audit_out is not None and (obs_present or ev_raw is not None):
                        evidence_audit_out.append({
                            "slot_idx": k,
                            "obs_present": obs_present,
                            "aligned": False,
                            "reject_reason": "slot_count_mismatch",
                            "evidence": ev_raw.to_dict() if isinstance(ev_raw, CyclistRiskEvidence) else None,
                        })
                    continue
                if not obs_present and ev_raw is None:
                    continue
                c_long_chk = float(row[base + 1]) * perception_range if obs_present else 0.0
                c_lat_chk = float(row[base + 2]) * perception_range if obs_present else 0.0
                ok, reason = validate_slot_evidence(
                    ev_raw,
                    slot_idx=k,
                    obs_present=obs_present,
                    obs_long_m=c_long_chk,
                    obs_lat_m=c_lat_chk,
                    expected_snapshot_time=expected_snapshot_time,
                    require_snapshot_time=require_snapshot_time or coord_enabled,
                )
                if ok and mixed_snap_time:
                    ok = False
                    reason = "mixed_snapshot_time"
                if ok and obs_present and isinstance(ev_raw, CyclistRiskEvidence):
                    aligned_ev_by_slot[k] = ev_raw
                if evidence_audit_out is not None:
                    evidence_audit_out.append({
                        "slot_idx": k,
                        "obs_present": obs_present,
                        "aligned": ok,
                        "reject_reason": reason,
                        "evidence": ev_raw.to_dict() if isinstance(ev_raw, CyclistRiskEvidence) else None,
                    })
            if (
                evidence_audit_out is not None
                and not ev_len_ok
                and not evidence_audit_out
                and (
                    not isinstance(cyclist_evidence, (list, tuple))
                    or any(x is not None for x in cyclist_evidence)
                )
            ):
                evidence_audit_out.append({
                    "slot_idx": -1,
                    "obs_present": False,
                    "aligned": False,
                    "reject_reason": "slot_count_mismatch",
                    "evidence": None,
                })

    braking_by_slot = (
        _update_cyclist_brake_history(
            brake_history,
            aligned_ev_by_slot,
            expected_snapshot_time,
        )
        if coord_enabled
        else {}
    )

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
            mod_triggered = bool(
                ego_speed > 0.02
                and (
                    standstill_blocked
                    or ttc_c < t_mod
                    or (
                        ego_speed > 2.5
                        and ttc_c < 3.25
                        and (in_junc or c_long <= (dist_junc + 6.0) or c_dist <= 18.0)
                    )
                )
            )
            close_obb_hard = bool(
                d_obb < 1.8
                and (not cyc_stopped_side_clear)
                and (not cyc_parallel_adjacent)
                and (not (cyc_parallel_lane_clear and not in_junc and dist_junc > 3.0))
                and (not (cyc_narrow_contraflow and ego_speed <= 5.8))
            )
            ttc_hard = bool(ttc_c < t_hard and not (cyc_narrow_contraflow and ego_speed <= 5.8))
            hard_triggered = bool(ego_speed > 0.35 and (close_obb_hard or ttc_hard))

            coord_tier = "hard"
            coord_meta: dict[str, Any] | None = None
            if (
                coord_enabled
                and (mod_triggered or hard_triggered)
                and (not standstill_blocked)
                and (not close_obb_hard)
                and (not cyc_narrow_contraflow)
            ):
                suppressed: list[str] = []
                if mod_triggered:
                    suppressed.append("cyclist_risk.forward_longitudinal_mod")
                if hard_triggered:
                    suppressed.append("cyclist_risk.forward_longitudinal_hard")
                coord_tier, coord_meta = _assess_red_braking_coordination(
                    aligned_ev_by_slot.get(k),
                    braking_info=braking_by_slot.get(k),
                    m2_candidates=m2_candidates,
                    env_mask_row=env_mask_row,
                    num_actions=num_actions,
                    in_junc=in_junc,
                    d_obb=d_obb,
                    ttc_c=ttc_c,
                    c_long=c_long,
                    c_lat=c_lat,
                    c_dist=c_dist,
                    c_spd=c_spd,
                    ego_speed=ego_speed,
                    dist_junc=dist_junc,
                    slot_idx=k,
                    suppressed_rules=tuple(suppressed),
                )

            coord_effective = (
                coord_tier == "stable_clear"
                or (coord_tier == "soft_decel" and (hard_triggered or num_actions >= 9))
            )
            if coord_effective:
                coord_block = (
                    acts.gentle_mod
                    if coord_tier == "soft_decel"
                    else acts.accel + (ACT_LANE_LEFT, ACT_LANE_RIGHT)
                )
                _block_with_audit(
                    vis_mask_row,
                    coord_block,
                    num_actions,
                    audit_events,
                    "cyclist_risk.forward_longitudinal_coordinated",
                    coord_meta if audit_events is not None else None,
                )
                if coord_audit_out is not None and coord_meta is not None:
                    coord_audit_out.append({
                        **coord_meta,
                        "suppressed_rules": list(coord_meta["suppressed_rules"]),
                        "blocked_actions": [
                            int(a) for a in coord_block if 0 <= a < num_actions
                        ],
                    })
            else:
                if mod_triggered:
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
                if hard_triggered:
                    if audit_events is not None:
                        reasons = []
                        if close_obb_hard:
                            reasons.append("d_obb<1.8")
                        if ttc_hard:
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
