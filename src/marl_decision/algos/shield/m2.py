"""M2 support resolution and diagnostics, separate from legacy guard evaluation."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import torch

from marl_decision.algos.shield.projection import complete_project_logits
from marl_decision.algos.shield.types import (
    ACT_ACCEL,
    ACT_DECEL,
    ACT_KEEP,
    ACT_MILD_ACCEL,
    ACT_MILD_DECEL,
    ACT_STRONG_ACCEL,
    ACT_YIELD_STOP,
)

# Pre-entry yield-hold kinematics (Fix 1: continuous yield across decision steps).
_HOLD_LAUNCH_ACCEL_MPS2: float = 1.0
_HOLD_RELEASE_HYST_S: float = 0.5
_HOLD_STOP_SPEED_MPS: float = 0.15
_PRE_ENTRY_BLOCK_REASONS: frozenset[str] = frozenset(("stop_margin_neg", "entry_within_hold"))
_VERIFIED_CLEAR_STATUSES: frozenset[str] = frozenset(("disjoint", "clear_first", "yield_gap"))


@dataclass(frozen=True, slots=True)
class YieldHoldState:
    """Per-(env, agent) pre-entry yield commitment bound to one conflict zone."""

    zone_id: str
    cyclist_ids: frozenset[str]
    steps_held: int = 0


def _json_safe_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _json_safe_value(v) for k, v in val.items()}
    if isinstance(val, (tuple, list)):
        return [_json_safe_value(v) for v in val]
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, float) and not np.isfinite(val):
        return None
    return val


def _candidate_summary(candidate: Any) -> dict[str, Any] | None:
    if candidate is None:
        return None
    raw_windows = getattr(candidate, "blocking_windows", ()) or ()
    return {
        "stop_margin_m": _json_safe_value(candidate.stop_margin_m),
        "following_margin_m": _json_safe_value(candidate.following_margin_m),
        "margin_s": _json_safe_value(candidate.margin_s),
        "status": candidate.status,
        "blocked": bool(candidate.blocked),
        "leave_s": _json_safe_value(getattr(candidate, "leave_s", None)),
        "block_reason": getattr(candidate, "block_reason", None),
        "blocking_windows": _json_safe_value(raw_windows),
    }


def _json_safe_event(event: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in event.items():
        if isinstance(v, tuple):
            out[k] = list(v)
        elif isinstance(v, np.generic):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def classify_action_yield_bucket(
    *,
    mode: str | None,
    raw: int,
    executed: int,
    env_row: np.ndarray,
    legacy_safety_row: np.ndarray,
    m2_preview_row: np.ndarray,
    support_row: np.ndarray,
    emergency: bool,
    stochastic: bool,
) -> str:
    """Return the exact mutually exclusive yield-intervention bucket for one decision.

    Buckets:
    - ``non_yield_action``
    - ``yield_voluntary``
    - ``yield_forced_by_legacy_only``
    - ``yield_forced_by_m2_only``
    - ``yield_forced_by_both``
    - ``emergency_fallback``
    - ``yield_sampled_stochastic``
    """
    if executed != ACT_YIELD_STOP:
        return "non_yield_action"
    if mode == "enforce" and emergency:
        return "emergency_fallback"
    if raw == ACT_YIELD_STOP:
        return "yield_voluntary"
    if mode != "enforce":
        return "yield_sampled_stochastic"
    raw_blocked_by_support = not bool(support_row[raw])
    support_only_yield = bool(
        ACT_YIELD_STOP < len(support_row)
        and bool(support_row[ACT_YIELD_STOP])
        and int(support_row.sum()) == 1
    )
    if not raw_blocked_by_support or (stochastic and not support_only_yield):
        return "yield_sampled_stochastic"
    leg_blk_raw = not bool(legacy_safety_row[raw])
    m2_blk_raw = bool(env_row[raw]) and not bool(m2_preview_row[raw])
    if leg_blk_raw and m2_blk_raw:
        return "yield_forced_by_both"
    if leg_blk_raw:
        return "yield_forced_by_legacy_only"
    if m2_blk_raw:
        return "yield_forced_by_m2_only"
    return "yield_forced_by_both"


def _classify_yield_attribution(
    *,
    mode: str | None,
    raw: int,
    proposed: int,
    executed: int,
    support_row: np.ndarray,
    emergency: bool,
    stochastic: bool,
) -> dict[str, bool]:
    """Separate hypothetical shield yield proposals from actually executed actions.

    Conservation law (holds in every mode, deterministic and stochastic):
        executed_yield_stop == (
            voluntary_yield_stop
            + forced_yield_stop
            + sampled_yield_stop
            + emergency_executed_yield_stop
        )
    """
    is_shadow = mode == "shadow"
    is_enforce = mode == "enforce"
    raw_blocked_by_support = not bool(support_row[raw])
    proposed_yield_stop = bool(raw != ACT_YIELD_STOP and proposed == ACT_YIELD_STOP)
    executed_yield_stop = bool(executed == ACT_YIELD_STOP)
    support_only_yield = bool(
        ACT_YIELD_STOP < len(support_row)
        and bool(support_row[ACT_YIELD_STOP])
        and int(support_row.sum()) == 1
    )
    raw_blocked_yield_only = bool(raw != ACT_YIELD_STOP and support_only_yield)
    emergency_fallback = bool(emergency)
    emergency_executed_yield_stop = bool(is_enforce and emergency_fallback and executed_yield_stop)
    shadow_proposed_yield_stop = bool(is_shadow and proposed_yield_stop)
    shadow_hypothetical_forced_yield = bool(
        shadow_proposed_yield_stop and raw_blocked_by_support
    )
    voluntary_yield_stop = bool(
        executed_yield_stop and raw == ACT_YIELD_STOP and not emergency_executed_yield_stop
    )
    forced_yield_stop = bool(
        is_enforce
        and not emergency_fallback
        and raw != ACT_YIELD_STOP
        and executed_yield_stop
        and raw_blocked_by_support
        and (not stochastic or support_only_yield)
    )
    sampled_yield_stop = bool(
        executed_yield_stop
        and not emergency_executed_yield_stop
        and not voluntary_yield_stop
        and not forced_yield_stop
    )
    return {
        "is_shadow": is_shadow,
        "proposed_yield_stop": proposed_yield_stop,
        "shadow_proposed_yield_stop": shadow_proposed_yield_stop,
        "executed_yield_stop": executed_yield_stop,
        "voluntary_yield_stop": voluntary_yield_stop,
        "support_only_yield": support_only_yield,
        "raw_blocked_yield_only": raw_blocked_yield_only,
        "raw_blocked_by_support": raw_blocked_by_support,
        "emergency_fallback": emergency_fallback,
        "emergency_executed_yield_stop": emergency_executed_yield_stop,
        "shadow_hypothetical_forced_yield": shadow_hypothetical_forced_yield,
        "forced_yield_stop": forced_yield_stop,
        "executed_forced_yield_stop": forced_yield_stop,
        "sampled_yield_stop": sampled_yield_stop,
    }


def _build_attribution(
    *,
    mode: str | None,
    raw: int,
    proposed: int,
    executed: int,
    emergency: bool,
    stochastic: bool,
    env_row: np.ndarray,
    legacy_safety_row: np.ndarray,
    m2_preview_row: np.ndarray,
    support_row: np.ndarray,
    row_candidates: tuple,
    audit_row: dict[str, Any] | None,
    flags: dict[str, bool] | None = None,
) -> dict[str, Any] | None:
    """Build lightweight diagnostic attribution for yield interventions or legacy-vs-M2 blocks."""
    cls = (
        flags
        if flags is not None
        else _classify_yield_attribution(
            mode=mode,
            raw=raw,
            proposed=proposed,
            executed=executed,
            support_row=support_row,
            emergency=emergency,
            stochastic=stochastic,
        )
    )
    legacy_blocked_m2_allowed = [
        int(a)
        for a in range(len(env_row))
        if bool(env_row[a]) and bool(m2_preview_row[a]) and not bool(legacy_safety_row[a])
    ]
    if not (
        cls["forced_yield_stop"]
        or cls["proposed_yield_stop"]
        or cls["sampled_yield_stop"]
        or cls["support_only_yield"]
        or cls["emergency_fallback"]
        or legacy_blocked_m2_allowed
    ):
        return None

    target_actions = set(legacy_blocked_m2_allowed)
    if not bool(legacy_safety_row[raw]):
        target_actions.add(raw)
    if cls["forced_yield_stop"] or cls["proposed_yield_stop"] or cls["support_only_yield"]:
        target_actions.update(
            int(a)
            for a in range(len(legacy_safety_row))
            if a != ACT_YIELD_STOP and not bool(legacy_safety_row[a])
        )

    events_all = audit_row.get("events", []) if audit_row is not None else []
    matched = [
        _json_safe_event(ev)
        for ev in events_all
        if ev.get("rule") != "recovery.midblock_stall"
        and (not target_actions or bool(target_actions.intersection(ev.get("actions", ()))))
    ]
    trigger_rules = sorted({str(ev["rule"]) for ev in matched})
    h_rec = audit_row.get("hyst") if audit_row is not None else None
    hyst_summary = (
        {
            "prev_tier": int(h_rec["prev_tier"]),
            "pre_tier": int(h_rec["pre_tier"]),
            "before_tier": int(h_rec["pre_tier"]),  # compat alias of pre_tier (NOT prev_tier)
            "after_tier": int(h_rec["post_tier"]),
            "hold_rem_before": int(h_rec["hold_rem_before"]),
            "hold_rem_after": int(h_rec["hold_rem_after"]),
            "held_reason": h_rec["held_reason"],
            "actions_blocked": [int(a) for a in h_rec["actions_blocked"]],
        }
        if h_rec is not None
        else None
    )
    emergency_detail = None
    if cls["emergency_fallback"]:
        emergency_detail = [
            {
                "action": int(a),
                "status": c.status,
                "blocked": bool(c.blocked),
                "leave_s": _json_safe_value(getattr(c, "leave_s", None)),
                "block_reason": getattr(c, "block_reason", None),
                "blocking_windows": _json_safe_value(getattr(c, "blocking_windows", ()) or ()),
            }
            for a, c in enumerate(row_candidates)
            if c is not None
        ]
    return {
        "raw_action": raw,
        "proposed_action": proposed,
        "executed_action": executed,
        **cls,
        "legacy_blocked_m2_allowed": legacy_blocked_m2_allowed,
        "raw_m2_allowed_legacy_blocked": bool(
            bool(env_row[raw]) and bool(m2_preview_row[raw]) and not bool(legacy_safety_row[raw])
        ),
        "trigger_rules": trigger_rules,
        "trigger_events": matched,
        "hysteresis": hyst_summary,
        "raw_candidate": _candidate_summary(row_candidates[raw]),
        "executed_candidate": _candidate_summary(row_candidates[executed]),
        "emergency_detail": emergency_detail,
    }


def _entry_beyond_preview(candidate: Any, preview_s: float) -> bool:
    """Return True when a pre-entry candidate did not reach entry within preview_s."""
    if bool(getattr(candidate, "zone_inside", False)):
        return False
    if candidate.status == "beyond_preview":
        return True
    entry_s = getattr(candidate, "entry_s", None)
    if entry_s is not None:
        return float(entry_s) > float(preview_s)
    # entry == inf (standstill) leaves entry_s=None even when another cyclist turns
    # candidate.status into 'unknown_exit'; also handles synthetic candidates without entry_s.
    cmds = getattr(candidate, "commands", ()) or ()
    return bool(cmds) and cmds[-1].speed <= 1e-6


def _qualifying_conflict_windows(
    candidate: Any,
    *,
    v0: float,
    trig_cap: float,
    fallback_windows: tuple[dict[str, Any], ...] = (),
) -> list[dict[str, Any]]:
    """Return per-candidate conflicting windows that also satisfy the trigger horizon."""
    wins = getattr(candidate, "conflict_windows", ()) or ()
    if not wins:
        wins = getattr(candidate, "blocking_windows", ()) or ()
    stopped_by_cid = {
        str(w["cyclist_id"]): bool(w.get("stopped_outside", False))
        for w in fallback_windows
        if w.get("cyclist_id") is not None
    }
    out: list[dict[str, Any]] = []
    for w in wins:
        cid = w.get("cyclist_id")
        is_stopped_out = bool(
            w.get("stopped_outside", stopped_by_cid.get(str(cid), False) if cid is not None else False)
        )
        if is_stopped_out and v0 <= _HOLD_STOP_SPEED_MPS:
            continue
        ws = w.get("start_s")
        if ws is None or float(ws) <= trig_cap:
            out.append(w)
    return out


def update_yield_hold(
    env: np.ndarray,
    legacy_safety: np.ndarray,
    candidates: tuple,
    prev_state: YieldHoldState | None,
    *,
    ego_speed_mps: float,
    preview_s: float = 5.0,
    clearance_s: float = 0.5,
    reaction_s: float = 0.1,
    max_accel_mps2: float = 2.5,
) -> tuple[np.ndarray, YieldHoldState | None, str | None]:
    """Maintain pre-entry yield continuity for one conflict zone without relaxing safety.

    States:
    - ``normal`` (state is ``None``): no pre-entry hold active.
    - ``yielding`` (state is ``YieldHoldState``): AV was forced to yield before entering
      ``zone_id`` due to ``stop_margin_neg`` or ``entry_within_hold``; suppresses
      re-acceleration (and keeps smooth deceleration while rolling) until the conflict
      genuinely clears, becomes safely traversable, or the AV enters/leaves the zone.

    Never relaxes ``stop_margin_neg`` and never empties a nonempty hard-safe set.
    """
    n = len(env)
    hold_mask = np.ones(n, dtype=bool)
    long_indices = (
        (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL, ACT_DECEL, ACT_YIELD_STOP, ACT_MILD_ACCEL, ACT_MILD_DECEL)
        if n >= 9
        else (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL, ACT_DECEL, ACT_YIELD_STOP)
    )
    accel_indices = (ACT_ACCEL, ACT_STRONG_ACCEL, ACT_MILD_ACCEL) if n >= 9 else (ACT_ACCEL, ACT_STRONG_ACCEL)
    decel_indices = (ACT_MILD_DECEL, ACT_DECEL, ACT_YIELD_STOP) if n >= 9 else (ACT_DECEL, ACT_YIELD_STOP)
    go_indices = (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL, ACT_MILD_ACCEL) if n >= 9 else (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL)

    if candidates is None or len(candidates) != n:
        return hold_mask, None, "missing_candidates" if prev_state is not None else None

    ref = next((candidates[a] for a in long_indices if a < n and candidates[a] is not None), None)
    if ref is None:
        ref = next((c for c in candidates if c is not None), None)
    if ref is None:
        return hold_mask, None, "no_candidates" if prev_state is not None else None

    z_id = getattr(ref, "zone_id", None)
    z_inside = bool(getattr(ref, "zone_inside", False))
    z_entry = getattr(ref, "zone_entry_m", None)
    z_exit = getattr(ref, "zone_exit_m", None)
    z_wins = getattr(ref, "active_windows", ()) or ()

    if z_id is None or z_inside:
        reason = ("inside_zone" if z_inside else "zone_cleared") if prev_state is not None else None
        return hold_mask, None, reason

    if not z_wins:
        return hold_mask, None, "no_active_windows" if prev_state is not None else None

    m2_ok = np.array([c is not None and not c.blocked for c in candidates], dtype=bool)
    base_permitted = env & legacy_safety & m2_ok

    triggered_cands = [
        candidates[a]
        for a in long_indices
        if a < n
        and bool(env[a])
        and candidates[a] is not None
        and bool(candidates[a].blocked)
        and getattr(candidates[a], "block_reason", None) in _PRE_ENTRY_BLOCK_REASONS
    ]
    triggered = bool(triggered_cands)

    v0 = max(0.0, float(ego_speed_mps))
    exit_m = max(0.0, float(z_exit)) if z_exit is not None else 0.0
    t_launch_clear = (
        (-v0 + math.sqrt(v0 * v0 + 2.0 * _HOLD_LAUNCH_ACCEL_MPS2 * exit_m)) / _HOLD_LAUNCH_ACCEL_MPS2
        + float(reaction_s)
        + float(clearance_s)
    )
    same_zone = prev_state is not None and prev_state.zone_id == z_id
    prev_cycs = prev_state.cyclist_ids if same_zone else frozenset()

    blocking_cycs: set[str] = set()
    any_blocking_window = False
    stopped_outside_seen = False
    trig_cap = max(t_launch_clear + _HOLD_RELEASE_HYST_S, float(preview_s))
    any_trigger_window = False

    # Collect deduplicated windows that actually conflict with at least one
    # environmentally legal go-action so non-conflicting near windows (e.g. yield_gap)
    # cannot keep an existing hold locked alongside an out-of-horizon far overlap (Fix 2.2).
    legal_go = [a for a in go_indices if a < n and bool(env[a]) and candidates[a] is not None]
    eval_windows: list[dict[str, Any]] = []
    seen_win_keys: set[tuple[Any, Any, Any, bool]] = set()
    stopped_by_cid = {
        str(w["cyclist_id"]): bool(w.get("stopped_outside", False))
        for w in z_wins
        if w.get("cyclist_id") is not None
    }
    def _add_eval_window(w: dict[str, Any]) -> None:
        cid = w.get("cyclist_id")
        is_stopped_out = bool(
            w.get("stopped_outside", stopped_by_cid.get(str(cid), False) if cid is not None else False)
        )
        key = (cid, w.get("start_s"), w.get("end_s"), is_stopped_out)
        if key not in seen_win_keys:
            seen_win_keys.add(key)
            eval_windows.append({**w, "stopped_outside": is_stopped_out})

    for a in legal_go:
        cwins = getattr(candidates[a], "conflict_windows", ()) or ()
        if not cwins:
            cwins = getattr(candidates[a], "blocking_windows", ()) or ()
        for w in cwins:
            _add_eval_window(w)

    slow_launch_unresolved = bool(legal_go) and (
        all(_entry_beyond_preview(candidates[a], preview_s) for a in legal_go)
        or (v0 <= _HOLD_STOP_SPEED_MPS and any(_entry_beyond_preview(candidates[a], preview_s) for a in legal_go))
    )
    if slow_launch_unresolved:
        # Constant-speed preview did not resolve finite-window overlap during standstill or
        # slow launch (entry > preview_s or inf). Merge each active window independently if
        # it has not already cleared before ego's earliest possible entry time under max_accel,
        # even when another cyclist (e.g. stopped_outside / unknown_exit) already populated
        # conflict_windows or changed candidate.status to 'unknown_exit' (Fix 2.3).
        entry_m = max(0.0, float(z_entry)) if z_entry is not None else 0.0
        a_max = max(float(max_accel_mps2), 1e-3)
        t_min_entry = (-v0 + math.sqrt(v0 * v0 + 2.0 * a_max * entry_m)) / a_max
        for w in z_wins:
            if w.get("end_s") is None or float(w["end_s"]) + float(clearance_s) > t_min_entry:
                _add_eval_window(w)

    for w in eval_windows:
        cid = w.get("cyclist_id")
        cid_s = str(cid) if cid is not None else None
        start_s = w.get("start_s")
        end_s = w.get("end_s")
        if bool(w.get("stopped_outside", False)) and v0 <= _HOLD_STOP_SPEED_MPS:
            # Cyclist has come to a full stop outside the conflict zone (>= 0.5 m)
            # while ego is also stopped: avoid mutual standoff / yellow-stop deadlock.
            # Single-step stop_margin_neg / entry_within_hold still guard every step.
            stopped_outside_seen = True
            continue
        if start_s is None or float(start_s) <= trig_cap:
            any_trigger_window = True
        was_held = bool(cid_s is not None and cid_s in prev_cycs)
        if end_s is None:
            thresh = max(t_launch_clear, float(preview_s))
        else:
            thresh = max(
                t_launch_clear + (_HOLD_RELEASE_HYST_S if was_held else 0.0),
                float(preview_s) if was_held else 0.0,
            )
        if start_s is None or float(start_s) <= thresh:
            any_blocking_window = True
            if cid_s is not None:
                blocking_cycs.add(cid_s)
    only_stopped_outside = (not any_blocking_window) and (not any_trigger_window) and stopped_outside_seen

    permitted_go = [a for a in go_indices if a < n and bool(base_permitted[a])]
    all_go_verified_clear = bool(permitted_go) and all(
        candidates[a] is not None and candidates[a].status in _VERIFIED_CLEAR_STATUSES
        for a in permitted_go
    )

    def _triggered_qualifying_info() -> tuple[bool, frozenset[str]]:
        qual_cycs: set[str] = set()
        any_qual = False
        for c in triggered_cands:
            qwins = _qualifying_conflict_windows(
                c, v0=v0, trig_cap=trig_cap, fallback_windows=z_wins,
            )
            if qwins:
                any_qual = True
                for w in qwins:
                    cid = w.get("cyclist_id")
                    if cid is not None:
                        qual_cycs.add(str(cid))
        return any_qual, frozenset(qual_cycs)

    any_trig_qual, trig_qual_cycs = _triggered_qualifying_info() if triggered else (False, frozenset())

    new_state: YieldHoldState | None = None
    release_reason: str | None = None
    if same_zone:
        # Evaluate valid release conditions before re-locking on a single-step trigger.
        # Release only removes the extra hold mask; single-step hard preview remains enforced.
        if all_go_verified_clear:
            new_state = None
            release_reason = "verified_clear_gap"
        elif only_stopped_outside:
            new_state = None
            release_reason = "cyclist_stopped_outside"
        elif triggered and any_trig_qual:
            new_state = YieldHoldState(
                zone_id=z_id,
                cyclist_ids=trig_qual_cycs | frozenset(blocking_cycs),
                steps_held=prev_state.steps_held + 1,
            )
        elif any_blocking_window:
            new_state = YieldHoldState(
                zone_id=z_id,
                cyclist_ids=frozenset(blocking_cycs),
                steps_held=prev_state.steps_held + 1,
            )
        else:
            new_state = None
            release_reason = "conflict_cleared"
    elif triggered and any_trig_qual and not all_go_verified_clear:
        new_state = YieldHoldState(
            zone_id=z_id,
            cyclist_ids=trig_qual_cycs,
            steps_held=1,
        )
    elif prev_state is not None:
        new_state = None
        release_reason = "zone_changed"

    if new_state is not None and base_permitted.any():
        for a in accel_indices:
            if a < n:
                hold_mask[a] = False
        if v0 > _HOLD_STOP_SPEED_MPS and any(a < n and bool(base_permitted[a]) for a in decel_indices):
            if ACT_KEEP < n:
                hold_mask[ACT_KEEP] = False
        if not (base_permitted & hold_mask).any():
            hold_mask[:] = True

    return hold_mask, new_state, release_reason


def compute_comfort_warning(
    env: np.ndarray,
    legacy_safety: np.ndarray,
    candidates: tuple,
    *,
    ego_speed_mps: float,
    preview_s: float = 5.0,
    clearance_s: float = 0.5,
    reaction_s: float = 0.1,
) -> tuple[np.ndarray, bool, bool, frozenset[str]]:
    """Proactive Fix 2 comfort-braking warning before hard ``stop_margin_neg`` trips.

    Returns ``(comfort_mask, warning_active, all_go_warned, trigger_cyclists)``.
    - Only evaluates pre-entry ``overlap`` / ``unknown_exit`` candidates whose
      actuator-consistent ``comfort_stop_margin_m`` is negative.
    - Never blocks ``decel(3)`` or ``yield_stop(4)``, never forces ``yield_stop(4)``
      when no comfortable braking action (``mild_decel`` / ``decel``) is safe,
      never overrides verified clear actions (``clear_first`` / ``yield_gap`` / ``disjoint``)
      or mutual ``stopped_outside`` release, and never empties a nonempty safe set.
    """
    n = len(env)
    comfort_mask = np.ones(n, dtype=bool)
    long_indices = (
        (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL, ACT_DECEL, ACT_YIELD_STOP, ACT_MILD_ACCEL, ACT_MILD_DECEL)
        if n >= 9
        else (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL, ACT_DECEL, ACT_YIELD_STOP)
    )
    go_indices = (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL, ACT_MILD_ACCEL) if n >= 9 else (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL)
    soft_decel_indices = (ACT_MILD_DECEL, ACT_DECEL) if n >= 9 else (ACT_DECEL,)

    if candidates is None or len(candidates) != n:
        return comfort_mask, False, False, frozenset()
    ref = next((candidates[a] for a in long_indices if a < n and candidates[a] is not None), None)
    if ref is None:
        return comfort_mask, False, False, frozenset()

    z_id = getattr(ref, "zone_id", None)
    z_inside = bool(getattr(ref, "zone_inside", False))
    z_entry = getattr(ref, "zone_entry_m", None)
    z_exit = getattr(ref, "zone_exit_m", None)
    z_wins = getattr(ref, "active_windows", ()) or ()
    if z_id is None or z_inside or not z_wins:
        return comfort_mask, False, False, frozenset()

    m2_ok = np.array([c is not None and not c.blocked for c in candidates], dtype=bool)
    base_permitted = env & legacy_safety & m2_ok
    if not base_permitted.any():
        return comfort_mask, False, False, frozenset()

    # Must have at least one safe comfortable braking action; never escalate soft
    # comfort warnings into emergency yield_stop(4).
    if not any(a < n and bool(base_permitted[a]) for a in soft_decel_indices):
        return comfort_mask, False, False, frozenset()

    v0 = max(0.0, float(ego_speed_mps))
    exit_m = max(0.0, float(z_exit)) if z_exit is not None else 0.0
    t_launch_clear = (
        (-v0 + math.sqrt(v0 * v0 + 2.0 * _HOLD_LAUNCH_ACCEL_MPS2 * exit_m)) / _HOLD_LAUNCH_ACCEL_MPS2
        + float(reaction_s)
        + float(clearance_s)
    )
    trig_cap = max(t_launch_clear + _HOLD_RELEASE_HYST_S, float(preview_s))

    permitted_go = [a for a in go_indices if a < n and bool(base_permitted[a])]
    if permitted_go and all(
        candidates[a] is not None and candidates[a].status in _VERIFIED_CLEAR_STATUSES
        for a in permitted_go
    ):
        return comfort_mask, False, False, frozenset()

    warned_go = False
    triggered_cycs: set[str] = set()
    for a in permitted_go:
        c = candidates[a]
        cm = getattr(c, "comfort_stop_margin_m", None)
        if c.status in ("overlap", "unknown_exit") and cm is not None and float(cm) < 0.0:
            # Require the SAME conflicting window on this candidate to also satisfy
            # the trigger horizon and non-stopped-outside check (Fix 2.1).
            qwins = _qualifying_conflict_windows(
                c, v0=v0, trig_cap=trig_cap, fallback_windows=z_wins,
            )
            if qwins:
                comfort_mask[a] = False
                warned_go = True
                for w in qwins:
                    cid = w.get("cyclist_id")
                    if cid is not None:
                        triggered_cycs.add(str(cid))

    if not warned_go:
        return comfort_mask, False, False, frozenset()

    # If mild_decel(8) also breaches the comfort stopping envelope against a qualifying
    # conflicting window and decel(3) is safe, guide smoothly to decel(3).
    if n >= 9 and bool(base_permitted[ACT_MILD_DECEL]) and bool(base_permitted[ACT_DECEL]):
        c8 = candidates[ACT_MILD_DECEL]
        cm8 = getattr(c8, "comfort_stop_margin_m", None) if c8 is not None else None
        if c8 is not None and c8.status in ("overlap", "unknown_exit") and cm8 is not None and float(cm8) < 0.0:
            qwins8 = _qualifying_conflict_windows(
                c8, v0=v0, trig_cap=trig_cap, fallback_windows=z_wins,
            )
            if qwins8:
                comfort_mask[ACT_MILD_DECEL] = False
                for w in qwins8:
                    cid = w.get("cyclist_id")
                    if cid is not None:
                        triggered_cycs.add(str(cid))

    if not (base_permitted & comfort_mask).any():
        comfort_mask[:] = True
        return comfort_mask, False, False, frozenset()

    all_go_warned = bool(permitted_go) and all(not bool(comfort_mask[a]) for a in permitted_go)
    return comfort_mask, True, all_go_warned, frozenset(triggered_cycs)


def resolve_support(env: np.ndarray, safety: np.ndarray, recovery: np.ndarray,
                    candidates: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Recovery may narrow a nonempty safe set, never enlarge it or empty it."""
    if not env.any():
        raise ValueError("M2: active agent has no environmentally legal action")
    if candidates is None or len(candidates) != len(env) or any(
        bool(allowed) != (c is not None) for allowed, c in zip(env, candidates)
    ):
        raise ValueError("M2: missing or misaligned candidate preview")
    safe = safety & np.array([c is not None and not c.blocked for c in candidates])
    permitted = env & safe
    preferred = permitted & recovery
    if preferred.any():
        return preferred, safe, permitted & ~preferred, False
    if permitted.any():
        return permitted, safe, np.zeros_like(env), False

    # Braking is the emergency default. If already in the zone and continuing
    # is otherwise allowed, prefer clearing over stopping across the bike path.
    clear = [
        i for i in np.flatnonzero(env & safety)
        if i not in (5, 6)
        and candidates[i].status in ("inside_overlap", "inside_unknown_exit")
        and (candidates[i].following_margin_m is None or candidates[i].following_margin_m >= 0.0)
    ]
    if clear:
        pick = max(clear, key=lambda i: candidates[i].commands[-1].speed)
    else:
        pick = next(i for i in (4, 3, 8, 0, 7, 1, 2, 5, 6) if i < len(env) and env[i])
    permitted[pick] = True
    return permitted, safe, np.zeros_like(env), True


class M2Runtime:
    """One runtime per policy. Shadow hold state never enters the executing guard."""

    def __init__(self) -> None:
        self.mode = None
        self.shadow_hold = {}
        self.yield_hold: dict[str, YieldHoldState] = {}
        self.shadow_yield_hold: dict[str, YieldHoldState] = {}
        self.cyc_brake_hist: dict[str, dict[str, Any]] = {}
        self.shadow_cyc_brake_hist: dict[str, dict[str, Any]] = {}
        self.preview_s: float = 5.0
        self.clearance_s: float = 0.5
        self.reaction_s: float = 0.1
        self.max_accel_mps2: float = 2.5
        self.reset_stats()

    def reset_state(self, agent_ids: Any = None) -> None:
        if agent_ids is None:
            self.shadow_hold.clear()
            self.yield_hold.clear()
            self.shadow_yield_hold.clear()
            self.cyc_brake_hist.clear()
            self.shadow_cyc_brake_hist.clear()
        else:
            for aid in agent_ids:
                key = str(aid)
                self.shadow_hold.pop(key, None)
                self.yield_hold.pop(key, None)
                self.shadow_yield_hold.pop(key, None)
                self.cyc_brake_hist.pop(key, None)
                self.shadow_cyc_brake_hist.pop(key, None)

    def reset_stats(self) -> None:
        self.last = []
        self.counts = Counter()
        self.statuses = Counter()
        self.pending = []
        self.legacy_visible = None
        self.legacy_belief = None
        self.legacy_safety = None
        self.m2_preview = None
        self.m2_yield_hold = None
        self.m2_comfort = None
        self.legacy_recovery = None
        self.audit_rows = []

    def configure(self, mode: str | None, policy: Any, enabled: bool, *, m2_config: Any = None) -> None:
        if mode and not policy.config.use_action_mask:
            raise ValueError("M2 requires use_action_mask")
        if mode in ("shadow", "enforce") and not enabled:
            raise ValueError("M2 shadow/enforce requires an enabled shield")
        if mode != self.mode:
            self.reset_state()
        if m2_config is not None:
            self.preview_s = float(getattr(m2_config, "preview_s", self.preview_s))
            self.clearance_s = float(getattr(m2_config, "clearance_s", self.clearance_s))
            self.reaction_s = float(getattr(m2_config, "reaction_s", self.reaction_s))
            self.max_accel_mps2 = float(getattr(m2_config, "max_accel_mps2", self.max_accel_mps2))
        self.mode = policy.m2_mode = mode
        self.reset_stats()

    def resolve(
        self, shield, obs, env_mask, rows, *,
        active_mask, agent_ids, belief_probs, cyclist_evidence=None, snapshot_times=None,
    ):
        env = np.atleast_2d(env_mask).astype(bool)
        active = np.ones(len(env), bool) if active_mask is None else np.asarray(active_mask).reshape(-1)
        if not env[active].any(axis=1).all():
            raise ValueError("M2: empty environment support")
        ones = np.ones_like(env_mask, dtype=bool)
        self.pending = []
        self.audit_rows = []
        self.active = active
        self.environment = env
        if self.mode != "off":
            if rows is None or len(rows) != len(env):
                raise ValueError("M2: expected candidate rows for each agent")
            audit_rows: list[dict[str, Any] | None] = []
            brake_hist_store = (
                self.shadow_cyc_brake_hist if self.mode == "shadow" else self.cyc_brake_hist
            )
            if agent_ids is not None:
                for i in np.flatnonzero(~active):
                    if i < len(agent_ids):
                        brake_hist_store.pop(str(agent_ids[i]), None)
            original = shield._hyst_state
            if self.mode == "shadow":
                shield._hyst_state = self.shadow_hold
            try:
                _, visible, belief = shield._legacy_masks(
                    obs, env_mask,
                    cyclist_evidence=cyclist_evidence,
                    snapshot_times=snapshot_times,
                    active_mask=active_mask, agent_ids=agent_ids, belief_probs=belief_probs,
                    _audit_out=audit_rows,
                    _require_evidence_audit=True,
                    _m2_candidates=rows,
                    _brake_history=brake_hist_store,
                    _coord_enabled=True,
                )
                hold = dict(shield._hyst_state)
            finally:
                shield._hyst_state = original
            obs_arr = np.asarray(obs, dtype=np.float32)
            obs_2d = obs_arr[None, :] if obs_arr.ndim == 1 else obs_arr
            yhold_store = self.shadow_yield_hold if self.mode == "shadow" else self.yield_hold
            mask = env.copy()
            legacy_safety = np.atleast_2d(shield.last_safety_mask).copy()
            legacy_recovery = np.atleast_2d(shield.last_recovery_mask).copy()
            safety = legacy_safety.copy()
            m2_preview = np.zeros_like(env, dtype=bool)
            m2_yield_hold = np.ones_like(env, dtype=bool)
            m2_comfort = np.ones_like(env, dtype=bool)
            blocked = np.zeros_like(mask)
            if agent_ids is not None:
                for i in np.flatnonzero(~active):
                    if i < len(agent_ids):
                        yhold_store.pop(str(agent_ids[i]), None)
            for i in np.flatnonzero(active):
                aid = str(agent_ids[i]) if agent_ids is not None else str(i)
                ego_spd = max(0.0, float(obs_2d[i, 0]) * float(shield.max_speed)) if obs_2d.shape[-1] > 0 else 0.0
                prev_yh = yhold_store.get(aid) if agent_ids is not None else None
                yh_mask, new_yh, yh_release = update_yield_hold(
                    env[i],
                    legacy_safety[i],
                    rows[i],
                    prev_yh,
                    ego_speed_mps=ego_spd,
                    preview_s=self.preview_s,
                    clearance_s=self.clearance_s,
                    reaction_s=self.reaction_s,
                    max_accel_mps2=self.max_accel_mps2,
                )
                cw_mask, cw_active, cw_all_go, cw_cycs = compute_comfort_warning(
                    env[i],
                    legacy_safety[i],
                    rows[i],
                    ego_speed_mps=ego_spd,
                    preview_s=self.preview_s,
                    clearance_s=self.clearance_s,
                    reaction_s=self.reaction_s,
                )
                m2_ok_i = np.array([c is not None and not c.blocked for c in rows[i]], dtype=bool)
                base_perm_i = env[i] & legacy_safety[i] & m2_ok_i
                if cw_active and not (base_perm_i & yh_mask & cw_mask).any():
                    cw_mask = np.ones_like(cw_mask)
                    cw_active = False
                    cw_all_go = False
                if cw_active and cw_all_go and new_yh is None and cw_cycs:
                    ref_i = next((c for c in rows[i] if c is not None and getattr(c, "zone_id", None) is not None), None)
                    if ref_i is not None and not bool(getattr(ref_i, "zone_inside", False)):
                        new_yh = YieldHoldState(
                            zone_id=str(ref_i.zone_id),
                            cyclist_ids=cw_cycs,
                            steps_held=1,
                        )
                        yh_release = None
                if agent_ids is not None:
                    if new_yh is None:
                        yhold_store.pop(aid, None)
                    else:
                        yhold_store[aid] = new_yh
                m2_yield_hold[i] = yh_mask
                m2_comfort[i] = cw_mask
                mask[i], safety[i], blocked[i], emergency = resolve_support(
                    env[i], safety[i] & yh_mask & cw_mask, legacy_recovery[i], rows[i]
                )
                m2_preview[i] = m2_ok_i
                audit_i = audit_rows[i] if i < len(audit_rows) else None
                yh_info = {
                    "state": "yielding" if new_yh is not None else "normal",
                    "prev_state": "yielding" if prev_yh is not None else "normal",
                    "zone_id": new_yh.zone_id if new_yh is not None else (prev_yh.zone_id if prev_yh is not None else None),
                    "cyclists": sorted(new_yh.cyclist_ids) if new_yh is not None else [],
                    "steps_held": new_yh.steps_held if new_yh is not None else 0,
                    "release_reason": yh_release,
                    "comfort_warning_active": bool(cw_active),
                }
                self.pending.append((i, aid, emergency, hold.get(aid), rows[i], audit_i, yh_info))
            self.legacy_visible = np.atleast_2d(visible).copy()
            self.legacy_belief = np.atleast_2d(belief).copy()
            self.legacy_safety = legacy_safety
            self.m2_preview = m2_preview
            self.m2_yield_hold = m2_yield_hold
            self.m2_comfort = m2_comfort
            self.legacy_recovery = legacy_recovery
            self.support = mask
            self.safety = safety
            self.recovery_blocked = blocked
            self.audit_rows = audit_rows
            shape = np.shape(env_mask)
            if self.mode == "enforce":
                shield.last_safety_mask = safety.reshape(shape)
                shield.last_recovery_blocked_mask = blocked.reshape(shape)
                shield.last_recovery_mask = ~shield.last_recovery_blocked_mask
                shield.last_diag_safety_mask = safety.reshape(shape).copy()
                shield.last_diag_available = True
                return mask.reshape(shape), visible, belief

            # Shadow mode: execution masks stay all-True (zero execution change vs off),
            # while diagnostic safety mask exposes the real shadow pre-emergency safety set.
            shield.last_safety_mask = ones.copy()
            shield.last_recovery_mask = ones.copy()
            shield.last_recovery_blocked_mask = ~ones
            shield.last_diag_safety_mask = safety.reshape(shape).copy()
            shield.last_diag_available = True
            return ones, ones.copy(), ones.copy()

        # M2 off mode: no active safety criterion.
        shield.last_safety_mask = ones.copy()
        shield.last_recovery_mask = ones.copy()
        shield.last_recovery_blocked_mask = ~ones
        shield.last_diag_safety_mask = None
        shield.last_diag_available = False
        return ones, ones.copy(), ones.copy()

    @torch.no_grad()
    def record(self, env_logits, actions, *, stochastic: bool) -> None:
        """Expose the current batch for trace collection. Keep only counters over time."""
        if self.mode is None:
            return
        self.last = []
        if torch.is_tensor(actions):
            actions = actions.cpu().numpy()
        idx = np.flatnonzero(self.active)
        self.counts.update(decisions=len(idx), env_restricted=int((~self.environment[idx].all(-1)).sum()),
                           selected_lane_action=sum(int(actions[i] in (5, 6)) for i in idx))
        if not self.pending:
            return
        feasible = torch.as_tensor(self.support, device=env_logits.device)
        p = env_logits.softmax(-1).cpu().numpy()
        q = complete_project_logits(env_logits, feasible).softmax(-1).cpu().numpy()
        for i, aid, emergency, hold, row, audit_i, yh_info in self.pending:
            raw, proposed = int(p[i].argmax()), int(q[i].argmax())
            executed = int(actions[i])
            blocked = not self.support[i, raw]
            changed = raw != proposed
            delta = abs(row[raw].commands[-1].speed - row[proposed].commands[-1].speed)
            self.statuses[row[raw].status] += 1
            cls = _classify_yield_attribution(
                mode=self.mode,
                raw=raw,
                proposed=proposed,
                executed=executed,
                support_row=self.support[i],
                emergency=emergency,
                stochastic=stochastic,
            )
            leg_saf_i = self.legacy_safety[i].copy()
            m2_prev_i = self.m2_preview[i].copy()
            m2_yh_i = self.m2_yield_hold[i].copy()
            m2_cw_i = self.m2_comfort[i].copy()
            yh_blk_raw = bool(
                self.environment[i, raw] and leg_saf_i[raw] and m2_prev_i[raw] and not m2_yh_i[raw]
            )
            cw_blk_raw = bool(
                self.environment[i, raw] and leg_saf_i[raw] and m2_prev_i[raw] and m2_yh_i[raw] and not m2_cw_i[raw]
            )
            yield_bucket = classify_action_yield_bucket(
                mode=self.mode,
                raw=raw,
                executed=executed,
                env_row=self.environment[i],
                legacy_safety_row=leg_saf_i,
                m2_preview_row=m2_prev_i & m2_yh_i & m2_cw_i,
                support_row=self.support[i],
                emergency=emergency,
                stochastic=stochastic,
            )
            ev_audit_i = audit_i.get("cyclist_evidence") if audit_i is not None else None
            ev_seen = len(ev_audit_i) if ev_audit_i is not None else 0
            ev_aligned = sum(1 for item in ev_audit_i if item.get("aligned")) if ev_audit_i is not None else 0
            ev_rejected = ev_seen - ev_aligned
            coord_audit_i = audit_i.get("cyclist_coordination") if audit_i is not None else None
            coord_soft = (
                sum(1 for item in coord_audit_i if item.get("tier") == "soft_decel")
                if coord_audit_i is not None
                else 0
            )
            coord_clear = (
                sum(1 for item in coord_audit_i if item.get("tier") == "stable_clear")
                if coord_audit_i is not None
                else 0
            )
            safe_feas_i = self.environment[i] & self.safety[i]
            if bool(safe_feas_i.any()):
                raw_unsafe_mass_i: float | None = float(
                    np.clip(1.0 - float(p[i][safe_feas_i].sum()), 0.0, 1.0)
                )
                auto_safe_i: bool | None = bool(safe_feas_i[raw])
                self.counts.update(
                    safety_diag_available_decisions=1,
                    safety_nonempty_decisions=1,
                    autonomous_safe_selected=int(auto_safe_i),
                    sum_raw_unsafe_prob_mass=raw_unsafe_mass_i,
                )
            else:
                raw_unsafe_mass_i = None
                auto_safe_i = None
                self.counts.update(
                    safety_diag_available_decisions=1,
                    safety_empty_decisions=1,
                )
            self.counts.update(raw_preview_blocked=int(row[raw].blocked),
                               yield_hold_active=int(yh_info["state"] == "yielding"),
                               yield_hold_blocked_raw=int(yh_blk_raw),
                               comfort_warning_active=int(bool(yh_info.get("comfort_warning_active", False))),
                               comfort_warning_blocked_raw=int(cw_blk_raw),
                               evidence_slots_seen=int(ev_seen),
                               evidence_slots_aligned=int(ev_aligned),
                               evidence_slots_rejected=int(ev_rejected),
                               coord_red_braking_soft=int(coord_soft),
                               coord_red_braking_clear=int(coord_clear),
                               emergency=int(emergency), greedy_blocked=int(blocked),
                               admissible_flip=int(changed and not blocked), greedy_changed=int(changed),
                               recovery_blocked=int(self.recovery_blocked[i, raw]),
                               proposed_lane_action=int(proposed in (5, 6)),
                               sum_abs_greedy_delta_mps=delta,
                               proposed_yield_stop=int(cls["proposed_yield_stop"]),
                               shadow_proposed_yield_stop=int(cls["shadow_proposed_yield_stop"]),
                               executed_yield_stop=int(cls["executed_yield_stop"]),
                               voluntary_yield_stop=int(cls["voluntary_yield_stop"]),
                               support_only_yield=int(cls["support_only_yield"]),
                               raw_blocked_yield_only=int(cls["raw_blocked_yield_only"]),
                               forced_yield_stop=int(cls["forced_yield_stop"]),
                               executed_forced_yield_stop=int(cls["executed_forced_yield_stop"]),
                               sampled_yield_stop=int(cls["sampled_yield_stop"]),
                               emergency_fallback=int(cls["emergency_fallback"]),
                               emergency_executed_yield_stop=int(
                                   cls["emergency_executed_yield_stop"]
                               ),
                               shadow_hypothetical_forced_yield=int(
                                   cls["shadow_hypothetical_forced_yield"]
                               ))
            h_rec = audit_i.get("hyst") if audit_i is not None else None
            leg_rec_i = self.legacy_recovery[i].copy()
            rec_blk_i = self.recovery_blocked[i].copy()
            attribution = _build_attribution(
                mode=self.mode,
                raw=raw,
                proposed=proposed,
                executed=executed,
                emergency=emergency,
                stochastic=stochastic,
                env_row=self.environment[i],
                legacy_safety_row=leg_saf_i,
                m2_preview_row=m2_prev_i,
                support_row=self.support[i],
                row_candidates=row,
                audit_row=audit_i,
                flags=cls,
            )
            if attribution is not None:
                attribution["yield_bucket"] = yield_bucket
                attribution["yield_hold"] = yh_info
            self.last.append(dict(
                agent=aid, p=p[i].copy(), q=q[i].copy(), env=self.environment[i].copy(),
                legacy_visible_mask=self.legacy_visible[i].copy(),
                legacy_belief_mask=self.legacy_belief[i].copy(),
                legacy_safety_mask=leg_saf_i,
                m2_preview_mask=m2_prev_i,
                m2_yield_hold_mask=m2_yh_i,
                m2_comfort_mask=m2_cw_i,
                safety=self.safety[i].copy(),
                legacy_recovery_mask=leg_rec_i,
                recovery_mask=~rec_blk_i,
                recovery_blocked=rec_blk_i,
                support=self.support[i].copy(),
                emergency=emergency,
                hold=hold,
                yield_hold=yh_info,
                yield_hold_blocked_raw=yh_blk_raw,
                comfort_warning_active=bool(yh_info.get("comfort_warning_active", False)),
                comfort_warning_blocked_raw=cw_blk_raw,
                **cls,
                yield_bucket=yield_bucket,
                hyst_prev_tier=int(h_rec["prev_tier"]) if h_rec is not None else None,
                hyst_pre_tier=int(h_rec["pre_tier"]) if h_rec is not None else None,
                hyst_before_tier=int(h_rec["pre_tier"]) if h_rec is not None else None,
                hyst_after_tier=int(h_rec["post_tier"]) if h_rec is not None else None,
                attribution=attribution,
                cyclist_evidence_audit=ev_audit_i,
                cyclist_coordination=_json_safe_value(coord_audit_i),
                safety_diag_available=True,
                diag_safe_feasible_mask=safe_feas_i.copy(),
                raw_unsafe_prob_mass=raw_unsafe_mass_i,
                autonomous_safe_selected=auto_safe_i,
                candidates=row,
                action=executed,
                stochastic=stochastic,
            ))
        self.pending = []
        self.audit_rows = []

    def trace(self):
        """Serialize only on demand. Never retain an entire rollout of candidate histories."""
        for row in self.last:
            yield {
                **{k: v.tolist() if isinstance(v, np.ndarray) else v
                   for k, v in row.items() if k != "candidates"},
                "candidates": [asdict(c) if c else None for c in row["candidates"]],
            }
