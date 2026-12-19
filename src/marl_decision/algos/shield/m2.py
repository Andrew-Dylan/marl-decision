"""M2 support resolution and diagnostics, separate from legacy guard evaluation."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from marl_decision.algos.shield.projection import complete_project_logits
from marl_decision.algos.shield.types import ACT_YIELD_STOP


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
        self.reset_stats()

    def reset_stats(self) -> None:
        self.last = []
        self.counts = Counter()
        self.statuses = Counter()
        self.pending = []
        self.legacy_visible = None
        self.legacy_belief = None
        self.legacy_safety = None
        self.m2_preview = None
        self.legacy_recovery = None
        self.audit_rows = []

    def configure(self, mode: str | None, policy: Any, enabled: bool) -> None:
        if mode and not policy.config.use_action_mask:
            raise ValueError("M2 requires use_action_mask")
        if mode in ("shadow", "enforce") and not enabled:
            raise ValueError("M2 shadow/enforce requires an enabled shield")
        if mode != self.mode:
            self.shadow_hold.clear()
        self.mode = policy.m2_mode = mode
        self.reset_stats()

    def resolve(self, shield, obs, env_mask, rows, *, active_mask, agent_ids, belief_probs):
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
            original = shield._hyst_state
            if self.mode == "shadow":
                shield._hyst_state = self.shadow_hold
            try:
                _, visible, belief = shield._legacy_masks(
                    obs, env_mask, active_mask=active_mask, agent_ids=agent_ids, belief_probs=belief_probs,
                    _audit_out=audit_rows,
                )
                hold = dict(shield._hyst_state)
            finally:
                shield._hyst_state = original
            mask = env.copy()
            legacy_safety = np.atleast_2d(shield.last_safety_mask).copy()
            legacy_recovery = np.atleast_2d(shield.last_recovery_mask).copy()
            safety = legacy_safety.copy()
            m2_preview = np.zeros_like(env, dtype=bool)
            blocked = np.zeros_like(mask)
            for i in np.flatnonzero(active):
                mask[i], safety[i], blocked[i], emergency = resolve_support(
                    env[i], safety[i], legacy_recovery[i], rows[i]
                )
                m2_preview[i] = [c is not None and not c.blocked for c in rows[i]]
                aid = str(agent_ids[i]) if agent_ids is not None else str(i)
                audit_i = audit_rows[i] if i < len(audit_rows) else None
                self.pending.append((i, aid, emergency, hold.get(aid), rows[i], audit_i))
            self.legacy_visible = np.atleast_2d(visible).copy()
            self.legacy_belief = np.atleast_2d(belief).copy()
            self.legacy_safety = legacy_safety
            self.m2_preview = m2_preview
            self.legacy_recovery = legacy_recovery
            self.support = mask
            self.safety = safety
            self.recovery_blocked = blocked
            self.audit_rows = audit_rows
            if self.mode == "enforce":
                shape = np.shape(env_mask)
                shield.last_safety_mask = safety.reshape(shape)
                shield.last_recovery_blocked_mask = blocked.reshape(shape)
                shield.last_recovery_mask = ~shield.last_recovery_blocked_mask
                return mask.reshape(shape), visible, belief

        shield.last_safety_mask = ones.copy()
        shield.last_recovery_mask = ones.copy()
        shield.last_recovery_blocked_mask = ~ones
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
        for i, aid, emergency, hold, row, audit_i in self.pending:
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
            yield_bucket = classify_action_yield_bucket(
                mode=self.mode,
                raw=raw,
                executed=executed,
                env_row=self.environment[i],
                legacy_safety_row=leg_saf_i,
                m2_preview_row=m2_prev_i,
                support_row=self.support[i],
                emergency=emergency,
                stochastic=stochastic,
            )
            self.counts.update(raw_preview_blocked=int(row[raw].blocked),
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
            self.last.append(dict(
                agent=aid, p=p[i].copy(), q=q[i].copy(), env=self.environment[i].copy(),
                legacy_visible_mask=self.legacy_visible[i].copy(),
                legacy_belief_mask=self.legacy_belief[i].copy(),
                legacy_safety_mask=leg_saf_i,
                m2_preview_mask=m2_prev_i,
                safety=self.safety[i].copy(),
                legacy_recovery_mask=leg_rec_i,
                recovery_mask=~rec_blk_i,
                recovery_blocked=rec_blk_i,
                support=self.support[i].copy(),
                emergency=emergency,
                hold=hold,
                **cls,
                yield_bucket=yield_bucket,
                hyst_prev_tier=int(h_rec["prev_tier"]) if h_rec is not None else None,
                hyst_pre_tier=int(h_rec["pre_tier"]) if h_rec is not None else None,
                hyst_before_tier=int(h_rec["pre_tier"]) if h_rec is not None else None,
                hyst_after_tier=int(h_rec["post_tier"]) if h_rec is not None else None,
                attribution=attribution,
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
