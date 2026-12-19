"""Longitudinal shield-intervention hysteresis (instant escalation, smoothed release)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from marl_decision.algos.shield.types import (
    ACT_ACCEL,
    ACT_DECEL,
    ACT_KEEP,
    ACT_MILD_ACCEL,
    ACT_MILD_DECEL,
    ACT_STRONG_ACCEL,
    ACT_YIELD_STOP,
    block_actions,
)


def longitudinal_tier(mask_row: np.ndarray, num_actions: int) -> int:
    """Classify the strictest active longitudinal restriction tier (0 = open, 4 = yield-only)."""
    if num_actions <= ACT_YIELD_STOP:
        return 0
    if bool(mask_row[ACT_STRONG_ACCEL]):
        return 0
    if bool(mask_row[ACT_ACCEL]) or (num_actions >= 9 and bool(mask_row[ACT_MILD_ACCEL])):
        return 1
    if bool(mask_row[ACT_KEEP]):
        return 2
    if bool(mask_row[ACT_DECEL]) or (num_actions >= 9 and bool(mask_row[ACT_MILD_DECEL])):
        return 3
    return 4


def enforce_longitudinal_tier(mask_row: np.ndarray, tier: int, num_actions: int) -> None:
    """Apply longitudinal restriction ``tier`` in place to ``mask_row``."""
    if tier >= 1:
        block_actions(mask_row, (ACT_STRONG_ACCEL,), num_actions)
    if tier >= 2:
        if num_actions >= 9:
            block_actions(mask_row, (ACT_ACCEL, ACT_MILD_ACCEL), num_actions)
        else:
            block_actions(mask_row, (ACT_ACCEL,), num_actions)
    if tier >= 3:
        block_actions(mask_row, (ACT_KEEP,), num_actions)
    if tier >= 4:
        if num_actions >= 9:
            block_actions(mask_row, (ACT_DECEL, ACT_MILD_DECEL), num_actions)
        else:
            block_actions(mask_row, (ACT_DECEL,), num_actions)


def apply_longitudinal_hysteresis(
    comb_mask: np.ndarray,
    obs_2d: np.ndarray,
    *,
    hyst_state: dict[str, tuple[int, int]],
    hysteresis_steps: int,
    num_actions: int,
    max_speed: float,
    agent_ids: Sequence[str] | None,
    act_2d: np.ndarray | None,
    bel_rows: list[list[float]] | None = None,
    has_front_belief_alert: Callable[[list[float]], bool] | None = None,
    audit_hyst: list[dict[str, Any] | None] | None = None,
) -> None:
    """Escalate immediately on new danger; hold release for ``hysteresis_steps`` while moving."""
    if agent_ids is None or hysteresis_steps <= 0:
        if audit_hyst is not None:
            bsz_a = comb_mask.shape[0]
            for i in range(bsz_a):
                if act_2d is not None and not bool(act_2d[i]):
                    continue
                t = longitudinal_tier(comb_mask[i], num_actions)
                audit_hyst[i] = {
                    "pre_tier": t,
                    "post_tier": t,
                    "prev_tier": 0,
                    "hold_rem_before": 0,
                    "hold_rem_after": 0,
                    "held_reason": None,
                    "actions_blocked": (),
                }
        return

    bsz = comb_mask.shape[0]
    for i in range(bsz):
        if i >= len(agent_ids):
            break
        if act_2d is not None and not bool(act_2d[i]):
            continue
        aid = str(agent_ids[i])
        ego_spd = max(0.0, float(obs_2d[i, 0]) * max_speed)
        ego_in_junc = float(obs_2d[i, 5]) > 0.5
        new_tier = longitudinal_tier(comb_mask[i], num_actions)
        prev_tier, hold_rem = hyst_state.get(aid, (0, 0))
        before_row = comb_mask[i].copy() if audit_hyst is not None else None
        held_reason: str | None = None
        if new_tier >= prev_tier:
            if new_tier > 0:
                hyst_state[aid] = (new_tier, hysteresis_steps)
            else:
                hyst_state[aid] = (0, 0)
        elif ego_spd < 0.25 or (ego_in_junc and ego_spd < 1.5 and new_tier == 0):
            # Avoid 1-step whiplash directly from emergency YIELD_STOP (tier 4) to
            # STRONG_ACCEL (tier 0) while still rolling; step through KEEP (tier 2).
            if prev_tier >= 4 and new_tier == 0 and ego_spd > 0.05:
                enforce_longitudinal_tier(comb_mask[i], 2, num_actions)
                hyst_state[aid] = (2, 0)
                held_reason = "roll_release_step2"
            else:
                hyst_state[aid] = (new_tier, hysteresis_steps if new_tier > 0 else 0)
        elif hold_rem <= 0:
            front_bel_alert = False
            if (
                bel_rows is not None
                and has_front_belief_alert is not None
                and prev_tier >= 2
                and new_tier == 0
                and ego_spd >= 2.5
            ):
                front_bel_alert = has_front_belief_alert(bel_rows[i])
            if front_bel_alert:
                enforce_longitudinal_tier(comb_mask[i], 2, num_actions)
                hyst_state[aid] = (2, 0)
                held_reason = "front_belief_alert"
            else:
                hyst_state[aid] = (new_tier, hysteresis_steps if new_tier > 0 else 0)
        else:
            held_tier = min(prev_tier, 2) if new_tier == 0 else min(prev_tier, max(new_tier, 2))
            if held_tier > new_tier:
                enforce_longitudinal_tier(comb_mask[i], held_tier, num_actions)
                held_reason = "hysteresis_hold"
            hyst_state[aid] = (held_tier, hold_rem - 1)
        if 0 <= ACT_YIELD_STOP < num_actions:
            comb_mask[i, ACT_YIELD_STOP] = True
        if audit_hyst is not None and before_row is not None:
            post_tier = longitudinal_tier(comb_mask[i], num_actions)
            blocked_by_hyst = tuple(
                int(a) for a in range(num_actions) if bool(before_row[a]) and not bool(comb_mask[i, a])
            )
            audit_hyst[i] = {
                "pre_tier": int(new_tier),
                "post_tier": int(post_tier),
                "prev_tier": int(prev_tier),
                "hold_rem_before": int(hold_rem),
                "hold_rem_after": int(hyst_state[aid][1]),
                "held_reason": held_reason,
                "actions_blocked": blocked_by_hyst,
            }
