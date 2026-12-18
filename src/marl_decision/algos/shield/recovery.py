"""Layer 3 anti-mid-block-parking recovery guard."""

from __future__ import annotations

import numpy as np

from marl_decision.algos.shield.types import (
    ACT_ACCEL,
    ACT_DECEL,
    ACT_KEEP,
    ACT_MILD_ACCEL,
    ACT_MILD_DECEL,
    ACT_STRONG_ACCEL,
    ACT_YIELD_STOP,
    EgoShieldContext,
    RiskFlags,
)


def is_midblock_stall_candidate(ctx: EgoShieldContext, flags: RiskFlags) -> bool:
    """Return True when ego is stopped/creeping on a clear mid-block road with no nearby foes."""
    return bool(
        ctx.ego_speed < 1.2
        and not ctx.in_junc
        and ctx.dist_junc > 15.0
        and (ctx.tls_green or ctx.tls_dist > 22.0)
        and not flags.has_close_ahead_veh
        and not flags.has_close_ahead_cyc
        and not flags.has_junc_foe
        and not flags.has_tight_foe
        and not flags.has_cyc_junc_foe
        and not flags.has_cyc_tight_foe
    )


def apply_midblock_stall_recovery(
    safety_mask: np.ndarray,
    env_2d: np.ndarray,
    midblock_stall_flags: list[bool],
    num_actions: int,
) -> np.ndarray:
    """Return boolean ``recovery_blocked_mask`` where Layer 3 suppresses mid-block parking.

    Pure helper: does not mutate ``safety_mask``. Callers compute
    ``comb_mask = safety_mask & ~recovery_blocked_mask``. Recovery never fires on any
    row where the safety mask already restricts a longitudinal action.
    """
    blk_stall = (
        (ACT_KEEP, ACT_MILD_DECEL, ACT_DECEL, ACT_YIELD_STOP)
        if num_actions >= 9
        else (ACT_KEEP, ACT_DECEL, ACT_YIELD_STOP)
    )
    long_actions = (
        (
            ACT_KEEP,
            ACT_MILD_ACCEL,
            ACT_ACCEL,
            ACT_STRONG_ACCEL,
            ACT_MILD_DECEL,
            ACT_DECEL,
            ACT_YIELD_STOP,
        )
        if num_actions >= 9
        else (ACT_KEEP, ACT_ACCEL, ACT_STRONG_ACCEL, ACT_DECEL, ACT_YIELD_STOP)
    )
    recovery_blocked_mask = np.zeros_like(safety_mask, dtype=bool)
    for i, is_stall in enumerate(midblock_stall_flags):
        if not is_stall:
            continue
        if not (0 <= ACT_ACCEL < num_actions and bool(env_2d[i, ACT_ACCEL])):
            continue
        if not all(bool(safety_mask[i, a]) for a in long_actions if 0 <= a < num_actions):
            continue
        for a_blk in blk_stall:
            if 0 <= a_blk < num_actions and bool(safety_mask[i, a_blk]):
                recovery_blocked_mask[i, a_blk] = True
    return recovery_blocked_mask
