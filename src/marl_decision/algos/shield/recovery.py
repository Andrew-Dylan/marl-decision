"""Layer 3 anti-mid-block-parking recovery guard."""

from __future__ import annotations

import numpy as np

from marl_decision.algos.shield.types import (
    ACT_ACCEL,
    ACT_DECEL,
    ACT_KEEP,
    ACT_MILD_DECEL,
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
    )


def apply_midblock_stall_recovery(
    comb_mask: np.ndarray,
    env_2d: np.ndarray,
    midblock_stall_flags: list[bool],
    num_actions: int,
) -> None:
    """Suppress braking/parking when acceleration is safe on a wide-open mid-block road."""
    blk_stall = (
        (ACT_KEEP, ACT_MILD_DECEL, ACT_DECEL, ACT_YIELD_STOP)
        if num_actions >= 9
        else (ACT_KEEP, ACT_DECEL, ACT_YIELD_STOP)
    )
    for i, is_stall in enumerate(midblock_stall_flags):
        if (
            is_stall
            and 0 <= ACT_ACCEL < num_actions
            and bool(comb_mask[i, ACT_ACCEL])
            and bool(env_2d[i, ACT_ACCEL])
        ):
            for a_blk in blk_stall:
                if 0 <= a_blk < num_actions:
                    comb_mask[i, a_blk] = False
