"""Ordered probability projection and unified action-mask application for 7a and 9a policies."""

from __future__ import annotations

import torch

from marl_decision.algos.stubs import ensure_feasible_mask_torch


def ordered_shield_project_logits(
    env_masked_logits: torch.Tensor,
    eff_mask: torch.Tensor,
    *,
    env_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project blocked probabilities onto the nearest safe ordered action without amplifying tail noise.

    Transfers shield-blocked lateral mass ``(lane_left/lane_right -> keep/[mild_decel]/decel/yield_stop)``
    and cascades blocked upper longitudinal mass down:
    - 7-action: ``strong_accel(2) -> accel(1) -> keep(0) -> decel(3) -> yield_stop(4)``
    - 9-action: ``strong_accel(2) -> accel(1) -> mild_accel(7) -> keep(0) -> mild_decel(8) -> decel(3) -> yield_stop(4)``
    using purely functional ops safe for autograd.
    """
    env_feasible = ensure_feasible_mask_torch(env_mask) if env_mask is not None else None
    combined_eff = eff_mask.bool() if env_feasible is None else (env_feasible & eff_mask.bool())
    safe = ensure_feasible_mask_torch(combined_eff, env_mask=env_feasible)
    n_act = int(env_masked_logits.shape[-1])
    if n_act < 5:
        return env_masked_logits.masked_fill(~safe, -1e9)

    probs = torch.softmax(env_masked_logits, dim=-1)
    safe_f = safe.to(probs.dtype)
    not_safe_f = 1.0 - safe_f
    cols = [probs[..., idx] for idx in range(n_act)]
    sf = [safe_f[..., idx] for idx in range(n_act)]
    nf = [not_safe_f[..., idx] for idx in range(n_act)]

    if n_act >= 9:
        # Fine-grained 9-action layout:
        # 0:keep, 1:accel, 2:strong_accel, 3:decel, 4:yield_stop,
        # 5:lane_left, 6:lane_right, 7:mild_accel, 8:mild_decel
        for lc in (5, 6):
            blk_lc = cols[lc] * nf[lc]
            cols[lc] = cols[lc] * sf[lc]
            to_0 = blk_lc * sf[0]
            rem_0 = blk_lc - to_0
            to_8 = rem_0 * sf[8]
            rem_8 = rem_0 - to_8
            to_3 = rem_8 * sf[3]
            rem_3 = rem_8 - to_3
            cols[0] = cols[0] + to_0
            cols[8] = cols[8] + to_8
            cols[3] = cols[3] + to_3
            cols[4] = cols[4] + rem_3

        for src, dst in ((2, 1), (1, 7), (7, 0), (0, 8), (8, 3), (3, 4)):
            moved = cols[src] * nf[src]
            cols[src] = cols[src] * sf[src]
            cols[dst] = cols[dst] + moved
    else:
        for lc in range(5, n_act):
            blk_lc = cols[lc] * nf[lc]
            cols[lc] = cols[lc] * sf[lc]
            to_0 = blk_lc * sf[0]
            rem_0 = blk_lc - to_0
            to_3 = rem_0 * sf[3]
            rem_3 = rem_0 - to_3
            cols[0] = cols[0] + to_0
            cols[3] = cols[3] + to_3
            cols[4] = cols[4] + rem_3

        for src, dst in ((2, 1), (1, 0), (0, 3), (3, 4)):
            moved = cols[src] * nf[src]
            cols[src] = cols[src] * sf[src]
            cols[dst] = cols[dst] + moved

    p_stack = torch.stack(cols, dim=-1)
    p_safe = p_stack * safe_f
    row_sum = p_safe.sum(dim=-1, keepdim=True)
    uniform_fallback = safe_f / safe_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    p_norm = torch.where(row_sum > 1e-8, p_safe / row_sum.clamp_min(1e-8), uniform_fallback)
    return torch.log(p_norm.clamp_min(1e-12)).masked_fill(~safe, -1e9)


def complete_project_logits(env_logits: torch.Tensor, feasible: torch.Tensor) -> torch.Tensor:
    """Total transfer for M2. Callers must explicitly resolve empty intersections.

    Keep each admissible source. Blocked longitudinal sources cascade to weaker
    longitudinal commands, then the closest stronger one, then an allowed lateral
    action. Blocked lateral sources (5/6) redistribute proportionally across
    admissible longitudinal actions (falling back to the chain at keep(0) when
    no longitudinal mass remains) so blocking lane_left/lane_right never dumps
    mass onto keep(0) and flips the greedy longitudinal ranking.
    """
    n = env_logits.shape[-1]
    if n not in (7, 9) or env_logits.shape != feasible.shape:
        raise ValueError("M2 requires matching 7- or 9-action tensors")
    if not feasible.any(dim=-1).all():
        raise ValueError("Empty M2 support requires explicit emergency resolution")
    chain = [2, 1, 7, 0, 8, 3, 4] if n == 9 else [2, 1, 0, 3, 4]
    probs = env_logits.softmax(dim=-1)
    lat_mask = torch.zeros(n, dtype=torch.bool, device=env_logits.device)
    lat_mask[5:7] = True

    priorities = []
    for src in range(n):
        pos = chain.index(src if src in chain else 0)
        order = chain[pos:] + chain[:pos][::-1] + [5, 6]
        priorities.append([src] + [a for a in order if a != src])
    order_t = torch.tensor(priorities, device=env_logits.device)
    first = feasible[..., order_t].long().argmax(-1, keepdim=True)
    dest = order_t.expand(*first.shape[:-1], n).gather(-1, first).squeeze(-1)

    # Zero out blocked lateral sources before ordered scatter so they never dump onto keep(0).
    blocked_lat = lat_mask & ~feasible
    lat_blk_mass = (probs * blocked_lat.to(probs.dtype)).sum(dim=-1, keepdim=True)
    src_probs = probs.masked_fill(blocked_lat, 0.0)
    projected = torch.zeros_like(probs).scatter_add(-1, dest, src_probs)

    # Proportionally redistribute blocked lateral mass over admissible longitudinal actions.
    long_feas = feasible & ~lat_mask
    long_mass = (projected * long_feas.to(probs.dtype)).sum(dim=-1, keepdim=True)
    has_long_mass = long_mass > 1e-12
    long_share = torch.where(
        has_long_mass,
        (projected * long_feas.to(probs.dtype)) / long_mass.clamp_min(1e-12),
        torch.zeros_like(projected),
    )
    # Fallback if no admissible longitudinal mass exists: distribute over feasible actions.
    feas_f = feasible.to(probs.dtype)
    fallback_vec = feas_f / feas_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    has_lat_blk = lat_blk_mass > 0
    redistrib = torch.where(has_long_mass, long_share, fallback_vec)
    projected = torch.where(has_lat_blk, projected + lat_blk_mass * redistrib, projected)
    return projected.clamp_min(torch.finfo(probs.dtype).tiny).log().masked_fill(~feasible, -1e9)


def apply_action_mask_and_projection(
    raw_logits: torch.Tensor,
    *,
    use_action_mask: bool,
    use_ordered_projection: bool,
    m2_mode: str | None = None,
    env_mask: torch.Tensor | None = None,
    shield_mask: torch.Tensor | None = None,
    eff_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified action-masking and ordered-projection path for single-step and sequence forwards.

    Returns ``(masked_logits, raw_argmax, eff_mask, env_masked_logits)``.
    Either ``shield_mask`` (combined with ``env_mask``) or pre-combined ``eff_mask`` may be passed.
    """
    if m2_mode is not None:
        # Never pass M2 through the legacy fallback which may silently add yield_stop.
        if not use_action_mask or env_mask is None or not env_mask.any(-1).all():
            raise ValueError("M2 needs nonempty environment masks")
        env = env_mask.bool()
        nominal = raw_logits.masked_fill(~env, -1e9)
        greedy = nominal.argmax(-1)
        if m2_mode in ("off", "shadow"):
            return nominal, greedy, env, nominal
        support = eff_mask if eff_mask is not None else shield_mask
        if m2_mode != "enforce" or support is None:
            raise ValueError("M2 enforce needs explicit live or saved support")
        feasible = env & support.bool()
        return complete_project_logits(nominal, feasible), greedy, feasible, nominal

    if env_mask is not None and use_action_mask:
        env_feasible = ensure_feasible_mask_torch(env_mask)
        env_masked_logits = raw_logits.masked_fill(~env_feasible, -1e9)
        raw_argmax = env_masked_logits.argmax(dim=-1)
        if eff_mask is not None:
            resolved_eff = ensure_feasible_mask_torch(
                env_feasible & eff_mask.bool(), env_mask=env_feasible
            )
            has_shield_constraint = True
        elif shield_mask is not None:
            resolved_eff = ensure_feasible_mask_torch(
                env_feasible & shield_mask.bool(), env_mask=env_feasible
            )
            has_shield_constraint = True
        else:
            resolved_eff = env_feasible
            has_shield_constraint = False

        if has_shield_constraint and use_ordered_projection:
            if torch.equal(resolved_eff, env_feasible):
                masked_logits = torch.log_softmax(env_masked_logits, dim=-1).masked_fill(
                    ~resolved_eff, -1e9
                )
            else:
                masked_logits = ordered_shield_project_logits(
                    env_masked_logits, resolved_eff, env_mask=env_feasible
                )
        else:
            masked_logits = raw_logits.masked_fill(~resolved_eff, -1e9)
        return masked_logits, raw_argmax, resolved_eff, env_masked_logits

    env_masked_logits = raw_logits
    raw_argmax = raw_logits.argmax(dim=-1)
    if eff_mask is not None and use_action_mask:
        resolved_eff = ensure_feasible_mask_torch(eff_mask)
        if use_ordered_projection:
            masked_logits = ordered_shield_project_logits(env_masked_logits, resolved_eff)
        else:
            masked_logits = raw_logits.masked_fill(~resolved_eff, -1e9)
    elif shield_mask is not None:
        resolved_eff = ensure_feasible_mask_torch(shield_mask.bool())
        if use_ordered_projection:
            masked_logits = ordered_shield_project_logits(env_masked_logits, resolved_eff)
        else:
            masked_logits = raw_logits.masked_fill(~resolved_eff, -1e9)
    else:
        resolved_eff = torch.ones_like(raw_logits, dtype=torch.bool)
        masked_logits = raw_logits
    return masked_logits, raw_argmax, resolved_eff, env_masked_logits
