"""Milestone M3/M4 stub contracts and non-empty action-mask feasibility guards."""

from __future__ import annotations

import numpy as np
import torch


def ensure_feasible_mask_np(
    env_mask: np.ndarray,
    shield_mask: np.ndarray | None = None,
    fallback_order: tuple[int, ...] = (4, 3, 0),
) -> np.ndarray:
    """Combine environment + shield masks while guaranteeing >=1 valid action per row."""
    env_b = np.asarray(env_mask, dtype=bool)
    eff = env_b.copy() if shield_mask is None else (env_b & np.asarray(shield_mask, dtype=bool))
    is_1d = eff.ndim == 1
    if is_1d:
        eff_2d = eff[None, :]
        env_2d = env_b[None, :]
    else:
        eff_2d = eff
        env_2d = env_b

    n_actions = eff_2d.shape[-1]
    empty_rows = ~np.any(eff_2d, axis=-1)
    if np.any(empty_rows):
        for r in np.flatnonzero(empty_rows):
            restored = False
            for idx in fallback_order:
                if 0 <= idx < n_actions and bool(env_2d[r, idx]):
                    eff_2d[r, idx] = True
                    restored = True
                    break
            if not restored:
                valid_env = np.flatnonzero(env_2d[r])
                if valid_env.size > 0:
                    eff_2d[r, int(valid_env[0])] = True
                else:
                    eff_2d[r, int(fallback_order[0] if fallback_order[0] < n_actions else 0)] = True

    return eff_2d[0] if is_1d else eff_2d


def ensure_feasible_mask_torch(
    mask: torch.Tensor,
    fallback_order: tuple[int, ...] = (4, 3, 0),
    *,
    env_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Guarantee at least one True entry along the last axis so Categorical never yields NaN.

    When ``env_mask`` is provided, empty rows match :func:`ensure_feasible_mask_np` priority:
    1. First valid index in ``fallback_order`` that is True in ``env_mask``.
    2. First index that is True in ``env_mask``.
    3. First valid index in ``fallback_order`` (or ``0``) only if ``env_mask`` is all False.
    """
    mask_b = mask.bool()
    empty = ~mask_b.any(dim=-1)
    n_actions = mask_b.shape[-1]
    fb_idx = 0
    for idx in fallback_order:
        if 0 <= idx < n_actions:
            fb_idx = idx
            break
    if env_mask is None:
        if not empty.any():
            return mask_b
        out = mask_b.clone()
        out[..., fb_idx] = torch.where(empty, torch.ones_like(out[..., fb_idx]), out[..., fb_idx])
        return out

    env_b = env_mask.to(device=mask_b.device, dtype=torch.bool).expand_as(mask_b)
    env_any = env_b.any(dim=-1)
    action_idx = torch.arange(n_actions, device=mask_b.device, dtype=torch.long)
    first_env_idx = torch.where(env_b, action_idx, n_actions).argmin(dim=-1)
    default_idx = torch.full(empty.shape, fb_idx, device=mask_b.device, dtype=torch.long)
    chosen_idx = torch.where(env_any, first_env_idx, default_idx)
    for idx in reversed(fallback_order):
        if 0 <= idx < n_actions:
            chosen_idx = torch.where(
                env_b[..., idx],
                torch.full_like(chosen_idx, idx),
                chosen_idx,
            )
    fallback_oh = torch.zeros_like(mask_b).scatter(-1, chosen_idx.unsqueeze(-1), True)
    return mask_b | (fallback_oh & empty.unsqueeze(-1))


class BeliefModuleStub:
    """M3 interface stub: zero-overhead placeholder when ``use_belief=False``."""

    def __init__(self, *, enabled: bool = False, belief_dim: int = 18) -> None:
        if int(belief_dim) not in (18, 24):
            raise ValueError(f"Unsupported belief_dim={belief_dim}; expected 18 or 24.")
        self.enabled = bool(enabled)
        self.belief_dim = int(belief_dim)
        if self.enabled:
            raise NotImplementedError(
                "Milestone M3 (BeliefModule) is not implemented in M1+M2; keep use_belief=False."
            )

    def zero_targets(self, num_agents: int) -> np.ndarray:
        return np.zeros((num_agents, self.belief_dim), dtype=np.float32)


class PreSamplingShieldStub:
    """M4 interface stub: no-op pass-through mask when ``use_shield=False``."""

    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        if self.enabled:
            raise NotImplementedError(
                "Milestone M4 (PreSamplingShield) is not implemented in M1+M2; keep use_shield=False."
            )

    def get_shield_mask(self, env_mask: np.ndarray) -> np.ndarray:
        """Return all-True shield mask of shape ``env_mask.shape``."""
        return np.ones_like(np.asarray(env_mask, dtype=bool), dtype=bool)


class LagrangianMultiplierStub:
    """M4 interface stub: zero dual multiplier placeholder when ``use_lagrangian=False``."""

    def __init__(self, *, enabled: bool = False, lambda_init: float = 0.0) -> None:
        self.enabled = bool(enabled)
        self.value = float(lambda_init)
        if self.enabled:
            raise NotImplementedError(
                "Milestone M4 (Lagrangian constraint) is not implemented in M1+M2; keep use_lagrangian=False."
            )
