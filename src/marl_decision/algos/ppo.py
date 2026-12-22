"""IPPO / MAPPO trainers and deterministic/stochastic checkpoint policy wrapper."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from marl_decision.algos.belief import (
    compute_batch_belief_targets,
    compute_masked_belief_loss,
)
from marl_decision.algos.buffer import RolloutBuffer, compute_step_safety_cost
from marl_decision.algos.config import (
    COMPATIBLE_SCHEMA_VERSIONS,
    SCHEMA_VERSION,
    AlgoConfig,
)
from marl_decision.algos.networks import ActorCriticPolicy, ensure_feasible_mask_torch
from marl_decision.algos.shield import LagrangianMultiplier, PreSamplingShield
from marl_decision.algos.stubs import ensure_feasible_mask_np
from marl_decision.envs.observation import ObservationLayout
from marl_decision.protocol import sample_isolated_training_seed
from marl_decision.provenance import compute_config_hash, get_git_provenance

CHECKPOINT_SCHEMA_VERSION: int = 3


def _compute_shield_imitation_loss(
    env_masked_logits: torch.Tensor,
    target_masks: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    mode: str = "legacy",
    env_masks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute auxiliary shield imitation / M3 safety-internalization NLL loss.

    Modes:
    - ``"off"``: returns exact zero tensor (no auxiliary gradient).
    - ``"legacy"``: ``-log sum_{a in F_eff} p_theta(a | s)`` over ``ensure_feasible(target_masks)``.
    - ``"safety_only"``: ``-log sum_{a in F_safe} p_theta(a | s)`` over pre-emergency
      ``F_safe(s) = E(s) & S(s)``; empty-safe-set (emergency) samples are excluded from
      both loss numerator and denominator with exact zero gradient.
    """
    m = str(mode).strip().lower()
    if m == "off":
        return env_masked_logits.new_zeros(())
    if m == "legacy":
        safe_m = ensure_feasible_mask_torch(target_masks)
        safe_only = env_masked_logits.masked_fill(~safe_m, -1e9)
        nll = (
            torch.logsumexp(env_masked_logits, dim=-1) - torch.logsumexp(safe_only, dim=-1)
        ).clamp_min(0.0)
        if valid_mask is not None:
            vf = valid_mask.float()
            return (nll * vf).sum() / vf.sum().clamp_min(1.0)
        return nll.mean()
    if m != "safety_only":
        raise ValueError(f"Unsupported shield_imitation_mode '{mode}'.")

    safe_m = target_masks.bool()
    if env_masks is not None:
        safe_m = safe_m & env_masks.bool()
    nonempty = safe_m.any(dim=-1)
    eff_valid = nonempty if valid_mask is None else (valid_mask.bool() & nonempty)
    if int(eff_valid.sum().item()) == 0:
        return env_masked_logits.sum() * 0.0

    log_p = torch.log_softmax(env_masked_logits, dim=-1)
    # Substitute all-True ONLY on excluded empty rows before logsumexp so empty rows
    # contribute exact 0.0 value and exact 0.0 gradient without inf/NaN risk.
    safe_for_lse = torch.where(nonempty.unsqueeze(-1), safe_m, torch.ones_like(safe_m))
    safe_log_p = log_p.masked_fill(~safe_for_lse, -1e9)
    nll = (-torch.logsumexp(safe_log_p, dim=-1)).clamp_min(0.0)
    vf = eff_valid.to(nll.dtype)
    return (nll * vf).sum() / vf.sum().clamp_min(1.0)


@torch.no_grad()
def _compute_step_safety_diagnostics(
    env_masked_logits: torch.Tensor,
    diag_safe_masks: torch.Tensor,
    *,
    env_masks: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-step sampling-time ``(raw_unsafe_prob_mass, autonomous_safe_selected, nonempty)``.

    Empty-safe-set entries yield ``NaN`` for ``raw_unsafe_prob_mass`` and ``False`` for
    ``autonomous_safe_selected`` so they are never conflated with valid ``0.0`` entries.
    """
    safe_m = diag_safe_masks.bool()
    if env_masks is not None:
        safe_m = safe_m & env_masks.bool()
    nonempty_t = safe_m.any(dim=-1)
    probs = torch.softmax(env_masked_logits, dim=-1)
    p_safe = (probs * safe_m.to(probs.dtype)).sum(dim=-1).clamp(0.0, 1.0)
    d_unsafe = (1.0 - p_safe).clamp(0.0, 1.0)
    raw_argmax = env_masked_logits.argmax(dim=-1)
    a_safe = safe_m.gather(-1, raw_argmax.unsqueeze(-1)).squeeze(-1) & nonempty_t
    d_unsafe_out = torch.where(
        nonempty_t,
        d_unsafe,
        torch.full_like(d_unsafe, float("nan")),
    )
    return (
        d_unsafe_out.detach().cpu().numpy().astype(np.float32),
        a_safe.detach().cpu().numpy().astype(bool),
        nonempty_t.detach().cpu().numpy().astype(bool),
    )


@torch.no_grad()
def _compute_step_m3_target_divergence(
    env_masked_logits: torch.Tensor,
    diag_safe_masks: torch.Tensor,
    diag_eff_masks: torch.Tensor,
    *,
    env_masks: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-step M3 supervision divergence ``(diverged, recovery_excluded_mass, nonempty)``.

    For each nonempty-safe decision (``F_safe != empty``):
    - ``diverged = 1[F_safe != F_eff]``
    - ``recovery_excluded_mass = sum_{a in F_safe \\ F_eff} p_theta(a | s)``
    Empty-safe-set (emergency) entries yield ``diverged=False`` and ``recovery_excluded_mass=NaN``
    so emergency fallback is counted separately in ``safety_empty_decision_count``.
    """
    safe_m = diag_safe_masks.bool()
    eff_m = diag_eff_masks.bool()
    if env_masks is not None:
        env_b = env_masks.bool()
        safe_m = safe_m & env_b
        eff_m = eff_m & env_b
    nonempty_t = safe_m.any(dim=-1)
    diverged_t = (safe_m != eff_m).any(dim=-1) & nonempty_t
    rec_excl_m = safe_m & (~eff_m)
    probs = torch.softmax(env_masked_logits, dim=-1)
    mr_t = (probs * rec_excl_m.to(probs.dtype)).sum(dim=-1).clamp(0.0, 1.0)
    mr_out = torch.where(
        nonempty_t,
        mr_t,
        torch.full_like(mr_t, float("nan")),
    )
    return (
        diverged_t.detach().cpu().numpy().astype(bool),
        mr_out.detach().cpu().numpy().astype(np.float32),
        nonempty_t.detach().cpu().numpy().astype(bool),
    )


@torch.no_grad()
def _compute_m3_target_divergence_metrics(
    env_masked_logits: torch.Tensor,
    safe_masks: torch.Tensor,
    eff_masks: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    env_masks: torch.Tensor | None = None,
) -> tuple[int, float, int]:
    """Return ``(diverged_count, mr_sum, nonempty_count)`` over valid nonempty-safe steps."""
    safe_m = safe_masks.bool()
    eff_m = eff_masks.bool()
    if env_masks is not None:
        env_b = env_masks.bool()
        safe_m = safe_m & env_b
        eff_m = eff_m & env_b
    nonempty = safe_m.any(dim=-1)
    valid_b = torch.ones_like(nonempty, dtype=torch.bool) if valid_mask is None else valid_mask.bool()
    eff_nonempty = valid_b & nonempty
    ne_cnt = int(eff_nonempty.sum().item())
    if ne_cnt == 0:
        return 0, 0.0, 0
    diverged = eff_nonempty & (safe_m != eff_m).any(dim=-1)
    rec_excl = safe_m & (~eff_m)
    probs = torch.softmax(env_masked_logits, dim=-1)
    mr = (probs * rec_excl.to(probs.dtype)).sum(dim=-1).clamp(0.0, 1.0)
    mr_sum = float((mr * eff_nonempty.to(probs.dtype)).sum().item())
    return int(diverged.sum().item()), mr_sum, ne_cnt


def _resolve_diag_eff_mask_np(
    shield: PreSamplingShield,
    eff_mask_np: np.ndarray,
    env_mask_np: np.ndarray,
    *,
    use_action_mask: bool,
) -> np.ndarray:
    """Resolve diagnostic effective mask ``F_eff`` without mutating execution behavior.

    In M2 ``shadow`` mode, execution ``eff_mask_np`` is unshielded ``env_mask_np``; the real
    shadow effective support already computed by ``M2Runtime`` lives in ``shield.m2.support``.
    In ``enforce`` and legacy shield modes, ``eff_mask_np`` is already the effective mask.
    """
    if getattr(shield.m2, "mode", None) == "shadow" and getattr(shield.m2, "support", None) is not None:
        supp = np.asarray(shield.m2.support, dtype=bool)
        if supp.shape != eff_mask_np.shape:
            supp = supp.reshape(eff_mask_np.shape)
        return (env_mask_np & supp) if use_action_mask else supp
    return np.asarray(eff_mask_np, dtype=bool)


@torch.no_grad()
def _compute_safety_internalization_metrics(
    env_masked_logits: torch.Tensor,
    safe_masks: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    env_masks: torch.Tensor | None = None,
) -> tuple[float, float, int, int]:
    """Return ``(d_unsafe_sum, a_safe_sum, nonempty_count, empty_count)`` over valid steps.

    - ``D_unsafe(s) = 1 - sum_{a in F_safe(s)} p_theta(a | s)``
    - ``A_safe(s) = 1[argmax_a p_theta(a | s) in F_safe(s)]``
    Empty-safe-set samples (``F_safe(s) = empty``) are counted in ``empty_count`` and
    excluded from the ``D_unsafe`` / ``A_safe`` averages.
    """
    safe_m = safe_masks.bool()
    if env_masks is not None:
        safe_m = safe_m & env_masks.bool()
    nonempty = safe_m.any(dim=-1)
    if valid_mask is None:
        valid_b = torch.ones_like(nonempty, dtype=torch.bool)
    else:
        valid_b = valid_mask.bool()
    eff_nonempty = valid_b & nonempty
    eff_empty = valid_b & (~nonempty)
    nonempty_cnt = int(eff_nonempty.sum().item())
    empty_cnt = int(eff_empty.sum().item())
    if nonempty_cnt == 0:
        return 0.0, 0.0, 0, empty_cnt

    probs = torch.softmax(env_masked_logits, dim=-1)
    p_safe = (probs * safe_m.to(probs.dtype)).sum(dim=-1).clamp(0.0, 1.0)
    d_unsafe = (1.0 - p_safe).clamp(0.0, 1.0)
    raw_argmax = env_masked_logits.argmax(dim=-1)
    a_safe = safe_m.gather(-1, raw_argmax.unsqueeze(-1)).squeeze(-1)

    ne_f = eff_nonempty.to(probs.dtype)
    d_unsafe_sum = float((d_unsafe * ne_f).sum().item())
    a_safe_sum = float((a_safe.to(probs.dtype) * ne_f).sum().item())
    return d_unsafe_sum, a_safe_sum, nonempty_cnt, empty_cnt


def _summarize_ratio_deviations(
    ratios: np.ndarray,
    *,
    clip_eps: float,
    outlier_tol: float = 1e-2,
) -> dict[str, float]:
    """Summarize pre-update importance-ratio deviations from 1.0 (fail-closed on NaN/Inf)."""
    arr = np.asarray(ratios, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {
            "valid_decisions": 0.0,
            "non_finite_count": 0.0,
            "init_ratio_max_dev": 0.0,
            "init_ratio_mean_dev": 0.0,
            "init_ratio_p99_dev": 0.0,
            "init_ratio_outlier_fraction": 0.0,
            "min_ratio": 1.0,
            "max_ratio": 1.0,
            "outside_clip_count": 0.0,
        }
    finite_mask = np.isfinite(arr)
    non_finite = int(np.sum(~finite_mask))
    if non_finite > 0:
        safe_dev = np.abs(np.where(finite_mask, arr, 1.0) - 1.0)
        outlier_mask = (~finite_mask) | (safe_dev > float(outlier_tol))
        clip_mask = (~finite_mask) | (safe_dev > float(clip_eps))
        return {
            "valid_decisions": float(arr.size),
            "non_finite_count": float(non_finite),
            "init_ratio_max_dev": float("inf"),
            "init_ratio_mean_dev": float("inf"),
            "init_ratio_p99_dev": float("inf"),
            "init_ratio_outlier_fraction": float(np.mean(outlier_mask)),
            "min_ratio": float("nan"),
            "max_ratio": float("nan"),
            "outside_clip_count": float(np.sum(clip_mask)),
        }
    dev = np.abs(arr - 1.0)
    return {
        "valid_decisions": float(arr.size),
        "non_finite_count": 0.0,
        "init_ratio_max_dev": float(np.max(dev)),
        "init_ratio_mean_dev": float(np.mean(dev)),
        "init_ratio_p99_dev": float(np.quantile(dev, 0.99)),
        "init_ratio_outlier_fraction": float(np.mean(dev > float(outlier_tol))),
        "min_ratio": float(np.min(arr)),
        "max_ratio": float(np.max(arr)),
        "outside_clip_count": float(np.sum(dev > float(clip_eps))),
    }


def _assert_finite_policy_grads(
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> None:
    """Verify all non-None policy gradients are finite before ``optimizer.step()``."""
    for name, p in policy.named_parameters():
        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(
                f"Non-finite gradient detected in parameter '{name}' before optimizer.step()."
            )


def _validate_ckpt_schema(ckpt_schema: str, algo_cfg: AlgoConfig) -> str:
    """Validate checkpoint schema compatibility across M1/M2 (v1.0) and M3/M4 (v2.0)."""
    if ckpt_schema not in COMPATIBLE_SCHEMA_VERSIONS:
        raise ValueError(
            f"Checkpoint schema_version mismatch: got '{ckpt_schema}', expected one of {sorted(COMPATIBLE_SCHEMA_VERSIONS)}."
        )
    if ckpt_schema == "mdp_v2_1.0" and (algo_cfg.use_belief or algo_cfg.use_lagrangian):
        raise ValueError(
            "Legacy mdp_v2_1.0 checkpoint predates M3/M4 belief/cost_critic modules."
        )
    return ckpt_schema


def _checkpoint_layout(ckpt: Mapping[str, Any]) -> ObservationLayout:
    meta = ckpt["env_meta"]
    if int(ckpt.get("checkpoint_schema_version", 1)) >= 3 and "obs_version" not in meta:
        raise ValueError("Missing obs_version in versioned checkpoint")
    return ObservationLayout.from_checkpoint(meta)


def _shield_input(
    actor_obs: np.ndarray,
    shield_obs: np.ndarray | None,
    layout: ObservationLayout,
    *,
    enabled: bool,
) -> np.ndarray:
    """Never silently substitute reordered actor slots for an independent shield input."""
    if not enabled or layout.shared:
        return actor_obs
    expected = (*actor_obs.shape[:-1], layout.shield_obs_dim)
    if shield_obs is None or np.shape(shield_obs) != expected:
        raise ValueError(f"{layout.obs_version} requires shield_obs of shape {expected}, got {np.shape(shield_obs)}")
    return np.asarray(shield_obs, dtype=np.float32)


class CheckpointPolicy:
    """Inference wrapper for trained IPPO/MAPPO checkpoints (MLP, GRU, EntityAttn-GRU, M3+M4)."""

    name: str = "checkpoint"
    control_mode: str = "rl"

    def __init__(
        self,
        *,
        policy: ActorCriticPolicy,
        algo_cfg: AlgoConfig,
        obs_dim: int,
        state_dim: int,
        num_actions: int,
        ego_dim: int,
        max_cyclists: int,
        max_vehicles: int,
        obs_layout: ObservationLayout | None = None,
        schema_version: str = SCHEMA_VERSION,
        stochastic: bool = False,
        device: str = "cpu",
        shield_state: Mapping[str, Any] | None = None,
    ) -> None:
        self.policy = policy.to(device)
        self.policy.eval()
        self.algo_cfg = algo_cfg
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.ego_dim = int(ego_dim)
        self.max_cyclists = int(max_cyclists)
        self.max_vehicles = int(max_vehicles)
        dims = (self.obs_dim, self.ego_dim, self.max_cyclists, self.max_vehicles)
        self.obs_layout = obs_layout or ObservationLayout.legacy(*dims)
        if dims != self.obs_layout.actor_dimensions:
            raise ValueError("Actor dimensions do not match obs_layout")
        self.schema_version = str(schema_version)
        self.stochastic = bool(stochastic)
        self.device = torch.device(device)
        self.shield = PreSamplingShield(
            algo_cfg,
            obs_dim=self.obs_layout.shield_obs_dim,
            num_actions=self.num_actions,
            ego_dim=self.obs_layout.shield_ego_dim,
            max_cyclists=self.obs_layout.shield_max_cyclists,
            max_vehicles=self.max_vehicles,
        )
        if shield_state is not None:
            self.shield.load_state_dict(shield_state, restore_calibration_history=False)
        self._runtime_layout = self.obs_layout
        self._rnn_states: dict[str, torch.Tensor] = {}
        self._ep_active_decisions: int = 0
        self._ep_shield_interventions: int = 0
        self._ep_safety_blocked: int = 0
        self._ep_recovery_blocked: int = 0
        self._ep_det_action_changed: int = 0
        self._ep_safety_changed: int = 0
        self._ep_recovery_changed: int = 0
        self._ep_admissible_action_changed: int = 0
        self._ep_vis_shield_triggers: int = 0
        self._ep_bel_shield_triggers: int = 0
        self._ep_safety_nonempty_decisions: int = 0
        self._ep_safety_empty_decisions: int = 0
        self._ep_raw_unsafe_prob_mass_sum: float = 0.0
        self._ep_autonomous_safe_selected: int = 0
        self._ep_m3_target_diverged: int = 0
        self._ep_recovery_excluded_prob_mass_sum: float = 0.0

    @classmethod
    def from_path(
        cls,
        checkpoint_path: str | Path,
        *,
        stochastic: bool = False,
        device: str = "cpu",
        shield_motor_vehicle_gating: bool | None = None,
        use_shield: bool | None = None,
    ) -> CheckpointPolicy:
        """Load and validate a saved ``.pt`` checkpoint."""
        ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
        algo_cfg = AlgoConfig.from_dict(ckpt["algo_config"])
        if shield_motor_vehicle_gating is not None:
            algo_cfg.shield_motor_vehicle_gating = bool(shield_motor_vehicle_gating)
        if use_shield is not None:
            algo_cfg.use_shield = bool(use_shield)
        ckpt_schema = _validate_ckpt_schema(str(ckpt.get("schema_version", "")), algo_cfg)
        env_meta = ckpt["env_meta"]
        obs_dim = int(env_meta["obs_dim"])
        state_dim = int(env_meta["state_dim"])
        num_actions = int(env_meta["num_actions"])
        ego_dim = int(env_meta.get("ego_dim", 11))
        max_cyclists = int(env_meta.get("max_cyclists", 4))
        max_vehicles = int(env_meta.get("max_vehicles", 5))

        net = ActorCriticPolicy(
            obs_dim=obs_dim,
            state_dim=state_dim,
            num_actions=num_actions,
            algo_cfg=algo_cfg,
            ego_dim=ego_dim,
            max_cyclists=max_cyclists,
            max_vehicles=max_vehicles,
        )
        net.load_state_dict(ckpt["model_state_dict"])
        return cls(
            policy=net,
            algo_cfg=algo_cfg,
            obs_dim=obs_dim,
            state_dim=state_dim,
            num_actions=num_actions,
            ego_dim=ego_dim,
            max_cyclists=max_cyclists,
            max_vehicles=max_vehicles,
            schema_version=ckpt_schema,
            obs_layout=_checkpoint_layout(ckpt),
            stochastic=stochastic,
            device=device,
            shield_state=ckpt.get("shield_state"),
        )

    def configure_env(self, env: Any, *, allow_slot_order_change: bool = False) -> None:
        """Switch env to ``rl`` mode and strictly verify observation/action dimensions."""
        if hasattr(env, "set_control_mode"):
            env.set_control_mode("rl")
        elif hasattr(env, "control_mode"):
            env.control_mode = "rl"

        env_obs_dim = int(env.obs_builder.obs_dim)
        env_state_dim = int(env.obs_builder.state_dim)
        env_num_actions = int(env.num_actions)
        if env_obs_dim != self.obs_dim:
            raise ValueError(
                f"Checkpoint obs_dim={self.obs_dim} does not match env obs_dim={env_obs_dim}."
            )
        if env_num_actions != self.num_actions:
            raise ValueError(
                f"Checkpoint num_actions={self.num_actions} does not match env num_actions={env_num_actions}."
            )
        if self.algo_cfg.centralized_critic and env_state_dim != self.state_dim:
            raise ValueError(
                f"Checkpoint state_dim={self.state_dim} does not match env state_dim={env_state_dim}."
            )
        if self.algo_cfg.use_entity_attn:
            if (
                int(env.obs_builder.ego_dim) != self.ego_dim
                or int(env.obs_config.max_cyclists) != self.max_cyclists
                or int(env.obs_config.max_vehicles) != self.max_vehicles
            ):
                raise ValueError(
                    "EntityAttn slot layout mismatch between checkpoint and environment config."
                )

        layout = env.obs_builder.obs_layout
        self.obs_layout.check_compatible(layout, allow_slot_order_change=allow_slot_order_change)
        self._runtime_layout = layout
        self.shield.m2.configure(
            getattr(env, "m2_mode", None),
            self.policy,
            self.shield.enabled,
            m2_config=getattr(env, "m2", None),
        )
        self.shield.max_speed = float(getattr(env, "max_speed", self.shield.max_speed))
        self.shield.perception_range = float(env.obs_config.perception_range)
        self.shield.ttc_horizon = float(env.obs_config.ttc_horizon)

    def reset(self, seed: int | None = None) -> None:
        """Clear recurrent hidden states and episode shield statistics."""
        if seed is not None:
            torch.manual_seed(int(seed))
        self._rnn_states.clear()
        self.shield.reset_hysteresis()
        self.shield.m2.reset_stats()
        self._ep_active_decisions = 0
        self._ep_shield_interventions = 0
        self._ep_safety_blocked = 0
        self._ep_recovery_blocked = 0
        self._ep_det_action_changed = 0
        self._ep_safety_changed = 0
        self._ep_recovery_changed = 0
        self._ep_admissible_action_changed = 0
        self._ep_vis_shield_triggers = 0
        self._ep_bel_shield_triggers = 0
        self._ep_safety_nonempty_decisions = 0
        self._ep_safety_empty_decisions = 0
        self._ep_raw_unsafe_prob_mass_sum = 0.0
        self._ep_autonomous_safe_selected = 0
        self._ep_m3_target_diverged = 0
        self._ep_recovery_excluded_prob_mass_sum = 0.0

    def get_episode_shield_stats(self) -> dict[str, float | int | bool | None]:
        """Return per-episode shield intervention rates and exact raw decision counts."""
        denom = float(max(self._ep_active_decisions, 1))
        has_dec = self._ep_active_decisions > 0
        has_safe_dec = self._ep_safety_nonempty_decisions > 0
        diag_avail = (self._ep_safety_nonempty_decisions + self._ep_safety_empty_decisions) > 0
        nominal_blocked = (
            float(self._ep_shield_interventions) / denom if has_dec else 0.0
        )
        has_div = self._ep_m3_target_diverged > 0
        return {
            "shield_intervention_rate": nominal_blocked,
            "nominal_action_blocked_rate": nominal_blocked,
            "safety_intervention_rate": (
                float(self._ep_safety_blocked) / denom if has_dec else 0.0
            ),
            "recovery_override_rate": (
                float(self._ep_recovery_blocked) / denom if has_dec else 0.0
            ),
            "deterministic_action_changed_rate": (
                float(self._ep_det_action_changed) / denom if has_dec else 0.0
            ),
            "safety_action_changed_rate": (
                float(self._ep_safety_changed) / denom if has_dec else 0.0
            ),
            "recovery_action_changed_rate": (
                float(self._ep_recovery_changed) / denom if has_dec else 0.0
            ),
            "admissible_action_changed_rate": (
                float(self._ep_admissible_action_changed) / denom if has_dec else 0.0
            ),
            "visible_shield_rate": (
                float(self._ep_vis_shield_triggers) / denom if has_dec else 0.0
            ),
            "belief_shield_rate": (
                float(self._ep_bel_shield_triggers) / denom if has_dec else 0.0
            ),
            "safety_diag_available": bool(diag_avail),
            "raw_unsafe_prob_mass": (
                float(self._ep_raw_unsafe_prob_mass_sum) / float(self._ep_safety_nonempty_decisions)
                if has_safe_dec
                else None
            ),
            "autonomous_safe_selection_rate": (
                float(self._ep_autonomous_safe_selected) / float(self._ep_safety_nonempty_decisions)
                if has_safe_dec
                else None
            ),
            "m3_target_divergence_count": int(self._ep_m3_target_diverged),
            "m3_target_divergence_rate": (
                float(self._ep_m3_target_diverged) / float(self._ep_safety_nonempty_decisions)
                if has_safe_dec
                else None
            ),
            "recovery_excluded_prob_mass": (
                float(self._ep_recovery_excluded_prob_mass_sum)
                / float(self._ep_safety_nonempty_decisions)
                if has_safe_dec
                else None
            ),
            "recovery_excluded_prob_mass_on_divergent": (
                float(self._ep_recovery_excluded_prob_mass_sum) / float(self._ep_m3_target_diverged)
                if has_div
                else None
            ),
            "active_decision_count": int(self._ep_active_decisions),
            "nominal_blocked_count": int(self._ep_shield_interventions),
            "safety_blocked_count": int(self._ep_safety_blocked),
            "recovery_blocked_count": int(self._ep_recovery_blocked),
            "decision_changed_count": int(self._ep_det_action_changed),
            "safety_changed_count": int(self._ep_safety_changed),
            "recovery_changed_count": int(self._ep_recovery_changed),
            "admissible_changed_count": int(self._ep_admissible_action_changed),
            "safety_nonempty_decision_count": int(self._ep_safety_nonempty_decisions),
            "safety_empty_decision_count": int(self._ep_safety_empty_decisions),
        }

    def _step_internal(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray | None = None,
        *,
        agent_id: str = "default",
        shield_obs: np.ndarray | None = None,
        m2: tuple | None = None,
        cyclist_evidence: tuple | None = None,
        snapshot_time: float | None = None,
        active: bool = True,
        return_xai: bool = False,
        action_names: Sequence[str] | None = None,
    ) -> tuple[int, dict[str, Any] | None]:
        if not active:
            self._rnn_states[agent_id] = self.policy.init_rnn_state(1, self.device)[0]
            if action_mask is not None:
                eff = ensure_feasible_mask_np(action_mask)
                act = int(np.flatnonzero(eff)[0])
            else:
                eff = np.ones((self.num_actions,), dtype=bool)
                act = 0
            if not return_xai:
                return act, None
            return act, {
                "active": False,
                "action": act,
                "chosen_action": act,
                "shield_intervened": False,
                "trigger_reason": "inactive",
                "effective_mask": eff.tolist(),
            }

        rnn_in = self._rnn_states.get(agent_id)
        if rnn_in is None:
            rnn_in = self.policy.init_rnn_state(1, self.device)[0]

        obs_np = np.asarray(obs, dtype=np.float32)
        env_mask_np = (
            np.ones((self.num_actions,), dtype=bool)
            if action_mask is None
            else np.asarray(action_mask, dtype=bool)
        )
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        feat_t, next_rnn_t, b_logits_t, attn_t = self.policy.encode_actor_step(
            obs_t,
            rnn_in.unsqueeze(0),
            return_attn=return_xai,
        )
        belief_probs_np = (
            torch.sigmoid(b_logits_t[0]).cpu().numpy() if b_logits_t is not None else None
        )
        mask_info = self.shield.evaluate_masks_detailed(
            _shield_input(obs_np, shield_obs, self._runtime_layout, enabled=self.shield.enabled),
            env_mask_np,
            belief_probs=belief_probs_np,
            agent_ids=(agent_id,),
            candidates=[m2],
            cyclist_evidence=[cyclist_evidence] if cyclist_evidence is not None else None,
            snapshot_times=[snapshot_time] if snapshot_time is not None else None,
        )
        shield_mask_np = mask_info["shield_mask"]
        vis_mask_np = mask_info["visible_shield_mask"]
        bel_mask_np = mask_info["belief_shield_mask"]
        safety_mask_np = mask_info["safety_mask"]
        recovery_mask_np = mask_info["recovery_mask"]
        recovery_blocked_np = mask_info["recovery_blocked_mask"]
        diag_avail = bool(mask_info.get("safety_diag_available", False))
        diag_safety_mask_np = mask_info.get("diag_safety_mask")
        env_mask_t = torch.as_tensor(env_mask_np, dtype=torch.bool, device=self.device).unsqueeze(0)
        shield_mask_t = (
            torch.as_tensor(shield_mask_np, dtype=torch.bool, device=self.device).unsqueeze(0)
            if self.shield.enabled
            else None
        )
        masked_logits_t, raw_argmax_t, eff_mask_t, env_masked_logits_t = (
            self.policy.logits_from_features(
                feat_t,
                b_logits_t,
                env_mask=env_mask_t,
                shield_mask=shield_mask_t,
            )
        )
        self._rnn_states[agent_id] = next_rnn_t[0].detach()
        det_shielded_act = int(masked_logits_t.argmax(dim=-1).item())
        if self.stochastic:
            action = int(Categorical(logits=masked_logits_t).sample().item())
        else:
            action = det_shielded_act

        self.shield.m2.record(env_masked_logits_t, [action], stochastic=self.stochastic)
        raw_act = int(raw_argmax_t[0].item())
        intervened = bool(self.shield.enabled and (not bool(shield_mask_np[raw_act])))
        safety_blocked = bool(intervened and (not bool(safety_mask_np[raw_act])))
        recovery_blocked = bool(intervened and bool(recovery_blocked_np[raw_act]))
        det_changed = bool(self.shield.enabled and (det_shielded_act != raw_act))
        safety_changed = bool(det_changed and safety_blocked)
        recovery_changed = bool(det_changed and recovery_blocked)
        admissible_changed = bool(det_changed and (not intervened))
        vis_trig = bool(self.shield.enabled and (not bool(vis_mask_np[raw_act])))
        bel_trig = bool(self.shield.enabled and (not bool(bel_mask_np[raw_act])))

        self._ep_active_decisions += 1
        if intervened:
            self._ep_shield_interventions += 1
        if safety_blocked:
            self._ep_safety_blocked += 1
        if recovery_blocked:
            self._ep_recovery_blocked += 1
        if det_changed:
            self._ep_det_action_changed += 1
        if safety_changed:
            self._ep_safety_changed += 1
        if recovery_changed:
            self._ep_recovery_changed += 1
        if admissible_changed:
            self._ep_admissible_action_changed += 1
        if vis_trig:
            self._ep_vis_shield_triggers += 1
        if bel_trig:
            self._ep_bel_shield_triggers += 1

        raw_probs_np = torch.softmax(env_masked_logits_t[0], dim=-1).cpu().numpy()
        eff_mask_np = eff_mask_t[0].cpu().numpy().astype(bool)
        diag_eff_mask_np = _resolve_diag_eff_mask_np(
            self.shield,
            eff_mask_np,
            env_mask_np,
            use_action_mask=bool(self.algo_cfg.use_action_mask),
        )
        safe_feas_np: np.ndarray | None
        m3_target_div_val: bool | None
        rec_excl_mass_val: float | None
        if diag_avail and diag_safety_mask_np is not None:
            safe_feas_np = (
                (env_mask_np & np.asarray(diag_safety_mask_np, dtype=bool))
                if self.algo_cfg.use_action_mask
                else np.asarray(diag_safety_mask_np, dtype=bool)
            )
            if bool(safe_feas_np.any()):
                raw_unsafe_mass_val: float | None = float(
                    np.clip(1.0 - float(raw_probs_np[safe_feas_np].sum()), 0.0, 1.0)
                )
                auto_safe_val: bool | None = bool(safe_feas_np[raw_act])
                m3_target_div_val = bool(np.any(safe_feas_np != diag_eff_mask_np))
                rec_excl_mask_np = safe_feas_np & (~diag_eff_mask_np)
                rec_excl_mass_val = float(
                    np.clip(float(raw_probs_np[rec_excl_mask_np].sum()), 0.0, 1.0)
                )
                self._ep_safety_nonempty_decisions += 1
                self._ep_raw_unsafe_prob_mass_sum += raw_unsafe_mass_val
                if auto_safe_val:
                    self._ep_autonomous_safe_selected += 1
                if m3_target_div_val:
                    self._ep_m3_target_diverged += 1
                self._ep_recovery_excluded_prob_mass_sum += rec_excl_mass_val
            else:
                raw_unsafe_mass_val = None
                auto_safe_val = None
                m3_target_div_val = None
                rec_excl_mass_val = None
                self._ep_safety_empty_decisions += 1
        else:
            safe_feas_np = None
            raw_unsafe_mass_val = None
            auto_safe_val = None
            m3_target_div_val = None
            rec_excl_mass_val = None

        if not return_xai:
            return action, None
        if vis_trig and bel_trig:
            reason = "both"
        elif vis_trig:
            reason = "visible_kinematic"
        elif bel_trig:
            reason = "conformal_belief"
        elif recovery_blocked:
            reason = "midblock_recovery"
        elif intervened:
            reason = "shield_other"
        else:
            reason = "none"

        names = list(action_names) if action_names is not None else [str(i) for i in range(self.num_actions)]
        xai = {
            "active": True,
            "action": action,
            "chosen_action": action,
            "chosen_action_name": names[action] if 0 <= action < len(names) else str(action),
            "unshielded_argmax": raw_act,
            "unshielded_argmax_name": names[raw_act] if 0 <= raw_act < len(names) else str(raw_act),
            "deterministic_shielded_argmax": det_shielded_act,
            "shield_intervened": intervened,
            "nominal_action_blocked": intervened,
            "safety_blocked": safety_blocked,
            "recovery_blocked": recovery_blocked,
            "deterministic_action_changed": det_changed,
            "safety_action_changed": safety_changed,
            "recovery_action_changed": recovery_changed,
            "admissible_action_changed": admissible_changed,
            "trigger_reason": reason,
            "attn_weights": (
                attn_t[0].cpu().numpy().tolist() if attn_t is not None else None
            ),
            "belief_probs": (
                belief_probs_np.tolist() if belief_probs_np is not None else None
            ),
            "region_max_probs": (
                self.shield.region_max_probs(belief_probs_np)
                if belief_probs_np is not None
                else None
            ),
            "shield_tau0_by_region": dict(self.shield.tau0_by_region),
            "shield_tau1_by_region": dict(self.shield.tau1_by_region),
            "env_mask": env_mask_np.astype(bool).tolist(),
            "visible_shield_mask": vis_mask_np.astype(bool).tolist(),
            "belief_shield_mask": bel_mask_np.astype(bool).tolist(),
            "safety_mask": safety_mask_np.astype(bool).tolist(),
            "recovery_mask": recovery_mask_np.astype(bool).tolist(),
            "safety_diag_available": bool(diag_avail and diag_safety_mask_np is not None),
            "diag_safety_mask": (
                np.asarray(diag_safety_mask_np, dtype=bool).tolist()
                if (diag_avail and diag_safety_mask_np is not None)
                else None
            ),
            "diag_safe_feasible_mask": (
                safe_feas_np.astype(bool).tolist() if safe_feas_np is not None else None
            ),
            "safe_feasible_mask": (
                safe_feas_np.astype(bool).tolist() if safe_feas_np is not None else None
            ),
            "shield_mask": shield_mask_np.astype(bool).tolist(),
            "effective_mask": eff_mask_np.astype(bool).tolist(),
            "raw_unsafe_prob_mass": raw_unsafe_mass_val,
            "autonomous_safe_selected": auto_safe_val,
            "m3_target_diverged": m3_target_div_val,
            "recovery_excluded_prob_mass": rec_excl_mass_val,
            "raw_policy_probs": raw_probs_np.tolist(),
            "shielded_policy_probs": torch.softmax(masked_logits_t[0], dim=-1).cpu().numpy().tolist(),
        }
        if self.shield.m2.mode:
            xai["m2_mode"] = self.shield.m2.mode
            xai["m2_trace"] = next(self.shield.m2.trace(), None)
        return action, xai

    @torch.no_grad()
    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray | None = None,
        *,
        agent_id: str = "default",
        shield_obs: np.ndarray | None = None,
        m2: tuple | None = None,
        cyclist_evidence: tuple | None = None,
        snapshot_time: float | None = None,
        active: bool = True,
    ) -> int:
        action, _ = self._step_internal(
            obs,
            action_mask,
            agent_id=agent_id,
            shield_obs=shield_obs,
            m2=m2,
            cyclist_evidence=cyclist_evidence,
            snapshot_time=snapshot_time,
            active=active,
            return_xai=False,
        )
        return action

    @torch.no_grad()
    def explain_step(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray | None = None,
        *,
        agent_id: str = "default",
        shield_obs: np.ndarray | None = None,
        m2: tuple | None = None,
        cyclist_evidence: tuple | None = None,
        snapshot_time: float | None = None,
        active: bool = True,
        action_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Select action while returning full ante-hoc XAI trace (attention, belief, masks)."""
        _, xai = self._step_internal(
            obs,
            action_mask,
            agent_id=agent_id,
            shield_obs=shield_obs,
            m2=m2,
            cyclist_evidence=cyclist_evidence,
            snapshot_time=snapshot_time,
            active=active,
            return_xai=True,
            action_names=action_names,
        )
        assert xai is not None
        return xai

    @torch.no_grad()
    def select_actions(
        self,
        observations: Mapping[str, np.ndarray],
        infos: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, int]:
        actions: dict[str, int] = {aid: 0 for aid in observations}
        active_aids: list[str] = []
        active_obs_list: list[np.ndarray] = []
        active_mask_list: list[np.ndarray] = []
        shield_rows: list[np.ndarray] = []
        active_rnn_list: list[torch.Tensor] = []

        for aid, obs in observations.items():
            info = infos.get(aid, {}) if infos is not None else {}
            mask = info.get("action_mask")
            active = bool(info.get("active", True))
            if not active:
                self._rnn_states[aid] = self.policy.init_rnn_state(1, self.device)[0]
                if mask is not None:
                    eff = ensure_feasible_mask_np(mask)
                    actions[aid] = int(np.flatnonzero(eff)[0])
                else:
                    actions[aid] = 0
                continue

            active_aids.append(aid)
            active_obs_list.append(np.asarray(obs, dtype=np.float32))
            if self.shield.enabled and not self._runtime_layout.shared:
                shield_rows.append(_shield_input(
                    active_obs_list[-1], info.get("shield_obs"), self._runtime_layout, enabled=True
                ))
            active_mask_list.append(
                np.ones((self.num_actions,), dtype=bool)
                if mask is None
                else np.asarray(mask, dtype=bool)
            )
            rnn_in = self._rnn_states.get(aid)
            if rnn_in is None:
                rnn_in = self.policy.init_rnn_state(1, self.device)[0]
            active_rnn_list.append(rnn_in)

        k = len(active_aids)
        if k == 0:
            self.shield.m2.last = []
            return actions

        obs_batch_np = np.stack(active_obs_list, axis=0)
        env_mask_batch_np = np.stack(active_mask_list, axis=0)
        obs_t = torch.as_tensor(obs_batch_np, dtype=torch.float32, device=self.device)
        rnn_t = torch.stack(active_rnn_list, dim=0)

        feat_t, next_rnn_t, b_logits_t, _ = self.policy.encode_actor_step(
            obs_t,
            rnn_t,
            return_attn=False,
        )
        belief_probs_np = (
            torch.sigmoid(b_logits_t).cpu().numpy() if b_logits_t is not None else None
        )
        mask_info = self.shield.evaluate_masks_detailed(
            np.stack(shield_rows) if shield_rows else obs_batch_np,
            env_mask_batch_np,
            belief_probs=belief_probs_np,
            agent_ids=active_aids,
            candidates=[(infos or {}).get(a, {}).get("m2") for a in active_aids] if self.shield.m2.mode else None,
            cyclist_evidence=(
                [(infos or {}).get(a, {}).get("cyclist_evidence") for a in active_aids]
                if self.shield.m2.mode
                else None
            ),
            snapshot_times=(
                [(infos or {}).get(a, {}).get("snapshot_time") for a in active_aids]
                if self.shield.m2.mode
                else None
            ),
        )
        shield_mask_np = mask_info["shield_mask"]
        vis_mask_np = mask_info["visible_shield_mask"]
        bel_mask_np = mask_info["belief_shield_mask"]
        safety_mask_np = mask_info["safety_mask"]
        recovery_blocked_np = mask_info["recovery_blocked_mask"]
        diag_avail_batch = bool(mask_info.get("safety_diag_available", False))
        diag_safety_mask_batch = mask_info.get("diag_safety_mask")
        env_mask_t = torch.as_tensor(env_mask_batch_np, dtype=torch.bool, device=self.device)
        shield_mask_t = (
            torch.as_tensor(shield_mask_np, dtype=torch.bool, device=self.device)
            if self.shield.enabled
            else None
        )
        masked_logits_t, raw_argmax_t, eff_mask_batch_t, env_logits_t = self.policy.logits_from_features(
            feat_t,
            b_logits_t,
            env_mask=env_mask_t,
            shield_mask=shield_mask_t,
        )

        next_rnn_det = next_rnn_t.detach()
        for idx, aid in enumerate(active_aids):
            self._rnn_states[aid] = next_rnn_det[idx]

        det_acts_arr = masked_logits_t.argmax(dim=-1).cpu().numpy()
        if self.stochastic:
            acts_arr = Categorical(logits=masked_logits_t).sample().cpu().numpy()
        else:
            acts_arr = det_acts_arr
        self.shield.m2.record(env_logits_t, acts_arr, stochastic=self.stochastic)
        raw_acts_arr = raw_argmax_t.cpu().numpy()

        self._ep_active_decisions += k
        if self.shield.enabled:
            row_idx = np.arange(k)
            nominal_blocked = ~shield_mask_np[row_idx, raw_acts_arr]
            safety_blocked = nominal_blocked & (~safety_mask_np[row_idx, raw_acts_arr])
            recovery_blocked = nominal_blocked & recovery_blocked_np[row_idx, raw_acts_arr]
            det_changed = det_acts_arr != raw_acts_arr
            safety_changed = det_changed & safety_blocked
            recovery_changed = det_changed & recovery_blocked
            admissible_changed = det_changed & (~nominal_blocked)
            self._ep_shield_interventions += int(np.sum(nominal_blocked))
            self._ep_safety_blocked += int(np.sum(safety_blocked))
            self._ep_recovery_blocked += int(np.sum(recovery_blocked))
            self._ep_det_action_changed += int(np.sum(det_changed))
            self._ep_safety_changed += int(np.sum(safety_changed))
            self._ep_recovery_changed += int(np.sum(recovery_changed))
            self._ep_admissible_action_changed += int(np.sum(admissible_changed))
            self._ep_vis_shield_triggers += int(
                np.sum(~vis_mask_np[row_idx, raw_acts_arr])
            )
            self._ep_bel_shield_triggers += int(
                np.sum(~bel_mask_np[row_idx, raw_acts_arr])
            )
        if diag_avail_batch and diag_safety_mask_batch is not None:
            diag_saf_t = torch.as_tensor(diag_safety_mask_batch, dtype=torch.bool, device=self.device)
            if diag_saf_t.shape != env_mask_t.shape:
                diag_saf_t = diag_saf_t.reshape(env_mask_t.shape)
            safe_feas_batch_t = (
                (env_mask_t & diag_saf_t) if self.algo_cfg.use_action_mask else diag_saf_t
            )
            du_sum, as_sum, ne_cnt, em_cnt = _compute_safety_internalization_metrics(
                env_logits_t, safe_feas_batch_t
            )
            diag_eff_batch_np = _resolve_diag_eff_mask_np(
                self.shield,
                eff_mask_batch_t.cpu().numpy(),
                env_mask_batch_np,
                use_action_mask=bool(self.algo_cfg.use_action_mask),
            )
            diag_eff_batch_t = torch.as_tensor(
                diag_eff_batch_np, dtype=torch.bool, device=self.device
            )
            div_cnt, mr_sum, _ = _compute_m3_target_divergence_metrics(
                env_logits_t,
                diag_saf_t,
                diag_eff_batch_t,
                env_masks=env_mask_t if self.algo_cfg.use_action_mask else None,
            )
            self._ep_safety_nonempty_decisions += ne_cnt
            self._ep_safety_empty_decisions += em_cnt
            self._ep_raw_unsafe_prob_mass_sum += du_sum
            self._ep_autonomous_safe_selected += int(round(as_sum))
            self._ep_m3_target_diverged += div_cnt
            self._ep_recovery_excluded_prob_mass_sum += mr_sum

        for idx, aid in enumerate(active_aids):
            actions[aid] = int(acts_arr[idx])
        return actions


class MAPPOTrainer:
    """Single-process synchronous IPPO/MAPPO trainer with EntityAttn-GRU, M3 Belief, and M4 Shield."""

    def __init__(
        self,
        *,
        obs_dim: int,
        state_dim: int,
        num_actions: int,
        agent_ids: list[str] | tuple[str, ...],
        algo_cfg: AlgoConfig,
        ego_dim: int = 11,
        max_cyclists: int = 4,
        max_vehicles: int = 5,
        obs_layout: ObservationLayout | None = None,
        seed: int = 42,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.agent_ids = tuple(str(a) for a in agent_ids)
        self.num_agents = len(self.agent_ids)
        self.agent_to_idx = {aid: i for i, aid in enumerate(self.agent_ids)}
        self.ego_dim = int(ego_dim)
        self.max_cyclists = int(max_cyclists)
        self.max_vehicles = int(max_vehicles)
        dims = (self.obs_dim, self.ego_dim, self.max_cyclists, self.max_vehicles)
        self.obs_layout = obs_layout or ObservationLayout.legacy(*dims)
        if dims != self.obs_layout.actor_dimensions:
            raise ValueError("Actor dimensions do not match obs_layout")
        self.config = algo_cfg
        self.device = torch.device(algo_cfg.device)
        self.rng = np.random.default_rng(seed)

        self.shield = PreSamplingShield(
            algo_cfg,
            obs_dim=self.obs_layout.shield_obs_dim,
            num_actions=self.num_actions,
            ego_dim=self.obs_layout.shield_ego_dim,
            max_cyclists=self.obs_layout.shield_max_cyclists,
            max_vehicles=self.max_vehicles,
        )
        self.lagrangian = LagrangianMultiplier(
            enabled=algo_cfg.use_lagrangian,
            lambda_init=algo_cfg.lambda_init,
            lr=algo_cfg.lagrangian_lr,
            cost_limit=algo_cfg.cost_limit,
            lambda_max=algo_cfg.lambda_max,
        )

        self.policy = ActorCriticPolicy(
            obs_dim=self.obs_dim,
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            algo_cfg=algo_cfg,
            ego_dim=self.ego_dim,
            max_cyclists=self.max_cyclists,
            max_vehicles=self.max_vehicles,
        ).to(self.device)

        critic_ids: set[int] = set()
        self._critic_params: list[torch.nn.Parameter] = []
        for mod in (
            self.policy.reward_critic_enc,
            self.policy.reward_critic_head,
            self.policy.cost_critic_enc,
            self.policy.cost_critic_head,
        ):
            if mod is not None:
                for p in mod.parameters():
                    if id(p) not in critic_ids:
                        critic_ids.add(id(p))
                        self._critic_params.append(p)

        belief_ids: set[int] = set()
        self._belief_params: list[torch.nn.Parameter] = []
        if self.policy.belief_module is not None:
            for p in self.policy.belief_module.parameters():
                if id(p) not in belief_ids and id(p) not in critic_ids:
                    belief_ids.add(id(p))
                    self._belief_params.append(p)

        self._actor_params: list[torch.nn.Parameter] = [
            p
            for p in self.policy.parameters()
            if id(p) not in critic_ids and id(p) not in belief_ids
        ]

        param_groups: list[dict[str, Any]] = [
            {"name": "actor", "params": self._actor_params, "lr": algo_cfg.lr, "base_lr": algo_cfg.lr},
            {"name": "critic", "params": self._critic_params, "lr": algo_cfg.lr, "base_lr": algo_cfg.lr},
        ]
        if self._belief_params:
            param_groups.append(
                {
                    "name": "belief",
                    "params": self._belief_params,
                    "lr": algo_cfg.belief_lr,
                    "base_lr": algo_cfg.belief_lr,
                }
            )
        self.optimizer = torch.optim.Adam(param_groups, eps=1e-5)

        self.buffer = RolloutBuffer(
            rollout_steps=algo_cfg.rollout_steps,
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            rnn_hidden_dim=algo_cfg.rnn_hidden_dim,
            belief_dim=algo_cfg.belief_dim,
            use_belief=algo_cfg.use_belief,
        )

        # Persistent episode rollout cursor
        self._cur_obs: dict[str, np.ndarray] | None = None
        self._cur_infos: dict[str, dict[str, Any]] = {}
        self._cur_rnn = np.zeros((self.num_agents, algo_cfg.rnn_hidden_dim), dtype=np.float32)
        self._episode_id: int = 0
        self._step_in_ep: int = 0
        self._cur_ep_returns: dict[str, float] = {}
        self._cur_ep_cost_sum: float = 0.0
        self._cur_ep_coll_cost_sum: float = 0.0
        self._cur_ep_seen_avs: set[str] = set()
        self._cur_ep_active_agent_steps: int = 0
        self._rollout_ep_costs: list[float] = []
        self._rollout_ep_coll_costs: list[float] = []
        self._ep_belief_preds: dict[int, list[np.ndarray]] = {
            i: [] for i in range(self.num_agents)
        }
        self._ep_belief_targets: dict[int, list[np.ndarray]] = {
            i: [] for i in range(self.num_agents)
        }

        # Persistent vectorized rollout cursor (allocated lazily when num_envs > 1)
        self._vec_num_envs: int = 0
        self._vec_obs: np.ndarray | None = None
        self._vec_shield_obs: np.ndarray | None = None
        self._vec_g_states: np.ndarray | None = None
        self._vec_env_masks: np.ndarray | None = None
        self._vec_active: np.ndarray | None = None
        self._vec_belief_targets: np.ndarray | None = None
        self._vec_rnn: np.ndarray | None = None
        self._vec_episode_ids: list[int] = []
        self._vec_step_in_ep: list[int] = []
        self._vec_ep_returns: list[dict[str, float]] = []
        self._vec_ep_cost_sum: list[float] = []
        self._vec_ep_coll_cost_sum: list[float] = []
        self._vec_ep_seen_avs: list[set[str]] = []
        self._vec_ep_active_agent_steps: list[int] = []
        self._vec_ep_belief_preds: list[dict[int, list[np.ndarray]]] = []
        self._vec_ep_belief_targets: list[dict[int, list[np.ndarray]]] = []

        self.total_env_steps: int = 0
        self.total_agent_steps: int = 0
        self.update_count: int = 0
        self.completed_episodes: list[dict[str, Any]] = []

    def _clear_belief_episode_buffers(self) -> None:
        for i in range(self.num_agents):
            self._ep_belief_preds[i].clear()
            self._ep_belief_targets[i].clear()

    def _flush_all_belief_episodes(self) -> None:
        """Record one aggregated episode trajectory across all active AVs for Mondrian calibration."""
        if self.shield.enabled and (not self.shield.static_calib):
            ep_preds_list: list[np.ndarray] = []
            ep_targs_list: list[np.ndarray] = []
            for i in range(self.num_agents):
                preds = self._ep_belief_preds.get(i)
                targs = self._ep_belief_targets.get(i)
                if preds and targs:
                    ep_preds_list.append(np.stack(preds, axis=0))
                    ep_targs_list.append(np.stack(targs, axis=0))
            if ep_preds_list and ep_targs_list:
                self.shield.record_episode(
                    np.concatenate(ep_preds_list, axis=0),
                    np.concatenate(ep_targs_list, axis=0),
                )
        self._clear_belief_episode_buffers()

    def _flush_vec_belief_episode(self, env_idx: int) -> None:
        """Record one completed worker's belief trajectory for Mondrian calibration."""
        preds_map = self._vec_ep_belief_preds[env_idx]
        targs_map = self._vec_ep_belief_targets[env_idx]
        if self.shield.enabled and (not self.shield.static_calib):
            ep_preds_list: list[np.ndarray] = []
            ep_targs_list: list[np.ndarray] = []
            for i in range(self.num_agents):
                preds = preds_map.get(i)
                targs = targs_map.get(i)
                if preds and targs:
                    ep_preds_list.append(np.stack(preds, axis=0))
                    ep_targs_list.append(np.stack(targs, axis=0))
            if ep_preds_list and ep_targs_list:
                self.shield.record_episode(
                    np.concatenate(ep_preds_list, axis=0),
                    np.concatenate(ep_targs_list, axis=0),
                )
        for i in range(self.num_agents):
            preds_map[i].clear()
            targs_map[i].clear()

    def reset_rollout_cursor(self) -> None:
        """Reset cached rollout cursor (call before recreating a fresh train env)."""
        self._cur_obs = None
        self._cur_infos = {}
        self._cur_rnn.fill(0.0)
        self._step_in_ep = 0
        self._cur_ep_returns = {}
        self._cur_ep_cost_sum = 0.0
        self._cur_ep_coll_cost_sum = 0.0
        self._cur_ep_seen_avs = set()
        self._cur_ep_active_agent_steps = 0
        self._rollout_ep_costs = []
        self._rollout_ep_coll_costs = []
        self._clear_belief_episode_buffers()

        self._vec_num_envs = 0
        self._vec_obs = None
        self._vec_shield_obs = None
        self._vec_g_states = None
        self._vec_env_masks = None
        self._vec_active = None
        self._vec_belief_targets = None
        self._vec_rnn = None
        self._vec_episode_ids = []
        self._vec_step_in_ep = []
        self._vec_ep_returns = []
        self._vec_ep_cost_sum = []
        self._vec_ep_coll_cost_sum = []
        self._vec_ep_seen_avs = []
        self._vec_ep_active_agent_steps = []
        self._vec_ep_belief_preds = []
        self._vec_ep_belief_targets = []
        self.shield.reset_hysteresis()

    def _init_vec_cursors(self, vec_env: Any) -> None:
        num_envs = int(vec_env.num_envs)
        self.shield.reset_hysteresis()
        init_seeds = [sample_isolated_training_seed(self.rng) for _ in range(num_envs)]
        obs, g_states, env_masks, actives, belief_targets = vec_env.reset(init_seeds)
        self._vec_num_envs = num_envs
        self._vec_obs = obs
        self._vec_shield_obs = getattr(vec_env, "last_shield_obs", None)
        self._vec_g_states = g_states
        self._vec_env_masks = env_masks
        self._vec_active = actives
        self._vec_belief_targets = belief_targets
        self._vec_rnn = np.zeros(
            (num_envs, self.num_agents, self.config.rnn_hidden_dim), dtype=np.float32
        )
        self._vec_episode_ids = []
        for _ in range(num_envs):
            self._episode_id += 1
            self._vec_episode_ids.append(self._episode_id)
        self._vec_step_in_ep = [0 for _ in range(num_envs)]
        self._vec_ep_returns = [{aid: 0.0 for aid in self.agent_ids} for _ in range(num_envs)]
        self._vec_ep_cost_sum = [0.0 for _ in range(num_envs)]
        self._vec_ep_coll_cost_sum = [0.0 for _ in range(num_envs)]
        self._vec_ep_seen_avs = [set() for _ in range(num_envs)]
        self._vec_ep_active_agent_steps = [0 for _ in range(num_envs)]
        self._vec_ep_belief_preds = [
            {i: [] for i in range(self.num_agents)} for _ in range(num_envs)
        ]
        self._vec_ep_belief_targets = [
            {i: [] for i in range(self.num_agents)} for _ in range(num_envs)
        ]

    def collect_rollout_vec(self, vec_env: Any) -> RolloutBuffer:
        """Collect synchronous transitions across ``vec_env.num_envs`` parallel SUMO workers."""
        self.policy.eval()
        num_envs = int(vec_env.num_envs)
        steps_per_env = max(1, (int(self.config.rollout_steps) + num_envs - 1) // num_envs)
        total_slots = steps_per_env * num_envs
        if self.buffer.rollout_steps < total_slots:
            self.buffer = RolloutBuffer(
                rollout_steps=total_slots,
                num_agents=self.num_agents,
                obs_dim=self.obs_dim,
                state_dim=self.state_dim,
                num_actions=self.num_actions,
                rnn_hidden_dim=self.config.rnn_hidden_dim,
                belief_dim=self.config.belief_dim,
                use_belief=self.config.use_belief,
            )
        self.buffer.reset()
        self._rollout_ep_costs = []
        self._rollout_ep_coll_costs = []

        self.obs_layout.check_compatible(vec_env.obs_layout)
        self.shield.m2.configure(
            getattr(vec_env, "m2_mode", None),
            self.policy,
            self.shield.enabled,
            m2_config=getattr(vec_env, "m2", None),
        )
        self.shield.max_speed = float(getattr(vec_env, "max_speed", self.shield.max_speed))
        self.shield.perception_range = float(
            getattr(vec_env, "perception_range", self.shield.perception_range)
        )
        self.shield.ttc_horizon = float(getattr(vec_env, "ttc_horizon", self.shield.ttc_horizon))

        if self._vec_obs is None or self._vec_num_envs != num_envs:
            self._init_vec_cursors(vec_env)

        flat_agent_ids = [f"e{e}:{aid}" for e in range(num_envs) for aid in self.agent_ids]
        env_agent_id_groups = [
            [f"e{e}:{aid}" for aid in self.agent_ids] for e in range(num_envs)
        ]
        n_ag = self.num_agents
        batch_n = num_envs * n_ag
        last_ep_done = np.zeros((num_envs,), dtype=bool)

        for step_t in range(steps_per_env):
            assert self._vec_obs is not None
            assert self._vec_g_states is not None
            assert self._vec_env_masks is not None
            assert self._vec_active is not None
            assert self._vec_belief_targets is not None
            assert self._vec_rnn is not None

            obs_e = self._vec_obs
            gs_e = self._vec_g_states
            env_mask_e = self._vec_env_masks
            was_active_e = self._vec_active
            bel_targ_e = self._vec_belief_targets
            rnn_in_e = self._vec_rnn.copy()

            obs_flat = obs_e.reshape(batch_n, self.obs_dim)
            env_mask_flat = env_mask_e.reshape(batch_n, self.num_actions)
            was_active_flat = was_active_e.reshape(batch_n)
            rnn_flat = rnn_in_e.reshape(batch_n, self.config.rnn_hidden_dim)
            gs_flat = np.repeat(gs_e, n_ag, axis=0)

            obs_t = torch.as_tensor(obs_flat, dtype=torch.float32, device=self.device)
            gs_t = torch.as_tensor(gs_flat, dtype=torch.float32, device=self.device)
            rnn_t = torch.as_tensor(rnn_flat, dtype=torch.float32, device=self.device)
            env_mask_t = torch.as_tensor(env_mask_flat, dtype=torch.bool, device=self.device)

            with torch.no_grad():
                feat_t, next_rnn_t, b_logits_t, _ = self.policy.encode_actor_step(obs_t, rnn_t)
                belief_probs_flat = (
                    torch.sigmoid(b_logits_t).cpu().numpy()
                    if b_logits_t is not None
                    else np.zeros((batch_n, self.config.belief_dim), dtype=np.float32)
                )
                shield_input = _shield_input(
                    obs_e, self._vec_shield_obs, self.obs_layout, enabled=self.shield.enabled
                )
                shield_mask_flat = self.shield.get_shield_mask(
                    shield_input.reshape(batch_n, -1),
                    env_mask_flat,
                    belief_probs=belief_probs_flat if b_logits_t is not None else None,
                    active_mask=was_active_flat,
                    agent_ids=flat_agent_ids,
                    candidates=getattr(vec_env, "last_m2", None),
                    cyclist_evidence=getattr(vec_env, "last_cyclist_evidence", None),
                    snapshot_times=getattr(vec_env, "last_snapshot_times", None),
                )
                safety_mask_flat = (
                    np.asarray(self.shield.last_safety_mask, dtype=bool)
                    if self.shield.last_safety_mask is not None
                    else shield_mask_flat
                )
                recovery_mask_flat = (
                    np.asarray(self.shield.last_recovery_mask, dtype=bool)
                    if self.shield.last_recovery_mask is not None
                    else np.ones_like(shield_mask_flat, dtype=bool)
                )
                diag_avail_flat = bool(
                    self.shield.last_diag_available
                    and self.shield.last_diag_safety_mask is not None
                )
                diag_safety_mask_flat = (
                    np.asarray(self.shield.last_diag_safety_mask, dtype=bool)
                    if diag_avail_flat
                    else np.ones_like(shield_mask_flat, dtype=bool)
                )
                shield_mask_t = torch.as_tensor(
                    shield_mask_flat, dtype=torch.bool, device=self.device
                )
                logits_t, raw_argmax_t, eff_mask_t, env_logits_t = self.policy.logits_from_features(
                    feat_t,
                    b_logits_t,
                    env_mask=env_mask_t,
                    shield_mask=shield_mask_t if self.shield.enabled else None,
                )
                if diag_avail_flat:
                    diag_saf_t = torch.as_tensor(
                        diag_safety_mask_flat, dtype=torch.bool, device=self.device
                    )
                    diag_eff_flat_np = _resolve_diag_eff_mask_np(
                        self.shield,
                        eff_mask_t.cpu().numpy(),
                        env_mask_flat,
                        use_action_mask=bool(self.config.use_action_mask),
                    )
                    diag_eff_t = torch.as_tensor(
                        diag_eff_flat_np, dtype=torch.bool, device=self.device
                    )
                    raw_unsafe_flat, auto_safe_flat, _ = _compute_step_safety_diagnostics(
                        env_logits_t,
                        diag_saf_t,
                        env_masks=env_mask_t if self.config.use_action_mask else None,
                    )
                    m3_div_flat, rec_excl_flat, _ = _compute_step_m3_target_divergence(
                        env_logits_t,
                        diag_saf_t,
                        diag_eff_t,
                        env_masks=env_mask_t if self.config.use_action_mask else None,
                    )
                else:
                    diag_eff_flat_np = None
                    raw_unsafe_flat = np.full((batch_n,), np.nan, dtype=np.float32)
                    auto_safe_flat = np.zeros((batch_n,), dtype=bool)
                    m3_div_flat = np.zeros((batch_n,), dtype=bool)
                    rec_excl_flat = np.full((batch_n,), np.nan, dtype=np.float32)
                dist = Categorical(logits=logits_t)
                acts_t = dist.sample()
                self.shield.m2.record(env_logits_t, acts_t, stochastic=True)
                logp_t = dist.log_prob(acts_t)
                critic_gs = gs_t if self.config.centralized_critic else None
                val_t = self.policy.forward_value(obs_t, critic_gs)
                if self.config.use_lagrangian:
                    cost_val_t = self.policy.forward_cost_value(obs_t, critic_gs)
                else:
                    cost_val_t = torch.zeros((batch_n,), dtype=torch.float32, device=self.device)
                det_shielded_t = logits_t.argmax(dim=-1)
                intervened_t = (
                    ~shield_mask_t.gather(-1, raw_argmax_t.unsqueeze(-1)).squeeze(-1)
                    if self.shield.enabled
                    else torch.zeros_like(acts_t, dtype=torch.bool)
                )
                det_changed_t = (
                    det_shielded_t != raw_argmax_t
                    if self.shield.enabled
                    else torch.zeros_like(acts_t, dtype=torch.bool)
                )
                admissible_changed_t = det_changed_t & (~intervened_t)

            acts_e = acts_t.cpu().numpy().reshape(num_envs, n_ag)
            raw_acts_e = raw_argmax_t.cpu().numpy().reshape(num_envs, n_ag)
            logp_e = logp_t.cpu().numpy().reshape(num_envs, n_ag)
            val_e = val_t.cpu().numpy().reshape(num_envs, n_ag)
            cost_val_e = cost_val_t.cpu().numpy().reshape(num_envs, n_ag)
            next_rnn_e = next_rnn_t.cpu().numpy().reshape(
                num_envs, n_ag, self.config.rnn_hidden_dim
            )
            shield_mask_e = shield_mask_flat.reshape(num_envs, n_ag, self.num_actions)
            safety_mask_e = safety_mask_flat.reshape(num_envs, n_ag, self.num_actions)
            recovery_mask_e = recovery_mask_flat.reshape(num_envs, n_ag, self.num_actions)
            diag_safety_mask_e = diag_safety_mask_flat.reshape(num_envs, n_ag, self.num_actions)
            diag_eff_e = (
                diag_eff_flat_np.reshape(num_envs, n_ag, self.num_actions)
                if diag_eff_flat_np is not None
                else None
            )
            diag_avail_e = (
                was_active_e.copy() if diag_avail_flat else np.zeros((num_envs, n_ag), dtype=bool)
            )
            raw_unsafe_e = np.where(
                diag_avail_e, raw_unsafe_flat.reshape(num_envs, n_ag), np.nan
            ).astype(np.float32)
            auto_safe_e = auto_safe_flat.reshape(num_envs, n_ag) & diag_avail_e
            m3_div_e = m3_div_flat.reshape(num_envs, n_ag) & diag_avail_e
            rec_excl_e = np.where(
                diag_avail_e, rec_excl_flat.reshape(num_envs, n_ag), np.nan
            ).astype(np.float32)
            eff_mask_e = eff_mask_t.cpu().numpy().reshape(num_envs, n_ag, self.num_actions)
            intervened_e = (
                intervened_t.cpu().numpy().reshape(num_envs, n_ag) & was_active_e
            )
            det_changed_e = (
                det_changed_t.cpu().numpy().reshape(num_envs, n_ag) & was_active_e
            )
            admissible_changed_e = (
                admissible_changed_t.cpu().numpy().reshape(num_envs, n_ag) & was_active_e
            )
            belief_probs_e = belief_probs_flat.reshape(num_envs, n_ag, self.config.belief_dim)

            next_reset_seeds = [sample_isolated_training_seed(self.rng) for _ in range(num_envs)]
            step_out = vec_env.step(acts_e, next_reset_seeds)

            next_obs_e = step_out["next_obs"]
            next_gs_e = step_out["next_global_states"]
            rew_e = step_out["rewards"]
            raw_cost_e = step_out["costs"]
            cost_e = np.where(was_active_e, raw_cost_e, 0.0).astype(np.float32)
            collided_e = step_out["collided"] & was_active_e
            term_e = step_out["terminated"]
            trunc_e = step_out["truncated"]
            post_active_e = step_out["post_active"]
            ep_done_e = step_out["ep_done"]
            ep_metrics_list = step_out["episode_metrics"]
            last_ep_done = ep_done_e

            trunc_boot_e = np.zeros((num_envs, n_ag), dtype=np.float32)
            trunc_cost_boot_e = np.zeros((num_envs, n_ag), dtype=np.float32)
            trunc_mask_e = trunc_e & was_active_e
            if np.any(trunc_mask_e):
                with torch.no_grad():
                    n_obs_t = torch.as_tensor(
                        next_obs_e.reshape(batch_n, self.obs_dim),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    n_gs_t = torch.as_tensor(
                        np.repeat(next_gs_e, n_ag, axis=0),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    n_critic_gs = n_gs_t if self.config.centralized_critic else None
                    boot_v = self.policy.forward_value(n_obs_t, n_critic_gs).cpu().numpy().reshape(
                        num_envs, n_ag
                    )
                    trunc_boot_e = np.where(trunc_mask_e, boot_v, 0.0).astype(np.float32)
                    if self.config.use_lagrangian:
                        boot_cv = (
                            self.policy.forward_cost_value(n_obs_t, n_critic_gs)
                            .cpu()
                            .numpy()
                            .reshape(num_envs, n_ag)
                        )
                        trunc_cost_boot_e = np.where(trunc_mask_e, boot_cv, 0.0).astype(np.float32)

            for e in range(num_envs):
                slot_idx = e * steps_per_env + step_t
                self.buffer.set_at(
                    slot_idx,
                    obs=obs_e[e],
                    next_obs=next_obs_e[e],
                    global_state=gs_e[e],
                    next_global_state=next_gs_e[e],
                    actions=acts_e[e],
                    raw_actions=raw_acts_e[e],
                    logprobs=logp_e[e],
                    rewards=rew_e[e],
                    costs=cost_e[e],
                    reward_values=val_e[e],
                    cost_values=cost_val_e[e],
                    terminated=term_e[e],
                    truncated=trunc_e[e],
                    pre_step_active=was_active_e[e],
                    trunc_bootstrap_values=trunc_boot_e[e],
                    trunc_cost_bootstrap_values=trunc_cost_boot_e[e],
                    env_action_mask=env_mask_e[e],
                    shield_mask=shield_mask_e[e],
                    safety_mask=safety_mask_e[e],
                    recovery_mask=recovery_mask_e[e],
                    diag_safety_mask=diag_safety_mask_e[e],
                    diag_effective_mask=diag_eff_e[e] if diag_eff_e is not None else None,
                    safety_diag_available=diag_avail_e[e],
                    raw_unsafe_prob_mass=raw_unsafe_e[e],
                    autonomous_safe_selected=auto_safe_e[e],
                    m3_target_diverged=m3_div_e[e],
                    recovery_excluded_prob_mass=rec_excl_e[e],
                    effective_mask=eff_mask_e[e],
                    shield_intervened=intervened_e[e],
                    det_action_changed=det_changed_e[e],
                    admissible_action_changed=admissible_changed_e[e],
                    rnn_states=rnn_in_e[e],
                    episode_id=self._vec_episode_ids[e],
                    step_id=self._vec_step_in_ep[e],
                    belief_targets=bel_targ_e[e],
                    belief_preds=belief_probs_e[e],
                )

                for i, aid in enumerate(self.agent_ids):
                    if was_active_e[e, i]:
                        self._vec_ep_returns[e][aid] = (
                            self._vec_ep_returns[e].get(aid, 0.0) + float(rew_e[e, i])
                        )
                        self._vec_ep_cost_sum[e] += float(cost_e[e, i])
                        if bool(collided_e[e, i]):
                            self._vec_ep_coll_cost_sum[e] += 1.0
                        self._vec_ep_seen_avs[e].add(aid)
                        self._vec_ep_active_agent_steps[e] += 1
                        if self.config.use_belief:
                            self._vec_ep_belief_preds[e][i].append(belief_probs_e[e, i].copy())
                            self._vec_ep_belief_targets[e][i].append(bel_targ_e[e, i].copy())

                self.total_env_steps += 1
                self.total_agent_steps += int(np.sum(was_active_e[e]))
                self._vec_step_in_ep[e] += 1

                if bool(ep_done_e[e]):
                    self._flush_vec_belief_episode(e)
                    self.shield.reset_hysteresis(env_agent_id_groups[e])
                    ep_m = dict(ep_metrics_list[e]) if ep_metrics_list[e] is not None else {}
                    n_seen_avs = max(len(self._vec_ep_seen_avs[e]), 1)
                    ep_cost = float(self._vec_ep_cost_sum[e]) / float(n_seen_avs)
                    ep_coll_cost = float(self._vec_ep_coll_cost_sum[e]) / float(n_seen_avs)
                    ep_m["episode_id"] = self._vec_episode_ids[e]
                    ep_m["mean_av_return"] = float(
                        np.mean(list(self._vec_ep_returns[e].values()))
                    )
                    ep_m["mean_step_cost"] = self._vec_ep_cost_sum[e] / max(
                        self._vec_ep_active_agent_steps[e], 1
                    )
                    ep_m["episode_cost"] = ep_cost
                    ep_m["episode_coll_cost"] = ep_coll_cost
                    ep_m["episode_total_cost"] = float(self._vec_ep_cost_sum[e])
                    self._rollout_ep_costs.append(ep_cost)
                    self._rollout_ep_coll_costs.append(ep_coll_cost)
                    self.completed_episodes.append(ep_m)

                    self._episode_id += 1
                    self._vec_episode_ids[e] = self._episode_id
                    self._vec_step_in_ep[e] = 0
                    self._vec_ep_returns[e] = {aid: 0.0 for aid in self.agent_ids}
                    self._vec_ep_cost_sum[e] = 0.0
                    self._vec_ep_coll_cost_sum[e] = 0.0
                    self._vec_ep_seen_avs[e] = set()
                    self._vec_ep_active_agent_steps[e] = 0
                    self._vec_rnn[e].fill(0.0)
                else:
                    keep_rnn = was_active_e[e] & post_active_e[e] & (~term_e[e]) & (~trunc_e[e])
                    self._vec_rnn[e] = np.where(
                        keep_rnn[:, None], next_rnn_e[e], 0.0
                    ).astype(np.float32)

            self._vec_obs = step_out["cur_obs"]
            self._vec_shield_obs = step_out.get("cur_shield_obs")
            self._vec_g_states = step_out["cur_global_states"]
            self._vec_env_masks = step_out["cur_env_masks"]
            self._vec_active = step_out["cur_active"]
            self._vec_belief_targets = step_out["cur_belief_targets"]

        self.buffer.set_size(total_slots)

        assert self._vec_obs is not None
        assert self._vec_g_states is not None
        assert self._vec_active is not None
        tail_active_e = self._vec_active & (~last_ep_done[:, None])
        tail_boot_e = np.zeros((num_envs, n_ag), dtype=np.float32)
        tail_cost_boot_e = np.zeros((num_envs, n_ag), dtype=np.float32)
        if np.any(tail_active_e):
            with torch.no_grad():
                t_obs_t = torch.as_tensor(
                    self._vec_obs.reshape(batch_n, self.obs_dim),
                    dtype=torch.float32,
                    device=self.device,
                )
                t_gs_t = torch.as_tensor(
                    np.repeat(self._vec_g_states, n_ag, axis=0),
                    dtype=torch.float32,
                    device=self.device,
                )
                t_critic_gs = t_gs_t if self.config.centralized_critic else None
                v_tail = (
                    self.policy.forward_value(t_obs_t, t_critic_gs)
                    .cpu()
                    .numpy()
                    .reshape(num_envs, n_ag)
                )
                tail_boot_e = np.where(tail_active_e, v_tail, 0.0).astype(np.float32)
                if self.config.use_lagrangian:
                    cv_tail = (
                        self.policy.forward_cost_value(t_obs_t, t_critic_gs)
                        .cpu()
                        .numpy()
                        .reshape(num_envs, n_ag)
                    )
                    tail_cost_boot_e = np.where(tail_active_e, cv_tail, 0.0).astype(np.float32)

        seg_boot = {
            (e + 1) * steps_per_env - 1: tail_boot_e[e] for e in range(num_envs)
        }
        seg_cost_boot = {
            (e + 1) * steps_per_env - 1: tail_cost_boot_e[e] for e in range(num_envs)
        }
        self.buffer.compute_returns_and_advantages(
            tail_boot_e[-1],
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            last_cost_bootstrap_values=tail_cost_boot_e[-1],
            segment_bootstrap_values=seg_boot,
            segment_cost_bootstrap_values=seg_cost_boot,
        )
        return self.buffer

    def _start_episode(self, env: Any) -> None:
        self._clear_belief_episode_buffers()
        self.shield.reset_hysteresis()
        ep_seed = sample_isolated_training_seed(self.rng)
        obs, infos = env.reset(seed=ep_seed)
        self._cur_obs = obs
        self._cur_infos = infos
        self._cur_rnn.fill(0.0)
        self._episode_id += 1
        self._step_in_ep = 0
        self._cur_ep_returns = {aid: 0.0 for aid in self.agent_ids}
        self._cur_ep_cost_sum = 0.0
        self._cur_ep_coll_cost_sum = 0.0
        self._cur_ep_seen_avs = set()
        self._cur_ep_active_agent_steps = 0

    def collect_rollout(self, env: Any) -> RolloutBuffer:
        """Collect ``config.rollout_steps`` synchronous transitions and compute reward/cost GAE."""
        if getattr(env, "is_vector_env", False):
            return self.collect_rollout_vec(env)
        self.policy.eval()
        self.buffer.reset()
        self._rollout_ep_costs = []
        self._rollout_ep_coll_costs = []

        self.shield.max_speed = float(getattr(env, "max_speed", self.shield.max_speed))
        self.shield.perception_range = float(env.obs_config.perception_range)
        self.shield.ttc_horizon = float(env.obs_config.ttc_horizon)

        self.obs_layout.check_compatible(env.obs_builder.obs_layout)
        self.shield.m2.configure(
            getattr(env, "m2_mode", None),
            self.policy,
            self.shield.enabled,
            m2_config=getattr(env, "m2", None),
        )
        if self._cur_obs is None or not env.agents:
            self._start_episode(env)

        for _ in range(self.config.rollout_steps):
            assert self._cur_obs is not None
            g_state = env.state()
            obs_arr = np.zeros((self.num_agents, self.obs_dim), dtype=np.float32)
            env_mask_arr = np.ones((self.num_agents, self.num_actions), dtype=bool)
            was_active_arr = np.zeros((self.num_agents,), dtype=bool)
            separate_shield = self.shield.enabled and not self.obs_layout.shared
            shield_input = (
                np.zeros((self.num_agents, self.shield.obs_dim), dtype=np.float32)
                if separate_shield else obs_arr
            )

            for i, aid in enumerate(self.agent_ids):
                if aid in self._cur_obs:
                    obs_arr[i] = self._cur_obs[aid]
                info = self._cur_infos.get(aid, {})
                if "action_mask" in info:
                    env_mask_arr[i] = np.asarray(info["action_mask"], dtype=bool)
                was_active_arr[i] = bool(info.get("active", False))
                if separate_shield and was_active_arr[i]:
                    shield_input[i] = _shield_input(
                        obs_arr[i], info.get("shield_obs"), self.obs_layout, enabled=True
                    )

            if self.config.use_belief:
                step_belief_targets = compute_batch_belief_targets(
                    getattr(env, "_last_snapshot", None),
                    self.agent_ids,
                    perception_range=float(env.obs_config.perception_range),
                    cyclist_vclass=env.obs_config.cyclist_vclass,
                    min_vis_ratio=float(env.obs_config.los_min_vis_ratio),
                    num_rays=int(env.obs_config.los_num_rays),
                    grid_dim=self.config.belief_dim,
                )
            else:
                step_belief_targets = np.zeros(
                    (self.num_agents, self.config.belief_dim), dtype=np.float32
                )

            rnn_in_np = self._cur_rnn.copy()
            obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
            g_state_t = torch.as_tensor(
                np.broadcast_to(g_state[None, :], (self.num_agents, self.state_dim)).copy(),
                dtype=torch.float32,
                device=self.device,
            )
            rnn_t = torch.as_tensor(rnn_in_np, dtype=torch.float32, device=self.device)
            env_mask_t = torch.as_tensor(env_mask_arr, dtype=torch.bool, device=self.device)

            with torch.no_grad():
                feat_t, next_rnn_t, b_logits_t, _ = self.policy.encode_actor_step(obs_t, rnn_t)
                belief_probs_np = (
                    torch.sigmoid(b_logits_t).cpu().numpy()
                    if b_logits_t is not None
                    else np.zeros((self.num_agents, self.config.belief_dim), dtype=np.float32)
                )
                shield_mask_arr = self.shield.get_shield_mask(
                    shield_input,
                    env_mask_arr,
                    belief_probs=belief_probs_np if b_logits_t is not None else None,
                    active_mask=was_active_arr,
                    agent_ids=self.agent_ids,
                    candidates=[self._cur_infos.get(a, {}).get("m2") for a in self.agent_ids] if self.shield.m2.mode else None,
                    cyclist_evidence=(
                        [self._cur_infos.get(a, {}).get("cyclist_evidence") for a in self.agent_ids]
                        if self.shield.m2.mode
                        else None
                    ),
                    snapshot_times=(
                        [self._cur_infos.get(a, {}).get("snapshot_time") for a in self.agent_ids]
                        if self.shield.m2.mode
                        else None
                    ),
                )
                safety_mask_arr = (
                    np.asarray(self.shield.last_safety_mask, dtype=bool)
                    if self.shield.last_safety_mask is not None
                    else shield_mask_arr
                )
                recovery_mask_arr = (
                    np.asarray(self.shield.last_recovery_mask, dtype=bool)
                    if self.shield.last_recovery_mask is not None
                    else np.ones_like(shield_mask_arr, dtype=bool)
                )
                diag_avail_arr_flag = bool(
                    self.shield.last_diag_available
                    and self.shield.last_diag_safety_mask is not None
                )
                diag_safety_mask_arr = (
                    np.asarray(self.shield.last_diag_safety_mask, dtype=bool)
                    if diag_avail_arr_flag
                    else np.ones_like(shield_mask_arr, dtype=bool)
                )
                shield_mask_t = torch.as_tensor(shield_mask_arr, dtype=torch.bool, device=self.device)
                logits_t, raw_argmax_t, eff_mask_t, env_logits_t = self.policy.logits_from_features(
                    feat_t,
                    b_logits_t,
                    env_mask=env_mask_t,
                    shield_mask=shield_mask_t if self.shield.enabled else None,
                )
                if diag_avail_arr_flag:
                    diag_saf_t = torch.as_tensor(
                        diag_safety_mask_arr, dtype=torch.bool, device=self.device
                    )
                    diag_eff_arr_np = _resolve_diag_eff_mask_np(
                        self.shield,
                        eff_mask_t.cpu().numpy(),
                        env_mask_arr,
                        use_action_mask=bool(self.config.use_action_mask),
                    )
                    diag_eff_t = torch.as_tensor(
                        diag_eff_arr_np, dtype=torch.bool, device=self.device
                    )
                    raw_unsafe_arr, auto_safe_arr, _ = _compute_step_safety_diagnostics(
                        env_logits_t,
                        diag_saf_t,
                        env_masks=env_mask_t if self.config.use_action_mask else None,
                    )
                    m3_div_arr, rec_excl_arr, _ = _compute_step_m3_target_divergence(
                        env_logits_t,
                        diag_saf_t,
                        diag_eff_t,
                        env_masks=env_mask_t if self.config.use_action_mask else None,
                    )
                else:
                    diag_eff_arr_np = None
                    raw_unsafe_arr = np.full((self.num_agents,), np.nan, dtype=np.float32)
                    auto_safe_arr = np.zeros((self.num_agents,), dtype=bool)
                    m3_div_arr = np.zeros((self.num_agents,), dtype=bool)
                    rec_excl_arr = np.full((self.num_agents,), np.nan, dtype=np.float32)
                dist = Categorical(logits=logits_t)
                acts_t = dist.sample()
                self.shield.m2.record(env_logits_t, acts_t, stochastic=True)
                logp_t = dist.log_prob(acts_t)
                critic_gs = g_state_t if self.config.centralized_critic else None
                val_t = self.policy.forward_value(obs_t, critic_gs)
                if self.config.use_lagrangian:
                    cost_val_t = self.policy.forward_cost_value(obs_t, critic_gs)
                else:
                    cost_val_t = torch.zeros(
                        (self.num_agents,), dtype=torch.float32, device=self.device
                    )
                det_shielded_t = logits_t.argmax(dim=-1)
                intervened_t = (
                    ~shield_mask_t.gather(-1, raw_argmax_t.unsqueeze(-1)).squeeze(-1)
                    if self.shield.enabled
                    else torch.zeros_like(acts_t, dtype=torch.bool)
                )
                det_changed_t = (
                    det_shielded_t != raw_argmax_t
                    if self.shield.enabled
                    else torch.zeros_like(acts_t, dtype=torch.bool)
                )
                admissible_changed_t = det_changed_t & (~intervened_t)

            acts_np = acts_t.cpu().numpy()
            raw_acts_np = raw_argmax_t.cpu().numpy()
            logp_np = logp_t.cpu().numpy()
            val_np = val_t.cpu().numpy()
            cost_val_np = cost_val_t.cpu().numpy()
            next_rnn_np = next_rnn_t.cpu().numpy()
            eff_mask_np = eff_mask_t.cpu().numpy()
            diag_avail_np = (
                was_active_arr.copy()
                if diag_avail_arr_flag
                else np.zeros((self.num_agents,), dtype=bool)
            )
            raw_unsafe_np = np.where(diag_avail_np, raw_unsafe_arr, np.nan).astype(np.float32)
            auto_safe_np = auto_safe_arr & diag_avail_np
            m3_div_np = m3_div_arr & diag_avail_np
            rec_excl_np = np.where(diag_avail_np, rec_excl_arr, np.nan).astype(np.float32)
            intervened_np = intervened_t.cpu().numpy()
            det_changed_np = det_changed_t.cpu().numpy() & was_active_arr
            admissible_changed_np = admissible_changed_t.cpu().numpy() & was_active_arr

            step_agents = list(env.agents)
            action_dict = {
                aid: int(acts_np[self.agent_to_idx[aid]])
                for aid in step_agents
                if aid in self.agent_to_idx
            }
            next_obs, rewards, terms, truncs, next_infos = env.step(action_dict)
            next_g_state = env.state()

            next_obs_arr = np.zeros((self.num_agents, self.obs_dim), dtype=np.float32)
            rew_arr = np.zeros((self.num_agents,), dtype=np.float32)
            cost_arr = np.zeros((self.num_agents,), dtype=np.float32)
            term_arr = np.zeros((self.num_agents,), dtype=bool)
            trunc_arr = np.zeros((self.num_agents,), dtype=bool)
            pre_active_arr = np.zeros((self.num_agents,), dtype=bool)
            post_active_arr = np.zeros((self.num_agents,), dtype=bool)

            for i, aid in enumerate(self.agent_ids):
                if aid in next_obs:
                    next_obs_arr[i] = next_obs[aid]
                pre_active = bool(was_active_arr[i])
                if aid in rewards:
                    r_val = float(rewards[aid])
                    rew_arr[i] = r_val
                    if pre_active:
                        self._cur_ep_returns[aid] = self._cur_ep_returns.get(aid, 0.0) + r_val
                n_info = next_infos.get(aid, {})
                pre_active_arr[i] = pre_active
                term_arr[i] = bool(terms.get(aid, False))
                trunc_arr[i] = bool(truncs.get(aid, False))
                post_active_arr[i] = bool(n_info.get("active", False))

                if was_active_arr[i] and self.config.use_belief:
                    self._ep_belief_preds[i].append(belief_probs_np[i].copy())
                    self._ep_belief_targets[i].append(step_belief_targets[i].copy())

                if pre_active:
                    c_val = compute_step_safety_cost(
                        n_info,
                        w_ttc=self.config.cost_ttc_weight,
                        ttc_threshold=self.config.cost_ttc_threshold,
                    )
                    cost_arr[i] = c_val
                    self._cur_ep_cost_sum += c_val
                    if bool(n_info.get("collided", False)):
                        self._cur_ep_coll_cost_sum += 1.0
                    self._cur_ep_seen_avs.add(aid)
                    self._cur_ep_active_agent_steps += 1
                    intervened_np[i] = bool(intervened_np[i])
                else:
                    intervened_np[i] = False

            trunc_boot_arr = np.zeros((self.num_agents,), dtype=np.float32)
            trunc_cost_boot_arr = np.zeros((self.num_agents,), dtype=np.float32)
            trunc_mask = trunc_arr & pre_active_arr
            if np.any(trunc_mask):
                with torch.no_grad():
                    n_obs_t = torch.as_tensor(next_obs_arr, dtype=torch.float32, device=self.device)
                    n_gs_t = torch.as_tensor(
                        np.broadcast_to(next_g_state[None, :], (self.num_agents, self.state_dim)).copy(),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    n_critic_gs = n_gs_t if self.config.centralized_critic else None
                    boot_v = self.policy.forward_value(n_obs_t, n_critic_gs).cpu().numpy()
                    trunc_boot_arr = np.where(trunc_mask, boot_v, 0.0).astype(np.float32)
                    if self.config.use_lagrangian:
                        boot_cv = self.policy.forward_cost_value(n_obs_t, n_critic_gs).cpu().numpy()
                        trunc_cost_boot_arr = np.where(trunc_mask, boot_cv, 0.0).astype(np.float32)

            self.buffer.add(
                obs=obs_arr,
                next_obs=next_obs_arr,
                global_state=g_state,
                next_global_state=next_g_state,
                actions=acts_np,
                raw_actions=raw_acts_np,
                logprobs=logp_np,
                rewards=rew_arr,
                costs=cost_arr,
                reward_values=val_np,
                cost_values=cost_val_np,
                terminated=term_arr,
                truncated=trunc_arr,
                pre_step_active=pre_active_arr,
                trunc_bootstrap_values=trunc_boot_arr,
                trunc_cost_bootstrap_values=trunc_cost_boot_arr,
                env_action_mask=env_mask_arr,
                shield_mask=shield_mask_arr,
                safety_mask=safety_mask_arr,
                recovery_mask=recovery_mask_arr,
                diag_safety_mask=diag_safety_mask_arr,
                diag_effective_mask=diag_eff_arr_np,
                safety_diag_available=diag_avail_np,
                raw_unsafe_prob_mass=raw_unsafe_np,
                autonomous_safe_selected=auto_safe_np,
                m3_target_diverged=m3_div_np,
                recovery_excluded_prob_mass=rec_excl_np,
                effective_mask=eff_mask_np,
                shield_intervened=intervened_np,
                det_action_changed=det_changed_np,
                admissible_action_changed=admissible_changed_np,
                rnn_states=rnn_in_np,
                episode_id=self._episode_id,
                step_id=self._step_in_ep,
                belief_targets=step_belief_targets,
                belief_preds=belief_probs_np,
            )

            self.total_env_steps += 1
            self.total_agent_steps += int(np.sum(pre_active_arr))
            self._step_in_ep += 1

            # Keep RNN state only for agents already active pre-step that remain active;
            # newly spawned agents start their first active decision from zero RNN state.
            keep_rnn = was_active_arr & post_active_arr & (~term_arr) & (~trunc_arr)
            self._cur_rnn = np.where(keep_rnn[:, None], next_rnn_np, 0.0).astype(np.float32)

            if not env.agents:
                self._flush_all_belief_episodes()
                ep_m: dict[str, Any] | None = None
                for info in next_infos.values():
                    if "episode_metrics" in info:
                        ep_m = dict(info["episode_metrics"])
                        break
                if ep_m is None:
                    ep_m = env.get_episode_metrics().to_dict()
                n_seen_avs = max(len(self._cur_ep_seen_avs), 1)
                ep_cost = float(self._cur_ep_cost_sum) / float(n_seen_avs)
                ep_coll_cost = float(self._cur_ep_coll_cost_sum) / float(n_seen_avs)
                ep_m["episode_id"] = self._episode_id
                ep_m["mean_av_return"] = float(np.mean(list(self._cur_ep_returns.values())))
                ep_m["mean_step_cost"] = (
                    self._cur_ep_cost_sum / max(self._cur_ep_active_agent_steps, 1)
                )
                ep_m["episode_cost"] = ep_cost
                ep_m["episode_coll_cost"] = ep_coll_cost
                ep_m["episode_total_cost"] = float(self._cur_ep_cost_sum)
                self._rollout_ep_costs.append(ep_cost)
                self._rollout_ep_coll_costs.append(ep_coll_cost)
                self.completed_episodes.append(ep_m)
                self._start_episode(env)
            else:
                self._cur_obs = next_obs
                self._cur_infos = next_infos

        # Compute reward and cost bootstrap values for rollout tail
        last_boot = np.zeros((self.num_agents,), dtype=np.float32)
        last_cost_boot = np.zeros((self.num_agents,), dtype=np.float32)
        assert self._cur_obs is not None
        tail_obs = np.zeros((self.num_agents, self.obs_dim), dtype=np.float32)
        tail_active = np.zeros((self.num_agents,), dtype=bool)
        for i, aid in enumerate(self.agent_ids):
            if aid in self._cur_obs:
                tail_obs[i] = self._cur_obs[aid]
            tail_active[i] = bool(self._cur_infos.get(aid, {}).get("active", False))
        if np.any(tail_active):
            with torch.no_grad():
                t_gs = env.state()
                t_obs_t = torch.as_tensor(tail_obs, dtype=torch.float32, device=self.device)
                t_gs_t = torch.as_tensor(
                    np.broadcast_to(t_gs[None, :], (self.num_agents, self.state_dim)).copy(),
                    dtype=torch.float32,
                    device=self.device,
                )
                t_critic_gs = t_gs_t if self.config.centralized_critic else None
                v_tail = self.policy.forward_value(t_obs_t, t_critic_gs).cpu().numpy()
                last_boot = np.where(tail_active, v_tail, 0.0).astype(np.float32)
                if self.config.use_lagrangian:
                    cv_tail = self.policy.forward_cost_value(t_obs_t, t_critic_gs).cpu().numpy()
                    last_cost_boot = np.where(tail_active, cv_tail, 0.0).astype(np.float32)

        self.buffer.compute_returns_and_advantages(
            last_boot,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            last_cost_bootstrap_values=last_cost_boot,
        )
        return self.buffer

    @torch.no_grad()
    def audit_rollout_ratio_consistency(
        self,
        buffer: RolloutBuffer | None = None,
        *,
        outlier_tol: float = 1e-2,
    ) -> dict[str, float]:
        """Replay an entire rollout with frozen parameters and zero RNG side-effects.

        Verifies ``pi_theta(a_t | o_t, h_t) / pi_old(a_t | o_t, h_t) == 1`` across every active
        decision in ``buffer`` without touching ``self.rng`` or global RNG states.
        """
        buf = self.buffer if buffer is None else buffer
        was_training = self.policy.training
        self.policy.eval()
        ratios_all: list[np.ndarray] = []
        try:
            if self.config.use_recurrent:
                for mb in buf.iter_sequence_minibatches(
                    seq_len=self.config.seq_len,
                    burn_in=self.config.burn_in,
                    num_minibatches=self.config.num_minibatches,
                    rng=None,
                    device=self.device,
                ):
                    logits_seq, _, _, _ = self.policy.forward_actor_seq(
                        mb["obs"],
                        mb["init_rnn"],
                        eff_mask_seq=mb["eff_masks"],
                        env_mask_seq=mb.get("env_masks"),
                        burn_in_obs=mb["burn_in_obs"],
                        burn_in_valid=mb["burn_in_valid"],
                        return_belief=True,
                        return_raw_logits=True,
                    )
                    new_logp = Categorical(logits=logits_seq).log_prob(mb["actions"])
                    ratio = torch.exp(new_logp - mb["old_logprobs"])
                    valid_r_t = ratio[mb["valid_mask"]]
                    if not bool(torch.isfinite(valid_r_t).all().item()):
                        raise FloatingPointError("Non-finite PPO ratio in rollout consistency audit.")
                    valid_ratios = valid_r_t.detach().cpu().numpy()
                    if valid_ratios.size > 0:
                        ratios_all.append(valid_ratios)
            else:
                for mb in buf.iter_flat_minibatches(
                    self.config.num_minibatches,
                    None,
                    device=self.device,
                ):
                    logits, _, _, _, _ = self.policy.forward_actor_step(
                        mb.obs,
                        env_mask=mb.env_masks if mb.env_masks is not None else mb.eff_masks,
                        shield_mask=mb.eff_masks,
                        return_aux=True,
                    )
                    new_logp = Categorical(logits=logits).log_prob(mb.actions)
                    ratio_t = torch.exp(new_logp - mb.old_logprobs)
                    if not bool(torch.isfinite(ratio_t).all().item()):
                        raise FloatingPointError("Non-finite PPO ratio in rollout consistency audit.")
                    ratio = ratio_t.detach().cpu().numpy()
                    if ratio.size > 0:
                        ratios_all.append(ratio)
        finally:
            self.policy.train(was_training)

        merged = np.concatenate(ratios_all, axis=0) if ratios_all else np.empty((0,), dtype=np.float64)
        return _summarize_ratio_deviations(
            merged,
            clip_eps=self.config.clip_eps,
            outlier_tol=outlier_tol,
        )

    def update(
        self,
        buffer: RolloutBuffer | None = None,
        *,
        completed_episode_costs: Sequence[float] | None = None,
        completed_episode_coll_costs: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Run PPO/MAPPO optimization epochs with optional belief BCE, cost critic, KL early-stop, and calibration.

        Lagrangian multiplier updates use strictly complete-episode costs (either collected via
        ``collect_rollout`` / ``collect_rollout_vec`` in ``self._rollout_ep_costs`` or explicitly
        supplied via ``completed_episode_costs``). When no episode completed during the rollout,
        the multiplier is left unchanged and ``lagrangian_updated == 0.0``.
        """
        buf = self.buffer if buffer is None else buffer

        # Fail-closed atomic pre-validation of episode/step costs BEFORE touching lr,
        # policy parameters, optimizer state, update_count, or lagrangian multiplier.
        ep_costs = (
            [float(c) for c in completed_episode_costs]
            if completed_episode_costs is not None
            else list(self._rollout_ep_costs)
        )
        ep_coll_costs = (
            [float(c) for c in completed_episode_coll_costs]
            if completed_episode_coll_costs is not None
            else list(self._rollout_ep_coll_costs)
        )
        if any(not math.isfinite(c) for c in ep_costs):
            raise FloatingPointError(
                f"Non-finite completed_episode_costs passed to PPO update: {ep_costs!r}"
            )
        if any(not math.isfinite(c) for c in ep_coll_costs):
            raise FloatingPointError(
                f"Non-finite completed_episode_coll_costs passed to PPO update: {ep_coll_costs!r}"
            )
        if ep_costs:
            pre_mean_episode_cost: float | None = float(np.mean(ep_costs))
            pre_mean_episode_coll_cost: float | None = (
                float(np.mean(ep_coll_costs)) if ep_coll_costs else 0.0
            )
            if not math.isfinite(pre_mean_episode_cost) or not math.isfinite(pre_mean_episode_coll_cost):
                raise FloatingPointError(
                    f"Non-finite episode cost aggregate: mean={pre_mean_episode_cost!r}, "
                    f"coll={pre_mean_episode_coll_cost!r}"
                )
        else:
            pre_mean_episode_cost = None
            pre_mean_episode_coll_cost = None

        t_len = buf.ptr
        active_mask = buf.pre_step_active[:t_len]
        active_count = int(np.sum(active_mask))
        pre_mean_step_cost = (
            float(np.mean(buf.costs[:t_len][active_mask])) if active_count > 0 else 0.0
        )
        if not math.isfinite(pre_mean_step_cost):
            raise FloatingPointError(
                f"Non-finite mean_step_cost={pre_mean_step_cost!r} during PPO update."
            )

        self.policy.train()

        frac = 1.0
        if self.config.lr_anneal:
            frac = max(
                0.25,
                1.0 - float(self.total_env_steps) / float(max(self.config.total_timesteps, 1)),
            )
        for pg in self.optimizer.param_groups:
            base_lr = float(pg.get("base_lr", self.config.lr))
            pg["lr"] = base_lr * frac
        cur_lr = float(self.config.lr) * frac

        if active_count == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "cost_value_loss": 0.0,
                "belief_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
                "grad_norm": 0.0,
                "explained_variance": 0.0,
                "active_steps": 0.0,
                "mean_step_reward": 0.0,
                "mean_step_cost": float(np.mean(buf.costs[:t_len])) if t_len else 0.0,
                "mean_episode_cost": None,
                "mean_episode_coll_cost": None,
                "rollout_completed_episodes": 0.0,
                "lagrangian_updated": 0.0,
                "shield_intervention_rate": 0.0,
                "nominal_action_blocked_rate": 0.0,
                "deterministic_action_changed_rate": 0.0,
                "admissible_action_changed_rate": 0.0,
                "active_decision_count": 0,
                "nominal_blocked_count": 0,
                "decision_changed_count": 0,
                "admissible_changed_count": 0,
                "raw_act_dist": [0.0] * self.num_actions,
                "raw_act_accel_frac": 0.0,
                "raw_act_brake_frac": 0.0,
                "shield_imitation_mode": str(self.config.shield_imitation_mode),
                "shield_imitation_loss": 0.0,
                "safety_diag_available": False,
                "raw_unsafe_prob_mass": None,
                "autonomous_safe_selection_rate": None,
                "safety_nonempty_decision_count": 0,
                "safety_empty_decision_count": 0,
                "m3_target_divergence_count": 0,
                "m3_target_divergence_rate": None,
                "recovery_excluded_prob_mass": None,
                "recovery_excluded_prob_mass_on_divergent": None,
                "lr": cur_lr,
                "epochs_ran": 0.0,
                "lagrangian_lambda": float(self.lagrangian.value),
                "shield_recalib_count": float(self.shield.recalib_count),
                "shield_tau0_front_near": float(self.shield.tau0_by_region.get("front_near", 0.0)),
                "init_ratio_max_dev": 0.0,
                "init_ratio_mean_dev": 0.0,
                "init_ratio_p99_dev": 0.0,
                "init_ratio_outlier_fraction": 0.0,
            }

        pg_losses, vf_losses, cvf_losses, bel_losses, shd_imit_losses, entropies, kls, clip_fracs, g_norms = (
            [], [], [], [], [], [], [], [], []
        )
        imit_mode = str(self.config.shield_imitation_mode)
        imit_active = bool(
            self.config.use_shield
            and imit_mode != "off"
            and self.config.shield_imitation_coef > 0.0
        )

        # Rollout-level pre-update safety internalization metrics: strictly once per active
        # decision with available safety criterion, independent of PPO epochs / shuffle / KL stop.
        diag_avail_buf = active_mask & buf.safety_diag_available[:t_len]
        diag_mask_buf = (
            buf.diag_safe_feasible_mask[:t_len]
            if self.config.use_action_mask
            else buf.diag_safety_mask[:t_len]
        )
        diag_safe_any_buf = np.any(diag_mask_buf, axis=-1)
        diag_safe_ne_buf = diag_avail_buf & diag_safe_any_buf
        diag_safe_em_buf = diag_avail_buf & (~diag_safe_any_buf)
        safety_nonempty_count = int(np.sum(diag_safe_ne_buf))
        safety_empty_count = int(np.sum(diag_safe_em_buf))
        safety_diag_available_flag = (safety_nonempty_count + safety_empty_count) > 0
        raw_unsafe_prob_mass: float | None = None
        autonomous_safe_selection_rate: float | None = None
        m3_target_divergence_count = 0
        m3_target_divergence_rate: float | None = None
        recovery_excluded_prob_mass: float | None = None
        recovery_excluded_prob_mass_on_divergent: float | None = None
        if safety_nonempty_count > 0:
            stored_du = buf.raw_unsafe_prob_mass[:t_len][diag_safe_ne_buf]
            stored_mr = buf.recovery_excluded_prob_mass[:t_len][diag_safe_ne_buf]
            has_stored_du = bool(np.isfinite(stored_du).all())
            has_stored_mr = bool(np.isfinite(stored_mr).all())
            if has_stored_du:
                raw_unsafe_prob_mass = float(np.mean(stored_du))
                autonomous_safe_selection_rate = float(
                    np.mean(buf.autonomous_safe_selected[:t_len][diag_safe_ne_buf])
                )
            if has_stored_mr:
                m3_target_divergence_count = int(
                    np.sum(buf.m3_target_diverged[:t_len][diag_safe_ne_buf])
                )
                m3_target_divergence_rate = float(m3_target_divergence_count) / float(
                    safety_nonempty_count
                )
                recovery_excluded_prob_mass = float(np.mean(stored_mr))
                if m3_target_divergence_count > 0:
                    recovery_excluded_prob_mass_on_divergent = float(
                        np.sum(stored_mr) / float(m3_target_divergence_count)
                    )
            has_diag_eff_arr = getattr(buf, "has_diag_effective_mask", None)
            has_diag_eff = (
                bool(has_diag_eff_arr[:t_len][diag_safe_ne_buf].all())
                if has_diag_eff_arr is not None
                else False
            )
            is_shadow_mode = (
                getattr(self.shield.m2, "mode", None) == "shadow"
                or getattr(self.policy, "m2_mode", None) == "shadow"
            )
            can_fallback_mr = (not has_stored_mr) and (has_diag_eff or (not is_shadow_mode))
            if (not has_stored_du) or can_fallback_mr:
                # Fallback for manually populated buffers missing rollout-time metrics:
                # single deterministic pre-update no-grad pass before any optimizer step.
                was_training = self.policy.training
                self.policy.eval()
                du_pre_sum = 0.0
                as_pre_sum = 0.0
                ne_pre_cnt = 0
                div_pre_cnt = 0
                mr_pre_sum = 0.0
                try:
                    with torch.no_grad():
                        if self.config.use_recurrent:
                            for mb_pre in buf.iter_sequence_minibatches(
                                seq_len=self.config.seq_len,
                                burn_in=self.config.burn_in,
                                num_minibatches=self.config.num_minibatches,
                                rng=None,
                                device=self.device,
                            ):
                                _, _, _, env_l_pre = self.policy.forward_actor_seq(
                                    mb_pre["obs"],
                                    mb_pre["init_rnn"],
                                    eff_mask_seq=mb_pre["eff_masks"],
                                    env_mask_seq=mb_pre.get("env_masks"),
                                    burn_in_obs=mb_pre["burn_in_obs"],
                                    burn_in_valid=mb_pre["burn_in_valid"],
                                    return_belief=True,
                                    return_raw_logits=True,
                                )
                                v_pre = mb_pre["valid_mask"] & mb_pre["safety_diag_available"]
                                diag_m_pre = (
                                    mb_pre["diag_safe_masks"]
                                    if self.config.use_action_mask
                                    else mb_pre["diag_safety_masks"]
                                )
                                env_m_pre = mb_pre.get("env_masks") if self.config.use_action_mask else None
                                du_s, as_s, ne_c, _ = _compute_safety_internalization_metrics(
                                    env_l_pre,
                                    diag_m_pre,
                                    valid_mask=v_pre,
                                    env_masks=env_m_pre,
                                )
                                du_pre_sum += du_s
                                as_pre_sum += as_s
                                ne_pre_cnt += ne_c
                                if can_fallback_mr:
                                    eff_m_for_div = (
                                        mb_pre["diag_eff_masks"]
                                        if (has_diag_eff and "diag_eff_masks" in mb_pre)
                                        else mb_pre["eff_masks"]
                                    )
                                    div_c, mr_s, _ = _compute_m3_target_divergence_metrics(
                                        env_l_pre,
                                        diag_m_pre,
                                        eff_m_for_div,
                                        valid_mask=v_pre,
                                        env_masks=env_m_pre,
                                    )
                                    div_pre_cnt += div_c
                                    mr_pre_sum += mr_s
                        else:
                            for mb_pre in buf.iter_flat_minibatches(
                                self.config.num_minibatches,
                                None,
                                device=self.device,
                            ):
                                _, _, _, _, aux_pre = self.policy.forward_actor_step(
                                    mb_pre.obs,
                                    env_mask=mb_pre.env_masks if mb_pre.env_masks is not None else mb_pre.eff_masks,
                                    shield_mask=mb_pre.eff_masks,
                                    return_aux=True,
                                )
                                diag_m_pre_flat = (
                                    (
                                        mb_pre.diag_safe_masks
                                        if mb_pre.diag_safe_masks is not None
                                        else mb_pre.safe_masks
                                    )
                                    if self.config.use_action_mask
                                    else (
                                        mb_pre.diag_safety_masks
                                        if mb_pre.diag_safety_masks is not None
                                        else mb_pre.safety_masks
                                    )
                                )
                                env_m_pre_flat = mb_pre.env_masks if self.config.use_action_mask else None
                                du_s, as_s, ne_c, _ = _compute_safety_internalization_metrics(
                                    aux_pre["env_masked_logits"],
                                    diag_m_pre_flat,
                                    valid_mask=mb_pre.safety_diag_available,
                                    env_masks=env_m_pre_flat,
                                )
                                du_pre_sum += du_s
                                as_pre_sum += as_s
                                ne_pre_cnt += ne_c
                                if can_fallback_mr:
                                    eff_m_for_div_flat = (
                                        mb_pre.diag_eff_masks
                                        if (has_diag_eff and mb_pre.diag_eff_masks is not None)
                                        else mb_pre.eff_masks
                                    )
                                    div_c, mr_s, _ = _compute_m3_target_divergence_metrics(
                                        aux_pre["env_masked_logits"],
                                        diag_m_pre_flat,
                                        eff_m_for_div_flat,
                                        valid_mask=mb_pre.safety_diag_available,
                                        env_masks=env_m_pre_flat,
                                    )
                                    div_pre_cnt += div_c
                                    mr_pre_sum += mr_s
                finally:
                    self.policy.train(was_training)
                if ne_pre_cnt > 0:
                    if not has_stored_du:
                        raw_unsafe_prob_mass = float(du_pre_sum / ne_pre_cnt)
                        autonomous_safe_selection_rate = float(as_pre_sum / ne_pre_cnt)
                    if can_fallback_mr:
                        m3_target_divergence_count = int(div_pre_cnt)
                        m3_target_divergence_rate = float(div_pre_cnt / ne_pre_cnt)
                        recovery_excluded_prob_mass = float(mr_pre_sum / ne_pre_cnt)
                        if div_pre_cnt > 0:
                            recovery_excluded_prob_mass_on_divergent = float(mr_pre_sum / div_pre_cnt)
        # Fail-fast pre-flight finiteness check across the entire active rollout buffer before any optimizer step.
        active_rows = np.any(active_mask, axis=1)
        buf_checks: list[tuple[str, np.ndarray]] = [
            ("obs", buf.obs[:t_len][active_mask]),
            ("global_states", buf.global_states[:t_len][active_rows]),
            ("logprobs", buf.logprobs[:t_len][active_mask]),
            ("rewards", buf.rewards[:t_len][active_mask]),
            ("costs", buf.costs[:t_len][active_mask]),
            ("returns", buf.returns[:t_len][active_mask]),
            ("advantages", buf.advantages[:t_len][active_mask]),
            ("reward_values", buf.reward_values[:t_len][active_mask]),
        ]
        if self.config.use_belief:
            buf_checks.append(("belief_targets", buf.belief_targets[:t_len][active_mask]))
        if self.config.use_lagrangian:
            buf_checks.extend(
                [
                    ("cost_returns", buf.cost_returns[:t_len][active_mask]),
                    ("cost_advantages", buf.cost_advantages[:t_len][active_mask]),
                    ("cost_values", buf.cost_values[:t_len][active_mask]),
                ]
            )
        for field_name, arr_chk in buf_checks:
            if not bool(np.isfinite(arr_chk).all()):
                raise FloatingPointError(
                    f"Non-finite values detected in rollout buffer field '{field_name}' before PPO update."
                )
        epochs_ran = 0
        actor_frozen = int(self.update_count) < max(0, int(self.config.freeze_actor_updates))
        first_mb_ratio_stats: dict[str, float] | None = None

        for _ in range(self.config.update_epochs):
            epoch_kls: list[float] = []
            if self.config.use_recurrent:
                for mb in buf.iter_sequence_minibatches(
                    seq_len=self.config.seq_len,
                    burn_in=self.config.burn_in,
                    num_minibatches=self.config.num_minibatches,
                    rng=self.rng,
                    device=self.device,
                ):
                    logits_seq, _, b_logits_seq, env_logits_seq = self.policy.forward_actor_seq(
                        mb["obs"],
                        mb["init_rnn"],
                        eff_mask_seq=mb["eff_masks"],
                        env_mask_seq=mb.get("env_masks"),
                        burn_in_obs=mb["burn_in_obs"],
                        burn_in_valid=mb["burn_in_valid"],
                        return_belief=True,
                        return_raw_logits=True,
                    )
                    valid_bool = mb["valid_mask"]
                    if not (
                        bool(torch.isfinite(mb["obs"][valid_bool]).all().item())
                        and bool(torch.isfinite(mb["old_logprobs"][valid_bool]).all().item())
                        and bool(torch.isfinite(mb["advantages"][valid_bool]).all().item())
                        and bool(torch.isfinite(mb["returns"][valid_bool]).all().item())
                    ):
                        raise FloatingPointError("Non-finite rollout tensor in recurrent PPO minibatch.")
                    if not bool(torch.isfinite(logits_seq[valid_bool]).all().item()):
                        raise FloatingPointError("Non-finite actor logits in recurrent PPO minibatch.")

                    dist = Categorical(logits=logits_seq)
                    new_logp = dist.log_prob(mb["actions"])
                    entropy = dist.entropy()

                    bsz, slen, _ = mb["obs"].shape
                    obs_flat = mb["obs"].reshape(bsz * slen, -1)
                    gs_flat = (
                        mb["global_states"].reshape(bsz * slen, -1)
                        if self.config.centralized_critic
                        else None
                    )
                    new_val = self.policy.forward_value(obs_flat, gs_flat).reshape(bsz, slen)

                    valid = valid_bool.float()
                    denom = valid.sum().clamp_min(1.0)

                    logratio = new_logp - mb["old_logprobs"]
                    ratio = torch.exp(logratio)
                    if not bool(torch.isfinite(ratio[valid_bool]).all().item()):
                        raise FloatingPointError("Non-finite PPO ratio in recurrent minibatch.")
                    if first_mb_ratio_stats is None:
                        with torch.no_grad():
                            first_mb_ratio_stats = _summarize_ratio_deviations(
                                ratio[valid_bool].detach().cpu().numpy(),
                                clip_eps=self.config.clip_eps,
                            )
                        if self.config.ratio_check_tol is not None and (
                            (not math.isfinite(first_mb_ratio_stats["init_ratio_max_dev"]))
                            or first_mb_ratio_stats["init_ratio_max_dev"]
                            > float(self.config.ratio_check_tol)
                        ):
                            raise RuntimeError(
                                "Pre-update PPO probability ratio mismatch detected on first minibatch: "
                                f"max_dev={first_mb_ratio_stats['init_ratio_max_dev']:.6g} > "
                                f"tol={float(self.config.ratio_check_tol):.6g}"
                            )
                    adv = self.lagrangian.combine_advantages(
                        mb["advantages"], mb["cost_advantages"]
                    )
                    pg1 = -adv * ratio
                    pg2 = -adv * torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps)
                    pg_loss = (torch.maximum(pg1, pg2) * valid).sum() / denom

                    if self.config.clip_value_loss:
                        v_clipped = mb["old_values"] + torch.clamp(
                            new_val - mb["old_values"],
                            -self.config.clip_eps,
                            self.config.clip_eps,
                        )
                        v_loss_raw = torch.maximum(
                            (new_val - mb["returns"]) ** 2,
                            (v_clipped - mb["returns"]) ** 2,
                        )
                    else:
                        v_loss_raw = (new_val - mb["returns"]) ** 2
                    vf_loss = 0.5 * (v_loss_raw * valid).sum() / denom
                    ent_loss = (entropy * valid).sum() / denom

                    loss = (
                        pg_loss
                        + self.config.value_coef * vf_loss
                        - self.config.entropy_coef * ent_loss
                    )

                    if imit_active:
                        if imit_mode == "safety_only":
                            safe_masks_seq = (
                                mb.get("safe_masks")
                                if self.config.use_action_mask
                                else mb.get("safety_masks")
                            )
                            if safe_masks_seq is None:
                                env_m_seq = mb.get("env_masks")
                                safe_masks_seq = (
                                    mb["eff_masks"] & env_m_seq
                                    if (self.config.use_action_mask and env_m_seq is not None)
                                    else mb["eff_masks"]
                                )
                            env_m_for_safe = mb.get("env_masks") if self.config.use_action_mask else None
                            eff_safe_seq = (
                                safe_masks_seq.bool() & env_m_for_safe.bool()
                                if env_m_for_safe is not None
                                else safe_masks_seq.bool()
                            )
                            ne_cnt = int((mb["valid_mask"].bool() & eff_safe_seq.any(dim=-1)).sum().item())
                            shd_loss = _compute_shield_imitation_loss(
                                env_logits_seq,
                                safe_masks_seq,
                                valid_mask=mb["valid_mask"],
                                mode="safety_only",
                                env_masks=env_m_for_safe,
                            )
                            loss = loss + self.config.shield_imitation_coef * shd_loss
                            if ne_cnt > 0:
                                shd_imit_losses.append(float(shd_loss.item()))
                        else:
                            shd_loss = _compute_shield_imitation_loss(
                                env_logits_seq,
                                mb["eff_masks"],
                                valid_mask=mb["valid_mask"],
                                mode="legacy",
                            )
                            loss = loss + self.config.shield_imitation_coef * shd_loss
                            shd_imit_losses.append(float(shd_loss.item()))

                    if self.config.use_belief and b_logits_seq is not None:
                        b_loss = compute_masked_belief_loss(
                            b_logits_seq,
                            mb["belief_targets"],
                            valid_mask=mb["valid_mask"],
                            pos_weight=self.config.belief_pos_weight,
                        )
                        loss = loss + self.config.belief_loss_coef * b_loss
                        bel_losses.append(float(b_loss.item()))

                    if self.config.use_lagrangian:
                        new_cval = self.policy.forward_cost_value(obs_flat, gs_flat).reshape(bsz, slen)
                        if self.config.clip_value_loss:
                            cv_clipped = mb["old_cost_values"] + torch.clamp(
                                new_cval - mb["old_cost_values"],
                                -self.config.clip_eps,
                                self.config.clip_eps,
                            )
                            cv_loss_raw = torch.maximum(
                                (new_cval - mb["cost_returns"]) ** 2,
                                (cv_clipped - mb["cost_returns"]) ** 2,
                            )
                        else:
                            cv_loss_raw = (new_cval - mb["cost_returns"]) ** 2
                        cvf_loss = 0.5 * (cv_loss_raw * valid).sum() / denom
                        loss = loss + self.config.value_coef * cvf_loss
                        cvf_losses.append(float(cvf_loss.item()))

                    if not bool(torch.isfinite(loss).all().item()):
                        raise FloatingPointError("Non-finite PPO loss in recurrent minibatch.")
                    self.optimizer.zero_grad()
                    loss.backward()
                    if actor_frozen:
                        for p in self._actor_params:
                            p.grad = None
                    _assert_finite_policy_grads(self.policy, self.optimizer)
                    gn_actor = (
                        0.0
                        if actor_frozen
                        else float(
                            nn.utils.clip_grad_norm_(
                                self._actor_params + self._belief_params,
                                self.config.max_grad_norm,
                            )
                        )
                    )
                    if actor_frozen and self._belief_params:
                        gn_actor = float(
                            nn.utils.clip_grad_norm_(
                                self._belief_params,
                                self.config.max_grad_norm,
                            )
                        )
                    gn_critic = float(
                        nn.utils.clip_grad_norm_(
                            self._critic_params,
                            self.config.max_grad_norm,
                        )
                    )
                    gn = max(gn_actor, gn_critic)
                    self.optimizer.step()

                    with torch.no_grad():
                        approx_kl = (
                            torch.tensor(0.0, device=self.device)
                            if actor_frozen
                            else (((ratio - 1.0) - logratio) * valid).sum() / denom
                        )
                        clip_f = (
                            ((torch.abs(ratio - 1.0) > self.config.clip_eps).float() * valid).sum()
                            / denom
                        )
                    kl_val = float(approx_kl.item())
                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    entropies.append(float(ent_loss.item()))
                    kls.append(kl_val)
                    epoch_kls.append(kl_val)
                    clip_fracs.append(float(clip_f.item()))
                    g_norms.append(gn)
            else:
                for mb in buf.iter_flat_minibatches(
                    self.config.num_minibatches,
                    self.rng,
                    device=self.device,
                ):
                    if not (
                        bool(torch.isfinite(mb.obs).all().item())
                        and bool(torch.isfinite(mb.old_logprobs).all().item())
                        and bool(torch.isfinite(mb.advantages).all().item())
                        and bool(torch.isfinite(mb.returns).all().item())
                    ):
                        raise FloatingPointError("Non-finite rollout tensor in flat PPO minibatch.")
                    logits, _, _, _, aux = self.policy.forward_actor_step(
                        mb.obs,
                        env_mask=mb.env_masks if mb.env_masks is not None else mb.eff_masks,
                        shield_mask=mb.eff_masks,
                        return_aux=True,
                    )
                    if not bool(torch.isfinite(logits).all().item()):
                        raise FloatingPointError("Non-finite actor logits in flat PPO minibatch.")
                    dist = Categorical(logits=logits)
                    new_logp = dist.log_prob(mb.actions)
                    entropy = dist.entropy().mean()
                    critic_gs = mb.global_states if self.config.centralized_critic else None
                    new_val = self.policy.forward_value(mb.obs, critic_gs)

                    logratio = new_logp - mb.old_logprobs
                    ratio = torch.exp(logratio)
                    if not bool(torch.isfinite(ratio).all().item()):
                        raise FloatingPointError("Non-finite PPO ratio in flat minibatch.")
                    if first_mb_ratio_stats is None:
                        with torch.no_grad():
                            first_mb_ratio_stats = _summarize_ratio_deviations(
                                ratio.detach().cpu().numpy(),
                                clip_eps=self.config.clip_eps,
                            )
                        if self.config.ratio_check_tol is not None and (
                            (not math.isfinite(first_mb_ratio_stats["init_ratio_max_dev"]))
                            or first_mb_ratio_stats["init_ratio_max_dev"]
                            > float(self.config.ratio_check_tol)
                        ):
                            raise RuntimeError(
                                "Pre-update PPO probability ratio mismatch detected on first minibatch: "
                                f"max_dev={first_mb_ratio_stats['init_ratio_max_dev']:.6g} > "
                                f"tol={float(self.config.ratio_check_tol):.6g}"
                            )
                    adv = self.lagrangian.combine_advantages(mb.advantages, mb.cost_advantages)
                    pg1 = -adv * ratio
                    pg2 = -adv * torch.clamp(
                        ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps
                    )
                    pg_loss = torch.maximum(pg1, pg2).mean()

                    if self.config.clip_value_loss:
                        v_clipped = mb.old_values + torch.clamp(
                            new_val - mb.old_values,
                            -self.config.clip_eps,
                            self.config.clip_eps,
                        )
                        vf_loss = 0.5 * torch.maximum(
                            (new_val - mb.returns) ** 2,
                            (v_clipped - mb.returns) ** 2,
                        ).mean()
                    else:
                        vf_loss = 0.5 * ((new_val - mb.returns) ** 2).mean()

                    loss = (
                        pg_loss
                        + self.config.value_coef * vf_loss
                        - self.config.entropy_coef * entropy
                    )

                    if imit_active:
                        if imit_mode == "safety_only":
                            safe_masks_mb = (
                                mb.safe_masks if self.config.use_action_mask else mb.safety_masks
                            )
                            if safe_masks_mb is None:
                                safe_masks_mb = (
                                    mb.eff_masks & mb.env_masks
                                    if (self.config.use_action_mask and mb.env_masks is not None)
                                    else mb.eff_masks
                                )
                            env_m_for_safe_flat = mb.env_masks if self.config.use_action_mask else None
                            eff_safe_flat = (
                                safe_masks_mb.bool() & env_m_for_safe_flat.bool()
                                if env_m_for_safe_flat is not None
                                else safe_masks_mb.bool()
                            )
                            ne_cnt = int(eff_safe_flat.any(dim=-1).sum().item())
                            shd_loss = _compute_shield_imitation_loss(
                                aux["env_masked_logits"],
                                safe_masks_mb,
                                mode="safety_only",
                                env_masks=env_m_for_safe_flat,
                            )
                            loss = loss + self.config.shield_imitation_coef * shd_loss
                            if ne_cnt > 0:
                                shd_imit_losses.append(float(shd_loss.item()))
                        else:
                            shd_loss = _compute_shield_imitation_loss(
                                aux["env_masked_logits"],
                                mb.eff_masks,
                                mode="legacy",
                            )
                            loss = loss + self.config.shield_imitation_coef * shd_loss
                            shd_imit_losses.append(float(shd_loss.item()))

                    b_logits = aux.get("belief_logits")
                    if self.config.use_belief and b_logits is not None:
                        b_loss = compute_masked_belief_loss(
                            b_logits,
                            mb.belief_targets,
                            pos_weight=self.config.belief_pos_weight,
                        )
                        loss = loss + self.config.belief_loss_coef * b_loss
                        bel_losses.append(float(b_loss.item()))

                    if self.config.use_lagrangian:
                        new_cval = self.policy.forward_cost_value(mb.obs, critic_gs)
                        if self.config.clip_value_loss:
                            cv_clipped = mb.old_cost_values + torch.clamp(
                                new_cval - mb.old_cost_values,
                                -self.config.clip_eps,
                                self.config.clip_eps,
                            )
                            cvf_loss = 0.5 * torch.maximum(
                                (new_cval - mb.cost_returns) ** 2,
                                (cv_clipped - mb.cost_returns) ** 2,
                            ).mean()
                        else:
                            cvf_loss = 0.5 * ((new_cval - mb.cost_returns) ** 2).mean()
                        loss = loss + self.config.value_coef * cvf_loss
                        cvf_losses.append(float(cvf_loss.item()))

                    if not bool(torch.isfinite(loss).all().item()):
                        raise FloatingPointError("Non-finite PPO loss in flat minibatch.")
                    self.optimizer.zero_grad()
                    loss.backward()
                    if actor_frozen:
                        for p in self._actor_params:
                            p.grad = None
                    _assert_finite_policy_grads(self.policy, self.optimizer)
                    gn_actor = (
                        0.0
                        if actor_frozen
                        else float(
                            nn.utils.clip_grad_norm_(
                                self._actor_params + self._belief_params,
                                self.config.max_grad_norm,
                            )
                        )
                    )
                    if actor_frozen and self._belief_params:
                        gn_actor = float(
                            nn.utils.clip_grad_norm_(
                                self._belief_params,
                                self.config.max_grad_norm,
                            )
                        )
                    gn_critic = float(
                        nn.utils.clip_grad_norm_(
                            self._critic_params,
                            self.config.max_grad_norm,
                        )
                    )
                    gn = max(gn_actor, gn_critic)
                    self.optimizer.step()

                    with torch.no_grad():
                        approx_kl = (
                            torch.tensor(0.0, device=self.device)
                            if actor_frozen
                            else ((ratio - 1.0) - logratio).mean()
                        )
                        clip_f = (torch.abs(ratio - 1.0) > self.config.clip_eps).float().mean()
                    kl_val = float(approx_kl.item())
                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    entropies.append(float(entropy.item()))
                    kls.append(kl_val)
                    epoch_kls.append(kl_val)
                    clip_fracs.append(float(clip_f.item()))
                    g_norms.append(gn)

            epochs_ran += 1
            if (
                self.config.target_kl is not None
                and epoch_kls
                and float(np.mean(epoch_kls)) > float(self.config.target_kl)
            ):
                break

        self.update_count += 1
        mean_step_cost = pre_mean_step_cost
        if pre_mean_episode_cost is not None:
            mean_episode_cost: float | None = pre_mean_episode_cost
            mean_episode_coll_cost: float | None = pre_mean_episode_coll_cost
            self.lagrangian.update(mean_episode_cost)
            lagrangian_updated = 1.0
        else:
            mean_episode_cost = None
            mean_episode_coll_cost = None
            lagrangian_updated = 0.0

        raw_active = buf.raw_actions[:t_len][active_mask]
        raw_counts = np.bincount(
            np.clip(raw_active, 0, max(self.num_actions - 1, 0)),
            minlength=self.num_actions,
        ).astype(np.float64)
        raw_total = max(float(raw_counts.sum()), 1.0)
        raw_act_dist = [round(float(c / raw_total), 6) for c in raw_counts]
        raw_act_accel_frac = float(
            (
                raw_counts[1]
                + raw_counts[2]
                + (raw_counts[7] if self.num_actions >= 9 else 0)
            )
            / raw_total
            if self.num_actions >= 3
            else 0.0
        )
        raw_act_brake_frac = float(
            (
                raw_counts[3]
                + raw_counts[4]
                + (raw_counts[8] if self.num_actions >= 9 else 0)
            )
            / raw_total
            if self.num_actions >= 5
            else 0.0
        )

        if (
            self.config.use_shield
            and self.config.use_belief
            and (not self.config.shield_static_calib)
            and (self.update_count >= max(1, int(self.config.shield_calib_warmup_updates)))
            and (self.update_count % max(1, int(self.config.shield_recalib_interval_updates)) == 0)
        ):
            self.shield.recalibrate(self.rng)

        y_pred = buf.reward_values[:t_len][active_mask]
        y_true = buf.returns[:t_len][active_mask]
        var_y = float(np.var(y_true))
        explained_var = (1.0 - float(np.var(y_true - y_pred)) / var_y) if var_y > 1e-8 else 0.0

        return {
            "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "value_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
            "cost_value_loss": float(np.mean(cvf_losses)) if cvf_losses else 0.0,
            "belief_loss": float(np.mean(bel_losses)) if bel_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "grad_norm": float(np.mean(g_norms)) if g_norms else 0.0,
            "explained_variance": float(explained_var),
            "active_steps": float(active_count),
            "mean_step_reward": float(np.mean(buf.rewards[:t_len][active_mask])),
            "mean_step_cost": mean_step_cost,
            "mean_episode_cost": mean_episode_cost,
            "mean_episode_coll_cost": mean_episode_coll_cost,
            "rollout_completed_episodes": float(len(ep_costs)),
            "lagrangian_updated": lagrangian_updated,
            "shield_intervention_rate": float(
                np.mean(buf.shield_intervened[:t_len][active_mask])
            ),
            "nominal_action_blocked_rate": float(
                np.mean(buf.shield_intervened[:t_len][active_mask])
            ),
            "deterministic_action_changed_rate": float(
                np.mean(buf.det_action_changed[:t_len][active_mask])
            ),
            "admissible_action_changed_rate": float(
                np.mean(buf.admissible_action_changed[:t_len][active_mask])
            ),
            "active_decision_count": int(active_count),
            "nominal_blocked_count": int(np.sum(buf.shield_intervened[:t_len][active_mask])),
            "decision_changed_count": int(np.sum(buf.det_action_changed[:t_len][active_mask])),
            "admissible_changed_count": int(np.sum(buf.admissible_action_changed[:t_len][active_mask])),
            "raw_act_dist": raw_act_dist,
            "raw_act_accel_frac": raw_act_accel_frac,
            "raw_act_brake_frac": raw_act_brake_frac,
            "shield_imitation_mode": imit_mode,
            "shield_imitation_loss": float(np.mean(shd_imit_losses)) if shd_imit_losses else 0.0,
            "safety_diag_available": bool(safety_diag_available_flag),
            "raw_unsafe_prob_mass": raw_unsafe_prob_mass,
            "autonomous_safe_selection_rate": autonomous_safe_selection_rate,
            "safety_nonempty_decision_count": safety_nonempty_count,
            "safety_empty_decision_count": safety_empty_count,
            "m3_target_divergence_count": m3_target_divergence_count,
            "m3_target_divergence_rate": m3_target_divergence_rate,
            "recovery_excluded_prob_mass": recovery_excluded_prob_mass,
            "recovery_excluded_prob_mass_on_divergent": recovery_excluded_prob_mass_on_divergent,
            "lr": cur_lr,
            "epochs_ran": float(epochs_ran),
            "lagrangian_lambda": float(self.lagrangian.value),
            "shield_recalib_count": float(self.shield.recalib_count),
            "shield_tau0_front_near": float(self.shield.tau0_by_region.get("front_near", 0.0)),
            "init_ratio_max_dev": (
                first_mb_ratio_stats["init_ratio_max_dev"]
                if first_mb_ratio_stats is not None
                else 0.0
            ),
            "init_ratio_mean_dev": (
                first_mb_ratio_stats["init_ratio_mean_dev"]
                if first_mb_ratio_stats is not None
                else 0.0
            ),
            "init_ratio_p99_dev": (
                first_mb_ratio_stats["init_ratio_p99_dev"]
                if first_mb_ratio_stats is not None
                else 0.0
            ),
            "init_ratio_outlier_fraction": (
                first_mb_ratio_stats["init_ratio_outlier_fraction"]
                if first_mb_ratio_stats is not None
                else 0.0
            ),
        }

    def save_checkpoint(self, path: str | Path, *, extra: Mapping[str, Any] | None = None) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shield_sd = self.shield.state_dict()
        git_prov = get_git_provenance()
        cuda_rng_state: list[torch.Tensor] | None = None
        if torch.cuda.is_available():
            try:
                cuda_rng_state = [s.detach().cpu() for s in torch.cuda.get_rng_state_all()]
            except Exception:
                cuda_rng_state = None
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "git_commit": git_prov["git_commit"],
            "git_dirty": git_prov["git_dirty"],
            "config_hash": compute_config_hash(self.config.to_dict()),
            "algo_config": self.config.to_dict(),
            "env_meta": {
                **asdict(self.obs_layout),
                "state_dim": self.state_dim,
                "num_actions": self.num_actions,
            },
            "model_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "shield_state": shield_sd,
            "calibration_history": shield_sd.get("calibration_history", []),
            "lagrangian_state": self.lagrangian.state_dict(),
            "numpy_rng_state": self.rng.bit_generator.state,
            "global_numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state().detach().cpu(),
            "cuda_rng_state": cuda_rng_state,
            "total_env_steps": self.total_env_steps,
            "total_agent_steps": self.total_agent_steps,
            "update_count": self.update_count,
        }
        if extra is not None:
            payload["extra"] = dict(extra)
        torch.save(payload, str(dest))
        return dest

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Full resume load: restores model, optimizer (strict), shield+calibration history, Lagrangian, counters, and RNG."""
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        _validate_ckpt_schema(str(ckpt.get("schema_version", "")), self.config)
        self.obs_layout.check_compatible(_checkpoint_layout(ckpt))
        self.policy.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" not in ckpt or ckpt["optimizer_state_dict"] is None:
            raise ValueError(
                f"Checkpoint '{path}' is missing 'optimizer_state_dict'; cannot perform full resume. "
                "Use load_weights_only() / --init-weights for weight-only initialization."
            )
        try:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except ValueError as exc:
            raise ValueError(
                f"Failed to restore optimizer state from '{path}' during resume: {exc}. "
                "Use load_weights_only() / --init-weights if parameter groups intentionally changed."
            ) from exc
        if "shield_state" in ckpt and isinstance(ckpt["shield_state"], Mapping):
            shield_state = dict(ckpt["shield_state"])
            if "calibration_history" not in shield_state and "calibration_history" in ckpt:
                shield_state["calibration_history"] = ckpt["calibration_history"]
            self.shield.load_state_dict(shield_state, restore_calibration_history=True)
        elif "calibration_history" in ckpt:
            self.shield.load_state_dict(
                {"calibration_history": ckpt["calibration_history"]},
                restore_calibration_history=True,
            )
        if "lagrangian_state" in ckpt and isinstance(ckpt["lagrangian_state"], Mapping):
            self.lagrangian.load_state_dict(ckpt["lagrangian_state"])
        if "numpy_rng_state" in ckpt and isinstance(ckpt["numpy_rng_state"], Mapping):
            self.rng.bit_generator.state = dict(ckpt["numpy_rng_state"])
        if "global_numpy_rng_state" in ckpt and ckpt["global_numpy_rng_state"] is not None:
            np.random.set_state(ckpt["global_numpy_rng_state"])
        if "torch_rng_state" in ckpt and ckpt["torch_rng_state"] is not None:
            t_state = ckpt["torch_rng_state"]
            if isinstance(t_state, torch.Tensor):
                torch.set_rng_state(t_state.detach().to(device="cpu", dtype=torch.uint8))
        cuda_states = ckpt.get("cuda_rng_state")
        if cuda_states is not None and torch.cuda.is_available():
            if isinstance(cuda_states, (list, tuple)) and len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(
                    [s.detach().to(device="cpu", dtype=torch.uint8) for s in cuda_states]
                )
        self.total_env_steps = int(ckpt.get("total_env_steps", 0))
        self.total_agent_steps = int(ckpt.get("total_agent_steps", 0))
        self.update_count = int(ckpt.get("update_count", 0))
        return ckpt

    def load_weights_only(self, path: str | Path) -> dict[str, Any]:
        """Load model (and shield thresholds / lagrangian value if enabled) for curriculum transfer with step=0.

        Intentionally does NOT restore optimizer state, RNG state, calibration history queue, or step counters.
        """
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        _validate_ckpt_schema(str(ckpt.get("schema_version", "")), self.config)
        self.obs_layout.check_compatible(_checkpoint_layout(ckpt))
        self.policy.load_state_dict(ckpt["model_state_dict"])
        if (
            not self.shield.static_calib
            and "shield_state" in ckpt
            and isinstance(ckpt["shield_state"], Mapping)
        ):
            self.shield.load_state_dict(ckpt["shield_state"], restore_calibration_history=False)
        if (
            self.config.use_lagrangian
            and "lagrangian_state" in ckpt
            and isinstance(ckpt["lagrangian_state"], Mapping)
        ):
            saved_lag = ckpt["lagrangian_state"]
            if saved_lag.get("enabled", True) and "value" in saved_lag:
                self.lagrangian.value = float(
                    np.clip(float(saved_lag["value"]), 0.0, self.lagrangian.lambda_max)
                )
        return ckpt
