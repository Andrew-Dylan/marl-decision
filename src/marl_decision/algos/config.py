"""Configuration schema for IPPO / MAPPO and M1-M4 ablation flags."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from typing import Any

SCHEMA_VERSION: str = "mdp_v2_2.0"
COMPATIBLE_SCHEMA_VERSIONS: frozenset[str] = frozenset({"mdp_v2_1.0", "mdp_v2_2.0"})
VALID_SHIELD_IMITATION_MODES: frozenset[str] = frozenset({"off", "legacy", "safety_only"})


@dataclass
class AlgoConfig:
    """Unified full-stack MARL algorithm configuration with explicit M1-M4 ablation flags."""

    algo: str = "mappo"
    parameter_sharing: bool = True
    centralized_critic: bool = True
    use_action_mask: bool = True

    # Modular architecture & innovation flags (all advanced flags default False)
    use_recurrent: bool = False
    use_entity_attn: bool = False
    use_belief: bool = False
    belief_dim: int = 18
    belief_loss_coef: float = 0.5
    belief_pos_weight: float = 4.0
    detach_belief_to_actor: bool = True
    use_shield: bool = False
    shield_ttc_threshold: float = 3.0
    shield_hard_ttc_threshold: float = 1.8
    shield_min_headway_m: float = 4.0
    shield_conformal_alpha: float = 0.10
    shield_default_tau0: float = 0.32
    shield_default_tau1: float = 0.16
    shield_creep_speed_mps: float = 4.5
    shield_calib_warmup_updates: int = 15
    shield_recalib_interval_updates: int = 5
    shield_calib_window_episodes: int = 40
    shield_min_calib_episodes: int = 20
    shield_static_calib: bool = False
    shield_ordered_projection: bool = True
    shield_imitation_coef: float = 0.0
    shield_imitation_mode: str = "legacy"
    shield_motor_vehicle_gating: bool = True
    shield_hysteresis_steps: int = 2
    shield_early_smooth_yield: bool = False
    freeze_actor_updates: int = 0
    use_lagrangian: bool = False

    # Cost & Lagrangian hyperparameters (costs logged in M1+M2 without gradient updates)
    cost_limit: float = 0.05
    lagrangian_lr: float = 1e-2
    lambda_init: float = 0.0
    lambda_max: float = 10.0
    cost_ttc_weight: float = 0.1
    cost_ttc_threshold: float = 2.0

    # Optimization & network hyperparameters
    lr: float = 3e-4
    belief_lr: float = 1e-3
    lr_anneal: bool = True
    target_kl: float | None = 0.025
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    clip_value_loss: bool = True
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    actor_hidden_dims: tuple[int, ...] = (128, 128)
    critic_hidden_dims: tuple[int, ...] = (256, 256)
    rnn_hidden_dim: int = 128
    entity_embed_dim: int = 48
    entity_num_heads: int = 4

    # Rollout & training schedule
    rollout_steps: int = 512
    seq_len: int = 16
    burn_in: int = 0
    num_minibatches: int = 8
    update_epochs: int = 8
    total_timesteps: int = 500_000
    eval_interval_updates: int = 20
    eval_episodes: int = 5
    eval_seed: int | None = None
    eval_min_steps: int = 0
    save_interval_updates: int = 20
    device: str = "cpu"
    ratio_check_tol: float | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.algo = str(self.algo).strip().lower()
        if self.algo not in ("ippo", "mappo"):
            raise ValueError(f"Unsupported algo '{self.algo}'. Expected 'ippo' or 'mappo'.")
        if self.algo == "ippo":
            self.centralized_critic = False
        if int(self.belief_dim) not in (18, 24):
            raise ValueError(f"Unsupported belief_dim={self.belief_dim}; expected 18 or 24.")
        self.belief_dim = int(self.belief_dim)
        self.shield_imitation_coef = float(self.shield_imitation_coef)
        if not math.isfinite(self.shield_imitation_coef) or self.shield_imitation_coef < 0.0:
            raise ValueError(
                f"Invalid shield_imitation_coef={self.shield_imitation_coef}; expected finite value >= 0."
            )
        self.shield_imitation_mode = str(self.shield_imitation_mode).strip().lower()
        if self.shield_imitation_mode not in VALID_SHIELD_IMITATION_MODES:
            raise ValueError(
                f"Unsupported shield_imitation_mode '{self.shield_imitation_mode}'. "
                f"Expected one of {sorted(VALID_SHIELD_IMITATION_MODES)}."
            )
        if self.target_kl is not None:
            self.target_kl = float(self.target_kl)
        if self.ratio_check_tol is not None:
            self.ratio_check_tol = float(self.ratio_check_tol)
        self.actor_hidden_dims = tuple(int(h) for h in self.actor_hidden_dims)
        self.critic_hidden_dims = tuple(int(h) for h in self.critic_hidden_dims)
        if not self.actor_hidden_dims or not self.critic_hidden_dims:
            raise ValueError("actor_hidden_dims and critic_hidden_dims must be non-empty.")

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> AlgoConfig:
        """Build ``AlgoConfig`` from a YAML dictionary (supporting legacy keys)."""
        algo = str(cfg.get("algo", "mappo")).strip().lower()
        legacy_hidden = cfg.get("hidden_dims")
        default_actor = legacy_hidden if legacy_hidden is not None else (128, 128)
        default_critic = (
            legacy_hidden if (legacy_hidden is not None and algo == "ippo") else (256, 256)
        )
        raw_target_kl = cfg.get("target_kl", 0.025)
        target_kl = None if raw_target_kl is None else float(raw_target_kl)
        return cls(
            algo=algo,
            parameter_sharing=bool(cfg.get("parameter_sharing", True)),
            centralized_critic=bool(
                cfg.get("centralized_critic", algo != "ippo")
            ),
            use_action_mask=bool(cfg.get("use_action_mask", True)),
            use_recurrent=bool(cfg.get("use_recurrent", False)),
            use_entity_attn=bool(cfg.get("use_entity_attn", False)),
            use_belief=bool(cfg.get("use_belief", False)),
            belief_dim=int(cfg.get("belief_dim", 18)),
            belief_loss_coef=float(cfg.get("belief_loss_coef", 0.5)),
            belief_pos_weight=float(cfg.get("belief_pos_weight", 4.0)),
            detach_belief_to_actor=bool(cfg.get("detach_belief_to_actor", True)),
            use_shield=bool(cfg.get("use_shield", False)),
            shield_ttc_threshold=float(cfg.get("shield_ttc_threshold", 3.0)),
            shield_hard_ttc_threshold=float(cfg.get("shield_hard_ttc_threshold", 1.8)),
            shield_min_headway_m=float(cfg.get("shield_min_headway_m", 4.0)),
            shield_conformal_alpha=float(cfg.get("shield_conformal_alpha", 0.10)),
            shield_default_tau0=float(cfg.get("shield_default_tau0", 0.32)),
            shield_default_tau1=float(cfg.get("shield_default_tau1", 0.16)),
            shield_creep_speed_mps=float(cfg.get("shield_creep_speed_mps", 4.5)),
            shield_calib_warmup_updates=int(cfg.get("shield_calib_warmup_updates", 15)),
            shield_recalib_interval_updates=int(
                cfg.get("shield_recalib_interval_updates", 5)
            ),
            shield_calib_window_episodes=int(cfg.get("shield_calib_window_episodes", 40)),
            shield_min_calib_episodes=int(cfg.get("shield_min_calib_episodes", 20)),
            shield_static_calib=bool(cfg.get("shield_static_calib", False)),
            shield_ordered_projection=bool(cfg.get("shield_ordered_projection", True)),
            shield_imitation_coef=float(cfg.get("shield_imitation_coef", 0.0)),
            shield_imitation_mode=str(cfg.get("shield_imitation_mode", "legacy")),
            shield_motor_vehicle_gating=bool(cfg.get("shield_motor_vehicle_gating", True)),
            shield_hysteresis_steps=int(cfg.get("shield_hysteresis_steps", 2)),
            shield_early_smooth_yield=bool(cfg.get("shield_early_smooth_yield", False)),
            freeze_actor_updates=int(cfg.get("freeze_actor_updates", 0)),
            use_lagrangian=bool(cfg.get("use_lagrangian", False)),
            cost_limit=float(cfg.get("cost_limit", 0.05)),
            lagrangian_lr=float(cfg.get("lagrangian_lr", 1e-2)),
            lambda_init=float(cfg.get("lambda_init", 0.0)),
            lambda_max=float(cfg.get("lambda_max", 10.0)),
            cost_ttc_weight=float(cfg.get("cost_ttc_weight", 0.1)),
            cost_ttc_threshold=float(cfg.get("cost_ttc_threshold", 2.0)),
            lr=float(cfg.get("lr", 3e-4)),
            belief_lr=float(cfg.get("belief_lr", 1e-3)),
            lr_anneal=bool(cfg.get("lr_anneal", True)),
            target_kl=target_kl,
            gamma=float(cfg.get("gamma", 0.99)),
            gae_lambda=float(cfg.get("gae_lambda", 0.95)),
            clip_eps=float(cfg.get("clip_eps", 0.2)),
            value_coef=float(cfg.get("value_coef", 0.5)),
            clip_value_loss=bool(cfg.get("clip_value_loss", True)),
            entropy_coef=float(cfg.get("entropy_coef", 0.01)),
            max_grad_norm=float(cfg.get("max_grad_norm", 0.5)),
            actor_hidden_dims=tuple(cfg.get("actor_hidden_dims", default_actor)),
            critic_hidden_dims=tuple(cfg.get("critic_hidden_dims", default_critic)),
            rnn_hidden_dim=int(cfg.get("rnn_hidden_dim", 128)),
            entity_embed_dim=int(cfg.get("entity_embed_dim", 48)),
            entity_num_heads=int(cfg.get("entity_num_heads", 4)),
            rollout_steps=int(cfg.get("rollout_steps", cfg.get("batch_size", 512))),
            seq_len=int(cfg.get("seq_len", 16)),
            burn_in=int(cfg.get("burn_in", 0)),
            num_minibatches=int(cfg.get("num_minibatches", 8)),
            update_epochs=int(cfg.get("update_epochs", 8)),
            total_timesteps=int(cfg.get("total_timesteps", 500_000)),
            eval_interval_updates=int(cfg.get("eval_interval_updates", 20)),
            eval_episodes=int(cfg.get("eval_episodes", 5)),
            eval_seed=(
                None if cfg.get("eval_seed") is None else int(cfg.get("eval_seed"))
            ),
            eval_min_steps=int(cfg.get("eval_min_steps", 0)),
            save_interval_updates=int(cfg.get("save_interval_updates", 20)),
            device=str(cfg.get("device", "cpu")),
            ratio_check_tol=(
                None if cfg.get("ratio_check_tol") is None else float(cfg.get("ratio_check_tol"))
            ),
            schema_version=str(cfg.get("schema_version", SCHEMA_VERSION)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain JSON/checkpoint-friendly dictionary."""
        out = asdict(self)
        out["actor_hidden_dims"] = list(self.actor_hidden_dims)
        out["critic_hidden_dims"] = list(self.critic_hidden_dims)
        return out
