"""IPPO / MAPPO trainers and deterministic/stochastic checkpoint policy wrapper."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from marl_decision.algos.buffer import RolloutBuffer, compute_step_safety_cost
from marl_decision.algos.config import SCHEMA_VERSION, AlgoConfig
from marl_decision.algos.networks import ActorCriticPolicy
from marl_decision.algos.stubs import (
    BeliefModuleStub,
    LagrangianMultiplierStub,
    PreSamplingShieldStub,
    ensure_feasible_mask_np,
)


class CheckpointPolicy:
    """Inference wrapper for trained IPPO/MAPPO checkpoints (MLP, GRU, or EntityAttn-GRU)."""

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
        schema_version: str = SCHEMA_VERSION,
        stochastic: bool = False,
        device: str = "cpu",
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
        self.schema_version = str(schema_version)
        self.stochastic = bool(stochastic)
        self.device = torch.device(device)
        self._rnn_states: dict[str, torch.Tensor] = {}

    @classmethod
    def from_path(
        cls,
        checkpoint_path: str | Path,
        *,
        stochastic: bool = False,
        device: str = "cpu",
    ) -> CheckpointPolicy:
        """Load and validate a saved ``.pt`` checkpoint."""
        ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
        ckpt_schema = str(ckpt.get("schema_version", ""))
        if ckpt_schema != SCHEMA_VERSION:
            raise ValueError(
                f"Checkpoint schema_version mismatch: got '{ckpt_schema}', expected '{SCHEMA_VERSION}'."
            )
        algo_cfg = AlgoConfig.from_dict(ckpt["algo_config"])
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
            stochastic=stochastic,
            device=device,
        )

    def configure_env(self, env: Any) -> None:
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

    def reset(self, seed: int | None = None) -> None:
        """Clear recurrent hidden states for a new episode."""
        if seed is not None:
            torch.manual_seed(int(seed))
        self._rnn_states.clear()

    @torch.no_grad()
    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray | None = None,
        *,
        agent_id: str = "default",
        active: bool = True,
    ) -> int:
        if not active:
            self._rnn_states[agent_id] = self.policy.init_rnn_state(1, self.device)[0]
            if action_mask is not None:
                eff = ensure_feasible_mask_np(action_mask)
                return int(np.flatnonzero(eff)[0])
            return 0

        rnn_in = self._rnn_states.get(agent_id)
        if rnn_in is None:
            rnn_in = self.policy.init_rnn_state(1, self.device)[0]

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = (
            torch.as_tensor(action_mask, dtype=torch.bool, device=self.device).unsqueeze(0)
            if action_mask is not None
            else None
        )
        logits, next_rnn, _, _ = self.policy.forward_actor_step(
            obs_t,
            rnn_in.unsqueeze(0),
            env_mask=mask_t,
        )
        self._rnn_states[agent_id] = next_rnn[0].detach()
        if self.stochastic:
            return int(Categorical(logits=logits).sample().item())
        return int(logits.argmax(dim=-1).item())

    def select_actions(
        self,
        observations: Mapping[str, np.ndarray],
        infos: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, int]:
        actions: dict[str, int] = {}
        for aid, obs in observations.items():
            info = infos.get(aid, {}) if infos is not None else {}
            mask = info.get("action_mask")
            active = bool(info.get("active", True))
            actions[aid] = self.select_action(obs, mask, agent_id=aid, active=active)
        return actions


class MAPPOTrainer:
    """Single-process synchronous IPPO/MAPPO trainer supporting MLP, GRU, and EntityAttn-GRU."""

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
        self.config = algo_cfg
        self.device = torch.device(algo_cfg.device)
        self.rng = np.random.default_rng(seed)

        # Validate M3/M4 stubs at init so disabled flags incur zero cost & enabled flags fail cleanly
        self.belief_stub = BeliefModuleStub(
            enabled=algo_cfg.use_belief, belief_dim=algo_cfg.belief_dim
        )
        self.shield_stub = PreSamplingShieldStub(enabled=algo_cfg.use_shield)
        self.lagrangian_stub = LagrangianMultiplierStub(
            enabled=algo_cfg.use_lagrangian, lambda_init=algo_cfg.lambda_init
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
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=algo_cfg.lr, eps=1e-5)

        self.buffer = RolloutBuffer(
            rollout_steps=algo_cfg.rollout_steps,
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            rnn_hidden_dim=algo_cfg.rnn_hidden_dim,
            belief_dim=algo_cfg.belief_dim,
        )

        # Persistent episode rollout cursor
        self._cur_obs: dict[str, np.ndarray] | None = None
        self._cur_infos: dict[str, dict[str, Any]] = {}
        self._cur_rnn = np.zeros((self.num_agents, algo_cfg.rnn_hidden_dim), dtype=np.float32)
        self._episode_id: int = 0
        self._step_in_ep: int = 0
        self._cur_ep_returns: dict[str, float] = {}
        self._cur_ep_cost_sum: float = 0.0
        self._cur_ep_active_agent_steps: int = 0

        self.total_env_steps: int = 0
        self.total_agent_steps: int = 0
        self.update_count: int = 0
        self.completed_episodes: list[dict[str, Any]] = []

    def reset_rollout_cursor(self) -> None:
        """Reset cached rollout cursor (call before recreating a fresh train env)."""
        self._cur_obs = None
        self._cur_infos = {}
        self._cur_rnn.fill(0.0)
        self._step_in_ep = 0
        self._cur_ep_returns = {}
        self._cur_ep_cost_sum = 0.0
        self._cur_ep_active_agent_steps = 0

    def _start_episode(self, env: Any) -> None:
        ep_seed = int(self.rng.integers(0, 2**31 - 1))
        obs, infos = env.reset(seed=ep_seed)
        self._cur_obs = obs
        self._cur_infos = infos
        self._cur_rnn.fill(0.0)
        self._episode_id += 1
        self._step_in_ep = 0
        self._cur_ep_returns = {aid: 0.0 for aid in self.agent_ids}
        self._cur_ep_cost_sum = 0.0
        self._cur_ep_active_agent_steps = 0

    def collect_rollout(self, env: Any) -> RolloutBuffer:
        """Collect ``config.rollout_steps`` synchronous transitions and compute GAE."""
        self.policy.eval()
        self.buffer.reset()

        if self._cur_obs is None or not env.agents:
            self._start_episode(env)

        for _ in range(self.config.rollout_steps):
            assert self._cur_obs is not None
            g_state = env.state()
            obs_arr = np.zeros((self.num_agents, self.obs_dim), dtype=np.float32)
            env_mask_arr = np.ones((self.num_agents, self.num_actions), dtype=bool)
            was_active_arr = np.zeros((self.num_agents,), dtype=bool)

            for i, aid in enumerate(self.agent_ids):
                if aid in self._cur_obs:
                    obs_arr[i] = self._cur_obs[aid]
                info = self._cur_infos.get(aid, {})
                if "action_mask" in info:
                    env_mask_arr[i] = np.asarray(info["action_mask"], dtype=bool)
                was_active_arr[i] = bool(info.get("active", False))

            shield_mask_arr = self.shield_stub.get_shield_mask(env_mask_arr)
            rnn_in_np = self._cur_rnn.copy()

            obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
            g_state_t = torch.as_tensor(
                np.broadcast_to(g_state[None, :], (self.num_agents, self.state_dim)).copy(),
                dtype=torch.float32,
                device=self.device,
            )
            rnn_t = torch.as_tensor(rnn_in_np, dtype=torch.float32, device=self.device)
            env_mask_t = torch.as_tensor(env_mask_arr, dtype=torch.bool, device=self.device)
            shield_mask_t = torch.as_tensor(shield_mask_arr, dtype=torch.bool, device=self.device)

            acts_t, logp_t, val_t, next_rnn_t, eff_mask_t, intervened_t = (
                self.policy.act_and_value(
                    obs_t,
                    g_state_t if self.config.centralized_critic else None,
                    rnn_t,
                    env_mask=env_mask_t,
                    shield_mask=shield_mask_t,
                    deterministic=False,
                )
            )

            acts_np = acts_t.cpu().numpy()
            logp_np = logp_t.cpu().numpy()
            val_np = val_t.cpu().numpy()
            next_rnn_np = next_rnn_t.cpu().numpy()
            eff_mask_np = eff_mask_t.cpu().numpy()
            intervened_np = intervened_t.cpu().numpy()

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
                if aid in rewards:
                    r_val = float(rewards[aid])
                    rew_arr[i] = r_val
                    self._cur_ep_returns[aid] = self._cur_ep_returns.get(aid, 0.0) + r_val
                n_info = next_infos.get(aid, {})
                spawned_now = bool(n_info.get("spawned", False))
                in_step = aid in rewards
                pre_active = bool(was_active_arr[i] or (in_step and spawned_now))
                pre_active_arr[i] = pre_active
                term_arr[i] = bool(terms.get(aid, False))
                trunc_arr[i] = bool(truncs.get(aid, False))
                post_active_arr[i] = bool(n_info.get("active", False))

                if pre_active:
                    c_val = compute_step_safety_cost(
                        n_info,
                        w_ttc=self.config.cost_ttc_weight,
                        ttc_threshold=self.config.cost_ttc_threshold,
                    )
                    cost_arr[i] = c_val
                    self._cur_ep_cost_sum += c_val
                    self._cur_ep_active_agent_steps += 1
                    intervened_np[i] = bool(intervened_np[i])
                else:
                    intervened_np[i] = False

            trunc_boot_arr = np.zeros((self.num_agents,), dtype=np.float32)
            if np.any(trunc_arr & pre_active_arr):
                with torch.no_grad():
                    n_obs_t = torch.as_tensor(next_obs_arr, dtype=torch.float32, device=self.device)
                    n_gs_t = torch.as_tensor(
                        np.broadcast_to(next_g_state[None, :], (self.num_agents, self.state_dim)).copy(),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    boot_v = (
                        self.policy.forward_value(
                            n_obs_t,
                            n_gs_t if self.config.centralized_critic else None,
                        )
                        .cpu()
                        .numpy()
                    )
                    trunc_boot_arr = np.where(trunc_arr & pre_active_arr, boot_v, 0.0).astype(
                        np.float32
                    )

            self.buffer.add(
                obs=obs_arr,
                next_obs=next_obs_arr,
                global_state=g_state,
                next_global_state=next_g_state,
                actions=acts_np,
                logprobs=logp_np,
                rewards=rew_arr,
                costs=cost_arr,
                reward_values=val_np,
                cost_values=np.zeros((self.num_agents,), dtype=np.float32),
                terminated=term_arr,
                truncated=trunc_arr,
                pre_step_active=pre_active_arr,
                trunc_bootstrap_values=trunc_boot_arr,
                env_action_mask=env_mask_arr,
                shield_mask=shield_mask_arr,
                effective_mask=eff_mask_np,
                shield_intervened=intervened_np,
                rnn_states=rnn_in_np,
                episode_id=self._episode_id,
                step_id=self._step_in_ep,
                belief_targets=self.belief_stub.zero_targets(self.num_agents),
            )

            self.total_env_steps += 1
            self.total_agent_steps += int(np.sum(pre_active_arr))
            self._step_in_ep += 1

            # Keep RNN state only for still-active continuing agents; zero all others
            keep_rnn = post_active_arr & (~term_arr) & (~trunc_arr)
            self._cur_rnn = np.where(keep_rnn[:, None], next_rnn_np, 0.0).astype(np.float32)

            if not env.agents:
                ep_m: dict[str, Any] | None = None
                for info in next_infos.values():
                    if "episode_metrics" in info:
                        ep_m = dict(info["episode_metrics"])
                        break
                if ep_m is None:
                    ep_m = env.get_episode_metrics().to_dict()
                ep_m["episode_id"] = self._episode_id
                ep_m["mean_av_return"] = float(np.mean(list(self._cur_ep_returns.values())))
                ep_m["mean_step_cost"] = (
                    self._cur_ep_cost_sum / max(self._cur_ep_active_agent_steps, 1)
                )
                self.completed_episodes.append(ep_m)
                self._start_episode(env)
            else:
                self._cur_obs = next_obs
                self._cur_infos = next_infos

        # Compute bootstrap value for rollout tail
        last_boot = np.zeros((self.num_agents,), dtype=np.float32)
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
                v_tail = (
                    self.policy.forward_value(
                        t_obs_t, t_gs_t if self.config.centralized_critic else None
                    )
                    .cpu()
                    .numpy()
                )
                last_boot = np.where(tail_active, v_tail, 0.0).astype(np.float32)

        self.buffer.compute_returns_and_advantages(
            last_boot,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
        )
        return self.buffer

    def update(self, buffer: RolloutBuffer | None = None) -> dict[str, float]:
        """Run PPO/MAPPO optimization epochs over active rollout transitions."""
        buf = self.buffer if buffer is None else buffer
        self.policy.train()
        t_len = buf.ptr
        active_mask = buf.pre_step_active[:t_len]
        active_count = int(np.sum(active_mask))
        if active_count == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
                "grad_norm": 0.0,
                "explained_variance": 0.0,
                "active_steps": 0.0,
                "mean_step_reward": 0.0,
                "mean_step_cost": float(np.mean(buf.costs[:t_len])) if t_len else 0.0,
                "shield_intervention_rate": 0.0,
            }

        pg_losses, vf_losses, entropies, kls, clip_fracs, g_norms = [], [], [], [], [], []

        for _ in range(self.config.update_epochs):
            if self.config.use_recurrent:
                for mb in buf.iter_sequence_minibatches(
                    seq_len=self.config.seq_len,
                    burn_in=self.config.burn_in,
                    num_minibatches=self.config.num_minibatches,
                    rng=self.rng,
                    device=self.device,
                ):
                    logits_seq, _ = self.policy.forward_actor_seq(
                        mb["obs"],
                        mb["init_rnn"],
                        eff_mask_seq=mb["eff_masks"],
                        burn_in_obs=mb["burn_in_obs"],
                        burn_in_valid=mb["burn_in_valid"],
                    )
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

                    valid = mb["valid_mask"].float()
                    denom = valid.sum().clamp_min(1.0)

                    logratio = new_logp - mb["old_logprobs"]
                    ratio = torch.exp(logratio)
                    adv = mb["advantages"]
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

                    loss = pg_loss + self.config.value_coef * vf_loss - self.config.entropy_coef * ent_loss
                    self.optimizer.zero_grad()
                    loss.backward()
                    gn = float(
                        nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                    )
                    self.optimizer.step()

                    with torch.no_grad():
                        approx_kl = (((ratio - 1.0) - logratio) * valid).sum() / denom
                        clip_f = (
                            ((torch.abs(ratio - 1.0) > self.config.clip_eps).float() * valid).sum()
                            / denom
                        )
                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    entropies.append(float(ent_loss.item()))
                    kls.append(float(approx_kl.item()))
                    clip_fracs.append(float(clip_f.item()))
                    g_norms.append(gn)
            else:
                for mb in buf.iter_flat_minibatches(
                    self.config.num_minibatches,
                    self.rng,
                    device=self.device,
                ):
                    logits, _, _, _ = self.policy.forward_actor_step(
                        mb.obs,
                        env_mask=mb.eff_masks,
                    )
                    dist = Categorical(logits=logits)
                    new_logp = dist.log_prob(mb.actions)
                    entropy = dist.entropy().mean()
                    new_val = self.policy.forward_value(
                        mb.obs,
                        mb.global_states if self.config.centralized_critic else None,
                    )

                    logratio = new_logp - mb.old_logprobs
                    ratio = torch.exp(logratio)
                    pg1 = -mb.advantages * ratio
                    pg2 = -mb.advantages * torch.clamp(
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

                    loss = pg_loss + self.config.value_coef * vf_loss - self.config.entropy_coef * entropy
                    self.optimizer.zero_grad()
                    loss.backward()
                    gn = float(
                        nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                    )
                    self.optimizer.step()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - logratio).mean()
                        clip_f = (torch.abs(ratio - 1.0) > self.config.clip_eps).float().mean()
                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    entropies.append(float(entropy.item()))
                    kls.append(float(approx_kl.item()))
                    clip_fracs.append(float(clip_f.item()))
                    g_norms.append(gn)

        self.update_count += 1
        y_pred = buf.reward_values[:t_len][active_mask]
        y_true = buf.returns[:t_len][active_mask]
        var_y = float(np.var(y_true))
        explained_var = (1.0 - float(np.var(y_true - y_pred)) / var_y) if var_y > 1e-8 else 0.0

        return {
            "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "value_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "grad_norm": float(np.mean(g_norms)) if g_norms else 0.0,
            "explained_variance": float(explained_var),
            "active_steps": float(active_count),
            "mean_step_reward": float(np.mean(buf.rewards[:t_len][active_mask])),
            "mean_step_cost": float(np.mean(buf.costs[:t_len][active_mask])),
            "shield_intervention_rate": float(
                np.mean(buf.shield_intervened[:t_len][active_mask])
            ),
        }

    def save_checkpoint(self, path: str | Path, *, extra: Mapping[str, Any] | None = None) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "algo_config": self.config.to_dict(),
            "env_meta": {
                "obs_dim": self.obs_dim,
                "state_dim": self.state_dim,
                "num_actions": self.num_actions,
                "ego_dim": self.ego_dim,
                "max_cyclists": self.max_cyclists,
                "max_vehicles": self.max_vehicles,
            },
            "model_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "total_env_steps": self.total_env_steps,
            "total_agent_steps": self.total_agent_steps,
            "update_count": self.update_count,
        }
        if extra is not None:
            payload["extra"] = dict(extra)
        torch.save(payload, str(dest))
        return dest

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        if str(ckpt.get("schema_version", "")) != SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible checkpoint schema_version: {ckpt.get('schema_version')}"
            )
        self.policy.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.total_env_steps = int(ckpt.get("total_env_steps", 0))
        self.total_agent_steps = int(ckpt.get("total_agent_steps", 0))
        self.update_count = int(ckpt.get("update_count", 0))
        return ckpt
