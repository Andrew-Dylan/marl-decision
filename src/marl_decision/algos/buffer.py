"""Full-stack RolloutBuffer with active-mask GAE, truncation bootstrap, and T_chunk sequence sampler."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def compute_step_safety_cost(
    info: Mapping[str, Any],
    *,
    w_ttc: float = 0.1,
    ttc_threshold: float = 2.0,
) -> float:
    """Compute scalar per-agent safety cost: ``collided + w_ttc * max(0, 1 - min_ttc / thr)``."""
    collided = 1.0 if bool(info.get("collided", False)) else 0.0
    breakdown = info.get("reward_breakdown", {})
    min_ttc = float(breakdown.get("min_ttc", 5.0)) if isinstance(breakdown, Mapping) else 5.0
    margin_pen = float(w_ttc) * max(0.0, 1.0 - min_ttc / max(float(ttc_threshold), 1e-6))
    return float(collided + margin_pen)


@dataclass
class RolloutBatch:
    """Flat minibatch dictionary wrapper returned by buffer samplers."""

    obs: torch.Tensor
    global_states: torch.Tensor
    actions: torch.Tensor
    old_logprobs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    old_values: torch.Tensor
    eff_masks: torch.Tensor
    belief_targets: torch.Tensor | None
    cost_returns: torch.Tensor
    cost_advantages: torch.Tensor
    old_cost_values: torch.Tensor
    env_masks: torch.Tensor | None = None
    safety_masks: torch.Tensor | None = None
    safe_masks: torch.Tensor | None = None
    recovery_masks: torch.Tensor | None = None
    diag_safety_masks: torch.Tensor | None = None
    diag_safe_masks: torch.Tensor | None = None
    diag_eff_masks: torch.Tensor | None = None
    safety_diag_available: torch.Tensor | None = None


class RolloutBuffer:
    """Episode-aware multi-agent rollout buffer supporting flat MLP and T_chunk GRU PPO."""

    def __init__(
        self,
        *,
        rollout_steps: int,
        num_agents: int,
        obs_dim: int,
        state_dim: int,
        num_actions: int,
        rnn_hidden_dim: int,
        belief_dim: int = 18,
        use_belief: bool = True,
    ) -> None:
        self.rollout_steps = int(rollout_steps)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.rnn_hidden_dim = int(rnn_hidden_dim)
        self.belief_dim = int(belief_dim)
        self.use_belief = bool(use_belief)

        t_max, n_ag = self.rollout_steps, self.num_agents
        self.obs = np.zeros((t_max, n_ag, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((t_max, n_ag, self.obs_dim), dtype=np.float32)
        self.global_states = np.zeros((t_max, self.state_dim), dtype=np.float32)
        self.next_global_states = np.zeros((t_max, self.state_dim), dtype=np.float32)

        self.actions = np.zeros((t_max, n_ag), dtype=np.int64)
        self.raw_actions = np.zeros((t_max, n_ag), dtype=np.int64)
        self.logprobs = np.zeros((t_max, n_ag), dtype=np.float32)
        self.rewards = np.zeros((t_max, n_ag), dtype=np.float32)
        self.costs = np.zeros((t_max, n_ag), dtype=np.float32)
        self.reward_values = np.zeros((t_max, n_ag), dtype=np.float32)
        self.cost_values = np.zeros((t_max, n_ag), dtype=np.float32)

        self.terminated = np.zeros((t_max, n_ag), dtype=bool)
        self.truncated = np.zeros((t_max, n_ag), dtype=bool)
        self.pre_step_active = np.zeros((t_max, n_ag), dtype=bool)
        self.trunc_bootstrap_values = np.zeros((t_max, n_ag), dtype=np.float32)
        self.trunc_cost_bootstrap_values = np.zeros((t_max, n_ag), dtype=np.float32)

        self.env_action_mask = np.ones((t_max, n_ag, self.num_actions), dtype=bool)
        self.shield_mask = np.ones((t_max, n_ag, self.num_actions), dtype=bool)
        self.safety_mask = np.ones((t_max, n_ag, self.num_actions), dtype=bool)
        self.safe_feasible_mask = np.ones((t_max, n_ag, self.num_actions), dtype=bool)
        self.recovery_mask = np.ones((t_max, n_ag, self.num_actions), dtype=bool)
        self.diag_safety_mask = np.ones((t_max, n_ag, self.num_actions), dtype=bool)
        self.diag_safe_feasible_mask = np.ones((t_max, n_ag, self.num_actions), dtype=bool)
        self.diag_effective_mask = np.ones((t_max, n_ag, self.num_actions), dtype=bool)
        self.has_diag_effective_mask = np.zeros((t_max, n_ag), dtype=bool)
        self.safety_diag_available = np.zeros((t_max, n_ag), dtype=bool)
        self.raw_unsafe_prob_mass = np.full((t_max, n_ag), np.nan, dtype=np.float32)
        self.autonomous_safe_selected = np.zeros((t_max, n_ag), dtype=bool)
        self.m3_target_diverged = np.zeros((t_max, n_ag), dtype=bool)
        self.recovery_excluded_prob_mass = np.full((t_max, n_ag), np.nan, dtype=np.float32)
        self.effective_mask = np.ones((t_max, n_ag, self.num_actions), dtype=bool)
        self.shield_intervened = np.zeros((t_max, n_ag), dtype=bool)
        self.det_action_changed = np.zeros((t_max, n_ag), dtype=bool)
        self.admissible_action_changed = np.zeros((t_max, n_ag), dtype=bool)

        self.belief_targets: np.ndarray | None = (
            np.zeros((t_max, n_ag, self.belief_dim), dtype=np.float32) if self.use_belief else None
        )
        self.belief_preds: np.ndarray | None = (
            np.zeros((t_max, n_ag, self.belief_dim), dtype=np.float32) if self.use_belief else None
        )
        self.rnn_states = np.zeros((t_max, n_ag, self.rnn_hidden_dim), dtype=np.float32)

        self.episode_ids = np.zeros((t_max,), dtype=np.int32)
        self.step_ids = np.zeros((t_max,), dtype=np.int32)

        self.advantages = np.zeros((t_max, n_ag), dtype=np.float32)
        self.returns = np.zeros((t_max, n_ag), dtype=np.float32)
        self.cost_advantages = np.zeros((t_max, n_ag), dtype=np.float32)
        self.cost_returns = np.zeros((t_max, n_ag), dtype=np.float32)
        self.ptr = 0

    def reset(self) -> None:
        self.ptr = 0

    def set_size(self, size: int) -> None:
        """Set active buffer length after random-access ``set_at()`` writes."""
        n = int(size)
        if not (0 <= n <= self.rollout_steps):
            raise ValueError(f"Buffer size {n} out of range [0, {self.rollout_steps}].")
        self.ptr = n

    def set_at(
        self,
        index: int,
        *,
        obs: np.ndarray,
        next_obs: np.ndarray,
        global_state: np.ndarray,
        next_global_state: np.ndarray,
        actions: np.ndarray,
        logprobs: np.ndarray,
        rewards: np.ndarray,
        costs: np.ndarray,
        reward_values: np.ndarray,
        cost_values: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        pre_step_active: np.ndarray,
        trunc_bootstrap_values: np.ndarray,
        env_action_mask: np.ndarray,
        shield_mask: np.ndarray,
        effective_mask: np.ndarray,
        shield_intervened: np.ndarray,
        rnn_states: np.ndarray,
        episode_id: int,
        step_id: int,
        belief_targets: np.ndarray | None = None,
        belief_preds: np.ndarray | None = None,
        trunc_cost_bootstrap_values: np.ndarray | None = None,
        raw_actions: np.ndarray | None = None,
        det_action_changed: np.ndarray | None = None,
        admissible_action_changed: np.ndarray | None = None,
        safety_mask: np.ndarray | None = None,
        recovery_mask: np.ndarray | None = None,
        diag_safety_mask: np.ndarray | None = None,
        diag_effective_mask: np.ndarray | None = None,
        safety_diag_available: np.ndarray | None = None,
        raw_unsafe_prob_mass: np.ndarray | None = None,
        autonomous_safe_selected: np.ndarray | None = None,
        m3_target_diverged: np.ndarray | None = None,
        recovery_excluded_prob_mass: np.ndarray | None = None,
    ) -> None:
        """Write one transition directly at slot ``index`` (used by vectorized rollouts)."""
        t = int(index)
        if not (0 <= t < self.rollout_steps):
            raise IndexError(f"Buffer slot {t} out of range [0, {self.rollout_steps}).")
        self.obs[t] = obs
        self.next_obs[t] = next_obs
        self.global_states[t] = global_state
        self.next_global_states[t] = next_global_state
        self.actions[t] = actions
        self.raw_actions[t] = actions if raw_actions is None else raw_actions
        self.logprobs[t] = logprobs
        self.rewards[t] = rewards
        self.costs[t] = costs
        self.reward_values[t] = reward_values
        self.cost_values[t] = cost_values
        self.terminated[t] = terminated
        self.truncated[t] = truncated
        self.pre_step_active[t] = pre_step_active
        self.trunc_bootstrap_values[t] = trunc_bootstrap_values
        if trunc_cost_bootstrap_values is not None:
            self.trunc_cost_bootstrap_values[t] = trunc_cost_bootstrap_values
        else:
            self.trunc_cost_bootstrap_values[t].fill(0.0)
        self.env_action_mask[t] = env_action_mask
        self.shield_mask[t] = shield_mask
        saf_m = shield_mask if safety_mask is None else safety_mask
        self.safety_mask[t] = saf_m
        env_b = np.asarray(env_action_mask, dtype=bool)
        self.safe_feasible_mask[t] = env_b & np.asarray(saf_m, dtype=bool)
        if recovery_mask is not None:
            self.recovery_mask[t] = recovery_mask
        else:
            self.recovery_mask[t].fill(True)
        diag_saf = saf_m if diag_safety_mask is None else diag_safety_mask
        self.diag_safety_mask[t] = diag_saf
        self.diag_safe_feasible_mask[t] = env_b & np.asarray(diag_saf, dtype=bool)
        if diag_effective_mask is not None:
            self.diag_effective_mask[t] = diag_effective_mask
            self.has_diag_effective_mask[t].fill(True)
        else:
            self.diag_effective_mask[t] = effective_mask
            self.has_diag_effective_mask[t].fill(False)
        if safety_diag_available is not None:
            self.safety_diag_available[t] = safety_diag_available
        else:
            self.safety_diag_available[t].fill(
                bool(diag_safety_mask is not None or safety_mask is not None)
            )
        if raw_unsafe_prob_mass is not None:
            self.raw_unsafe_prob_mass[t] = raw_unsafe_prob_mass
        else:
            self.raw_unsafe_prob_mass[t].fill(np.nan)
        if autonomous_safe_selected is not None:
            self.autonomous_safe_selected[t] = autonomous_safe_selected
        else:
            self.autonomous_safe_selected[t].fill(False)
        if m3_target_diverged is not None:
            self.m3_target_diverged[t] = m3_target_diverged
        else:
            self.m3_target_diverged[t].fill(False)
        if recovery_excluded_prob_mass is not None:
            self.recovery_excluded_prob_mass[t] = recovery_excluded_prob_mass
        else:
            self.recovery_excluded_prob_mass[t].fill(np.nan)
        self.effective_mask[t] = effective_mask
        self.shield_intervened[t] = shield_intervened
        if det_action_changed is not None:
            self.det_action_changed[t] = det_action_changed
        else:
            self.det_action_changed[t] = shield_intervened
        if admissible_action_changed is not None:
            self.admissible_action_changed[t] = admissible_action_changed
        else:
            self.admissible_action_changed[t].fill(False)
        self.rnn_states[t] = rnn_states
        if self.belief_targets is not None:
            if belief_targets is not None:
                self.belief_targets[t] = belief_targets
            else:
                self.belief_targets[t].fill(0.0)
        if self.belief_preds is not None:
            if belief_preds is not None:
                self.belief_preds[t] = belief_preds
            else:
                self.belief_preds[t].fill(0.0)
        self.episode_ids[t] = int(episode_id)
        self.step_ids[t] = int(step_id)

    def add(
        self,
        *,
        obs: np.ndarray,
        next_obs: np.ndarray,
        global_state: np.ndarray,
        next_global_state: np.ndarray,
        actions: np.ndarray,
        logprobs: np.ndarray,
        rewards: np.ndarray,
        costs: np.ndarray,
        reward_values: np.ndarray,
        cost_values: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        pre_step_active: np.ndarray,
        trunc_bootstrap_values: np.ndarray,
        env_action_mask: np.ndarray,
        shield_mask: np.ndarray,
        effective_mask: np.ndarray,
        shield_intervened: np.ndarray,
        rnn_states: np.ndarray,
        episode_id: int,
        step_id: int,
        belief_targets: np.ndarray | None = None,
        belief_preds: np.ndarray | None = None,
        trunc_cost_bootstrap_values: np.ndarray | None = None,
        raw_actions: np.ndarray | None = None,
        det_action_changed: np.ndarray | None = None,
        admissible_action_changed: np.ndarray | None = None,
        safety_mask: np.ndarray | None = None,
        recovery_mask: np.ndarray | None = None,
        diag_safety_mask: np.ndarray | None = None,
        diag_effective_mask: np.ndarray | None = None,
        safety_diag_available: np.ndarray | None = None,
        raw_unsafe_prob_mass: np.ndarray | None = None,
        autonomous_safe_selected: np.ndarray | None = None,
        m3_target_diverged: np.ndarray | None = None,
        recovery_excluded_prob_mass: np.ndarray | None = None,
    ) -> None:
        if self.ptr >= self.rollout_steps:
            raise IndexError(f"RolloutBuffer is full ({self.rollout_steps} steps).")
        self.set_at(
            self.ptr,
            obs=obs,
            next_obs=next_obs,
            global_state=global_state,
            next_global_state=next_global_state,
            actions=actions,
            logprobs=logprobs,
            rewards=rewards,
            costs=costs,
            reward_values=reward_values,
            cost_values=cost_values,
            terminated=terminated,
            truncated=truncated,
            pre_step_active=pre_step_active,
            trunc_bootstrap_values=trunc_bootstrap_values,
            env_action_mask=env_action_mask,
            shield_mask=shield_mask,
            effective_mask=effective_mask,
            shield_intervened=shield_intervened,
            rnn_states=rnn_states,
            episode_id=episode_id,
            step_id=step_id,
            belief_targets=belief_targets,
            belief_preds=belief_preds,
            trunc_cost_bootstrap_values=trunc_cost_bootstrap_values,
            raw_actions=raw_actions,
            det_action_changed=det_action_changed,
            admissible_action_changed=admissible_action_changed,
            safety_mask=safety_mask,
            recovery_mask=recovery_mask,
            diag_safety_mask=diag_safety_mask,
            diag_effective_mask=diag_effective_mask,
            safety_diag_available=safety_diag_available,
            raw_unsafe_prob_mass=raw_unsafe_prob_mass,
            autonomous_safe_selected=autonomous_safe_selected,
            m3_target_diverged=m3_target_diverged,
            recovery_excluded_prob_mass=recovery_excluded_prob_mass,
        )
        self.ptr += 1

    def compute_returns_and_advantages(
        self,
        last_bootstrap_values: np.ndarray,
        *,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        last_cost_bootstrap_values: np.ndarray | None = None,
        segment_bootstrap_values: Mapping[int, np.ndarray] | None = None,
        segment_cost_bootstrap_values: Mapping[int, np.ndarray] | None = None,
    ) -> None:
        """Compute active-masked GAE with exact terminated (0) vs truncated (bootstrap) handling."""
        t_len = self.ptr
        if t_len <= 0:
            return

        self.advantages[:t_len].fill(0.0)
        self.returns[:t_len].fill(0.0)
        self.cost_advantages[:t_len].fill(0.0)
        self.cost_returns[:t_len].fill(0.0)

        for ag in range(self.num_agents):
            gae_r = 0.0
            gae_c = 0.0
            for t in range(t_len - 1, -1, -1):
                if not self.pre_step_active[t, ag]:
                    gae_r = 0.0
                    gae_c = 0.0
                    continue

                if self.terminated[t, ag]:
                    next_vr = 0.0
                    next_vc = 0.0
                    next_gae_r = 0.0
                    next_gae_c = 0.0
                elif self.truncated[t, ag]:
                    next_vr = float(self.trunc_bootstrap_values[t, ag])
                    next_vc = float(self.trunc_cost_bootstrap_values[t, ag])
                    next_gae_r = 0.0
                    next_gae_c = 0.0
                elif segment_bootstrap_values is not None and t in segment_bootstrap_values:
                    next_vr = float(segment_bootstrap_values[t][ag])
                    next_vc = (
                        float(segment_cost_bootstrap_values[t][ag])
                        if (
                            segment_cost_bootstrap_values is not None
                            and t in segment_cost_bootstrap_values
                        )
                        else 0.0
                    )
                    next_gae_r = 0.0
                    next_gae_c = 0.0
                elif (
                    t == t_len - 1
                    or self.episode_ids[t + 1] != self.episode_ids[t]
                    or not self.pre_step_active[t + 1, ag]
                ):
                    next_vr = float(last_bootstrap_values[ag]) if t == t_len - 1 else 0.0
                    next_vc = (
                        float(last_cost_bootstrap_values[ag])
                        if (t == t_len - 1 and last_cost_bootstrap_values is not None)
                        else 0.0
                    )
                    next_gae_r = 0.0
                    next_gae_c = 0.0
                else:
                    next_vr = float(self.reward_values[t + 1, ag])
                    next_vc = float(self.cost_values[t + 1, ag])
                    next_gae_r = gae_r
                    next_gae_c = gae_c

                delta_r = self.rewards[t, ag] + gamma * next_vr - self.reward_values[t, ag]
                gae_r = delta_r + gamma * gae_lambda * next_gae_r
                self.advantages[t, ag] = gae_r
                self.returns[t, ag] = gae_r + self.reward_values[t, ag]

                delta_c = self.costs[t, ag] + gamma * next_vc - self.cost_values[t, ag]
                gae_c = delta_c + gamma * gae_lambda * next_gae_c
                self.cost_advantages[t, ag] = gae_c
                self.cost_returns[t, ag] = gae_c + self.cost_values[t, ag]

        # Normalize advantages STRICTLY over active steps
        active = self.pre_step_active[:t_len]
        if np.any(active):
            act_adv = self.advantages[:t_len][active]
            mean_r = float(np.mean(act_adv))
            std_r = float(np.std(act_adv))
            self.advantages[:t_len][active] = (act_adv - mean_r) / max(std_r, 1e-8)

            act_cadv = self.cost_advantages[:t_len][active]
            mean_c = float(np.mean(act_cadv))
            std_c = float(np.std(act_cadv))
            self.cost_advantages[:t_len][active] = (act_cadv - mean_c) / max(std_c, 1e-8)

    def iter_flat_minibatches(
        self,
        num_minibatches: int,
        rng: np.random.Generator | None,
        *,
        device: torch.device | str = "cpu",
    ) -> Iterator[RolloutBatch]:
        """Yield flat minibatches strictly from ``pre_step_active`` transitions.

        When ``rng`` is ``None``, transitions are yielded in deterministic buffer order without
        consuming any RNG state (used by frozen-policy consistency audits).
        """
        t_len = self.ptr
        t_idx, ag_idx = np.nonzero(self.pre_step_active[:t_len])
        n_total = len(t_idx)
        if n_total == 0:
            return

        perm = np.arange(n_total) if rng is None else rng.permutation(n_total)
        k_mb = max(1, min(int(num_minibatches), n_total))
        splits = np.array_split(perm, k_mb)

        for idx in splits:
            if len(idx) == 0:
                continue
            ts = t_idx[idx]
            ags = ag_idx[idx]
            yield RolloutBatch(
                obs=torch.as_tensor(self.obs[ts, ags], dtype=torch.float32, device=device),
                global_states=torch.as_tensor(self.global_states[ts], dtype=torch.float32, device=device),
                actions=torch.as_tensor(self.actions[ts, ags], dtype=torch.int64, device=device),
                old_logprobs=torch.as_tensor(self.logprobs[ts, ags], dtype=torch.float32, device=device),
                returns=torch.as_tensor(self.returns[ts, ags], dtype=torch.float32, device=device),
                advantages=torch.as_tensor(self.advantages[ts, ags], dtype=torch.float32, device=device),
                old_values=torch.as_tensor(self.reward_values[ts, ags], dtype=torch.float32, device=device),
                eff_masks=torch.as_tensor(self.effective_mask[ts, ags], dtype=torch.bool, device=device),
                belief_targets=(
                    torch.as_tensor(
                        self.belief_targets[ts, ags], dtype=torch.float32, device=device
                    )
                    if self.belief_targets is not None
                    else None
                ),
                cost_returns=torch.as_tensor(
                    self.cost_returns[ts, ags], dtype=torch.float32, device=device
                ),
                cost_advantages=torch.as_tensor(
                    self.cost_advantages[ts, ags], dtype=torch.float32, device=device
                ),
                old_cost_values=torch.as_tensor(
                    self.cost_values[ts, ags], dtype=torch.float32, device=device
                ),
                env_masks=torch.as_tensor(
                    self.env_action_mask[ts, ags], dtype=torch.bool, device=device
                ),
                safety_masks=torch.as_tensor(
                    self.safety_mask[ts, ags], dtype=torch.bool, device=device
                ),
                safe_masks=torch.as_tensor(
                    self.safe_feasible_mask[ts, ags], dtype=torch.bool, device=device
                ),
                recovery_masks=torch.as_tensor(
                    self.recovery_mask[ts, ags], dtype=torch.bool, device=device
                ),
                diag_safety_masks=torch.as_tensor(
                    self.diag_safety_mask[ts, ags], dtype=torch.bool, device=device
                ),
                diag_safe_masks=torch.as_tensor(
                    self.diag_safe_feasible_mask[ts, ags], dtype=torch.bool, device=device
                ),
                diag_eff_masks=torch.as_tensor(
                    self.diag_effective_mask[ts, ags], dtype=torch.bool, device=device
                ),
                safety_diag_available=torch.as_tensor(
                    self.safety_diag_available[ts, ags], dtype=torch.bool, device=device
                ),
            )

    def extract_active_chunks(
        self,
        *,
        seq_len: int = 16,
    ) -> list[tuple[int, int, int, int]]:
        """Return ``(agent_idx, run_start_t, chunk_start_t, chunk_end_t)`` strictly within contiguous active runs."""
        t_len = self.ptr
        chunks: list[tuple[int, int, int, int]] = []
        s_len = max(1, int(seq_len))

        for ag in range(self.num_agents):
            t = 0
            while t < t_len:
                if not self.pre_step_active[t, ag]:
                    t += 1
                    continue
                ep_id = self.episode_ids[t]
                run_start = t
                while (
                    t < t_len
                    and self.pre_step_active[t, ag]
                    and self.episode_ids[t] == ep_id
                ):
                    ended_here = bool(self.terminated[t, ag] or self.truncated[t, ag])
                    t += 1
                    if ended_here:
                        break
                run_end = t
                for c_start in range(run_start, run_end, s_len):
                    c_end = min(run_end, c_start + s_len)
                    chunks.append((ag, run_start, c_start, c_end))
        return chunks

    def iter_sequence_minibatches(
        self,
        *,
        seq_len: int = 16,
        burn_in: int = 0,
        num_minibatches: int = 8,
        rng: np.random.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Yield ``T_chunk`` recurrent minibatches with optional masked burn-in prefixes.

        When ``rng`` is ``None``, chunks are yielded in deterministic order without consuming
        any RNG state (used by frozen-policy consistency audits).
        """
        chunks = self.extract_active_chunks(seq_len=seq_len)
        n_chunks = len(chunks)
        if n_chunks == 0:
            return

        s_len = max(1, int(seq_len))
        b_len = max(0, int(burn_in))
        perm = np.arange(n_chunks) if rng is None else rng.permutation(n_chunks)
        k_mb = max(1, min(int(num_minibatches), n_chunks))
        splits = np.array_split(perm, k_mb)

        for idx_arr in splits:
            if len(idx_arr) == 0:
                continue
            bsz = len(idx_arr)
            obs_b = np.zeros((bsz, s_len, self.obs_dim), dtype=np.float32)
            state_b = np.zeros((bsz, s_len, self.state_dim), dtype=np.float32)
            act_b = np.zeros((bsz, s_len), dtype=np.int64)
            logp_b = np.zeros((bsz, s_len), dtype=np.float32)
            ret_b = np.zeros((bsz, s_len), dtype=np.float32)
            adv_b = np.zeros((bsz, s_len), dtype=np.float32)
            val_b = np.zeros((bsz, s_len), dtype=np.float32)
            cost_ret_b = np.zeros((bsz, s_len), dtype=np.float32)
            cost_adv_b = np.zeros((bsz, s_len), dtype=np.float32)
            cost_val_b = np.zeros((bsz, s_len), dtype=np.float32)
            bel_b = (
                np.zeros((bsz, s_len, self.belief_dim), dtype=np.float32)
                if self.belief_targets is not None
                else None
            )
            mask_b = np.ones((bsz, s_len, self.num_actions), dtype=bool)
            env_mask_b = np.ones((bsz, s_len, self.num_actions), dtype=bool)
            safety_mask_b = np.ones((bsz, s_len, self.num_actions), dtype=bool)
            safe_mask_b = np.ones((bsz, s_len, self.num_actions), dtype=bool)
            recovery_mask_b = np.ones((bsz, s_len, self.num_actions), dtype=bool)
            diag_safety_mask_b = np.ones((bsz, s_len, self.num_actions), dtype=bool)
            diag_safe_mask_b = np.ones((bsz, s_len, self.num_actions), dtype=bool)
            diag_eff_mask_b = np.ones((bsz, s_len, self.num_actions), dtype=bool)
            diag_avail_b = np.zeros((bsz, s_len), dtype=bool)
            valid_b = np.zeros((bsz, s_len), dtype=bool)
            init_rnn_b = np.zeros((bsz, self.rnn_hidden_dim), dtype=np.float32)

            burn_obs_b = np.zeros((bsz, b_len, self.obs_dim), dtype=np.float32)
            burn_valid_b = np.zeros((bsz, b_len), dtype=bool)

            for bi, c_idx in enumerate(idx_arr):
                ag, run_start, c_start, c_end = chunks[int(c_idx)]
                chunk_k = c_end - c_start
                obs_b[bi, :chunk_k] = self.obs[c_start:c_end, ag]
                state_b[bi, :chunk_k] = self.global_states[c_start:c_end]
                act_b[bi, :chunk_k] = self.actions[c_start:c_end, ag]
                logp_b[bi, :chunk_k] = self.logprobs[c_start:c_end, ag]
                ret_b[bi, :chunk_k] = self.returns[c_start:c_end, ag]
                adv_b[bi, :chunk_k] = self.advantages[c_start:c_end, ag]
                val_b[bi, :chunk_k] = self.reward_values[c_start:c_end, ag]
                cost_ret_b[bi, :chunk_k] = self.cost_returns[c_start:c_end, ag]
                cost_adv_b[bi, :chunk_k] = self.cost_advantages[c_start:c_end, ag]
                cost_val_b[bi, :chunk_k] = self.cost_values[c_start:c_end, ag]
                if bel_b is not None and self.belief_targets is not None:
                    bel_b[bi, :chunk_k] = self.belief_targets[c_start:c_end, ag]
                mask_b[bi, :chunk_k] = self.effective_mask[c_start:c_end, ag]
                env_mask_b[bi, :chunk_k] = self.env_action_mask[c_start:c_end, ag]
                safety_mask_b[bi, :chunk_k] = self.safety_mask[c_start:c_end, ag]
                safe_mask_b[bi, :chunk_k] = self.safe_feasible_mask[c_start:c_end, ag]
                recovery_mask_b[bi, :chunk_k] = self.recovery_mask[c_start:c_end, ag]
                diag_safety_mask_b[bi, :chunk_k] = self.diag_safety_mask[c_start:c_end, ag]
                diag_safe_mask_b[bi, :chunk_k] = self.diag_safe_feasible_mask[c_start:c_end, ag]
                diag_eff_mask_b[bi, :chunk_k] = self.diag_effective_mask[c_start:c_end, ag]
                diag_avail_b[bi, :chunk_k] = self.safety_diag_available[c_start:c_end, ag]
                valid_b[bi, :chunk_k] = True

                b_start = max(run_start, c_start - b_len)
                actual_b = c_start - b_start
                # Always restore the exact collector-recorded pre-step RNN hidden state at b_start.
                # Fresh episodes and newly spawned agents already store zero states at run_start,
                # whereas cross-rollout episode continuations store their carried-over hidden state.
                init_rnn_b[bi] = self.rnn_states[b_start, ag]
                if b_len > 0 and actual_b > 0:
                    # Right-align valid burn-in history right up to c_start
                    offset = b_len - actual_b
                    burn_obs_b[bi, offset:] = self.obs[b_start:c_start, ag]
                    burn_valid_b[bi, offset:] = True

            yield {
                "obs": torch.as_tensor(obs_b, dtype=torch.float32, device=device),
                "global_states": torch.as_tensor(state_b, dtype=torch.float32, device=device),
                "actions": torch.as_tensor(act_b, dtype=torch.int64, device=device),
                "old_logprobs": torch.as_tensor(logp_b, dtype=torch.float32, device=device),
                "returns": torch.as_tensor(ret_b, dtype=torch.float32, device=device),
                "advantages": torch.as_tensor(adv_b, dtype=torch.float32, device=device),
                "old_values": torch.as_tensor(val_b, dtype=torch.float32, device=device),
                "cost_returns": torch.as_tensor(cost_ret_b, dtype=torch.float32, device=device),
                "cost_advantages": torch.as_tensor(cost_adv_b, dtype=torch.float32, device=device),
                "old_cost_values": torch.as_tensor(cost_val_b, dtype=torch.float32, device=device),
                "belief_targets": (
                    torch.as_tensor(bel_b, dtype=torch.float32, device=device)
                    if bel_b is not None
                    else None
                ),
                "eff_masks": torch.as_tensor(mask_b, dtype=torch.bool, device=device),
                "env_masks": torch.as_tensor(env_mask_b, dtype=torch.bool, device=device),
                "safety_masks": torch.as_tensor(safety_mask_b, dtype=torch.bool, device=device),
                "safe_masks": torch.as_tensor(safe_mask_b, dtype=torch.bool, device=device),
                "recovery_masks": torch.as_tensor(recovery_mask_b, dtype=torch.bool, device=device),
                "diag_safety_masks": torch.as_tensor(diag_safety_mask_b, dtype=torch.bool, device=device),
                "diag_safe_masks": torch.as_tensor(diag_safe_mask_b, dtype=torch.bool, device=device),
                "diag_eff_masks": torch.as_tensor(diag_eff_mask_b, dtype=torch.bool, device=device),
                "safety_diag_available": torch.as_tensor(diag_avail_b, dtype=torch.bool, device=device),
                "valid_mask": torch.as_tensor(valid_b, dtype=torch.bool, device=device),
                "init_rnn": torch.as_tensor(init_rnn_b, dtype=torch.float32, device=device),
                "burn_in_obs": torch.as_tensor(burn_obs_b, dtype=torch.float32, device=device),
                "burn_in_valid": torch.as_tensor(burn_valid_b, dtype=torch.bool, device=device),
            }
