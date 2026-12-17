"""Neural policy/critic encoders (MLP, GRU, EntityAttn-GRU) with orthogonal initialization."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from marl_decision.algos.belief import BeliefModule
from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.stubs import ensure_feasible_mask_torch


def _orthogonal_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def ordered_shield_project_logits(
    env_masked_logits: torch.Tensor,
    eff_mask: torch.Tensor,
) -> torch.Tensor:
    """Project blocked probabilities onto the nearest safe ordered action without amplifying tail noise.

    Transfers shield-blocked lateral mass ``(lane_left/lane_right -> keep/decel/yield_stop)``
    and cascades blocked upper longitudinal mass down ``strong_accel(2) -> accel(1) -> keep(0)
    -> decel(3) -> yield_stop(4)`` using purely functional ops safe for autograd.
    """
    safe = ensure_feasible_mask_torch(eff_mask)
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


class MLPEncoder(nn.Module):
    """Orthogonal-initialized MLP trunk with LayerNorm + Tanh activations."""

    def __init__(self, in_dim: int, hidden_dims: Sequence[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        curr = int(in_dim)
        for h in hidden_dims:
            h_int = int(h)
            lin = nn.Linear(curr, h_int)
            _orthogonal_init(lin, gain=math.sqrt(2.0))
            layers.append(lin)
            layers.append(nn.LayerNorm(h_int))
            layers.append(nn.Tanh())
            curr = h_int
        self.net = nn.Sequential(*layers)
        self.out_dim = curr

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EntityAttnEncoder(nn.Module):
    """Ego-centered cross-attention encoder respecting MDP v2 fractional ``vis_ratio`` masks."""

    def __init__(
        self,
        obs_dim: int,
        *,
        ego_dim: int = 11,
        max_cyclists: int = 4,
        max_vehicles: int = 5,
        embed_dim: int = 48,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.ego_dim = int(ego_dim)
        self.max_cyclists = int(max_cyclists)
        self.max_vehicles = int(max_vehicles)
        total_slots = self.max_cyclists + self.max_vehicles
        rem = self.obs_dim - self.ego_dim
        if total_slots <= 0 or rem <= 0 or rem % total_slots != 0:
            raise ValueError(
                f"obs_dim={obs_dim} incompatible with ego_dim={ego_dim}, "
                f"max_cyclists={max_cyclists}, max_vehicles={max_vehicles}"
            )
        self.slot_dim = rem // total_slots
        self.embed_dim = int(embed_dim)

        self.ego_proj = nn.Sequential(
            nn.Linear(self.ego_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
        )
        self.cyc_proj = nn.Sequential(nn.Linear(self.slot_dim, self.embed_dim), nn.GELU())
        self.veh_proj = nn.Sequential(nn.Linear(self.slot_dim, self.embed_dim), nn.GELU())
        self.type_emb = nn.Parameter(torch.zeros(2, self.embed_dim))
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self._attn_scale = float(self.head_dim) ** -0.5
        self.attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            batch_first=True,
        )
        self.out_norm = nn.LayerNorm(self.embed_dim * 2)
        self.out_dim = self.embed_dim * 2

        for m in (self.ego_proj, self.cyc_proj, self.veh_proj):
            m.apply(lambda layer: _orthogonal_init(layer, gain=math.sqrt(2.0)))

    def forward(
        self,
        obs: torch.Tensor,
        *,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b_size = obs.shape[0]
        ego = obs[:, : self.ego_dim]
        c_end = self.ego_dim + self.max_cyclists * self.slot_dim
        v_end = c_end + self.max_vehicles * self.slot_dim
        cyc = obs[:, self.ego_dim : c_end].reshape(b_size, self.max_cyclists, self.slot_dim)
        veh = obs[:, c_end:v_end].reshape(b_size, self.max_vehicles, self.slot_dim)

        # CRITICAL: v2 cyclist slot 0 stores vis_ratio in [0.4, 1.0] (or 0.0 when empty/occluded)
        cyc_mask = cyc[:, :, 0] <= 0.05
        veh_mask = veh[:, :, 0] <= 0.05
        key_padding_mask = torch.cat([cyc_mask, veh_mask], dim=1)
        all_empty = key_padding_mask.all(dim=1)
        if all_empty.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_empty, 0] = False

        cyc_tok = self.cyc_proj(cyc) + self.type_emb[0].view(1, 1, -1)
        veh_tok = self.veh_proj(veh) + self.type_emb[1].view(1, 1, -1)
        kv = torch.cat([cyc_tok, veh_tok], dim=1)
        q_2d = self.ego_proj(ego)

        # Exact direct multi-head cross-attention using self.attn's exact parameters
        # (100% state_dict compatible and numerically equivalent to nn.MultiheadAttention,
        # without PyTorch's heavy _check_key_padding_mask / multi_head_attention_forward overhead).
        e_dim = self.embed_dim
        n_heads = self.num_heads
        h_dim = self.head_dim
        s_len = kv.shape[1]
        in_w = self.attn.in_proj_weight
        in_b = self.attn.in_proj_bias
        q_proj = F.linear(q_2d, in_w[:e_dim], in_b[:e_dim] if in_b is not None else None)
        q_h = q_proj.view(b_size, n_heads, 1, h_dim)
        kv_proj = F.linear(kv, in_w[e_dim:], in_b[e_dim:] if in_b is not None else None)
        kv_proj = kv_proj.view(b_size, s_len, 2, n_heads, h_dim)
        k_h = kv_proj[:, :, 0].permute(0, 2, 1, 3)  # (B, H, S, D)
        v_h = kv_proj[:, :, 1].permute(0, 2, 1, 3)  # (B, H, S, D)

        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * self._attn_scale  # (B, H, 1, S)
        scores = scores.masked_fill(key_padding_mask.view(b_size, 1, 1, s_len), float("-inf"))
        attn_w_h = torch.softmax(scores, dim=-1)  # (B, H, 1, S)
        ctx_h = torch.matmul(attn_w_h, v_h).reshape(b_size, e_dim)
        ctx = F.linear(ctx_h, self.attn.out_proj.weight, self.attn.out_proj.bias)

        empty_col = all_empty.unsqueeze(1)
        ctx = torch.where(empty_col, torch.zeros_like(ctx), ctx)
        out = self.out_norm(torch.cat([q_2d, ctx], dim=-1))
        if return_attn:
            attn_w = attn_w_h.mean(dim=1).squeeze(1)
            attn_w = torch.where(empty_col, torch.zeros_like(attn_w), attn_w)
            return out, attn_w
        return out


class ActorCriticPolicy(nn.Module):
    """Unified IPPO/MAPPO actor-critic supporting MLP, GRU, and EntityAttn-GRU."""

    def __init__(
        self,
        *,
        obs_dim: int,
        state_dim: int,
        num_actions: int,
        algo_cfg: AlgoConfig,
        ego_dim: int = 11,
        max_cyclists: int = 4,
        max_vehicles: int = 5,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.config = algo_cfg
        self.ego_dim = int(ego_dim)
        self.max_cyclists = int(max_cyclists)
        self.max_vehicles = int(max_vehicles)

        if algo_cfg.use_entity_attn:
            self.actor_encoder: nn.Module = EntityAttnEncoder(
                self.obs_dim,
                ego_dim=self.ego_dim,
                max_cyclists=self.max_cyclists,
                max_vehicles=self.max_vehicles,
                embed_dim=algo_cfg.entity_embed_dim,
                num_heads=algo_cfg.entity_num_heads,
            )
            enc_dim = self.actor_encoder.out_dim
        else:
            self.actor_encoder = MLPEncoder(self.obs_dim, algo_cfg.actor_hidden_dims)
            enc_dim = self.actor_encoder.out_dim

        self.use_recurrent = bool(algo_cfg.use_recurrent)
        self.rnn_hidden_dim = int(algo_cfg.rnn_hidden_dim)
        if self.use_recurrent:
            self.gru: nn.GRU | None = nn.GRU(
                input_size=enc_dim,
                hidden_size=self.rnn_hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            for name, param in self.gru.named_parameters():
                if "weight_ih" in name:
                    nn.init.orthogonal_(param, gain=math.sqrt(2.0))
                elif "weight_hh" in name:
                    nn.init.orthogonal_(param, gain=1.0)
                elif "bias" in name:
                    nn.init.zeros_(param)
            actor_feat_dim = self.rnn_hidden_dim
        else:
            self.gru = None
            actor_feat_dim = enc_dim

        self.belief_module: BeliefModule | None
        if algo_cfg.use_belief:
            self.belief_module = BeliefModule(actor_feat_dim, algo_cfg.belief_dim)
            actor_in_dim = actor_feat_dim + algo_cfg.belief_dim
        else:
            self.belief_module = None
            actor_in_dim = actor_feat_dim

        self.actor_head = nn.Linear(actor_in_dim, self.num_actions)
        _orthogonal_init(self.actor_head, gain=0.01)

        # Agent-specific centralized critic takes [global_state(228), obs_i(92)] when centralized_critic=True
        self.critic_in_dim = (
            self.state_dim + self.obs_dim if algo_cfg.centralized_critic else self.obs_dim
        )
        self.reward_critic_enc = MLPEncoder(self.critic_in_dim, algo_cfg.critic_hidden_dims)
        self.reward_critic_head = nn.Linear(self.reward_critic_enc.out_dim, 1)
        _orthogonal_init(self.reward_critic_head, gain=1.0)

        # Optional cost critic instantiated only when M4 Lagrangian is enabled
        if algo_cfg.use_lagrangian:
            self.cost_critic_enc: nn.Module | None = MLPEncoder(
                self.critic_in_dim, algo_cfg.critic_hidden_dims
            )
            self.cost_critic_head: nn.Module | None = nn.Linear(
                self.cost_critic_enc.out_dim, 1
            )
            _orthogonal_init(self.cost_critic_head, gain=1.0)
        else:
            self.cost_critic_enc = None
            self.cost_critic_head = None

    def init_rnn_state(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros((batch_size, self.rnn_hidden_dim), dtype=torch.float32, device=device)

    def build_critic_input(self, obs: torch.Tensor, global_state: torch.Tensor | None) -> torch.Tensor:
        if self.config.centralized_critic:
            if global_state is None:
                raise ValueError("global_state is required when centralized_critic=True.")
            return torch.cat([global_state, obs], dim=-1)
        return obs

    def _actor_input(
        self,
        feat: torch.Tensor,
        belief_logits: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.belief_module is None or belief_logits is None:
            return feat
        b_prob = torch.sigmoid(belief_logits)
        b_in = b_prob.detach() if self.config.detach_belief_to_actor else b_prob
        return torch.cat([feat, b_in], dim=-1)

    def encode_actor_step(
        self,
        obs: torch.Tensor,
        rnn_state: torch.Tensor | None = None,
        *,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Encode one step into recurrent/backbone features, optional belief logits, and attention."""
        attn_weights: torch.Tensor | None = None
        if return_attn and isinstance(self.actor_encoder, EntityAttnEncoder):
            enc, attn_weights = self.actor_encoder(obs, return_attn=True)
        else:
            enc = self.actor_encoder(obs)

        if self.gru is not None:
            h_in = (
                self.init_rnn_state(obs.shape[0], obs.device)
                if rnn_state is None
                else rnn_state
            )
            out, h_next = self.gru(enc.unsqueeze(1), h_in.unsqueeze(0))
            feat = out.squeeze(1)
            next_rnn = h_next.squeeze(0)
        else:
            feat = enc
            next_rnn = (
                self.init_rnn_state(obs.shape[0], obs.device)
                if rnn_state is None
                else rnn_state
            )

        belief_logits = self.belief_module(feat) if self.belief_module is not None else None
        return feat, next_rnn, belief_logits, attn_weights

    def logits_from_features(
        self,
        feat: torch.Tensor,
        belief_logits: torch.Tensor | None = None,
        *,
        env_mask: torch.Tensor | None = None,
        shield_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map encoded features (+ belief) to masked action logits, unshielded argmax, and effective mask."""
        raw_logits = self.actor_head(self._actor_input(feat, belief_logits))
        use_ord_proj = bool(self.config.use_shield and self.config.shield_ordered_projection)
        if env_mask is not None and self.config.use_action_mask:
            env_feasible = ensure_feasible_mask_torch(env_mask)
            env_masked_logits = raw_logits.masked_fill(~env_feasible, -1e9)
            raw_argmax = env_masked_logits.argmax(dim=-1)
            combined = env_feasible if shield_mask is None else (env_feasible & shield_mask.bool())
            eff_mask = ensure_feasible_mask_torch(combined)
            if shield_mask is not None and use_ord_proj:
                if torch.equal(eff_mask, env_feasible):
                    masked_logits = torch.log_softmax(env_masked_logits, dim=-1).masked_fill(
                        ~eff_mask, -1e9
                    )
                else:
                    masked_logits = ordered_shield_project_logits(env_masked_logits, eff_mask)
            else:
                masked_logits = raw_logits.masked_fill(~eff_mask, -1e9)
        else:
            env_masked_logits = raw_logits
            raw_argmax = raw_logits.argmax(dim=-1)
            if shield_mask is not None:
                eff_mask = ensure_feasible_mask_torch(shield_mask.bool())
                if use_ord_proj:
                    masked_logits = ordered_shield_project_logits(env_masked_logits, eff_mask)
                else:
                    masked_logits = raw_logits.masked_fill(~eff_mask, -1e9)
            else:
                eff_mask = torch.ones_like(raw_logits, dtype=torch.bool)
                masked_logits = raw_logits
        return masked_logits, raw_argmax, eff_mask, env_masked_logits

    def forward_actor_step(
        self,
        obs: torch.Tensor,
        rnn_state: torch.Tensor | None = None,
        *,
        env_mask: torch.Tensor | None = None,
        shield_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> tuple[Any, ...]:
        """Single-step actor pass returning ``(masked_logits, next_rnn, raw_argmax, eff_mask[, aux])``."""
        feat, next_rnn, belief_logits, attn_weights = self.encode_actor_step(
            obs,
            rnn_state,
            return_attn=return_aux,
        )
        masked_logits, raw_argmax, eff_mask, env_masked_logits = self.logits_from_features(
            feat,
            belief_logits,
            env_mask=env_mask,
            shield_mask=shield_mask,
        )
        if return_aux:
            aux = {
                "belief_logits": belief_logits,
                "belief_probs": torch.sigmoid(belief_logits) if belief_logits is not None else None,
                "attn_weights": attn_weights,
                "env_masked_logits": env_masked_logits,
            }
            return masked_logits, next_rnn, raw_argmax, eff_mask, aux
        return masked_logits, next_rnn, raw_argmax, eff_mask

    def forward_actor_seq(
        self,
        obs_seq: torch.Tensor,
        init_rnn_state: torch.Tensor,
        *,
        eff_mask_seq: torch.Tensor | None = None,
        env_mask_seq: torch.Tensor | None = None,
        burn_in_obs: torch.Tensor | None = None,
        burn_in_valid: torch.Tensor | None = None,
        return_belief: bool = False,
        return_raw_logits: bool = False,
    ) -> tuple[Any, ...]:
        """Sequence actor forward pass with optional masked no-grad burn-in prefix."""
        h = init_rnn_state
        if self.gru is not None and burn_in_obs is not None and burn_in_obs.shape[1] > 0:
            b_size, b_len, _ = burn_in_obs.shape
            with torch.no_grad():
                enc_bi = self.actor_encoder(burn_in_obs.reshape(b_size * b_len, -1)).reshape(
                    b_size, b_len, -1
                )
                for k in range(b_len):
                    _, h_next = self.gru(enc_bi[:, k : k + 1, :], h.unsqueeze(0))
                    h_next_2d = h_next.squeeze(0)
                    if burn_in_valid is not None:
                        valid_k = burn_in_valid[:, k].unsqueeze(-1)
                        h = torch.where(valid_k, h_next_2d, h)
                    else:
                        h = h_next_2d

        bsz, seq_len, _ = obs_seq.shape
        enc_seq = self.actor_encoder(obs_seq.reshape(bsz * seq_len, -1)).reshape(bsz, seq_len, -1)
        if self.gru is not None:
            feat_seq, h_final = self.gru(enc_seq, h.unsqueeze(0))
            final_rnn = h_final.squeeze(0)
        else:
            feat_seq = enc_seq
            final_rnn = h

        belief_logits_seq = (
            self.belief_module(feat_seq) if self.belief_module is not None else None
        )
        raw_logits = self.actor_head(self._actor_input(feat_seq, belief_logits_seq))
        if env_mask_seq is not None and self.config.use_action_mask:
            env_safe = ensure_feasible_mask_torch(env_mask_seq)
            env_masked_logits = raw_logits.masked_fill(~env_safe, -1e9)
        else:
            env_masked_logits = raw_logits
        if eff_mask_seq is not None and self.config.use_action_mask:
            safe_mask = ensure_feasible_mask_torch(eff_mask_seq)
            if self.config.use_shield and self.config.shield_ordered_projection:
                logits = ordered_shield_project_logits(env_masked_logits, safe_mask)
            else:
                logits = raw_logits.masked_fill(~safe_mask, -1e9)
        else:
            logits = raw_logits
        if return_belief and return_raw_logits:
            return logits, final_rnn, belief_logits_seq, env_masked_logits
        if return_belief:
            return logits, final_rnn, belief_logits_seq
        if return_raw_logits:
            return logits, final_rnn, env_masked_logits
        return logits, final_rnn

    def forward_value(
        self,
        obs: torch.Tensor,
        global_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inp = self.build_critic_input(obs, global_state)
        return self.reward_critic_head(self.reward_critic_enc(inp)).squeeze(-1)

    def forward_cost_value(
        self,
        obs: torch.Tensor,
        global_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.cost_critic_enc is None or self.cost_critic_head is None:
            return torch.zeros(obs.shape[0], dtype=torch.float32, device=obs.device)
        inp = self.build_critic_input(obs, global_state)
        return self.cost_critic_head(self.cost_critic_enc(inp)).squeeze(-1)

    @torch.no_grad()
    def act_and_value(
        self,
        obs: torch.Tensor,
        global_state: torch.Tensor | None,
        rnn_state: torch.Tensor | None,
        *,
        env_mask: torch.Tensor | None = None,
        shield_mask: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select actions and evaluate critics for rollout / inference."""
        logits, next_rnn, raw_argmax, eff_mask = self.forward_actor_step(
            obs,
            rnn_state,
            env_mask=env_mask,
            shield_mask=shield_mask,
        )
        dist = Categorical(logits=logits)
        actions = logits.argmax(dim=-1) if deterministic else dist.sample()
        logprobs = dist.log_prob(actions)
        values = self.forward_value(obs, global_state)
        intervened = (
            ~shield_mask.bool().gather(-1, raw_argmax.unsqueeze(-1)).squeeze(-1)
            if shield_mask is not None
            else torch.zeros_like(actions, dtype=torch.bool)
        )
        return actions, logprobs, values, next_rnn, eff_mask, intervened
