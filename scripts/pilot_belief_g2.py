"""Gate G2 temporal belief & downstream hazard calibration pilot (24d vs 18d, 4-ablation, Regional ECE & Mondrian Conformal)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from marl_decision.baselines.idm_policy import IDMPolicy
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import compute_obb_ttc, is_forward_or_crossing_conflict
from marl_decision.envs.visibility import (
    POLAR_BELIEF_DIM_18,
    POLAR_BELIEF_DIM_24,
    compute_cyclist_visibility,
    compute_polar_hidden_belief_target,
    get_polar_region_masks,
)
from marl_decision.utils.config import load_config
from marl_decision.utils.progress import ProgressBar

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class AgentTrajectory:
    preset: str
    episode_seed: int
    agent_id: str
    obs_seq: np.ndarray        # (T, 92) float32
    belief24_seq: np.ndarray   # (T, 24) float32
    belief18_seq: np.ndarray   # (T, 18) float32
    hazard_3s: np.ndarray      # (T,) float32: occluded cyc at t causes risk <=3s while ego moves >1m/s
    nv1_true_blind: np.ndarray # (T,) bool
    nv2_seen_prior: np.ndarray # (T,) bool
    reappear_vis_le_3s: np.ndarray  # (T,) bool


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def collect_split_trajectories(
    preset_specs: list[tuple[str, Path, list[int]]],
    *,
    backend: str = "libsumo",
    split_name: str = "split",
    show_progress: bool = True,
) -> tuple[list[AgentTrajectory], dict[str, Any]]:
    """Roll out episodes sequentially (libsumo singleton) and collect 92d obs + 24d/18d belief + 3s occluded hazard."""
    idm = IDMPolicy()
    trajs: list[AgentTrajectory] = []
    t0 = time.perf_counter()
    total_episodes = 0
    expected_episodes = sum(len(seeds) for _, _, seeds in preset_specs)
    bar = ProgressBar(
        total=max(expected_episodes, 1),
        desc=f"Collect {split_name}",
        unit="ep",
        enabled=show_progress,
        leave=True,
    )

    for preset_name, cfg_path, seeds in preset_specs:
        cfg = load_config(cfg_path)
        env = AVCyclistParallelEnv(
            cfg,
            backend=backend,
            control_mode="idm",
            gui=False,
            repo_root=REPO_ROOT,
        )
        r_range = float(env.obs_config.perception_range)
        cyc_vclass = env.obs_config.cyclist_vclass
        ttc_margin = float(env.obs_config.ttc_margin)
        ttc_horizon = float(env.obs_config.ttc_horizon)
        min_vis_ratio = float(env.obs_config.los_min_vis_ratio)
        num_rays = int(env.obs_config.los_num_rays)

        try:
            for seed in seeds:
                total_episodes += 1
                obs, infos = env.reset(seed=seed)

                ep_obs: dict[str, list[np.ndarray]] = {}
                ep_b24: dict[str, list[np.ndarray]] = {}
                ep_b18: dict[str, list[np.ndarray]] = {}
                ep_ego_moving: dict[str, list[bool]] = {}
                # (local_step, visible, conflict_within_25m)
                pair_hist: dict[tuple[str, str], list[tuple[int, bool, bool]]] = {}

                while env.agents:
                    actions = idm.select_actions(obs, infos)
                    obs, _, terms, truncs, infos = env.step(actions)
                    snap = env._last_snapshot
                    if snap is not None:
                        motorized_all = tuple(
                            v for v in snap.vehicles.values() if v.vclass != cyc_vclass
                        )
                        cyclists_all = tuple(
                            v for v in snap.vehicles.values() if v.vclass == cyc_vclass
                        )
                        for aid in snap.av_ids:
                            if aid not in obs:
                                continue
                            ego = snap.vehicles.get(aid)
                            if ego is None:
                                continue
                            step_local = len(ep_obs.get(aid, ()))
                            ep_obs.setdefault(aid, []).append(np.asarray(obs[aid], dtype=np.float32).copy())
                            ep_ego_moving.setdefault(aid, []).append(float(ego.speed) > 1.0)
                            ep_b24.setdefault(aid, []).append(
                                compute_polar_hidden_belief_target(
                                    snap,
                                    aid,
                                    perception_range=r_range,
                                    cyclist_vclass=cyc_vclass,
                                    min_vis_ratio=min_vis_ratio,
                                    num_rays=num_rays,
                                    grid_dim=POLAR_BELIEF_DIM_24,
                                )
                            )
                            ep_b18.setdefault(aid, []).append(
                                compute_polar_hidden_belief_target(
                                    snap,
                                    aid,
                                    perception_range=r_range,
                                    cyclist_vclass=cyc_vclass,
                                    min_vis_ratio=min_vis_ratio,
                                    num_rays=num_rays,
                                    grid_dim=POLAR_BELIEF_DIM_18,
                                )
                            )

                            m_other = tuple(v for v in motorized_all if v.veh_id != aid)
                            for cyc in cyclists_all:
                                dist = math.hypot(float(cyc.x) - float(ego.x), float(cyc.y) - float(ego.y))
                                if dist > r_range:
                                    continue
                                vis = compute_cyclist_visibility(
                                    ego,
                                    cyc,
                                    m_other,
                                    perception_range=r_range,
                                    cyclist_vclass=cyc_vclass,
                                    min_vis_ratio=min_vis_ratio,
                                    num_rays=num_rays,
                                )
                                ttc = compute_obb_ttc(ego, cyc, margin=ttc_margin, horizon=ttc_horizon)
                                conf25 = bool(
                                    dist <= 25.0
                                    and (ttc < 3.0 or is_forward_or_crossing_conflict(ego, cyc))
                                )
                                pair_hist.setdefault((aid, cyc.veh_id), []).append(
                                    (step_local, vis.visible, conf25)
                                )

                    if all(terms.get(a, False) or truncs.get(a, False) for a in env.agents):
                        break

                for aid, obs_list in ep_obs.items():
                    T = len(obs_list)
                    if T == 0:
                        continue
                    moving = ep_ego_moving[aid]
                    haz_arr = np.zeros(T, dtype=np.float32)
                    nv1_arr = np.zeros(T, dtype=bool)
                    nv2_arr = np.zeros(T, dtype=bool)
                    vis3_arr = np.zeros(T, dtype=bool)

                    for (p_aid, _), recs in pair_hist.items():
                        if p_aid != aid:
                            continue
                        vis_steps = [st for st, v, _ in recs if v]
                        conf_moving_steps = [st for st, _, c25 in recs if c25 and moving[st]]
                        first_vis = vis_steps[0] if vis_steps else None
                        for st, v, _ in recs:
                            if v:
                                continue
                            # Downstream hazard_3s: cyclist occluded at st produces moving conflict in [st, st+15]
                            for cst in conf_moving_steps:
                                if st <= cst <= st + 15:
                                    haz_arr[st] = 1.0
                                    break
                            # NV-1 / NV-2 / reappear<=3s post-hoc slice annotations
                            next_vis = None
                            for vst in vis_steps:
                                if vst > st:
                                    next_vis = vst
                                    break
                            if next_vis is None:
                                if first_vis is not None and first_vis < st:
                                    nv2_arr[st] = True
                                else:
                                    nv1_arr[st] = True
                            elif next_vis - st <= 15:
                                vis3_arr[st] = True

                    trajs.append(
                        AgentTrajectory(
                            preset=preset_name,
                            episode_seed=seed,
                            agent_id=aid,
                            obs_seq=np.stack(obs_list, axis=0),
                            belief24_seq=np.stack(ep_b24[aid], axis=0),
                            belief18_seq=np.stack(ep_b18[aid], axis=0),
                            hazard_3s=haz_arr,
                            nv1_true_blind=nv1_arr,
                            nv2_seen_prior=nv2_arr,
                            reappear_vis_le_3s=vis3_arr,
                        )
                    )
                bar.update(1, postfix=f"{preset_name} trajs={len(trajs)}")
        except BaseException:
            bar.close()
            raise
        finally:
            env.close()
    bar.close()

    total_steps = sum(tr.obs_seq.shape[0] for tr in trajs)
    stats = {
        "episodes": total_episodes,
        "agent_trajectories": len(trajs),
        "samples": total_steps,
        "b24_cell_pos_rate": round(sum(int(tr.belief24_seq.sum()) for tr in trajs) / max(total_steps * 24, 1), 6),
        "b18_cell_pos_rate": round(sum(int(tr.belief18_seq.sum()) for tr in trajs) / max(total_steps * 18, 1), 6),
        "hazard_3s_rate": round(sum(float(tr.hazard_3s.sum()) for tr in trajs) / max(total_steps, 1), 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return trajs, stats


class TrajectoryWindowDataset:
    """Zero-copy causal window sampler over strictly within-agent trajectories."""

    def __init__(self, trajs: list[AgentTrajectory], *, grid_dim: int, seq_len: int = 16) -> None:
        self.trajs = trajs
        self.grid_dim = int(grid_dim)
        self.seq_len = int(seq_len)

        traj_ids, step_ids, b_list, h_list, nv1_l, nv2_l, v3_l, ep_l, pr_l = (
            [], [], [], [], [], [], [], [], []
        )
        for idx, tr in enumerate(trajs):
            T = tr.obs_seq.shape[0]
            traj_ids.append(np.full(T, idx, dtype=np.int32))
            step_ids.append(np.arange(T, dtype=np.int32))
            b_list.append(tr.belief24_seq if grid_dim == 24 else tr.belief18_seq)
            h_list.append(tr.hazard_3s)
            nv1_l.append(tr.nv1_true_blind)
            nv2_l.append(tr.nv2_seen_prior)
            v3_l.append(tr.reappear_vis_le_3s)
            ep_l.append(np.full(T, tr.episode_seed, dtype=np.int32))
            pr_l.extend([tr.preset] * T)

        self.traj_idx = np.concatenate(traj_ids, axis=0)
        self.step_idx = np.concatenate(step_ids, axis=0)
        self.belief_targets = np.concatenate(b_list, axis=0).astype(np.float32)
        self.hazard_targets = np.concatenate(h_list, axis=0).astype(np.float32)
        self.nv1_true_blind = np.concatenate(nv1_l, axis=0)
        self.nv2_seen_prior = np.concatenate(nv2_l, axis=0)
        self.reappear_vis_le_3s = np.concatenate(v3_l, axis=0)
        self.ep_seeds = np.concatenate(ep_l, axis=0)
        self.presets = pr_l
        self.obs_dim = trajs[0].obs_seq.shape[1]

    def __len__(self) -> int:
        return int(self.belief_targets.shape[0])

    def gather_batch(self, indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(indices)
        H = self.seq_len
        x = np.zeros((B, H, self.obs_dim), dtype=np.float32)
        for bi, flat_i in enumerate(indices):
            tr = self.trajs[int(self.traj_idx[flat_i])]
            t = int(self.step_idx[flat_i])
            start = max(0, t - H + 1)
            length = t - start + 1
            x[bi, H - length :, :] = tr.obs_seq[start : t + 1, :]
        return (
            torch.from_numpy(x),
            torch.from_numpy(self.belief_targets[indices]),
            torch.from_numpy(self.hazard_targets[indices]),
        )


class SingleFrameMLPBelief(nn.Module):
    """MLP+Belief baseline using strictly the single current frame obs[:, -1, :]."""

    def __init__(self, obs_dim: int = 92, grid_dim: int = 24) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, 224),
            nn.LayerNorm(224),
            nn.GELU(),
            nn.Linear(224, 224),
            nn.LayerNorm(224),
            nn.GELU(),
            nn.Linear(224, 128),
            nn.GELU(),
        )
        self.belief_head = nn.Linear(128, grid_dim)
        self.hazard_head = nn.Sequential(
            nn.Linear(128 + grid_dim, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.backbone(x_seq[:, -1, :])
        b_logits = self.belief_head(feat)
        h_in = torch.cat([feat, torch.sigmoid(b_logits)], dim=-1)
        h_logit = self.hazard_head(h_in).squeeze(-1)
        return feat, b_logits, h_logit


class GRUMLPBelief(nn.Module):
    """GRU-MLP+Belief encoder over (B, H, 92) sequence."""

    def __init__(self, obs_dim: int = 92, grid_dim: int = 24) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs_dim, 96), nn.LayerNorm(96), nn.GELU())
        self.gru = nn.GRU(input_size=96, hidden_size=128, num_layers=1, batch_first=True)
        self.belief_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, grid_dim))
        self.hazard_head = nn.Sequential(nn.Linear(128 + grid_dim, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out, _ = self.gru(self.enc(x_seq))
        feat = out[:, -1, :]
        b_logits = self.belief_head(feat)
        h_logit = self.hazard_head(torch.cat([feat, torch.sigmoid(b_logits)], dim=-1)).squeeze(-1)
        return feat, b_logits, h_logit


class GRUEntityAttnBelief(nn.Module):
    """Entity-Attention + GRU encoder with optional explicit belief head (and NoBelief ablation support)."""

    def __init__(
        self,
        ego_dim: int = 11,
        max_cyclists: int = 4,
        max_vehicles: int = 5,
        slot_dim: int = 9,
        grid_dim: int = 24,
        *,
        use_belief: bool = True,
    ) -> None:
        super().__init__()
        self.ego_dim = ego_dim
        self.max_cyclists = max_cyclists
        self.max_vehicles = max_vehicles
        self.slot_dim = slot_dim
        self.use_belief = use_belief

        d_ent = 48
        self.ego_proj = nn.Sequential(nn.Linear(ego_dim, d_ent), nn.LayerNorm(d_ent), nn.GELU())
        self.cyc_proj = nn.Sequential(nn.Linear(slot_dim, d_ent), nn.GELU())
        self.veh_proj = nn.Sequential(nn.Linear(slot_dim, d_ent), nn.GELU())
        self.type_emb = nn.Parameter(torch.zeros(2, d_ent))
        self.attn = nn.MultiheadAttention(embed_dim=d_ent, num_heads=4, batch_first=True)
        self.step_norm = nn.LayerNorm(d_ent * 2)
        self.gru = nn.GRU(input_size=d_ent * 2, hidden_size=128, num_layers=1, batch_first=True)
        self.belief_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, grid_dim))
        haz_in = 128 + (grid_dim if use_belief else 0)
        self.hazard_head = nn.Sequential(nn.Linear(haz_in, 48), nn.GELU(), nn.Linear(48, 1))

    def encode_seq(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, H, D = x_seq.shape
        flat = x_seq.reshape(B * H, D)
        ego = flat[:, : self.ego_dim]
        c_end = self.ego_dim + self.max_cyclists * self.slot_dim
        v_end = c_end + self.max_vehicles * self.slot_dim
        cyc = flat[:, self.ego_dim : c_end].reshape(B * H, self.max_cyclists, self.slot_dim)
        veh = flat[:, c_end:v_end].reshape(B * H, self.max_vehicles, self.slot_dim)

        # IMPORTANT: slot 0 in v2 is vis_ratio in [0.4, 1.0] (or 0.0 when empty/occluded), so threshold is <= 0.05!
        cyc_mask = cyc[:, :, 0] <= 0.05
        veh_mask = veh[:, :, 0] <= 0.5
        key_padding_mask = torch.cat([cyc_mask, veh_mask], dim=1)
        all_empty = key_padding_mask.all(dim=1)
        if all_empty.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_empty, 0] = False

        cyc_tok = self.cyc_proj(cyc) + self.type_emb[0].view(1, 1, -1)
        veh_tok = self.veh_proj(veh) + self.type_emb[1].view(1, 1, -1)
        kv = torch.cat([cyc_tok, veh_tok], dim=1)
        q = self.ego_proj(ego).unsqueeze(1)

        ctx, _ = self.attn(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        ctx = ctx.squeeze(1)
        ctx = torch.where(all_empty.unsqueeze(1), torch.zeros_like(ctx), ctx)

        fused = self.step_norm(torch.cat([q.squeeze(1), ctx], dim=-1)).reshape(B, H, -1)
        out, _ = self.gru(fused)
        return out[:, -1, :]

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.encode_seq(x_seq)
        b_logits = self.belief_head(feat)
        if self.use_belief:
            h_in = torch.cat([feat, torch.sigmoid(b_logits)], dim=-1)
        else:
            h_in = feat
        h_logit = self.hazard_head(h_in).squeeze(-1)
        return feat, b_logits, h_logit


def _auroc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int8)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_y = y[order]
    n = len(sorted_scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    sum_pos_ranks = float(ranks[sorted_y == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (float(n_pos) * float(n_neg)))


def _pr_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int8)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    sorted_y = y[order]
    tp = np.cumsum(sorted_y)
    precision = tp / np.arange(1, len(sorted_y) + 1, dtype=np.float64)
    return float((precision * sorted_y).sum() / float(n_pos))


def _ece_binary(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    if n <= 0.0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def _predict_all(
    model: nn.Module,
    ds: TrajectoryWindowDataset,
    *,
    probe_head: nn.Linear | None = None,
    batch_size: int = 1024,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    if probe_head is not None:
        probe_head.eval()
    dev = torch.device(device)
    n = len(ds)
    b_out = np.empty((n, ds.grid_dim), dtype=np.float32)
    h_out = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            xb, _, _ = ds.gather_batch(np.arange(start, end, dtype=np.int64))
            feat, b_logits, h_logit = model(xb.to(dev))
            if probe_head is not None:
                b_logits = probe_head(feat)
            b_out[start:end] = b_logits.cpu().numpy()
            h_out[start:end] = h_logit.cpu().numpy()
    return b_out, h_out


def _fit_platt(cal_logits: np.ndarray, cal_targets: np.ndarray, *, steps: int = 220, lr: float = 0.05) -> tuple[float, float]:
    z = torch.from_numpy(cal_logits.reshape(-1)).float()
    y = torch.from_numpy(cal_targets.reshape(-1)).float()
    log_a = nn.Parameter(torch.zeros(()))
    b = nn.Parameter(torch.zeros(()))
    opt = torch.optim.Adam([log_a, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        scaled = torch.exp(log_a).clamp(0.05, 10.0) * z + b
        loss = F.binary_cross_entropy_with_logits(scaled, y)
        loss.backward()
        opt.step()
    return float(torch.exp(log_a).clamp(0.05, 10.0).item()), float(b.item())


def _mondrian_conformal_evaluation(
    p_haz_cal: np.ndarray,
    y_haz_cal: np.ndarray,
    ds_cal: TrajectoryWindowDataset,
    p_haz_test: np.ndarray,
    y_haz_test: np.ndarray,
    ds_test: TrajectoryWindowDataset,
    p_cell_cal: np.ndarray,
    p_cell_test: np.ndarray,
    region_masks: dict[str, np.ndarray],
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Episode-level Class-Mondrian (hazard_3s) + Region-Mondrian (polar bins) Split Conformal."""
    # 1. Class-Mondrian on hazard_3s: group Cal episodes per class y in {0, 1}, draw 1 IID step per episode
    def sample_by_class(y_arr: np.ndarray, ds: TrajectoryWindowDataset, seed_offset: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed_offset)
        pos_groups: dict[tuple[str, int], list[int]] = {}
        neg_groups: dict[tuple[str, int], list[int]] = {}
        for i in range(len(ds)):
            key = (ds.presets[i], int(ds.ep_seeds[i]))
            if y_arr[i] > 0.5:
                pos_groups.setdefault(key, []).append(i)
            else:
                neg_groups.setdefault(key, []).append(i)
        pos_idx = np.array([rng.choice(v) for _, v in sorted(pos_groups.items())], dtype=np.int64)
        neg_idx = np.array([rng.choice(v) for _, v in sorted(neg_groups.items())], dtype=np.int64)
        return pos_idx, neg_idx

    cal_pos_idx, cal_neg_idx = sample_by_class(y_haz_cal, ds_cal, 3101)
    test_pos_idx, test_neg_idx = sample_by_class(y_haz_test, ds_test, 3201)

    s1_cal = 1.0 - p_haz_cal[cal_pos_idx]
    s0_cal = p_haz_cal[cal_neg_idx]
    q1 = float(np.quantile(s1_cal, min(1.0, math.ceil((len(s1_cal) + 1) * (1.0 - alpha)) / len(s1_cal)), method="higher"))
    q0 = float(np.quantile(s0_cal, min(1.0, math.ceil((len(s0_cal) + 1) * (1.0 - alpha)) / len(s0_cal)), method="higher"))

    cov1_ep = float(np.mean((1.0 - p_haz_test[test_pos_idx]) <= q1)) if len(test_pos_idx) else 0.0
    cov0_ep = float(np.mean(p_haz_test[test_neg_idx] <= q0)) if len(test_neg_idx) else 0.0
    # Marginal prediction set C(x) = {1 iff 1-p <= q1; 0 iff p <= q0} evaluated across all test steps
    inc1 = (1.0 - p_haz_test) <= q1
    inc0 = p_haz_test <= q0
    pos_mask_all = y_haz_test > 0.5
    neg_mask_all = ~pos_mask_all
    cov1_all = float(np.mean(inc1[pos_mask_all])) if pos_mask_all.any() else 0.0
    cov0_all = float(np.mean(inc0[neg_mask_all])) if neg_mask_all.any() else 0.0
    marginal_cov = float(np.mean(np.where(pos_mask_all, inc1, inc0)))
    avg_set_size = float(np.mean(inc1.astype(np.float32) + inc0.astype(np.float32)))

    # 2. Region-Mondrian on polar cells: 1 positive (step, cell in region r) per Cal episode -> tau_r
    region_conf: dict[str, Any] = {}
    rng_reg = np.random.default_rng(3301)
    for r_name, r_mask in region_masks.items():
        cols = np.flatnonzero(r_mask)
        cal_ep_items: dict[tuple[str, int], list[tuple[int, int]]] = {}
        for i in range(len(ds_cal)):
            pos_cols = cols[ds_cal.belief_targets[i, cols] > 0.5]
            if len(pos_cols) > 0:
                key = (ds_cal.presets[i], int(ds_cal.ep_seeds[i]))
                for c in pos_cols:
                    cal_ep_items.setdefault(key, []).append((i, int(c)))
        if len(cal_ep_items) < 5:
            region_conf[r_name] = {"cal_pos_episodes": len(cal_ep_items), "tau_r": None, "test_pos_recall": None}
            continue
        scores_r = []
        for _, items in sorted(cal_ep_items.items()):
            i_pick, c_pick = items[int(rng_reg.integers(len(items)))]
            scores_r.append(1.0 - float(p_cell_cal[i_pick, c_pick]))
        arr_r = np.asarray(scores_r, dtype=np.float64)
        lvl_r = min(1.0, math.ceil((len(arr_r) + 1) * (1.0 - alpha)) / float(len(arr_r)))
        q_r = float(np.quantile(arr_r, lvl_r, method="higher"))
        tau_r = max(0.0, 1.0 - q_r)

        y_reg_test = ds_test.belief_targets[:, cols]
        p_reg_test = p_cell_test[:, cols]
        pos_reg = y_reg_test > 0.5
        recall_r = float(np.mean(p_reg_test[pos_reg] >= tau_r)) if pos_reg.any() else None
        fpr_r = float(np.mean(p_reg_test[~pos_reg] >= tau_r)) if (~pos_reg).any() else None
        region_conf[r_name] = {
            "cal_pos_episodes": len(cal_ep_items),
            "tau_r": round(tau_r, 5),
            "test_pos_recall": None if recall_r is None else round(recall_r, 4),
            "test_neg_alarm_rate": None if fpr_r is None else round(fpr_r, 4),
        }

    return {
        "target_coverage": 1.0 - alpha,
        "class_mondrian_hazard_3s": {
            "cal_pos_episodes": len(cal_pos_idx),
            "cal_neg_episodes": len(cal_neg_idx),
            "q1_pos": round(q1, 5),
            "q0_neg": round(q0, 5),
            "test_y1_episode_coverage": round(cov1_ep, 4),
            "test_y0_episode_coverage": round(cov0_ep, 4),
            "test_y1_all_steps_coverage": round(cov1_all, 4),
            "test_y0_all_steps_coverage": round(cov0_all, 4),
            "test_marginal_all_steps_coverage": round(marginal_cov, 4),
            "test_avg_set_size": round(avg_set_size, 4),
        },
        "region_mondrian_polar": region_conf,
    }


def _train_and_eval_ablation(
    name: str,
    model: nn.Module,
    *,
    is_no_belief: bool,
    ds_train: TrajectoryWindowDataset,
    ds_cal: TrajectoryWindowDataset,
    ds_test: TrajectoryWindowDataset,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: str = "cpu",
    show_progress: bool = True,
) -> dict[str, Any]:
    _set_seed(seed)
    dev = torch.device(device)
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    b_pos = float(ds_train.belief_targets.mean())
    b_pw = torch.full(
        (ds_train.grid_dim,),
        min(max(math.sqrt((1.0 - max(b_pos, 1e-6)) / max(b_pos, 1e-6)), 1.0), 6.0),
        dtype=torch.float32,
        device=dev,
    )
    h_pos = float(ds_train.hazard_targets.mean())
    h_pw = torch.tensor(
        min(max(math.sqrt((1.0 - max(h_pos, 1e-6)) / max(h_pos, 1e-6)), 1.0), 4.0),
        device=dev,
    )

    b_crit = nn.BCEWithLogitsLoss(pos_weight=b_pw)
    h_crit = nn.BCEWithLogitsLoss(pos_weight=h_pw)

    if is_no_belief:
        train_params = [p for n_p, p in model.named_parameters() if not n_p.startswith("belief_head")]
    else:
        train_params = list(model.parameters())

    optimizer = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    n_train = len(ds_train)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    bar = ProgressBar(
        total=max(epochs, 1),
        desc=f"{ds_train.grid_dim}d {name}",
        unit="epoch",
        enabled=show_progress,
        leave=False,
    )

    try:
        for _ep in range(epochs):
            model.train()
            perm = rng.permutation(n_train)
            loss_sum = 0.0
            n_batches = 0
            for start in range(0, n_train, batch_size):
                idx = perm[start : min(n_train, start + batch_size)]
                xb, yb, yh = ds_train.gather_batch(idx)
                xb, yb, yh = xb.to(dev), yb.to(dev), yh.to(dev)
                optimizer.zero_grad()
                _, b_logits, h_logit = model(xb)
                loss_h = h_crit(h_logit, yh)
                if is_no_belief:
                    loss = loss_h
                else:
                    loss = b_crit(b_logits, yb) + loss_h
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 2.0)
                optimizer.step()
                loss_sum += float(loss.item())
                n_batches += 1
            scheduler.step()
            bar.update(1, postfix=f"loss={loss_sum / max(n_batches, 1):.4f}")
    finally:
        bar.close(clear=True)

    train_s = time.perf_counter() - t0

    # For GRU-NoBelief, train a frozen-representation linear probe on Train split for representation comparison
    probe_head: nn.Linear | None = None
    if is_no_belief:
        model.eval()
        probe_head = nn.Linear(128, ds_train.grid_dim).to(dev)
        p_opt = torch.optim.AdamW(probe_head.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(6):
            perm = rng.permutation(n_train)
            for start in range(0, n_train, batch_size):
                idx = perm[start : min(n_train, start + batch_size)]
                xb, yb, _ = ds_train.gather_batch(idx)
                xb, yb = xb.to(dev), yb.to(dev)
                with torch.no_grad():
                    feat, _, _ = model(xb)
                p_opt.zero_grad()
                loss_p = b_crit(probe_head(feat), yb)
                loss_p.backward()
                p_opt.step()

    b_log_cal, h_log_cal = _predict_all(model, ds_cal, probe_head=probe_head, device=dev)
    b_log_test, h_log_test = _predict_all(model, ds_test, probe_head=probe_head, device=dev)

    region_masks = get_polar_region_masks(ds_train.grid_dim)
    p_cell_cal = np.empty_like(b_log_cal)
    p_cell_test = np.empty_like(b_log_test)
    p_cell_raw_test = 1.0 / (1.0 + np.exp(-np.clip(b_log_test, -30.0, 30.0)))

    regional_metrics: dict[str, Any] = {}
    for r_name, r_mask in region_masks.items():
        cols = np.flatnonzero(r_mask)
        a_r, b_r = _fit_platt(b_log_cal[:, cols], ds_cal.belief_targets[:, cols])
        p_cell_cal[:, cols] = 1.0 / (1.0 + np.exp(-np.clip(a_r * b_log_cal[:, cols] + b_r, -30.0, 30.0)))
        p_cell_test[:, cols] = 1.0 / (1.0 + np.exp(-np.clip(a_r * b_log_test[:, cols] + b_r, -30.0, 30.0)))

        y_r = ds_test.belief_targets[:, cols].reshape(-1)
        p_r_cal = p_cell_test[:, cols].reshape(-1)
        p_r_raw = p_cell_raw_test[:, cols].reshape(-1)
        regional_metrics[r_name] = {
            "num_cells": int(len(cols)),
            "pos_rate": round(float(y_r.mean()), 5),
            "auroc": round(_auroc_binary(y_r, p_r_cal), 4),
            "pr_auc": round(_pr_auc_binary(y_r, p_r_cal), 4),
            "brier": round(float(np.mean((p_r_cal - y_r) ** 2)), 5),
            "raw_ece": round(_ece_binary(y_r, p_r_raw, n_bins=15), 5),
            "calibrated_ece": round(_ece_binary(y_r, p_r_cal, n_bins=15), 5),
        }

    # Global belief metrics
    y_flat = ds_test.belief_targets.reshape(-1)
    p_flat = p_cell_test.reshape(-1)
    macro_pr_list = []
    for k in range(ds_test.grid_dim):
        if ds_test.belief_targets[:, k].sum() > 0:
            macro_pr_list.append(_pr_auc_binary(ds_test.belief_targets[:, k], p_cell_test[:, k]))

    actionable_cols = np.flatnonzero(
        region_masks["front_near"] | region_masks["front_mid"] | region_masks["right_hook_lateral"]
    )
    y_act = ds_test.belief_targets[:, actionable_cols].reshape(-1)
    p_act = p_cell_test[:, actionable_cols].reshape(-1)

    # Downstream hazard_3s calibration & metrics
    a_h, b_h = _fit_platt(h_log_cal, ds_cal.hazard_targets)
    p_haz_cal = 1.0 / (1.0 + np.exp(-np.clip(a_h * h_log_cal + b_h, -30.0, 30.0)))
    p_haz_test = 1.0 / (1.0 + np.exp(-np.clip(a_h * h_log_test + b_h, -30.0, 30.0)))
    y_haz_test = ds_test.hazard_targets

    neg_h = y_haz_test < 0.5
    slice_haz: dict[str, Any] = {}
    for s_name, s_mask in (
        ("nv1_true_blind", ds_test.nv1_true_blind & (y_haz_test > 0.5)),
        ("nv2_seen_prior", ds_test.nv2_seen_prior & (y_haz_test > 0.5)),
        ("reappear_vis_le_3s", ds_test.reappear_vis_le_3s & (y_haz_test > 0.5)),
    ):
        if s_mask.any() and neg_h.any():
            m = s_mask | neg_h
            slice_haz[s_name] = {
                "pos_steps": int(s_mask.sum()),
                "auroc": round(_auroc_binary(y_haz_test[m], p_haz_test[m]), 4),
                "mean_prob": round(float(p_haz_test[s_mask].mean()), 4),
            }
        else:
            slice_haz[s_name] = {"pos_steps": int(s_mask.sum()), "auroc": None, "mean_prob": None}

    conformal = _mondrian_conformal_evaluation(
        p_haz_cal,
        ds_cal.hazard_targets,
        ds_cal,
        p_haz_test,
        y_haz_test,
        ds_test,
        p_cell_cal,
        p_cell_test,
        region_masks,
        alpha=0.10,
    )

    return {
        "model": name,
        "is_no_belief_linear_probe": is_no_belief,
        "params": n_params,
        "train_time_s": round(train_s, 2),
        "spatial_belief": {
            "cell_pos_rate": round(float(y_flat.mean()), 5),
            "cell_auroc": round(_auroc_binary(y_flat, p_flat), 4),
            "cell_micro_pr_auc": round(_pr_auc_binary(y_flat, p_flat), 4),
            "cell_macro_pr_auc": round(float(np.mean(macro_pr_list)), 4) if macro_pr_list else 0.0,
            "actionable_conflict_zones_pr_auc": round(_pr_auc_binary(y_act, p_act), 4),
            "actionable_conflict_zones_brier": round(float(np.mean((p_act - y_act) ** 2)), 5),
            "brier_overall": round(float(np.mean((p_flat - y_flat) ** 2)), 5),
            "calibrated_ece_overall": round(_ece_binary(y_flat, p_flat, n_bins=15), 5),
            "regional_metrics": regional_metrics,
        },
        "downstream_hazard_3s": {
            "base_rate": round(float(y_haz_test.mean()), 5),
            "auroc": round(_auroc_binary(y_haz_test, p_haz_test), 4),
            "pr_auc": round(_pr_auc_binary(y_haz_test, p_haz_test), 4),
            "brier": round(float(np.mean((p_haz_test - y_haz_test) ** 2)), 5),
            "calibrated_ece": round(_ece_binary(y_haz_test, p_haz_test, n_bins=15), 5),
            "slices": slice_haz,
        },
        "mondrian_conformal_90": conformal,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate G2 belief & hazard calibration pilot (24d vs 18d).")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--hard-train", type=int, default=100)
    parser.add_argument("--hard-cal", type=int, default=30)
    parser.add_argument("--hard-test", type=int, default=30)
    parser.add_argument("--med-train", type=int, default=60)
    parser.add_argument("--med-cal", type=int, default=20)
    parser.add_argument("--med-test", type=int, default=20)
    parser.add_argument("--backend", default="libsumo", choices=("libsumo", "traci"))
    parser.add_argument("--no-progress", dest="progress", action="store_false", default=True)
    args = parser.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))

    hard_cfg = REPO_ROOT / "configs/env/utbm_hard_v2.yaml"
    med_cfg = REPO_ROOT / "configs/env/utbm_medium_v2.yaml"

    train_specs = [
        ("utbm_hard_v2", hard_cfg, list(range(0, args.hard_train))),
        ("utbm_medium_v2", med_cfg, list(range(1000, 1000 + args.med_train))),
    ]
    c_h, c_m = args.hard_train, 1000 + args.med_train
    cal_specs = [
        ("utbm_hard_v2", hard_cfg, list(range(c_h, c_h + args.hard_cal))),
        ("utbm_medium_v2", med_cfg, list(range(c_m, c_m + args.med_cal))),
    ]
    t_h, t_m = c_h + args.hard_cal, c_m + args.med_cal
    test_specs = [
        ("utbm_hard_v2", hard_cfg, list(range(t_h, t_h + args.hard_test))),
        ("utbm_medium_v2", med_cfg, list(range(t_m, t_m + args.med_test))),
    ]

    print("Collecting episode-disjoint trajectories (Train / Cal / Test) for both 24d and 18d grids...")
    tr_trajs, tr_stats = collect_split_trajectories(
        train_specs, backend=args.backend, split_name="train", show_progress=args.progress
    )
    cal_trajs, cal_stats = collect_split_trajectories(
        cal_specs, backend=args.backend, split_name="cal", show_progress=args.progress
    )
    te_trajs, te_stats = collect_split_trajectories(
        test_specs, backend=args.backend, split_name="test", show_progress=args.progress
    )
    print("Dataset stats:", {"train": tr_stats, "cal": cal_stats, "test": te_stats})

    grid_reports: dict[str, Any] = {}
    for grid_dim in (24, 18):
        print(f"\n=== Evaluating Polar Grid Dim = {grid_dim} ===")
        ds_train = TrajectoryWindowDataset(tr_trajs, grid_dim=grid_dim, seq_len=args.seq_len)
        ds_cal = TrajectoryWindowDataset(cal_trajs, grid_dim=grid_dim, seq_len=args.seq_len)
        ds_test = TrajectoryWindowDataset(te_trajs, grid_dim=grid_dim, seq_len=args.seq_len)

        ablation_specs: list[tuple[str, nn.Module, bool]] = [
            ("MLP+Belief", SingleFrameMLPBelief(obs_dim=ds_train.obs_dim, grid_dim=grid_dim), False),
            ("GRU-MLP+Belief", GRUMLPBelief(obs_dim=ds_train.obs_dim, grid_dim=grid_dim), False),
            ("GRU-EntityAttn+Belief", GRUEntityAttnBelief(grid_dim=grid_dim, use_belief=True), False),
            ("GRU-NoBelief", GRUEntityAttnBelief(grid_dim=grid_dim, use_belief=False), True),
        ]

        m_results: list[dict[str, Any]] = []
        for m_name, model, no_bel in ablation_specs:
            res = _train_and_eval_ablation(
                m_name,
                model,
                is_no_belief=no_bel,
                ds_train=ds_train,
                ds_cal=ds_cal,
                ds_test=ds_test,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                device=args.device,
                show_progress=args.progress,
            )
            m_results.append(res)
            sb = res["spatial_belief"]
            hz = res["downstream_hazard_3s"]
            cm = res["mondrian_conformal_90"]["class_mondrian_hazard_3s"]
            max_reg_ece = max(
                v["calibrated_ece"]
                for k, v in sb["regional_metrics"].items()
                if k != "rear_nonconflict"
            )
            print(
                f"[grid={grid_dim}d | {m_name} ({res['params']}p)] "
                f"cell_AUC={sb['cell_auroc']}, cell_PR={sb['cell_micro_pr_auc']} (act_PR={sb['actionable_conflict_zones_pr_auc']}), "
                f"Brier={sb['brier_overall']}, maxRegECE={max_reg_ece}, "
                f"haz3s_AUC={hz['auroc']}, haz3s_PR={hz['pr_auc']}, "
                f"Mondrian_y1={cm['test_y1_episode_coverage']}"
            )

        by_m = {r["model"]: r for r in m_results}
        best_gru = max(
            (by_m["GRU-EntityAttn+Belief"], by_m["GRU-MLP+Belief"]),
            key=lambda r: r["spatial_belief"]["cell_micro_pr_auc"],
        )
        mlp_b = by_m["MLP+Belief"]
        no_b = by_m["GRU-NoBelief"]
        actionable_ece_ok = all(
            v["calibrated_ece"] <= 0.05
            for k, v in best_gru["spatial_belief"]["regional_metrics"].items()
            if k != "rear_nonconflict"
        )
        gate_ok = bool(
            best_gru["spatial_belief"]["cell_auroc"] >= 0.80
            and actionable_ece_ok
            and best_gru["spatial_belief"]["cell_micro_pr_auc"] > mlp_b["spatial_belief"]["cell_micro_pr_auc"]
            and best_gru["spatial_belief"]["cell_micro_pr_auc"] > no_b["spatial_belief"]["cell_micro_pr_auc"]
            and best_gru["downstream_hazard_3s"]["pr_auc"] > mlp_b["downstream_hazard_3s"]["pr_auc"]
            and best_gru["downstream_hazard_3s"]["pr_auc"] > no_b["downstream_hazard_3s"]["pr_auc"]
            and best_gru["mondrian_conformal_90"]["class_mondrian_hazard_3s"]["test_y1_episode_coverage"] >= 0.85
        )
        grid_reports[f"{grid_dim}d"] = {
            "grid_dim": grid_dim,
            "best_gru_model": best_gru["model"],
            "gate_pass": gate_ok,
            "models": m_results,
        }

    def _best_gru_haz_pr(grid_rep: dict[str, Any]) -> float:
        best_name = grid_rep["best_gru_model"]
        for m in grid_rep["models"]:
            if m["model"] == best_name:
                return float(m["downstream_hazard_3s"]["pr_auc"])
        return 0.0

    passing_grids = [v for v in grid_reports.values() if v["gate_pass"]]
    gate_g2_pass = len(passing_grids) > 0
    selected_grid: str | None = (
        f"{max(passing_grids, key=_best_gru_haz_pr)['grid_dim']}d"
        if passing_grids
        else None
    )
    payload = {
        "gate": "G2",
        "config": {
            "seq_len": args.seq_len,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "presets": ["utbm_hard_v2", "utbm_medium_v2"],
            "los_contract": {"num_rays": 5, "min_vis_ratio": 0.30},
        },
        "dataset_stats": {"train": tr_stats, "cal": cal_stats, "test": te_stats},
        "criteria": {
            "best_gru_cell_auroc_gte": 0.80,
            "all_actionable_regional_ece_lte": 0.05,
            "best_gru_beats_mlp_and_nobelief_on_cell_and_hazard_pr_auc": True,
            "class_mondrian_y1_coverage_gte": 0.85,
        },
        "gate_g2_pass": gate_g2_pass,
        "selected_grid": selected_grid,
        "grids": grid_reports,
    }

    out_path = REPO_ROOT / "outputs/v2/pilot_belief_g2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    doc_path = REPO_ROOT / "docs/audits/mdp_v2_belief_pilot_g2.json"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nGate G2 PASS={gate_g2_pass} selected_grid={selected_grid} -> {out_path} & {doc_path}")
    if not gate_g2_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
