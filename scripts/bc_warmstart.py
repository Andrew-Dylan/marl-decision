"""M2: Lightweight Oracle-IDM trajectory collection + BC/Critic/Belief warm-start."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from marl_decision.algos.belief import compute_masked_belief_loss, compute_polar_hidden_belief_target
from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.ppo import MAPPOTrainer
from marl_decision.baselines.idm_policy import IDMPolicy
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.utils.config import load_config


RESERVED_EVAL_RANGES: tuple[tuple[int, int], ...] = (
    (0, 99),      # Confirmation held-out seeds
    (2000, 2099), # Screening held-out validation seeds
)


def validate_collect_seed_range(
    start_seed: int,
    episodes: int,
    *,
    allow_overlap: bool = False,
) -> None:
    """Enforce strict seed isolation between BC collection and held-out eval sets."""
    if episodes <= 0:
        raise ValueError(f"episodes must be positive, got {episodes}")
    if allow_overlap:
        return
    lo = int(start_seed)
    hi = lo + int(episodes) - 1
    for r_lo, r_hi in RESERVED_EVAL_RANGES:
        if lo <= r_hi and hi >= r_lo:
            raise ValueError(
                f"Collection seed range [{lo}, {hi}] overlaps reserved eval range [{r_lo}, {r_hi}]. "
                "Use e.g. --collect-seed 3000 (or pass --allow-overlap explicitly)."
            )


def discretize_idm_step(
    *,
    prev_speed: float,
    next_speed: float,
    dt: float,
    prev_lane: int,
    next_lane: int,
    env_mask: np.ndarray,
    action_names: Sequence[str],
    accel_delta: float = 2.0,
    strong_accel_delta: float = 2.5,
    decel_delta: float = -1.0,
    yield_decel: float = -3.5,
) -> int:
    """Map realized IDM kinematics over ``dt`` onto a valid discrete action index."""
    name_to_idx = {str(n): i for i, n in enumerate(action_names)}
    mask_arr = np.asarray(env_mask, dtype=bool)

    lane_diff = int(next_lane) - int(prev_lane)
    if lane_diff > 0 and "lane_left" in name_to_idx:
        idx = name_to_idx["lane_left"]
        if mask_arr[idx]:
            return idx
    elif lane_diff < 0 and "lane_right" in name_to_idx:
        idx = name_to_idx["lane_right"]
        if mask_arr[idx]:
            return idx

    realized_accel = (float(next_speed) - float(prev_speed)) / max(float(dt), 1e-6)
    nominal_deltas: dict[str, float] = {
        "keep": 0.0,
        "accel": float(accel_delta),
        "strong_accel": float(strong_accel_delta),
        "decel": float(decel_delta),
        "yield_stop": float(yield_decel),
    }

    if realized_accel >= 0.5 * (float(accel_delta) + float(strong_accel_delta)):
        cand = "strong_accel"
    elif realized_accel >= 0.5 * float(accel_delta):
        cand = "accel"
    elif realized_accel > 0.5 * float(decel_delta):
        cand = "keep"
    elif realized_accel > 0.5 * (float(decel_delta) + float(yield_decel)):
        cand = "decel"
    else:
        cand = "yield_stop"

    if cand in name_to_idx and mask_arr[name_to_idx[cand]]:
        return name_to_idx[cand]

    # Fall back to closest valid longitudinal action under env_mask
    best_idx = name_to_idx.get("keep", 0)
    best_err = float("inf")
    for act_name, nom_a in nominal_deltas.items():
        if act_name not in name_to_idx:
            continue
        idx = name_to_idx[act_name]
        if not mask_arr[idx]:
            continue
        err = abs(nom_a - realized_accel)
        if err < best_err:
            best_err = err
            best_idx = idx
    return int(best_idx)


def collect_idm_dataset(
    env_cfg: dict[str, Any],
    *,
    episodes: int,
    start_seed: int,
    backend: str,
    gamma: float,
    belief_dim: int,
    allow_overlap: bool = False,
) -> dict[str, np.ndarray]:
    """Collect Oracle-IDM trajectories with MC returns and CTDE occlusion belief targets."""
    validate_collect_seed_range(start_seed, episodes, allow_overlap=allow_overlap)
    env = AVCyclistParallelEnv(env_cfg, backend=backend, control_mode="idm")
    policy = IDMPolicy(env=env, num_actions=env.num_actions, seed=start_seed)
    dt = float(env.sim_step_length) * float(env.action_repeat)

    act_cfg = env_cfg.get("action", {})
    accel_delta = float(act_cfg.get("accel_delta", 2.0))
    strong_accel_delta = float(act_cfg.get("strong_accel_delta", 2.5))
    decel_delta = float(act_cfg.get("decel_delta", -1.0))
    yield_decel = float(act_cfg.get("yield_decel", -3.5))

    seq_obs: list[np.ndarray] = []
    seq_gstate: list[np.ndarray] = []
    seq_masks: list[np.ndarray] = []
    seq_actions: list[np.ndarray] = []
    seq_returns: list[np.ndarray] = []
    seq_beliefs: list[np.ndarray] = []
    seq_valid: list[np.ndarray] = []
    ep_av_pass: list[float] = []

    try:
        for ep_idx in range(episodes):
            ep_seed = int(start_seed + ep_idx)
            policy.reset(seed=ep_seed)
            obs, infos = env.reset(seed=ep_seed)
            agents = list(env.possible_agents)

            ep_obs: dict[str, list[np.ndarray]] = {a: [] for a in agents}
            ep_gs: dict[str, list[np.ndarray]] = {a: [] for a in agents}
            ep_mask: dict[str, list[np.ndarray]] = {a: [] for a in agents}
            ep_act: dict[str, list[int]] = {a: [] for a in agents}
            ep_rew: dict[str, list[float]] = {a: [] for a in agents}
            ep_bel: dict[str, list[np.ndarray]] = {a: [] for a in agents}
            ep_val: dict[str, list[bool]] = {a: [] for a in agents}

            while env.agents:
                pre_snap = env._last_snapshot
                g_state = env.state()
                pre_kin: dict[str, tuple[float, int, bool, np.ndarray]] = {}
                for aid in agents:
                    inf = infos.get(aid, {})
                    active = bool(inf.get("active", False)) and pre_snap is not None and aid in pre_snap.vehicles
                    if active:
                        veh = pre_snap.vehicles[aid]
                        b_tgt = compute_polar_hidden_belief_target(
                            pre_snap,
                            aid,
                            perception_range=float(env.obs_config.perception_range),
                            cyclist_vclass=env.obs_config.cyclist_vclass,
                            min_vis_ratio=float(env.obs_config.los_min_vis_ratio),
                            num_rays=int(env.obs_config.los_num_rays),
                            grid_dim=belief_dim,
                        )
                        pre_kin[aid] = (float(veh.speed), int(veh.lane_index), True, b_tgt.astype(np.float32))
                    else:
                        pre_kin[aid] = (0.0, 0, False, np.zeros((belief_dim,), dtype=np.float32))

                dummy_actions = policy.select_actions(obs, infos)
                next_obs, rewards, terms, truncs, next_infos = env.step(dummy_actions)
                post_snap = env._last_snapshot

                for aid in agents:
                    v0, l0, was_active, b_tgt = pre_kin[aid]
                    m_vec = np.asarray(
                        infos.get(aid, {}).get("action_mask", np.ones((env.num_actions,), dtype=bool)),
                        dtype=bool,
                    )
                    o_vec = np.asarray(obs.get(aid, np.zeros((env.obs_builder.obs_dim,), dtype=np.float32)), dtype=np.float32)
                    rew = float(rewards.get(aid, 0.0))

                    if was_active and post_snap is not None and aid in post_snap.vehicles:
                        v1 = float(post_snap.vehicles[aid].speed)
                        l1 = int(post_snap.vehicles[aid].lane_index)
                        tgt_act = discretize_idm_step(
                            prev_speed=v0,
                            next_speed=v1,
                            dt=dt,
                            prev_lane=l0,
                            next_lane=l1,
                            env_mask=m_vec,
                            action_names=env.action_names,
                            accel_delta=accel_delta,
                            strong_accel_delta=strong_accel_delta,
                            decel_delta=decel_delta,
                            yield_decel=yield_decel,
                        )
                        is_valid = True
                    elif was_active and bool(next_infos.get(aid, {}).get("arrived", False)):
                        tgt_act = discretize_idm_step(
                            prev_speed=v0,
                            next_speed=v0,
                            dt=dt,
                            prev_lane=l0,
                            next_lane=l0,
                            env_mask=m_vec,
                            action_names=env.action_names,
                            accel_delta=accel_delta,
                            strong_accel_delta=strong_accel_delta,
                            decel_delta=decel_delta,
                            yield_decel=yield_decel,
                        )
                        is_valid = True
                    else:
                        tgt_act = 0
                        is_valid = False

                    ep_obs[aid].append(o_vec)
                    ep_gs[aid].append(np.asarray(g_state, dtype=np.float32))
                    ep_mask[aid].append(m_vec)
                    ep_act[aid].append(int(tgt_act))
                    ep_rew[aid].append(rew)
                    ep_bel[aid].append(b_tgt)
                    ep_val[aid].append(is_valid)

                obs, infos = next_obs, next_infos
                if all(terms.get(a, False) or truncs.get(a, False) for a in rewards):
                    break

            ep_metrics = env.drain_remaining_cyclists().to_dict()
            ep_av_pass.append(float(ep_metrics.get("av_passing_rate_pct", 0.0)))

            for aid in agents:
                val_arr = np.asarray(ep_val[aid], dtype=bool)
                if not np.any(val_arr):
                    continue
                rew_arr = np.asarray(ep_rew[aid], dtype=np.float32)
                ret_arr = np.zeros_like(rew_arr)
                g_acc = 0.0
                for t in range(len(rew_arr) - 1, -1, -1):
                    if val_arr[t]:
                        g_acc = float(rew_arr[t]) + float(gamma) * g_acc
                        ret_arr[t] = g_acc
                seq_obs.append(np.stack(ep_obs[aid], axis=0))
                seq_gstate.append(np.stack(ep_gs[aid], axis=0))
                seq_masks.append(np.stack(ep_mask[aid], axis=0))
                seq_actions.append(np.asarray(ep_act[aid], dtype=np.int64))
                seq_returns.append(ret_arr)
                seq_beliefs.append(np.stack(ep_bel[aid], axis=0))
                seq_valid.append(val_arr)
    finally:
        env.close()

    if not seq_obs:
        raise RuntimeError("No active IDM trajectories collected.")

    max_len = max(arr.shape[0] for arr in seq_obs)
    n_traj = len(seq_obs)
    obs_dim = seq_obs[0].shape[1]
    state_dim = seq_gstate[0].shape[1]
    num_actions = seq_masks[0].shape[1]

    obs_pad = np.zeros((n_traj, max_len, obs_dim), dtype=np.float32)
    gs_pad = np.zeros((n_traj, max_len, state_dim), dtype=np.float32)
    mask_pad = np.ones((n_traj, max_len, num_actions), dtype=bool)
    act_pad = np.zeros((n_traj, max_len), dtype=np.int64)
    ret_pad = np.zeros((n_traj, max_len), dtype=np.float32)
    bel_pad = np.zeros((n_traj, max_len, belief_dim), dtype=np.float32)
    val_pad = np.zeros((n_traj, max_len), dtype=bool)

    for i in range(n_traj):
        t_len = seq_obs[i].shape[0]
        obs_pad[i, :t_len] = seq_obs[i]
        gs_pad[i, :t_len] = seq_gstate[i]
        mask_pad[i, :t_len] = seq_masks[i]
        act_pad[i, :t_len] = seq_actions[i]
        ret_pad[i, :t_len] = seq_returns[i]
        bel_pad[i, :t_len] = seq_beliefs[i]
        val_pad[i, :t_len] = seq_valid[i]

    return {
        "obs": obs_pad,
        "global_state": gs_pad,
        "env_mask": mask_pad,
        "action": act_pad,
        "mc_return": ret_pad,
        "belief_target": bel_pad,
        "valid": val_pad,
        "mean_av_pass": np.asarray([float(np.mean(ep_av_pass))], dtype=np.float32),
    }


def train_bc_warmstart(
    dataset: dict[str, np.ndarray],
    *,
    env_cfg: dict[str, Any],
    algo_cfg: AlgoConfig,
    epochs: int,
    batch_trajs: int,
    lr: float,
    seed: int,
    output_ckpt: Path,
    class_weight_power: float = 0.0,
    max_class_weight: float = 4.0,
) -> dict[str, Any]:
    """Train Actor (BC), Value Critic (MC returns), and Belief Head on IDM trajectories."""
    tmp_env = AVCyclistParallelEnv(env_cfg, backend="libsumo")
    obs_dim = tmp_env.obs_builder.obs_dim
    state_dim = tmp_env.obs_builder.state_dim
    num_actions = tmp_env.num_actions
    ego_dim = tmp_env.obs_builder.ego_dim
    max_cyclists = tmp_env.obs_config.max_cyclists
    max_vehicles = tmp_env.obs_config.max_vehicles
    action_names = list(tmp_env.action_names)
    agent_ids = list(tmp_env.possible_agents)
    tmp_env.close()

    trainer = MAPPOTrainer(
        obs_dim=obs_dim,
        state_dim=state_dim,
        num_actions=num_actions,
        ego_dim=ego_dim,
        max_cyclists=max_cyclists,
        max_vehicles=max_vehicles,
        agent_ids=agent_ids,
        algo_cfg=algo_cfg,
        seed=seed,
    )
    opt = torch.optim.Adam(trainer.policy.parameters(), lr=float(lr), eps=1e-5)

    obs_all = dataset["obs"]
    gs_all = dataset["global_state"]
    mask_all = dataset["env_mask"]
    act_all = dataset["action"]
    ret_all = dataset["mc_return"]
    bel_all = dataset["belief_target"]
    val_all = dataset["valid"]
    n_traj, t_len, _ = obs_all.shape

    rng = np.random.default_rng(seed)
    device = torch.device(algo_cfg.device)
    class_weights_t: torch.Tensor | None = None
    if float(class_weight_power) > 0.0:
        valid_acts_np = act_all[val_all]
        counts = np.bincount(valid_acts_np, minlength=num_actions).astype(np.float64)
        nonzero = counts[counts > 0]
        ref = float(np.median(nonzero)) if len(nonzero) > 0 else 1.0
        raw_w = np.where(counts > 0, (ref / np.maximum(counts, 1.0)) ** float(class_weight_power), 1.0)
        capped_w = np.clip(raw_w, 0.5, float(max_class_weight)).astype(np.float32)
        class_weights_t = torch.as_tensor(capped_w, dtype=torch.float32, device=device)
        print("[M2] Mild class weights:", {action_names[i]: round(float(capped_w[i]), 3) for i in range(num_actions)})
    last_stats: dict[str, float] = {}

    for ep in range(1, max(1, int(epochs)) + 1):
        perm = rng.permutation(n_traj)
        ce_list, vf_list, bel_list, acc_list = [], [], [], []
        for start in range(0, n_traj, max(1, int(batch_trajs))):
            idx = perm[start : start + max(1, int(batch_trajs))]
            bsz = len(idx)
            obs_t = torch.as_tensor(obs_all[idx], dtype=torch.float32, device=device)
            gs_t = torch.as_tensor(gs_all[idx], dtype=torch.float32, device=device)
            mask_t = torch.as_tensor(mask_all[idx], dtype=torch.bool, device=device)
            act_t = torch.as_tensor(act_all[idx], dtype=torch.long, device=device)
            ret_t = torch.as_tensor(ret_all[idx], dtype=torch.float32, device=device)
            bel_t = torch.as_tensor(bel_all[idx], dtype=torch.float32, device=device)
            val_t = torch.as_tensor(val_all[idx], dtype=torch.bool, device=device)

            init_rnn = torch.zeros((bsz, algo_cfg.rnn_hidden_dim), dtype=torch.float32, device=device)
            logits_seq, _, b_logits_seq = trainer.policy.forward_actor_seq(
                obs_t,
                init_rnn,
                eff_mask_seq=mask_t,
                env_mask_seq=mask_t,
                return_belief=True,
                return_raw_logits=False,
            )
            valid_f = val_t.float()
            denom = valid_f.sum().clamp_min(1.0)

            ce_raw = F.cross_entropy(
                logits_seq.reshape(bsz * t_len, num_actions),
                act_t.reshape(bsz * t_len),
                weight=class_weights_t,
                reduction="none",
            ).reshape(bsz, t_len)
            ce_loss = (ce_raw * valid_f).sum() / denom

            pred_val = trainer.policy.forward_value(
                obs_t.reshape(bsz * t_len, obs_dim),
                gs_t.reshape(bsz * t_len, state_dim) if algo_cfg.centralized_critic else None,
            ).reshape(bsz, t_len)
            vf_loss = 0.5 * (((pred_val - ret_t) ** 2) * valid_f).sum() / denom

            loss = ce_loss + 0.5 * vf_loss
            b_loss_val = 0.0
            if algo_cfg.use_belief and b_logits_seq is not None:
                b_loss = compute_masked_belief_loss(
                    b_logits_seq,
                    bel_t,
                    valid_mask=val_t,
                    pos_weight=algo_cfg.belief_pos_weight,
                )
                loss = loss + algo_cfg.belief_loss_coef * b_loss
                b_loss_val = float(b_loss.item())

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainer.policy.parameters(), algo_cfg.max_grad_norm)
            opt.step()

            with torch.no_grad():
                pred_act = torch.argmax(logits_seq, dim=-1)
                acc = (((pred_act == act_t).float()) * valid_f).sum() / denom
            ce_list.append(float(ce_loss.item()))
            vf_list.append(float(vf_loss.item()))
            bel_list.append(b_loss_val)
            acc_list.append(float(acc.item()))

        last_stats = {
            "epoch": float(ep),
            "ce_loss": float(np.mean(ce_list)),
            "vf_loss": float(np.mean(vf_list)),
            "belief_loss": float(np.mean(bel_list)),
            "train_acc": float(np.mean(acc_list)),
        }
        print(
            f"[BC ep {ep:2d}/{epochs}] ce={last_stats['ce_loss']:.4f} "
            f"vf={last_stats['vf_loss']:.4f} bel={last_stats['belief_loss']:.4f} "
            f"acc={last_stats['train_acc']*100:.2f}%"
        )

    valid_acts = act_all[val_all].tolist()
    act_dist = {action_names[k]: int(v) for k, v in sorted(Counter(valid_acts).items())}
    summary = {
        "n_trajectories": int(n_traj),
        "valid_steps": int(val_all.sum()),
        "action_distribution": act_dist,
        **last_stats,
    }
    trainer.save_checkpoint(output_ckpt, extra={"bc_summary": summary})
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect Oracle-IDM trajectories and BC-warmstart MAPPOTrainer.")
    p.add_argument("--env-config", type=str, default="configs/env/utbm_hard_v2.yaml")
    p.add_argument("--algo-config", type=str, default="configs/algo/mappo_belief_shield.yaml")
    p.add_argument("--backend", type=str, default="libsumo", choices=("libsumo", "traci"))
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--collect-seed", type=int, default=3000)
    p.add_argument("--allow-overlap", action="store_true")
    p.add_argument("--dataset-path", type=str, default="outputs/runs/m2_idm_dataset_s3000_200ep.npz")
    p.add_argument("--load-dataset", action="store_true", help="Load cached --dataset-path instead of re-collecting.")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-trajs", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--class-weight-power", type=float, default=0.0, help="Exponent p for (median/count)^p CE weighting (e.g. 0.5).")
    p.add_argument("--max-class-weight", type=float, default=4.0, help="Upper clip for CE class weights.")
    p.add_argument("--output-ckpt", type=str, default="outputs/runs/m2_bc_warmstart_hard_v2.pt")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(max(1, int(args.threads)))
    env_cfg = load_config(args.env_config)
    algo_cfg = AlgoConfig.from_dict(load_config(args.algo_config))

    ds_path = Path(args.dataset_path)
    if args.load_dataset and ds_path.exists():
        raw = np.load(ds_path)
        dataset = {k: raw[k] for k in raw.files}
        print(f"[M2] Loaded cached dataset from {ds_path} (trajs={dataset['obs'].shape[0]}, valid_steps={int(dataset['valid'].sum())})")
    else:
        dataset = collect_idm_dataset(
            env_cfg,
            episodes=args.episodes,
            start_seed=args.collect_seed,
            backend=args.backend,
            gamma=algo_cfg.gamma,
            belief_dim=algo_cfg.belief_dim,
            allow_overlap=args.allow_overlap,
        )
        ds_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ds_path, **dataset)
        print(
            f"[M2] Saved dataset to {ds_path} (trajs={dataset['obs'].shape[0]}, "
            f"valid_steps={int(dataset['valid'].sum())}, idm_av_pass={float(dataset['mean_av_pass'][0]):.2f}%)"
        )

    summary = train_bc_warmstart(
        dataset,
        env_cfg=env_cfg,
        algo_cfg=algo_cfg,
        epochs=args.epochs,
        batch_trajs=args.batch_trajs,
        lr=args.lr,
        seed=args.seed,
        output_ckpt=Path(args.output_ckpt),
        class_weight_power=args.class_weight_power,
        max_class_weight=args.max_class_weight,
    )
    print(f"[M2] Saved BC checkpoint to {args.output_ckpt}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
