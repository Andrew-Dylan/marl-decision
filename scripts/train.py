"""Phase 2 entrypoint: train IPPO / MAPPO (MLP, GRU, EntityAttn-GRU) policies on AVCyclistParallelEnv."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marl_decision.algos import AlgoConfig, MAPPOTrainer
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.utils.config import load_config
from marl_decision.utils.progress import ProgressBar
from scripts.run_baseline import evaluate_baseline


def compute_eval_selection_score(eval_summary: Mapping[str, Any]) -> float:
    """Safety-first model selection score penalizing collisions and timeout stalls."""
    ret = float(eval_summary.get("mean_av_return", {}).get("mean") or 0.0)
    av_pass = float(eval_summary.get("av_passing_rate_pct", {}).get("mean") or 0.0)
    coll = float(eval_summary.get("collision_rate_pct", {}).get("mean") or 0.0)
    cyc_coll = float(eval_summary.get("cyclist_collision_rate_pct", {}).get("mean") or 0.0)
    timeout = float(eval_summary.get("av_timeout_rate_pct", {}).get("mean") or 0.0)
    return ret + 0.25 * av_pass - 1.20 * coll - 2.50 * cyc_coll - 0.25 * timeout


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train IPPO / MAPPO policies on AVCyclistParallelEnv."
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default="configs/env/utbm_easy_v2.yaml",
        help="Path to environment YAML configuration.",
    )
    parser.add_argument(
        "--algo-config",
        type=str,
        default="configs/algo/mappo.yaml",
        help="Path to algorithm YAML configuration.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument(
        "--backend",
        type=str,
        default="libsumo",
        choices=("libsumo", "traci"),
    )
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from full checkpoint (restores optimizer, steps, and best_eval_score).",
    )
    parser.add_argument(
        "--init-weights",
        type=str,
        default=None,
        help="Initialize weights from checkpoint for curriculum fine-tuning with step counter reset to 0.",
    )
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--log-lines",
        action="store_true",
        help="Print one log line per PPO update instead of a single-line progress bar.",
    )
    parser.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        default=True,
        help="Disable the live progress bar.",
    )
    return parser.parse_args(argv)


def train(argv: Sequence[str] | None = None) -> Path:
    args = parse_args(argv)
    if args.resume and args.init_weights:
        raise ValueError("Cannot specify both --resume and --init-weights.")
    torch.set_num_threads(max(1, int(args.threads)))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    env_cfg = load_config(args.env_config)
    algo_raw = load_config(args.algo_config)
    if args.total_timesteps is not None:
        algo_raw["total_timesteps"] = int(args.total_timesteps)
    if args.rollout_steps is not None:
        algo_raw["rollout_steps"] = int(args.rollout_steps)
    if args.eval_interval is not None:
        algo_raw["eval_interval_updates"] = int(args.eval_interval)
    if args.eval_episodes is not None:
        algo_raw["eval_episodes"] = int(args.eval_episodes)
    if args.device is not None:
        algo_raw["device"] = str(args.device)

    algo_cfg = AlgoConfig.from_dict(algo_raw)
    scenario_name = str(env_cfg.get("scenario", {}).get("name", "utbm"))
    default_run_dir = Path("outputs/runs") / f"{algo_cfg.algo}_{scenario_name}_s{args.seed}"
    run_dir = Path(args.run_dir) if args.run_dir is not None else default_run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg = {
        "env_config_path": str(args.env_config),
        "algo_config_path": str(args.algo_config),
        "seed": int(args.seed),
        "backend": str(args.backend),
        "resume": args.resume,
        "init_weights": args.init_weights,
        "env": env_cfg,
        "algo": algo_cfg.to_dict(),
    }
    (run_dir / "resolved_config.json").write_text(
        json.dumps(resolved_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    writer: Any = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    except Exception:
        writer = None

    env = AVCyclistParallelEnv(
        env_cfg,
        backend=args.backend,
        control_mode="rl",
        gui=False,
    )
    trainer = MAPPOTrainer(
        obs_dim=env.obs_builder.obs_dim,
        state_dim=env.obs_builder.state_dim,
        num_actions=env.num_actions,
        agent_ids=env.possible_agents,
        algo_cfg=algo_cfg,
        ego_dim=env.obs_builder.ego_dim,
        max_cyclists=env.obs_config.max_cyclists,
        max_vehicles=env.obs_config.max_vehicles,
        seed=int(args.seed),
    )

    latest_ckpt = run_dir / "latest.pt"
    best_ckpt = run_dir / "best_model.pt"
    metrics_path = run_dir / "metrics.jsonl"
    best_eval_score = -float("inf")

    if args.resume:
        trainer.load_checkpoint(args.resume)
        if best_ckpt.exists():
            best_raw = torch.load(str(best_ckpt), map_location="cpu", weights_only=False)
            extra_best = best_raw.get("extra", {})
            if isinstance(extra_best, Mapping):
                if "eval_score" in extra_best and extra_best["eval_score"] is not None:
                    best_eval_score = float(extra_best["eval_score"])
                elif "eval" in extra_best and isinstance(extra_best["eval"], Mapping):
                    best_eval_score = compute_eval_selection_score(extra_best["eval"])
    elif args.init_weights:
        trainer.load_weights_only(args.init_weights)

    use_progress = bool(args.progress and not args.log_lines)
    bar = ProgressBar(
        total=max(algo_cfg.total_timesteps, 1),
        desc=f"Train {algo_cfg.algo}/{scenario_name}",
        unit="step",
        enabled=use_progress,
        leave=True,
    )
    if trainer.total_env_steps > 0 and use_progress:
        bar.set_current(trainer.total_env_steps)

    try:
        t_start = time.perf_counter()
        while trainer.total_env_steps < algo_cfg.total_timesteps:
            t_roll = time.perf_counter()
            buf = trainer.collect_rollout(env)
            roll_s = time.perf_counter() - t_roll

            t_upd = time.perf_counter()
            stats = trainer.update(buf)
            upd_s = time.perf_counter() - t_upd

            fps = float(algo_cfg.rollout_steps) / max(roll_s, 1e-6)
            log_row: dict[str, Any] = {
                "update": trainer.update_count,
                "env_steps": trainer.total_env_steps,
                "agent_steps": trainer.total_agent_steps,
                "rollout_fps": round(fps, 1),
                "rollout_s": round(roll_s, 3),
                "update_s": round(upd_s, 3),
                "wall_s": round(time.perf_counter() - t_start, 2),
                "episodes_done": len(trainer.completed_episodes),
                **stats,
            }

            if trainer.completed_episodes:
                recent = trainer.completed_episodes[-min(10, len(trainer.completed_episodes)) :]
                log_row["recent_ep_return"] = round(
                    float(np.mean([r["mean_av_return"] for r in recent])), 4
                )
                log_row["recent_ep_av_pass"] = round(
                    float(np.mean([r["av_passing_rate"] for r in recent])), 4
                )
                log_row["recent_ep_collision_rate"] = round(
                    float(np.mean([1.0 if r["collision_occurred"] else 0.0 for r in recent])), 4
                )

            if writer is not None:
                for k, v in log_row.items():
                    if isinstance(v, (int, float)) and k != "update":
                        writer.add_scalar(f"train/{k}", float(v), trainer.total_env_steps)

            if (
                trainer.update_count % max(1, algo_cfg.save_interval_updates) == 0
                or trainer.total_env_steps >= algo_cfg.total_timesteps
            ):
                trainer.save_checkpoint(latest_ckpt, extra={"metrics": log_row})

            extra_msg = ""
            if algo_cfg.use_belief:
                extra_msg += f" bel={stats['belief_loss']:.3f}"
            if algo_cfg.use_shield:
                extra_msg += f" shd={100.0 * stats['shield_intervention_rate']:.1f}%"
            if algo_cfg.use_lagrangian:
                extra_msg += f" lam={stats['lagrangian_lambda']:.2f}"

            if args.log_lines:
                print(
                    f"[upd {trainer.update_count:4d} | steps {trainer.total_env_steps:7d}/{algo_cfg.total_timesteps}] "
                    f"fps={log_row['rollout_fps']:.0f} pg={stats['policy_loss']:.4f} vf={stats['value_loss']:.4f} "
                    f"ent={stats['entropy']:.3f} kl={stats['approx_kl']:.4f} rew={stats['mean_step_reward']:.4f}{extra_msg}"
                )
            elif use_progress:
                bar.set_current(
                    trainer.total_env_steps,
                    postfix=(
                        f"upd={trainer.update_count} pg={stats['policy_loss']:.3f} "
                        f"vf={stats['value_loss']:.3f} ent={stats['entropy']:.2f} "
                        f"kl={stats['approx_kl']:.4f} rew={stats['mean_step_reward']:.3f}{extra_msg}"
                    ),
                )

            if (
                algo_cfg.eval_episodes > 0
                and trainer.update_count % max(1, algo_cfg.eval_interval_updates) == 0
            ):
                trainer.save_checkpoint(latest_ckpt, extra={"metrics": log_row})
                # Close training env cleanly before running libsumo checkpoint eval (single-process singleton)
                env.close()
                trainer.reset_rollout_cursor()
                _, eval_summary = evaluate_baseline(
                    env_config=env_cfg,
                    policy_name="checkpoint",
                    episodes=algo_cfg.eval_episodes,
                    seed=int(args.seed) + 10000,
                    backend=args.backend,
                    drain_cyclists=True,
                    checkpoint_path=latest_ckpt,
                    verbose=False,
                )
                log_row["eval"] = eval_summary
                eval_score = compute_eval_selection_score(eval_summary)
                log_row["eval_score"] = round(eval_score, 4)
                if eval_score >= best_eval_score:
                    best_eval_score = eval_score
                    trainer.save_checkpoint(
                        best_ckpt,
                        extra={"eval": eval_summary, "eval_score": eval_score},
                    )
                if writer is not None:
                    writer.add_scalar(
                        "eval/mean_av_return",
                        float(eval_summary["mean_av_return"]["mean"] or 0.0),
                        trainer.total_env_steps,
                    )
                    writer.add_scalar(
                        "eval/selection_score",
                        eval_score,
                        trainer.total_env_steps,
                    )
                    writer.add_scalar(
                        "eval/av_passing_rate",
                        float(eval_summary["av_passing_rate_pct"]["mean"] or 0.0),
                        trainer.total_env_steps,
                    )
                    writer.add_scalar(
                        "eval/collision_rate_pct",
                        float(eval_summary["collision_rate_pct"]["mean"] or 0.0),
                        trainer.total_env_steps,
                    )
                    writer.add_scalar(
                        "eval/cyclist_collision_rate_pct",
                        float(eval_summary["cyclist_collision_rate_pct"]["mean"] or 0.0),
                        trainer.total_env_steps,
                    )
                    writer.add_scalar(
                        "eval/max_drac_mps2",
                        float(eval_summary["max_drac_mps2"]["mean"] or 0.0),
                        trainer.total_env_steps,
                    )
                    writer.add_scalar(
                        "eval/shield_intervention_rate_pct",
                        float(eval_summary["shield_intervention_rate_pct"]["mean"] or 0.0),
                        trainer.total_env_steps,
                    )
                if trainer.total_env_steps < algo_cfg.total_timesteps:
                    env = AVCyclistParallelEnv(
                        env_cfg,
                        backend=args.backend,
                        control_mode="rl",
                        gui=False,
                    )
                eval_msg = (
                    f"[eval @ {trainer.total_env_steps}/{algo_cfg.total_timesteps}] "
                    f"AVPass={eval_summary['av_passing_rate_pct']['mean']:.1f}% "
                    f"Coll={eval_summary['collision_rate_pct']['mean']:.1f}% "
                    f"CycC={eval_summary['cyclist_collision_rate_pct']['mean']:.1f}% "
                    f"DRAC={eval_summary['max_drac_mps2']['mean']:.2f} "
                    f"Shd={eval_summary['shield_intervention_rate_pct']['mean']:.1f}% "
                    f"Ret={eval_summary['mean_av_return']['mean']:.2f} Score={eval_score:.2f}"
                )
                if use_progress:
                    bar.write(eval_msg)
                else:
                    print(eval_msg)

            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(log_row, ensure_ascii=False) + "\n")

        trainer.save_checkpoint(latest_ckpt)
        if not best_ckpt.exists():
            trainer.save_checkpoint(best_ckpt, extra={"eval_score": best_eval_score})
    finally:
        bar.close()
        env.close()
        if writer is not None:
            writer.close()

    return latest_ckpt


def main(argv: Sequence[str] | None = None) -> None:
    train(argv)


if __name__ == "__main__":
    main()
