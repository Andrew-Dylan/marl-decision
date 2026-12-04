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
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marl_decision.algos import AlgoConfig, MAPPOTrainer
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.vec_env import SubprocAVCyclistVecEnv
from marl_decision.utils.config import load_config
from marl_decision.utils.progress import ProgressBar
from scripts.run_baseline import evaluate_baseline


#: Stage 3 exit gate constants (frozen in Block 1b).
#: Total MaxDRAC (median + cap share) and Total Coll / HDV-HDV are secondary diagnostics.
CYC_DRAC_GATE_MPS2: float = 8.0
AV_MOTOR_PER_100_GATE: float = 1.0
AV_PASS_GATE_PCT: float = 90.0
AV_TIMEOUT_GATE_PCT: float = 32.0
IN_JUNC_STOP_GATE_S: float = 5.0
CYC_TTC3_GATE_PCT: float = 7.0


def _extract_gate_metrics(eval_summary: Mapping[str, Any]) -> dict[str, float]:
    """Extract normalized gate metrics from an ``aggregate_metrics()`` summary dict."""
    av_pass = float(eval_summary.get("av_passing_rate_pct", {}).get("mean") or 0.0)
    cyc_coll = float(eval_summary.get("cyclist_collision_rate_pct", {}).get("mean") or 0.0)
    gridlock = float(eval_summary.get("gridlock_rate_pct", {}).get("mean") or 0.0)
    timeout = float(eval_summary.get("av_timeout_rate_pct", {}).get("mean") or 0.0)
    in_junc_stop = float(eval_summary.get("av_in_junction_stop_time_s", {}).get("mean") or 0.0)
    cyc_ttc3 = float(eval_summary.get("av_cyclist_ttc_risk_rate_pct", {}).get("mean") or 0.0)
    cyc_drac_dict = eval_summary.get("av_cyclist_max_drac_mps2", {})
    cyc_drac_mean = float(cyc_drac_dict.get("mean") or 0.0)
    raw_cyc_p95 = cyc_drac_dict.get("p95")
    missing_cyc_drac_p95 = raw_cyc_p95 is None
    cyc_drac_p95 = float(raw_cyc_p95) if raw_cyc_p95 is not None else cyc_drac_mean

    pair_totals = eval_summary.get("collision_pair_totals")
    n_eps = int(
        eval_summary.get("av_passing_rate_pct", {}).get("count")
        or eval_summary.get("collision_rate_pct", {}).get("count")
        or 100
    )
    if isinstance(pair_totals, Mapping) and any(k in pair_totals for k in ("av_av", "av_hdv")):
        missing_pair_totals = False
        av_motor_count = int(pair_totals.get("av_av", 0)) + int(pair_totals.get("av_hdv", 0))
        av_motor_per_100 = 100.0 * float(av_motor_count) / float(max(1, n_eps))
    else:
        missing_pair_totals = True
        av_inv_rate = eval_summary.get("av_involved_collision_rate_pct", {}).get("mean")
        if av_inv_rate is not None:
            av_motor_per_100 = float(av_inv_rate)
            av_motor_count = int(round(av_motor_per_100 * float(n_eps) / 100.0))
        else:
            av_motor_count = 0
            av_motor_per_100 = 0.0

    return {
        "av_pass": av_pass,
        "cyc_coll": cyc_coll,
        "av_motor_count": float(av_motor_count),
        "av_motor_per_100": av_motor_per_100,
        "missing_pair_totals": 1.0 if missing_pair_totals else 0.0,
        "missing_cyc_drac_p95": 1.0 if missing_cyc_drac_p95 else 0.0,
        "n_eps": float(n_eps),
        "gridlock": gridlock,
        "timeout": timeout,
        "in_junc_stop": in_junc_stop,
        "cyc_ttc3": cyc_ttc3,
        "cyc_drac_mean": cyc_drac_mean,
        "cyc_drac_p95": cyc_drac_p95,
    }


def check_eval_hard_constraints(eval_summary: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Check Stage 3 hard exit constraints.

    Hard gates:
    - CycC == 0%
    - AV motor (av_av + av_hdv) <= 1 / 100 episodes (ignores HDV-HDV background crashes;
      never silently passes when collision_pair_totals is missing)
    - Gridlock == 0%
    - AVPass >= 90%
    - Timeout <= 32%
    - InJStop <= 5.0 s
    - CycTTC<3s <= 7.0%
    - CycDRAC mean < 8.0 AND CycDRAC p95 < 8.0 (never silently falls back to mean)
    """
    m = _extract_gate_metrics(eval_summary)
    reasons: list[str] = []
    if m["cyc_coll"] > 1e-9:
        reasons.append(f"CycC={m['cyc_coll']:.1f}%>0%")
    if m["missing_pair_totals"] > 0.5:
        reasons.append("missing collision_pair_totals")
    elif m["av_motor_per_100"] > AV_MOTOR_PER_100_GATE + 1e-9:
        reasons.append(f"AVMotor={int(m['av_motor_count'])}/{int(m['n_eps'])}>1/100")
    if m["gridlock"] > 1e-9:
        reasons.append(f"Gridlock={m['gridlock']:.1f}%>0%")
    if m["av_pass"] < AV_PASS_GATE_PCT - 1e-9:
        reasons.append(f"AVPass={m['av_pass']:.1f}%<{AV_PASS_GATE_PCT:g}%")
    if m["timeout"] > AV_TIMEOUT_GATE_PCT + 1e-9:
        reasons.append(f"TO={m['timeout']:.1f}%>{AV_TIMEOUT_GATE_PCT:g}%")
    if m["in_junc_stop"] > IN_JUNC_STOP_GATE_S + 1e-9:
        reasons.append(f"InJStop={m['in_junc_stop']:.2f}s>{IN_JUNC_STOP_GATE_S:g}s")
    if m["cyc_ttc3"] > CYC_TTC3_GATE_PCT + 1e-9:
        reasons.append(f"CycTTC3={m['cyc_ttc3']:.2f}%>{CYC_TTC3_GATE_PCT:g}%")
    if m["cyc_drac_mean"] >= CYC_DRAC_GATE_MPS2:
        reasons.append(f"CycDRAC={m['cyc_drac_mean']:.2f}>={CYC_DRAC_GATE_MPS2:g}")
    if m["missing_cyc_drac_p95"] > 0.5:
        reasons.append("missing CycDRACp95")
    elif m["cyc_drac_p95"] >= CYC_DRAC_GATE_MPS2:
        reasons.append(f"CycDRACp95={m['cyc_drac_p95']:.2f}>={CYC_DRAC_GATE_MPS2:g}")
    return (len(reasons) == 0), reasons


def compute_eval_selection_score(eval_summary: Mapping[str, Any]) -> float:
    """Two-tier hard-constraint selection score (feasible checkpoints always dominate infeasible ones)."""
    ret = float(eval_summary.get("mean_av_return", {}).get("mean") or 0.0)
    m = _extract_gate_metrics(eval_summary)

    feasible, _ = check_eval_hard_constraints(eval_summary)
    pass_shortfall = max(0.0, AV_PASS_GATE_PCT - m["av_pass"])
    to_excess = max(0.0, m["timeout"] - AV_TIMEOUT_GATE_PCT)
    inj_excess = max(0.0, m["in_junc_stop"] - IN_JUNC_STOP_GATE_S)
    cycttc_excess = max(0.0, m["cyc_ttc3"] - CYC_TTC3_GATE_PCT)
    av_motor_excess = max(0.0, m["av_motor_per_100"] - AV_MOTOR_PER_100_GATE)
    cyc_drac_excess = max(0.0, m["cyc_drac_mean"] - CYC_DRAC_GATE_MPS2) + max(
        0.0, m["cyc_drac_p95"] - CYC_DRAC_GATE_MPS2
    )
    composite = (
        ret
        + 0.25 * m["av_pass"]
        - 2.50 * m["cyc_coll"]
        - 2.00 * av_motor_excess
        - 2.00 * m["gridlock"]
        - 0.30 * m["timeout"]
        - 0.50 * pass_shortfall
        - 0.50 * to_excess
        - 0.80 * inj_excess
        - 0.80 * cycttc_excess
        - 2.00 * cyc_drac_excess
    )
    return (1000.0 + composite) if feasible else composite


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
    parser.add_argument(
        "--split",
        type=str,
        choices=("screening", "confirm"),
        default=None,
        help="Optional anti-leakage protocol split guard ('screening' enforces seed 1000..1002; 'confirm' enforces seed 0..2).",
    )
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
    parser.add_argument(
        "--freeze-actor-updates",
        type=int,
        default=None,
        help="Freeze actor policy weights for the first N PPO updates (critic/belief warm-up).",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Number of parallel SUMO worker processes for rollout collection (>1 uses SubprocAVCyclistVecEnv).",
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=None,
        help="Number of parallel worker processes for periodic evaluation (defaults to --num-envs).",
    )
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
    if args.split is not None:
        from marl_decision.protocol import validate_train_split

        validate_train_split(args.split, seed=args.seed, env_config_path=args.env_config)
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
    if args.freeze_actor_updates is not None:
        algo_raw["freeze_actor_updates"] = int(args.freeze_actor_updates)
    if args.device is not None:
        algo_raw["device"] = str(args.device)

    algo_cfg = AlgoConfig.from_dict(algo_raw)
    num_envs = max(1, int(args.num_envs))
    eval_workers = (
        max(1, int(args.eval_workers)) if args.eval_workers is not None else num_envs
    )
    scenario_name = str(env_cfg.get("scenario", {}).get("name", "utbm"))
    default_run_dir = Path("outputs/runs") / f"{algo_cfg.algo}_{scenario_name}_s{args.seed}"
    run_dir = Path(args.run_dir) if args.run_dir is not None else default_run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg = {
        "env_config_path": str(args.env_config),
        "algo_config_path": str(args.algo_config),
        "seed": int(args.seed),
        "backend": str(args.backend),
        "num_envs": num_envs,
        "eval_workers": eval_workers,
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

    env: AVCyclistParallelEnv | SubprocAVCyclistVecEnv
    if num_envs > 1:
        env = SubprocAVCyclistVecEnv(
            env_cfg,
            num_envs=num_envs,
            backend=args.backend,
            use_belief=algo_cfg.use_belief,
            belief_dim=algo_cfg.belief_dim,
            cost_ttc_weight=algo_cfg.cost_ttc_weight,
            cost_ttc_threshold=algo_cfg.cost_ttc_threshold,
        )
        trainer = MAPPOTrainer(
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            num_actions=env.num_actions,
            agent_ids=env.possible_agents,
            algo_cfg=algo_cfg,
            ego_dim=env.ego_dim,
            max_cyclists=env.max_cyclists,
            max_vehicles=env.max_vehicles,
            seed=int(args.seed),
        )
    else:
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

    last_log_row: dict[str, Any] | None = None
    try:
        t_start = time.perf_counter()
        while trainer.total_env_steps < algo_cfg.total_timesteps:
            t_roll = time.perf_counter()
            buf = trainer.collect_rollout(env)
            roll_s = time.perf_counter() - t_roll

            t_upd = time.perf_counter()
            stats = trainer.update(buf)
            upd_s = time.perf_counter() - t_upd

            fps = float(max(buf.ptr, 1)) / max(roll_s, 1e-6)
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
                raw_dist = log_row.get("raw_act_dist")
                if isinstance(raw_dist, list):
                    for a_idx, a_frac in enumerate(raw_dist):
                        writer.add_scalar(
                            f"train/raw_act_{a_idx}", float(a_frac), trainer.total_env_steps
                        )

            if (
                trainer.update_count % max(1, algo_cfg.save_interval_updates) == 0
                or trainer.total_env_steps >= algo_cfg.total_timesteps
            ):
                trainer.save_checkpoint(latest_ckpt, extra={"metrics": log_row})

            extra_msg = f" raw_acc={100.0 * stats.get('raw_act_accel_frac', 0.0):.1f}%"
            if algo_cfg.use_belief:
                extra_msg += f" bel={stats['belief_loss']:.3f}"
            if algo_cfg.use_shield:
                extra_msg += f" shd={100.0 * stats['shield_intervention_rate']:.1f}%"
            if algo_cfg.use_lagrangian:
                extra_msg += (
                    f" ep_cost={stats['mean_episode_cost']:.4f}"
                    f" lam={stats['lagrangian_lambda']:.2f}"
                )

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
                and trainer.total_env_steps >= int(algo_cfg.eval_min_steps)
                and (
                    trainer.update_count % max(1, algo_cfg.eval_interval_updates) == 0
                    or trainer.total_env_steps >= algo_cfg.total_timesteps
                )
            ):
                trainer.save_checkpoint(latest_ckpt, extra={"metrics": log_row})
                # Close single-process training env before single-process libsumo eval
                # (avoid process-level libsumo singleton collision; subprocess workers stay isolated).
                close_for_eval = num_envs == 1 and eval_workers <= 1
                if close_for_eval:
                    env.close()
                    trainer.reset_rollout_cursor()
                eval_seed = (
                    int(algo_cfg.eval_seed)
                    if algo_cfg.eval_seed is not None
                    else int(args.seed) + 10000
                )
                _, eval_summary = evaluate_baseline(
                    env_config=env_cfg,
                    policy_name="checkpoint",
                    episodes=algo_cfg.eval_episodes,
                    seed=eval_seed,
                    backend=args.backend,
                    drain_cyclists=True,
                    checkpoint_path=latest_ckpt,
                    verbose=False,
                    num_workers=eval_workers,
                )
                log_row["eval"] = eval_summary
                feasible, infeasible_reasons = check_eval_hard_constraints(eval_summary)
                eval_score = compute_eval_selection_score(eval_summary)
                log_row["eval_score"] = round(eval_score, 4)
                log_row["eval_feasible"] = feasible
                log_row["eval_infeasible_reasons"] = infeasible_reasons
                if eval_score >= best_eval_score:
                    best_eval_score = eval_score
                    trainer.save_checkpoint(
                        best_ckpt,
                        extra={
                            "eval": eval_summary,
                            "eval_score": eval_score,
                            "eval_feasible": feasible,
                            "eval_infeasible_reasons": infeasible_reasons,
                            "eval_seed": eval_seed,
                        },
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
                        "eval/max_drac_p95_mps2",
                        float(eval_summary["max_drac_mps2"].get("p95") or 0.0),
                        trainer.total_env_steps,
                    )
                    writer.add_scalar(
                        "eval/av_cyclist_max_drac_mps2",
                        float(eval_summary.get("av_cyclist_max_drac_mps2", {}).get("mean") or 0.0),
                        trainer.total_env_steps,
                    )
                    writer.add_scalar(
                        "eval/shield_intervention_rate_pct",
                        float(eval_summary["shield_intervention_rate_pct"]["mean"] or 0.0),
                        trainer.total_env_steps,
                    )
                if close_for_eval and trainer.total_env_steps < algo_cfg.total_timesteps:
                    env = AVCyclistParallelEnv(
                        env_cfg,
                        backend=args.backend,
                        control_mode="rl",
                        gui=False,
                    )
                feas_tag = (
                    "FEASIBLE"
                    if feasible
                    else f"INFEASIBLE({','.join(infeasible_reasons)}; fallback)"
                )
                pair_tot = eval_summary.get("collision_pair_totals", {})
                pair_str = ",".join(f"{k}:{v}" for k, v in pair_tot.items() if v > 0) or "none"
                eval_msg = (
                    f"[eval @ {trainer.total_env_steps}/{algo_cfg.total_timesteps} | {algo_cfg.eval_episodes}ep s={eval_seed}] "
                    f"AVPass={eval_summary['av_passing_rate_pct']['mean']:.1f}% "
                    f"TO={eval_summary['av_timeout_rate_pct']['mean']:.1f}% "
                    f"Coll={eval_summary['collision_rate_pct']['mean']:.1f}% "
                    f"CycC={eval_summary['cyclist_collision_rate_pct']['mean']:.1f}% "
                    f"CycDRAC(m/p95)={float(eval_summary.get('av_cyclist_max_drac_mps2', {}).get('mean') or 0.0):.2f}/"
                    f"{float(eval_summary.get('av_cyclist_max_drac_mps2', {}).get('p95') or 0.0):.2f} "
                    f"CycTTC3={float(eval_summary.get('av_cyclist_ttc_risk_rate_pct', {}).get('mean') or 0.0):.2f}% "
                    f"InJ={float(eval_summary.get('av_in_junction_stop_time_s', {}).get('mean') or 0.0):.2f}s "
                    f"DRAC(med/cap)={float(eval_summary['max_drac_mps2'].get('p50') or 0.0):.2f}/"
                    f"{float(eval_summary['max_drac_mps2'].get('cap_share_pct') or 0.0):.0f}% "
                    f"Shd={eval_summary['shield_intervention_rate_pct']['mean']:.1f}% "
                    f"Pairs={pair_str} Ret={eval_summary['mean_av_return']['mean']:.2f} "
                    f"Score={eval_score:.2f} [{feas_tag}]"
                )
                if use_progress:
                    bar.write(eval_msg)
                else:
                    print(eval_msg)

            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(log_row, ensure_ascii=False) + "\n")
            last_log_row = log_row

        trainer.save_checkpoint(
            latest_ckpt,
            extra={"metrics": last_log_row} if last_log_row is not None else None,
        )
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
