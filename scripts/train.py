"""Phase 2 entrypoint: train IPPO / MAPPO (MLP, GRU, EntityAttn-GRU) policies on AVCyclistParallelEnv."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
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
from marl_decision.protocol import (
    AV_MOTOR_PER_100_GATE,
    AV_PASS_GATE_PCT,
    AV_TIMEOUT_GATE_PCT,
    CYC_DRAC_GATE_MPS2,
    CYC_TTC_RISK_GATE_PCT,
    FORMAL_NUM_ENVS,
    FORMAL_ROLLOUT_STEPS,
    FORMAL_TOTAL_TIMESTEPS,
    FORMAL_VALIDATION_EPISODES,
    FORMAL_VALIDATION_SEED,
    IN_JUNC_STOP_GATE_S,
    GateStatus,
    Stage3GateReport,
    check_stage3_gates,
    compute_composite_selection_score,
)
from marl_decision.provenance import (
    MANIFEST_FILENAME,
    build_experiment_manifest,
    compute_config_hash,
    compute_file_sha256,
    compute_resume_config_hash,
    extract_algo_signature,
    get_git_provenance,
    resolve_train_experiment_configs,
    validate_run_dir_reuse,
)
from marl_decision.utils.progress import ProgressBar
from scripts.run_baseline import evaluate_baseline


def _safe_eval_stat(
    eval_summary: Mapping[str, Any],
    key: str,
    field: str = "mean",
) -> float | None:
    """Safely extract a finite scalar from ``eval_summary[key][field]`` without KeyError."""
    if not isinstance(eval_summary, Mapping):
        return None
    sub = eval_summary.get(key)
    if not isinstance(sub, Mapping):
        return None
    raw = sub.get(field)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _fmt_eval_stat(
    eval_summary: Mapping[str, Any],
    key: str,
    field: str = "mean",
    fmt: str = ".2f",
    suffix: str = "",
) -> str:
    val = _safe_eval_stat(eval_summary, key, field)
    return f"{val:{fmt}}{suffix}" if val is not None else "INVALID"


def check_eval_hard_constraints(
    eval_summary: Mapping[str, Any],
    *,
    expected_episodes: int | None = None,
) -> tuple[bool, list[str]]:
    """Check Stage 3 hard exit constraints via the unified ``protocol.check_stage3_gates``."""
    rep = check_stage3_gates(eval_summary, expected_episodes=expected_episodes)
    return rep.passed, list(rep.failed_reasons)


def compute_eval_selection_key(
    eval_summary: Mapping[str, Any],
    *,
    expected_episodes: int | None = None,
) -> tuple[tuple[int, float] | None, Stage3GateReport]:
    """Return lexicographic ``(int(feasible), composite_score)`` key or ``None`` for ``INVALID_DATA``."""
    return compute_composite_selection_score(eval_summary, expected_episodes=expected_episodes)


def compute_eval_selection_score(
    eval_summary: Mapping[str, Any],
    *,
    expected_episodes: int | None = None,
) -> float:
    """Scalar compatibility wrapper around ``compute_eval_selection_key``.

    Returns ``-inf`` for ``INVALID_DATA`` so corrupt evaluations can never beat valid models.
    For strict model selection, prefer lexicographic comparison via ``compute_eval_selection_key``.
    """
    key, _ = compute_eval_selection_key(eval_summary, expected_episodes=expected_episodes)
    if key is None:
        return -float("inf")
    feasible_int, composite = key
    return (1000.0 + composite) if feasible_int else composite


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train IPPO / MAPPO policies on AVCyclistParallelEnv."
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default="configs/env/south_9a.yaml",
        help="Path to environment YAML configuration.",
    )
    parser.add_argument(
        "--algo-config",
        type=str,
        default="configs/algo/mappo_south_av_cyc.yaml",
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
        "--overwrite-run-dir",
        action="store_true",
        help="Allow starting a fresh run in an existing non-empty --run-dir by removing stale weights/logs/evals first.",
    )
    parser.add_argument(
        "--allow-stale-reuse",
        action="store_true",
        help="Override run_manifest provenance check when resuming from a legacy or mismatched directory.",
    )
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

    env_cfg, algo_cfg, config_hash = resolve_train_experiment_configs(
        args.env_config,
        args.algo_config,
        total_timesteps=args.total_timesteps,
        rollout_steps=args.rollout_steps,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        freeze_actor_updates=args.freeze_actor_updates,
        device=args.device,
    )
    num_envs = max(1, int(args.num_envs))
    eval_workers = (
        max(1, int(args.eval_workers)) if args.eval_workers is not None else num_envs
    )
    steps_per_env = max(1, (int(algo_cfg.rollout_steps) + num_envs - 1) // num_envs)
    effective_rollout_steps = steps_per_env * num_envs
    if args.split == "confirm":
        if int(algo_cfg.rollout_steps) % num_envs != 0:
            raise ValueError(
                f"Protocol violation (--split confirm): rollout_steps={algo_cfg.rollout_steps} "
                f"must be evenly divisible by --num-envs={num_envs} to keep effective rollout budget exact."
            )
        if int(num_envs) != FORMAL_NUM_ENVS:
            raise ValueError(
                f"Protocol violation (--split confirm): formal confirmation requires "
                f"--num-envs {FORMAL_NUM_ENVS} (got {num_envs}) so rollout batch structure matches across arms."
            )
        if int(algo_cfg.total_timesteps) != FORMAL_TOTAL_TIMESTEPS:
            raise ValueError(
                f"Protocol violation (--split confirm): formal confirmation requires "
                f"total_timesteps={FORMAL_TOTAL_TIMESTEPS} (got {algo_cfg.total_timesteps})."
            )
        if int(algo_cfg.rollout_steps) != FORMAL_ROLLOUT_STEPS:
            raise ValueError(
                f"Protocol violation (--split confirm): formal confirmation requires "
                f"rollout_steps={FORMAL_ROLLOUT_STEPS} (got {algo_cfg.rollout_steps})."
            )
        if int(algo_cfg.eval_episodes) != FORMAL_VALIDATION_EPISODES:
            raise ValueError(
                f"Protocol violation (--split confirm): formal confirmation requires "
                f"eval_episodes={FORMAL_VALIDATION_EPISODES} (got {algo_cfg.eval_episodes})."
            )
        if algo_cfg.eval_seed is None or int(algo_cfg.eval_seed) != FORMAL_VALIDATION_SEED:
            raise ValueError(
                f"Protocol violation (--split confirm): formal confirmation requires "
                f"fixed eval_seed={FORMAL_VALIDATION_SEED} (got {algo_cfg.eval_seed})."
            )
    scenario_name = str(env_cfg.get("scenario", {}).get("name", "utbm"))
    default_run_dir = Path("outputs/runs") / f"{algo_cfg.algo}_{scenario_name}_s{args.seed}"
    run_dir = Path(args.run_dir) if args.run_dir is not None else default_run_dir
    git_prov = get_git_provenance(REPO_ROOT)
    resume_config_hash = compute_resume_config_hash(env_cfg, algo_cfg)
    algo_signature = extract_algo_signature(algo_cfg)
    env_config_hash = compute_config_hash(env_cfg)

    prior_output_markers = (
        [
            run_dir / "best_model.pt",
            run_dir / "latest.pt",
            run_dir / "metrics.jsonl",
            run_dir / "resolved_config.json",
            *sorted(run_dir.glob("eval_*.json")),
        ]
        if run_dir.exists()
        else []
    )
    existing_outputs = [p for p in prior_output_markers if p.exists()]
    manifest_path = run_dir / MANIFEST_FILENAME

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: '{resume_path}'")
        source_dir = resume_path.resolve().parent
        target_dir = run_dir.resolve()
        if not args.allow_stale_reuse and source_dir != target_dir:
            raise RuntimeError(
                f"Refusing cross-directory --resume from '{resume_path}' into different "
                f"run_dir '{run_dir}'. Use --resume strictly to continue the same experiment "
                "directory, or use --init-weights to initialize a new experiment from existing weights."
            )
        ok_src, src_reason = validate_run_dir_reuse(
            source_dir,
            expected_git_commit=git_prov["git_commit"],
            expected_config_hash=config_hash,
            expected_training_seed=int(args.seed),
            expected_resume_config_hash=resume_config_hash,
            allow_horizon_extension=True,
            allow_stale_reuse=bool(args.allow_stale_reuse),
        )
        if not ok_src:
            raise RuntimeError(
                f"Refusing to resume in incompatible run_dir '{source_dir}': {src_reason}"
            )
        if not args.allow_stale_reuse:
            try:
                resume_ckpt_raw = torch.load(str(resume_path), map_location="cpu", weights_only=False)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to read resume checkpoint '{resume_path}' before starting: {exc}"
                ) from exc
            if not isinstance(resume_ckpt_raw, Mapping):
                raise RuntimeError(f"Invalid resume checkpoint format in '{resume_path}'.")
            if isinstance(resume_ckpt_raw.get("algo_config"), Mapping):
                ckpt_sig = extract_algo_signature(resume_ckpt_raw["algo_config"])
                if ckpt_sig != algo_signature:
                    raise RuntimeError(
                        f"Refusing to resume '{resume_path}': checkpoint algo_signature {ckpt_sig} "
                        f"!= current algo_signature {algo_signature}. Use --init-weights for cross-config transfer."
                    )
            ckpt_extra = resume_ckpt_raw.get("extra")
            if isinstance(ckpt_extra, Mapping):
                ckpt_git = ckpt_extra.get("git_commit")
                if ckpt_git and str(ckpt_git) != str(git_prov["git_commit"]):
                    raise RuntimeError(
                        f"Refusing to resume '{resume_path}': checkpoint git_commit '{ckpt_git}' "
                        f"!= current '{git_prov['git_commit']}'."
                    )
        if source_dir != target_dir:
            ok_reuse, reuse_reason = validate_run_dir_reuse(
                run_dir,
                expected_git_commit=git_prov["git_commit"],
                expected_config_hash=config_hash,
                expected_training_seed=int(args.seed),
                expected_resume_config_hash=resume_config_hash,
                allow_horizon_extension=True,
                allow_stale_reuse=bool(args.allow_stale_reuse),
            )
            if not ok_reuse:
                raise RuntimeError(
                    f"Refusing to resume in incompatible run_dir '{run_dir}': {reuse_reason}"
                )
    else:
        if args.overwrite_run_dir:
            for stale_p in [*existing_outputs, manifest_path]:
                if stale_p.exists():
                    stale_p.unlink()
        elif existing_outputs:
            found_names = ", ".join(p.name for p in existing_outputs)
            raise RuntimeError(
                f"Refusing to start a fresh training run in existing run_dir '{run_dir}' "
                f"containing prior artifacts ({found_names}). Use a new --run-dir, pass "
                "--resume <ckpt> to continue, or pass --overwrite-run-dir to clear prior artifacts."
            )
        elif manifest_path.exists():
            ok_man, man_reason = validate_run_dir_reuse(
                run_dir,
                expected_git_commit=git_prov["git_commit"],
                expected_config_hash=config_hash,
                expected_training_seed=int(args.seed),
                allow_stale_reuse=bool(args.allow_stale_reuse),
            )
            if not ok_man:
                raise RuntimeError(
                    f"Refusing to start in run_dir '{run_dir}' with incompatible '{MANIFEST_FILENAME}': "
                    f"{man_reason}"
                )

    run_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg = {
        "env_config_path": str(args.env_config),
        "algo_config_path": str(args.algo_config),
        "seed": int(args.seed),
        "backend": str(args.backend),
        "num_envs": num_envs,
        "steps_per_env": steps_per_env,
        "effective_rollout_steps": effective_rollout_steps,
        "eval_workers": eval_workers,
        "resume": args.resume,
        "init_weights": args.init_weights,
        "resumed_from": args.resume,
        "resume_note": (
            "Resumed weights, optimizer, lagrangian, shield calibration history and RNG states; "
            "environment episodes restart cleanly (not bit-identical to uninterrupted run)."
            if args.resume
            else None
        ),
        "git_commit": git_prov["git_commit"],
        "git_branch": git_prov["git_branch"],
        "git_dirty": git_prov["git_dirty"],
        "config_hash": config_hash,
        "resume_config_hash": resume_config_hash,
        "env_config_hash": env_config_hash,
        "algo_signature": algo_signature,
        "env": env_cfg,
        "algo": algo_cfg.to_dict(),
    }
    (run_dir / "resolved_config.json").write_text(
        json.dumps(resolved_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    eval_seed_default = (
        int(algo_cfg.eval_seed) if algo_cfg.eval_seed is not None else int(args.seed) + 10000
    )
    run_manifest = build_experiment_manifest(
        config_obj={"env": env_cfg, "algo": algo_cfg.to_dict()},
        training_seed=int(args.seed),
        evaluation_seed=eval_seed_default,
        num_episodes=int(algo_cfg.eval_episodes),
        checkpoint_path=(run_dir / "best_model.pt") if (args.resume and (run_dir / "best_model.pt").is_file()) else None,
        repo_root=REPO_ROOT,
        extra={
            "scenario": scenario_name,
            "env_config_path": str(args.env_config),
            "algo_config_path": str(args.algo_config),
            "env_config_hash": env_config_hash,
            "resume_config_hash": resume_config_hash,
            "algo_signature": algo_signature,
            "resumed_from": args.resume,
        },
    )
    (run_dir / MANIFEST_FILENAME).write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n",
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
            obs_layout=env.obs_layout,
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
            obs_layout=env.obs_builder.obs_layout,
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
    best_selection_key: tuple[int, float] | None = None
    eval_attempts = 0
    invalid_eval_attempts = 0

    if args.resume:
        trainer.load_checkpoint(args.resume)
        if best_ckpt.exists():
            best_raw = torch.load(str(best_ckpt), map_location="cpu", weights_only=False)
            extra_best = best_raw.get("extra", {})
            if isinstance(extra_best, Mapping) and (
                extra_best.get("eval_gate_status") != GateStatus.INVALID_DATA.value
            ):
                saved_key = extra_best.get("eval_selection_key")
                raw_score = extra_best.get("eval_score")
                finite_raw_score: float | None = None
                if raw_score is not None and not isinstance(raw_score, bool):
                    try:
                        sc_f = float(raw_score)
                        if math.isfinite(sc_f):
                            finite_raw_score = sc_f
                    except (TypeError, ValueError):
                        finite_raw_score = None

                if (
                    isinstance(saved_key, (list, tuple))
                    and len(saved_key) == 2
                    and saved_key[0] is not None
                    and saved_key[1] is not None
                    and math.isfinite(float(saved_key[1]))
                ):
                    key_from_saved = (int(saved_key[0]), float(saved_key[1]))
                    derived_score = (
                        (1000.0 + key_from_saved[1]) if key_from_saved[0] else key_from_saved[1]
                    )
                    if finite_raw_score is not None and abs(finite_raw_score - derived_score) > 1e-3:
                        feas_prev = bool(key_from_saved[0])
                        comp_prev = (
                            finite_raw_score - 1000.0 if feas_prev else finite_raw_score
                        )
                        best_selection_key = (1 if feas_prev else 0, comp_prev)
                        best_eval_score = finite_raw_score
                    else:
                        best_selection_key = key_from_saved
                        best_eval_score = derived_score
                elif "eval" in extra_best and isinstance(extra_best["eval"], Mapping):
                    recomputed_key, _ = compute_eval_selection_key(extra_best["eval"])
                    if recomputed_key is not None:
                        best_selection_key = recomputed_key
                        best_eval_score = (
                            (1000.0 + recomputed_key[1])
                            if recomputed_key[0]
                            else recomputed_key[1]
                        )
                elif finite_raw_score is not None:
                    best_eval_score = finite_raw_score
                    feas_prev = bool(extra_best.get("eval_feasible", False))
                    comp_prev = best_eval_score - 1000.0 if feas_prev else best_eval_score
                    best_selection_key = (1 if feas_prev else 0, comp_prev)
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
                    if (
                        isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and k != "update"
                        and math.isfinite(float(v))
                    ):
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
                ep_c_val = stats.get("mean_episode_cost")
                ep_c_str = (
                    f"{float(ep_c_val):.4f}"
                    if (ep_c_val is not None and math.isfinite(float(ep_c_val)))
                    else "n/a"
                )
                extra_msg += (
                    f" ep_cost={ep_c_str}"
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

            should_periodic_eval = (
                trainer.total_env_steps >= int(algo_cfg.eval_min_steps)
                and (
                    trainer.update_count % max(1, algo_cfg.eval_interval_updates) == 0
                    or trainer.total_env_steps >= algo_cfg.total_timesteps
                )
            )
            should_final_eval = (
                trainer.total_env_steps >= algo_cfg.total_timesteps
                and eval_attempts == 0
                and not best_ckpt.exists()
            )
            if algo_cfg.eval_episodes > 0 and (should_periodic_eval or should_final_eval):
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
                eval_attempts += 1
                selection_key, gate_report = compute_eval_selection_key(
                    eval_summary,
                    expected_episodes=algo_cfg.eval_episodes,
                )
                if gate_report.status is GateStatus.INVALID_DATA or selection_key is None:
                    invalid_eval_attempts += 1
                feasible = gate_report.passed
                infeasible_reasons = list(gate_report.failed_reasons)
                eval_score = (
                    (1000.0 + selection_key[1])
                    if (selection_key is not None and selection_key[0])
                    else (selection_key[1] if selection_key is not None else -float("inf"))
                )
                log_row["eval_gate_status"] = gate_report.status.value
                log_row["eval_selection_key"] = (
                    list(selection_key) if selection_key is not None else None
                )
                log_row["eval_score"] = (
                    round(eval_score, 4) if selection_key is not None else None
                )
                log_row["eval_feasible"] = feasible
                log_row["eval_infeasible_reasons"] = infeasible_reasons
                if (
                    gate_report.status in (GateStatus.VALID_PASS, GateStatus.VALID_FAIL)
                    and selection_key is not None
                    and (best_selection_key is None or selection_key >= best_selection_key)
                ):
                    best_selection_key = selection_key
                    best_eval_score = eval_score
                    trainer.save_checkpoint(
                        best_ckpt,
                        extra={
                            "eval": eval_summary,
                            "eval_gate_status": gate_report.status.value,
                            "eval_selection_key": list(selection_key),
                            "eval_score": eval_score,
                            "eval_feasible": feasible,
                            "eval_infeasible_reasons": infeasible_reasons,
                            "eval_seed": eval_seed,
                            "config_hash": config_hash,
                            "git_commit": git_prov["git_commit"],
                        },
                    )
                    run_manifest["checkpoint_sha256"] = compute_file_sha256(best_ckpt)
                    (run_dir / MANIFEST_FILENAME).write_text(
                        json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                if writer is not None:
                    tb_pairs = [
                        ("eval/mean_av_return", _safe_eval_stat(eval_summary, "mean_av_return")),
                        ("eval/selection_score", eval_score if math.isfinite(eval_score) else None),
                        ("eval/av_passing_rate", _safe_eval_stat(eval_summary, "av_passing_rate_pct")),
                        ("eval/collision_rate_pct", _safe_eval_stat(eval_summary, "collision_rate_pct")),
                        (
                            "eval/cyclist_collision_rate_pct",
                            _safe_eval_stat(eval_summary, "cyclist_collision_rate_pct"),
                        ),
                        ("eval/max_drac_mps2", _safe_eval_stat(eval_summary, "max_drac_mps2")),
                        (
                            "eval/max_drac_p95_mps2",
                            _safe_eval_stat(eval_summary, "max_drac_mps2", "p95"),
                        ),
                        (
                            "eval/av_cyclist_max_drac_mps2",
                            _safe_eval_stat(eval_summary, "av_cyclist_max_drac_mps2"),
                        ),
                        (
                            "eval/shield_intervention_rate_pct",
                            _safe_eval_stat(eval_summary, "shield_intervention_rate_pct"),
                        ),
                    ]
                    for tag, val_tb in tb_pairs:
                        if val_tb is not None and math.isfinite(val_tb):
                            writer.add_scalar(tag, float(val_tb), trainer.total_env_steps)
                if close_for_eval and trainer.total_env_steps < algo_cfg.total_timesteps:
                    env = AVCyclistParallelEnv(
                        env_cfg,
                        backend=args.backend,
                        control_mode="rl",
                        gui=False,
                    )
                if gate_report.status is GateStatus.INVALID_DATA:
                    feas_tag = f"INVALID_DATA({','.join(infeasible_reasons)}; skipped)"
                elif feasible:
                    feas_tag = "FEASIBLE"
                else:
                    feas_tag = f"INFEASIBLE({','.join(infeasible_reasons)}; fallback)"
                raw_pairs = eval_summary.get("collision_pair_totals") if isinstance(eval_summary, Mapping) else None
                pair_str = (
                    ",".join(
                        f"{k}:{v}"
                        for k, v in raw_pairs.items()
                        if isinstance(v, int) and not isinstance(v, bool) and v > 0
                    )
                    or "none"
                    if isinstance(raw_pairs, Mapping)
                    else "INVALID"
                )
                score_str = f"{eval_score:.2f}" if math.isfinite(eval_score) else "INVALID"
                ttc_thr_label = float(env_cfg.get("reward", {}).get("ttc_threshold", 3.0))
                eval_msg = (
                    f"[eval @ {trainer.total_env_steps}/{algo_cfg.total_timesteps} | {algo_cfg.eval_episodes}ep s={eval_seed}] "
                    f"AVPass={_fmt_eval_stat(eval_summary, 'av_passing_rate_pct', fmt='.1f', suffix='%')} "
                    f"TO={_fmt_eval_stat(eval_summary, 'av_timeout_rate_pct', fmt='.1f', suffix='%')} "
                    f"Coll={_fmt_eval_stat(eval_summary, 'collision_rate_pct', fmt='.1f', suffix='%')} "
                    f"CycC={_fmt_eval_stat(eval_summary, 'cyclist_collision_rate_pct', fmt='.1f', suffix='%')} "
                    f"CycDRAC(m/p95)={_fmt_eval_stat(eval_summary, 'av_cyclist_max_drac_mps2', 'mean', fmt='.2f')}/"
                    f"{_fmt_eval_stat(eval_summary, 'av_cyclist_max_drac_mps2', 'p95', fmt='.2f')} "
                    f"CycTTC<{ttc_thr_label:g}s={_fmt_eval_stat(eval_summary, 'av_cyclist_ttc_risk_rate_pct', fmt='.2f', suffix='%')} "
                    f"InJ={_fmt_eval_stat(eval_summary, 'av_in_junction_stop_time_s', fmt='.2f', suffix='s')} "
                    f"DRAC(med/cap)={_fmt_eval_stat(eval_summary, 'max_drac_mps2', 'p50', fmt='.2f')}/"
                    f"{_fmt_eval_stat(eval_summary, 'max_drac_mps2', 'cap_share_pct', fmt='.0f', suffix='%')} "
                    f"Shd={_fmt_eval_stat(eval_summary, 'shield_intervention_rate_pct', fmt='.1f', suffix='%')} "
                    f"Pairs={pair_str} Ret={_fmt_eval_stat(eval_summary, 'mean_av_return', fmt='.2f')} "
                    f"Score={score_str} [{feas_tag}]"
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
        run_manifest["checkpoint_sha256"] = compute_file_sha256(
            best_ckpt if best_ckpt.exists() else None
        )
        (run_dir / MANIFEST_FILENAME).write_text(
            json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if eval_attempts > 0 and best_selection_key is None and not best_ckpt.exists():
            raise RuntimeError(
                f"All {eval_attempts} periodic evaluation(s) returned INVALID_DATA; "
                "saved latest.pt only and refused to write an invalid best_model.pt."
            )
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
