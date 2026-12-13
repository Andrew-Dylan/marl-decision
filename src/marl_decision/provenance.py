"""Experiment provenance, config hashing, and anti-stale-reuse manifest guards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING, Any

import numpy as np

from marl_decision.protocol import GateStatus, check_stage3_gates
from marl_decision.utils.config import load_config

if TYPE_CHECKING:
    from marl_decision.algos.config import AlgoConfig

METRICS_VERSION: int = 2
MANIFEST_FILENAME: str = "run_manifest.json"


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_git_provenance(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Return current git commit SHA, branch, and dirty flag without raising if git is unavailable."""
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    commit = "unknown"
    branch = "unknown"
    dirty: bool | None = None
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(root),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            or "unknown"
        )
        branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(root),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            or "unknown"
        )
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        dirty = bool(status_out.strip())
    except Exception:
        pass
    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
    }


def compute_config_hash(config_obj: Any) -> str:
    """Compute a stable SHA-256 hex digest for a JSON-serializable config mapping."""
    canonical = json.dumps(
        config_obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def extract_algo_signature(algo_cfg: Mapping[str, Any] | Any) -> dict[str, Any]:
    """Extract canonical method-identity flags used to guard against cross-arm contamination."""
    d = algo_cfg.to_dict() if hasattr(algo_cfg, "to_dict") else dict(algo_cfg)
    return {
        "algo": str(d.get("algo", "")),
        "centralized_critic": bool(d.get("centralized_critic", True)),
        "use_recurrent": bool(d.get("use_recurrent", False)),
        "use_entity_attn": bool(d.get("use_entity_attn", False)),
        "use_belief": bool(d.get("use_belief", False)),
        "use_shield": bool(d.get("use_shield", False)),
        "shield_static_calib": bool(d.get("shield_static_calib", False)),
    }


def compute_resume_config_hash(env_cfg: Mapping[str, Any], algo_cfg: Mapping[str, Any] | Any) -> str:
    """Config hash excluding ``total_timesteps`` so ``--resume`` may safely extend training horizon."""
    d = algo_cfg.to_dict() if hasattr(algo_cfg, "to_dict") else dict(algo_cfg)
    d_no_horizon = {k: v for k, v in d.items() if k != "total_timesteps"}
    return compute_config_hash({"env": env_cfg, "algo": d_no_horizon})


def build_eval_config_obj(
    env_cfg: Mapping[str, Any],
    *,
    policy: str,
    drain_cyclists: bool = True,
    stochastic: bool = False,
    shield_motor_vehicle_gating: bool | None = None,
    use_shield_override: bool | None = None,
) -> dict[str, Any]:
    """Single source of truth for the canonical evaluation protocol config object."""
    return {
        "env": dict(env_cfg),
        "policy": str(policy),
        "drain_cyclists": bool(drain_cyclists),
        "stochastic": bool(stochastic),
        "shield_motor_vehicle_gating": (
            None if shield_motor_vehicle_gating is None else bool(shield_motor_vehicle_gating)
        ),
        "use_shield_override": (
            None if use_shield_override is None else bool(use_shield_override)
        ),
    }


def compute_eval_config_hash(
    env_cfg: Mapping[str, Any],
    *,
    policy: str,
    drain_cyclists: bool = True,
    stochastic: bool = False,
    shield_motor_vehicle_gating: bool | None = None,
    use_shield_override: bool | None = None,
) -> str:
    """Compute canonical SHA-256 digest of the evaluation environment + protocol flags."""
    return compute_config_hash(
        build_eval_config_obj(
            env_cfg,
            policy=policy,
            drain_cyclists=drain_cyclists,
            stochastic=stochastic,
            shield_motor_vehicle_gating=shield_motor_vehicle_gating,
            use_shield_override=use_shield_override,
        )
    )


def compute_file_sha256(path: str | Path | None) -> str | None:
    """Compute SHA-256 hex digest of a file, returning ``None`` if absent."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_experiment_manifest(
    *,
    config_obj: Any,
    training_seed: int | None = None,
    evaluation_seed: int | None = None,
    num_episodes: int | None = None,
    checkpoint_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a structured experiment manifest for version-isolated runs and eval JSONs."""
    git_info = get_git_provenance(repo_root)
    manifest: dict[str, Any] = {
        "git_commit": git_info["git_commit"],
        "git_branch": git_info["git_branch"],
        "git_dirty": git_info["git_dirty"],
        "config_hash": compute_config_hash(config_obj),
        "checkpoint_sha256": compute_file_sha256(checkpoint_path),
        "training_seed": int(training_seed) if training_seed is not None else None,
        "evaluation_seed": int(evaluation_seed) if evaluation_seed is not None else None,
        "num_episodes": int(num_episodes) if num_episodes is not None else None,
        "metrics_version": METRICS_VERSION,
    }
    if extra:
        manifest.update(dict(extra))
    return manifest


def check_manifest_compatibility(
    existing_manifest: Mapping[str, Any] | None,
    *,
    expected_git_commit: str,
    expected_config_hash: str,
    expected_training_seed: int | None = None,
    expected_metrics_version: int = METRICS_VERSION,
) -> tuple[bool, str]:
    """Check whether an existing run directory manifest matches current code & config."""
    if not isinstance(existing_manifest, Mapping):
        return False, "missing or unreadable run_manifest.json (refusing to reuse legacy run)"

    old_commit = str(existing_manifest.get("git_commit") or "")
    if not old_commit or old_commit != str(expected_git_commit):
        return (
            False,
            f"git_commit mismatch: existing='{old_commit or 'missing'}' vs current='{expected_git_commit}'",
        )

    old_hash = str(existing_manifest.get("config_hash") or "")
    if not old_hash or old_hash != str(expected_config_hash):
        return (
            False,
            f"config_hash mismatch: existing='{old_hash[:12] or 'missing'}' vs current='{expected_config_hash[:12]}'",
        )

    old_ver = existing_manifest.get("metrics_version")
    if old_ver != expected_metrics_version:
        return (
            False,
            f"metrics_version mismatch: existing={old_ver!r} vs current={expected_metrics_version}",
        )

    if expected_training_seed is not None:
        old_seed = existing_manifest.get("training_seed")
        if old_seed != int(expected_training_seed):
            return (
                False,
                f"training_seed mismatch: existing={old_seed!r} vs current={int(expected_training_seed)}",
            )

    return True, "ok"


def resolve_train_experiment_configs(
    env_config_path: str | Path,
    algo_config_path: str | Path,
    *,
    total_timesteps: int | None = None,
    rollout_steps: int | None = None,
    eval_interval: int | None = None,
    eval_episodes: int | None = None,
    freeze_actor_updates: int | None = None,
    device: str | None = None,
) -> tuple[dict[str, Any], AlgoConfig, str]:
    """Single source of truth for resolving train CLI config overrides and ``config_hash``."""
    from marl_decision.algos.config import AlgoConfig

    env_cfg = load_config(env_config_path)
    algo_raw = load_config(algo_config_path)
    if total_timesteps is not None:
        algo_raw["total_timesteps"] = int(total_timesteps)
    if rollout_steps is not None:
        algo_raw["rollout_steps"] = int(rollout_steps)
    if eval_interval is not None:
        algo_raw["eval_interval_updates"] = int(eval_interval)
    if eval_episodes is not None:
        algo_raw["eval_episodes"] = int(eval_episodes)
    if freeze_actor_updates is not None:
        algo_raw["freeze_actor_updates"] = int(freeze_actor_updates)
    if device is not None:
        algo_raw["device"] = str(device)

    algo_cfg = AlgoConfig.from_dict(algo_raw)
    cfg_hash = compute_config_hash({"env": env_cfg, "algo": algo_cfg.to_dict()})
    return env_cfg, algo_cfg, cfg_hash


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and (not isinstance(val, bool)) and val >= 0


def validate_eval_payload_integrity(
    payload: Any,
    *,
    expected_episodes: int | None = None,
    expected_eval_seed: int | None = None,
    require_episode_records: bool = True,
) -> tuple[bool, list[str]]:
    """Strictly validate evaluation JSON structure, 8-gate schema, episode records, and pair totals."""
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return False, ["eval payload is not a JSON object"]
    summary = payload.get("summary")
    if not isinstance(summary, Mapping):
        return False, ["eval payload missing valid 'summary' mapping"]

    declared_eps = payload.get("episodes")
    if declared_eps is not None:
        if not _is_nonneg_int(declared_eps) or int(declared_eps) <= 0:
            errors.append(f"invalid top-level episodes={declared_eps!r}")
        elif expected_episodes is not None and int(declared_eps) != int(expected_episodes):
            errors.append(
                f"episodes mismatch: payload={int(declared_eps)} vs expected={int(expected_episodes)}"
            )
    elif expected_episodes is not None:
        errors.append(f"missing top-level 'episodes' (expected {int(expected_episodes)})")

    if expected_eval_seed is not None:
        got_eval_seed = payload.get("seed")
        if not isinstance(got_eval_seed, int) or isinstance(got_eval_seed, bool):
            errors.append(f"missing or invalid top-level eval seed={got_eval_seed!r}")
        elif int(got_eval_seed) != int(expected_eval_seed):
            errors.append(
                f"eval seed mismatch: payload={int(got_eval_seed)} vs expected={int(expected_eval_seed)}"
            )

    eff_eps = (
        int(expected_episodes)
        if expected_episodes is not None
        else (int(declared_eps) if _is_nonneg_int(declared_eps) and int(declared_eps) > 0 else None)
    )
    gate = check_stage3_gates(summary, expected_episodes=eff_eps)
    if gate.status is GateStatus.INVALID_DATA:
        errors.extend(gate.invalid_reasons)
        return False, errors

    n_eps = int(gate.metrics["n_eps"])
    eps = payload.get("episode_records")
    if eps is None or (isinstance(eps, Sequence) and len(eps) == 0):
        if require_episode_records:
            errors.append("missing or empty 'episode_records'")
            return False, errors
        return (len(errors) == 0), errors

    if not isinstance(eps, list):
        errors.append("'episode_records' is not a list")
        return False, errors

    if len(eps) != n_eps:
        errors.append(f"episode_records length ({len(eps)}) != summary episode count ({n_eps})")

    pair_keys = (
        "av_av",
        "av_hdv",
        "av_cyclist",
        "hdv_hdv",
        "hdv_cyclist",
        "cyclist_cyclist",
        "other",
    )
    required_ep_pair_keys = ("av_av", "av_hdv", "av_cyclist")
    summed_pairs: dict[str, int] = {k: 0 for k in pair_keys}
    ep_seeds: set[int] = set()
    ep_indices: list[int] = []
    ep_index_seed_pairs: list[tuple[int, int]] = []
    pass_rates: list[float] = []
    cyc_coll_flags: list[float] = []
    has_all_cyc_flags = True
    av_cyc_dracs: list[float] = []
    returns_ep: list[float] = []

    for idx, rec in enumerate(eps):
        if not isinstance(rec, Mapping):
            errors.append(f"episode_records[{idx}] is not a mapping")
            continue
        ep_no = rec.get("episode")
        ep_no_int: int | None = None
        if _is_nonneg_int(ep_no) and int(ep_no) > 0:
            ep_no_int = int(ep_no)
            ep_indices.append(ep_no_int)
        else:
            errors.append(f"episode_records[{idx}] invalid 'episode'={ep_no!r}")

        ep_seed = rec.get("seed")
        ep_seed_int: int | None = None
        if isinstance(ep_seed, int) and not isinstance(ep_seed, bool):
            ep_seed_int = int(ep_seed)
            ep_seeds.add(ep_seed_int)
        else:
            errors.append(f"episode_records[{idx}] invalid 'seed'={ep_seed!r}")

        if ep_no_int is not None and ep_seed_int is not None:
            ep_index_seed_pairs.append((ep_no_int, ep_seed_int))

        cpc = rec.get("collision_pair_counts")
        if not isinstance(cpc, Mapping) or any(k not in cpc for k in required_ep_pair_keys):
            errors.append(
                f"episode_records[{idx}] missing or incomplete 'collision_pair_counts'"
            )
        else:
            for pk, pv in cpc.items():
                if not _is_nonneg_int(pv):
                    errors.append(
                        f"episode_records[{idx}].collision_pair_counts[{pk!r}]={pv!r} invalid"
                    )
                elif pk in summed_pairs:
                    summed_pairs[pk] += int(pv)

        for req_f in ("av_passing_rate", "mean_av_return", "av_cyclist_max_drac"):
            rv = rec.get(req_f)
            if rv is None or isinstance(rv, bool):
                errors.append(f"episode_records[{idx}] missing '{req_f}'")
            else:
                try:
                    fv = float(rv)
                    if not math.isfinite(fv):
                        errors.append(f"episode_records[{idx}] non-finite '{req_f}'={fv!r}")
                    elif req_f == "av_passing_rate":
                        pass_rates.append(fv)
                    elif req_f == "av_cyclist_max_drac":
                        av_cyc_dracs.append(fv)
                    elif req_f == "mean_av_return":
                        returns_ep.append(fv)
                except (TypeError, ValueError):
                    errors.append(f"episode_records[{idx}] non-numeric '{req_f}'={rv!r}")

        if "cyclist_collision_occurred" in rec and isinstance(rec["cyclist_collision_occurred"], bool):
            cyc_coll_flags.append(100.0 if rec["cyclist_collision_occurred"] else 0.0)
        else:
            has_all_cyc_flags = False

    if len(ep_seeds) != len(eps):
        errors.append(
            f"duplicate episode seeds inside episode_records: {len(ep_seeds)} unique out of {len(eps)}"
        )
    eff_eval_seed = (
        int(expected_eval_seed)
        if expected_eval_seed is not None
        else (
            int(payload["seed"])
            if isinstance(payload.get("seed"), int) and not isinstance(payload.get("seed"), bool)
            else None
        )
    )
    if eff_eval_seed is not None and len(ep_seeds) == len(eps) and len(eps) > 0:
        expected_seed_set = set(range(eff_eval_seed, eff_eval_seed + len(eps)))
        if ep_seeds != expected_seed_set:
            errors.append(
                f"evaluation seed range mismatch: expected {eff_eval_seed}..{eff_eval_seed + len(eps) - 1}, "
                f"got {min(ep_seeds)}..{max(ep_seeds)}"
            )
    if len(ep_indices) == len(eps) and sorted(ep_indices) != list(range(1, len(eps) + 1)):
        errors.append("episode_records 'episode' indices do not form 1..N")
    if eff_eval_seed is not None and len(ep_index_seed_pairs) == len(eps):
        for ep_no_int, ep_seed_int in ep_index_seed_pairs:
            expected_ep_seed = eff_eval_seed + ep_no_int - 1
            if ep_seed_int != expected_ep_seed:
                errors.append(
                    f"episode seed order mismatch at episode={ep_no_int}: "
                    f"expected seed={expected_ep_seed}, got {ep_seed_int}"
                )
                break

    def _summary_scalar(s_key: str, field: str = "mean") -> float | None:
        sub = summary.get(s_key)
        raw = sub.get(field) if isinstance(sub, Mapping) else (sub if field == "mean" else None)
        if raw is None or isinstance(raw, bool):
            return None
        try:
            fv = float(raw)
        except (TypeError, ValueError):
            return None
        return fv if math.isfinite(fv) else None

    def _check_mean_match(
        s_key: str,
        vals: list[float],
        *,
        field: str = "mean",
        tol: float = 1e-2,
        percentile: float | None = None,
    ) -> None:
        if not vals:
            return
        sum_val = _summary_scalar(s_key, field)
        if sum_val is None:
            return
        arr = np.asarray(vals, dtype=np.float64)
        recomp = float(np.percentile(arr, percentile)) if percentile is not None else float(np.mean(arr))
        if abs(recomp - sum_val) > tol:
            errors.append(
                f"{s_key}.{field} mismatch: summary={sum_val:.4f} vs episodes={recomp:.4f}"
            )

    if not errors:
        cpt = summary["collision_pair_totals"]
        for pk in pair_keys:
            if pk in cpt and int(cpt[pk]) != summed_pairs[pk]:
                errors.append(
                    f"collision_pair_totals[{pk!r}] mismatch: summary={int(cpt[pk])} vs "
                    f"sum(episode_records)={summed_pairs[pk]}"
                )
        if pass_rates:
            _check_mean_match("av_passing_rate_pct", [100.0 * x for x in pass_rates])
        if has_all_cyc_flags and cyc_coll_flags:
            _check_mean_match("cyclist_collision_rate_pct", cyc_coll_flags)
        if av_cyc_dracs:
            _check_mean_match("av_cyclist_max_drac_mps2", av_cyc_dracs, field="mean")
            _check_mean_match("av_cyclist_max_drac_mps2", av_cyc_dracs, field="p95", percentile=95.0)
        if returns_ep:
            _check_mean_match("mean_av_return", returns_ep)

        # Recompute and verify additional paper metrics whenever records carry those fields
        numeric_record_checks: tuple[tuple[str, str, float], ...] = (
            ("av_cyclist_ttc_risk_rate_pct", "av_cyclist_ttc_risk_rate", 100.0),
            ("cyclist_passing_rate_pct", "cyclist_passing_rate", 100.0),
            ("av_in_junction_stop_time_s", "av_in_junction_stop_time", 1.0),
            ("av_mean_abs_jerk_mps3", "av_mean_abs_jerk", 1.0),
            ("shield_intervention_rate_pct", "shield_intervention_rate", 100.0),
            ("nominal_action_blocked_rate_pct", "nominal_action_blocked_rate", 100.0),
            ("deterministic_action_changed_rate_pct", "deterministic_action_changed_rate", 100.0),
            ("admissible_action_changed_rate_pct", "admissible_action_changed_rate", 100.0),
        )
        for sum_key, rec_key, scale in numeric_record_checks:
            if all(rec_key in rec and rec[rec_key] is not None and not isinstance(rec[rec_key], bool) for rec in eps):
                vals_f: list[float] = []
                valid_vals = True
                for rec in eps:
                    try:
                        fv = float(rec[rec_key]) * scale
                        if not math.isfinite(fv):
                            valid_vals = False
                            break
                        vals_f.append(fv)
                    except (TypeError, ValueError):
                        valid_vals = False
                        break
                if valid_vals:
                    _check_mean_match(sum_key, vals_f)

        bool_record_checks: tuple[tuple[str, str], ...] = (
            ("av_timeout_rate_pct", "av_timeout"),
            ("gridlock_rate_pct", "gridlock"),
            ("av_cyclist_pet_below_1p5s_ep_pct", "av_cyclist_pet_risk_occurred"),
        )
        for sum_key, rec_key in bool_record_checks:
            if all(rec_key in rec and isinstance(rec[rec_key], bool) for rec in eps):
                _check_mean_match(sum_key, [100.0 if rec[rec_key] else 0.0 for rec in eps])

    return (len(errors) == 0), errors


def validate_eval_json_artifact(
    eval_json_path: str | Path,
    *,
    expected_checkpoint_path: str | Path | None = None,
    expected_git_commit: str | None = None,
    expected_eval_seed: int | None = None,
    expected_episodes: int | None = None,
    expected_training_seed: int | None = None,
    expected_scenario: str | None = None,
    expected_env_config_hash: str | None = None,
    expected_config_hash: str | None = None,
    expected_policy: str | None = None,
    expected_metrics_version: int = METRICS_VERSION,
    allow_stale_reuse: bool = False,
) -> tuple[bool, str]:
    """Validate an on-disk evaluation JSON artifact before skipping re-evaluation."""
    p = Path(eval_json_path)
    if not p.is_file():
        return False, f"missing eval file '{p}'"
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"corrupt JSON in '{p}': {exc}"

    ok_data, errs = validate_eval_payload_integrity(
        payload,
        expected_episodes=expected_episodes,
        expected_eval_seed=expected_eval_seed,
        require_episode_records=True,
    )
    if not ok_data:
        return False, f"invalid eval payload in '{p}': " + "; ".join(errs)

    if allow_stale_reuse:
        return True, "override_allow_stale_reuse"

    prov = payload.get("provenance")
    if not isinstance(prov, Mapping):
        return False, f"missing 'provenance' block in '{p}'"

    got_mver = prov.get("metrics_version")
    if got_mver != expected_metrics_version:
        return (
            False,
            f"eval metrics_version mismatch in '{p}': {got_mver!r} != {expected_metrics_version}",
        )

    if expected_git_commit is not None:
        got_git = str(prov.get("git_commit") or "")
        if got_git != str(expected_git_commit):
            return (
                False,
                f"eval git_commit mismatch in '{p}': '{got_git}' != '{expected_git_commit}'",
            )

    if expected_training_seed is not None:
        got_train_seed = prov.get("training_seed")
        if got_train_seed is None or isinstance(got_train_seed, bool):
            return (
                False,
                f"missing provenance.training_seed in '{p}' (expected {int(expected_training_seed)})",
            )
        if int(got_train_seed) != int(expected_training_seed):
            return (
                False,
                f"eval training_seed mismatch in '{p}': {got_train_seed} != {int(expected_training_seed)}",
            )

    if expected_scenario is not None:
        got_scenario = prov.get("scenario")
        if not got_scenario or str(got_scenario) != str(expected_scenario):
            return (
                False,
                f"eval scenario mismatch in '{p}': {got_scenario!r} != {expected_scenario!r}",
            )

    if expected_env_config_hash is not None:
        got_env_hash = str(prov.get("env_config_hash") or "")
        if not got_env_hash or got_env_hash != str(expected_env_config_hash):
            return (
                False,
                f"eval env_config_hash mismatch in '{p}': '{got_env_hash[:12] or 'missing'}' != '{str(expected_env_config_hash)[:12]}'",
            )

    if expected_config_hash is not None:
        got_cfg_hash = str(prov.get("config_hash") or "")
        if not got_cfg_hash or got_cfg_hash != str(expected_config_hash):
            return (
                False,
                f"eval config_hash mismatch in '{p}': '{got_cfg_hash[:12] or 'missing'}' != '{str(expected_config_hash)[:12]}'",
            )

    if expected_policy is not None:
        got_policy = payload.get("policy") or prov.get("policy")
        if str(got_policy or "") != str(expected_policy):
            return (
                False,
                f"eval policy mismatch in '{p}': {got_policy!r} != {expected_policy!r}",
            )

    if expected_checkpoint_path is not None:
        ckpt_sha = compute_file_sha256(expected_checkpoint_path)
        if ckpt_sha is None:
            return False, f"missing expected checkpoint '{expected_checkpoint_path}'"
        got_sha = prov.get("checkpoint_sha256")
        if not got_sha or str(got_sha) != ckpt_sha:
            return (
                False,
                f"checkpoint_sha256 mismatch in '{p}': eval='{str(got_sha)[:12]}' vs ckpt='{ckpt_sha[:12]}'",
            )

    return True, "ok"


def validate_run_dir_reuse(
    run_dir: str | Path,
    *,
    expected_git_commit: str,
    expected_config_hash: str,
    expected_training_seed: int | None = None,
    expected_resume_config_hash: str | None = None,
    allow_horizon_extension: bool = False,
    allow_stale_reuse: bool = False,
) -> tuple[bool, str]:
    """Validate whether artifacts already in ``run_dir`` may be reused or resumed safely.

    Returns ``(True, "fresh")`` if the directory has no prior artifacts, ``(True, "ok")`` if
    an existing ``run_manifest.json`` matches the current code/config/seed, or
    ``(False, reason)`` if stale/unversioned artifacts would otherwise be silently reused.
    """
    rdir = Path(run_dir)
    if not rdir.exists():
        return True, "fresh"

    artifact_markers = [
        rdir / "latest.pt",
        rdir / "best_model.pt",
        rdir / "metrics.jsonl",
        rdir / "resolved_config.json",
        *sorted(rdir.glob("eval_*.json")),
    ]
    has_artifacts = any(p.exists() for p in artifact_markers)
    manifest_path = rdir / MANIFEST_FILENAME

    if not has_artifacts and not manifest_path.exists():
        return True, "fresh"

    if allow_stale_reuse:
        return True, "override_allow_stale_reuse"

    if not manifest_path.is_file():
        return (
            False,
            f"Existing artifacts found in '{rdir}' without '{MANIFEST_FILENAME}'; "
            "refusing to reuse or resume legacy/unversioned experiment output.",
        )

    try:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Failed to parse '{manifest_path}': {exc}"

    ok, reason = check_manifest_compatibility(
        existing,
        expected_git_commit=expected_git_commit,
        expected_config_hash=expected_config_hash,
        expected_training_seed=expected_training_seed,
    )
    if ok:
        return True, reason

    if (
        allow_horizon_extension
        and expected_resume_config_hash is not None
        and reason.startswith("config_hash mismatch")
    ):
        old_resume_hash = str(existing.get("resume_config_hash") or "")
        if old_resume_hash and old_resume_hash == str(expected_resume_config_hash):
            # Re-check non-horizon fields (git_commit, metrics_version, training_seed)
            ok_non_horizon, reason_nh = check_manifest_compatibility(
                existing,
                expected_git_commit=expected_git_commit,
                expected_config_hash=str(existing.get("config_hash") or ""),
                expected_training_seed=expected_training_seed,
            )
            if ok_non_horizon:
                return True, "ok_horizon_extension"
            return False, reason_nh

    return False, reason
