"""Experiment provenance, config hashing, and anti-stale-reuse manifest guards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING, Any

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
    pass_rates: list[float] = []
    cyc_coll_flags: list[float] = []
    has_all_cyc_flags = True

    for idx, rec in enumerate(eps):
        if not isinstance(rec, Mapping):
            errors.append(f"episode_records[{idx}] is not a mapping")
            continue
        ep_no = rec.get("episode")
        if _is_nonneg_int(ep_no) and int(ep_no) > 0:
            ep_indices.append(int(ep_no))
        else:
            errors.append(f"episode_records[{idx}] invalid 'episode'={ep_no!r}")

        ep_seed = rec.get("seed")
        if isinstance(ep_seed, int) and not isinstance(ep_seed, bool):
            ep_seeds.add(int(ep_seed))
        else:
            errors.append(f"episode_records[{idx}] invalid 'seed'={ep_seed!r}")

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
    if len(ep_indices) == len(eps) and sorted(ep_indices) != list(range(1, len(eps) + 1)):
        errors.append("episode_records 'episode' indices do not form 1..N")

    if not errors:
        cpt = summary["collision_pair_totals"]
        for pk in pair_keys:
            if pk in cpt and int(cpt[pk]) != summed_pairs[pk]:
                errors.append(
                    f"collision_pair_totals[{pk!r}] mismatch: summary={int(cpt[pk])} vs "
                    f"sum(episode_records)={summed_pairs[pk]}"
                )
        if pass_rates:
            mean_pass_ep = 100.0 * float(sum(pass_rates)) / float(len(pass_rates))
            sum_pass = float(summary["av_passing_rate_pct"]["mean"])
            if abs(mean_pass_ep - sum_pass) > 1e-2:
                errors.append(
                    f"av_passing_rate_pct mismatch: summary={sum_pass:.4f} vs episodes={mean_pass_ep:.4f}"
                )
        if has_all_cyc_flags and cyc_coll_flags:
            mean_cyc_ep = float(sum(cyc_coll_flags)) / float(len(cyc_coll_flags))
            sum_cyc = float(summary["cyclist_collision_rate_pct"]["mean"])
            if abs(mean_cyc_ep - sum_cyc) > 1e-2:
                errors.append(
                    f"cyclist_collision_rate_pct mismatch: summary={sum_cyc:.4f} vs episodes={mean_cyc_ep:.4f}"
                )

    return (len(errors) == 0), errors


def validate_eval_json_artifact(
    eval_json_path: str | Path,
    *,
    expected_checkpoint_path: str | Path | None = None,
    expected_git_commit: str | None = None,
    expected_eval_seed: int | None = None,
    expected_episodes: int | None = None,
    expected_training_seed: int | None = None,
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

    if expected_git_commit is not None:
        got_git = str(prov.get("git_commit") or "")
        if got_git != str(expected_git_commit):
            return (
                False,
                f"eval git_commit mismatch in '{p}': '{got_git}' != '{expected_git_commit}'",
            )

    if expected_training_seed is not None and prov.get("training_seed") is not None:
        if int(prov["training_seed"]) != int(expected_training_seed):
            return (
                False,
                f"eval training_seed mismatch in '{p}': {prov['training_seed']} != {int(expected_training_seed)}",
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

    return check_manifest_compatibility(
        existing,
        expected_git_commit=expected_git_commit,
        expected_config_hash=expected_config_hash,
        expected_training_seed=expected_training_seed,
    )
