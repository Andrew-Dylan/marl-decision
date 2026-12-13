"""Experiment provenance, config hashing, and anti-stale-reuse manifest guards."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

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
