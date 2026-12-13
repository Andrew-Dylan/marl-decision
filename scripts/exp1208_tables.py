#!/usr/bin/env python3
"""Aggregate 3-seed Exp1208 (1206 v2) evaluation JSONs into Markdown & LaTeX tables.

Reads rule-based baselines from `--baselines-dir` (default: outputs/runs/baselines_1206)
and multi-seed RL runs from `--runs-dir` (default: outputs/runs/exp1208_3seed), computing
exact mean ± std across available seeds plus Stage-3 8-gate pass audits.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from marl_decision.protocol import GateStatus, Stage3GateReport, check_stage3_gates
from marl_decision.provenance import (
    MANIFEST_FILENAME,
    METRICS_VERSION,
    compute_config_hash,
    compute_eval_config_hash,
    compute_file_sha256,
    extract_algo_signature,
    validate_eval_json_artifact,
    validate_eval_payload_integrity,
)
from marl_decision.utils.config import load_config

BASELINE_LABELS: frozenset[str] = frozenset({"Oracle-IDM", "Occluded-IDM"})
VALID_DEFAULT_SEED_SETS: tuple[frozenset[str], ...] = (
    frozenset({"1000", "1001", "1002"}),
    frozenset({"0", "1", "2"}),
)
DEFAULT_RUNS_DIR: Path = REPO_ROOT / "outputs/runs/exp1213_full_fix"
DEFAULT_BASELINES_DIR: Path = DEFAULT_RUNS_DIR / "baselines"

SCENARIO_ENV_CONFIGS: dict[str, Path] = {
    "utbm_hard_v2": REPO_ROOT / "configs/env/utbm_hard_v2.yaml",
    "utbm_trimmed_v2": REPO_ROOT / "configs/env/utbm_trimmed_v2.yaml",
}
_SCENARIO_ENV_CACHE: dict[str, dict[str, Any]] = {}


def _load_canonical_env_cfg(scenario: str | None) -> dict[str, Any] | None:
    if not scenario or scenario not in SCENARIO_ENV_CONFIGS:
        return None
    if scenario not in _SCENARIO_ENV_CACHE:
        _SCENARIO_ENV_CACHE[scenario] = load_config(SCENARIO_ENV_CONFIGS[scenario])
    return _SCENARIO_ENV_CACHE[scenario]


def expected_eval_hashes_for_scenario(
    scenario: str | None,
    *,
    policy: str | None,
) -> tuple[str | None, str | None]:
    """Return canonical ``(env_config_hash, eval_config_hash)`` for a standard benchmark scenario."""
    env_cfg = _load_canonical_env_cfg(scenario)
    if env_cfg is None:
        return None, None
    env_hash = compute_config_hash(env_cfg)
    eval_hash = (
        compute_eval_config_hash(
            env_cfg,
            policy=policy,
            drain_cyclists=True,
            stochastic=False,
            shield_motor_vehicle_gating=None,
            use_shield_override=None,
        )
        if policy
        else None
    )
    return env_hash, eval_hash

METHOD_FINGERPRINTS: dict[str, dict[str, Any]] = {
    "Ours (v2, Full)": {
        "policy": "checkpoint",
        "algo": "mappo",
        "centralized_critic": True,
        "use_recurrent": True,
        "use_entity_attn": True,
        "use_belief": True,
        "use_shield": True,
        "shield_static_calib": False,
    },
    "Ours (v2, Zero-Shot)": {
        "policy": "checkpoint",
        "algo": "mappo",
        "centralized_critic": True,
        "use_recurrent": True,
        "use_entity_attn": True,
        "use_belief": True,
        "use_shield": True,
        "shield_static_calib": False,
    },
    "w/o Belief (v2)": {
        "policy": "checkpoint",
        "algo": "mappo",
        "centralized_critic": True,
        "use_recurrent": True,
        "use_entity_attn": True,
        "use_belief": False,
        "use_shield": True,
        "shield_static_calib": False,
    },
    "w/o Shield (v2)": {
        "policy": "checkpoint",
        "algo": "mappo",
        "centralized_critic": True,
        "use_recurrent": True,
        "use_entity_attn": True,
        "use_belief": True,
        "use_shield": False,
        "shield_static_calib": False,
    },
    "Static IDM Calib (v2)": {
        "policy": "checkpoint",
        "algo": "mappo",
        "centralized_critic": True,
        "use_recurrent": True,
        "use_entity_attn": True,
        "use_belief": True,
        "use_shield": True,
        "shield_static_calib": True,
    },
    "MAPPO-EntityAttn-GRU": {
        "policy": "checkpoint",
        "algo": "mappo",
        "centralized_critic": True,
        "use_recurrent": True,
        "use_entity_attn": True,
        "use_belief": False,
        "use_shield": False,
        "shield_static_calib": False,
    },
    "IPPO": {
        "policy": "checkpoint",
        "algo": "ippo",
        "centralized_critic": False,
        "use_recurrent": False,
        "use_entity_attn": False,
        "use_belief": False,
        "use_shield": False,
        "shield_static_calib": False,
    },
    "Oracle-IDM": {"policy": "idm"},
    "Occluded-IDM": {"policy": "occluded_idm"},
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_finite(
    summary: dict[str, Any],
    key: str,
    *,
    field: str = "mean",
    default_if_optional: float | None = None,
) -> float:
    val = summary.get(key)
    raw = val.get(field) if isinstance(val, dict) else (val if field == "mean" else None)
    if raw is None:
        if default_if_optional is not None:
            return float(default_if_optional)
        raise ValueError(f"Missing required metric '{key}.{field}' in eval summary.")
    if isinstance(raw, bool):
        raise ValueError(f"Invalid boolean value for '{key}.{field}': {raw!r}")
    fval = float(raw)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite value for '{key}.{field}': {fval!r}")
    return fval


def _optional_finite(summary: dict[str, Any], key: str, field: str = "mean") -> float:
    val = summary.get(key)
    if not isinstance(val, dict):
        return float("nan")
    raw = val.get(field)
    if raw is None:
        return float("nan")
    fval = float(raw)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite value for optional metric '{key}.{field}': {fval!r}")
    return fval


def _infer_seed_and_ckpt_meta(path: Path, payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """Infer and cross-check training seed & checkpoint SHA-256 from directory, payload, and manifest."""
    m = re.search(r"_s(\d+)$", path.parent.name)
    dir_seed = m.group(1) if m else None

    internal_seed: str | None = None
    for key in ("training_seed", "train_seed"):
        if payload.get(key) is not None:
            internal_seed = str(payload[key])
            break
    prov = payload.get("provenance")
    if internal_seed is None and isinstance(prov, dict) and prov.get("training_seed") is not None:
        internal_seed = str(prov["training_seed"])

    manifest_seed: str | None = None
    manifest_ckpt_sha: str | None = None
    manifest_p = path.parent / MANIFEST_FILENAME
    if manifest_p.is_file():
        try:
            man = json.loads(manifest_p.read_text(encoding="utf-8"))
            if man.get("training_seed") is not None:
                manifest_seed = str(man["training_seed"])
            if man.get("checkpoint_sha256"):
                manifest_ckpt_sha = str(man["checkpoint_sha256"])
        except Exception:
            pass
    if manifest_seed is None:
        rcfg_p = path.parent / "resolved_config.json"
        if rcfg_p.is_file():
            try:
                rcfg = json.loads(rcfg_p.read_text(encoding="utf-8"))
                if rcfg.get("seed") is not None:
                    manifest_seed = str(rcfg["seed"])
            except Exception:
                pass

    known_seeds = [s for s in (dir_seed, internal_seed, manifest_seed) if s is not None]
    if len(set(known_seeds)) > 1:
        raise ValueError(
            f"Training seed mismatch for '{path}': dir_seed={dir_seed!r}, "
            f"payload_seed={internal_seed!r}, manifest_seed={manifest_seed!r}."
        )
    seed_id = known_seeds[0] if known_seeds else None

    payload_ckpt_sha = (
        str(prov["checkpoint_sha256"])
        if isinstance(prov, dict) and prov.get("checkpoint_sha256")
        else None
    )
    disk_ckpt_sha = compute_file_sha256(path.parent / "best_model.pt")
    known_shas = [h for h in (payload_ckpt_sha, manifest_ckpt_sha, disk_ckpt_sha) if h is not None]
    if len(set(known_shas)) > 1:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for '{path}': payload={payload_ckpt_sha!r}, "
            f"manifest={manifest_ckpt_sha!r}, disk={disk_ckpt_sha!r}."
        )
    ckpt_sha = known_shas[0] if known_shas else None
    return seed_id, ckpt_sha


def _extract_known_algo_signature(path: Path, payload: dict[str, Any]) -> dict[str, Any] | None:
    """Collect and cross-check method algo_signature from eval provenance, manifest, and resolved_config."""
    sources: list[tuple[str, dict[str, Any]]] = []
    prov = payload.get("provenance")
    if isinstance(prov, dict) and isinstance(prov.get("algo_signature"), dict):
        sources.append(("provenance", extract_algo_signature(prov["algo_signature"])))

    manifest_p = path.parent / MANIFEST_FILENAME
    if manifest_p.is_file():
        try:
            man = json.loads(manifest_p.read_text(encoding="utf-8"))
            if isinstance(man.get("algo_signature"), dict):
                sources.append(("manifest", extract_algo_signature(man["algo_signature"])))
        except Exception:
            pass

    rcfg_p = path.parent / "resolved_config.json"
    if rcfg_p.is_file():
        try:
            rcfg = json.loads(rcfg_p.read_text(encoding="utf-8"))
            if isinstance(rcfg.get("algo_signature"), dict):
                sources.append(("resolved_config", extract_algo_signature(rcfg["algo_signature"])))
            elif isinstance(rcfg.get("algo"), dict):
                sources.append(("resolved_config.algo", extract_algo_signature(rcfg["algo"])))
        except Exception:
            pass

    if not sources:
        return None
    ref_name, ref_sig = sources[0]
    for src_name, sig in sources[1:]:
        if sig != ref_sig:
            raise ValueError(
                f"Conflicting algo_signature metadata for '{path}': "
                f"{ref_name}={ref_sig} vs {src_name}={sig}."
            )
    return ref_sig


def _validate_method_fingerprint(
    path: Path,
    payload: dict[str, Any],
    *,
    method_label: str | None,
    is_baseline: bool,
    strict: bool,
) -> None:
    """Guard against cross-arm contamination (e.g. wo_shield eval placed into ours_*)."""
    if not method_label or method_label not in METHOD_FINGERPRINTS:
        return
    expected = METHOD_FINGERPRINTS[method_label]
    expected_policy = expected.get("policy")
    prov = payload.get("provenance") if isinstance(payload.get("provenance"), dict) else {}
    got_policy = payload.get("policy") or prov.get("policy")
    if expected_policy is not None:
        if got_policy is not None and str(got_policy) != str(expected_policy):
            raise ValueError(
                f"Policy mismatch for '{method_label}' in '{path}': "
                f"expected policy={expected_policy!r}, got {got_policy!r}."
            )
        if strict and got_policy is None:
            raise ValueError(
                f"Missing 'policy' metadata for '{method_label}' in '{path}' (required in paper mode)."
            )

    if is_baseline:
        return

    expected_algo = {k: v for k, v in expected.items() if k != "policy"}
    got_sig = _extract_known_algo_signature(path, payload)
    if got_sig is None:
        if strict:
            raise ValueError(
                f"Missing method algo_signature provenance for '{method_label}' in '{path}' "
                "(paper mode refuses legacy/unverified eval files to prevent cross-method mixing)."
            )
        return

    diffs = {
        k: (expected_algo[k], got_sig.get(k))
        for k in expected_algo
        if got_sig.get(k) != expected_algo[k]
    }
    if diffs:
        raise ValueError(
            f"Method configuration mismatch for '{method_label}' in '{path}': "
            f"expected vs actual diffs = {diffs}."
        )


def extract_row(
    payload: dict[str, Any],
    *,
    expected_episodes: int | None = None,
    expected_eval_seed: int | None = None,
    require_episode_records: bool = True,
) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("summary"), dict):
        raise ValueError("Eval payload is missing a valid 'summary' mapping.")

    ok_payload, errs = validate_eval_payload_integrity(
        payload,
        expected_episodes=expected_episodes,
        expected_eval_seed=expected_eval_seed,
        require_episode_records=require_episode_records,
    )
    if not ok_payload:
        raise ValueError(
            "Invalid evaluation payload rejected during paper table extraction: "
            + "; ".join(errs)
        )

    s = payload["summary"]
    eps = payload.get("episode_records", [])
    declared_eps = payload.get("episodes")
    eff_expected_eps = expected_episodes if expected_episodes is not None else declared_eps
    gate: Stage3GateReport = check_stage3_gates(s, expected_episodes=eff_expected_eps)
    if gate.status is GateStatus.INVALID_DATA:
        raise ValueError(
            "INVALID_DATA rejected during paper table extraction: "
            + "; ".join(gate.invalid_reasons)
        )

    cpt = s["collision_pair_totals"]
    av_av = int(cpt["av_av"])
    av_hdv = int(cpt["av_hdv"])
    av_cyc = int(cpt.get("av_cyclist", 0))
    hc = int(cpt.get("hdv_cyclist", 0))
    drac20 = sum(1 for e in eps if float(e["av_cyclist_max_drac"]) >= 19.999)
    av_cyc_ep_pct = (
        100.0
        * sum(1 for e in eps if int(e["collision_pair_counts"]["av_cyclist"]) > 0)
        / len(eps)
        if eps
        else _require_finite(s, "cyclist_collision_rate_pct")
    )
    if not math.isfinite(av_cyc_ep_pct):
        raise ValueError(f"Non-finite av_cyc_ep_pct={av_cyc_ep_pct!r}")
    if eps and av_cyc > 0 and av_cyc_ep_pct <= 0.0:
        raise ValueError(
            f"Inconsistent AV-cyclist collision stats: total={av_cyc} > 0 but episode rate={av_cyc_ep_pct}%"
        )

    return {
        "cycc": av_cyc_ep_pct,
        "av_cyc_total": av_cyc,
        "hc_total": hc,
        "av_motor": float(av_av + av_hdv),
        "av_av": av_av,
        "av_hdv": av_hdv,
        "drac_mean": _require_finite(s, "av_cyclist_max_drac_mps2", field="mean"),
        "drac_p50": _optional_finite(s, "av_cyclist_max_drac_mps2", field="p50"),
        "drac_p95": _require_finite(s, "av_cyclist_max_drac_mps2", field="p95"),
        "drac20": float(drac20),
        "ttc3": _require_finite(s, "av_cyclist_ttc_risk_rate_pct"),
        "pet15": _optional_finite(s, "av_cyclist_pet_below_1p5s_ep_pct"),
        "min_pet": _optional_finite(s, "av_cyclist_min_pet_s"),
        "av_pass": _require_finite(s, "av_passing_rate_pct"),
        "cyc_pass": _optional_finite(s, "cyclist_passing_rate_pct"),
        "to": _require_finite(s, "av_timeout_rate_pct"),
        "inj": _require_finite(s, "av_in_junction_stop_time_s"),
        "sl": _optional_finite(s, "av_stopline_stop_time_s"),
        "jerk": _optional_finite(s, "av_mean_abs_jerk_mps3"),
        "shield": _require_finite(s, "shield_intervention_rate_pct", default_if_optional=0.0),
        "gridlock": _require_finite(s, "gridlock_rate_pct"),
        "ret": _require_finite(s, "mean_av_return"),
        "gate": gate,
    }


def aggregate_paths(
    paths: list[Path],
    *,
    expected_seeds: set[str] | set[int] | None = None,
    expected_episodes: int | None = 100,
    expected_eval_seed: int | None = None,
    expected_scenario: str | None = None,
    expected_env_config_hash: str | None = None,
    expected_eval_config_hash: str | None = None,
    method_label: str | None = None,
    is_baseline: bool = False,
    allow_partial_seeds: bool = False,
    require_episode_records: bool = True,
    mode: str = "dev",
) -> dict[str, Any] | None:
    if mode not in ("dev", "paper"):
        raise ValueError(f"Unsupported aggregation mode={mode!r}; expected 'dev' or 'paper'.")
    strict_paper = mode == "paper"
    if strict_paper and allow_partial_seeds:
        raise ValueError("allow_partial_seeds=True is forbidden in strict 'paper' mode.")

    existing = [p for p in paths if p.exists()]
    if not existing:
        if strict_paper:
            raise ValueError(
                f"Missing evaluation data for '{method_label or 'unknown'}' in strict paper mode "
                f"(searched {[str(x) for x in paths]})."
            )
        return None

    rows: list[dict[str, Any]] = []
    seen_seeds: list[str] = []
    seen_payload_hashes: dict[str, Path] = {}
    seen_ckpt_shas: dict[str, Path] = {}
    seen_git_commits: set[str] = set()

    expected_fp = METHOD_FINGERPRINTS.get(method_label or "", {})
    expected_policy = expected_fp.get("policy")
    eff_env_hash = expected_env_config_hash
    eff_eval_cfg_hash = expected_eval_config_hash
    if strict_paper and expected_scenario is not None and (eff_env_hash is None or eff_eval_cfg_hash is None):
        canon_env_hash, canon_eval_hash = expected_eval_hashes_for_scenario(
            expected_scenario,
            policy=expected_policy,
        )
        if eff_env_hash is None:
            eff_env_hash = canon_env_hash
        if eff_eval_cfg_hash is None:
            eff_eval_cfg_hash = canon_eval_hash

    for p in existing:
        payload = _load_json(p)
        seed_id, ckpt_sha = _infer_seed_and_ckpt_meta(p, payload)
        if not is_baseline and seed_id is None:
            raise ValueError(f"Could not determine training seed for RL evaluation file '{p}'.")

        if strict_paper:
            ok_art, art_reason = validate_eval_json_artifact(
                p,
                expected_checkpoint_path=(p.parent / "best_model.pt") if not is_baseline else None,
                expected_eval_seed=expected_eval_seed,
                expected_episodes=expected_episodes,
                expected_training_seed=(int(seed_id) if (not is_baseline and seed_id is not None) else None),
                expected_scenario=expected_scenario,
                expected_env_config_hash=eff_env_hash,
                expected_config_hash=eff_eval_cfg_hash,
                expected_policy=expected_policy,
                expected_metrics_version=METRICS_VERSION,
                allow_stale_reuse=False,
            )
            if not ok_art:
                raise ValueError(f"Strict paper-mode provenance check failed for '{p}': {art_reason}")

            prov = payload.get("provenance") or {}
            git_commit = str(prov.get("git_commit") or "")
            if not git_commit or git_commit == "unknown":
                raise ValueError(
                    f"Missing or unknown provenance.git_commit in '{p}' (required in paper mode)."
                )
            if not is_baseline:
                seen_git_commits.add(git_commit)
                man_path = p.parent / MANIFEST_FILENAME
                if not man_path.is_file():
                    raise ValueError(
                        f"Missing '{MANIFEST_FILENAME}' in '{p.parent}' (required in paper mode)."
                    )
                man_obj = _load_json(man_path)
                if str(man_obj.get("git_commit") or "") != git_commit:
                    raise ValueError(
                        f"git_commit mismatch between eval '{p}' ({git_commit}) and "
                        f"manifest '{man_path}' ({man_obj.get('git_commit')!r})."
                    )
                if man_obj.get("metrics_version") != METRICS_VERSION:
                    raise ValueError(
                        f"metrics_version mismatch in manifest '{man_path}': "
                        f"{man_obj.get('metrics_version')!r} != {METRICS_VERSION}."
                    )

        _validate_method_fingerprint(
            p,
            payload,
            method_label=method_label,
            is_baseline=is_baseline,
            strict=strict_paper,
        )

        if seed_id is not None:
            if seed_id in seen_seeds:
                raise ValueError(
                    f"Duplicate seed '{seed_id}' detected while aggregating {[str(x) for x in existing]}"
                )
            seen_seeds.append(seed_id)

        payload_digest = compute_config_hash(
            {
                "summary": payload.get("summary"),
                "episode_records": payload.get("episode_records"),
            }
        )
        if payload_digest in seen_payload_hashes:
            raise ValueError(
                f"Duplicate evaluation data detected across distinct seed files: "
                f"'{p}' is identical to '{seen_payload_hashes[payload_digest]}'."
            )
        seen_payload_hashes[payload_digest] = p

        if ckpt_sha is not None:
            if ckpt_sha in seen_ckpt_shas:
                raise ValueError(
                    f"Duplicate checkpoint SHA-256 ({ckpt_sha[:12]}) shared by "
                    f"'{p}' and '{seen_ckpt_shas[ckpt_sha]}'."
                )
            seen_ckpt_shas[ckpt_sha] = p

        rows.append(
            extract_row(
                payload,
                expected_episodes=expected_episodes,
                expected_eval_seed=expected_eval_seed,
                require_episode_records=require_episode_records,
            )
        )

    if strict_paper and not is_baseline and len(seen_git_commits) > 1:
        raise ValueError(
            f"Mixed git_commit versions across seeds for '{method_label or 'unknown'}': "
            f"{sorted(seen_git_commits)}."
        )

    if not is_baseline:
        got_set = frozenset(seen_seeds)
        if expected_seeds is not None:
            exp_set = frozenset(str(s) for s in expected_seeds)
            if got_set != exp_set:
                raise ValueError(
                    f"Seed set mismatch: expected {sorted(exp_set)}, got {sorted(got_set)}."
                )
        elif not allow_partial_seeds and got_set not in VALID_DEFAULT_SEED_SETS:
            raise ValueError(
                f"Incomplete or non-standard RL training seed set {sorted(got_set)} "
                f"(expected {[sorted(s) for s in VALID_DEFAULT_SEED_SETS]}; "
                "pass --expected-seeds or --allow-partial-seeds to override)."
            )

    if len(rows) == 1:
        r = dict(rows[0])
        r["n_seeds"] = 1
        r["gates_passed_seeds"] = 1 if r["gate"].passed else 0
        r["git_commits"] = sorted(seen_git_commits)
        return r

    required_keys = (
        "cycc",
        "av_motor",
        "drac_mean",
        "drac_p95",
        "drac20",
        "ttc3",
        "av_pass",
        "to",
        "inj",
        "shield",
        "gridlock",
        "ret",
    )
    optional_keys = (
        "drac_p50",
        "pet15",
        "min_pet",
        "cyc_pass",
        "sl",
        "jerk",
    )
    agg: dict[str, Any] = {
        "n_seeds": len(rows),
        "seeds_rows": rows,
        "git_commits": sorted(seen_git_commits),
    }
    for k in required_keys:
        vals = [float(x[k]) for x in rows]
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(
                f"Non-finite value in required metric '{k}' across seeds (refusing silent NaN drop): {vals}"
            )
        arr = np.asarray(vals, dtype=np.float64)
        agg[k] = float(arr.mean())
        agg[f"{k}_std"] = float(arr.std(ddof=0))
    for k in optional_keys:
        vals = [float(x[k]) for x in rows]
        finite_vals = [v for v in vals if math.isfinite(v)]
        if len(finite_vals) == len(vals):
            arr = np.asarray(finite_vals, dtype=np.float64)
            agg[k] = float(arr.mean())
            agg[f"{k}_std"] = float(arr.std(ddof=0))
        elif len(finite_vals) == 0:
            agg[k] = float("nan")
            agg[f"{k}_std"] = float("nan")
        else:
            raise ValueError(
                f"Partial missing/NaN values in optional metric '{k}' across seeds "
                f"({len(finite_vals)}/{len(vals)} finite): {vals}"
            )
    agg["gates_passed_seeds"] = sum(1 for x in rows if x["gate"].passed)
    return agg


def _discover_seed_jsons(runs_dir: Path, prefix: str, filename: str, fallback: Path | None = None) -> list[Path]:
    found: list[Path] = []
    for d in sorted(runs_dir.glob(f"{prefix}_s*")):
        cand = d / filename
        if cand.is_file():
            found.append(cand)
    if not found and fallback is not None and fallback.is_file():
        found.append(fallback)
    return found


def _fmt_md(row: dict[str, Any], key: str, prec: int = 2) -> str:
    val = float(row.get(key, float("nan")))
    if np.isnan(val):
        return "—"
    if row["n_seeds"] == 1:
        return f"{val:.{prec}f}"
    std = float(row.get(f"{key}_std", 0.0))
    return f"{val:.{prec}f} ± {std:.{prec}f}"


def _fmt_tex(row: dict[str, Any], key: str, prec: int = 2) -> str:
    val = float(row.get(key, float("nan")))
    if np.isnan(val):
        return "--"
    if row["n_seeds"] == 1:
        return f"{val:.{prec}f}"
    std = float(row.get(f"{key}_std", 0.0))
    return f"${val:.{prec}f} \\pm {std:.{prec}f}$"


def _gate_str(row: dict[str, Any], latex: bool = False) -> str:
    n = int(row["n_seeds"])
    if n == 1:
        g: Stage3GateReport = row["gate"]
        if g.passed:
            return r"\textbf{8/8}" if latex else "**8/8 PASS**"
        return f"{g.passed_count}/8"
    k = int(row["gates_passed_seeds"])
    if k == n:
        return rf"\textbf{{{k}/{n} PASS}}" if latex else f"**{k}/{n} PASS**"
    return f"{k}/{n} PASS"


def build_specs(
    runs_dir: Path,
    baselines_dir: Path,
    *,
    allow_legacy_fallback: bool = False,
) -> dict[str, list[tuple[str, list[Path]]]]:
    hard_fn = "eval_hard_s2000_100ep.json"
    ood_fn = "eval_trimmed_s0_100ep.json"
    fallback_ours_hard = (
        REPO_ROOT / "outputs/runs/local_1206_v2_s1000" / hard_fn if allow_legacy_fallback else None
    )
    fallback_ours_ood = (
        REPO_ROOT / "outputs/runs/local_1206_v2_s1000" / ood_fn if allow_legacy_fallback else None
    )

    ours_hard = _discover_seed_jsons(runs_dir, "ours", hard_fn, fallback=fallback_ours_hard)
    ours_ood = _discover_seed_jsons(runs_dir, "ours", ood_fn, fallback=fallback_ours_ood)

    return {
        "table1_hard": [
            ("Oracle-IDM", [baselines_dir / "oracle_idm_hard_s2000_100ep.json"]),
            ("Occluded-IDM", [baselines_dir / "occluded_idm_hard_s2000_100ep.json"]),
            ("IPPO", _discover_seed_jsons(runs_dir, "ippo", hard_fn)),
            ("MAPPO-EntityAttn-GRU", _discover_seed_jsons(runs_dir, "mappo_entity_gru", hard_fn)),
            ("Ours (v2, Full)", ours_hard),
        ],
        "table2_ablation": [
            ("Ours (v2, Full)", ours_hard),
            ("w/o Belief (v2)", _discover_seed_jsons(runs_dir, "wo_belief", hard_fn)),
            ("w/o Shield (v2)", _discover_seed_jsons(runs_dir, "wo_shield", hard_fn)),
            ("Static IDM Calib (v2)", _discover_seed_jsons(runs_dir, "static_calib", hard_fn)),
        ],
        "table3_ood": [
            ("Oracle-IDM", [baselines_dir / "oracle_idm_trimmed_s0_100ep.json"]),
            ("Occluded-IDM", [baselines_dir / "occluded_idm_trimmed_s0_100ep.json"]),
            ("IPPO", _discover_seed_jsons(runs_dir, "ippo", ood_fn)),
            ("MAPPO-EntityAttn-GRU", _discover_seed_jsons(runs_dir, "mappo_entity_gru", ood_fn)),
            ("w/o Belief (v2)", _discover_seed_jsons(runs_dir, "wo_belief", ood_fn)),
            ("w/o Shield (v2)", _discover_seed_jsons(runs_dir, "wo_shield", ood_fn)),
            ("Static IDM Calib (v2)", _discover_seed_jsons(runs_dir, "static_calib", ood_fn)),
            ("Ours (v2, Zero-Shot)", ours_ood),
        ],
    }


def _parse_seed_arg(raw: str | None) -> set[str] | None:
    if raw is None or not raw.strip() or raw.strip().lower() == "auto":
        return None
    tokens = [t for t in re.split(r"[\s,]+", raw.strip()) if t]
    if not tokens:
        return None
    return set(tokens)


def render_markdown(
    specs: dict[str, list[tuple[str, list[Path]]]],
    *,
    expected_seeds: set[str] | set[int] | None = None,
    expected_episodes: int = 100,
    allow_partial_seeds: bool = False,
    mode: str = "dev",
) -> str:
    out: list[str] = []
    if mode == "dev":
        out.append("> **[DEV MODE]** Legacy / partial-seed inspection only — do NOT copy directly into camera-ready paper tables.")
        out.append("")
    rl_git_commits: set[str] = set()

    out.append("### Table 1. Main Comparison (`utbm_hard_v2`, `seed=2000`, 100 ep, 1206/Exp1208 Unified)")
    out.append("| Method (n) | CycC (%) ↓ | AVMotor (/100) ↓ | CycDRAC m / p95 ↓ | CycTTC<3s (%) ↓ | PET<1.5s (%) | AVPass (%) ↑ | TO (%) ↓ | InJ / SL (s) ↓ | Mean \\|Jerk\\| ↓ | Shield (%) | Ret ↑ |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, paths in specs["table1_hard"]:
        is_base = label in BASELINE_LABELS
        row = aggregate_paths(
            paths,
            expected_seeds=None if is_base else expected_seeds,
            expected_episodes=expected_episodes,
            expected_eval_seed=2000,
            expected_scenario="utbm_hard_v2",
            method_label=label,
            is_baseline=is_base,
            allow_partial_seeds=allow_partial_seeds,
            mode=mode,
        )
        if row is None:
            out.append(f"| {label} (`n=0`) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |")
            continue
        if not is_base:
            rl_git_commits.update(row.get("git_commits", []))
        out.append(
            f"| {label} (`n={row['n_seeds']}`) "
            f"| {_fmt_md(row, 'cycc', 2)} "
            f"| {_fmt_md(row, 'av_motor', 2 if row['n_seeds'] > 1 else 0)} "
            f"| {_fmt_md(row, 'drac_mean', 2)} / {_fmt_md(row, 'drac_p95', 2)} "
            f"| {_fmt_md(row, 'ttc3', 2)} "
            f"| {_fmt_md(row, 'pet15', 1)} "
            f"| {_fmt_md(row, 'av_pass', 2)} "
            f"| {_fmt_md(row, 'to', 1)} "
            f"| {_fmt_md(row, 'inj', 2)} / {_fmt_md(row, 'sl', 2)} "
            f"| {_fmt_md(row, 'jerk', 2)} "
            f"| {_fmt_md(row, 'shield', 2)} "
            f"| {_fmt_md(row, 'ret', 2)} |"
        )
    out.append("")

    out.append("### Table 2. From-Scratch Single-Variable Ablation & 8-Gate Audit (`utbm_hard_v2`, `seed=2000`, 100 ep)")
    out.append("| Variant (n) | CycC (%) ↓ | AVMotor (/100) ↓ | CycDRAC m / p95 ↓ | CycTTC<3s (%) ↓ | AVPass (%) ↑ | TO (%) ↓ | InJ (s) ↓ | Mean \\|Jerk\\| ↓ | Shield (%) | 8-Gate |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for label, paths in specs["table2_ablation"]:
        is_base = label in BASELINE_LABELS
        row = aggregate_paths(
            paths,
            expected_seeds=None if is_base else expected_seeds,
            expected_episodes=expected_episodes,
            expected_eval_seed=2000,
            expected_scenario="utbm_hard_v2",
            method_label=label,
            is_baseline=is_base,
            allow_partial_seeds=allow_partial_seeds,
            mode=mode,
        )
        if row is None:
            out.append(f"| {label} (`n=0`) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |")
            continue
        if not is_base:
            rl_git_commits.update(row.get("git_commits", []))
        out.append(
            f"| {label} (`n={row['n_seeds']}`) "
            f"| {_fmt_md(row, 'cycc', 2)} "
            f"| {_fmt_md(row, 'av_motor', 2 if row['n_seeds'] > 1 else 0)} "
            f"| {_fmt_md(row, 'drac_mean', 2)} / {_fmt_md(row, 'drac_p95', 2)} "
            f"| {_fmt_md(row, 'ttc3', 2)} "
            f"| {_fmt_md(row, 'av_pass', 2)} "
            f"| {_fmt_md(row, 'to', 1)} "
            f"| {_fmt_md(row, 'inj', 2)} "
            f"| {_fmt_md(row, 'jerk', 2)} "
            f"| {_fmt_md(row, 'shield', 2)} "
            f"| {_gate_str(row, latex=False)} |"
        )
    out.append("")

    out.append("### Table 3. Zero-Shot Cross-Intersection OOD Transfer (`utbm_2int -> utbm_trimmed_v2`, `seed=0`, 100 ep)")
    out.append("| Method (n) | CycC (%) ↓ | AVMotor (/100) ↓ | CycDRAC m / p95 (`≥20`) ↓ | CycTTC<3s (%) ↓ | AVPass (%) ↑ | CycPass (%) ↑ | TO (%) ↓ | InJ (s) ↓ | GL (%) ↓ | Mean \\|Jerk\\| ↓ | Shield (%) |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, paths in specs["table3_ood"]:
        is_base = label in BASELINE_LABELS
        row = aggregate_paths(
            paths,
            expected_seeds=None if is_base else expected_seeds,
            expected_episodes=expected_episodes,
            expected_eval_seed=0,
            expected_scenario="utbm_trimmed_v2",
            method_label=label,
            is_baseline=is_base,
            allow_partial_seeds=allow_partial_seeds,
            mode=mode,
        )
        if row is None:
            out.append(f"| {label} (`n=0`) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |")
            continue
        if not is_base:
            rl_git_commits.update(row.get("git_commits", []))
        out.append(
            f"| {label} (`n={row['n_seeds']}`) "
            f"| {_fmt_md(row, 'cycc', 2)} "
            f"| {_fmt_md(row, 'av_motor', 2 if row['n_seeds'] > 1 else 0)} "
            f"| {_fmt_md(row, 'drac_mean', 2)} / {_fmt_md(row, 'drac_p95', 2)} ({_fmt_md(row, 'drac20', 1 if row['n_seeds'] > 1 else 0)}) "
            f"| {_fmt_md(row, 'ttc3', 2)} "
            f"| {_fmt_md(row, 'av_pass', 2)} "
            f"| {_fmt_md(row, 'cyc_pass', 2)} "
            f"| {_fmt_md(row, 'to', 1)} "
            f"| {_fmt_md(row, 'inj', 2)} "
            f"| {_fmt_md(row, 'gridlock', 1)} "
            f"| {_fmt_md(row, 'jerk', 2)} "
            f"| {_fmt_md(row, 'shield', 2)} |"
        )
    out.append("")
    if mode == "paper" and len(rl_git_commits) > 1:
        raise ValueError(
            f"Mixed git_commit versions across RL methods in paper tables: {sorted(rl_git_commits)}."
        )
    return "\n".join(out)


def render_latex(
    specs: dict[str, list[tuple[str, list[Path]]]],
    *,
    expected_seeds: set[str] | set[int] | None = None,
    expected_episodes: int = 100,
    allow_partial_seeds: bool = False,
    mode: str = "dev",
) -> str:
    out: list[str] = ["% Auto-generated by scripts/exp1208_tables.py — do not hand-edit numbers."]
    if mode == "dev":
        out.append("% [DEV MODE] Legacy / partial-seed inspection only — do NOT use for camera-ready submission.")
    rl_git_commits: set[str] = set()

    def _emit_table(
        caption: str,
        label_id: str,
        colspec: str,
        header: str,
        rows_spec: list[tuple[str, list[Path]]],
        eval_seed: int,
        scenario: str,
        row_fn,
    ) -> None:
        out.append(r"\begin{table*}[t]")
        out.append(r"\centering")
        out.append(rf"\caption{{{caption}}}")
        out.append(rf"\label{{{label_id}}}")
        out.append(r"\scriptsize")
        out.append(rf"\begin{{tabular}}{{{colspec}}}")
        out.append(r"\toprule")
        out.append(header + r" \\")
        out.append(r"\midrule")
        for lbl, paths in rows_spec:
            is_base = lbl in BASELINE_LABELS
            row = aggregate_paths(
                paths,
                expected_seeds=None if is_base else expected_seeds,
                expected_episodes=expected_episodes,
                expected_eval_seed=eval_seed,
                expected_scenario=scenario,
                method_label=lbl,
                is_baseline=is_base,
                allow_partial_seeds=allow_partial_seeds,
                mode=mode,
            )
            if row is None:
                continue
            if not is_base:
                rl_git_commits.update(row.get("git_commits", []))
            out.append(row_fn(lbl, row) + r" \\")
        out.append(r"\bottomrule")
        out.append(r"\end{tabular}")
        out.append(r"\end{table*}")
        out.append("")

    _emit_table(
        r"Main comparison on \texttt{utbm\_hard\_v2} (100 held-out episodes, seed 2000; RL rows report mean $\pm$ std across seeds).",
        "tab:main_hard",
        "lrrrrrrrrr",
        r"Method & CycC (\%) $\downarrow$ & AVM (/100) $\downarrow$ & CycDRAC (m/p95) $\downarrow$ & TTC$<$3s (\%) $\downarrow$ & AVPass (\%) $\uparrow$ & TO (\%) $\downarrow$ & InJ (s) $\downarrow$ & $|$Jerk$|$ $\downarrow$ & Shield (\%)",
        specs["table1_hard"],
        2000,
        "utbm_hard_v2",
        lambda lbl, r: (
            f"{lbl} & {_fmt_tex(r, 'cycc', 2)} & {_fmt_tex(r, 'av_motor', 2 if r['n_seeds'] > 1 else 0)} "
            f"& {_fmt_tex(r, 'drac_mean', 2)} / {_fmt_tex(r, 'drac_p95', 2)} & {_fmt_tex(r, 'ttc3', 2)} "
            f"& {_fmt_tex(r, 'av_pass', 2)} & {_fmt_tex(r, 'to', 1)} & {_fmt_tex(r, 'inj', 2)} "
            f"& {_fmt_tex(r, 'jerk', 2)} & {_fmt_tex(r, 'shield', 2)}"
        ),
    )

    _emit_table(
        r"From-scratch single-variable component ablation on \texttt{utbm\_hard\_v2} (100 episodes, seed 2000).",
        "tab:ablation_hard",
        "lrrrrrrrrl",
        r"Variant & CycC (\%) $\downarrow$ & AVM (/100) $\downarrow$ & CycDRAC (m/p95) $\downarrow$ & TTC$<$3s (\%) $\downarrow$ & AVPass (\%) $\uparrow$ & TO (\%) $\downarrow$ & InJ (s) $\downarrow$ & Shield (\%) & 8-Gate",
        specs["table2_ablation"],
        2000,
        "utbm_hard_v2",
        lambda lbl, r: (
            f"{lbl} & {_fmt_tex(r, 'cycc', 2)} & {_fmt_tex(r, 'av_motor', 2 if r['n_seeds'] > 1 else 0)} "
            f"& {_fmt_tex(r, 'drac_mean', 2)} / {_fmt_tex(r, 'drac_p95', 2)} & {_fmt_tex(r, 'ttc3', 2)} "
            f"& {_fmt_tex(r, 'av_pass', 2)} & {_fmt_tex(r, 'to', 1)} & {_fmt_tex(r, 'inj', 2)} "
            f"& {_fmt_tex(r, 'shield', 2)} & {_gate_str(r, latex=True)}"
        ),
    )

    _emit_table(
        r"Zero-shot cross-intersection OOD transfer (\texttt{utbm\_2int} $\rightarrow$ \texttt{utbm\_trimmed\_v2}, 4 intersections, 100 episodes, seed 0).",
        "tab:ood_trimmed",
        "lrrrrrrrrr",
        r"Method & CycC (\%) $\downarrow$ & AVM (/100) $\downarrow$ & CycDRAC m/p95 $\downarrow$ & TTC$<$3s (\%) $\downarrow$ & AVPass (\%) $\uparrow$ & TO (\%) $\downarrow$ & InJ (s) $\downarrow$ & GL (\%) $\downarrow$ & Shield (\%)",
        specs["table3_ood"],
        0,
        "utbm_trimmed_v2",
        lambda lbl, r: (
            f"{lbl} & {_fmt_tex(r, 'cycc', 2)} & {_fmt_tex(r, 'av_motor', 2 if r['n_seeds'] > 1 else 0)} "
            f"& {_fmt_tex(r, 'drac_mean', 2)} / {_fmt_tex(r, 'drac_p95', 2)} & {_fmt_tex(r, 'ttc3', 2)} "
            f"& {_fmt_tex(r, 'av_pass', 2)} & {_fmt_tex(r, 'to', 1)} & {_fmt_tex(r, 'inj', 2)} "
            f"& {_fmt_tex(r, 'gridlock', 1)} & {_fmt_tex(r, 'shield', 2)}"
        ),
    )

    if mode == "paper" and len(rl_git_commits) > 1:
        raise ValueError(
            f"Mixed git_commit versions across RL methods in paper tables: {sorted(rl_git_commits)}."
        )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Exp1208 3-seed tables to Markdown and LaTeX.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument(
        "--baselines-dir",
        type=Path,
        default=None,
        help="Directory containing IDM baseline eval JSONs (defaults to <runs-dir>/baselines).",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="If set, writes exp1208_tables.md and .tex")
    parser.add_argument("--format", choices=("markdown", "latex", "both"), default="both")
    parser.add_argument(
        "--mode",
        choices=("paper", "dev"),
        default="paper",
        help="Aggregation strictness: 'paper' (default, fail-closed provenance/method/completeness checks) or 'dev' (WIP/legacy inspection).",
    )
    parser.add_argument(
        "--expected-seeds",
        type=str,
        default="auto",
        help="Expected RL training seeds (comma/space-separated, e.g. '1000 1001 1002' or '0,1,2'; 'auto' requires a complete standard 3-seed set).",
    )
    parser.add_argument(
        "--expected-episodes",
        type=int,
        default=100,
        help="Required episode count per evaluation JSON (default: 100).",
    )
    parser.add_argument(
        "--allow-partial-seeds",
        action="store_true",
        help="Allow incomplete/WIP RL seed sets (only valid with --mode dev).",
    )
    parser.add_argument(
        "--allow-legacy-fallback",
        action="store_true",
        help="Allow falling back to outputs/runs/local_1206_v2_s1000 when runs-dir has no ours_s* (only valid with --mode dev).",
    )
    args = parser.parse_args()

    if args.mode == "paper" and (args.allow_partial_seeds or args.allow_legacy_fallback):
        raise ValueError("--allow-partial-seeds and --allow-legacy-fallback require --mode dev.")

    baselines_dir = args.baselines_dir if args.baselines_dir is not None else (args.runs_dir / "baselines")
    exp_seeds = _parse_seed_arg(args.expected_seeds)
    specs = build_specs(
        args.runs_dir,
        baselines_dir,
        allow_legacy_fallback=bool(args.allow_legacy_fallback),
    )
    md = render_markdown(
        specs,
        expected_seeds=exp_seeds,
        expected_episodes=int(args.expected_episodes),
        allow_partial_seeds=bool(args.allow_partial_seeds),
        mode=str(args.mode),
    )
    tex = render_latex(
        specs,
        expected_seeds=exp_seeds,
        expected_episodes=int(args.expected_episodes),
        allow_partial_seeds=bool(args.allow_partial_seeds),
        mode=str(args.mode),
    )

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "exp1208_tables.md").write_text(md, encoding="utf-8")
        (args.out_dir / "exp1208_tables.tex").write_text(tex, encoding="utf-8")
        print(f"Saved tables to {args.out_dir}/exp1208_tables.md and .tex")

    if args.format in ("markdown", "both"):
        print(md)
    if args.format == "latex":
        print(tex)


if __name__ == "__main__":
    main()
