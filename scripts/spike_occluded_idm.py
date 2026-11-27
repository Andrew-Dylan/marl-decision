"""Parallel Occluded-IDM spike: Oracle-IDM vs Occluded-IDM (100 seeds x 3 tiers) + Naive-Obs heuristic comparison."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from marl_decision.baselines.idm_policy import IDMPolicy
from marl_decision.baselines.occluded_idm_policy import OccludedIDMPolicy
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.utils.config import load_config
from marl_decision.utils.progress import ProgressBar

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mean_std(vals: list[float], *, precision: int = 4) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), precision),
        "std": round(float(np.std(arr, ddof=0)), precision),
    }


def _naive_obs_discrete_action(obs: np.ndarray, mask: np.ndarray | None) -> int:
    """Naive pure-obs 7-action heuristic under av_speed_mode=6 (shown to break multi-lane junction flow)."""
    v = float(obs[0]) * 13.89
    dist_junc = float(obs[4]) * 60.0
    in_junc = float(obs[5]) > 0.5
    turn_lr = (float(obs[6]) > 0.5) or (float(obs[8]) > 0.5)
    v0 = 7.5 if (turn_lr and (in_junc or dist_junc < 18.0)) else 12.5
    a_cmd = 2.0 * (1.0 - (v / max(v0, 1.0)) ** 4)

    for k in range(5):
        b = 47 + 9 * k
        if obs[b] < 0.5:
            continue
        rl, ry = float(obs[b + 1]) * 60.0, float(obs[b + 2]) * 60.0
        rvl, rvy = float(obs[b + 3]) * 15.0, float(obs[b + 4]) * 15.0
        cos_d = float(obs[b + 6])
        if rl > 0.5 and abs(ry) < 2.1 and cos_d > 0.6:
            s = max(0.3, rl - 5.0)
            dv = -rvl
            s_star = 2.5 + max(0.0, v * 1.4 + (v * dv) / (2.0 * math.sqrt(5.0)))
            a_cmd = min(a_cmd, 2.0 * (1.0 - (v / max(v0, 1.0)) ** 4 - (s_star / s) ** 2))
        elif -1.0 <= rl <= 22.0 and abs(ry) <= 14.0 and cos_d < 0.7:
            rdotw = rl * rvl + ry * rvy
            w2 = rvl * rvl + rvy * rvy
            if rdotw < 0.0 and w2 > 0.25:
                t_cpa = min(5.0, -rdotw / w2)
                d_cpa = math.hypot(rl + rvl * t_cpa, ry + rvy * t_cpa)
                if d_cpa < 4.5 and t_cpa < 2.5:
                    a_cmd = min(a_cmd, -3.5)
                elif d_cpa < 6.0 and t_cpa < 3.8:
                    a_cmd = min(a_cmd, -1.2)

    for k in range(4):
        b = 11 + 9 * k
        if obs[b] <= 0.05:
            continue
        rl, ry, ttc = float(obs[b + 1]) * 60.0, float(obs[b + 2]) * 60.0, float(obs[b + 5]) * 5.0
        if ttc < 2.2 or (-1.0 <= rl <= 10.0 and abs(ry) <= 2.8):
            a_cmd = min(a_cmd, -3.5)
        elif ttc < 3.8 or (0.0 <= rl <= 18.0 and abs(ry) <= 4.2 and ttc < 4.8):
            a_cmd = min(a_cmd, -1.2)

    if a_cmd <= -2.2:
        pref = (4, 3, 0)
    elif a_cmd <= -0.4:
        pref = (3, 4, 0)
    elif a_cmd >= 2.25:
        pref = (2, 1, 0, 3, 4)
    elif a_cmd >= 0.6:
        pref = (1, 0, 3, 4)
    else:
        pref = (0, 3, 1, 4)

    if mask is None:
        return pref[0]
    for act in pref:
        if bool(mask[act]):
            return act
    valid = np.flatnonzero(mask)
    return int(valid[0]) if valid.size > 0 else 0


def _eval_mode(
    label: str,
    cfg: dict[str, Any],
    *,
    mode: str,
    episodes: int,
    seed_start: int = 0,
    backend: str = "libsumo",
    show_progress: bool = True,
) -> dict[str, Any]:
    control_mode = mode if mode in ("idm", "occluded_idm") else "rl"
    env = AVCyclistParallelEnv(
        cfg,
        backend=backend,
        control_mode=control_mode,
        gui=False,
        repo_root=REPO_ROOT,
    )
    if mode == "idm":
        policy: Any = IDMPolicy(env=env)
    elif mode == "occluded_idm":
        policy = OccludedIDMPolicy(env=env)
    else:
        policy = None

    colls: list[float] = []
    cyc_colls: list[float] = []
    av_pass: list[float] = []
    cyc_pass: list[float] = []
    min_cttc: list[float] = []
    risk_rates: list[float] = []
    stop_times: list[float] = []
    av_speeds: list[float] = []
    blind_steps_per_ep: list[float] = []

    t0 = time.perf_counter()
    bar = ProgressBar(
        total=episodes,
        desc=f"Spike {label}",
        unit="ep",
        enabled=show_progress,
        leave=False,
    )
    try:
        for i in range(episodes):
            seed = seed_start + i
            if policy is not None:
                policy.reset(seed=seed)
            obs, infos = env.reset(seed=seed)
            while env.agents:
                if policy is not None:
                    acts = policy.select_actions(obs, infos)
                else:
                    acts = {
                        aid: _naive_obs_discrete_action(obs[aid], infos[aid].get("action_mask"))
                        for aid in env.agents
                    }
                obs, _, terms, truncs, infos = env.step(acts)
                if all(terms.get(a, False) or truncs.get(a, False) for a in env.agents):
                    break
            m = env.drain_remaining_cyclists()
            colls.append(float(m.total_collisions))
            cyc_colls.append(float(m.cyclist_collisions))
            av_pass.append(100.0 * float(m.av_passing_rate))
            cyc_pass.append(100.0 * float(m.cyclist_passing_rate))
            risk_rates.append(100.0 * float(m.av_cyclist_ttc_risk_rate))
            stop_times.append(float(m.av_mean_stop_time))
            av_speeds.append(float(m.av_mean_speed))
            blind_steps_per_ep.append(float(env._occluded_idm_blind_substeps))
            if math.isfinite(m.av_cyclist_min_ttc):
                min_cttc.append(float(m.av_cyclist_min_ttc))
            done_n = i + 1
            coll_so_far = sum(1 for c in colls if c > 0)
            bar.update(
                1,
                postfix=(
                    f"coll={coll_so_far} AVPass={sum(av_pass) / done_n:.1f}% "
                    f"blind={sum(blind_steps_per_ep) / done_n:.1f}/ep"
                ),
            )
    finally:
        bar.close(clear=True)
        env.close()

    return {
        "label": label,
        "scenario": cfg.get("scenario", {}).get("name", "unknown"),
        "control_mode": control_mode,
        "cyclist_los_occlusion": bool(cfg.get("observation", {}).get("cyclist_los_occlusion", False)),
        "episodes": episodes,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "collision_ep_pct": round(100.0 * sum(1 for c in colls if c > 0) / episodes, 2),
        "total_collisions": _mean_std(colls),
        "cyclist_collision_ep_pct": round(100.0 * sum(1 for c in cyc_colls if c > 0) / episodes, 2),
        "cyclist_collisions": _mean_std(cyc_colls),
        "av_passing_rate_pct": _mean_std(av_pass),
        "cyclist_passing_rate_pct": _mean_std(cyc_pass),
        "av_cyclist_min_ttc_s": _mean_std(min_cttc),
        "av_cyclist_ttc_risk_rate_pct": _mean_std(risk_rates),
        "av_mean_stop_time_s": _mean_std(stop_times),
        "av_mean_speed_mps": _mean_std(av_speeds),
        "blind_substeps_per_ep": _mean_std(blind_steps_per_ep),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Occluded-IDM 100-seed spike vs Oracle-IDM & Naive heuristic.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--backend", default="libsumo", choices=("libsumo", "traci"))
    parser.add_argument("--no-progress", dest="progress", action="store_false", default=True)
    args = parser.parse_args()

    runs: list[dict[str, Any]] = []
    for preset in ("utbm_easy_v2", "utbm_medium_v2", "utbm_hard_v2"):
        cfg = load_config(REPO_ROOT / f"configs/env/{preset}.yaml")
        for label, mode in (("Oracle-IDM", "idm"), ("Occluded-IDM", "occluded_idm")):
            res = _eval_mode(
                f"{preset}/{label}",
                cfg,
                mode=mode,
                episodes=args.episodes,
                backend=args.backend,
                show_progress=args.progress,
            )
            runs.append(res)
            print(
                f"[{res['label']} ({args.episodes}ep)] coll={res['collision_ep_pct']}%, "
                f"cyc_coll={res['cyclist_collision_ep_pct']}%, "
                f"AVPass={res['av_passing_rate_pct']['mean']}±{res['av_passing_rate_pct']['std']}%, "
                f"CycPass={res['cyclist_passing_rate_pct']['mean']}%, "
                f"CycMinTTC={res['av_cyclist_min_ttc_s']['mean']}s, "
                f"blind_substeps={res['blind_substeps_per_ep']['mean']}/ep"
            )

    # Sanity check: Occluded-IDM with cyclist_los_occlusion=False == Oracle-IDM on 20 Hard seeds
    cfg_hard = load_config(REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
    cfg_hard_oracle = copy.deepcopy(cfg_hard)
    cfg_hard_oracle["observation"]["cyclist_los_occlusion"] = False
    oracle_20 = _eval_mode(
        "utbm_hard_v2/Oracle-IDM-20",
        cfg_hard,
        mode="idm",
        episodes=20,
        backend=args.backend,
        show_progress=args.progress,
    )
    occ_sanity_20 = _eval_mode(
        "utbm_hard_v2/Occluded-IDM-OracleSanity-20",
        cfg_hard_oracle,
        mode="occluded_idm",
        episodes=20,
        backend=args.backend,
        show_progress=args.progress,
    )
    naive_30 = _eval_mode(
        "utbm_hard_v2/Naive-Obs-Discrete-IDM-30",
        cfg_hard,
        mode="naive_rl",
        episodes=30,
        backend=args.backend,
        show_progress=args.progress,
    )
    print(
        f"[OracleSanity 20ep] diff_avpass={abs(oracle_20['av_passing_rate_pct']['mean'] - occ_sanity_20['av_passing_rate_pct']['mean']):.4f}%, "
        f"blind={occ_sanity_20['blind_substeps_per_ep']['mean']}"
    )
    print(
        f"[Naive-Obs-Discrete-IDM 30ep] coll={naive_30['collision_ep_pct']}%, cyc_coll={naive_30['cyclist_collision_ep_pct']}%, "
        f"AVPass={naive_30['av_passing_rate_pct']['mean']}%"
    )

    oracle_sanity_pass = bool(
        occ_sanity_20["blind_substeps_per_ep"]["mean"] == 0.0
        and oracle_20["av_passing_rate_pct"] == occ_sanity_20["av_passing_rate_pct"]
        and oracle_20["collision_ep_pct"] == occ_sanity_20["collision_ep_pct"]
    )
    payload = {
        "spike": "occluded_idm",
        "oracle_sanity_pass": oracle_sanity_pass,
        "main_100ep_runs": runs,
        "diagnostic_checks": {
            "oracle_20": oracle_20,
            "occluded_idm_oracle_sanity_20": occ_sanity_20,
            "naive_obs_discrete_idm_30": naive_30,
        },
    }

    out_path = REPO_ROOT / "outputs/v2/spike_occluded_idm.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    doc_path = REPO_ROOT / "docs/audits/mdp_v2_occluded_idm_spike.json"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} and {doc_path} (oracle_sanity_pass={oracle_sanity_pass})")


if __name__ == "__main__":
    main()
