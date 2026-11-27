"""Gate G1 calibrated 100-seed occlusion exposure audit across Easy/Medium/Hard x 3 policies."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from marl_decision.baselines.idm_policy import IDMPolicy
from marl_decision.baselines.occluded_idm_policy import OccludedIDMPolicy
from marl_decision.baselines.random_policy import RandomPolicy
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import (
    VehicleState,
    compute_obb_ttc,
    is_forward_or_crossing_conflict,
)
from marl_decision.envs.visibility import (
    DEFAULT_LOS_MIN_VIS_RATIO,
    DEFAULT_LOS_NUM_RAYS,
    compute_cyclist_visibility,
    polar_sector_and_ring,
)
from marl_decision.utils.config import load_config
from marl_decision.utils.progress import ProgressBar

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mean_std(values: list[float], *, precision: int = 4) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), precision),
        "std": round(float(np.std(arr, ddof=0)), precision),
    }


def _right_hook_or_lateral_turn(ego: VehicleState, cyc: VehicleState) -> bool:
    """Return True if ego is turning/in-junction and cyclist lies in front/lateral/rear-right arc."""
    turning = bool(
        ego.is_in_junction
        or ego.next_turn_intent[0] > 0.5
        or ego.next_turn_intent[2] > 0.5
    )
    if not turning:
        return False
    rad = math.radians(float(ego.angle_deg))
    fx, fy = math.sin(rad), math.cos(rad)
    lx, ly = -fy, fx
    dx, dy = float(cyc.x) - float(ego.x), float(cyc.y) - float(ego.y)
    sr = polar_sector_and_ring(dx * fx + dy * fy, dx * lx + dy * ly, perception_range=60.0)
    if sr is None:
        return False
    _, s8 = sr
    return s8 in (1, 2, 5, 6, 7)


@dataclass
class _OccEventRecord:
    av_id: str
    cyc_id: str
    start_step: int
    end_step: int
    ever_visible_prior: bool
    steps_since_prior_vis: int | None
    occluder_slow_or_braking: bool = False
    min_dist_m: float = 999.0
    min_ttc_s: float = 5.0
    had_strict_risk_during: bool = False
    reappeared_step: int | None = None
    reveal_dist_m: float | None = None
    reveal_ttc_s: float | None = None
    had_strict_risk_within_3s: bool = False

    def is_risk_weighted(self) -> bool:
        return bool(self.had_strict_risk_during or self.had_strict_risk_within_3s)


@dataclass
class _PairTracker:
    ever_visible: bool = False
    last_visible_step: int | None = None
    active_run: _OccEventRecord | None = None
    finished_runs: list[_OccEventRecord] = field(default_factory=list)
    awaiting_reveal: _OccEventRecord | None = None


def _run_suite(
    preset_name: str,
    cfg_path: Path,
    *,
    policy_kind: str,
    num_episodes: int,
    seed_start: int = 0,
    backend: str = "libsumo",
    compute_sensitivity: bool = False,
    show_progress: bool = True,
) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    control_mode = policy_kind if policy_kind in ("idm", "occluded_idm") else "rl"
    env = AVCyclistParallelEnv(
        cfg,
        backend=backend,
        control_mode=control_mode,
        gui=False,
        repo_root=REPO_ROOT,
    )
    if policy_kind == "idm":
        policy: Any = IDMPolicy(env=env)
    elif policy_kind == "occluded_idm":
        policy = OccludedIDMPolicy(env=env)
    else:
        policy = RandomPolicy(num_actions=env.num_actions, seed=seed_start)

    r_range = float(env.obs_config.perception_range)
    cyc_vclass = env.obs_config.cyclist_vclass
    ttc_margin = float(env.obs_config.ttc_margin)
    ttc_horizon = float(env.obs_config.ttc_horizon)
    min_vis_ratio = float(env.obs_config.los_min_vis_ratio)
    num_rays = int(env.obs_config.los_num_rays)

    # Per-episode metric accumulators for mean +/- std
    ep_total_occ_counts: list[float] = []
    ep_risk_occ_counts: list[float] = []
    ep_nv1_risk_counts: list[float] = []
    ep_nv2_risk_counts: list[float] = []
    ep_nv3a_risk_counts: list[float] = []
    ep_nv3b_risk_counts: list[float] = []
    ep_rh_occ_pairs: list[float] = []
    ep_rh_vis_pairs: list[float] = []
    ep_oth_occ_pairs: list[float] = []
    ep_oth_vis_pairs: list[float] = []

    # Episode outcome accumulators
    ep_collisions: list[float] = []
    ep_cyc_collisions: list[float] = []
    ep_av_pass: list[float] = []
    ep_cyc_pass: list[float] = []
    ep_cyc_min_ttc: list[float] = []

    # Global step/event counters
    total_av_steps = 0
    total_pair_steps = 0
    occ_pair_steps = 0
    occ_with_primary = 0
    occ_in_top5 = 0
    occ_in_top6 = 0

    # Sensitivity counters (computed on request)
    sens_5ray_lt020_occ_steps = 0
    sens_1ray_occ_steps = 0

    # Kc=2,4,6 overflow & rear-right/lateral counters
    kc_raw_ov = {2: 0, 4: 0, 6: 0}
    kc_conf_ov = {2: 0, 4: 0, 6: 0}
    kc4_dropped_dir = {"front": 0, "right_and_rear_right": 0, "left_lateral": 0, "rear": 0}
    kc4_dropped_conf_dir = {"front": 0, "right_and_rear_right": 0, "left_lateral": 0, "rear": 0}
    kc4_rear_crowding_steps = 0

    # Aggregate event pool
    all_risk_events: list[tuple[_OccEventRecord, str]] = []  # (ev, nv_class)
    eps_with_any_occ = 0
    eps_with_risk_occ = 0

    t0 = time.perf_counter()
    bar = ProgressBar(
        total=num_episodes,
        desc=f"G1 {preset_name}/{policy_kind}",
        unit="ep",
        enabled=show_progress,
        leave=False,
    )
    try:
        for ep_idx in range(num_episodes):
            seed = seed_start + ep_idx
            policy.reset(seed=seed)
            obs, infos = env.reset(seed=seed)

            trackers: dict[tuple[str, str], _PairTracker] = {}
            collided_vids: set[str] = set()
            rh_occ_p = 0
            rh_vis_p = 0
            oth_occ_p = 0
            oth_vis_p = 0

            while env.agents:
                actions = policy.select_actions(obs, infos)
                obs, _, terms, truncs, infos = env.step(actions)
                snap = env._last_snapshot
                if snap is not None:
                    for col in snap.collisions:
                        if col.collider:
                            collided_vids.add(col.collider)
                        if col.victim:
                            collided_vids.add(col.victim)

                    motorized_all = tuple(v for v in snap.vehicles.values() if v.vclass != cyc_vclass)
                    cyclists_all = tuple(v for v in snap.vehicles.values() if v.vclass == cyc_vclass)
                    step_idx = env._step_count

                    for aid in snap.av_ids:
                        ego = snap.vehicles.get(aid)
                        if ego is None:
                            continue
                        total_av_steps += 1
                        m_other = tuple(v for v in motorized_all if v.veh_id != aid)
                        m_by_id = {v.veh_id: v for v in m_other}

                        veh_dists = []
                        for mv in m_other:
                            d = math.hypot(mv.x - ego.x, mv.y - ego.y)
                            if d <= r_range:
                                veh_dists.append((d, mv.veh_id))
                        veh_dists.sort(key=lambda x: (x[0], x[1]))
                        top5_ids = {vid for _, vid in veh_dists[:5]}
                        top6_ids = {vid for _, vid in veh_dists[:6]}

                        rad = math.radians(float(ego.angle_deg))
                        fx, fy = math.sin(rad), math.cos(rad)
                        lx, ly = -fy, fx

                        visible_cycs: list[tuple[float, str, VehicleState, float, bool, int]] = []

                        for cyc in cyclists_all:
                            dx, dy = float(cyc.x) - float(ego.x), float(cyc.y) - float(ego.y)
                            dist = math.hypot(dx, dy)
                            if dist > r_range:
                                continue
                            total_pair_steps += 1

                            vis = compute_cyclist_visibility(
                                ego,
                                cyc,
                                m_other,
                                perception_range=r_range,
                                cyclist_vclass=cyc_vclass,
                                min_vis_ratio=min_vis_ratio,
                                num_rays=num_rays,
                            )
                            if compute_sensitivity:
                                if vis.visible_rays == 0:
                                    sens_5ray_lt020_occ_steps += 1
                                vis1 = compute_cyclist_visibility(
                                    ego,
                                    cyc,
                                    m_other,
                                    perception_range=r_range,
                                    cyclist_vclass=cyc_vclass,
                                    min_vis_ratio=0.5,
                                    num_rays=1,
                                )
                                if not vis1.visible:
                                    sens_1ray_occ_steps += 1

                            ttc = compute_obb_ttc(ego, cyc, margin=ttc_margin, horizon=ttc_horizon)
                            is_conf = is_forward_or_crossing_conflict(ego, cyc)
                            is_rh = _right_hook_or_lateral_turn(ego, cyc)
                            strict_risk = bool(
                                float(ego.speed) > 1.0
                                and dist <= 35.0
                                and (ttc < 3.0 or is_conf or is_rh)
                            )

                            # 2x2 conflict matrix (steps where cyclist is in conflict or right-hook turn corridor)
                            if is_conf or is_rh or (dist <= 35.0 and ttc < 3.0):
                                if is_rh:
                                    if vis.visible:
                                        rh_vis_p += 1
                                    else:
                                        rh_occ_p += 1
                                else:
                                    if vis.visible:
                                        oth_vis_p += 1
                                    else:
                                        oth_occ_p += 1

                            sr = polar_sector_and_ring(
                                dx * fx + dy * fy, dx * lx + dy * ly, perception_range=r_range
                            )
                            s8 = sr[1] if sr is not None else 0

                            key = (aid, cyc.veh_id)
                            tr = trackers.setdefault(key, _PairTracker())

                            if vis.visible:
                                visible_cycs.append((dist, cyc.veh_id, cyc, ttc, is_conf, s8))
                                tr.ever_visible = True
                                tr.last_visible_step = step_idx
                                if tr.active_run is not None:
                                    run = tr.active_run
                                    run.reappeared_step = step_idx
                                    run.reveal_dist_m = dist
                                    run.reveal_ttc_s = ttc
                                    if strict_risk:
                                        run.had_strict_risk_within_3s = True
                                    tr.finished_runs.append(run)
                                    tr.awaiting_reveal = run
                                    tr.active_run = None
                                elif tr.awaiting_reveal is not None:
                                    prev = tr.awaiting_reveal
                                    if prev.reappeared_step is not None and (step_idx - prev.reappeared_step) <= 15:
                                        if strict_risk:
                                            prev.had_strict_risk_within_3s = True
                            else:
                                occ_pair_steps += 1
                                if vis.primary_occluder_id is not None:
                                    occ_with_primary += 1
                                    if vis.primary_occluder_id in top5_ids:
                                        occ_in_top5 += 1
                                    if vis.primary_occluder_id in top6_ids:
                                        occ_in_top6 += 1
                                occ_veh = m_by_id.get(vis.primary_occluder_id) if vis.primary_occluder_id else None
                                occ_braking = bool(
                                    occ_veh is not None and (occ_veh.speed < 3.0 or occ_veh.accel < -1.0)
                                )
                                if tr.active_run is None:
                                    prior_gap = (
                                        (step_idx - tr.last_visible_step)
                                        if tr.last_visible_step is not None
                                        else None
                                    )
                                    tr.active_run = _OccEventRecord(
                                        av_id=aid,
                                        cyc_id=cyc.veh_id,
                                        start_step=step_idx,
                                        end_step=step_idx,
                                        ever_visible_prior=tr.ever_visible,
                                        steps_since_prior_vis=prior_gap,
                                        occluder_slow_or_braking=occ_braking,
                                        min_dist_m=dist,
                                        min_ttc_s=ttc,
                                        had_strict_risk_during=strict_risk,
                                    )
                                    tr.awaiting_reveal = None
                                else:
                                    run = tr.active_run
                                    run.end_step = step_idx
                                    run.min_dist_m = min(run.min_dist_m, dist)
                                    run.min_ttc_s = min(run.min_ttc_s, ttc)
                                    if occ_braking:
                                        run.occluder_slow_or_braking = True
                                    if strict_risk:
                                        run.had_strict_risk_during = True

                        # Evaluate Kc = 2, 4, 6 & rear-right/lateral overflow diagnostics
                        n_vis = len(visible_cycs)
                        if n_vis > 2:
                            visible_cycs.sort(key=lambda item: (item[0], item[1]))
                            for k_cap in (2, 4, 6):
                                if n_vis > k_cap:
                                    kc_raw_ov[k_cap] += 1
                                    dropped = visible_cycs[k_cap:]
                                    if any((d_ttc < 3.0 or d_conf) for _, _, _, d_ttc, d_conf, _ in dropped):
                                        kc_conf_ov[k_cap] += 1
                            if n_vis > 4:
                                kept = visible_cycs[:4]
                                dropped4 = visible_cycs[4:]
                                has_nonconf_rear_kept = any(
                                    (s8 in (3, 4) and not k_conf) for _, _, _, _, k_conf, s8 in kept
                                )
                                dropped_actionable_near = False
                                for d_dist, _, _, d_ttc, d_conf, s8 in dropped4:
                                    if s8 in (7, 0, 1):
                                        dkey = "front"
                                    elif s8 in (5, 6):
                                        dkey = "right_and_rear_right"
                                    elif s8 == 2:
                                        dkey = "left_lateral"
                                    else:
                                        dkey = "rear"
                                    kc4_dropped_dir[dkey] += 1
                                    if d_ttc < 3.0 or d_conf:
                                        kc4_dropped_conf_dir[dkey] += 1
                                    if s8 in (0, 1, 2, 5, 6, 7) and d_dist <= 35.0:
                                        dropped_actionable_near = True
                                if has_nonconf_rear_kept and dropped_actionable_near:
                                    kc4_rear_crowding_steps += 1

                if all(terms.get(a, False) or truncs.get(a, False) for a in env.agents):
                    break

            ep_metrics = env.drain_remaining_cyclists()
            ep_collisions.append(float(ep_metrics.total_collisions))
            ep_cyc_collisions.append(float(ep_metrics.cyclist_collisions))
            ep_av_pass.append(100.0 * float(ep_metrics.av_passing_rate))
            ep_cyc_pass.append(100.0 * float(ep_metrics.cyclist_passing_rate))
            if math.isfinite(ep_metrics.av_cyclist_min_ttc):
                ep_cyc_min_ttc.append(float(ep_metrics.av_cyclist_min_ttc))

            for col in (env._last_snapshot.collisions if env._last_snapshot else ()):
                if col.collider:
                    collided_vids.add(col.collider)
                if col.victim:
                    collided_vids.add(col.victim)

            ep_runs: list[_OccEventRecord] = []
            for tr in trackers.values():
                ep_runs.extend(tr.finished_runs)
                if tr.active_run is not None:
                    ep_runs.append(tr.active_run)

            ep_risk_runs = [ev for ev in ep_runs if ev.is_risk_weighted()]
            ep_total_occ_counts.append(float(len(ep_runs)))
            ep_risk_occ_counts.append(float(len(ep_risk_runs)))
            if ep_runs:
                eps_with_any_occ += 1
            if ep_risk_runs:
                eps_with_risk_occ += 1

            ep_rh_occ_pairs.append(float(rh_occ_p))
            ep_rh_vis_pairs.append(float(rh_vis_p))
            ep_oth_occ_pairs.append(float(oth_occ_p))
            ep_oth_vis_pairs.append(float(oth_vis_p))

            nv1_ep = nv2_ep = nv3a_ep = nv3b_ep = 0
            for ev in ep_risk_runs:
                if ev.reappeared_step is not None:
                    nv_cls = "reappeared"
                elif ev.cyc_id in collided_vids or ev.av_id in collided_vids:
                    nv_cls = "nv3b_collision_terminated"
                    nv3b_ep += 1
                elif ep_metrics.av_timeout:
                    nv_cls = "nv3a_horizon_truncated"
                    nv3a_ep += 1
                elif not ev.ever_visible_prior:
                    nv_cls = "nv1_true_lifetime_blind"
                    nv1_ep += 1
                else:
                    nv_cls = "nv2_seen_prior_no_reappear"
                    nv2_ep += 1
                all_risk_events.append((ev, nv_cls))

            ep_nv1_risk_counts.append(float(nv1_ep))
            ep_nv2_risk_counts.append(float(nv2_ep))
            ep_nv3a_risk_counts.append(float(nv3a_ep))
            ep_nv3b_risk_counts.append(float(nv3b_ep))
            done_n = ep_idx + 1
            coll_so_far = sum(1 for c in ep_collisions if c > 0)
            bar.update(
                1,
                postfix=(
                    f"coll={coll_so_far} risk_occ={len(all_risk_events) / done_n:.2f}/ep"
                ),
            )
    finally:
        bar.close(clear=True)
        env.close()

    elapsed_s = time.perf_counter() - t0
    risk_evs = [ev for ev, _ in all_risk_events]
    n_risk = max(len(risk_evs), 1)
    durations_s = [(ev.end_step - ev.start_step + 1) * 0.2 for ev in risk_evs]
    rev_dists = [ev.reveal_dist_m for ev in risk_evs if ev.reveal_dist_m is not None]
    rev_ttcs = [ev.reveal_ttc_s for ev in risk_evs if ev.reveal_ttc_s is not None]

    vis_le_3s = sum(
        1 for ev in risk_evs if ev.reappeared_step is not None and (ev.reappeared_step - ev.end_step) <= 15
    )
    vis_gt_3s = sum(
        1 for ev in risk_evs if ev.reappeared_step is not None and (ev.reappeared_step - ev.end_step) > 15
    )
    nv1_cnt = sum(1 for _, c in all_risk_events if c == "nv1_true_lifetime_blind")
    nv2_cnt = sum(1 for _, c in all_risk_events if c == "nv2_seen_prior_no_reappear")
    nv2_w3 = sum(
        1
        for ev, c in all_risk_events
        if c == "nv2_seen_prior_no_reappear" and ev.steps_since_prior_vis is not None and ev.steps_since_prior_vis <= 15
    )
    nv3a_cnt = sum(1 for _, c in all_risk_events if c == "nv3a_horizon_truncated")
    nv3b_cnt = sum(1 for _, c in all_risk_events if c == "nv3b_collision_terminated")

    seen_w3_prior = sum(
        1 for ev in risk_evs if ev.steps_since_prior_vis is not None and ev.steps_since_prior_vis <= 15
    )
    seen_gt3_prior = sum(
        1 for ev in risk_evs if ev.steps_since_prior_vis is not None and ev.steps_since_prior_vis > 15
    )
    occ_braking_cnt = sum(1 for ev in risk_evs if ev.occluder_slow_or_braking)

    out: dict[str, Any] = {
        "preset": preset_name,
        "policy": policy_kind,
        "episodes": num_episodes,
        "seed_range": [seed_start, seed_start + num_episodes - 1],
        "elapsed_s": round(elapsed_s, 2),
        "safety_and_efficiency": {
            "collision_ep_rate_pct": round(100.0 * sum(1 for c in ep_collisions if c > 0) / num_episodes, 2),
            "total_collisions": _mean_std(ep_collisions),
            "cyclist_collision_ep_rate_pct": round(100.0 * sum(1 for c in ep_cyc_collisions if c > 0) / num_episodes, 2),
            "cyclist_collisions": _mean_std(ep_cyc_collisions),
            "av_passing_rate_pct": _mean_std(ep_av_pass),
            "cyclist_passing_rate_pct": _mean_std(ep_cyc_pass),
            "av_cyclist_min_ttc_s": _mean_std(ep_cyc_min_ttc),
        },
        "exposure": {
            "total_av_steps": total_av_steps,
            "total_in_range_pair_steps": total_pair_steps,
            "occluded_pair_steps": occ_pair_steps,
            "occluded_pair_pct": round(100.0 * occ_pair_steps / max(total_pair_steps, 1), 3),
            "episodes_with_any_occ_pct": round(100.0 * eps_with_any_occ / num_episodes, 2),
            "episodes_with_risk_occ_pct": round(100.0 * eps_with_risk_occ / num_episodes, 2),
            "total_occ_events_total": int(sum(ep_total_occ_counts)),
            "total_occ_events_per_ep": _mean_std(ep_total_occ_counts),
            "risk_weighted_occ_events_total": len(risk_evs),
            "risk_weighted_occ_events_per_ep": _mean_std(ep_risk_occ_counts),
            "duration_s": {
                **_mean_std(durations_s),
                "p50": round(float(np.percentile(durations_s, 50)), 2) if durations_s else 0.0,
                "p90": round(float(np.percentile(durations_s, 90)), 2) if durations_s else 0.0,
            },
            "reveal_dist_m": _mean_std(rev_dists),
            "reveal_ttc_s": _mean_std(rev_ttcs),
        },
        "cues_and_reappearance": {
            "seen_within_3s_prior_pct": round(100.0 * seen_w3_prior / n_risk, 2),
            "seen_gt_3s_prior_pct": round(100.0 * seen_gt3_prior / n_risk, 2),
            "never_seen_prior_pct": round(100.0 * (len(risk_evs) - seen_w3_prior - seen_gt3_prior) / n_risk, 2),
            "occluder_slow_or_braking_pct": round(100.0 * occ_braking_cnt / n_risk, 2),
            "reappear_vis_le_3s_count": vis_le_3s,
            "reappear_vis_le_3s_pct": round(100.0 * vis_le_3s / n_risk, 2),
            "reappear_vis_gt_3s_count": vis_gt_3s,
            "reappear_vis_gt_3s_pct": round(100.0 * vis_gt_3s / n_risk, 2),
        },
        "never_visible_3class": {
            "nv1_true_lifetime_blind_count": nv1_cnt,
            "nv1_pct": round(100.0 * nv1_cnt / n_risk, 2),
            "nv1_per_ep": _mean_std(ep_nv1_risk_counts),
            "nv2_seen_prior_no_reappear_count": nv2_cnt,
            "nv2_seen_within_3s_prior_subcount": nv2_w3,
            "nv2_pct": round(100.0 * nv2_cnt / n_risk, 2),
            "nv2_per_ep": _mean_std(ep_nv2_risk_counts),
            "nv3a_horizon_truncated_count": nv3a_cnt,
            "nv3a_pct": round(100.0 * nv3a_cnt / n_risk, 2),
            "nv3a_per_ep": _mean_std(ep_nv3a_risk_counts),
            "nv3b_collision_terminated_count": nv3b_cnt,
            "nv3b_pct": round(100.0 * nv3b_cnt / n_risk, 2),
            "nv3b_per_ep": _mean_std(ep_nv3b_risk_counts),
        },
        "slot_and_overflow_diagnostics": {
            "primary_occluder_in_top5_pct": round(100.0 * occ_in_top5 / max(occ_with_primary, 1), 2),
            "primary_occluder_in_top6_pct": round(100.0 * occ_in_top6 / max(occ_with_primary, 1), 2),
            "kc2_raw_overflow_pct": round(100.0 * kc_raw_ov[2] / max(total_av_steps, 1), 4),
            "kc2_conflict_overflow_pct": round(100.0 * kc_conf_ov[2] / max(total_av_steps, 1), 4),
            "kc4_raw_overflow_pct": round(100.0 * kc_raw_ov[4] / max(total_av_steps, 1), 4),
            "kc4_conflict_overflow_pct": round(100.0 * kc_conf_ov[4] / max(total_av_steps, 1), 4),
            "kc6_raw_overflow_pct": round(100.0 * kc_raw_ov[6] / max(total_av_steps, 1), 4),
            "kc6_conflict_overflow_pct": round(100.0 * kc_conf_ov[6] / max(total_av_steps, 1), 4),
            "kc4_dropped_direction_counts": kc4_dropped_dir,
            "kc4_dropped_conflict_direction_counts": kc4_dropped_conf_dir,
            "kc4_rear_crowding_actionable_steps": kc4_rear_crowding_steps,
            "kc4_rear_crowding_actionable_pct": round(100.0 * kc4_rear_crowding_steps / max(total_av_steps, 1), 4),
        },
        "conflict_visibility_2x2_pairs_per_ep": {
            "right_hook_or_lateral_turn_x_occluded": _mean_std(ep_rh_occ_pairs),
            "right_hook_or_lateral_turn_x_visible": _mean_std(ep_rh_vis_pairs),
            "other_conflict_x_occluded": _mean_std(ep_oth_occ_pairs),
            "other_conflict_x_visible": _mean_std(ep_oth_vis_pairs),
        },
    }
    if compute_sensitivity:
        out["los_threshold_sensitivity"] = {
            "5ray_lt_0.30_occ_pair_pct": out["exposure"]["occluded_pair_pct"],
            "5ray_lt_0.20_occ_pair_pct": round(100.0 * sens_5ray_lt020_occ_steps / max(total_pair_steps, 1), 3),
            "1ray_center_occ_pair_pct": round(100.0 * sens_1ray_occ_steps / max(total_pair_steps, 1), 3),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate G1 100-seed calibrated LOS occlusion audit.")
    parser.add_argument("--episodes", type=int, default=100, help="Seeds per tier x policy (default: 100).")
    parser.add_argument("--backend", default="libsumo", choices=("libsumo", "traci"))
    parser.add_argument("--no-progress", dest="progress", action="store_false", default=True)
    args = parser.parse_args()

    tiers = [
        ("utbm_easy_v2", REPO_ROOT / "configs/env/utbm_easy_v2.yaml"),
        ("utbm_medium_v2", REPO_ROOT / "configs/env/utbm_medium_v2.yaml"),
        ("utbm_hard_v2", REPO_ROOT / "configs/env/utbm_hard_v2.yaml"),
    ]
    policies = ("idm", "occluded_idm", "random")

    results: list[dict[str, Any]] = []
    for preset_name, cfg_path in tiers:
        for policy_kind in policies:
            res = _run_suite(
                preset_name,
                cfg_path,
                policy_kind=policy_kind,
                num_episodes=args.episodes,
                seed_start=0,
                backend=args.backend,
                compute_sensitivity=(preset_name == "utbm_hard_v2" and policy_kind == "idm"),
                show_progress=args.progress,
            )
            results.append(res)
            ro = res["exposure"]["risk_weighted_occ_events_per_ep"]
            nv = res["never_visible_3class"]
            slot = res["slot_and_overflow_diagnostics"]
            se = res["safety_and_efficiency"]
            print(
                f"[{preset_name}/{policy_kind} ({args.episodes}ep)] "
                f"coll={se['collision_ep_rate_pct']}%, AVPass={se['av_passing_rate_pct']['mean']}%, "
                f"risk_occ={ro['mean']}±{ro['std']}/ep (ep%={res['exposure']['episodes_with_risk_occ_pct']}%), "
                f"NV(1/2/3a/3b)={nv['nv1_true_lifetime_blind_count']}/{nv['nv2_seen_prior_no_reappear_count']}/"
                f"{nv['nv3a_horizon_truncated_count']}/{nv['nv3b_collision_terminated_count']}, "
                f"Kc4_conf_ov={slot['kc4_conflict_overflow_pct']}%, Top5={slot['primary_occluder_in_top5_pct']}%"
            )

    by_key = {(r["preset"], r["policy"]): r for r in results}
    e_idm = by_key[("utbm_easy_v2", "idm")]
    m_idm = by_key[("utbm_medium_v2", "idm")]
    h_idm = by_key[("utbm_hard_v2", "idm")]

    e_r = e_idm["exposure"]["risk_weighted_occ_events_per_ep"]["mean"]
    m_r = m_idm["exposure"]["risk_weighted_occ_events_per_ep"]["mean"]
    h_r = h_idm["exposure"]["risk_weighted_occ_events_per_ep"]["mean"]

    tier_checks = {
        "utbm_easy_v2": bool(
            e_r >= 0.5
            and e_idm["exposure"]["episodes_with_risk_occ_pct"] >= 35.0
            and e_idm["slot_and_overflow_diagnostics"]["kc4_conflict_overflow_pct"] <= 0.10
            and e_idm["slot_and_overflow_diagnostics"]["primary_occluder_in_top5_pct"] >= 90.0
            and e_idm["safety_and_efficiency"]["collision_ep_rate_pct"] == 0.0
            and (e_idm["never_visible_3class"]["nv1_true_lifetime_blind_count"] + e_idm["never_visible_3class"]["nv2_seen_prior_no_reappear_count"]) > 0
        ),
        "utbm_medium_v2": bool(
            m_r >= 3.0
            and m_r > e_r
            and m_idm["exposure"]["episodes_with_risk_occ_pct"] >= 85.0
            and m_idm["slot_and_overflow_diagnostics"]["kc4_conflict_overflow_pct"] <= 0.50
            and m_idm["slot_and_overflow_diagnostics"]["primary_occluder_in_top5_pct"] >= 85.0
            and m_idm["safety_and_efficiency"]["collision_ep_rate_pct"] == 0.0
            and m_idm["never_visible_3class"]["nv1_true_lifetime_blind_count"] > 0
            and m_idm["never_visible_3class"]["nv2_seen_prior_no_reappear_count"] > 0
        ),
        "utbm_hard_v2": bool(
            h_r >= 10.0
            and h_r > m_r
            and h_idm["exposure"]["episodes_with_risk_occ_pct"] >= 95.0
            and h_idm["slot_and_overflow_diagnostics"]["kc4_conflict_overflow_pct"] <= 1.00
            and h_idm["slot_and_overflow_diagnostics"]["primary_occluder_in_top5_pct"] >= 85.0
            and h_idm["safety_and_efficiency"]["collision_ep_rate_pct"] == 0.0
            and h_idm["never_visible_3class"]["nv1_true_lifetime_blind_count"] > 0
            and h_idm["never_visible_3class"]["nv2_seen_prior_no_reappear_count"] > 0
        ),
    }
    gate_g1_pass = all(tier_checks.values())

    payload = {
        "gate": "G1",
        "los_contract": {
            "num_rays": DEFAULT_LOS_NUM_RAYS,
            "min_vis_ratio": DEFAULT_LOS_MIN_VIS_RATIO,
        },
        "tier_checks": tier_checks,
        "gate_g1_pass": gate_g1_pass,
        "suites": results,
    }

    out_path = REPO_ROOT / "outputs/v2/audit_occlusion_exposure.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    audit_doc_path = REPO_ROOT / "docs/audits/mdp_v2_exposure_audit.json"
    audit_doc_path.parent.mkdir(parents=True, exist_ok=True)
    audit_doc_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Gate G1 PASS={gate_g1_pass} (tiers={tier_checks}) -> {out_path} & {audit_doc_path}")
    if not gate_g1_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
