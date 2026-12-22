#!/usr/bin/env python3
"""Render 4 publication-grade top-down comparison GIFs (Ours vs MAPPO vs IPPO vs Occluded-IDM)
on the exact same UTBM SUMO traffic seed.

Outputs:
  outputs/demos/compare_s<seed>/
    01_ours_s<seed>.gif
    02_mappo_s<seed>.gif
    03_ippo_s<seed>.gif
    04_idm_s<seed>.gif
"""

from __future__ import annotations

import argparse
import io
import math
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyBboxPatch
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from marl_decision.algos.ppo import CheckpointPolicy
from marl_decision.baselines.occluded_idm_policy import OccludedIDMPolicy
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.utils.config import load_config


def _parse_shape(shape_str: str) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for tok in shape_str.strip().split():
        parts = tok.split(",")
        if len(parts) >= 2:
            pts.append((float(parts[0]), float(parts[1])))
    return pts


def _in_box(pts: list[tuple[float, float]], xlim: tuple[float, float], ylim: tuple[float, float], pad: float = 30.0) -> bool:
    for x, y in pts:
        if (xlim[0] - pad) <= x <= (xlim[1] + pad) and (ylim[0] - pad) <= y <= (ylim[1] + pad):
            return True
    return False


def _load_net_geometry(net_xml: Path, xlim: tuple[float, float], ylim: tuple[float, float]) -> dict[str, Any]:
    tree = ET.parse(net_xml)
    root = tree.getroot()
    motor_lanes: list[tuple[list[tuple[float, float]], float]] = []
    bike_lanes: list[tuple[list[tuple[float, float]], float]] = []
    crosswalk_lanes: list[list[tuple[float, float]]] = []
    junction_polys: list[list[tuple[float, float]]] = []

    for junc in root.findall("junction"):
        if junc.get("type", "") == "internal" or not junc.get("shape", ""):
            continue
        pts = _parse_shape(junc.get("shape", ""))
        if len(pts) >= 3 and _in_box(pts, xlim, ylim):
            junction_polys.append(pts)

    for edge in root.findall("edge"):
        func = edge.get("function", "")
        if func == "crossing":
            for lane in edge.findall("lane"):
                pts = _parse_shape(lane.get("shape", ""))
                if len(pts) >= 2 and _in_box(pts, xlim, ylim):
                    crosswalk_lanes.append(pts)
            continue
        if func == "internal":
            continue
        for lane in edge.findall("lane"):
            pts = _parse_shape(lane.get("shape", ""))
            if len(pts) < 2 or not _in_box(pts, xlim, ylim):
                continue
            allow = set(lane.get("allow", "").split())
            disallow = set(lane.get("disallow", "").split())
            width = float(lane.get("width", "3.2"))
            is_bike_only = ("bicycle" in allow and "passenger" not in allow) or (
                not allow and "passenger" in disallow and "bicycle" not in disallow and "all" not in disallow
            )
            is_ped_only = (allow == {"pedestrian"}) or (
                "pedestrian" in allow and "passenger" not in allow and "bicycle" not in allow
            )
            if is_ped_only:
                continue
            if is_bike_only:
                bike_lanes.append((pts, width))
            else:
                motor_lanes.append((pts, width))

    return {
        "motor_lanes": motor_lanes,
        "bike_lanes": bike_lanes,
        "crosswalk_lanes": crosswalk_lanes,
        "junction_polys": junction_polys,
    }


def _lane_poly(pts: list[tuple[float, float]], width: float) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    half = 0.5 * width
    left: list[np.ndarray] = []
    right: list[np.ndarray] = []
    n = len(arr)
    for i in range(n):
        if i == 0:
            t = arr[1] - arr[0]
        elif i == n - 1:
            t = arr[-1] - arr[-2]
        else:
            t = arr[i + 1] - arr[i - 1]
        norm = float(np.hypot(t[0], t[1]))
        if norm < 1e-6:
            normal = np.array([0.0, 1.0])
        else:
            normal = np.array([-t[1] / norm, t[0] / norm])
        left.append(arr[i] + half * normal)
        right.append(arr[i] - half * normal)
    return np.vstack([left, right[::-1]])


def _veh_corners(x: float, y: float, angle_deg: float, length: float, width: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    fx, fy = math.sin(rad), math.cos(rad)
    lx, ly = -fy, fx
    hl, hw = 0.5 * length, 0.5 * width
    return np.array(
        [
            [x + hl * fx + hw * lx, y + hl * fy + hw * ly],
            [x + hl * fx - hw * lx, y + hl * fy - hw * ly],
            [x - hl * fx - hw * lx, y - hl * fy - hw * ly],
            [x - hl * fx + hw * lx, y - hl * fy + hw * ly],
        ],
        dtype=np.float64,
    )


def _windshield_corners(x: float, y: float, angle_deg: float, length: float, width: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    fx, fy = math.sin(rad), math.cos(rad)
    lx, ly = -fy, fx
    f1, f2 = 0.38 * length, 0.12 * length
    hw = 0.38 * width
    return np.array(
        [
            [x + f1 * fx + hw * lx, y + f1 * fy + hw * ly],
            [x + f1 * fx - hw * lx, y + f1 * fy - hw * ly],
            [x + f2 * fx - hw * lx, y + f2 * fy - hw * ly],
            [x + f2 * fx + hw * lx, y + f2 * fy + hw * ly],
        ],
        dtype=np.float64,
    )


def _collect_episode_frames(
    *,
    env_cfg: dict[str, Any],
    control_mode: str,
    ckpt_path: Path | None,
    seed: int,
    t_start: float,
    t_end: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg = dict(env_cfg)
    cfg["sim"] = dict(env_cfg.get("sim", {}))
    cfg["sim"]["backend"] = "libsumo"
    cfg["sim"]["gui"] = False

    env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode=control_mode)
    if control_mode == "rl":
        assert ckpt_path is not None
        policy: Any = CheckpointPolicy.from_path(ckpt_path, stochastic=False)
    else:
        policy = OccludedIDMPolicy(env=env, num_actions=env.num_actions, seed=seed)
    policy.configure_env(env)
    policy.reset(seed=seed)
    obs, infos = env.reset(seed=seed)

    frames: list[dict[str, Any]] = []
    cum_cycc = 0
    sticky_colls: list[dict[str, Any]] = []
    sh_intervened_total = 0
    sh_active_total = 0

    while env.agents:
        shield_active_avs: set[str] = set()
        actions: dict[str, int] = {}
        if control_mode == "rl":
            for aid, a_obs in obs.items():
                info = infos.get(aid, {})
                active = bool(info.get("active", True))
                rec = policy.explain_step(
                    a_obs,
                    info.get("action_mask"),
                    shield_obs=info.get("shield_obs"),
                    m2=info.get("m2"),
                    cyclist_evidence=info.get("cyclist_evidence"),
                    snapshot_time=info.get("snapshot_time"),
                    agent_id=aid,
                    active=active,
                    action_names=env.action_names,
                )
                actions[aid] = int(rec["action"])
                if active:
                    sh_active_total += 1
                    if bool(rec.get("shield_intervened", False)):
                        shield_active_avs.add(aid)
                        sh_intervened_total += 1
        else:
            for aid, a_obs in obs.items():
                info = infos.get(aid, {})
                actions[aid] = int(policy.select_action(a_obs, info.get("action_mask")))

        obs, _, _, _, infos = env.step(actions)
        snap = env._last_snapshot
        if snap is None:
            continue

        new_cycc = int(env.get_episode_metrics().collision_pair_counts.get("av_cyclist", 0))
        if new_cycc > cum_cycc:
            added = False
            for c in snap.collisions:
                if c.collider_vclass == "bicycle" or c.victim_vclass == "bicycle":
                    if c.collider.startswith("av_") or c.victim.startswith("av_"):
                        v = snap.vehicles.get(c.collider) or snap.vehicles.get(c.victim)
                        if v is not None:
                            sticky_colls.append(
                                {
                                    "x": float(v.x),
                                    "y": float(v.y),
                                    "t": float(snap.sim_time),
                                    "pair": f"{c.collider} <-> {c.victim}",
                                }
                            )
                            added = True
            if not added:
                # Collision occurred on substep 1 of the 0.2s RL step; locate closest AV-cyclist pair
                best = (999.0, "", "", 0.0, 0.0)
                for v1 in snap.vehicles.values():
                    if not v1.is_av:
                        continue
                    for v2 in snap.vehicles.values():
                        if v2.vclass != "bicycle":
                            continue
                        d = math.hypot(v1.x - v2.x, v1.y - v2.y)
                        if d < best[0]:
                            best = (d, v1.veh_id, v2.veh_id, float(v1.x), float(v1.y))
                if best[1]:
                    sticky_colls.append(
                        {
                            "x": best[3],
                            "y": best[4],
                            "t": float(snap.sim_time),
                            "pair": f"{best[1]} <-> {best[2]}",
                        }
                    )
            cum_cycc = new_cycc

        if t_start <= snap.sim_time <= t_end:
            vehs = []
            for vid, v in snap.vehicles.items():
                vehs.append(
                    {
                        "id": vid,
                        "x": float(v.x),
                        "y": float(v.y),
                        "angle": float(v.angle_deg),
                        "speed": float(v.speed),
                        "length": float(getattr(v, "length", 4.5 if v.vclass != "bicycle" else 1.8)),
                        "width": float(getattr(v, "width", 1.85 if v.vclass != "bicycle" else 0.75)),
                        "vclass": str(v.vclass),
                        "is_av": bool(v.is_av),
                        "shielded": vid in shield_active_avs,
                    }
                )
            frames.append(
                {
                    "t": float(snap.sim_time),
                    "vehicles": vehs,
                    "cum_cycc": int(cum_cycc),
                    "sticky_colls": list(sticky_colls),
                }
            )

    metrics = env.get_episode_metrics().to_dict()
    metrics["measured_shield_rate_pct"] = (
        100.0 * sh_intervened_total / max(1, sh_active_total)
        if control_mode == "rl"
        else 0.0
    )
    env.close()
    return frames, metrics


def _render_gif(
    *,
    frames: list[dict[str, Any]],
    metrics: dict[str, Any],
    geom: dict[str, Any],
    title: str,
    subtitle: str,
    accent_color: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    focus_av: str,
    focus_bike: str,
    out_gif: Path,
    frame_duration_ms: int = 120,
) -> None:
    pil_frames: list[Image.Image] = []
    ep_pass = 100.0 * float(metrics.get("av_passing_rate", 0.0))
    ep_drac = float(metrics.get("av_cyclist_max_drac", 0.0))
    ep_sh = float(metrics.get("measured_shield_rate_pct", 100.0 * float(metrics.get("shield_intervention_rate", 0.0))))
    ep_cycc = int(metrics.get("collision_pair_counts", {}).get("av_cyclist", 0))

    fig, ax = plt.subplots(figsize=(6.4, 6.2), dpi=120)
    fig.patch.set_facecolor("#F5F7F4")

    for fidx, fr in enumerate(frames):
        ax.clear()
        ax.set_facecolor("#E6ECE3")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.0)

        # Draw road network
        for pts in geom["junction_polys"]:
            ax.add_patch(Polygon(pts, closed=True, facecolor="#363D49", edgecolor="#2B313B", linewidth=0.8, zorder=1))
        for pts, w in geom["motor_lanes"]:
            ax.add_patch(Polygon(_lane_poly(pts, w), closed=True, facecolor="#3D4553", edgecolor="#4B5566", linewidth=0.4, zorder=2))
        for pts, w in geom["bike_lanes"]:
            ax.add_patch(Polygon(_lane_poly(pts, max(w, 1.5)), closed=True, facecolor="#C45341", edgecolor="#9E3B2B", linewidth=0.5, zorder=3))
        for pts in geom["crosswalk_lanes"]:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, color="#E2E8F0", linewidth=2.4, linestyle=(0, (2.2, 2.2)), alpha=0.85, zorder=4)

        # Draw vehicles
        for v in fr["vehicles"]:
            x, y = v["x"], v["y"]
            if not (xlim[0] - 8 <= x <= xlim[1] + 8 and ylim[0] - 8 <= y <= ylim[1] + 8):
                continue
            if v["vclass"] == "bicycle":
                is_focus = v["id"] == focus_bike
                corners = _veh_corners(x, y, v["angle"], max(v["length"], 2.2), max(v["width"], 1.15))
                fc = "#10B981" if not is_focus else "#FACC15"
                ec = "#064E3B" if not is_focus else "#B91C1C"
                ax.add_patch(Polygon(corners, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.6 if is_focus else 1.0, zorder=8))
                if is_focus:
                    ax.text(
                        x + 2.0,
                        y + 2.0,
                        f"{v['id']} ({v['speed']:.1f}m/s)",
                        fontsize=7.5,
                        fontweight="bold",
                        color="#111827",
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEF08A", edgecolor="#B91C1C", linewidth=0.8, alpha=0.92),
                        zorder=12,
                    )
            elif v["is_av"]:
                is_focus = v["id"] == focus_av
                corners = _veh_corners(x, y, v["angle"], v["length"], v["width"])
                ws = _windshield_corners(x, y, v["angle"], v["length"], v["width"])
                if v["shielded"]:
                    ax.add_patch(
                        Circle((x, y), radius=4.0, facecolor="#F59E0B", edgecolor="#D97706", alpha=0.28, linewidth=1.4, zorder=6)
                    )
                fc = "#2563EB" if not is_focus else "#0EA5E9"
                ec = "#F59E0B" if v["shielded"] else ("#FFFFFF" if is_focus else "#1E3A8A")
                lw = 2.0 if (v["shielded"] or is_focus) else 1.0
                ax.add_patch(Polygon(corners, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=7))
                ax.add_patch(Polygon(ws, closed=True, facecolor="#DBEAFE", edgecolor="none", zorder=7.5))
                if is_focus:
                    tag = f"{v['id']} {v['speed']:.1f}m/s" + (" [SHIELD]" if v["shielded"] else "")
                    ax.text(
                        x - 2.0,
                        y - 4.2,
                        tag,
                        fontsize=7.5,
                        fontweight="bold",
                        color="#FFFFFF",
                        ha="center",
                        bbox=dict(
                            boxstyle="round,pad=0.2",
                            facecolor="#D97706" if v["shielded"] else "#0369A1",
                            edgecolor="#FFFFFF",
                            linewidth=0.8,
                            alpha=0.92,
                        ),
                        zorder=12,
                    )
            else:
                corners = _veh_corners(x, y, v["angle"], v["length"], v["width"])
                ws = _windshield_corners(x, y, v["angle"], v["length"], v["width"])
                ax.add_patch(Polygon(corners, closed=True, facecolor="#94A3B8", edgecolor="#475569", linewidth=0.8, zorder=6))
                ax.add_patch(Polygon(ws, closed=True, facecolor="#E2E8F0", edgecolor="none", zorder=6.5))

        # Highlight any AV-cyclist collision with pulsing red shockwave
        for col in fr["sticky_colls"]:
            dt_col = fr["t"] - col["t"]
            if 0.0 <= dt_col <= 5.0:
                pulse = 3.5 + 3.0 * ((fidx % 5) / 4.0)
                ax.add_patch(Circle((col["x"], col["y"]), radius=pulse, facecolor="#EF4444", edgecolor="#DC2626", alpha=0.35, linewidth=2.0, zorder=13))
                ax.add_patch(Circle((col["x"], col["y"]), radius=2.2, facecolor="#DC2626", edgecolor="#FFFFFF", alpha=0.9, linewidth=1.2, zorder=14))
                ax.text(
                    col["x"],
                    col["y"] + 6.5,
                    f"COLLISION! ({col['pair']})",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#FFFFFF",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="#DC2626", edgecolor="#FFFFFF", linewidth=1.2),
                    zorder=15,
                )

        # Header HUD
        has_coll = fr["cum_cycc"] > 0
        status_txt = f"COLLISION ({fr['cum_cycc']})" if has_coll else "SAFE (0 Collisions)"
        status_bg = "#DC2626" if has_coll else "#059669"

        ax.set_title(
            f"{title}\n{subtitle}",
            fontsize=9.8,
            fontweight="bold",
            color="#0F172A",
            loc="left",
            pad=7,
        )
        # Top-right live status pill cleanly placed inside the map canvas (zero overlap with title)
        ax.text(
            0.98,
            0.975,
            f"t = {fr['t']:4.1f}s  |  {status_txt}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.32", facecolor=status_bg, edgecolor="#FFFFFF", linewidth=0.9, alpha=0.95),
            zorder=20,
        )
        # Bottom episode metrics + compact legend bar
        footer = (
            f"Ep Summary: CycC={ep_cycc}  |  Peak DRAC={ep_drac:.2f} m/s²  |  AVPass={ep_pass:.1f}%  |  Shield={ep_sh:.1f}%\n"
            f"Blue=AV (Cyan={focus_av}, Orange Halo=Shield)   Gray=HDV   Green/Yellow=Cyclist ({focus_bike})   Red=Bike Lane"
        )
        ax.text(
            0.5,
            -0.018,
            footer,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.3,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.8),
        )

        fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.09)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=115)
        buf.seek(0)
        img = Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
        pil_frames.append(img)
        buf.close()

    plt.close(fig)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    durations = [frame_duration_ms] * len(pil_frames)
    if durations:
        durations[-1] = 1200  # pause briefly on final frame
    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"[SAVED] {out_gif} ({len(pil_frames)} frames, {out_gif.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 4 comparison GIFs (Ours, MAPPO, IPPO, Occluded-IDM).")
    parser.add_argument("--seed", type=int, default=2055)
    parser.add_argument("--env-config", type=Path, default=REPO_ROOT / "configs/env/utbm_hard_v2.yaml")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/demos/compare_s2055")
    parser.add_argument("--t-start", type=float, default=15.0)
    parser.add_argument("--t-end", type=float, default=42.0)
    parser.add_argument("--duration-ms", type=int, default=120)
    parser.add_argument("--xlim", type=float, nargs=2, default=[1003.0, 1099.0])
    parser.add_argument("--ylim", type=float, nargs=2, default=[5076.0, 5164.0])
    parser.add_argument("--focus-av", type=str, default="av_3")
    parser.add_argument("--focus-bike", type=str, default="bike_1")
    args = parser.parse_args()

    env_cfg = load_config(args.env_config)
    env_name = str(env_cfg.get("scenario", {}).get("name", args.env_config.stem))
    net_xml = REPO_ROOT / env_cfg["sim"]["net_file"]
    xlim = (float(args.xlim[0]), float(args.xlim[1]))
    ylim = (float(args.ylim[0]), float(args.ylim[1]))
    geom = _load_net_geometry(net_xml, xlim, ylim)

    runs_root = REPO_ROOT / "outputs/runs/exp1213_confirm"
    specs = [
        (
            f"01_ours_s{args.seed}.gif",
            "rl",
            runs_root / "ours_s0/best_model.pt",
            "Ours (MAPPO + Belief + Conformal Shield)",
            f"exp1213_confirm ours_s0  |  {env_name}  |  seed={args.seed}",
            "#059669",
        ),
        (
            f"02_mappo_s{args.seed}.gif",
            "rl",
            runs_root / "mappo_entity_gru_s2/best_model.pt",
            "MAPPO-EntityAttn-GRU (Unshielded Best Seed)",
            f"exp1213_confirm mappo_entity_gru_s2  |  {env_name}  |  seed={args.seed}",
            "#DC2626",
        ),
        (
            f"03_ippo_s{args.seed}.gif",
            "rl",
            runs_root / "ippo_s1/best_model.pt",
            "IPPO (Independent PPO Best Seed)",
            f"exp1213_confirm ippo_s1  |  {env_name}  |  seed={args.seed}",
            "#DC2626",
        ),
        (
            f"04_idm_s{args.seed}.gif",
            "occluded_idm",
            None,
            "Occluded-IDM (LOS-Blind Rule Baseline)",
            f"SUMO Occluded-IDM  |  {env_name}  |  seed={args.seed}",
            "#D97706",
        ),
    ]

    for fname, mode, ckpt, title, subtitle, color in specs:
        print(f"=== Running {title} ({env_name}, seed={args.seed}) ===")
        frames, metrics = _collect_episode_frames(
            env_cfg=env_cfg,
            control_mode=mode,
            ckpt_path=ckpt,
            seed=args.seed,
            t_start=args.t_start,
            t_end=args.t_end,
        )
        _render_gif(
            frames=frames,
            metrics=metrics,
            geom=geom,
            title=title,
            subtitle=subtitle,
            accent_color=color,
            xlim=xlim,
            ylim=ylim,
            focus_av=args.focus_av,
            focus_bike=args.focus_bike,
            out_gif=args.out_dir / fname,
            frame_duration_ms=args.duration_ms,
        )


if __name__ == "__main__":
    main()
