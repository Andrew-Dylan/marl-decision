#!/usr/bin/env python3
"""Render Figure 3: Four-Frame Ante-Hoc Causal Counterfactual (exp1208_3seed, seed=2098, av_5 vs bike_2).

Reads repo-relative XAI traces exported from exp1208_3seed checkpoints:
  - outputs/xai/xai_ours_v2_s2098.json  (exp1208_3seed/ours_s1000)
  - outputs/xai/xai_mappo_v2_s2098.json (exp1208_3seed/mappo_entity_gru_s1000)

Outputs:
  - docs/figures/fig3_causal_counterfactual.pdf (pure vector PDF for LaTeX)
  - docs/figures/fig3_causal_counterfactual.png (260 DPI preview)
"""

from __future__ import annotations

import json
import math
import pathlib
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np


repo_root = pathlib.Path(__file__).resolve().parents[1]
xai_dir = repo_root / "outputs" / "xai"
net_xml = repo_root / "maps" / "utbm" / "utbm_2int.net.xml"
out_png = repo_root / "docs" / "figures" / "fig3_causal_counterfactual.png"
out_pdf = repo_root / "docs" / "figures" / "fig3_causal_counterfactual.pdf"

ours_raw = json.loads((xai_dir / "xai_ours_v2_s2098.json").read_text())["frames"]
mappo_raw = json.loads((xai_dir / "xai_mappo_v2_s2098.json").read_text())["frames"]

ours_av5 = {f["step"]: f for f in ours_raw if f["agent_id"] == "av_5"}
mappo_av5 = {f["step"]: f for f in mappo_raw if f["agent_id"] == "av_5"}

# Viewport per panel: panels (a)-(c) focus on the junction & occlusion corridor;
# panel (d) shifts east to capture the eastbound exit corridor where MAPPO collides at 40.4 s.
VIEWPORTS = [
    ((1026, 1084), (5098, 5152)),
    ((1026, 1084), (5098, 5152)),
    ((1034, 1094), (5100, 5154)),
    ((1062, 1122), (5102, 5156)),
]


def parse_shape(shape_str: str) -> list[tuple[float, float]]:
    pts = []
    for tok in shape_str.strip().split():
        parts = tok.split(",")
        if len(parts) >= 2:
            pts.append((float(parts[0]), float(parts[1])))
    return pts


def in_global_box(pts: list[tuple[float, float]]) -> bool:
    for x, y in pts:
        if 995 <= x <= 1155 and 5070 <= y <= 5185:
            return True
    return False


tree = ET.parse(net_xml)
root = tree.getroot()
motor_lanes = []
bike_lanes = []
crosswalk_lanes = []
junction_polys = []

for junc in root.findall("junction"):
    if junc.get("type", "") == "internal" or not junc.get("shape", ""):
        continue
    pts = parse_shape(junc.get("shape", ""))
    if len(pts) >= 3 and in_global_box(pts):
        junction_polys.append(pts)

for edge in root.findall("edge"):
    func = edge.get("function", "")
    if func == "crossing":
        for lane in edge.findall("lane"):
            pts = parse_shape(lane.get("shape", ""))
            if len(pts) >= 2 and in_global_box(pts):
                crosswalk_lanes.append(pts)
        continue
    if func == "internal":
        continue
    for lane in edge.findall("lane"):
        pts = parse_shape(lane.get("shape", ""))
        if len(pts) < 2 or not in_global_box(pts):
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


SECTORS_18 = (0, 1, 2, 5, 6, 7)
R_EDGES = (0.0, 1.0, 2.0, 3.0)


def cell_region(ring_idx: int, s8: int) -> str:
    if ring_idx == 2:
        return "far_ring"
    if s8 in (7, 0, 1):
        return "front_near" if ring_idx == 0 else "front_mid"
    return "right_hook_lateral"


def draw_vehicle_box(
    ax,
    x: float,
    y: float,
    angle_deg: float,
    speed_mps: float = 0.0,
    length: float = 4.5,
    width: float = 2.0,
    fc: str = "#1F77B4",
    ec: str = "#0B3C5D",
    lw: float = 1.5,
    ls: str = "-",
    alpha: float = 0.95,
    zorder: float = 7.0,
) -> None:
    rad = math.radians(angle_deg)
    fx, fy = math.sin(rad), math.cos(rad)
    rx, ry = fy, -fx
    hl, hw = length * 0.5, width * 0.5
    corners = [
        (x + hl * fx + hw * rx, y + hl * fy + hw * ry),
        (x + hl * fx - hw * rx, y + hl * fy - hw * ry),
        (x - hl * fx - hw * rx, y - hl * fy - hw * ry),
        (x - hl * fx + hw * rx, y - hl * fy + hw * ry),
    ]
    poly = patches.Polygon(
        corners,
        closed=True,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(poly)
    arrow_len = max(2.2, min(12.5, speed_mps * 1.15)) if speed_mps >= 0.8 else 2.2
    ax.annotate(
        "",
        xy=(x + (hl + arrow_len) * fx, y + (hl + arrow_len) * fy),
        xytext=(x + hl * fx, y + hl * fy),
        arrowprops=dict(
            arrowstyle="-|>",
            color=ec,
            lw=1.8 if speed_mps >= 2.0 else 1.2,
            ls=ls,
            mutation_scale=10,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder + 0.5,
    )


def draw_occlusion_cone(ax, ex: float, ey: float, ox: float, oy: float, half_w: float = 1.9, length: float = 26.0) -> None:
    vx, vy = ox - ex, oy - ey
    d = math.hypot(vx, vy)
    if d < 1e-3:
        return
    px, py = -vy / d, vx / d
    p1 = (ox + half_w * px, oy + half_w * py)
    p2 = (ox - half_w * px, oy - half_w * py)
    d1 = math.hypot(p1[0] - ex, p1[1] - ey)
    d2 = math.hypot(p2[0] - ex, p2[1] - ey)
    q1 = (ex + (p1[0] - ex) / d1 * (d + length), ey + (p1[1] - ey) / d1 * (d + length))
    q2 = (ex + (p2[0] - ex) / d2 * (d + length), ey + (p2[1] - ey) / d2 * (d + length))
    cone = patches.Polygon(
        [p1, q1, q2, p2],
        closed=True,
        facecolor="#E74C3C",
        edgecolor="#C0392B",
        linewidth=0.75,
        linestyle="--",
        alpha=0.14,
        zorder=2.5,
    )
    ax.add_patch(cone)
    ax.plot([ex, p1[0]], [ey, p1[1]], color="#C0392B", lw=0.7, ls=":", alpha=0.5, zorder=2.6)
    ax.plot([ex, p2[0]], [ey, p2[1]], color="#C0392B", lw=0.7, ls=":", alpha=0.5, zorder=2.6)


def add_callout(
    ax,
    text: str,
    target_xy: tuple[float, float],
    text_xy: tuple[float, float],
    fc: str,
    ec: str,
    tc: str,
    ls: str = "-",
    line_color: str = "#64748B",
    line_lw: float = 0.9,
    ha: str = "left",
    va: str = "center",
) -> None:
    ax.annotate(
        text,
        xy=target_xy,
        xytext=text_xy,
        ha=ha,
        va=va,
        fontsize=7.4,
        fontweight="bold",
        color=tc,
        bbox=dict(boxstyle="round,pad=0.20", fc=fc, ec=ec, lw=0.85, ls=ls),
        arrowprops=dict(
            arrowstyle="-",
            color=line_color,
            lw=line_lw,
            shrinkA=2,
            shrinkB=4,
            connectionstyle="arc3,rad=0.05",
        ),
        zorder=10.0,
    )


steps_cfg = [
    (160, r"(a) $t_0 = 32.1\,$s: Occlusion & $M_{\mathrm{bel}}$ Onset"),
    (168, r"(b) $t_1 = 33.7\,$s: Sustained Belief Braking"),
    (180, r"(c) $t_2 = 36.1\,$s: Exit Moderation vs. Surge"),
    (201, r"(d) $t_3 = 40.3\,$s: Safe Gap vs. Collision"),
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.4,
        "axes.titlesize": 9.1,
        "axes.labelsize": 8.4,
    }
)

fig = plt.figure(figsize=(13.2, 6.95), dpi=260, facecolor="white")
gs = fig.add_gridspec(
    2,
    4,
    height_ratios=[1.12, 1.0],
    hspace=0.29,
    wspace=0.10,
    left=0.052,
    right=0.922,
    top=0.896,
    bottom=0.115,
)

cmap = plt.get_cmap("YlOrRd")
norm = Normalize(vmin=0.0, vmax=0.70)

for col, (step, title) in enumerate(steps_cfg):
    fo = ours_av5[step]
    fm = mappo_av5[step]
    ego = fo["ego"]
    me = fm["ego"]
    xlim, ylim = VIEWPORTS[col]

    # ---------------- ROW 1: Zoomed Bird's-Eye View ----------------
    ax = fig.add_subplot(gs[0, col])
    ax.set_facecolor("#F6F8FA")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontweight="bold", pad=5)
    if col == 0:
        ax.set_ylabel("World Y (m)", fontweight="bold")
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    ax.set_xlabel("World X (m)")

    for pts, w in motor_lanes:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color="#CBD5E1", linewidth=max(5.0, w * 1.9), solid_capstyle="butt", zorder=1.0)
        ax.plot(xs, ys, color="#FFFFFF", linewidth=0.55, linestyle="--", alpha=0.82, zorder=1.2)
    for pts in junction_polys:
        poly = patches.Polygon(pts, closed=True, facecolor="#D5DEE8", edgecolor="#94A3B8", linewidth=0.55, zorder=1.1)
        ax.add_patch(poly)
    for pts in crosswalk_lanes:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color="#FFFFFF", linewidth=2.8, linestyle=(0, (1.4, 1.4)), alpha=0.92, zorder=1.35)
    for pts, w in bike_lanes:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color="#F5B7B1", linewidth=max(2.8, w * 1.45), solid_capstyle="round", alpha=0.92, zorder=1.5)
        ax.plot(xs, ys, color="#C0392B", linewidth=0.85, linestyle="-", alpha=0.75, zorder=1.6)

    ax.grid(True, linestyle=":", linewidth=0.35, color="#CBD5E1", alpha=0.45, zorder=0)

    # Vehicles & primary LOS occluder hdv_10
    veh_list = fo["slot_entities"].get("vehicles", [])
    attn = fo["attn_weights"]
    hdv10_xy = None
    hdv10_attn = None
    for idx, v in enumerate(veh_list):
        vx, vy = v["x"], v["y"]
        vid = v["id"]
        w_attn = attn[4 + idx] if (4 + idx) < len(attn) else 0.0
        if vid == "hdv_10" and col in (0, 1):
            hdv10_xy = (vx, vy)
            hdv10_attn = w_attn
        elif xlim[0] <= vx <= xlim[1] and ylim[0] <= vy <= ylim[1]:
            ax.scatter(vx, vy, s=48, marker="s", color="#95A5A6", edgecolor="#566573", linewidth=0.8, alpha=0.85, zorder=4)

    if hdv10_xy is not None and col in (0, 1):
        ox, oy = hdv10_xy
        draw_occlusion_cone(ax, ego["x"], ego["y"], ox, oy, half_w=1.8, length=24.0)
        ax.scatter(ox, oy, s=130, marker="s", color="#F39C12", edgecolor="#9C3D00", linewidth=2.0, zorder=5.5)

    # Cyclist bike_2 (occluded in cols 0,1; visible in cols 2,3)
    bike2_ours_xy = None
    for c in fo["posthoc_oracle_reference"].get("oracle_occluded_cyclists", []):
        if c["id"] == "bike_2" and col in (0, 1):
            bike2_ours_xy = (c["x"], c["y"])
            ax.scatter(
                c["x"],
                c["y"],
                s=92,
                marker="o",
                facecolors="#FDEDEC",
                edgecolors="#C0392B",
                linewidths=1.8,
                linestyle="--",
                zorder=6.5,
            )
    for c in fo["slot_entities"].get("cyclists", []):
        if c["id"] == "bike_2" and col in (2, 3):
            bike2_ours_xy = (c["x"], c["y"])
            ax.scatter(
                c["x"],
                c["y"],
                s=85,
                marker="o",
                color="#27AE60",
                edgecolor="#145A32",
                linewidth=1.4,
                zorder=6.5,
            )

    bike2_mappo_xy = None
    if col == 3:
        for c in fm["slot_entities"].get("cyclists", []):
            if c["id"] == "bike_2":
                bike2_mappo_xy = (c["x"], c["y"])
                ax.scatter(
                    c["x"],
                    c["y"],
                    s=80,
                    marker="o",
                    facecolors="#FADBD8",
                    edgecolors="#922B21",
                    linewidths=1.3,
                    linestyle="--",
                    zorder=6.6,
                )

    # Ours av_5 (solid blue) & MAPPO av_5 (dashed red)
    draw_vehicle_box(
        ax,
        me["x"],
        me["y"],
        me["angle_deg"],
        speed_mps=me["speed"],
        fc="#F1948A",
        ec="#C0392B",
        lw=1.5,
        ls="--",
        alpha=0.58,
        zorder=6.8,
    )
    draw_vehicle_box(
        ax,
        ego["x"],
        ego["y"],
        ego["angle_deg"],
        speed_mps=ego["speed"],
        fc="#1F77B4",
        ec="#0B3C5D",
        lw=1.5,
        ls="-",
        alpha=0.96,
        zorder=7.5,
    )

    # Collision star right ahead of MAPPO av_5 & bike_2 (collides at t=40.4s)
    if col == 3 and bike2_mappo_xy is not None:
        cx = 0.5 * (me["x"] + bike2_mappo_xy[0])
        cy = 0.5 * (me["y"] + bike2_mappo_xy[1])
        ax.scatter(cx, cy, s=210, marker="*", color="#E74C3C", edgecolor="#78281F", linewidth=1.1, zorder=9.2)

    # Off-road callouts with clean corner placement
    if col == 0:
        if bike2_ours_xy is not None:
            add_callout(
                ax,
                "bike_2 (occluded)\nd=19.7 m",
                bike2_ours_xy,
                (1082.5, 5146.5),
                fc="#FDEDEC",
                ec="#C0392B",
                tc="#922B21",
                ls="--",
                ha="right",
            )
        if hdv10_xy is not None:
            add_callout(
                ax,
                "Occluder hdv_10\n(LOS off. 0.52 m)",
                hdv10_xy,
                (1082.5, 5106.0),
                fc="#FEF5E7",
                ec="#E67E22",
                tc="#9C3D00",
                ha="right",
            )
        add_callout(
            ax,
            rf"Ours av_5" + "\n" + rf"({ego['speed']:.1f} m/s, $M_{{\mathrm{{bel}}}}$)",
            (ego["x"], ego["y"]),
            (1027.5, 5147.0),
            fc="#EBF5FB",
            ec="#1F77B4",
            tc="#0B3C5D",
            ha="left",
        )
        add_callout(
            ax,
            f"MAPPO av_5\n({me['speed']:.1f} m/s, raw)",
            (me["x"], me["y"]),
            (1027.5, 5106.0),
            fc="#FDEDEC",
            ec="#C0392B",
            tc="#922B21",
            ls="--",
            ha="left",
        )
    elif col == 1:
        if bike2_ours_xy is not None:
            add_callout(
                ax,
                "bike_2 (occluded)\nmoving east",
                bike2_ours_xy,
                (1082.5, 5146.5),
                fc="#FDEDEC",
                ec="#C0392B",
                tc="#922B21",
                ls="--",
                ha="right",
            )
        if hdv10_xy is not None:
            add_callout(
                ax,
                "Occluder hdv_10\n(LOS off. 1.55 m)",
                hdv10_xy,
                (1082.5, 5106.0),
                fc="#FEF5E7",
                ec="#E67E22",
                tc="#9C3D00",
                ha="right",
            )
        add_callout(
            ax,
            rf"Ours av_5" + "\n" + rf"({ego['speed']:.1f} m/s, decel)",
            (ego["x"], ego["y"]),
            (1027.5, 5147.0),
            fc="#EBF5FB",
            ec="#1F77B4",
            tc="#0B3C5D",
            ha="left",
        )
        add_callout(
            ax,
            f"MAPPO av_5\n({me['speed']:.1f} m/s, strong)",
            (me["x"], me["y"]),
            (1027.5, 5106.0),
            fc="#FDEDEC",
            ec="#C0392B",
            tc="#922B21",
            ls="--",
            ha="left",
        )
    elif col == 2:
        if bike2_ours_xy is not None:
            add_callout(
                ax,
                "bike_2 (visible)\n37.5 m ahead",
                bike2_ours_xy,
                (1092.5, 5148.0),
                fc="#EAFAF1",
                ec="#27AE60",
                tc="#145A32",
                ha="right",
            )
        add_callout(
            ax,
            rf"Ours av_5" + "\n" + rf"({ego['speed']:.1f} m/s, $M_{{\mathrm{{bel}}}}$)",
            (ego["x"], ego["y"]),
            (1035.5, 5148.0),
            fc="#EBF5FB",
            ec="#1F77B4",
            tc="#0B3C5D",
            ha="left",
        )
        add_callout(
            ax,
            f"MAPPO av_5\n({me['speed']:.1f} m/s, surge)",
            (me["x"], me["y"]),
            (1092.5, 5107.0),
            fc="#FDEDEC",
            ec="#C0392B",
            tc="#922B21",
            ls="--",
            ha="right",
        )
    else:
        if bike2_mappo_xy is not None:
            add_callout(
                ax,
                "MAPPO Collision!\n11.1 m/s (t=40.4s)\nlocal DRAC=20.0",
                (0.5 * (me["x"] + bike2_mappo_xy[0]), 0.5 * (me["y"] + bike2_mappo_xy[1])),
                (1063.5, 5148.0),
                fc="#C0392B",
                ec="#78281F",
                tc="#FFFFFF",
                line_color="#C0392B",
                line_lw=1.3,
                ha="left",
            )
        if bike2_ours_xy is not None:
            add_callout(
                ax,
                "bike_2\n(Ours run)",
                bike2_ours_xy,
                (1120.5, 5110.0),
                fc="#EAFAF1",
                ec="#27AE60",
                tc="#145A32",
                ha="right",
            )
        add_callout(
            ax,
            f"Ours av_5\n(37.3 m safe gap)",
            (ego["x"], ego["y"]),
            (1063.5, 5109.0),
            fc="#EBF5FB",
            ec="#1F77B4",
            tc="#0B3C5D",
            ha="left",
        )

    # ---------------- ROW 2: 18-Sector Polar Belief Radar ----------------
    axp = fig.add_subplot(gs[1, col], projection="polar")
    axp.set_theta_zero_location("N")
    axp.set_theta_direction(1)
    axp.set_ylim(0, 3.0)
    axp.set_yticks([1.0, 2.0, 3.0])
    axp.set_yticklabels(["15m", "35m", ""], fontsize=6.6, color="#566573")
    axp.set_rlabel_position(22.5)
    axp.text(math.radians(22.5), 3.25, "60m", ha="center", va="center", fontsize=6.6, color="#566573")
    axp.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
    axp.set_xticklabels(["F", "FL", "L", "RL*", "R*", "RR", "R", "FR"], fontsize=7.2, color="#2C3E50")
    axp.grid(color="#CBD5E1", linewidth=0.5, linestyle="--")

    for s8_drop in (3, 4):
        th_c = math.radians(s8_drop * 45.0)
        axp.bar(
            th_c,
            3.0,
            width=math.radians(45.0),
            bottom=0.0,
            color="#E5E7EB",
            edgecolor="#CBD5E1",
            linewidth=0.5,
            alpha=0.85,
            zorder=1,
        )

    probs = fo["belief_probs"]
    tau0 = fo["shield_tau0_by_region"]
    gt = fo["posthoc_oracle_reference"]["oracle_belief_target"]

    for ring_idx in range(3):
        r0, r1 = R_EDGES[ring_idx], R_EDGES[ring_idx + 1]
        for local_idx, s8 in enumerate(SECTORS_18):
            cell = ring_idx * 6 + local_idx
            p_val = float(probs[cell])
            reg = cell_region(ring_idx, s8)
            th_c = math.radians(s8 * 45.0)
            exceeds = p_val >= float(tau0.get(reg, 1.0))
            axp.bar(
                th_c,
                r1 - r0,
                width=math.radians(45.0),
                bottom=r0,
                color=cmap(norm(p_val)),
                edgecolor="#DC2626" if exceeds else "#64748B",
                linewidth=2.2 if exceeds else 0.55,
                zorder=3.5 if exceeds else 2.0,
            )
            if exceeds or p_val >= 0.35:
                axp.text(
                    th_c,
                    (r0 + r1) * 0.5,
                    f"{p_val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    fontweight="bold",
                    color="white" if p_val >= 0.48 else "#1E293B",
                    zorder=5,
                )
            if gt[cell] > 0.5:
                axp.scatter(
                    th_c,
                    r0 + 0.80 * (r1 - r0),
                    s=54,
                    marker="*",
                    color="#00BCD4",
                    edgecolor="#004D40",
                    linewidth=0.7,
                    zorder=6,
                )

    fn_p = fo["region_max_probs"]["front_near"]
    fm_p = fo["region_max_probs"]["front_mid"]
    lat_p = fo["region_max_probs"]["right_hook_lateral"]
    if col == 0:
        box_fc, box_ec = "#FDEDEC", "#C0392B"
        status = rf"$M_{{\mathrm{{bel}}}}$ (lat {lat_p:.2f}>0.24; mid {fm_p:.2f})" + "\naccel → keep"
    elif col == 1:
        box_fc, box_ec = "#FDEDEC", "#C0392B"
        status = rf"$M_{{\mathrm{{bel}}}}$ (near {fn_p:.2f}, lat {lat_p:.2f}>0.24)" + "\naccel → decel"
    elif col == 2:
        box_fc, box_ec = "#FEF9E7", "#D4AC0D"
        status = rf"$M_{{\mathrm{{bel}}}}$ Exit (lat {lat_p:.2f}>0.24)" + "\nstrong_accel → decel"
    else:
        box_fc, box_ec = "#EAFAF1", "#27AE60"
        status = "Safe Clearance (Ep: 0 Coll)\nCycDRAC=1.65, InJ=0.02 s"

    axp.text(
        0.5,
        -0.16,
        status,
        transform=axp.transAxes,
        ha="center",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.28", fc=box_fc, ec=box_ec, lw=1.05),
    )

# Shared colorbar
cax = fig.add_axes([0.935, 0.150, 0.014, 0.27])
sm = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cax)
cbar.set_label("Polar Belief P(occluded cyclist)", fontsize=8.5, fontweight="bold")

legend_handles = [
    patches.Patch(facecolor="#1F77B4", edgecolor="#0B3C5D", lw=1.2, label="Ours av_5 (+vel)"),
    patches.Patch(facecolor="#F1948A", edgecolor="#C0392B", lw=1.2, ls="--", alpha=0.65, label="MAPPO av_5 (+vel)"),
    plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#E74C3C", markeredgecolor="#78281F", markersize=10, label="MAPPO Collision (t=40.4 s)"),
    plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#F39C12", markeredgecolor="#9C3D00", markersize=7.5, label="Occluder hdv_10 & LOS Shadow"),
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#27AE60", markeredgecolor="#145A32", markersize=7.5, label="bike_2 (Dashed=Occ, Solid=Vis)"),
    plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#00BCD4", markeredgecolor="#004D40", markersize=8.5, label="Oracle Hidden Sector (★)"),
]
fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.485, 0.968),
    ncol=6,
    frameon=True,
    facecolor="#F8FAFC",
    edgecolor="#CBD5E1",
    fontsize=7.3,
    columnspacing=0.8,
    handletextpad=0.40,
)

out_pdf.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_png, dpi=260, bbox_inches="tight", pad_inches=0.05)
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
print("Saved PNG:", out_png)
print("Saved PDF:", out_pdf)
