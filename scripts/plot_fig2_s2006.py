import json
import math
import pathlib
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

repo_root = pathlib.Path(__file__).resolve().parents[1]
xai_dir = repo_root / "outputs" / "xai"
net_xml = repo_root / "maps" / "utbm" / "utbm_2int.net.xml"
out_png = repo_root / "docs" / "figures" / "fig2_causal_counterfactual.png"
out_pdf = repo_root / "docs" / "figures" / "fig2_causal_counterfactual.pdf"

ours_raw = json.loads((xai_dir / "xai_ours_s2006.json").read_text())["frames"]
mappo_raw = json.loads((xai_dir / "xai_mappo_s2006.json").read_text())["frames"]

ours_av4 = {f["step"]: f for f in ours_raw if f["agent_id"] == "av_4"}
mappo_av4 = {f["step"]: f for f in mappo_raw if f["agent_id"] == "av_4"}

# Tightly zoomed viewport covering south approach + intersection + northern E-W red cycleway
xlim = (1033, 1089)
ylim = (4991, 5057)

def parse_shape(shape_str: str) -> list[tuple[float, float]]:
    pts = []
    for tok in shape_str.strip().split():
        parts = tok.split(",")
        if len(parts) >= 2:
            pts.append((float(parts[0]), float(parts[1])))
    return pts

def in_box(pts: list[tuple[float, float]], pad: float = 28.0) -> bool:
    for x, y in pts:
        if (xlim[0] - pad) <= x <= (xlim[1] + pad) and (ylim[0] - pad) <= y <= (ylim[1] + pad):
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
    if len(pts) >= 3 and in_box(pts):
        junction_polys.append(pts)

for edge in root.findall("edge"):
    func = edge.get("function", "")
    if func == "crossing":
        for lane in edge.findall("lane"):
            pts = parse_shape(lane.get("shape", ""))
            if len(pts) >= 2 and in_box(pts):
                crosswalk_lanes.append(pts)
        continue
    if func == "internal":
        continue
    for lane in edge.findall("lane"):
        pts = parse_shape(lane.get("shape", ""))
        if len(pts) < 2 or not in_box(pts):
            continue
        allow = set(lane.get("allow", "").split())
        disallow = set(lane.get("disallow", "").split())
        width = float(lane.get("width", "3.2"))
        is_bike_only = ("bicycle" in allow and "passenger" not in allow) or (
            not allow and "passenger" in disallow and "bicycle" not in disallow and "all" not in disallow
        )
        is_ped_only = (allow == {"pedestrian"}) or ("pedestrian" in allow and "passenger" not in allow and "bicycle" not in allow)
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

def draw_vehicle_box(ax, x, y, angle_deg, speed_mps=0.0, length=4.5, width=2.0,
                     fc="#1F77B4", ec="#0B3C5D", lw=1.5, ls="-", alpha=0.95, zorder=7.0):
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
    poly = patches.Polygon(corners, closed=True, facecolor=fc, edgecolor=ec,
                           linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder)
    ax.add_patch(poly)
    # 1.5s projected velocity arrow
    arrow_len = max(2.2, min(14.5, speed_mps * 1.5)) if speed_mps >= 0.8 else 2.2
    ax.annotate(
        "",
        xy=(x + (hl + arrow_len) * fx, y + (hl + arrow_len) * fy),
        xytext=(x + hl * fx, y + hl * fy),
        arrowprops=dict(arrowstyle="-|>", color=ec, lw=1.8 if speed_mps >= 2.0 else 1.2,
                        ls=ls, mutation_scale=10, shrinkA=0, shrinkB=0),
        zorder=zorder + 0.5,
    )

def draw_occlusion_cone(ax, ex, ey, ox, oy, half_w=2.0, length=44.0):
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
    cone = patches.Polygon([p1, q1, q2, p2], closed=True, facecolor="#E74C3C", edgecolor="#C0392B",
                           linewidth=0.75, linestyle="--", alpha=0.13, zorder=2.5)
    ax.add_patch(cone)
    ax.plot([ex, p1[0]], [ey, p1[1]], color="#C0392B", lw=0.7, ls=":", alpha=0.5, zorder=2.6)
    ax.plot([ex, p2[0]], [ey, p2[1]], color="#C0392B", lw=0.7, ls=":", alpha=0.5, zorder=2.6)

def add_callout(ax, text, target_xy, text_xy, fc, ec, tc, ls="-", line_color="#64748B", line_lw=0.9, ha="left", va="center"):
    ax.annotate(
        text,
        xy=target_xy,
        xytext=text_xy,
        ha=ha, va=va,
        fontsize=7.6, fontweight="bold", color=tc,
        bbox=dict(boxstyle="round,pad=0.20", fc=fc, ec=ec, lw=0.85, ls=ls),
        arrowprops=dict(arrowstyle="-", color=line_color, lw=line_lw, shrinkA=2, shrinkB=4,
                        connectionstyle="arc3,rad=0.05"),
        zorder=10.0,
    )

steps_cfg = [
    (114, r"(a) $t_0 = 22.9\,$s: Occlusion & $M_{\mathrm{bel}}$ Onset"),
    (126, r"(b) $t_1 = 25.3\,$s: Sustained Belief Shield"),
    (246, r"(c) $t_2 = 49.3\,$s: Emergence & $M_{\mathrm{vis}}$ Yield"),
    (252, r"(d) $t_3 = 50.5\,$s: Safe Yield vs. Surge"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.4,
})

fig = plt.figure(figsize=(13.2, 7.55), dpi=260, facecolor="white")
gs = fig.add_gridspec(2, 4, height_ratios=[1.18, 1.0], hspace=0.34, wspace=0.09,
                      left=0.052, right=0.922, top=0.892, bottom=0.120)

cmap = plt.get_cmap("YlOrRd")
norm = Normalize(vmin=0.0, vmax=0.70)

for col, (step, title) in enumerate(steps_cfg):
    fo = ours_av4[step]
    fm = mappo_av4[step]
    ego = fo["ego"]
    me = fm["ego"]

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

    # 1) UTBM road network: asphalt lanes, junction polygons, crosswalk stripes, red E-W sidepaths
    for pts, w in motor_lanes:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color="#CBD5E1", linewidth=max(5.2, w * 1.95), solid_capstyle="butt", zorder=1.0)
        ax.plot(xs, ys, color="#FFFFFF", linewidth=0.55, linestyle="--", alpha=0.82, zorder=1.2)
    for pts in junction_polys:
        poly = patches.Polygon(pts, closed=True, facecolor="#D5DEE8", edgecolor="#94A3B8", linewidth=0.55, zorder=1.1)
        ax.add_patch(poly)
    for pts in crosswalk_lanes:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color="#FFFFFF", linewidth=3.0, linestyle=(0, (1.4, 1.4)), alpha=0.92, zorder=1.35)
    for pts, w in bike_lanes:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color="#F5B7B1", linewidth=max(3.0, w * 1.5), solid_capstyle="round", alpha=0.92, zorder=1.5)
        ax.plot(xs, ys, color="#C0392B", linewidth=0.85, linestyle="-", alpha=0.75, zorder=1.6)

    ax.grid(True, linestyle=":", linewidth=0.35, color="#CBD5E1", alpha=0.45, zorder=0)

    # 2) Vehicles & primary occluder hdv_8
    veh_list = fo["slot_entities"].get("vehicles", [])
    attn = fo["attn_weights"]
    hdv8_xy = None
    hdv8_attn = None
    for idx, v in enumerate(veh_list):
        vx, vy = v["x"], v["y"]
        vid = v["id"]
        w_attn = attn[4 + idx] if (4 + idx) < len(attn) else 0.0
        if vid == "hdv_8" and col in (0, 1):
            hdv8_xy = (vx, vy)
            hdv8_attn = w_attn
        elif xlim[0] <= vx <= xlim[1] and ylim[0] <= vy <= ylim[1]:
            ax.scatter(vx, vy, s=50, marker="s", color="#95A5A6", edgecolor="#566573", linewidth=0.8, alpha=0.85, zorder=4)

    if hdv8_xy is not None and col in (0, 1):
        ox, oy = hdv8_xy
        draw_occlusion_cone(ax, ego["x"], ego["y"], ox, oy, half_w=2.0, length=42.0)
        ax.scatter(ox, oy, s=135, marker="s", color="#F39C12", edgecolor="#9C3D00", linewidth=2.0, zorder=5.5)

    # 3) Strictly E-W dedicated sidepath straight-going cyclist bike_0
    bike0_xy = None
    for c in fo["posthoc_oracle_reference"].get("oracle_occluded_cyclists", []):
        if c["id"] == "bike_0" and col in (0, 1):
            bike0_xy = (c["x"], c["y"])
            ax.scatter(c["x"], c["y"], s=95, marker="o", facecolors="#FDEDEC", edgecolors="#C0392B",
                       linewidths=1.8, linestyle="--", zorder=6.5)
    for c in fo["slot_entities"].get("cyclists", []):
        if c["id"] == "bike_0" and col in (2, 3):
            bike0_xy = (c["x"], c["y"])
            ax.scatter(c["x"], c["y"], s=88, marker="o", color="#27AE60", edgecolor="#145A32",
                       linewidth=1.4, zorder=6.5)

    # 4) Ours av_4 (solid blue + 1.5s arrow) & MAPPO av_4 (dashed red + 1.5s arrow)
    draw_vehicle_box(ax, me["x"], me["y"], me["angle_deg"], speed_mps=me["speed"],
                     fc="#F1948A", ec="#C0392B", lw=1.5, ls="--", alpha=0.55, zorder=6.8)
    draw_vehicle_box(ax, ego["x"], ego["y"], ego["angle_deg"], speed_mps=ego["speed"],
                     fc="#1F77B4", ec="#0B3C5D", lw=1.5, ls="-", alpha=0.96, zorder=7.5)

    # Highlight MAPPO high-speed crosswalk conflict zone at t3
    if col == 3:
        ax.scatter(1059.5, 5048.5, s=200, marker="*", color="#E74C3C", edgecolor="#78281F", linewidth=1.1, zorder=9.2)

    # 5) Strictly off-road corner callout labels with thin leader lines
    if col in (0, 1):
        # Top-left whitespace -> bike_0 (occluded on E-W red sidepath)
        if bike0_xy is not None:
            add_callout(ax, "bike_0 (occluded)\nE-W sidepath", bike0_xy, (1034.5, 5052.5),
                        fc="#FDEDEC", ec="#C0392B", tc="#922B21", ls="--", ha="left")
        # Bottom-left whitespace -> Occluder hdv_8
        if hdv8_xy is not None:
            lbl8 = f"Occluder hdv_8\n(attn={hdv8_attn:.2f})" if hdv8_attn is not None else "Occluder hdv_8"
            add_callout(ax, lbl8, hdv8_xy, (1034.5, 5011.5),
                        fc="#FEF5E7", ec="#E67E22", tc="#9C3D00", ha="left")
        # Bottom-right whitespace -> Ours av_4 (masked)
        add_callout(ax, rf"Ours av_4" + "\n" + rf"({ego['speed']:.1f} m/s, $M_{{\mathrm{{bel}}}}$)", (ego["x"], ego["y"]), (1087.8, 5000.5),
                    fc="#EBF5FB", ec="#1F77B4", tc="#0B3C5D", ha="right")
        # Mid-right whitespace -> MAPPO av_4 (unshielded)
        add_callout(ax, f"MAPPO av_4\n({me['speed']:.1f} m/s, raw)", (me["x"], me["y"]), (1087.8, 5013.5),
                    fc="#FDEDEC", ec="#C0392B", tc="#922B21", ls="--", ha="right")

    elif col == 2:
        # Top-left whitespace -> bike_0 (visible)
        if bike0_xy is not None:
            add_callout(ax, "bike_0 (visible)\nE-W sidepath", bike0_xy, (1034.5, 5052.5),
                        fc="#EAFAF1", ec="#27AE60", tc="#145A32", ha="left")
        # Bottom-left whitespace -> Ours av_4 (7.5 m/s -> yield_stop)
        add_callout(ax, f"Ours av_4\n({ego['speed']:.1f} m/s, braking)", (ego["x"], ego["y"]), (1034.5, 5011.0),
                    fc="#EBF5FB", ec="#1F77B4", tc="#0B3C5D", ha="left")
        # Bottom-right whitespace -> MAPPO av_4 (9.4 m/s surging)
        add_callout(ax, f"MAPPO av_4\n({me['speed']:.1f} m/s, accel)", (me["x"], me["y"]), (1087.8, 5011.0),
                    fc="#FDEDEC", ec="#C0392B", tc="#922B21", ls="--", ha="right")

    else:
        # Top-left whitespace -> MAPPO high-speed surge (10.9 m/s, local DRAC=13.8)
        add_callout(ax, "MAPPO Surge!\n10.9 m/s\nlocal DRAC=13.8", (1059.5, 5048.5), (1034.5, 5050.5),
                    fc="#C0392B", ec="#78281F", tc="#FFFFFF", line_color="#C0392B", line_lw=1.3, ha="left")
        # Top-right / mid-right whitespace -> bike_0 (visible)
        if bike0_xy is not None:
            add_callout(ax, "bike_0\n(visible)", bike0_xy, (1087.8, 5052.5),
                        fc="#EAFAF1", ec="#27AE60", tc="#145A32", ha="right")
        # Bottom-left whitespace -> Ours av_4 (3.3 m/s safe yield)
        add_callout(ax, f"Ours av_4\n({ego['speed']:.1f} m/s, safe yield)", (ego["x"], ego["y"]), (1034.5, 5011.0),
                    fc="#EBF5FB", ec="#1F77B4", tc="#0B3C5D", ha="left")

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
        axp.bar(th_c, 3.0, width=math.radians(45.0), bottom=0.0, color="#E5E7EB",
                edgecolor="#CBD5E1", linewidth=0.5, alpha=0.85, zorder=1)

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
                th_c, r1 - r0, width=math.radians(45.0), bottom=r0,
                color=cmap(norm(p_val)),
                edgecolor="#DC2626" if exceeds else "#64748B",
                linewidth=2.2 if exceeds else 0.55,
                zorder=3.5 if exceeds else 2.0,
            )
            if exceeds or p_val >= 0.35:
                axp.text(th_c, (r0 + r1) * 0.5, f"{p_val:.2f}", ha="center", va="center",
                         fontsize=6.5, fontweight="bold",
                         color="white" if p_val >= 0.48 else "#1E293B", zorder=5)
            if gt[cell] > 0.5:
                axp.scatter(th_c, r0 + 0.80 * (r1 - r0), s=54, marker="*",
                            color="#00BCD4", edgecolor="#004D40", linewidth=0.7, zorder=6)

    fm_p = fo["region_max_probs"]["front_mid"]
    fm_t = tau0["front_mid"]
    fr_p = fo["region_max_probs"]["far_ring"]
    fr_t = tau0["far_ring"]
    if col == 0:
        box_fc, box_ec = "#FDEDEC", "#C0392B"
        status = rf"$M_{{\mathrm{{bel}}}}$ (mid {fm_p:.2f}>{fm_t:.2f}; far loc. {fr_p:.2f})" + "\nstrong_accel → accel"
    elif col == 1:
        box_fc, box_ec = "#FDEDEC", "#C0392B"
        status = rf"$M_{{\mathrm{{bel}}}}$ (mid {fm_p:.2f}>{fm_t:.2f}; far loc. {fr_p:.2f})" + "\nstrong_accel → accel"
    elif col == 2:
        box_fc, box_ec = "#FEF9E7", "#D4AC0D"
        status = r"$M_{\mathrm{vis}}$ Handoff (Visible)" + "\naccel → yield_stop"
    else:
        box_fc, box_ec = "#EAFAF1", "#27AE60"
        status = "Safe Yield (3.3 m/s, local DRAC=2.3)\nEp: 0 Coll, InJ=0.71 s"

    axp.text(
        0.5, -0.15, status, transform=axp.transAxes,
        ha="center", va="top", fontsize=7.6, fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.28", fc=box_fc, ec=box_ec, lw=1.05),
    )

# Shared colorbar
cax = fig.add_axes([0.935, 0.150, 0.014, 0.27])
sm = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cax)
cbar.set_label("Polar Belief P(occluded cyclist)", fontsize=8.5, fontweight="bold")

# Compact single-row legend (6 items)
legend_handles = [
    patches.Patch(facecolor="#1F77B4", edgecolor="#0B3C5D", lw=1.2, label="Ours av_4 (+1.5s vel)"),
    patches.Patch(facecolor="#F1948A", edgecolor="#C0392B", lw=1.2, ls="--", alpha=0.65, label="MAPPO av_4 (+1.5s vel)"),
    plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#E74C3C", markeredgecolor="#78281F", markersize=10, label="MAPPO Surge (local DRAC=13.8)"),
    plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#F39C12", markeredgecolor="#9C3D00", markersize=7.5, label="Occluder hdv_8 & LOS Shadow"),
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#27AE60", markeredgecolor="#145A32", markersize=7.5, label="bike_0 E-W Sidepath (Dashed=Occ, Solid=Vis)"),
    plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#00BCD4", markeredgecolor="#004D40", markersize=8.5, label="Oracle Hidden Sector (★)"),
]
fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.485, 0.968),
           ncol=6, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=7.4, columnspacing=0.8, handletextpad=0.40)

out_pdf.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_png, dpi=260, bbox_inches="tight", pad_inches=0.05)
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
print("Saved PNG:", out_png)
print("Saved PDF:", out_pdf)
