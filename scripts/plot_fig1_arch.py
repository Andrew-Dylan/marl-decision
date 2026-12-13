#!/usr/bin/env python3
"""Render Figure 1: System Architecture & Ante-Hoc Causal Pipeline for CALM-27.

Matches Figure 2 (`fig2_causal_counterfactual.pdf`) typography (DejaVu Sans),
palette (blue/crimson/amber/emerald/slate), and two-column width (15.5 in).

Outputs:
  - docs/figures/fig1_arch.pdf  (vector PDF for LaTeX)
  - docs/figures/fig1_arch.png  (260 DPI preview)
"""

from __future__ import annotations

import pathlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Wedge


# Exact palette matched to Figure 2 (plot_fig2_s2006.py)
PALETTE = {
    "blue_fc": "#EBF5FB",
    "blue_ec": "#1F77B4",
    "blue_tx": "#0B3C5D",
    "blue_bg": "#F7FBFE",
    "red_fc": "#FDEDEC",
    "red_ec": "#C0392B",
    "red_tx": "#922B21",
    "amber_fc": "#FEF5E7",
    "amber_ec": "#E67E22",
    "amber_tx": "#9C3D00",
    "green_fc": "#EAFAF1",
    "green_ec": "#27AE60",
    "green_tx": "#145A32",
    "slate_fc": "#F6F8FA",
    "slate_ec": "#64748B",
    "slate_tx": "#334155",
    "dark_tx": "#1E293B",
    "muted_tx": "#475569",
    "border_light": "#CBD5E1",
}


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.35,
    ls: str = "-",
    pad: float = 0.35,
    rounding: float = 0.8,
    zorder: float = 2.0,
    alpha: float = 1.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x + pad, y + pad),
        w - 2 * pad,
        h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_badge(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    fc: str,
    ec: str,
    tc: str,
    fontsize: float = 7.8,
    zorder: float = 6.0,
) -> None:
    ax.text(
        x,
        y,
        text,
        ha="left",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=tc,
        bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.35", fc=fc, ec=ec, lw=1.1),
        zorder=zorder,
    )


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.5,
    ls: str = "-",
    rad: float = 0.0,
    zorder: float = 5.0,
    mutation_scale: float = 12.0,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=mutation_scale,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_polyline_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = "#334155",
    lw: float = 1.45,
    ls: str = "-",
    zorder: float = 5.0,
    mutation_scale: float = 11.5,
    halo_color: str | None = None,
) -> None:
    if len(pts) < 2:
        return
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if halo_color is not None:
        ax.plot(xs, ys, color=halo_color, lw=lw + 2.6, ls="-", zorder=zorder - 0.05)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=zorder)
    draw_arrow(
        ax,
        pts[-2],
        pts[-1],
        color=color,
        lw=lw,
        ls=ls,
        zorder=zorder + 0.1,
        mutation_scale=mutation_scale,
    )


def draw_mini_polar_radar(ax: plt.Axes, cx: float, cy: float, r_max: float = 2.65) -> None:
    """Draw a miniature 18-sector ego-centric polar belief icon matching Figure 2."""
    ring_radii = [r_max * 0.34, r_max * 0.67, r_max]
    hot_cells = {(1, 0): 0.62, (2, 0): 0.54, (1, 7): 0.41}

    for s8 in range(8):
        ang_center = 90.0 + s8 * 45.0
        t1 = ang_center - 22.5
        t2 = ang_center + 22.5
        if s8 in (3, 4):
            w = Wedge(
                (cx, cy),
                r_max,
                t1,
                t2,
                facecolor="#E5E7EB",
                edgecolor="#CBD5E1",
                linewidth=0.45,
                zorder=4.0,
            )
            ax.add_patch(w)
            continue

        for r_idx in range(3):
            r0 = 0.0 if r_idx == 0 else ring_radii[r_idx - 1]
            r1 = ring_radii[r_idx]
            p = hot_cells.get((r_idx, s8), 0.05)
            if p >= 0.50:
                fc, ec, lw, zo = "#E74C3C", "#922B21", 1.25, 4.6
            elif p >= 0.35:
                fc, ec, lw, zo = "#F5B041", "#9C3D00", 0.9, 4.4
            else:
                fc, ec, lw, zo = "#FFFDF9", "#94A3B8", 0.45, 4.1
            w = Wedge(
                (cx, cy),
                r1,
                t1,
                t2,
                width=r1 - r0,
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
                zorder=zo,
            )
            ax.add_patch(w)

    ax.scatter([cx], [cy], s=14, color="#1F77B4", edgecolor="#0B3C5D", linewidth=0.6, zorder=5.2)
    ax.text(cx, cy + r_max + 0.55, "F", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["dark_tx"], zorder=5.5)
    ax.text(cx - r_max - 0.45, cy, "L", ha="right", va="center", fontsize=7.2, color=PALETTE["muted_tx"], zorder=5.5)
    ax.text(cx + r_max + 0.45, cy, "R", ha="left", va="center", fontsize=7.2, color=PALETTE["muted_tx"], zorder=5.5)
    ax.text(cx, cy - r_max - 0.50, "Rear*", ha="center", va="top", fontsize=6.9, color=PALETTE["muted_tx"], zorder=5.5)


def build_figure(out_pdf: pathlib.Path, out_png: pathlib.Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "mathtext.fontset": "dejavusans",
        }
    )

    fig, ax = plt.subplots(figsize=(12.6, 5.15), dpi=260, facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.subplots_adjust(left=0.008, right=0.992, top=0.985, bottom=0.015)

    # =========================================================================
    # 1. OUTER CONTAINERS
    # =========================================================================
    draw_box(
        ax,
        0.8,
        14.2,
        98.4,
        24.8,
        fc=PALETTE["blue_bg"],
        ec=PALETTE["blue_ec"],
        lw=1.55,
        ls="-",
        pad=0.3,
        rounding=1.1,
        zorder=0.5,
    )
    draw_badge(
        ax,
        2.0,
        39.0,
        "DECENTRALIZED EXECUTION  (Zero Privilege, Local 92-dim Observation, 5 Hz)",
        fc=PALETTE["blue_ec"],
        ec=PALETTE["blue_tx"],
        tc="white",
        fontsize=7.9,
        zorder=7.0,
    )

    draw_box(
        ax,
        0.8,
        0.9,
        67.8,
        11.4,
        fc=PALETTE["slate_fc"],
        ec=PALETTE["slate_ec"],
        lw=1.45,
        ls="--",
        pad=0.3,
        rounding=1.1,
        zorder=0.5,
    )
    draw_badge(
        ax,
        2.0,
        12.3,
        "CTDE TRAINING ONLY (Unused at Test Time)",
        fc="#475569",
        ec="#1E293B",
        tc="white",
        fontsize=7.5,
        zorder=7.0,
    )

    draw_box(
        ax,
        70.2,
        0.9,
        29.0,
        11.4,
        fc="#F4FBF7",
        ec=PALETTE["green_ec"],
        lw=1.45,
        ls="-",
        pad=0.3,
        rounding=1.1,
        zorder=0.5,
    )
    draw_badge(
        ax,
        71.4,
        12.3,
        "ANTE-HOC CAUSAL GRAPH (BY CONSTRUCTION)",
        fc=PALETTE["green_ec"],
        ec=PALETTE["green_tx"],
        tc="white",
        fontsize=7.4,
        zorder=7.0,
    )

    # =========================================================================
    # 2. COLUMN 1: ZERO-PRIVILEGE EGO OBSERVATION (x = 2.0 .. 20.5)
    # =========================================================================
    draw_box(ax, 2.0, 15.6, 18.5, 20.8, fc="white", ec=PALETTE["blue_ec"], lw=1.35, zorder=2.0)
    ax.text(
        11.25,
        34.95,
        r"Local Observation $o_i^t \in \mathbb{R}^{92}$",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["blue_tx"],
        zorder=3.0,
    )
    ax.text(
        11.25,
        33.20,
        "5-Ray 2D OBB LOS Visibility",
        ha="center",
        va="center",
        fontsize=8.1,
        color=PALETTE["muted_tx"],
        zorder=3.0,
    )

    # Sub-card 1: Ego
    draw_box(ax, 2.9, 27.5, 16.7, 4.5, fc=PALETTE["blue_fc"], ec=PALETTE["blue_ec"], lw=1.0, pad=0.2, rounding=0.5, zorder=2.5)
    ax.text(11.25, 30.50, "Ego Kinematics + Turn + TLS", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["blue_tx"], zorder=3.5)
    ax.text(11.25, 28.75, "11 dims (speed, heading, TLS)", ha="center", va="center", fontsize=7.8, color=PALETTE["dark_tx"], zorder=3.5)

    # Sub-card 2: Visible Cyclists
    draw_box(ax, 2.9, 22.0, 16.7, 4.7, fc=PALETTE["red_fc"], ec=PALETTE["red_ec"], lw=1.0, pad=0.2, rounding=0.5, zorder=2.5)
    ax.text(11.25, 25.25, "Top-4 Visible Cyclists (36d)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["red_tx"], zorder=3.5)
    ax.text(11.25, 23.40, "Zero-masked if LOS vis. < 0.30", ha="center", va="center", fontsize=7.8, color=PALETTE["dark_tx"], zorder=3.5)

    # Sub-card 3: Motorized Vehicles
    draw_box(ax, 2.9, 16.5, 16.7, 4.7, fc=PALETTE["amber_fc"], ec=PALETTE["amber_ec"], lw=1.0, pad=0.2, rounding=0.5, zorder=2.5)
    ax.text(11.25, 19.75, "Top-5 Motorized Veh. (45d)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["amber_tx"], zorder=3.5)
    ax.text(11.25, 17.90, "Heavy / queued occluder cues", ha="center", va="center", fontsize=7.8, color=PALETTE["dark_tx"], zorder=3.5)

    # =========================================================================
    # 3. COLUMN 2: ENTITY-ATTENTION GRU ENCODER (x = 23.4 .. 41.6)
    # =========================================================================
    draw_box(ax, 23.4, 15.6, 18.2, 20.8, fc="white", ec=PALETTE["blue_ec"], lw=1.35, zorder=2.0)
    ax.text(
        32.5,
        34.95,
        "Entity-Attention GRU",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["blue_tx"],
        zorder=3.0,
    )
    ax.text(
        32.5,
        33.20,
        "Temporal Occlusion Encoding",
        ha="center",
        va="center",
        fontsize=8.1,
        color=PALETTE["muted_tx"],
        zorder=3.0,
    )

    # Entity Attention Block
    draw_box(ax, 24.4, 24.9, 16.2, 7.0, fc=PALETTE["amber_fc"], ec=PALETTE["amber_ec"], lw=1.1, pad=0.22, rounding=0.6, zorder=2.5)
    ax.text(32.5, 30.35, "Multi-Entity Attention", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["amber_tx"], zorder=3.5)
    ax.text(32.5, 28.45, "9 entity slots (4 cyc + 5 veh)", ha="center", va="center", fontsize=7.9, color=PALETTE["dark_tx"], zorder=3.5)
    ax.text(32.5, 26.45, r"Weights $\alpha_{\mathrm{attn},i}^t \to$ occluder ID", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["amber_tx"], zorder=3.5)

    draw_arrow(ax, (32.5, 24.9), (32.5, 22.9), color=PALETTE["dark_tx"], lw=1.4, zorder=4.5, mutation_scale=10.5)

    # GRU Block
    draw_box(ax, 24.4, 16.5, 16.2, 6.3, fc=PALETTE["blue_fc"], ec=PALETTE["blue_ec"], lw=1.1, pad=0.22, rounding=0.6, zorder=2.5)
    ax.text(32.5, 21.25, "Recurrent GRU Cell", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["blue_tx"], zorder=3.5)
    ax.text(32.5, 19.35, r"$h_i^t = f_{\mathrm{enc}}(o_i^t,\, h_i^{t-1})$", ha="center", va="center", fontsize=8.0, color=PALETTE["dark_tx"], zorder=3.5)
    ax.text(32.5, 17.60, "Retains occluded track memory", ha="center", va="center", fontsize=7.7, color=PALETTE["muted_tx"], zorder=3.5)

    # =========================================================================
    # 4. COLUMN 3: DUAL DECENTRALIZED HEADS (x = 44.6 .. 67.2)
    # =========================================================================
    # Upper Head: Actor pi_theta
    draw_box(ax, 44.6, 29.0, 22.6, 7.4, fc=PALETTE["blue_fc"], ec=PALETTE["blue_ec"], lw=1.35, zorder=2.0)
    ax.text(55.9, 34.85, r"Policy Actor Head  $\pi_\theta(a \mid h_i^t)$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=PALETTE["blue_tx"], zorder=3.0)
    ax.text(55.9, 32.80, r"Raw action logits $z_i^t \in \mathbb{R}^7$", ha="center", va="center", fontsize=8.0, color=PALETTE["dark_tx"], zorder=3.0)
    ax.text(55.9, 30.75, "{keep, accel, strong_accel, decel, stop, L, R}", ha="center", va="center", fontsize=7.6, color=PALETTE["muted_tx"], zorder=3.0)

    # Lower Head: Sec. 3.1 Online 18-Sector Polar Occlusion Belief
    draw_box(ax, 44.6, 15.6, 22.6, 11.8, fc=PALETTE["red_fc"], ec=PALETTE["red_ec"], lw=1.4, zorder=2.0)
    ax.text(55.9, 25.95, "Sec. 3.1: 18-Sector Polar Belief", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["red_tx"], zorder=3.0)
    ax.text(45.5, 23.60, r"$\hat{b}_i^t = \sigma(W_b h_i^t + c_b) \in [0,1]^{18}$", ha="left", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["dark_tx"], zorder=3.0)
    ax.text(45.5, 21.40, "• 3 rings (15 / 35 / 60 m)", ha="left", va="center", fontsize=7.8, color=PALETTE["dark_tx"], zorder=3.0)
    ax.text(45.5, 19.55, "• 6 actionable sectors (270°)", ha="left", va="center", fontsize=7.6, color=PALETTE["dark_tx"], zorder=3.0)
    ax.text(45.5, 17.65, "• Hidden-cyclist risk prob.", ha="left", va="center", fontsize=7.7, color=PALETTE["red_tx"], zorder=3.0)
    draw_mini_polar_radar(ax, cx=63.1, cy=20.5, r_max=2.60)

    # =========================================================================
    # 5. COLUMN 4: M4 PRE-SAMPLING SHIELD & SAFE EXECUTION (x = 71.2 .. 98.0)
    # =========================================================================
    draw_box(ax, 71.2, 24.2, 26.8, 12.2, fc="white", ec=PALETTE["red_ec"], lw=1.45, zorder=2.0)
    ax.text(72.3, 35.15, "Sec. 3.2: Two-Layer Pre-Sampling Shield", ha="left", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["red_tx"], zorder=3.0)

    # L2 (Conformal-Style Belief) on TOP-LEFT so b_hat & {tau0, tau1} enter L2 directly!
    draw_box(ax, 72.3, 30.1, 11.8, 4.0, fc=PALETTE["red_fc"], ec=PALETTE["red_ec"], lw=1.1, pad=0.18, rounding=0.45, zorder=2.5)
    ax.text(78.20, 32.80, r"L2: $M_{\mathrm{bel}}(\hat{b}_i^t;\,\tau_{0,r},\tau_{1,r})$", ha="center", va="center", fontsize=7.4, fontweight="bold", color=PALETTE["red_tx"], zorder=3.5)
    ax.text(78.20, 31.10, "Dual Mondrian + creep", ha="center", va="center", fontsize=7.4, color=PALETTE["dark_tx"], zorder=3.5)

    # L1 (Visible Kinematic) on TOP-RIGHT so top o_i^t rail drops straight into L1!
    draw_box(ax, 85.1, 30.1, 11.8, 4.0, fc=PALETTE["amber_fc"], ec=PALETTE["amber_ec"], lw=1.1, pad=0.18, rounding=0.45, zorder=2.5)
    ax.text(91.00, 32.80, r"L1: $M_{\mathrm{vis}}(o_i^t)$", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["amber_tx"], zorder=3.5)
    ax.text(91.00, 31.10, "Visible 2D OBB / hook", ha="center", va="center", fontsize=7.6, color=PALETTE["dark_tx"], zorder=3.5)

    # L2 & L1 -> M_eff fusion arrows
    draw_arrow(ax, (78.20, 30.1), (78.20, 28.8), color=PALETTE["red_ec"], lw=1.45, zorder=4.8, mutation_scale=9.5)
    draw_arrow(ax, (91.00, 30.1), (91.00, 28.8), color=PALETTE["amber_ec"], lw=1.45, zorder=4.8, mutation_scale=9.5)

    # Lower Gray Mask Fusion / Pre-Sampling Box (M_eff)
    draw_box(ax, 72.3, 24.9, 24.6, 3.9, fc="#F1F5F9", ec="#64748B", lw=1.05, pad=0.18, rounding=0.45, zorder=2.5)
    ax.text(
        84.6,
        27.55,
        r"$M_{\mathrm{eff}} = M_{\mathrm{env}} \cap M_{\mathrm{vis}} \cap M_{\mathrm{bel}}$  (ordered proj.)",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["dark_tx"],
        zorder=3.5,
    )
    ax.text(
        84.6,
        25.85,
        "Unconditionally preserves yield_stop fallback",
        ha="center",
        va="center",
        fontsize=7.6,
        color=PALETTE["muted_tx"],
        zorder=3.5,
    )

    # Lower: Sec. 3.3 Safe Action & Ante-Hoc Trace
    draw_box(ax, 71.2, 15.6, 26.8, 7.2, fc=PALETTE["green_fc"], ec=PALETTE["green_ec"], lw=1.45, zorder=2.0)
    ax.text(84.6, 21.30, "Sec. 3.3: Safe Action & Ante-Hoc Trace", ha="center", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["green_tx"], zorder=3.0)
    ax.text(
        84.6,
        19.25,
        r"$a_{\mathrm{exec}} \sim \pi_\theta(\cdot \mid h_i^t,\, M_{\mathrm{eff}})$  $\to$  SUMO Digital Twin",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=PALETTE["dark_tx"],
        zorder=3.0,
    )
    ax.text(
        84.6,
        17.10,
        r"$\mathcal{E}_i^t = (\alpha_{\mathrm{attn}},\, \hat{b}_i^t,\, \{\tau_{0,1}\},\, M_{\mathrm{vis}},\, M_{\mathrm{bel}},\, a_{\mathrm{raw}},\, a_{\mathrm{exec}},\, \mathrm{reason})$",
        ha="center",
        va="center",
        fontsize=6.8,
        color=PALETTE["green_tx"],
        zorder=3.0,
    )

    # =========================================================================
    # 6. BOTTOM-LEFT/CENTER: CTDE TRAINING-ONLY MODULES (y = 1.9 .. 10.7)
    # =========================================================================
    # T1: Centralized Critic & Episode-Level Lagrangian CMDP
    draw_box(ax, 1.9, 1.9, 21.4, 8.8, fc="white", ec=PALETTE["slate_ec"], lw=1.2, ls="--", zorder=2.0)
    ax.text(12.6, 9.25, "CTDE Critic & Lagrangian CMDP", ha="center", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["slate_tx"], zorder=3.0)
    ax.text(12.6, 7.25, r"Global $s^t \in \mathbb{R}^{228} \to V_\phi(s^t),\, V_C(s^t)$", ha="center", va="center", fontsize=7.8, color=PALETTE["dark_tx"], zorder=3.0)
    ax.text(12.6, 5.15, r"$\hat{A}_{\mathrm{comb}} = \hat{A}_R - \lambda \hat{A}_C$", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["blue_tx"], zorder=3.0)
    ax.text(12.6, 3.15, r"$\lambda \leftarrow [\lambda + \eta_\lambda(\bar{J}_C - d)]_+$ ($d=0.14$)", ha="center", va="center", fontsize=7.7, color=PALETTE["muted_tx"], zorder=3.0)

    # T2: Online Belief Supervision
    draw_box(ax, 24.7, 1.9, 20.6, 8.8, fc="white", ec=PALETTE["red_ec"], lw=1.2, ls="--", zorder=2.0)
    ax.text(35.0, 9.25, "Online Belief Supervision", ha="center", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["red_tx"], zorder=3.0)
    ax.text(35.0, 7.20, r"Oracle target $y_i^t \in \{0,1\}^{18}$", ha="center", va="center", fontsize=7.8, color=PALETTE["dark_tx"], zorder=3.0)
    ax.text(35.0, 5.10, r"Weighted BCE  $\mathcal{L}_{\mathrm{bel}}(\hat{b}_i^t,\, y_i^t)$", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["red_tx"], zorder=3.0)
    ax.text(35.0, 3.15, "Trains belief online (no test leak)", ha="center", va="center", fontsize=7.6, color=PALETTE["muted_tx"], zorder=3.0)

    # T3: Closed-Loop Region-Mondrian Quantile Recalibration
    draw_box(ax, 46.7, 1.9, 20.6, 8.8, fc="white", ec=PALETTE["red_ec"], lw=1.2, ls="--", zorder=2.0)
    ax.text(57.0, 9.25, "Closed-Loop Mondrian Calib.", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["red_tx"], zorder=3.0)
    ax.text(57.0, 7.20, r"Pos./Neg. scores $(s_{e,r}^+,\, s_{e,r}^-)$", ha="center", va="center", fontsize=7.6, color=PALETTE["dark_tx"], zorder=3.0)
    ax.text(57.0, 5.10, r"Dual $(\tau_{0,r},\tau_{1,r})$ via $Q_{\ell_\pm}$ + EMA", ha="center", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["red_tx"], zorder=3.0)
    ax.text(57.0, 3.15, r"Refreshes 4 regions every $K=5$ upd.", ha="center", va="center", fontsize=7.4, color=PALETTE["muted_tx"], zorder=3.0)

    # =========================================================================
    # 7. BOTTOM-RIGHT: COMPACT STRUCTURAL CAUSAL CHAIN (DAG) (x = 71.0 .. 98.4)
    # =========================================================================
    dag_nodes = [
        (71.3, "Occluder", r"$\alpha_{\mathrm{attn}}$", PALETTE["amber_fc"], PALETTE["amber_ec"], PALETTE["amber_tx"]),
        (78.2, "LOS Shadow", r"$o_i^t$ mask", PALETTE["slate_fc"], PALETTE["slate_ec"], PALETTE["slate_tx"]),
        (85.1, "Belief", r"$p_r^t\!\geq\!\tau_{1,r}/\tau_{0,r}$", PALETTE["red_fc"], PALETTE["red_ec"], PALETTE["red_tx"]),
        (92.0, "Shield", r"$M_{\mathrm{eff}}\!\to\!a$", PALETTE["green_fc"], PALETTE["green_ec"], PALETTE["green_tx"]),
    ]
    for nx, title, sub, fc, ec, tc in dag_nodes:
        draw_box(ax, nx, 5.0, 5.9, 5.5, fc=fc, ec=ec, lw=1.15, pad=0.15, rounding=0.5, zorder=2.5)
        ax.text(nx + 2.95, 8.85, title, ha="center", va="center", fontsize=7.5, fontweight="bold", color=tc, zorder=3.5)
        ax.text(nx + 2.95, 6.55, sub, ha="center", va="center", fontsize=7.5, color=PALETTE["dark_tx"], zorder=3.5)

    for i in range(3):
        x_start = dag_nodes[i][0] + 5.9
        x_end = dag_nodes[i + 1][0]
        draw_arrow(ax, (x_start, 7.75), (x_end, 7.75), color=PALETTE["green_tx"], lw=1.35, zorder=4.5, mutation_scale=9.5)

    ax.text(
        84.7,
        2.70,
        "Auditable step-level counterfactuals (zero surrogate error)",
        ha="center",
        va="center",
        fontsize=7.7,
        style="italic",
        color=PALETTE["green_tx"],
        zorder=3.5,
    )

    # =========================================================================
    # 8. INTER-MODULE ARROWS (EXACT TARGET SUB-BOX ROUTING)
    # =========================================================================
    # Col 1 -> Col 2: o_i^t
    draw_arrow(ax, (20.5, 26.0), (23.4, 26.0), color=PALETTE["blue_tx"], lw=1.7, zorder=5.0)
    ax.text(21.95, 27.1, r"$o_i^t$", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["blue_tx"], zorder=6.0)

    # Top bypass rail: o_i^t -> directly into L1 (M_vis) top edge
    draw_polyline_arrow(
        ax,
        [(11.25, 36.4), (11.25, 37.55), (91.00, 37.55), (91.00, 34.1)],
        color=PALETTE["amber_ec"],
        lw=1.45,
        ls="-",
        zorder=4.8,
        mutation_scale=10.5,
    )
    ax.text(
        48.0,
        37.55,
        r"Direct zero-privilege kinematics $o_i^t \to M_{\mathrm{env}} \cap M_{\mathrm{vis}}$",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["amber_tx"],
        bbox=dict(boxstyle="round,pad=0.18", fc=PALETTE["blue_bg"], ec="none"),
        zorder=5.5,
    )

    # Col 2 (GRU) -> Col 3 (Actor & M3 Belief)
    draw_polyline_arrow(
        ax,
        [(41.6, 21.2), (43.1, 21.2), (43.1, 32.7), (44.6, 32.7)],
        color=PALETTE["blue_tx"],
        lw=1.6,
        zorder=5.0,
    )
    draw_arrow(ax, (41.6, 21.2), (44.6, 21.2), color=PALETTE["red_ec"], lw=1.6, zorder=5.0)
    ax.text(42.4, 22.1, r"$h_i^t$", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["blue_tx"], zorder=6.0)

    # Col 3 (M3 Belief) -> directly into L2 (M_bel) left edge: b_hat
    draw_polyline_arrow(
        ax,
        [(67.2, 21.6), (69.1, 21.6), (69.1, 32.8), (72.3, 32.8)],
        color=PALETTE["red_ec"],
        lw=1.65,
        zorder=5.0,
    )
    ax.text(68.25, 20.5, r"$\hat{b}_i^t$", ha="center", va="top", fontsize=8.0, fontweight="bold", color=PALETTE["red_tx"], zorder=6.0)

    # T3 (Closed-Loop Mondrian) -> directly into L2 (M_bel) left edge: {tau_r}
    draw_polyline_arrow(
        ax,
        [(57.0, 10.7), (57.0, 13.25), (70.0, 13.25), (70.0, 31.2), (72.3, 31.2)],
        color=PALETTE["red_ec"],
        lw=1.35,
        ls="--",
        zorder=4.8,
        mutation_scale=10.0,
    )
    ax.text(
        63.5,
        13.25,
        r"$\{(\tau_{0,r},\tau_{1,r})\}$",
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["red_tx"],
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none"),
        zorder=5.5,
    )

    # Col 3 (Actor) -> cleanly into lower gray M_eff fusion box left edge: raw logits z_i^t
    # Halo on the blue bridge cleanly separates it where it crosses the two vertical red belief/calib rails
    draw_polyline_arrow(
        ax,
        [(67.2, 33.4), (68.2, 33.4), (68.2, 26.85), (72.3, 26.85)],
        color=PALETTE["blue_tx"],
        lw=1.65,
        zorder=5.4,
        halo_color=PALETTE["blue_bg"],
    )
    ax.text(68.15, 34.15, r"$z_i^t$", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["blue_tx"], zorder=6.0)

    # Col 4 (M_eff in M4 Shield) -> Col 4 (Safe Action & Trace)
    draw_arrow(ax, (84.6, 24.9), (84.6, 22.8), color=PALETTE["green_ec"], lw=1.8, zorder=5.0, mutation_scale=11.5)

    # CTDE Dashed Arrows Upward (Training Only)
    # T1 (Critic & CMDP) -> Encoder / Actor gradient
    draw_polyline_arrow(
        ax,
        [(12.6, 10.7), (12.6, 13.25), (28.5, 13.25), (28.5, 15.6)],
        color=PALETTE["slate_ec"],
        lw=1.35,
        ls="--",
        zorder=4.8,
        mutation_scale=10.0,
    )
    ax.text(
        20.5,
        13.25,
        r"PPO + CMDP $\nabla_\theta$",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["slate_tx"],
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none"),
        zorder=5.5,
    )

    # T2 (Oracle BCE) -> M3 Belief Head
    draw_polyline_arrow(
        ax,
        [(35.0, 10.7), (35.0, 13.25), (51.0, 13.25), (51.0, 15.6)],
        color=PALETTE["red_ec"],
        lw=1.35,
        ls="--",
        zorder=4.8,
        mutation_scale=10.0,
    )
    ax.text(
        43.0,
        13.25,
        r"$\nabla \mathcal{L}_{\mathrm{bel}}$",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color=PALETTE["red_tx"],
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none"),
        zorder=5.5,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_png, dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved PDF: {out_pdf}")
    print(f"Saved PNG: {out_png}")


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    out_dir = repo_root / "docs" / "figures"
    build_figure(out_dir / "fig1_arch.pdf", out_dir / "fig1_arch.png")


if __name__ == "__main__":
    main()
