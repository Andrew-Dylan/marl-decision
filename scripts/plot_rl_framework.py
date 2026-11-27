#!/usr/bin/env python3
"""One-slide explanation of the AV-cyclist Dec-POMDP used in this project.

The figure is deliberately non-technical at the top (closed loop) and precise
at the bottom (53-D observation, 7 actions, reward terms), so it can be used in
a weekly report or a supervision meeting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#0f172a"
MUTED = "#475569"
LIGHT = "#94a3b8"


def box(ax, x, y, w, h, face, edge, title, body, title_size=12.5, body_size=8.8, radius=0.018):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.1,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h - 0.030,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        color=INK,
        fontweight="bold",
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h - 0.070,
        body,
        ha="center",
        va="top",
        fontsize=body_size,
        color=MUTED,
        linespacing=1.5,
        zorder=4,
    )


def arrow(ax, start, end, color="#334155", style="-|>", lw=1.4, ls="-", rad=0.0, label=None, label_offset=(0, 0)):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=13,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
        shrinkA=4,
        shrinkB=4,
    )
    ax.add_patch(patch)
    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, fontsize=8.4, color=color, ha="center", va="center", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/figures/fig3_rl_framework.png")
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()

    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(16, 10), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ------------------------------------------------------------------ #
    # Header
    # ------------------------------------------------------------------ #
    ax.text(0.035, 0.965, "METHOD  ·  AV–CYCLIST DECISION MAKING", fontsize=8.6, color="#dc2626",
            fontweight="bold", va="top")
    ax.text(0.035, 0.925, "A shared policy, learned from interaction", fontsize=24, color=INK,
            fontweight="bold", va="top")
    ax.text(
        0.035,
        0.870,
        "Each AV sees only its own neighbourhood, acts at 5 Hz, and is rewarded for protecting cyclists without stopping the arterial.",
        fontsize=9.8,
        color=MUTED,
        va="top",
        linespacing=1.45,
    )
    ax.plot([0.035, 0.965], [0.815, 0.815], color="#e2e8f0", lw=1.0)

    # ------------------------------------------------------------------ #
    # Closed loop
    # ------------------------------------------------------------------ #
    box(ax, 0.045, 0.470, 0.205, 0.185, "#eef2f7", "#94a3b8",
        "SUMO environment",
        "4–11 AVs · 2–6 cyclists\n6–19 HDVs · 10 signal heads\n10 Hz physics",
        title_size=12.0, body_size=8.3)
    box(ax, 0.345, 0.620, 0.235, 0.145, "#e0f2fe", "#0284c7",
        "Observation  $o_i$",
        "53-D, ego-centred, purely relative\nno global $(x,y)$, no absolute heading",
        title_size=12.0, body_size=8.3)
    box(ax, 0.705, 0.470, 0.235, 0.185, "#ede9fe", "#7c3aed",
        "Shared policy  $\\pi_\\theta$",
        "one actor for all AVs\ncentral critic only in training",
        title_size=12.0, body_size=8.3)
    box(ax, 0.345, 0.315, 0.235, 0.145, "#ffedd5", "#ea580c",
        "Action  $a_i$",
        "7 discrete high-level actions\nkeep · accel · decel · yield · lane",
        title_size=12.0, body_size=8.3)

    # Reward badge.
    ax.text(0.575, 0.585, "reward  $r_t$\nsafety · efficiency · comfort", fontsize=8.6, color="#dc2626",
            ha="center", va="center", linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#fecaca"))

    # Loop arrows.
    arrow(ax, (0.250, 0.600), (0.345, 0.670), label="$o_i$", label_offset=(0.0, 0.022))
    arrow(ax, (0.580, 0.690), (0.705, 0.600), label="policy", label_offset=(0.0, 0.028))
    arrow(ax, (0.705, 0.510), (0.580, 0.400), label="$a_i$", label_offset=(0.0, -0.028))
    arrow(ax, (0.345, 0.385), (0.250, 0.490), label="state transition", label_offset=(0.0, -0.030))
    arrow(ax, (0.250, 0.535), (0.705, 0.535), color="#dc2626", ls="--", lw=1.1,
          label="$r_t$ (learning signal)", label_offset=(0.0, 0.030))

    # CTDE note.
    ax.text(0.822, 0.440, "CTDE: the critic sees the 228-D\nregion state during training;\nthe actor stays local at test time.\n\nv1 shown; v2 adds occlusion + belief.",
            fontsize=7.6, color="#6d28d9", ha="center", va="top", linespacing=1.45)

    # ------------------------------------------------------------------ #
    # Bottom cards
    # ------------------------------------------------------------------ #
    card_y, card_h = 0.055, 0.235
    cards = [
        (0.045, 0.285, "1 · What the AV sees", "53 numbers, all relative to the AV"),
        (0.360, 0.280, "2 · What the AV can do", "7 actions, 5 Hz, invalid actions masked"),
        (0.670, 0.295, "3 · What it is rewarded for", "safety first, then progress, then comfort"),
    ]
    for x, w, title, subtitle in cards:
        ax.add_patch(FancyBboxPatch((x, card_y), w, card_h,
                                    boxstyle="round,pad=0.006,rounding_size=0.012",
                                    facecolor="white", edgecolor="#e2e8f0", linewidth=1.0, zorder=2))
        ax.text(x + 0.018, card_y + card_h - 0.022, title, fontsize=10.4, color=INK, fontweight="bold",
                va="top", zorder=3)
        ax.text(x + 0.018, card_y + card_h - 0.053, subtitle, fontsize=7.6, color=LIGHT, va="top", zorder=3)

    # Card 1: observation bar.
    ox, oy, ow, oh = 0.062, 0.195, 0.250, 0.040
    segments = [
        (6, "#0ea5e9", "ego 6"),
        (3, "#38bdf8", "turn 3"),
        (2, "#7dd3fc", "TLS 2"),
        (12, "#f59e0b", "cyclists 12"),
        (30, "#fb923c", "vehicles 30"),
    ]
    total = sum(s[0] for s in segments)
    cx = ox
    for value, color, _ in segments:
        w = ow * value / total
        ax.add_patch(plt.Rectangle((cx, oy), w, oh, facecolor=color, edgecolor="white", linewidth=0.8, zorder=3))
        cx += w
    ax.text(0.062, 0.160, "ego 6  ·  turn 3  ·  TLS 2  ·  2 cyclists × 6  ·  5 vehicles × 6  =  53",
            fontsize=6.9, color=MUTED, va="top")
    ax.text(0.062, 0.120, "2 nearest cyclists and 5 conflict vehicles are\nencoded with an observed mask; no global (x, y).",
            fontsize=7.3, color=MUTED, va="top", linespacing=1.45)
    ax.text(0.062, 0.072, "Masks distinguish real neighbours from zero padding.",
            fontsize=6.8, color=LIGHT, va="top", style="italic")

    # Card 2: action chips.
    chips = ["keep", "accel\n+2.0", "strong\n+2.5", "decel\n−1.0", "yield\n−3.5", "lane\nleft", "lane\nright"]
    for i, chip in enumerate(chips):
        col = i % 4
        row = i // 4
        x = 0.378 + col * 0.066
        y = 0.195 - row * 0.055
        face = "#fff7ed" if i not in (5, 6) else "#f1f5f9"
        edge = "#fdba74" if i not in (5, 6) else "#cbd5e1"
        ax.text(x, y, chip, fontsize=6.8, color=INK, ha="center", va="center", linespacing=1.25,
                bbox=dict(boxstyle="round,pad=0.30", facecolor=face, edgecolor=edge, linewidth=0.8))
    ax.text(0.378, 0.105, "zero-drift:  +2.0 +2.5 −1.0 −3.5 = 0\nmask: red light · illegal lane · dilemma zone",
            fontsize=7.1, color=MUTED, va="top", linespacing=1.45)
    ax.text(0.378, 0.068, "Masking keeps the policy inside physically legal actions.",
            fontsize=6.8, color=LIGHT, va="top", style="italic")

    # Card 3: reward rows.
    rewards = [
        ("collision", "−100 / −200 (cyclist)", "#dc2626"),
        ("TTC < 3 s", "exponential penalty", "#ea580c"),
        ("speed + progress", "+1.0 / +0.5", "#16a34a"),
        ("safe arrival", "+20", "#16a34a"),
        ("cyclist comfort", "−3.0 if forced braking", "#dc2626"),
        ("idle (unjustified)", "−0.2", "#64748b"),
    ]
    for i, (name, value, color) in enumerate(rewards):
        y = 0.205 - i * 0.025
        ax.text(0.686, y, name, fontsize=7.2, color=MUTED, va="center")
        ax.text(0.842, y, value, fontsize=7.2, color=color, va="center", fontweight="bold")
    ax.plot([0.684, 0.950], [0.072, 0.072], color="#e2e8f0", lw=0.8)
    ax.text(0.686, 0.065, "scaled by 0.1 per decision step", fontsize=6.8, color=LIGHT, va="top")

    # ------------------------------------------------------------------ #
    # Footer
    # ------------------------------------------------------------------ #
    ax.plot([0.035, 0.965], [0.035, 0.035], color="#e2e8f0", lw=1.0)
    ax.text(
        0.035,
        0.018,
        "Training: IPPO (local critic) vs MAPPO (CTDE, 228-D global state)  ·  3 densities (12 / 24 / 36 road users)  ·  5 seeds  ·  "
        "evaluation: collisions, AV–cyclist MinTTC, TTC < 3 s, passing rate, stop time",
        fontsize=7.4,
        color=LIGHT,
        va="bottom",
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"[ok] wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
