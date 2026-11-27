#!/usr/bin/env python3
"""Baseline gap figure: SUMO-IDM vs Random on the UTBM testbed.

Four panels, designed to be placed at ~6.5-7 in width in the weekly report:
collision rate, AV-cyclist minimum TTC, AV-cyclist TTC < 3 s, and AV passing
rate.  The data are read from the calibrated summaries in ``outputs/final3``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
IDM = "#2563eb"
RANDOM = "#dc2626"

DENSITIES = ["easy", "medium", "hard"]
LABELS = ["Easy\n12 users", "Medium\n24 users", "Hard\n36 users"]


def load(root: Path, policy: str) -> dict[str, dict]:
    out = {}
    for density in DENSITIES:
        candidates = sorted(root.glob(f"{policy}_{density}_*.json"))
        if not candidates:
            raise FileNotFoundError(f"missing {policy}_{density}_*.json in {root}")
        out[density] = json.loads(candidates[-1].read_text())["summary"]
    return out


def values(summary: dict[str, dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    mean = np.array([summary[d][key]["mean"] for d in DENSITIES], dtype=float)
    std = np.array([summary[d][key]["std"] for d in DENSITIES], dtype=float)
    return mean, std


def style(ax, title: str, ylabel: str, ylim: float, yticks: list[float]) -> None:
    ax.set_title(title, fontsize=11.4, color=INK, fontweight="bold", loc="left", pad=10)
    ax.set_ylabel(ylabel, fontsize=9.4, color=MUTED)
    ax.set_ylim(0, ylim)
    ax.set_yticks(yticks)
    ax.tick_params(axis="both", labelsize=9.0, colors=MUTED, length=2.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(LABELS, fontsize=9.0, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#cbd5e1")


def grouped_bars(ax, idm_mean, idm_sd, rnd_mean, rnd_sd, ylim, fmt, unit="", offset=0.5):
    x = np.arange(3)
    width = 0.34
    ax.bar(x - width / 2, idm_mean, width, yerr=idm_sd, capsize=2.5, color=IDM, zorder=3,
           error_kw=dict(ecolor="#1e3a8a", lw=0.8))
    ax.bar(x + width / 2, rnd_mean, width, yerr=rnd_sd, capsize=2.5, color=RANDOM, zorder=3,
           error_kw=dict(ecolor="#7f1d1d", lw=0.8))
    for xi, v in zip(x - width / 2, idm_mean):
        ax.text(xi, v + ylim * 0.018 + offset * 0, (fmt % v) + unit, ha="center", va="bottom",
                fontsize=8.2, color=INK, fontweight="bold")
    for xi, v in zip(x + width / 2, rnd_mean):
        ax.text(xi, v + ylim * 0.018, (fmt % v) + unit, ha="center", va="bottom",
                fontsize=8.2, color=INK, fontweight="bold")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/final3")
    parser.add_argument("--out", default="docs/figures/fig2_baseline_gap.png")
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()

    idm = load(Path(args.root), "idm")
    rnd = load(Path(args.root), "random")

    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.4), facecolor="white")
    fig.subplots_adjust(left=0.085, right=0.975, top=0.79, bottom=0.085, wspace=0.27, hspace=0.50)

    # A. Collision rate.
    ax = axes[0, 0]
    idm_coll, _ = values(idm, "collision_rate_pct")
    rnd_coll, _ = values(rnd, "collision_rate_pct")
    grouped_bars(ax, idm_coll, np.zeros(3), rnd_coll, np.zeros(3), 118, "%.0f", "%")
    style(ax, "A · Collision rate", "episodes with a collision (%)", 118, [0, 25, 50, 75, 100])

    # B. AV-cyclist minimum TTC.
    ax = axes[0, 1]
    idm_ttc, idm_ttc_sd = values(idm, "av_cyclist_min_ttc_s")
    rnd_ttc, rnd_ttc_sd = values(rnd, "av_cyclist_min_ttc_s")
    grouped_bars(ax, idm_ttc, idm_ttc_sd, rnd_ttc, rnd_ttc_sd, 3.5, "%.2f")
    ax.axhline(1.0, color="#f59e0b", lw=1.0, ls="--", zorder=2)
    ax.text(2.42, 1.07, "1 s", fontsize=7.2, color="#b45309", ha="right", va="bottom")
    style(ax, "B · AV–cyclist minimum TTC", "min TTC (s)", 3.5, [0, 1, 2, 3])

    # C. AV-cyclist TTC < 3 s.
    ax = axes[1, 0]
    idm_risk, idm_risk_sd = values(idm, "av_cyclist_ttc_risk_rate_pct")
    rnd_risk, rnd_risk_sd = values(rnd, "av_cyclist_ttc_risk_rate_pct")
    grouped_bars(ax, idm_risk, idm_risk_sd, rnd_risk, rnd_risk_sd, 11.5, "%.1f", "%")
    style(ax, "C · AV–cyclist TTC < 3 s", "share of co-active time (%)", 11.5, [0, 3, 6, 9])

    # D. AV passing rate.
    ax = axes[1, 1]
    idm_pass, idm_pass_sd = values(idm, "av_passing_rate_pct")
    rnd_pass, rnd_pass_sd = values(rnd, "av_passing_rate_pct")
    grouped_bars(ax, idm_pass, idm_pass_sd, rnd_pass, rnd_pass_sd, 112, "%.0f", "%")
    style(ax, "D · AV passing rate", "AVs reaching their destination (%)", 112, [0, 25, 50, 75, 100])

    # Header.
    fig.text(0.02, 0.965, "BASELINES  ·  WHAT THE LEARNED POLICY MUST BEAT", fontsize=8.6, color="#dc2626",
             fontweight="bold", va="top")
    fig.text(0.02, 0.925, "IDM is safe but leaves little margin; Random is unsafe even at low density",
             fontsize=18, color=INK, fontweight="bold", va="top")
    fig.text(
        0.02,
        0.892,
        "Mean ± s.d. over 100 IDM runs and 20 Random runs per density. At Hard, IDM keeps 0% collisions but its "
        "AV–cyclist minimum TTC falls to 1.22 s\nand 4.6% of co-active time is already below 3 s. Random reaches the "
        "opposite corner: far more collisions and fewer arrivals.",
        fontsize=8.4,
        color=MUTED,
        va="top",
        linespacing=1.35,
    )
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=IDM),
        plt.Rectangle((0, 0), 1, 1, facecolor=RANDOM),
    ]
    fig.legend(handles, ["SUMO-IDM (100 runs)", "Random (20 runs)"], loc="upper right",
               bbox_to_anchor=(0.985, 0.985), frameon=False, fontsize=8.2, ncol=2,
               handlelength=1.4, columnspacing=1.4)

    fig.text(0.02, 0.018,
             "Source: outputs/final3/  ·  UTBM two-intersection testbed  ·  2026-11-27",
             fontsize=7.0, color="#94a3b8", va="bottom")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"[ok] wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
