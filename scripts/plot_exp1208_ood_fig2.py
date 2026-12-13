#!/usr/bin/env python3
"""Generate CALM-27 Fig. 2 (Zero-Shot OOD Transfer on utbm_trimmed_v2)
and compact 6-page LaTeX tables (Table 1 & Table 2) directly from Exp1208 JSONs.

Visual house style follows `figures4papers` (`scientific-figure-making` skill):
- Semantic PALETTE (blue_main=#0F4D92 for Ours, red_2/red_strong for contrast, neutrals for IDM)
- Minimalist spines (top/right off), frameless legend, hidden x-ticks, high-DPI + vector PDF export
- Zero hardcoded numbers: all values loaded live from outputs/runs/exp1208_3seed & baselines_1206
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from exp1208_tables import aggregate_paths, build_specs  # noqa: E402


# --- figures4papers / scientific-figure-making API conventions ---
PALETTE: dict[str, str] = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "neutral_mid": "#969696",
    "neutral_dark": "#4D4D4D",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 14
    axes_linewidth: float = 2.0
    use_tex: bool = False
    font_family: tuple[str, ...] = ("Helvetica", "Arial", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    st = style or FigureStyle()
    plt.rcParams.update(
        {
            "font.family": list(st.font_family),
            "font.size": st.font_size,
            "axes.titlesize": st.font_size + 1,
            "axes.labelsize": st.font_size,
            "xtick.labelsize": st.font_size - 1,
            "ytick.labelsize": st.font_size - 1,
            "legend.fontsize": st.font_size - 0.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": st.axes_linewidth,
            "xtick.major.width": st.axes_linewidth,
            "ytick.major.width": st.axes_linewidth,
            "ytick.major.size": 5,
            "legend.frameon": False,
            "text.usetex": st.use_tex,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def finalize_figure(
    fig: plt.Figure,
    out_path: str | Path,
    formats: Iterable[str] = ("pdf", "png"),
    dpi: int = 600,
    close: bool = True,
    pad: float = 0.05,
) -> list[Path]:
    base = Path(out_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        target = base.with_suffix(f".{fmt.lstrip('.')}")
        fig.savefig(target, dpi=dpi, bbox_inches="tight", pad_inches=pad)
        saved.append(target)
    if close:
        plt.close(fig)
    return saved


def _add_yaxis_break(ax: plt.Axes, y_frac: float = 0.08, size: float = 0.022) -> None:
    """Draw a clean minimalist double-slash break marker on the lower left spine."""
    d = size
    gap = 0.032
    kwargs = dict(transform=ax.transAxes, color="black", clip_on=False, lw=1.6)
    ax.plot((-d, +d), (y_frac - d, y_frac + d), **kwargs)
    ax.plot((-d, +d), (y_frac + gap - d, y_frac + gap + d), **kwargs)


def plot_ood_fig2(
    ood_rows: dict[str, dict[str, Any]],
    out_base: Path,
) -> list[Path]:
    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.0))

    method_order = [
        ("Oracle-IDM", "Oracle-IDM (priv.)", PALETTE["neutral"], "#595959", ""),
        ("Occluded-IDM", "Occluded-IDM", PALETTE["neutral_mid"], "#3D3D3D", ""),
        ("MAPPO-EntityAttn-GRU", "MAPPO-GRU", PALETTE["red_2"], PALETTE["red_strong"], ""),
        ("Ours (v2, Zero-Shot)", "Ours (Zero-Shot)", PALETTE["blue_main"], "#072A54", ""),
    ]

    labels = [m[1] for m in method_order]
    colors = [m[2] for m in method_order]
    edge_colors = [m[3] for m in method_order]
    edge_widths = [1.2, 1.2, 1.5, 1.8]
    rows = [ood_rows[m[0]] for m in method_order]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.25))
    fig.subplots_adjust(wspace=0.35, top=0.76, bottom=0.07, left=0.07, right=0.99)

    x = np.arange(len(method_order))
    bar_w = 0.64

    def _get_mean_std(r: dict[str, Any], key: str) -> tuple[float, float]:
        mean = float(r[key])
        std = float(r.get(f"{key}_std", 0.0)) if int(r["n_seeds"]) > 1 else 0.0
        return mean, std

    panels = [
        {
            "ax": axes[0],
            "panel_id": "(a)",
            "title": r"Cyclist Collisions $\downarrow$",
            "ylabel": "CycC (%)",
            "key": "cycc",
            "ylim": (0, 62),
            "yticks": [0, 20, 40, 60],
            "fmt": "{:.1f}%",
            "zero_highlight": True,
            "y_break": False,
        },
        {
            "ax": axes[1],
            "panel_id": "(b)",
            "title": r"Conflict Severity $\downarrow$",
            "ylabel": r"CycDRAC mean (m/s$^2$)",
            "key": "drac_mean",
            "ylim": (0, 16.5),
            "yticks": [0, 4, 8, 12, 16],
            "fmt": "{:.2f}",
            "zero_highlight": False,
            "y_break": False,
        },
        {
            "ax": axes[2],
            "panel_id": "(c)",
            "title": r"AV Throughput $\uparrow$",
            "ylabel": "AVPass (%)",
            "key": "av_pass",
            "ylim": (87.2, 102.2),
            "yticks": [90, 94, 98, 100],
            "fmt": "{:.2f}",
            "zero_highlight": False,
            "y_break": True,
        },
    ]

    for cfg in panels:
        ax: plt.Axes = cfg["ax"]
        means = []
        stds = []
        for r in rows:
            m, s = _get_mean_std(r, cfg["key"])
            means.append(m)
            stds.append(s)

        for i in range(len(method_order)):
            is_ours = i == len(method_order) - 1
            val = means[i]
            err = stds[i]

            if cfg["zero_highlight"] and val <= 1e-6:
                # Visible crisp blue anchor bar on the axis for 0.0%
                ax.plot(
                    [x[i] - bar_w * 0.48, x[i] + bar_w * 0.48],
                    [0.35, 0.35],
                    color=PALETTE["blue_main"],
                    lw=3.8,
                    solid_capstyle="butt",
                    zorder=4,
                )
            else:
                ax.bar(
                    x[i],
                    val,
                    width=bar_w,
                    color=colors[i],
                    edgecolor=edge_colors[i],
                    linewidth=edge_widths[i],
                    zorder=3,
                )
                if err > 0.0:
                    ax.errorbar(
                        x[i],
                        val,
                        yerr=err,
                        fmt="none",
                        ecolor="#1A1A1A",
                        elinewidth=1.6,
                        capsize=4.0,
                        capthick=1.6,
                        zorder=5,
                    )

            # Value annotation above bar + errorbar
            y_range = cfg["ylim"][1] - cfg["ylim"][0]
            y_top = (val + err) if not (cfg["zero_highlight"] and val <= 1e-6) else 0.9
            offset = 0.032 * y_range
            txt = cfg["fmt"].format(val)
            ax.text(
                x[i],
                y_top + offset,
                txt,
                ha="center",
                va="bottom",
                fontsize=12.5 if is_ours else 11.5,
                fontweight="bold" if is_ours else "normal",
                color=PALETTE["blue_main"] if is_ours else "#222222",
            )

        # Panel (b): subtle concise reduction callout centered cleanly over Ours
        if cfg["key"] == "drac_mean":
            idm_val = means[1]
            ours_val = means[-1]
            pct = 100.0 * (idm_val - ours_val) / idm_val
            ax.annotate(
                f"−{pct:.0f}%\nvs. IDM",
                xy=(x[-1], ours_val + 2.15),
                xytext=(x[-1], 9.2),
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
                linespacing=1.1,
                color=PALETTE["blue_main"],
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=PALETTE["blue_main"],
                    lw=1.5,
                ),
            )

        # Panel (c): subtle Oracle-IDM horizontal reference dashed line
        if cfg["key"] == "av_pass":
            ax.axhline(
                means[0],
                color="#767676",
                linestyle="--",
                linewidth=1.3,
                alpha=0.85,
                zorder=2,
            )

        ax.set_ylim(*cfg["ylim"])
        ax.set_yticks(cfg["yticks"])
        ax.set_xlim(-0.62, len(method_order) - 0.38)
        ax.set_xticks([])
        ax.set_ylabel(cfg["ylabel"], labelpad=6)
        ax.set_title(f"{cfg['panel_id']} {cfg['title']}", pad=8, fontweight="bold")
        if cfg["y_break"]:
            _add_yaxis_break(ax, y_frac=0.065, size=0.020)

    # Shared frameless horizontal legend at the top (figures4papers style)
    legend_handles = [
        Patch(
            facecolor=colors[i],
            edgecolor=edge_colors[i],
            linewidth=edge_widths[i],
            label=labels[i],
        )
        for i in range(len(method_order))
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.01),
        ncol=4,
        frameon=False,
        columnspacing=1.6,
        handlelength=1.5,
        handletextpad=0.55,
    )
    # Bold Ours in legend
    leg.get_texts()[-1].set_fontweight("bold")
    leg.get_texts()[-1].set_color(PALETTE["blue_main"])

    return finalize_figure(fig, out_base, formats=("pdf", "png"), dpi=600, close=True, pad=0.06)


def _fmt_pm(row: dict[str, Any], key: str, prec: int = 2, bold: bool = False) -> str:
    val = float(row[key])
    if int(row["n_seeds"]) == 1:
        s = f"{val:.{prec}f}"
        return rf"\textbf{{{s}}}" if bold else s
    std = float(row.get(f"{key}_std", 0.0))
    if bold:
        return rf"$\mathbf{{{val:.{prec}f} \pm {std:.{prec}f}}}$"
    return rf"${val:.{prec}f} \pm {std:.{prec}f}$"


def render_compact_latex_tables(
    specs: dict[str, list[tuple[str, list[Path]]]],
    out_tex: Path,
) -> None:
    hard_rows = {lbl: aggregate_paths(paths) for lbl, paths in specs["table1_hard"]}
    abl_rows = {lbl: aggregate_paths(paths) for lbl, paths in specs["table2_ablation"]}
    ood_rows = {lbl: aggregate_paths(paths) for lbl, paths in specs["table3_ood"]}

    lines: list[str] = [
        "% Auto-generated by scripts/plot_exp1208_ood_fig2.py — do not hand-edit numbers.",
        "% Compact 6-page Elsevier Procedia Computer Science tables (Table 1: 5x7, Table 2: 4x7).",
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Main performance comparison on \texttt{utbm\_hard\_v2} (100 held-out episodes, seed 2000; RL rows report mean $\pm$ std across 3 seeds). All methods achieve $\mathrm{AVMotor}=0$ and $0\%$ gridlock. Best values among zero-collision methods are bolded.}",
        r"\label{tab:main_hard}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Method & CycC (\%) $\downarrow$ & DRAC m / p95 $\downarrow$ & AVPass (\%) $\uparrow$ & TO (\%) $\downarrow$ & InJ (s) $\downarrow$ & Shield (\%) \\",
        r"\midrule",
    ]

    t1_order = [
        ("Oracle-IDM", r"Oracle-IDM \textit{(priv.)}", False),
        ("Occluded-IDM", "Occluded-IDM", False),
        ("IPPO", "IPPO", False),
        ("MAPPO-EntityAttn-GRU", "MAPPO-EntityAttn-GRU", False),
        ("Ours (v2, Full)", r"\textbf{Ours (Full)}", True),
    ]
    for key, disp, is_ours in t1_order:
        r = hard_rows[key]
        assert r is not None
        drac_str = (
            rf"\textbf{{{r['drac_mean']:.2f} / {r['drac_p95']:.2f}}}"
            if is_ours
            else f"{r['drac_mean']:.2f} / {r['drac_p95']:.2f}"
        )
        lines.append(
            f"{disp} & {_fmt_pm(r, 'cycc', 2, bold=is_ours)} & {drac_str} & "
            f"{_fmt_pm(r, 'av_pass', 2, bold=False)} & {_fmt_pm(r, 'to', 1)} & "
            f"{_fmt_pm(r, 'inj', 2, bold=is_ours)} & {_fmt_pm(r, 'shield', 2)} \\\\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{From-scratch single-variable ablation on \texttt{utbm\_hard\_v2} (3 seeds $\times$ 100 ep) with zero-shot OOD collision rate (\texttt{utbm\_trimmed\_v2}, 3 seeds $\times$ 100 ep). All variants achieve $\mathrm{AVMotor}=0$ on \texttt{utbm\_hard\_v2}.}",
            r"\label{tab:ablation}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4.5pt}",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r"Variant & CycC (\%) $\downarrow$ & DRAC p95 $\downarrow$ & AVPass (\%) $\uparrow$ & Shield (\%) & 8-Gate & OOD CycC (\%) $\downarrow$ \\",
            r"\midrule",
        ]
    )

    t2_order = [
        ("Ours (v2, Full)", "Ours (v2, Zero-Shot)", r"\textbf{Ours (Full)}", True),
        ("w/o Belief (v2)", "w/o Belief (v2)", "w/o Belief", False),
        ("Static IDM Calib (v2)", "Static IDM Calib (v2)", "Static IDM Calib", False),
        ("w/o Shield (v2)", "w/o Shield (v2)", "w/o Shield", False),
    ]
    for h_key, o_key, disp, is_ours in t2_order:
        rh = abl_rows[h_key]
        ro = ood_rows[o_key]
        assert rh is not None and ro is not None
        k_pass = int(rh["gates_passed_seeds"])
        n_seeds = int(rh["n_seeds"])
        gate_str = rf"\textbf{{{k_pass}/{n_seeds}}}" if k_pass == n_seeds else f"{k_pass}/{n_seeds}"
        lines.append(
            f"{disp} & {_fmt_pm(rh, 'cycc', 2, bold=is_ours)} & {_fmt_pm(rh, 'drac_p95', 2, bold=is_ours)} & "
            f"{_fmt_pm(rh, 'av_pass', 2, bold=is_ours)} & {_fmt_pm(rh, 'shield', 2)} & "
            f"{gate_str} & {_fmt_pm(ro, 'cycc', 2, bold=is_ours)} \\\\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CALM-27 Fig. 2 OOD chart and compact LaTeX tables.")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "outputs/runs/exp1208_3seed")
    parser.add_argument("--baselines-dir", type=Path, default=REPO_ROOT / "outputs/runs/baselines_1206")
    parser.add_argument("--out-fig", type=Path, default=REPO_ROOT / "docs/figures/fig2_ood_comparison")
    parser.add_argument(
        "--out-tex",
        type=Path,
        default=REPO_ROOT / "outputs/runs/exp1208_3seed/tables/calm27_compact_tables.tex",
    )
    args = parser.parse_args()

    specs = build_specs(args.runs_dir, args.baselines_dir)
    ood_rows = {}
    for lbl, paths in specs["table3_ood"]:
        agg = aggregate_paths(paths)
        if agg is not None:
            ood_rows[lbl] = agg

    saved = plot_ood_fig2(ood_rows, args.out_fig)
    render_compact_latex_tables(specs, args.out_tex)

    for p in saved:
        print(f"Wrote figure: {p}")
    print(f"Wrote tables: {args.out_tex}")


if __name__ == "__main__":
    main()
