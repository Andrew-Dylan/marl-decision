#!/usr/bin/env python3
"""Auto-generate CALM-27 Part IV Markdown / LaTeX tables directly from outputs/runs/*.json.

Eliminates manual transcription errors and runs `check_stage3_gates(summary)` on every
utbm_hard_v2 arm. Supports both single-seed (s1000) and multi-seed (s0, s1, s1000)
aggregation automatically whenever additional seed JSONs exist on disk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from marl_decision.protocol import Stage3GateReport, check_stage3_gates


def _load_eval_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_row_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    s = payload["summary"]
    eps = payload.get("episode_records", [])
    cpt = s.get("collision_pair_totals", {})
    av_av = int(cpt.get("av_av", 0) or 0)
    av_hdv = int(cpt.get("av_hdv", 0) or 0)
    av_cyc = int(cpt.get("av_cyclist", 0) or 0)
    hc = int(cpt.get("hdv_cyclist", 0) or 0)
    drac20 = sum(1 for e in eps if float(e.get("av_cyclist_max_drac", 0.0) or 0.0) >= 19.999)
    av_cyc_ep_pct = (
        100.0 * sum(1 for e in eps if int(e.get("collision_pair_counts", {}).get("av_cyclist", 0) or 0) > 0) / len(eps)
        if eps
        else float(s["cyclist_collision_rate_pct"]["mean"])
    )
    gate: Stage3GateReport = check_stage3_gates(s)
    return {
        "cycc": av_cyc_ep_pct,
        "av_cyc_total": av_cyc,
        "hc_total": hc,
        "av_motor": av_av + av_hdv,
        "av_av": av_av,
        "av_hdv": av_hdv,
        "drac_mean": float(s["av_cyclist_max_drac_mps2"]["mean"]),
        "drac_p50": float(s["av_cyclist_max_drac_mps2"]["p50"]),
        "drac_p95": float(s["av_cyclist_max_drac_mps2"]["p95"]),
        "drac20": drac20,
        "ttc3": float(s["av_cyclist_ttc_risk_rate_pct"]["mean"]),
        "av_pass": float(s["av_passing_rate_pct"]["mean"]),
        "cyc_pass": float(s["cyclist_passing_rate_pct"]["mean"]),
        "to": float(s["av_timeout_rate_pct"]["mean"]),
        "inj": float(s["av_in_junction_stop_time_s"]["mean"]),
        "sl": float(s["av_stopline_stop_time_s"]["mean"]),
        "shield": float(s["shield_intervention_rate_pct"]["mean"]),
        "gridlock": float(s["gridlock_rate_pct"]["mean"]),
        "ret": float(s["mean_av_return"]["mean"]),
        "drain_c": int(s.get("drain_handed_over_av_cyclist_total", -1)),
        "drain_m": int(s.get("drain_handed_over_av_motor_total", -1)),
        "gate": gate,
    }


def _aggregate_seed_paths(paths: list[Path]) -> dict[str, Any] | None:
    existing = [p for p in paths if p.exists()]
    if not existing:
        return None
    rows = [_extract_row_metrics(_load_eval_json(p)) for p in existing]
    if len(rows) == 1:
        r = dict(rows[0])
        r["n_seeds"] = 1
        return r

    def ms(key: str) -> tuple[float, float]:
        arr = np.asarray([float(x[key]) for x in rows], dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=0))

    agg: dict[str, Any] = {"n_seeds": len(rows), "seeds_rows": rows}
    for k in ("cycc", "av_motor", "drac_mean", "drac_p50", "drac_p95", "drac20", "ttc3", "av_pass", "cyc_pass", "to", "inj", "sl", "shield", "gridlock", "ret"):
        agg[k], agg[f"{k}_std"] = ms(k)
    agg["gates_passed_seeds"] = sum(1 for x in rows if x["gate"].passed)
    return agg


def _fmt(row: dict[str, Any], key: str, prec: int = 2) -> str:
    if row["n_seeds"] == 1:
        return f"{row[key]:.{prec}f}"
    return f"{row[key]:.{prec}f} ± {row[f'{key}_std']:.{prec}f}"


def _fmt_latex_pm(row: dict[str, Any], key: str, prec: int = 2) -> str:
    if row["n_seeds"] == 1:
        return f"{row[key]:.{prec}f}"
    return f"${row[key]:.{prec}f} \\pm {row[f'{key}_std']:.{prec}f}$"


def build_table_specs(runs_dir: Path) -> dict[str, list[tuple[str, list[Path]]]]:
    """Canonical mapping from paper table rows to frozen JSON paths (auto-aggregates s0/s1/s1000)."""
    return {
        "table1_hard": [
            ("Oracle-IDM", [runs_dir / "blocker1_idm_s2000_100ep.json"]),
            ("Occluded-IDM", [runs_dir / "v8_occluded_idm_hard_s2000_100ep.json"]),
            ("IPPO", [runs_dir / "baseline_ippo_s1000/eval_hard_s2000_100ep.json"]),
            (
                "MAPPO-EntityAttn-GRU",
                [
                    runs_dir / "baseline_mappo_entity_gru_s1000/eval_hard_s2000_100ep.json",
                    runs_dir / "baseline_mappo_entity_gru_s0/eval_hard_s2000_100ep.json",
                    runs_dir / "baseline_mappo_entity_gru_s1/eval_hard_s2000_100ep.json",
                ],
            ),
            (
                "Ours (Full)",
                [
                    runs_dir / "verify_s1000/eval_hard_s2000_100ep.json",
                    runs_dir / "ours_s0/eval_hard_s2000_100ep.json",
                    runs_dir / "ours_s1/eval_hard_s2000_100ep.json",
                ],
            ),
        ],
        "table2_ablation": [
            (
                "Ours (Full)",
                [
                    runs_dir / "verify_s1000/eval_hard_s2000_100ep.json",
                    runs_dir / "ours_s0/eval_hard_s2000_100ep.json",
                    runs_dir / "ours_s1/eval_hard_s2000_100ep.json",
                ],
            ),
            ("w/o Belief", [runs_dir / "ablation_mappo_wo_belief_s1000/eval_hard_s2000_100ep.json"]),
            (
                "w/o Shield",
                [
                    runs_dir / "ablation_mappo_wo_shield_s1000/eval_hard_s2000_100ep.json",
                    runs_dir / "ablation_mappo_wo_shield_s0/eval_hard_s2000_100ep.json",
                    runs_dir / "ablation_mappo_wo_shield_s1/eval_hard_s2000_100ep.json",
                ],
            ),
            ("Static IDM Calib", [runs_dir / "ablation_mappo_static_calib_s1000/eval_hard_s2000_100ep.json"]),
        ],
        "table3_ood": [
            ("Oracle-IDM", [runs_dir / "v8_oracle_idm_trimmed_s0_100ep.json"]),
            ("Occluded-IDM", [runs_dir / "v8_occluded_idm_trimmed_s0_100ep.json"]),
            ("IPPO", [runs_dir / "baseline_ippo_s1000/eval_trimmed_s0_100ep.json"]),
            (
                "MAPPO-EntityAttn-GRU",
                [
                    runs_dir / "baseline_mappo_entity_gru_s1000/eval_trimmed_s0_100ep.json",
                    runs_dir / "baseline_mappo_entity_gru_s0/eval_trimmed_s0_100ep.json",
                    runs_dir / "baseline_mappo_entity_gru_s1/eval_trimmed_s0_100ep.json",
                ],
            ),
            ("w/o Belief", [runs_dir / "ablation_mappo_wo_belief_s1000/eval_trimmed_s0_100ep.json"]),
            (
                "Ours (Zero-Shot)",
                [
                    runs_dir / "verify_s1000/eval_trimmed_s0_100ep.json",
                    runs_dir / "ours_s0/eval_trimmed_s0_100ep.json",
                    runs_dir / "ours_s1/eval_trimmed_s0_100ep.json",
                ],
            ),
        ],
    }


def render_markdown(runs_dir: Path) -> str:
    specs = build_table_specs(runs_dir)
    out: list[str] = []

    out.append("### Table 1. Main Comparison (`utbm_hard_v2`, `seed=2000`, 100 ep)")
    out.append("| Method (n) | CycC (%) ↓ | AVMotor (/100) ↓ | CycDRAC m / p50 / p95 (`≥20`) ↓ | CycTTC<3s (%) ↓ | AVPass (%) ↑ | CycPass (%) ↑ | TO (%) ↓ | InJ / SL (s) ↓ | Shield (%) | Ret ↑ |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, paths in specs["table1_hard"]:
        r = _aggregate_seed_paths(paths)
        if r is None:
            continue
        avm = f"{int(r['av_motor'])} ({r['av_av']}+{r['av_hdv']})" if r["n_seeds"] == 1 else _fmt(r, "av_motor", 1)
        drac = f"{_fmt(r,'drac_mean')} / {_fmt(r,'drac_p50')} / {_fmt(r,'drac_p95')} ({int(round(r['drac20']))})"
        out.append(
            f"| {label} (`n={r['n_seeds']}`) | {_fmt(r,'cycc')} | {avm} | {drac} | {_fmt(r,'ttc3')} | "
            f"{_fmt(r,'av_pass')} | {_fmt(r,'cyc_pass')} | {_fmt(r,'to',1)} | {_fmt(r,'inj')} / {_fmt(r,'sl')} | "
            f"{_fmt(r,'shield')} | {_fmt(r,'ret')} |"
        )

    out.append("")
    out.append("### Table 2. From-Scratch Component Ablation & 8-Gate Audit (`utbm_hard_v2`, `seed=2000`, 100 ep)")
    out.append("| Variant (n) | CycC (%) ↓ | AVMotor (/100) ↓ | CycDRAC m / p95 (`≥20`) ↓ | CycTTC<3s (%) ↓ | AVPass (%) ↑ | TO (%) ↓ | InJ (s) ↓ | Shield (%) | 8-Gate |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for label, paths in specs["table2_ablation"]:
        r = _aggregate_seed_paths(paths)
        if r is None:
            continue
        avm = f"{int(r['av_motor'])} ({r['av_av']}+{r['av_hdv']})" if r["n_seeds"] == 1 else _fmt(r, "av_motor", 1)
        if r["n_seeds"] == 1:
            g: Stage3GateReport = r["gate"]
            gate_str = f"**{g.passed_count}/{g.total_gates} PASS**" if g.passed else f"{g.passed_count}/{g.total_gates} ({', '.join(g.failed_reasons)})"
        else:
            gate_str = f"{r['gates_passed_seeds']}/{r['n_seeds']} seeds PASS"
        out.append(
            f"| {label} (`n={r['n_seeds']}`) | {_fmt(r,'cycc')} | {avm} | {_fmt(r,'drac_mean')} / {_fmt(r,'drac_p95')} ({int(round(r['drac20']))}) | "
            f"{_fmt(r,'ttc3')} | {_fmt(r,'av_pass')} | {_fmt(r,'to',1)} | {_fmt(r,'inj')} | {_fmt(r,'shield')} | {gate_str} |"
        )

    out.append("")
    out.append("### Table 3. Zero-Shot OOD Transfer (`utbm_2int -> utbm_trimmed_v2`, `seed=0`, 100 ep)")
    out.append("| Method (n) | CycC (%) ↓ | AVMotor (/100) ↓ | CycDRAC m / p50 / p95 (`≥20`) ↓ | CycTTC<3s (%) ↓ | AVPass (%) ↑ | CycPass (%) ↑ | TO (%) ↓ | InJ / SL (s) ↓ | GL (%) ↓ | Shield (%) |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, paths in specs["table3_ood"]:
        r = _aggregate_seed_paths(paths)
        if r is None:
            continue
        avm = f"{int(r['av_motor'])}" if r["n_seeds"] == 1 else _fmt(r, "av_motor", 1)
        drac = f"{_fmt(r,'drac_mean')} / {_fmt(r,'drac_p50')} / {_fmt(r,'drac_p95')} ({int(round(r['drac20']))})"
        out.append(
            f"| {label} (`n={r['n_seeds']}`) | {_fmt(r,'cycc')} | {avm} | {drac} | {_fmt(r,'ttc3')} | "
            f"{_fmt(r,'av_pass')} | {_fmt(r,'cyc_pass')} | {_fmt(r,'to',1)} | {_fmt(r,'inj')} / {_fmt(r,'sl')} | "
            f"{_fmt(r,'gridlock',1)} | {_fmt(r,'shield')} |"
        )

    return "\n".join(out) + "\n"


def render_latex(runs_dir: Path) -> str:
    specs = build_table_specs(runs_dir)
    out: list[str] = ["% Auto-generated by scripts/calm27_tables.py from outputs/runs/*.json"]
    for key, caption in [
        ("table1_hard", "Main comparison on utbm\\_hard\\_v2 (seed=2000, 100 ep)."),
        ("table2_ablation", "From-scratch component ablation on utbm\\_hard\\_v2 (seed=2000, 100 ep)."),
        ("table3_ood", "Zero-shot OOD transfer on utbm\\_trimmed\\_v2 (seed=0, 100 ep)."),
    ]:
        out.append("\\begin{table}[t]")
        out.append("\\centering")
        out.append(f"\\caption{{{caption}}}")
        out.append("\\begin{tabular}{lrrrrrrrr}")
        out.append("\\toprule")
        out.append("Method & CycC (\\%) & AVM & CycDRAC (m/p95) & CycTTC<3s & AVPass (\\%) & TO (\\%) & InJ (s) & Shd (\\%) \\\\")
        out.append("\\midrule")
        for label, paths in specs[key]:
            r = _aggregate_seed_paths(paths)
            if r is None:
                continue
            esc = label.replace("_", "\\_")
            avm = f"{int(r['av_motor'])}" if r["n_seeds"] == 1 else _fmt_latex_pm(r, "av_motor", 1)
            out.append(
                f"{esc} & {_fmt_latex_pm(r,'cycc')} & {avm} & "
                f"{_fmt_latex_pm(r,'drac_mean')}/{_fmt_latex_pm(r,'drac_p95')} & "
                f"{_fmt_latex_pm(r,'ttc3')} & {_fmt_latex_pm(r,'av_pass')} & "
                f"{_fmt_latex_pm(r,'to',1)} & {_fmt_latex_pm(r,'inj')} & {_fmt_latex_pm(r,'shield')} \\\\"
            )
        out.append("\\bottomrule")
        out.append("\\end{tabular}")
        out.append("\\end{table}")
        out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Stage-3 gates and generate CALM-27 tables from JSONs.")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--format", choices=("markdown", "latex"), default="markdown")
    parser.add_argument("--output", type=Path, default=None, help="Optional output file path.")
    args = parser.parse_args()

    text = render_markdown(args.runs_dir) if args.format == "markdown" else render_latex(args.runs_dir)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote {args.format} tables to {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
