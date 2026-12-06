"""IEEE ITSC / IEEE IV conference evaluation, ablation, and LaTeX table generator.

Evaluates baselines and ablations across:
  1. Belfort 2-Intersection Hard Benchmark (`configs/env/utbm_hard_v2.yaml`, 100 ep)
  2. Belfort 1.3 km Zero-Shot OOD Loop (`configs/env/utbm_trimmed_v2.yaml`, 100 ep)
  3. Belfort 5-Scenario Urban Stress Suite (`tests/test_belfort_intersections.py`, 40 cases)

Outputs JSON reports, Markdown tables, and IEEE two-column LaTeX (`table*`) tables covering
Safety (Coll, CycTTC<3s, PET<1.5s, MinPET), Efficiency (AVPass, Gridlock, Speed, StopT, InJ),
Smoothness (CycDRAC mean/p95, Mean |Jerk|, Speed Std), and Real-Time latency (ms/step).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


BENCHMARKS: tuple[tuple[str, str, int], ...] = (
    ("hard_s2000", "configs/env/utbm_hard_v2.yaml", 2000),
    ("ood_s0", "configs/env/utbm_trimmed_v2.yaml", 0),
)


def _method_specs(checkpoint: str) -> list[dict[str, Any]]:
    return [
        {
            "key": "oracle_idm",
            "label": "Oracle-IDM (Privileged)",
            "policy": "idm",
            "extra_args": [],
        },
        {
            "key": "occluded_idm",
            "label": "Occluded-IDM (LOS-Blind)",
            "policy": "occluded_idm",
            "extra_args": [],
        },
        {
            "key": "mappo_no_shield",
            "label": "MAPPO + Belief (w/o Shield)",
            "policy": "checkpoint",
            "extra_args": ["--checkpoint", checkpoint, "--no-shield"],
        },
        {
            "key": "ours_conformal_shield",
            "label": "Ours (Belief + Conformal Shield)",
            "policy": "checkpoint",
            "extra_args": ["--checkpoint", checkpoint],
        },
    ]


def _run_eval(
    *,
    env_config: str,
    policy: str,
    extra_args: list[str],
    episodes: int,
    seed: int,
    num_workers: int,
    out_json: Path,
    skip_existing: bool,
) -> dict[str, Any]:
    if skip_existing and out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_baseline.py"),
        "--env-config",
        env_config,
        "--policy",
        policy,
        "--backend",
        "libsumo",
        "--episodes",
        str(episodes),
        "--seed",
        str(seed),
        "--num-workers",
        str(num_workers),
        "--no-progress",
        "--output-json",
        str(out_json),
        *extra_args,
    ]
    t0 = time.perf_counter()
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
    print(f"[DONE] {out_json.name} in {time.perf_counter() - t0:.1f}s", flush=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def _run_belfort_stress_suite() -> dict[str, Any]:
    """Run all 40 Belfort closed-loop urban stress scenarios and summarize per family."""
    t0 = time.perf_counter()
    loader = unittest.defaultTestLoader
    suite = loader.discover(str(REPO_ROOT / "tests"), pattern="test_belfort_intersections.py")
    res = unittest.TestResult()
    suite.run(res)
    elapsed = time.perf_counter() - t0
    return {
        "total_cases": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "passed": res.wasSuccessful(),
        "elapsed_s": round(elapsed, 3),
    }


def _m(summary: dict[str, Any], key: str, field: str = "mean", default: float = 0.0) -> float:
    block = summary.get(key)
    if isinstance(block, dict):
        val = block.get(field)
        return float(val) if val is not None else default
    return default


def _format_markdown_table(title: str, rows: list[tuple[str, dict[str, Any]]]) -> str:
    header = (
        f"### {title}\n\n"
        "| Method | AV Coll% | CycC% | CycTTC<3s% | PET<1.5s% | MinPET(s) | "
        "AVPass% | GL% | AVSpd | StopT(s) | InJ(s) | CycDRAC (m/p95) | Mean \\|Jerk\\| | SpdStd | ms/step |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = [header]
    for label, s in rows:
        lines.append(
            f"| {label} "
            f"| {_m(s, 'av_involved_collision_rate_pct'):.1f} "
            f"| {_m(s, 'cyclist_collision_rate_pct'):.1f} "
            f"| {_m(s, 'av_cyclist_ttc_risk_rate_pct'):.2f} "
            f"| {_m(s, 'av_cyclist_pet_below_1p5s_ep_pct'):.1f} "
            f"| {_m(s, 'av_cyclist_min_pet_s'):.2f} "
            f"| {_m(s, 'av_passing_rate_pct'):.2f} "
            f"| {_m(s, 'gridlock_rate_pct'):.1f} "
            f"| {_m(s, 'av_mean_speed_mps'):.2f} "
            f"| {_m(s, 'av_mean_stop_time_s'):.2f} "
            f"| {_m(s, 'av_in_junction_stop_time_s'):.2f} "
            f"| {_m(s, 'av_cyclist_max_drac_mps2'):.2f} / {_m(s, 'av_cyclist_max_drac_mps2', 'p95'):.2f} "
            f"| {_m(s, 'av_mean_abs_jerk_mps3'):.2f} "
            f"| {_m(s, 'av_speed_std_mps'):.2f} "
            f"| {_m(s, 'mean_inference_ms'):.2f} |\n"
        )
    return "".join(lines)


def _format_latex_table(caption: str, label_tag: str, rows: list[tuple[str, dict[str, Any]]]) -> str:
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label_tag}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccccccc}",
        "\\toprule",
        "Method & AV Coll (\\%) $\\downarrow$ & CycC (\\%) $\\downarrow$ & CycTTC$<$3s (\\%) $\\downarrow$ "
        "& PET$<$1.5s (\\%) $\\downarrow$ & MinPET (s) $\\uparrow$ & AVPass (\\%) $\\uparrow$ "
        "& GL (\\%) $\\downarrow$ & Speed (m/s) $\\uparrow$ & StopT (s) $\\downarrow$ "
        "& InJ (s) $\\downarrow$ & CycDRAC m/p95 $\\downarrow$ & $|$Jerk$|$ (m/s$^3$) $\\downarrow$ "
        "& Infer (ms) \\\\",
        "\\midrule",
    ]
    for label, s in rows:
        tex_label = label.replace("_", "\\_").replace("%", "\\%")
        lines.append(
            f"{tex_label} & "
            f"{_m(s, 'av_involved_collision_rate_pct'):.1f} & "
            f"{_m(s, 'cyclist_collision_rate_pct'):.1f} & "
            f"{_m(s, 'av_cyclist_ttc_risk_rate_pct'):.2f} & "
            f"{_m(s, 'av_cyclist_pet_below_1p5s_ep_pct'):.1f} & "
            f"{_m(s, 'av_cyclist_min_pet_s'):.2f} & "
            f"{_m(s, 'av_passing_rate_pct'):.2f} & "
            f"{_m(s, 'gridlock_rate_pct'):.1f} & "
            f"{_m(s, 'av_mean_speed_mps'):.2f} & "
            f"{_m(s, 'av_mean_stop_time_s'):.2f} & "
            f"{_m(s, 'av_in_junction_stop_time_s'):.2f} & "
            f"{_m(s, 'av_cyclist_max_drac_mps2'):.2f}/{_m(s, 'av_cyclist_max_drac_mps2', 'p95'):.2f} & "
            f"{_m(s, 'av_mean_abs_jerk_mps3'):.2f} & "
            f"{_m(s, 'mean_inference_ms'):.2f} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run IEEE ITSC / IV conference ablation matrix.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/runs/cyc_opt_v5_s1000/best_model.pt",
        help="Trained checkpoint path for proposed method & w/o-shield ablation.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/conference_itsc",
        help="Directory to write JSON reports, Markdown summary, and LaTeX tables.",
    )
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per benchmark.")
    parser.add_argument("--num-workers", type=int, default=16, help="Parallel libsumo workers.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing JSON files in --out-dir instead of re-running.",
    )
    args = parser.parse_args(argv)

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = _method_specs(args.checkpoint)

    all_tables_md: list[str] = ["# IEEE ITSC / IV Conference Experiment Results\n\n"]
    all_tables_tex: list[str] = []

    for bench_key, env_cfg, seed in BENCHMARKS:
        rows: list[tuple[str, dict[str, Any]]] = []
        for spec in specs:
            out_json = out_dir / f"{bench_key}__{spec['key']}_{args.episodes}ep.json"
            data = _run_eval(
                env_config=env_cfg,
                policy=spec["policy"],
                extra_args=spec["extra_args"],
                episodes=args.episodes,
                seed=seed,
                num_workers=args.num_workers,
                out_json=out_json,
                skip_existing=args.skip_existing,
            )
            rows.append((spec["label"], data["summary"]))
        title = (
            f"Belfort 2-Intersection Hard Benchmark ({args.episodes} ep, seed={seed})"
            if bench_key == "hard_s2000"
            else f"Belfort 1.3 km Zero-Shot OOD Transfer ({args.episodes} ep, seed={seed})"
        )
        all_tables_md.append(_format_markdown_table(title, rows) + "\n")
        all_tables_tex.append(
            _format_latex_table(
                caption=title,
                label_tag=f"tab:{bench_key}",
                rows=rows,
            )
        )

    belfort_stress = _run_belfort_stress_suite()
    all_tables_md.append(
        "### Belfort 5-Scenario Urban Stress Suite (Closed-Loop Headless)\n\n"
        f"- Total parameterized cases: **{belfort_stress['total_cases']}**\n"
        f"- Passed: **{belfort_stress['total_cases'] - belfort_stress['failures'] - belfort_stress['errors']} / {belfort_stress['total_cases']}** "
        f"(`elapsed={belfort_stress['elapsed_s']}s`)\n"
    )

    md_path = out_dir / "conference_tables.md"
    tex_path = out_dir / "conference_tables.tex"
    md_path.write_text("\n".join(all_tables_md), encoding="utf-8")
    tex_path.write_text("\n".join(all_tables_tex), encoding="utf-8")
    print("\n" + "\n".join(all_tables_md))
    print(f"[SAVED] Markdown: {md_path}")
    print(f"[SAVED] LaTeX:    {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
