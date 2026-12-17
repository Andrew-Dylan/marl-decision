"""Summarize saved Smooth9 100-episode evaluation JSONs with paired bootstrap 95% CIs.

Reads outputs/runs/south_av_cyc10_smooth9/ without requiring SUMO or PyTorch.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean, quantiles

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Smooth9 evaluation JSONs.")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=REPO_ROOT / "outputs/runs/south_av_cyc10_smooth9",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=REPO_ROOT / "outputs/south_literature/smooth9_metrics.csv",
    )
    args = parser.parse_args()

    runs: dict[str, dict[int, dict]] = {}
    for name in ["idm", "ippo", "mappo", "ours"]:
        path = args.runs_dir / (
            "idm_eval_s2000_100ep.json" if name == "idm" else f"{name}_s0/eval_s2000_100ep.json"
        )
        data_json = json.loads(path.read_text(encoding="utf-8"))
        rows = data_json["episode_records"]
        assert len(rows) == 100, f"Expected 100 episodes in {path}, got {len(rows)}"
        runs[name] = {int(r["seed"]): r for r in rows}
        assert sorted(runs[name]) == list(range(2000, 2100)), f"Seed range mismatch in {path}"

    rng = random.Random(20261215)
    draws = [rng.choices(range(100), k=100) for _ in range(10000)]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("cyclist_collision_occurred", "%"),
        ("av_passing_rate", "%"),
        ("cyclist_passing_rate", "%"),
        ("ttc_risk_rate", "%"),
        ("av_cyclist_ttc_risk_rate", "%"),
        ("av_cyclist_max_drac", "m/s2"),
        ("av_cyclist_pet_risk_occurred", "%"),
        ("av_cyclist_pet_below_1p5s_rate", "%"),
        ("av_mean_stop_time", "s"),
        ("av_mean_abs_jerk", "m/s3"),
        ("av_p95_abs_jerk", "m/s3"),
    ]
    with args.out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "unit", *runs, "ours_minus_idm", "ci95_low", "ci95_high"])
        for key, unit in metrics:
            scale = 100.0 if unit == "%" else 1.0
            data = {
                n: [
                    float(r[s][key]) * scale
                    for s in sorted(r)
                    if key != "av_cyclist_pet_below_1p5s_rate" or r[s]["av_cyclist_pet_events"] > 0
                ]
                for n, r in runs.items()
            }
            assert len(data["ours"]) == len(data["idm"]) == 100
            diff = [a - b for a, b in zip(data["ours"], data["idm"])]
            ci: list[object] = ["", ""]
            if len(set(diff)) > 1:
                qs = quantiles(
                    [sum(diff[i] for i in draw) / 100.0 for draw in draws],
                    n=1000,
                    method="inclusive",
                )
                ci = [round(qs[24], 6), round(qs[974], 6)]
            writer.writerow(
                [key, unit, *[round(mean(x), 6) for x in data.values()], round(mean(diff), 6), *ci]
            )
    print(f"Wrote Smooth9 summary -> {args.out_csv}")


if __name__ == "__main__":
    main()
