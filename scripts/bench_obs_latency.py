"""Benchmark MDP v2 observation latency on a deterministic synthetic hard snapshot.

This is a hardware profiling helper, not a correctness test. Run it on both the
Apple M5 workstation and the i7-9750H CUDA box, then store the JSON under
``docs/audits/`` if a paper/report needs the numbers.
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import time
from pathlib import Path

import numpy as np

from marl_decision.envs.observation import (
    ObservationBuilder,
    ObservationConfig,
    SimSnapshot,
    VehicleState,
)
from marl_decision.envs.visibility import (
    compute_polar_hidden_belief_target,
    prepare_occluders,
)
from marl_decision.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_vehicle(
    veh_id: str,
    *,
    x: float,
    y: float,
    angle_deg: float,
    vclass: str = "passenger",
    is_av: bool = False,
    length: float = 4.5,
    width: float = 1.8,
) -> VehicleState:
    return VehicleState(
        veh_id=veh_id,
        x=x,
        y=y,
        speed=5.0,
        angle_deg=angle_deg,
        vclass=vclass,
        is_av=is_av,
        length=length,
        width=width,
    )


def _build_snapshot(seed: int = 7) -> SimSnapshot:
    rng = np.random.default_rng(seed)
    vehicles: dict[str, VehicleState] = {}
    for i in range(11):
        vehicles[f"av_{i}"] = _make_vehicle(
            f"av_{i}",
            x=float(rng.uniform(-40, 40)),
            y=float(rng.uniform(-40, 40)),
            angle_deg=float(rng.uniform(0, 360)),
            is_av=True,
        )
    for i in range(6):
        vehicles[f"bike_{i}"] = _make_vehicle(
            f"bike_{i}",
            x=float(rng.uniform(-40, 40)),
            y=float(rng.uniform(-40, 40)),
            angle_deg=float(rng.uniform(0, 360)),
            vclass="bicycle",
            length=1.8,
            width=0.65,
        )
    for i in range(19):
        vehicles[f"hdv_{i}"] = _make_vehicle(
            f"hdv_{i}",
            x=float(rng.uniform(-40, 40)),
            y=float(rng.uniform(-40, 40)),
            angle_deg=float(rng.uniform(0, 360)),
        )
    return SimSnapshot(sim_time=12.0, vehicles=vehicles)


def _measure(builder: ObservationBuilder, snap: SimSnapshot, repeats: int) -> dict[str, float]:
    for _ in range(20):
        builder.build_all_obs(snap, snap.av_ids)

    t0 = time.perf_counter()
    for _ in range(repeats):
        builder.build_all_obs(snap, snap.av_ids)
    build_all_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    t0 = time.perf_counter()
    for _ in range(repeats):
        for aid in snap.av_ids:
            builder.build_obs(snap, aid)
    per_agent_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    t0 = time.perf_counter()
    for _ in range(repeats):
        builder.build_all_obs(snap, snap.av_ids)
        prepared = prepare_occluders(snap.vehicles.values(), cyclist_vclass="bicycle")
        for aid in snap.av_ids:
            compute_polar_hidden_belief_target(
                snap,
                aid,
                grid_dim=24,
                prepared_occluders=prepared,
            )
    both_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    return {
        "build_all_obs_ms": round(build_all_ms, 4),
        "per_agent_build_obs_ms": round(per_agent_ms, 4),
        "build_all_obs_plus_belief24_ms": round(both_ms, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MDP v2 obs/belief latency.")
    parser.add_argument(
        "--preset",
        default=str(REPO_ROOT / "configs/env/utbm_hard_v2.yaml"),
        help="Environment YAML (default: hard v2).",
    )
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output path; stdout only when omitted.",
    )
    args = parser.parse_args()

    cfg = load_config(Path(args.preset))
    builder = ObservationBuilder(
        ObservationConfig.from_dict(
            cfg["observation"],
            max_speed=float(cfg["action"]["max_speed"]),
        )
    )
    snap = _build_snapshot(seed=args.seed)
    metrics = _measure(builder, snap, repeats=args.repeats)
    payload = {
        "preset": str(args.preset),
        "scenario": {"avs": 11, "cyclists": 6, "hdvs": 19, "box_m": 80},
        "repeats": args.repeats,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        **metrics,
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {output}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
