"""Small closed-loop M2 regression on the South map, with optional decision traces."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from marl_decision.algos.ppo import CheckpointPolicy
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.utils.config import load_config


def run(args, variant):
    legacy = variant.startswith("legacy")
    cfg = load_config(ROOT / "configs/env" / ("south_9a.yaml" if legacy else "south_9a_m2.yaml"))
    if legacy:
        cfg["action"]["occ_stationary_ttc_speed_mps"] = 0. if variant == "legacy_disabled" else 2.5
    else:
        cfg["action"]["m2"]["mode"] = variant
    policy = CheckpointPolicy.from_path(args.checkpoint, device="cpu")
    env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl", repo_root=ROOT)
    history = []
    shortfalls = []
    emergencies = []
    trace = None
    try:
        if args.trace and variant in ("shadow", "enforce"):
            trace = gzip.open(args.output.with_suffix(f".{variant}.jsonl.gz"), "wt", encoding="utf-8")
        policy.configure_env(env)
        policy.reset(seed=args.seed)
        obs, infos = env.reset(seed=args.seed)
        runtime = policy.shield.m2
        while env.agents:
            actions = policy.select_actions(obs, infos)
            if variant == "shadow" and policy.shield._hyst_state:
                raise AssertionError("Shadow mutated execution hysteresis")
            for aid, act in actions.items():
                if infos[aid]["active"] and not infos[aid]["action_mask"][act]:
                    raise AssertionError("Action outside environment support")
            emergency_ids = set()
            for row in runtime.last:
                if row["emergency"]:
                    emergency_ids.add(row["agent"])
                    emergencies.append(dict(
                        step=len(history), agent=row["agent"], action=row["action"],
                        candidate_status=[c.status if c else None for c in row["candidates"]],
                    ))
                distribution = row["q"] if variant == "enforce" else row["p"]
                if int(distribution.argmax()) != actions[row["agent"]]:
                    raise AssertionError("Greedy action inconsistent with runtime mode")
                if (row["support"] & ~row["env"]).any() or row["q"][~row["support"]].any():
                    raise AssertionError("Projected probability escaped its support")
                if not row["emergency"] and (row["support"] & ~row["safety"]).any():
                    raise AssertionError("Recovery enlarged the safety set")
            if trace:
                for record in runtime.trace():
                    trace.write(json.dumps(dict(step=len(history), **record), allow_nan=False) + "\n")
            obs, rewards, _, _, infos = env.step(actions)
            for event in env.last_m2_shortfalls:
                shortfalls.append(dict(**event, emergency=event["agent"] in emergency_ids))
            history.append((actions, rewards))
        metrics = env.get_episode_metrics()
        if env.m2 and (len(shortfalls) != env.m2_stats["any_limit_shortfalls"]
                       or len(emergencies) != runtime.counts["emergency"]):
            raise AssertionError("Event totals disagree with counters")
        return dict(
            shortfalls=shortfalls, emergency_decisions=emergencies,
            speed_command_failures=env._speed_cmd_failures, steps=len(history), av_pass=metrics.av_passing_rate,
            cyclist_pass=metrics.cyclist_passing_rate, collisions=metrics.collision_events,
            occ_stationary_ttc_speed_mps=env.occ_stationary_ttc_speed_mps,
            config=asdict(env.m2) if env.m2 else None,
            actuator=env.m2_stats if env.m2 else None, projection=dict(runtime.counts),
            raw_preview_status=dict(runtime.statuses),
        ), history
    finally:
        if trace:
            trace.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2034)
    parser.add_argument("--checkpoint", type=Path, default=(
        ROOT / "outputs/runs/south_av_cyc10_smooth9/ours_s0/best_model.pt"
    ))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/audits/phase3_m2_audit.json")
    parser.add_argument("--trace", action="store_true", help="Save per-decision shadow and enforce JSONL.gz")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = dict(seed=args.seed, checkpoint=str(args.checkpoint), backend="libsumo", stochastic=False)
    for variant in ("legacy_disabled", "legacy", "off", "shadow", "enforce"):
        result, history = run(args, variant)
        report[variant] = result
        print(variant, "AV pass", result["av_pass"], "collisions", result["collisions"], flush=True)
        if variant == "off":
            reference = history
        if variant == "shadow":
            report["action_reward_parity"] = reference == history
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not report["action_reward_parity"]:
        raise AssertionError("Shadow changed the off trajectory")


if __name__ == "__main__":
    main()
