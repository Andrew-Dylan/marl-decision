"""Expand the protocol matrix and verify the actual inputs before scheduling any work."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from marl_decision.provenance import (
    compute_config_hash, compute_eval_config_hash, compute_file_sha256, get_git_provenance,
)
from marl_decision.utils.config import load_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "660318c5268489807d5d0c2531f57f875e17caf1"
LEGACY = "c6373f5451fcfc94f2c297ef945ff5b30e4d1861"


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Round:
    spec: dict
    provenance: dict

    @property
    def name(self):
        return self.spec["round_id"]

    def arguments(self, path, seed, episodes, confirm=False):
        s = self.spec
        args = [
            "--env-config", str(ROOT / s["env_config"]), "--policy", s["policy"],
            "--backend", "libsumo", "--seed", str(seed), "--episodes", str(episodes),
            "--drain-cyclists", "--phase1-events", "--num-workers", "1",
            "--no-progress", "--output-json", str(path),
        ]
        if confirm:
            args.extend(["--split", "confirm"])
        if s["checkpoint"]:
            args.extend(["--checkpoint", str(ROOT / s["checkpoint"]),
                         "--training-seed", str(s["train_seed"])])
        if s["no_shield"]:
            args.append("--no-shield")
        return args


def models():
    result = {}
    for version, commit in (("2", LEGACY), ("3", BASE)):
        with (ROOT / f"docs/PHASE4_{version}_TRAINING_PLAN.csv").open() as stream:
            for row in csv.DictReader(stream):
                arm, seed = row["arm"], int(row["seed"])
                if version == "2" and arm not in {"B2", "B3"}:
                    continue
                folder = Path(f"outputs/runs/solid-phase4.{version}.2/{arm}/s{seed}")
                require(str(folder) == row["run_dir"], f"Training path mismatch: {folder}")
                ckpt = folder / "best_model.pt"
                digest = compute_file_sha256(ROOT / ckpt)
                mf = json.loads((ROOT / folder / "run_manifest.json").read_text())
                expected = dict(git_commit=commit, training_seed=seed, checkpoint_sha256=digest,
                                config_hash=row["config_hash"])
                require(digest and mf["git_dirty"] is False and expected.items() <= mf.items(),
                        f"Invalid training provenance: {folder}")
                result[arm, seed] = str(ckpt), digest, row["config_hash"]
    require(len(result) == 15, "Expected 15 unique trained models")
    return result


def build_plan():
    git = get_git_provenance(ROOT)
    require(git["git_commit"] == BASE and git["git_dirty"] is False, "Need clean 660318c")
    trained = models()
    rounds = {}
    for name, (table, arm, tag, suffix) in yaml.safe_load((HERE / "plan.yaml").read_text()).items():
        env = f"configs/env/south_9a_{suffix}.yaml"
        cfg = load_config(ROOT / env)
        m2 = cfg["action"].get("m2", {})
        policy = "idm" if arm == "B0" else "checkpoint"
        override = False if tag == "no_shield" else None
        for seed in ([None] if arm == "B0" else range(3)):
            ckpt, digest, training = (None, None, None) if seed is None else trained[arm, seed]
            rid = name if seed is None else f"{name}_s{seed}"
            spec = dict(
                round_id=rid, table=table, arm=arm, eval_tag=tag, train_seed=seed,
                env_config=env, policy=policy, checkpoint=ckpt, no_shield=override is False,
                m2_mode=m2.get("mode"), m2_preview_s=m2.get("preview_s"),
                m2_clearance_s=m2.get("clearance_s"), m2_timing_error_s=m2.get("timing_error_s"),
            )
            prov = dict(
                git_commit=BASE, git_dirty=False, training_seed=seed, policy=policy,
                checkpoint_sha256=digest, train_config_hash=training, use_shield_override=override,
                phase1_events=True, drain_cyclists=True, stochastic=False,
                shield_motor_vehicle_gating=None, allow_slot_order_change=False,
                env_config_hash=compute_config_hash(cfg),
                config_hash=compute_eval_config_hash(
                    cfg, policy=policy, use_shield_override=override),
            )
            rounds[rid] = Round(spec, prov)
    require(len(rounds) == 28, "Expected 28 distinct evaluation rounds")
    return rounds
