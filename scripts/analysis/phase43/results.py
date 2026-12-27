"""A round is reusable only after both reports have passed validation and been sealed."""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from marl_decision.provenance import compute_file_sha256

from .analyze import summarize
from .plan import ROOT, Round, require


def read(path):
    def invalid(value):
        raise ValueError(f"{path}: nonfinite JSON value {value}")
    return json.loads(path.read_text(), parse_constant=invalid)


def write(path, data):
    tmp_path = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as temp:
            tmp_path = Path(temp.name)
            json.dump(data, temp, allow_nan=False, ensure_ascii=False, indent=2)
        tmp_path.replace(path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class Result:
    job: Round
    directory: Path
    seed: int
    count: int

    def path(self, suffix):
        return self.directory / f"{self.job.name}.{suffix}"

    def validate(self, official, mechanism):
        spec = self.job.spec
        expected = dict(self.job.provenance, evaluation_seed=self.seed, num_episodes=self.count)
        require(expected.items() <= official["provenance"].items(), "Provenance mismatch")
        expected_header = dict(
            backend="libsumo", episodes=self.count, seed=self.seed, phase1_events=True,
            policy=spec["policy"], training_seed=spec["train_seed"], drain_cyclists=True,
            env_config=str(ROOT / spec["env_config"]),
            checkpoint=str(ROOT / spec["checkpoint"]) if spec["checkpoint"] else None,
        )
        require(expected_header.items() <= official.items(), "Wrong CLI arguments")
        seeds = list(range(self.seed, self.seed + self.count))
        for rows in (official["episode_records"], mechanism["per_episode"]):
            require([r["seed"] for r in rows] == seeds, "Wrong, missing or duplicate scenarios")
        summary = official["summary"]
        for key in ("av_mean_stop_time_s", "av_in_junction_stop_time_s", "av_cyclist_max_drac_mps2",
                    "av_passing_rate_pct", "cyclist_passing_rate_pct",
                    "cyclist_collision_rate_pct"):
            require(summary[key]["mean"] is not None, f"Missing official metric: {key}")
        p1 = summary["phase1_events"]
        events = p1["events"]["external_selection_summary"]
        for name in ("global", "potential_interaction_35m", "interaction"):
            metrics = events["smoothness_main"][name]["pooled"]
            require(metrics["abs_jerk_mean"] is not None and metrics["abs_jerk_p99"] is not None,
                    f"Missing pooled Jerk: {name}")
        act_comp = p1.get("actuator_compliance")
        act_main = act_comp.get("main") if isinstance(act_comp, dict) else None
        require(isinstance(act_main, dict), "Missing official actuator_compliance.main")
        for key in ("evaluated_commands", "command_kinematically_infeasible_count",
                    "actual_speed_tracked_commands", "actual_speed_exceeds_command_count"):
            val = act_main.get(key)
            require(val is not None and not isinstance(val, bool) and val >= 0,
                    f"Invalid actuator compliance metric: {key}")
        tls_all = p1.get("tls_stop_line_crossings")
        tls_main = tls_all.get("main") if isinstance(tls_all, dict) else None
        require(isinstance(tls_main, dict), "Missing official tls_stop_line_crossings.main")
        classes = tls_main.get("red_light_crossings_by_substep_class")
        expected_classes = {"strict_red", "yellow_to_red_boundary",
                            "other_to_red_transition", "unknown_prev_signal"}
        require(isinstance(classes, dict) and set(classes.keys()) == expected_classes,
                "Invalid red_light_crossings_by_substep_class keys")
        ep_red = fs_red = 0
        for row in official["episode_records"]:
            ep_p1 = row.get("phase1_events")
            ep_tls = ep_p1.get("tls_stop_line_crossings") if isinstance(ep_p1, dict) else None
            ep_tls_main = ep_tls.get("main") if isinstance(ep_tls, dict) else None
            require(isinstance(ep_tls_main, dict), "Missing per-episode tls_stop_line_crossings.main")
            ep_red += int(ep_tls_main["red_light_crossings"])
            ep_events = ep_p1.get("events") if isinstance(ep_p1, dict) else None
            ep_fs = ep_events.get("failure_samples") if isinstance(ep_events, dict) else None
            require(isinstance(ep_fs, list), "Missing per-episode failure_samples")
            fs_red += sum(
                1 for fs in ep_fs
                if fs.get("phase") == "main" and fs.get("event_type") == "red_light_crossing"
            )
        tls_red = tls_main.get("red_light_crossings")
        require(tls_red is not None and tls_red == sum(classes.values()) == ep_red == fs_red,
                "Red-light crossing four-way invariant mismatch")
        require(summarize(spec, official, mechanism["per_episode"]) == mechanism,
                "Invalid mechanism identity or summary")

    def marker(self):
        return {key: compute_file_sha256(self.path(key))
                for key in ("official.json", "mechanism.json")}

    def complete(self):
        done = self.path("done.json")
        if not done.exists():
            leftovers = [self.path(k) for k in ("pending", "official.json", "mechanism.json")]
            require(not any(p.exists() for p in leftovers),
                    f"{self.job.name}: unfinished or unsealed files, refusing replay")
            return False
        require(not self.path("pending").exists(),
                f"{self.job.name}: stale pending directory beside sealed report")
        require(read(done) == self.marker(), f"{self.job.name}: report checksum mismatch")
        self.validate(read(self.path("official.json")), read(self.path("mechanism.json")))
        return True

    def begin(self):
        stage = self.path("pending")
        stage.mkdir()  # Exclusive claim, retained on failure even before the CLI saves its report.
        if self.path("done.json").exists():
            stage.rmdir()
            raise FileExistsError("Round already sealed by another worker")
        return stage

    def publish(self, stage, mechanism):
        path = stage / "official.json"
        self.validate(read(path), mechanism)
        write(stage / "mechanism.json", mechanism)
        for key in ("official.json", "mechanism.json"):
            (stage / key).replace(self.path(key))
        write(self.path("done.json"), self.marker())
        (stage / "online.json").unlink(missing_ok=True)
        stage.rmdir()
