"""A round is reusable only after both reports have passed validation and been sealed."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from marl_decision.provenance import compute_file_sha256

from .analyze import summarize
from .plan import ROOT, Round, require

_ACTUATOR_COUNT_KEYS = (
    "evaluated_commands",
    "command_kinematically_infeasible_count",
    "actual_speed_tracked_commands",
    "actual_speed_exceeds_command_count",
)
_TLS_SUBSTEP_CLASSES = frozenset({
    "strict_red",
    "yellow_to_red_boundary",
    "other_to_red_transition",
    "unknown_prev_signal",
})
_SUMMARY_MEAN_SPECS = (
    ("av_mean_stop_time_s", "av_mean_stop_time", 1.0),
    ("av_in_junction_stop_time_s", "av_in_junction_stop_time", 1.0),
    ("av_cyclist_max_drac_mps2", "av_cyclist_max_drac", 1.0),
    ("av_passing_rate_pct", "av_passing_rate", 100.0),
    ("cyclist_passing_rate_pct", "cyclist_passing_rate", 100.0),
    ("main_cyclist_passing_rate_pct", "main_cyclist_passing_rate", 100.0),
)


def _nonneg_int(val, label):
    require(isinstance(val, int) and not isinstance(val, bool) and val >= 0,
            f"Invalid integer metric: {label}")
    return val


def _nonneg_num(val, label):
    require(isinstance(val, (int, float)) and not isinstance(val, bool)
            and math.isfinite(val) and val >= 0.0,
            f"Invalid numeric metric: {label}")
    return float(val)


def _unit_prob(val, label):
    num = _nonneg_num(val, label)
    require(num <= 1.0, f"Out-of-range rate metric: {label}")
    return num


def _validate_actuator_block(block, scope):
    require(isinstance(block, dict), f"Missing {scope} actuator_compliance.main")
    counts = {
        key: _nonneg_int(block.get(key), f"{scope}.actuator_compliance.{key}")
        for key in _ACTUATOR_COUNT_KEYS
    }
    max_over = _nonneg_num(block.get("max_actual_over_cmd_mps"),
                           f"{scope}.actuator_compliance.max_actual_over_cmd_mps")
    require(counts["command_kinematically_infeasible_count"] <= counts["evaluated_commands"],
            f"{scope} actuator infeasible count exceeds evaluated commands")
    require(counts["actual_speed_exceeds_command_count"] <= counts["actual_speed_tracked_commands"],
            f"{scope} actuator speed-exceeds count exceeds tracked commands")
    return counts, max_over


_LEGACY_POS_INF_ZERO_GUARDS = {
    "min_ttc": "ttc_risk_steps",
    "av_cyclist_min_ttc": "av_cyclist_ttc_risk_steps",
    "av_cyclist_min_pet": "av_cyclist_pet_events",
}


def read(path):
    inf_count = 0

    def parse_constant(value):
        nonlocal inf_count
        if value == "Infinity":
            inf_count += 1
            return float("inf")
        raise ValueError(f"{path}: nonfinite JSON value {value}")

    def parse_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"{path}: nonfinite JSON value {text}")
        return value

    data = json.loads(
        path.read_text(),
        parse_constant=parse_constant,
        parse_float=parse_float,
    )
    if inf_count:
        allowed = 0
        records = data.get("episode_records") if isinstance(data, dict) else None
        if isinstance(records, list):
            for rec in records:
                if not isinstance(rec, dict):
                    continue
                for field, count_key in _LEGACY_POS_INF_ZERO_GUARDS.items():
                    val = rec.get(field)
                    if isinstance(val, float) and math.isinf(val) and val > 0:
                        cnt = rec.get(count_key)
                        if type(cnt) is int and cnt == 0:
                            allowed += 1
        if allowed != inf_count:
            raise ValueError(f"{path}: nonfinite JSON value Infinity")
    return data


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
        records = official["episode_records"]
        n = len(records)
        require(n > 0, "Empty episode_records")
        seeds = list(range(self.seed, self.seed + self.count))
        for rows in (records, mechanism["per_episode"]):
            require([r["seed"] for r in rows] == seeds, "Wrong, missing or duplicate scenarios")
        summary = official["summary"]
        p1 = summary["phase1_events"]
        events = p1["events"]["external_selection_summary"]
        for name in ("global", "potential_interaction_35m", "interaction"):
            metrics = events["smoothness_main"][name]["pooled"]
            _nonneg_num(metrics.get("abs_jerk_mean"), f"summary.smoothness.{name}.abs_jerk_mean")
            _nonneg_num(metrics.get("abs_jerk_p99"), f"summary.smoothness.{name}.abs_jerk_p99")
        act_comp = p1.get("actuator_compliance")
        act_main = act_comp.get("main") if isinstance(act_comp, dict) else None
        act_counts, act_max_over = _validate_actuator_block(act_main, "summary")
        tls_all = p1.get("tls_stop_line_crossings")
        tls_main = tls_all.get("main") if isinstance(tls_all, dict) else None
        require(isinstance(tls_main, dict), "Missing official tls_stop_line_crossings.main")
        classes = tls_main.get("red_light_crossings_by_substep_class")
        require(isinstance(classes, dict) and set(classes.keys()) == _TLS_SUBSTEP_CLASSES,
                "Invalid red_light_crossings_by_substep_class keys")
        class_sum = sum(_nonneg_int(classes[k], f"summary.tls.{k}") for k in _TLS_SUBSTEP_CLASSES)
        tls_opp = _nonneg_int(tls_main.get("opportunities"), "summary.tls.opportunities")
        tls_red = _nonneg_int(tls_main.get("red_light_crossings"),
                              "summary.tls.red_light_crossings")
        require(tls_red <= tls_opp, "Summary red_light_crossings exceeds opportunities")

        sum_m_tot = sum_m_cyc = sum_dr_col = cyc_occ_count = 0
        ep_metric_sums = {ek: 0.0 for _, ek, _ in _SUMMARY_MEAN_SPECS}
        ep_act_sums = {key: 0 for key in _ACTUATOR_COUNT_KEYS}
        ep_act_max_over = 0.0
        ep_opp = ep_red = fs_red = 0
        for row in records:
            m_tot = _nonneg_int(row.get("main_total_collisions"), "episode.main_total_collisions")
            m_cyc = _nonneg_int(row.get("main_cyclist_collisions"),
                                "episode.main_cyclist_collisions")
            dr_col = _nonneg_int(row.get("drain_only_collisions"), "episode.drain_only_collisions")
            tot_col = _nonneg_int(row.get("total_collisions"), "episode.total_collisions")
            cyc_col = _nonneg_int(row.get("cyclist_collisions"), "episode.cyclist_collisions")
            require(m_cyc <= m_tot <= tot_col, "Per-episode main collision bounds violated")
            require(m_tot + dr_col == tot_col, "Per-episode main + drain collisions mismatch")
            require(m_cyc <= cyc_col <= tot_col, "Per-episode cyclist collision bounds violated")
            require(cyc_col - m_cyc <= dr_col,
                    "Per-episode drain cyclist collisions exceed drain_only_collisions")
            cyc_occ = row.get("cyclist_collision_occurred")
            require(isinstance(cyc_occ, bool) and cyc_occ == (cyc_col > 0),
                    "Per-episode cyclist_collision_occurred mismatch")
            sum_m_tot += m_tot
            sum_m_cyc += m_cyc
            sum_dr_col += dr_col
            cyc_occ_count += int(cyc_occ)
            for s_key, ep_key, _ in _SUMMARY_MEAN_SPECS:
                val = (_unit_prob(row.get(ep_key), f"episode.{ep_key}")
                       if ep_key.endswith("_passing_rate")
                       else _nonneg_num(row.get(ep_key), f"episode.{ep_key}"))
                ep_metric_sums[ep_key] += val

            ep_p1 = row.get("phase1_events")
            ep_act = ep_p1.get("actuator_compliance") if isinstance(ep_p1, dict) else None
            ep_act_main = ep_act.get("main") if isinstance(ep_act, dict) else None
            row_act_counts, row_act_max = _validate_actuator_block(
                ep_act_main, f"episode[{row['seed']}]"
            )
            for key in _ACTUATOR_COUNT_KEYS:
                ep_act_sums[key] += row_act_counts[key]
            ep_act_max_over = max(ep_act_max_over, row_act_max)

            ep_tls = ep_p1.get("tls_stop_line_crossings") if isinstance(ep_p1, dict) else None
            ep_tls_main = ep_tls.get("main") if isinstance(ep_tls, dict) else None
            require(isinstance(ep_tls_main, dict), "Missing per-episode tls_stop_line_crossings.main")
            ep_opp_val = _nonneg_int(ep_tls_main.get("opportunities"),
                                     f"episode[{row['seed']}].tls.opportunities")
            ep_red_val = _nonneg_int(ep_tls_main.get("red_light_crossings"),
                                     f"episode[{row['seed']}].tls.red_light_crossings")
            require(ep_red_val <= ep_opp_val, "Per-episode red_light_crossings exceeds opportunities")
            ep_opp += ep_opp_val
            ep_red += ep_red_val
            ep_events = ep_p1.get("events") if isinstance(ep_p1, dict) else None
            ep_fs = ep_events.get("failure_samples") if isinstance(ep_events, dict) else None
            require(isinstance(ep_fs, list), "Missing per-episode failure_samples")
            fs_red += sum(
                1 for fs in ep_fs
                if fs.get("phase") == "main" and fs.get("event_type") == "red_light_crossing"
            )

        require(_nonneg_int(summary.get("main_total_collisions_total"),
                             "summary.main_total_collisions_total") == sum_m_tot,
                "Summary main_total_collisions_total mismatch")
        require(_nonneg_int(summary.get("main_cyclist_collisions_total"),
                             "summary.main_cyclist_collisions_total") == sum_m_cyc,
                "Summary main_cyclist_collisions_total mismatch")
        require(_nonneg_int(summary.get("drain_only_collisions_total"),
                             "summary.drain_only_collisions_total") == sum_dr_col,
                "Summary drain_only_collisions_total mismatch")
        for s_key, ep_key, scale in _SUMMARY_MEAN_SPECS:
            metric = summary.get(s_key)
            require(isinstance(metric, dict), f"Missing official metric: {s_key}")
            if "count" in metric:
                require(_nonneg_int(metric["count"], f"summary.{s_key}.count") == n,
                        f"Summary count mismatch: {s_key}")
            mean_val = _nonneg_num(metric.get("mean"), f"summary.{s_key}.mean")
            require(math.isclose(mean_val, scale * ep_metric_sums[ep_key] / n,
                                 rel_tol=1e-12, abs_tol=1e-9),
                    f"Summary mean mismatch: {s_key}")
        cyc_rate = summary.get("cyclist_collision_rate_pct")
        require(isinstance(cyc_rate, dict), "Missing official metric: cyclist_collision_rate_pct")
        if "count" in cyc_rate:
            require(_nonneg_int(cyc_rate["count"], "summary.cyclist_collision_rate_pct.count") == n,
                    "Summary count mismatch: cyclist_collision_rate_pct")
        cyc_rate_mean = _nonneg_num(cyc_rate.get("mean"),
                                     "summary.cyclist_collision_rate_pct.mean")
        require(math.isclose(cyc_rate_mean, 100.0 * cyc_occ_count / n,
                             rel_tol=1e-12, abs_tol=1e-9),
                "Summary mean mismatch: cyclist_collision_rate_pct")

        for key in _ACTUATOR_COUNT_KEYS:
            require(act_counts[key] == ep_act_sums[key], f"Summary actuator {key} mismatch")
        require(math.isclose(act_max_over, ep_act_max_over, rel_tol=1e-12, abs_tol=1e-9),
                "Summary actuator max_actual_over_cmd_mps mismatch")

        require(tls_opp == ep_opp, "TLS opportunities sum mismatch")
        require(tls_red == class_sum == ep_red == fs_red,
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
