"""Decision-only measurements. No simulations, projection, or extra policy forwards."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import combinations
from math import inf
from unittest.mock import patch

import numpy as np

from .plan import require

WINDOWS = ("0", "1", "ge_2_disjoint", "ge_2_finite_overlap", "ge_2_unknown_exit_only_overlap")
CONFLICTS = ("0", "1", "ge_2")
VISIBLE = ("0_3", "4_6", "ge_7")
FLAGS = ("finite_strict", "conservative_strict", "unknown_exit_only",
         "finite_clearance", "conservative_clearance", "endpoint_only")
DIAGNOSTICS = ("inside_conflict_decisions", "inside_only_recovered_decisions",
               "blocked_conflict_decisions", "inside_clear_beyond_preview_excluded_decisions")
FIELDS = """decisions diag_avail_decisions nonempty empty unconstrained constrained
D_sum A_sum D_constrained_sum A_constrained_sum safety_blocked det_changed order_diff
set_diff beh_narrower_than_hard m3_diverged rec_excl_mass_sum""".split()


def episode_state(m2):
    def counts():
        return Counter(dict.fromkeys(FIELDS, 0))

    def buckets(keys):
        return {key: counts() for key in keys}

    state = dict(overall=counts(), by_vis=buckets(VISIBLE), vis_count_sum=0, vis_count_max=0)
    if m2:
        flags = {f"{p}_ge2_{k}": 0 for p in ("all", "in_horizon") for k in FLAGS}
        state.update(
            m2_win_all=buckets(WINDOWS), m2_win_in_horizon=buckets(WINDOWS),
            m2_win_overlap_flags=dict(flags, all_win_max=0, in_horizon_win_max=0),
            m2_pred_conflict_union=buckets(CONFLICTS),
            m2_pred_conflict_outside_only=buckets(CONFLICTS),
            m2_pred_conflict_diagnostics=dict.fromkeys(DIAGNOSTICS, 0),
        )
    return state


def window_class(windows, clearance):
    """Classify by largest signed intersection. Missing exit is conservative only."""
    require(all(w["start_s"] is not None for w in windows), "Missing window start_s")
    if len(windows) < 2:
        return str(len(windows)), {}
    finite = conservative = -inf
    for a, b in combinations(windows, 2):
        ends = [w["end_s"] for w in (a, b) if w["end_s"] is not None]
        length = min(ends, default=inf) - max(float(w["start_s"]) for w in (a, b))
        conservative = max(conservative, length)
        if len(ends) == 2:
            finite = max(finite, length)
    eps = 1e-9
    positive, possible = finite > eps, conservative > eps
    key = WINDOWS[3] if positive else WINDOWS[4] if possible else WINDOWS[2]
    return key, dict(
        finite_strict=positive, conservative_strict=possible,
        unknown_exit_only=possible and not positive, endpoint_only=abs(finite) <= eps,
        finite_clearance=finite + clearance >= -eps,
        conservative_clearance=conservative + clearance >= -eps,
    )


def record_windows(state, candidates, config, sample):
    legal = [c for c in candidates if c is not None]
    windows = legal[0].active_windows
    require(all(w["start_s"] is not None for w in windows), "Missing window start_s")
    horizon = [w for w in windows if float(w["start_s"]) <= config.preview_s + 1e-9]
    flags = state["m2_win_overlap_flags"]
    for prefix, rows in (("all", windows), ("in_horizon", horizon)):
        key, overlap = window_class(rows, config.clearance_s)
        state[f"m2_win_{prefix}"][key].update(sample)
        peak = f"{prefix}_win_max"
        flags[peak] = max(flags[peak], len(rows))
        for name, value in overlap.items():
            flags[f"{prefix}_ge2_{name}"] += int(value)

    outside = {w["cyclist_id"] for c in legal for w in c.conflict_windows
               if w["cyclist_id"] is not None}
    inside = set()
    blocked = excluded = False
    for candidate in legal:
        for w in candidate.blocking_windows:
            if w["reason"] == "inside_clear_beyond_preview":
                excluded = True
            elif w["cyclist_id"] is not None:
                blocked |= bool(candidate.blocked)
                if w["reason"] in {"inside_overlap", "inside_unknown_exit"}:
                    inside.add(w["cyclist_id"])
    for name, ids in (("union", outside | inside), ("outside_only", outside)):
        state[f"m2_pred_conflict_{name}"][CONFLICTS[min(2, len(ids))]].update(sample)
    for name, flag in zip(DIAGNOSTICS, (inside, inside and not outside, blocked, excluded)):
        state["m2_pred_conflict_diagnostics"][name] += int(bool(flag))


def diagnostics(row, action, shadow):
    env, safe, support = row["env"], row["diag_safe_feasible_mask"], row["support"]
    p = row["p"]
    has_raw = "raw" in row
    raw = int(row["raw"]) if has_raw else int(p.argmax())
    result = dict(diag_avail_decisions=1, det_changed=int(action != raw),
                  safety_blocked=int(not shadow and not support[raw] and not safe[raw]))
    if "m2_preview_mask" in row:
        hard = env & row["legacy_safety_mask"] & row["m2_preview_mask"]
        require(not (safe & ~hard).any() and hard.any() == safe.any(),
                "Hard / admissible set inconsistency")
        result["beh_narrower_than_hard"] = int((hard & ~safe).any())
    if not safe.any():
        return dict(result, empty=1)
    constrained = not np.array_equal(env, safe)
    d = row["raw_unsafe_prob_mass"]
    a = int(bool(safe[raw])) if has_raw else int(row["autonomous_safe_selected"])
    require(constrained or (abs(d) < 1e-6 and a), "Invalid free decision")
    result.update(nonempty=1, D_sum=d, A_sum=a, m3_diverged=int(not np.array_equal(safe, support)),
                  rec_excl_mass_sum=float(np.clip(p[safe & ~support].sum(), 0, 1)))
    if constrained:
        return dict(result, constrained=1, D_constrained_sum=d, A_constrained_sum=a)
    return dict(result, unconstrained=1)


def legacy_rows(policy, stack):
    """Legacy has no M2Runtime.last. Observe the already-computed batch once."""
    rows = []
    logits = policy.policy.logits_from_features

    def capture(*args, **kwargs):
        out = logits(*args, **kwargs)
        env = kwargs["env_mask"].cpu().numpy()
        safe = env & policy.shield.last_diag_safety_mask
        raws = out[1].cpu().numpy()
        support = out[2].cpu().numpy()
        probs = out[3].softmax(-1).cpu().numpy()
        rows.clear()
        for e, s, r, f, p in zip(env, safe, raws, support, probs, strict=True):
            raw_idx = int(r)
            rows.append(dict(env=e, diag_safe_feasible_mask=s, support=f, p=p, raw=raw_idx,
                             raw_unsafe_prob_mass=float(np.clip(1.0 - float(p[s].sum()), 0, 1)),
                             autonomous_safe_selected=bool(s[raw_idx])))
        return out

    stack.enter_context(patch.object(policy.policy, "logits_from_features", capture))
    return rows


def raw_argmax_tap(policy, stack):
    """Capture exact raw_argmax_t (out[1]) from logits_from_features under M2."""
    raws = []
    logits = policy.policy.logits_from_features

    def capture(*args, **kwargs):
        out = logits(*args, **kwargs)
        raws.clear()
        raws.extend(int(x) for x in out[1].cpu().numpy())
        return out

    stack.enter_context(patch.object(policy.policy, "logits_from_features", capture))
    return raws


class Collector:
    def __init__(self, env, policy, stack):
        from marl_decision.envs.observation import ObservationBuilder

        self.env = env
        self.shield = getattr(policy, "shield", None)
        self.legacy = None
        self.raws = None
        if self.shield and self.shield.enabled and not env.m2:
            self.legacy = legacy_rows(policy, stack)
        elif self.shield and self.shield.enabled and env.m2:
            self.raws = raw_argmax_tap(policy, stack)
        self.select = policy.select_actions
        self.builder = env.obs_builder
        if env._needs_row_context:
            cfg = replace(env.obs_config, row_features=True, cyclist_slot_order="relevance")
            self.builder = ObservationBuilder(cfg, row_context=env._row_context)
        self.reset()

    def reset(self):
        self.state = episode_state(self.env.m2)
        self.slots = {}
        self.step = 0

    def select_actions(self, observations, infos):
        if self.legacy is not None:
            self.legacy.clear()
        if self.raws is not None:
            self.raws.clear()
        actions = self.select(observations, infos)
        active = [aid for aid in observations if infos[aid].get("active", True)]
        rows = self.legacy
        if self.env.m2:
            rows = self.shield.m2.last
            require([r["agent"] for r in rows] == active, "Misaligned M2 agents")
            if self.raws is not None:
                require(len(self.raws) == len(active), "Misaligned M2 raw_argmax count")
        if rows is not None:
            require(len(rows) == len(active), "Incomplete policy diagnostics")
        for i, aid in enumerate(active):
            sample = dict(decisions=1)
            if rows is not None:
                row = dict(rows[i], raw=int(self.raws[i])) if self.raws is not None else rows[i]
                sample.update(diagnostics(row, actions[aid], self.env.m2_mode == "shadow"))
            n = self.visibility(aid, sample)
            self.state["overall"].update(sample)
            self.state["by_vis"][VISIBLE[int(n > 3) + int(n > 6)]].update(sample)
            if self.env.m2:
                record_windows(self.state, rows[i]["candidates"], self.env.m2, sample)
        self.step += 1
        return actions

    def visibility(self, aid, sample):
        snap = self.env._last_snapshot
        require(snap is not None, "Missing active decision snapshot")
        visible = self.builder.select_visible_cyclists
        nearby = visible(snap, aid, slot_order="nearest", max_cyclists=0)
        n = len(nearby)
        self.state["vis_count_sum"] += n
        self.state["vis_count_max"] = max(n, self.state["vis_count_max"])
        if self.env._needs_row_context:
            self.builder.row_context = self.env._row_context
            limit = int(self.env.obs_config.max_cyclists)
            nearest = [v[1] for v in (nearby[:limit] if limit > 0 else nearby)]
            relevant = [v[1] for v in visible(snap, aid, slot_order="relevance", max_cyclists=limit)]
            pair = set(nearest), set(relevant)
            self.slots[self.step, aid] = pair
            sample.update(order_diff=int(nearest != relevant), set_diff=int(pair[0] != pair[1]))
        return n

    def finish(self, report, observations):
        from marl_decision.envs.conflicts import summarize_exposure_and_missed_selection

        counterfactual = {}
        for index, name in enumerate(("counterfactual_nearest", "counterfactual_relevance")):
            counterfactual[name] = None
            if self.env._needs_row_context:
                changed = [
                    replace(o, selected=o.bike_id in self.slots[o.decision_step, o.av_id][index])
                    for o in observations
                ]
                counterfactual[name] = summarize_exposure_and_missed_selection(
                    changed, distance_window_m=35.0, tls_buckets=("g/G",)
                ).to_dict()
        episode = dict(episode_id=report.episode_id, state=self.state,
                       counterfactual=counterfactual)
        self.reset()
        return episode


@contextmanager
def observe(rb):
    """One native CLI invocation per worker at a time. Restore callbacks on all exits."""
    build, finalize = rb._build_policy_for_env, rb._build_phase1_episode_dict
    episodes = []
    collector = None

    def policy_factory(env, **kwargs):
        nonlocal collector
        policy = build(env, **kwargs)
        collector = Collector(env, policy, stack)
        stack.enter_context(patch.object(policy, "select_actions", collector.select_actions))
        return policy

    def episode_report(report, observations, *args):
        official = finalize(report, observations, *args)
        episodes.append(collector.finish(report, observations))
        return official

    with ExitStack() as stack:
        stack.enter_context(patch.object(rb, "_build_policy_for_env", policy_factory))
        stack.enter_context(patch.object(rb, "_build_phase1_episode_dict", episode_report))
        yield episodes
