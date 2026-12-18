"""Safety-, TTC-, efficiency-, and cyclist-comfort-aware reward calculation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

from marl_decision.envs.observation import (
    SimSnapshot,
    VehicleState,
    compute_obb_distance,
    compute_obb_ttc,
    is_forward_or_crossing_conflict,
)


@dataclass
class RewardConfig:
    reward_scale: float = 0.1
    w_collision: float = -100.0
    w_cyclist_collision: float = -200.0
    w_ttc: float = -10.0
    ttc_threshold: float = 3.0
    w_efficiency: float = 1.0
    w_progress: float = 0.5
    w_goal_bonus: float = 20.0
    w_idle_penalty: float = -0.2
    w_cyclist_comfort: float = -3.0
    safe_clearance_m: float = 2.5
    cyclist_vclass: str = "bicycle"
    max_speed: float = 13.89
    idle_speed_threshold: float = 0.3
    yield_cyclist_range_m: float = 15.0
    red_light_stop_dist_m: float = 15.0
    cyclist_harsh_decel_threshold: float = -2.0
    ttc_decay_rate: float = 1.5
    ttc_horizon: float = 5.0
    ttc_margin: float = 0.30
    leader_queue_gap_m: float = 8.0
    idle_yield_cyclist_range_m: float = 15.0
    idle_red_light_exempt_in_junction: bool = True
    yield_cyclist_min_long_m: float = -1.0
    yield_cyclist_max_lat_m: float = 4.5
    cyclist_conflict_min_long_m: float = -1.0
    cyclist_conflict_max_lat_m: float = 6.0
    w_hard_brake_penalty: float = 0.0
    w_jerk_penalty: float = 0.0
    w_in_junction_stop_penalty: float = 0.0
    w_unnecessary_brake_penalty: float = 0.0
    hard_brake_threshold: float = -2.2
    jerk_threshold: float = 1.2

    @classmethod
    def from_dict(cls, rew_cfg: Mapping[str, Any], *, max_speed: float = 13.89, cyclist_vclass: str = "bicycle") -> RewardConfig:
        """Build ``RewardConfig`` from a ``reward:`` YAML dictionary."""
        return cls(
            reward_scale=float(rew_cfg.get("reward_scale", 0.1)),
            w_collision=float(rew_cfg.get("w_collision", -100.0)),
            w_cyclist_collision=float(rew_cfg.get("w_cyclist_collision", -200.0)),
            w_ttc=float(rew_cfg.get("w_ttc", -10.0)),
            ttc_threshold=float(rew_cfg.get("ttc_threshold", 3.0)),
            w_efficiency=float(rew_cfg.get("w_efficiency", 1.0)),
            w_progress=float(rew_cfg.get("w_progress", 0.5)),
            w_goal_bonus=float(rew_cfg.get("w_goal_bonus", 20.0)),
            w_idle_penalty=float(rew_cfg.get("w_idle_penalty", -0.2)),
            w_cyclist_comfort=float(rew_cfg.get("w_cyclist_comfort", -3.0)),
            safe_clearance_m=float(rew_cfg.get("safe_clearance_m", 2.5)),
            cyclist_vclass=str(rew_cfg.get("cyclist_vclass", cyclist_vclass)),
            max_speed=float(rew_cfg.get("max_speed", max_speed)),
            ttc_horizon=float(rew_cfg.get("ttc_horizon", 5.0)),
            ttc_margin=float(rew_cfg.get("ttc_margin", 0.30)),
            leader_queue_gap_m=float(rew_cfg.get("leader_queue_gap_m", 8.0)),
            idle_yield_cyclist_range_m=float(rew_cfg.get("idle_yield_cyclist_range_m", 15.0)),
            idle_red_light_exempt_in_junction=bool(
                rew_cfg.get("idle_red_light_exempt_in_junction", True)
            ),
            w_hard_brake_penalty=float(rew_cfg.get("w_hard_brake_penalty", 0.0)),
            w_jerk_penalty=float(rew_cfg.get("w_jerk_penalty", 0.0)),
            w_in_junction_stop_penalty=float(rew_cfg.get("w_in_junction_stop_penalty", 0.0)),
            w_unnecessary_brake_penalty=float(rew_cfg.get("w_unnecessary_brake_penalty", 0.0)),
            hard_brake_threshold=float(rew_cfg.get("hard_brake_threshold", -2.2)),
            jerk_threshold=float(rew_cfg.get("jerk_threshold", 1.2)),
        )


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    """Decomposed unscaled reward terms plus final scaled scalar reward."""

    collision: float = 0.0
    ttc: float = 0.0
    efficiency: float = 0.0
    progress: float = 0.0
    goal: float = 0.0
    idle: float = 0.0
    cyclist_comfort: float = 0.0
    smooth: float = 0.0
    min_ttc: float = 5.0
    total: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "collision": self.collision,
            "ttc": self.ttc,
            "efficiency": self.efficiency,
            "progress": self.progress,
            "goal": self.goal,
            "idle": self.idle,
            "cyclist_comfort": self.cyclist_comfort,
            "smooth": self.smooth,
            "min_ttc": self.min_ttc,
            "total": self.total,
        }


def _to_local_frame(ref: VehicleState, target: VehicleState) -> tuple[float, float]:
    """Project ``(target - ref)`` into ``ref``'s heading frame ``(rel_long, rel_lat)``."""
    fx = ref._ux
    fy = ref._uy
    lx = -fy
    ly = fx
    dx = target.x - ref.x
    dy = target.y - ref.y
    return (dx * fx + dy * fy, dx * lx + dy * ly)


def _agent_min_ttc(
    ego: VehicleState,
    snapshot: SimSnapshot,
    horizon: float,
    margin: float = 0.30,
) -> float:
    cached_map = snapshot._av_ttc_cache.get((margin, horizon))
    if cached_map is not None:
        hit = cached_map.get(ego.veh_id)
        if hit is not None:
            return hit
    min_ttc = float(horizon)
    ego_id = ego.veh_id
    for vid, other in snapshot.vehicles.items():
        if vid == ego_id:
            continue
        if not is_forward_or_crossing_conflict(ego, other):
            continue
        ttc = compute_obb_ttc(ego, other, margin=margin, horizon=horizon)
        if ttc < min_ttc:
            min_ttc = ttc
    return min_ttc


class RewardCalculator:
    """Computes per-AV shaped RL step rewards across one or more 0.1s sub-steps.

    Formula:
        ``reward_scale * (collision + ttc + efficiency + progress + goal + idle + cyclist_comfort + smooth)``
    """

    def __init__(self, config: RewardConfig) -> None:
        self.config = config
        self._prev_distance: dict[str, float] = {}
        self._prev_accel: dict[str, float] = {}
        self._collided_agents: set[str] = set()

    def reset(self) -> None:
        """Reset episode-local progress and collision tracking."""
        self._prev_distance.clear()
        self._prev_accel.clear()
        self._collided_agents.clear()

    def ttc_penalty(self, min_ttc: float) -> float:
        """Compute exponential TTC penalty (0 when ``min_ttc >= T``, strictly negative as ``ttc -> 0``)."""
        threshold = float(self.config.ttc_threshold)
        if min_ttc >= threshold or threshold <= 0.0:
            return 0.0
        clamped_ttc = max(0.0, float(min_ttc))
        rate = float(self.config.ttc_decay_rate)
        denom = math.exp(rate * threshold) - 1.0
        if denom <= 1e-12:
            return float(self.config.w_ttc)
        severity = (math.exp(rate * (threshold - clamped_ttc)) - 1.0) / denom
        return float(self.config.w_ttc) * severity

    def compute_agent_reward(
        self,
        agent_id: str,
        snapshot: SimSnapshot,
        *,
        substeps: Sequence[SimSnapshot] | None = None,
        prev_distance: float | None = None,
        arrived: bool | None = None,
        update_state: bool = False,
    ) -> RewardBreakdown:
        """Compute reward breakdown for a single AV.

        Args:
            agent_id: Controlled AV identifier.
            snapshot: Final ``SimSnapshot`` of the RL step (also used as the sole substep
                when ``substeps`` is omitted).
            substeps: Optional sequence of 0.1s ``SimSnapshot``s belonging to this RL step.
            prev_distance: Explicit previous cumulative route distance for stateless tests;
                when ``None``, uses internal ``_prev_distance`` state.
            arrived: Explicit arrival override; when ``None``, inferred from ``arrived_ids``
                across ``substeps``.
            update_state: If ``True``, updates internal ``_prev_distance`` and
                ``_collided_agents`` trackers.
        """
        cfg = self.config
        frames: Sequence[SimSnapshot] = substeps if substeps else (snapshot,)
        horizon = max(float(cfg.ttc_horizon), float(cfg.ttc_threshold))

        # 1. Collision detection across all substeps
        collided_any = False
        collided_cyclist = False
        for frame in frames:
            for col in frame.collisions:
                if col.collider == agent_id:
                    collided_any = True
                    if col.victim_vclass == cfg.cyclist_vclass:
                        collided_cyclist = True
                elif col.victim == agent_id:
                    collided_any = True
                    if col.collider_vclass == cfg.cyclist_vclass:
                        collided_cyclist = True

        if collided_cyclist:
            collision_term = float(cfg.w_cyclist_collision)
        elif collided_any:
            collision_term = float(cfg.w_collision)
        else:
            collision_term = 0.0

        # 2. Arrival check
        if arrived is None:
            agent_arrived = any(agent_id in frame.arrived_ids for frame in frames)
        else:
            agent_arrived = bool(arrived)

        ever_collided = collided_any or (agent_id in self._collided_agents)
        goal_term = float(cfg.w_goal_bonus) if (agent_arrived and not ever_collided) else 0.0

        # Identify the latest substep where the agent was active in the network
        ego_final = snapshot.vehicles.get(agent_id)
        last_active_ego = ego_final
        if last_active_ego is None:
            for frame in reversed(frames):
                if agent_id in frame.vehicles:
                    last_active_ego = frame.vehicles[agent_id]
                    break

        # Waiting-to-spawn dummy state: not in any substep, not arrived, not collided -> 0.0
        if last_active_ego is None and not collided_any and not agent_arrived:
            return RewardBreakdown(min_ttc=horizon, total=0.0)

        # 3. Minimum TTC and cyclist comfort across all substeps
        min_ttc = horizon
        comfort_factor = 0.0
        clearance_m = max(float(cfg.safe_clearance_m), 1e-6)
        yield_range = float(cfg.yield_cyclist_range_m)
        harsh_decel = float(cfg.cyclist_harsh_decel_threshold)

        for frame in frames:
            ego_f = frame.vehicles.get(agent_id)
            if ego_f is None:
                continue
            step_ttc = _agent_min_ttc(ego_f, frame, horizon, margin=float(cfg.ttc_margin))
            if step_ttc < min_ttc:
                min_ttc = step_ttc

            cyc_iter = (
                (frame.vehicles[cid] for cid in frame.cyclist_ids if cid in frame.vehicles)
                if (cfg.cyclist_vclass == "bicycle" and frame.cyclist_ids)
                else frame.vehicles.values()
            )
            for other in cyc_iter:
                if other.veh_id == agent_id or other.vclass != cfg.cyclist_vclass:
                    continue
                # Fast circumcircle pre-filter before exact OBB surface distance:
                # if center distance >= clearance_m + r_ego + r_other, surface_dist >= clearance_m.
                dx_c = other.x - ego_f.x
                dy_c = other.y - ego_f.y
                max_cd = clearance_m + ego_f._radius + other._radius
                if dx_c * dx_c + dy_c * dy_c < max_cd * max_cd:
                    surface_dist = compute_obb_distance(ego_f, other)
                    if surface_dist < clearance_m:
                        clearance_violation = min(1.0, (clearance_m - surface_dist) / clearance_m)
                        if clearance_violation > comfort_factor:
                            comfort_factor = clearance_violation

                # Apply hard-braking comfort penalty ONLY when:
                # (a) cyclist is NOT braking for its own red light, AND
                # (b) ego AV is in cyclist's forward/conflict cone OR active OBB-TTC conflict.
                if other.accel < harsh_decel:
                    cyc_braking_for_own_red = (not other.tls_is_green_or_none) and (
                        other.tls_dist <= float(cfg.red_light_stop_dist_m)
                    )
                    if not cyc_braking_for_own_red:
                        ego_rel_long_from_cyc, ego_rel_lat_from_cyc = _to_local_frame(other, ego_f)
                        center_dist = math.hypot(ego_rel_long_from_cyc, ego_rel_lat_from_cyc)
                        in_cyc_conflict_cone = (
                            ego_rel_long_from_cyc > float(cfg.cyclist_conflict_min_long_m)
                            and abs(ego_rel_lat_from_cyc) <= float(cfg.cyclist_conflict_max_lat_m)
                            and center_dist <= yield_range
                        )
                        ttc_conflict = (
                            compute_obb_ttc(
                                ego_f,
                                other,
                                margin=float(cfg.ttc_margin),
                                horizon=horizon,
                            )
                            < float(cfg.ttc_threshold)
                        )
                        if in_cyc_conflict_cone or ttc_conflict:
                            braking_violation = min(1.0, (-other.accel) / 4.5)
                            if braking_violation > comfort_factor:
                                comfort_factor = braking_violation

        ttc_term = self.ttc_penalty(min_ttc)
        cyclist_comfort_term = float(cfg.w_cyclist_comfort) * comfort_factor

        # 4. Efficiency term (only while active at end of RL step)
        if ego_final is not None:
            max_spd = max(float(cfg.max_speed), 1e-6)
            efficiency_term = float(cfg.w_efficiency) * min(max(ego_final.speed / max_spd, 0.0), 1.0)
        else:
            efficiency_term = 0.0

        # 5. Progress term (longitudinal distance delta ds >= 0)
        prev_d = prev_distance if prev_distance is not None else self._prev_distance.get(agent_id)
        if last_active_ego is not None:
            curr_d = float(last_active_ego.distance_traveled)
            ds = max(0.0, curr_d - prev_d) if prev_d is not None else 0.0
            progress_term = float(cfg.w_progress) * ds
        else:
            curr_d = None
            progress_term = 0.0

        # 6. Idle penalty: exempt ONLY when stopped for red light, queued behind a leader,
        # or yielding to a cyclist inside ego's forward/conflict cone (or active TTC conflict).
        idle_term = 0.0
        idle_yield_range = float(cfg.idle_yield_cyclist_range_m)
        if ego_final is not None and ego_final.speed < float(cfg.idle_speed_threshold):
            stopped_for_red_light = (
                (not ego_final.tls_is_green_or_none)
                and (ego_final.tls_dist <= float(cfg.red_light_stop_dist_m))
                and (
                    bool(cfg.idle_red_light_exempt_in_junction)
                    or not ego_final.is_in_junction
                )
            )
            queued_behind_leader = float(ego_final.leader_gap) <= float(cfg.leader_queue_gap_m)
            yielding_to_cyclist = False
            if not stopped_for_red_light and not queued_behind_leader:
                snap_cyc_iter = (
                    (snapshot.vehicles[cid] for cid in snapshot.cyclist_ids if cid in snapshot.vehicles)
                    if (cfg.cyclist_vclass == "bicycle" and snapshot.cyclist_ids)
                    else snapshot.vehicles.values()
                )
                for other in snap_cyc_iter:
                    if other.veh_id == agent_id or other.vclass != cfg.cyclist_vclass:
                        continue
                    rel_long, rel_lat = _to_local_frame(ego_final, other)
                    dist = math.hypot(rel_long, rel_lat)
                    in_front_cone = (
                        rel_long > float(cfg.yield_cyclist_min_long_m)
                        and abs(rel_lat) <= float(cfg.yield_cyclist_max_lat_m)
                        and dist <= idle_yield_range
                    )
                    if in_front_cone:
                        yielding_to_cyclist = True
                        break
                    if is_forward_or_crossing_conflict(ego_final, other):
                        cyc_ttc = compute_obb_ttc(
                            ego_final,
                            other,
                            margin=float(cfg.ttc_margin),
                            horizon=horizon,
                        )
                        if cyc_ttc < float(cfg.ttc_threshold):
                            yielding_to_cyclist = True
                            break

            if not stopped_for_red_light and not queued_behind_leader and not yielding_to_cyclist:
                idle_term = float(cfg.w_idle_penalty)

        # Optional smoothness & anti-junction-blocking penalties (default 0.0 -> zero impact on existing benchmarks)
        smooth_term = 0.0
        if ego_final is not None:
            curr_a = float(ego_final.accel)
            hb_thr = float(cfg.hard_brake_threshold)
            if float(cfg.w_hard_brake_penalty) != 0.0 and curr_a < hb_thr:
                smooth_term += float(cfg.w_hard_brake_penalty) * max(0.0, hb_thr - curr_a)
            prev_a = self._prev_accel.get(agent_id)
            j_thr = float(cfg.jerk_threshold)
            if float(cfg.w_jerk_penalty) != 0.0 and prev_a is not None:
                da = abs(curr_a - prev_a)
                if da > j_thr:
                    smooth_term += float(cfg.w_jerk_penalty) * (da - j_thr)
            if (
                float(cfg.w_in_junction_stop_penalty) != 0.0
                and ego_final.is_in_junction
                and float(ego_final.speed) < 0.8
            ):
                # Exempt only if actively yielding to an immediate close cyclist
                cyc_blocking = False
                for other in snapshot.vehicles.values():
                    if other.vclass != cfg.cyclist_vclass:
                        continue
                    rl, rlat = _to_local_frame(ego_final, other)
                    if -1.0 <= rl <= 8.0 and abs(rlat) <= 4.5:
                        cyc_blocking = True
                        break
                if not cyc_blocking:
                    smooth_term += float(cfg.w_in_junction_stop_penalty)
            if (
                float(cfg.w_unnecessary_brake_penalty) != 0.0
                and curr_a < -0.8
                and (not ego_final.is_in_junction)
                and ego_final.tls_is_green_or_none
                and float(ego_final.dist_to_junction) > 18.0
                and float(ego_final.next_turn_intent[1]) > 0.5
                and (ego_final.leader_gap is None or float(ego_final.leader_gap) > 25.0)
                and float(ego_final.speed) < 0.92 * float(cfg.max_speed)
            ):
                # Waymo/human rule: never randomly tap brakes on an open green straightaway
                # unless a genuinely non-parallel or close-in-lane cyclist is ahead.
                real_cyc_ahead = False
                for other in snapshot.vehicles.values():
                    if other.vclass != cfg.cyclist_vclass:
                        continue
                    rl, rlat = _to_local_frame(ego_final, other)
                    if 0.0 <= rl <= 24.0 and abs(rlat) <= 2.3:
                        real_cyc_ahead = True
                        break
                if not real_cyc_ahead:
                    smooth_term += float(cfg.w_unnecessary_brake_penalty) * min(2.0, abs(curr_a) / 1.5)

        if update_state:
            if collided_any:
                self._collided_agents.add(agent_id)
            if curr_d is not None:
                self._prev_distance[agent_id] = curr_d
            if ego_final is not None:
                self._prev_accel[agent_id] = float(ego_final.accel)

        raw_total = (
            collision_term
            + ttc_term
            + efficiency_term
            + progress_term
            + goal_term
            + idle_term
            + cyclist_comfort_term
            + smooth_term
        )
        total = float(cfg.reward_scale) * raw_total

        return RewardBreakdown(
            collision=collision_term,
            ttc=ttc_term,
            efficiency=efficiency_term,
            progress=progress_term,
            goal=goal_term,
            idle=idle_term,
            cyclist_comfort=cyclist_comfort_term,
            smooth=smooth_term,
            min_ttc=min_ttc,
            total=total,
        )

    def compute_step_rewards(
        self,
        agent_ids: Sequence[str],
        substeps: Sequence[SimSnapshot],
    ) -> tuple[dict[str, float], dict[str, RewardBreakdown]]:
        """Compute per-AV scalar rewards and breakdowns across all 0.1s sub-steps of an RL step."""
        if not substeps:
            empty_breakdowns = {aid: RewardBreakdown() for aid in agent_ids}
            return ({aid: 0.0 for aid in agent_ids}, empty_breakdowns)

        final_snapshot = substeps[-1]
        rewards: dict[str, float] = {}
        breakdowns: dict[str, RewardBreakdown] = {}
        for aid in agent_ids:
            bd = self.compute_agent_reward(
                aid,
                final_snapshot,
                substeps=substeps,
                update_state=True,
            )
            rewards[aid] = bd.total
            breakdowns[aid] = bd
        return rewards, breakdowns
