"""M2 one-decision counterfactuals. No commands, future signal phases or bicycle routes."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from marl_decision.envs.actuator import (
    Actuator,
    MotorLimits,
    SpeedCommand,
    _downstream_signal_from_conflict_free_connector,
    stopping_distance,
)
from marl_decision.envs.conflicts import JunctionRequestLink, NetTopology
from marl_decision.envs.observation import SimSnapshot, VehicleState
from marl_decision.envs.row_features import _ego_internal_pair_index, _evaluate_cyclist_row, _find_ego_next_site

if TYPE_CHECKING:
    import numpy as np
    from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv

ACTIONS = ("keep", "accel", "strong_accel", "decel", "yield_stop",
           "lane_left", "lane_right", "mild_accel", "mild_decel")


@dataclass(frozen=True, slots=True)
class M2Config:
    mode: str
    max_accel_mps2: float
    max_decel_mps2: float
    preview_s: float
    reaction_s: float
    timing_error_s: float
    clearance_s: float
    cyclist_start_accel_mps2: float
    cyclist_brake_mps2: float
    following_gap_m: float
    lane_gap_m: float

    def __post_init__(self) -> None:
        if self.mode not in ("off", "shadow", "enforce"):
            raise ValueError('M2 mode must be "off", "shadow" or "enforce"')
        for x in (*self.bounds, self.preview_s, self.cyclist_start_accel_mps2, self.cyclist_brake_mps2):
            if not math.isfinite(x) or x <= 0:
                raise ValueError("Invalid M2 preview or acceleration bounds")
        for x in (self.reaction_s, self.timing_error_s, self.clearance_s, self.lane_gap_m, self.following_gap_m):
            if not math.isfinite(x) or x < 0:
                raise ValueError("Invalid M2 delay, error or clearance")

    @property
    def bounds(self) -> tuple[float, float]:
        return self.max_accel_mps2, self.max_decel_mps2


@dataclass(frozen=True, slots=True)
class Window:
    start: float
    end: float | None  # unknown clearance is never interpreted as an empty crossing
    cyclist_id: str | None = None
    dist_entry_m: float | None = None
    dist_exit_m: float | None = None
    interval_valid: bool | None = None
    stopped_outside: bool = False


@dataclass(frozen=True, slots=True)
class Zone:
    entry_m: float
    exit_m: float  # includes the AV length
    inside: bool
    windows: tuple[Window, ...]
    site_id: str | None = None


@dataclass(frozen=True, slots=True)
class Candidate:
    commands: tuple[SpeedCommand, ...]
    status: str
    margin_s: float | None
    stop_margin_m: float | None
    blocked: bool
    following_margin_m: float | None = None
    entry_s: float | None = None
    leave_s: float | None = None
    block_reason: str | None = None
    blocking_windows: tuple[dict[str, object], ...] = ()
    zone_id: str | None = None
    zone_inside: bool = False
    zone_entry_m: float | None = None
    zone_exit_m: float | None = None
    active_windows: tuple[dict[str, object], ...] = ()
    comfort_stop_margin_m: float | None = None
    conflict_windows: tuple[dict[str, object], ...] = ()


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _window_evidence(w: Window, leave: float, clearance_s: float, reason: str) -> dict[str, object]:
    return {
        "cyclist_id": w.cyclist_id,
        "start_s": _finite_or_none(w.start),
        "end_s": _finite_or_none(w.end),
        "dist_entry_m": _finite_or_none(w.dist_entry_m),
        "dist_exit_m": _finite_or_none(w.dist_exit_m),
        "interval_valid": w.interval_valid,
        "leave_s": _finite_or_none(leave),
        "clearance_s": float(clearance_s),
        "reason": reason,
    }


def _arrival(distance: float, commands: tuple[SpeedCommand, ...], dt: float) -> float:
    """Piecewise semi-implicit steps followed by a constant-speed continuation."""
    if distance <= 0:
        return 0.0
    for i, cmd in enumerate(commands):
        if cmd.speed * dt >= distance:
            return i * dt + distance / cmd.speed
        distance -= cmd.speed * dt
    speed = commands[-1].speed
    return len(commands) * dt + distance / speed if speed > 0 else math.inf


def _conflict_window_entries(
    unknown_windows: list[Window],
    overlap_windows: list[Window],
) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "cyclist_id": w.cyclist_id,
            "start_s": _finite_or_none(w.start),
            "end_s": _finite_or_none(w.end),
            "interval_valid": w.interval_valid,
            "stopped_outside": bool(w.stopped_outside),
        }
        for w in (*unknown_windows, *overlap_windows)
    )


def _zone_context(zone: Zone | None) -> dict[str, object]:
    if zone is None:
        return {}
    return {
        "zone_id": "" if zone.site_id is None else str(zone.site_id),
        "zone_inside": bool(zone.inside),
        "zone_entry_m": _finite_or_none(zone.entry_m),
        "zone_exit_m": _finite_or_none(zone.exit_m),
        "active_windows": tuple(
            {
                "cyclist_id": w.cyclist_id,
                "start_s": _finite_or_none(w.start),
                "end_s": _finite_or_none(w.end),
                "interval_valid": w.interval_valid,
                "stopped_outside": bool(w.stopped_outside),
            }
            for w in zone.windows
        ),
    }


def assess(cfg: M2Config, dt: float, commands: tuple[SpeedCommand, ...],
           zone: Zone | None, lateral_ok: bool = True, *,
           backup_brake: float | None = None,
           comfort_stop_fn=None,
           initial_speed: float | None = None) -> Candidate:
    """Screen the most restrictive window. A negative margin is a forecast, not PET."""
    zctx = _zone_context(zone)
    if not lateral_ok:
        return Candidate(commands, "lateral", None, None, True, block_reason="lateral", **zctx)
    if any(not c.feasible for c in commands):
        return Candidate(commands, "infeasible", None, None, True, block_reason="infeasible", **zctx)
    if zone is None or not zone.windows:
        return Candidate(commands, "disjoint", None, None, False, **zctx)

    entry = _arrival(zone.entry_m, commands, dt)
    leave = _arrival(zone.exit_m, commands, dt)
    entry_s = _finite_or_none(entry)
    leave_s = _finite_or_none(leave)
    # Verify a braking continuation after each prefix, including a stationary terminal.
    brake = cfg.max_decel_mps2 if backup_brake is None else min(backup_brake, cfg.max_decel_mps2)
    remaining = zone.entry_m
    spare = []
    for c in commands:
        remaining -= c.speed * dt
        spare.append(remaining - stopping_distance(c.speed, brake, dt, cfg.reaction_s))
    stop = min(spare)
    comfort_stop: float | None = None
    if comfort_stop_fn is not None and not zone.inside:
        c_rem = zone.entry_m
        c_prev_v = commands[0].speed if initial_speed is None else float(initial_speed)
        c_spare = []
        for c in commands:
            c_rem -= c.speed * dt
            a_step = (c.speed - c_prev_v) / dt if dt > 1e-6 else 0.0
            c_spare.append(c_rem - float(comfort_stop_fn(c.speed, a_step, cfg.reaction_s)))
            c_prev_v = c.speed
        comfort_stop = _finite_or_none(min(c_spare))
    gaps = []
    unknown = False
    unknown_windows: list[Window] = []
    overlap_windows: list[Window] = []
    for w in zone.windows:
        if leave + cfg.clearance_s <= w.start:
            continue
        if w.end is None:
            unknown = True
            unknown_windows.append(w)
        else:
            w_gap = entry - w.end - cfg.clearance_s
            gaps.append(w_gap)
            if w_gap < 0:
                overlap_windows.append(w)
    gap = min(gaps, default=math.inf)
    margin = gap if math.isfinite(gap) else None
    if zone.inside:
        # Four exhaustive states inside the box: unknown exit and finite overlap block
        # (including stopped AV with leave=inf), whereas finite clearance strictly before
        # every window's start (+ clearance_s) stays unblocked even past preview_s.
        if unknown:
            bw = tuple(
                _window_evidence(w, leave, cfg.clearance_s, "inside_unknown_exit")
                for w in unknown_windows
            ) + tuple(
                _window_evidence(w, leave, cfg.clearance_s, "inside_overlap")
                for w in overlap_windows
            )
            return Candidate(
                commands, "inside_unknown_exit", None, None, True,
                leave_s=leave_s, block_reason="inside_unknown_exit", blocking_windows=bw, **zctx,
            )
        if gap < 0:
            bw = tuple(
                _window_evidence(w, leave, cfg.clearance_s, "inside_overlap")
                for w in overlap_windows
            )
            return Candidate(
                commands, "inside_overlap", None, None, True,
                leave_s=leave_s, block_reason="inside_overlap", blocking_windows=bw, **zctx,
            )
        if leave > cfg.preview_s:
            bw = tuple(
                _window_evidence(w, leave, cfg.clearance_s, "inside_clear_beyond_preview")
                for w in zone.windows
            )
            return Candidate(
                commands, "inside_beyond_preview", None, None, False,
                leave_s=leave_s, block_reason=None, blocking_windows=bw, **zctx,
            )
        return Candidate(commands, "inside_clear", None, None, False, leave_s=leave_s, **zctx)
    if not gaps and not unknown:
        return Candidate(
            commands, "clear_first", None, stop, False, entry_s=entry_s, leave_s=leave_s,
            comfort_stop_margin_m=comfort_stop, **zctx,
        )
    if entry > cfg.preview_s:
        status = "unknown_exit" if unknown else "beyond_preview"
        blocked = stop < 0
        bw = (
            tuple(_window_evidence(w, leave, cfg.clearance_s, "unknown_exit") for w in unknown_windows)
            + tuple(_window_evidence(w, leave, cfg.clearance_s, "beyond_preview") for w in overlap_windows)
            if blocked else ()
        )
        cw = _conflict_window_entries(unknown_windows, overlap_windows)
        return Candidate(
            commands, status, margin, stop, blocked,
            entry_s=entry_s, leave_s=leave_s, block_reason="stop_margin_neg" if blocked else None,
            blocking_windows=bw, comfort_stop_margin_m=comfort_stop,
            conflict_windows=cw, **zctx,
        )
    if unknown or gap < 0:
        # A conflict several seconds away is not an immediate prohibition if we can
        # still brake after this decision. Reject a crossing during the held action.
        status = "unknown_exit" if unknown else "overlap"
        entry_in_hold = entry <= dt * len(commands)
        blocked = entry_in_hold or stop < 0
        bw = (
            tuple(_window_evidence(w, leave, cfg.clearance_s, "unknown_exit") for w in unknown_windows)
            + tuple(_window_evidence(w, leave, cfg.clearance_s, "overlap") for w in overlap_windows)
            if blocked else ()
        )
        cw = _conflict_window_entries(unknown_windows, overlap_windows)
        return Candidate(
            commands, status, margin, stop, blocked,
            entry_s=entry_s, leave_s=leave_s,
            block_reason=("entry_within_hold" if entry_in_hold else "stop_margin_neg") if blocked else None,
            blocking_windows=bw, comfort_stop_margin_m=comfort_stop,
            conflict_windows=cw, **zctx,
        )
    return Candidate(
        commands, "yield_gap", margin, stop, False, entry_s=entry_s, leave_s=leave_s,
        comfort_stop_margin_m=comfort_stop, **zctx,
    )


def _yield_brake(kernel: Actuator) -> float:
    # M2 assumes yield_stop applies full yield_decel immediately, matching
    # actuator.py's min(raw_target_speed, smoothed_speed) clamp at smooth_yield_alpha == 1.0.
    if abs(kernel.smooth_yield_alpha - 1.0) > 1e-9:
        raise ValueError(
            f"M2 requires smooth_yield_alpha == 1.0, got {kernel.smooth_yield_alpha!r}"
        )
    return -kernel.yield_decel


def following_margin(cfg: M2Config, kernel: Actuator, commands: tuple[SpeedCommand, ...],
                     gap_m: float, bike_speed: float) -> float:
    """Minimum bumper gap over a same-path braking continuation, less standstill buffer.

    The rider brakes now. The AV holds this candidate, coasts for the reaction
    delay rounded up to substeps, then brakes at the configured yield rate.
    Check every substep since relative speed can reverse before either stops.
    """
    dt = kernel.dt
    brake = min(_yield_brake(kernel), cfg.max_decel_mps2)
    if brake <= 0:
        raise ValueError("M2 requires a negative yield_decel")
    delay = math.ceil(cfg.reaction_s / dt)
    n = len(commands) + delay + math.ceil(commands[-1].speed / (brake * dt))
    speed = commands[0].speed
    worst = gap_m
    for i in range(n):
        if i < len(commands):
            speed = commands[i].speed
        elif i >= len(commands) + delay:
            speed = max(0., speed - brake * dt)
        bike_speed = max(0., bike_speed - cfg.cyclist_brake_mps2 * dt)
        gap_m += dt * (bike_speed - speed)
        worst = min(worst, gap_m)
    return worst - cfg.following_gap_m


def _zone(env: AVCyclistParallelEnv, snap: SimSnapshot, ego: VehicleState, cfg: M2Config,
          bikes: list[VehicleState]) -> Zone | None:
    ctx = env._row_context
    if ctx is None:
        raise RuntimeError("M2 requires a loaded conflict map")
    site = _find_ego_next_site(ctx, ego)
    if site is None:
        return None
    site_obj, entry, leave, inside = site
    site_id = site_obj.site_id if hasattr(site_obj, "site_id") else str(site_obj)
    windows = []
    for bike in bikes:
        ev = _evaluate_cyclist_row(ctx, ego, bike, snap.tls_link_states, horizon_s=cfg.preview_s)
        if not ev.conflict_relevant or (ev.priority_valid and not ev.has_priority and not ev.inside_zone):
            continue
        if ev.interval_valid:
            start = ev.min_dist_entry_m / bike.speed
            end = ev.max_dist_exit_m / bike.speed + cfg.timing_error_s
        else:
            # Unknown heading or stopped rider. Model a possible restart from rest.
            start = math.sqrt(2 * max(0.0, ev.min_dist_entry_m) / cfg.cyclist_start_accel_mps2)
            if bike.speed > 0:
                start = min(start, ev.min_dist_entry_m / bike.speed)
            end = None
        stopped_outside = bool(
            (not ev.inside_zone)
            and float(bike.speed) < 0.15
            and float(ev.min_dist_entry_m) >= 0.5
        )
        windows.append(Window(
            max(0.0, start - cfg.timing_error_s),
            end,
            cyclist_id=str(bike.veh_id),
            dist_entry_m=_finite_or_none(ev.min_dist_entry_m),
            dist_exit_m=_finite_or_none(ev.max_dist_exit_m),
            interval_valid=bool(ev.interval_valid),
            stopped_outside=stopped_outside,
        ))
    return Zone(entry, leave + ego.length, inside, tuple(windows), site_id=site_id)


def lane_sweep_clear(ego: VehicleState, others: list[VehicleState], target: str,
                     duration: float, gap: float) -> bool:
    """Conservative swept longitudinal band on the origin and destination lanes."""
    if ego.lane_pos + ego.speed * duration >= ego.lane_length:
        return False
    for other in others:
        if other.veh_id == ego.veh_id or other.lane_id not in (ego.lane_id, target):
            continue
        s = (other.x - ego.x) * ego._ux + (other.y - ego.y) * ego._uy
        finish = s + (other.speed - ego.speed) * duration
        limit = gap + (ego.length + other.length) / 2
        if min(s, finish) <= limit and max(s, finish) >= -limit:
            return False
    return True


def planned_links(
    topo: NetTopology, ego: VehicleState, horizon_m: float, *,
    lane_offsets: dict[str, float] | None = None,
) -> dict[str, tuple[JunctionRequestLink, float]]:
    """Follow exact lane connections, optionally recording distances to downstream lanes."""
    links = {}
    i, route = ego.route_index, ego.route
    lane = topo.lanes.get(ego.lane_id)
    if lane is None or not 0 <= i < len(route) or (not ego.is_in_junction and lane.edge_id != route[i]):
        return links
    if ego.is_in_junction:
        pair = _ego_internal_pair_index(ego.lane_id, route, i, topo)
        if pair is None:
            return links
        i = pair
    start_index = i
    d = max(0., ego.lane_length - ego.lane_pos)
    while i + 1 < len(route):
        if ego.is_in_junction and i == start_index:
            link = topo.get_request_by_via(ego.lane_id)
            if link is None or ego.lane_id not in link.via_chain:
                break
            chain = link.via_chain[link.via_chain.index(ego.lane_id) + 1:]
            entry = 0.
        else:
            if d > horizon_m:
                break
            hit = topo.conn_lane_to_request.get((route[i], lane.index, route[i + 1]))
            link = topo.get_request_link(*hit) if hit else None
            if link is None or link.from_lane != lane.index:
                break
            chain, entry = link.via_chain, d
        if link.from_edge != route[i] or link.to_edge != route[i + 1]:
            break
        links.setdefault(link.junction_id, (link, entry))
        lane = topo.lanes.get(f"{link.to_edge}_{link.to_lane}")
        if lane is None:
            break
        for via in chain:
            if lane_offsets is not None and d <= horizon_m:
                lane_offsets.setdefault(via, d)
            d += topo.lane_lengths[via]
        if lane_offsets is not None and d <= horizon_m:
            lane_offsets.setdefault(lane.lane_id, d)
        d += lane.length
        i += 1
    return links


def cyclist_leaders(topo: NetTopology, ego: VehicleState, bikes: list[VehicleState],
                    horizon_m: float) -> list[tuple[float, float]]:
    """Return bumper gaps and speeds of visible riders already on the ego lane path.

    Both SUMO positions are front bumpers. A bicycle's rear may still be on
    the previous lane, so a negative gap must reach the following check.
    """
    if not ego.lane_id or not bikes:
        return []
    offsets: dict[str, float] = {}
    if ego.lane_length - ego.lane_pos <= horizon_m:
        planned_links(topo, ego, horizon_m, lane_offsets=offsets)
    leaders = []
    for bike in bikes:
        if bike.lane_id == ego.lane_id:
            front = bike.lane_pos - ego.lane_pos
        elif bike.lane_id in offsets:
            front = offsets[bike.lane_id] + bike.lane_pos
            if front > horizon_m:
                continue
        else:
            continue
        if front >= 0.:
            leaders.append((front - bike.length, bike.speed))
    return leaders


def parallel_through_links(a: JunctionRequestLink, b: JunctionRequestLink) -> bool:
    """Distinct through lanes must stay separate on both sides of this junction."""
    return (
        a.junction_id == b.junction_id and a.direction == b.direction == "s"
        and a.from_edge == b.from_edge and a.to_edge == b.to_edge
        and a.from_lane != b.from_lane and a.to_lane != b.to_lane
        and b.request_index not in a.foe_request_indices | a.response_request_indices
        and a.request_index not in b.foe_request_indices | b.response_request_indices
    )


def _advance_preview_ego(actuator: Actuator, ego: VehicleState, speed: float) -> VehicleState:
    """Advance ``ego`` by one substep, preserving connector-to-approach continuity under M2."""
    ds = actuator.dt * speed
    next_tls_dist = max(0.0, ego.tls_dist - ds)
    if not ego.is_in_junction or actuator.bounds is None or actuator.topology is None:
        return replace(ego, speed=speed, tls_dist=next_tls_dist)
    info = _downstream_signal_from_conflict_free_connector(actuator.topology, ego)
    if info is None:
        return replace(ego, speed=speed, tls_dist=next_tls_dist)
    link, pair_idx, _rem_internal, _d_tls = info
    topo = actuator.topology
    chain_idx = link.via_chain.index(ego.lane_id)
    rem = ds
    pos = max(0.0, float(ego.lane_pos))
    for via in link.via_chain[chain_idx:]:
        vlen = float(topo.lane_lengths[via])
        if pos + rem < vlen - 1e-9:
            return replace(
                ego,
                speed=speed,
                tls_dist=next_tls_dist,
                lane_id=via,
                lane_pos=pos + rem,
                lane_length=vlen,
            )
        rem -= max(0.0, vlen - pos)
        pos = 0.0
    to_lane_id = f"{link.to_edge}_{link.to_lane}"
    to_lane_spec = topo.lanes.get(to_lane_id)
    if to_lane_spec is None or not math.isfinite(float(to_lane_spec.length)) or float(to_lane_spec.length) <= 0.0:
        return replace(ego, speed=speed, tls_dist=next_tls_dist)
    to_len = float(to_lane_spec.length)
    return replace(
        ego,
        speed=speed,
        tls_dist=next_tls_dist,
        is_in_junction=False,
        road_id=link.to_edge,
        lane_id=to_lane_id,
        lane_index=int(link.to_lane),
        lane_pos=min(rem, to_len),
        lane_length=to_len,
        route_index=pair_idx + 1,
    )


def preview_commands(actuator: Actuator, ego: VehicleState, action: str, previous: float | None,
                     lane_cap: float, motor_cap: float | MotorLimits | None, repeat: int) -> tuple[SpeedCommand, ...]:
    """Advance stop distances. External vehicles are frozen until the next live snapshot."""
    commands = []
    dt = actuator.dt
    for i in range(repeat):
        cmd = actuator.step(ego, action, previous, lane_cap, motor_cap)
        commands.append(cmd)
        if i + 1 < repeat and isinstance(motor_cap, MotorLimits):
            motor_cap = motor_cap.advanced(cmd.speed * dt)
        previous = (cmd.speed - ego.speed) / dt
        ego = _advance_preview_ego(actuator, ego, cmd.speed)
    return tuple(commands)


def _project_ego_to_lane(topo: NetTopology, ego: VehicleState, target: str) -> VehicleState | None:
    """Project ego onto an adjacent lane on the same edge without negative remaining distance."""
    if ego.is_in_junction or not target or target == ego.lane_id:
        return None
    target_lane = topo.lanes.get(target)
    if target_lane is None:
        return replace(ego, lane_id=target)
    lane_pos = min(max(0.0, ego.lane_pos), max(0.0, target_lane.length))
    return replace(
        ego,
        road_id=target_lane.edge_id,
        lane_id=target,
        lane_index=target_lane.index,
        lane_length=target_lane.length,
        lane_pos=lane_pos,
    )


def preview_actions(env: AVCyclistParallelEnv, snap: SimSnapshot, aid: str,
                    legal: np.ndarray) -> tuple[Candidate | None, ...]:
    ego = snap.vehicles[aid]
    cfg = env.m2
    assert cfg is not None
    bikes = [b for _, _, b, _ in env.obs_builder.select_visible_cyclists(
        snap, aid, slot_order="nearest", max_cyclists=0
    )]
    zone = _zone(env, snap, ego, cfg, bikes)
    topo = env._row_context.topology
    horizon_m = env.obs_config.perception_range
    leaders = cyclist_leaders(topo, ego, bikes, horizon_m)
    lane_cap = env._edge_speed_limit(ego)
    motor_cap = env._motorized_speed_limits(
        env._backend.conn, aid, ego, snap.vehicles
    ) if env.motorized_row_guard else None
    kernel = env.actuator
    yield_brake = _yield_brake(kernel)
    out = []
    for i, action in enumerate(env.action_names):
        if not legal[i]:
            out.append(None)
            continue
        lateral_ok = True
        action_leaders = leaders
        if action.startswith("lane_"):
            target = env._adjacent_lane_id(ego, 1 if action == "lane_left" else -1)
            cont = env._get_best_lane_continuation_map(aid, ego, snap)
            target_valid = bool(target and cont and cont.get(target))
            lateral_ok = target_valid and lane_sweep_clear(
                ego, list(snap.vehicles.values()), target, env.LANE_CHANGE_DURATION_S, cfg.lane_gap_m
            )
            if target_valid:
                target_ego = _project_ego_to_lane(topo, ego, target)
                if target_ego is not None:
                    target_leaders = cyclist_leaders(topo, target_ego, bikes, horizon_m)
                    if target_leaders:
                        action_leaders = leaders + target_leaders
        commands = preview_commands(kernel, ego, action, env._prev_cmd_accel.get(aid),
                                    lane_cap, motor_cap, env.action_repeat)
        candidate = assess(
            cfg, kernel.dt, commands, zone, lateral_ok,
            backup_brake=yield_brake,
            comfort_stop_fn=kernel.comfort_stopping_distance,
            initial_speed=ego.speed,
        )
        if action_leaders:
            margin = min(following_margin(cfg, kernel, commands, gap, v) for gap, v in action_leaders)
            status = candidate.status
            block_reason = candidate.block_reason
            if not candidate.blocked and (status == "disjoint" or margin < 0):
                status = "following"
            if margin < 0 and block_reason is None:
                block_reason = "following"
            candidate = replace(
                candidate,
                following_margin_m=margin,
                status=status,
                blocked=candidate.blocked or margin < 0,
                block_reason=block_reason,
            )
        out.append(candidate)
    return tuple(out)
