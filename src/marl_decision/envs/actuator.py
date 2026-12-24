"""Pure speed-command kernel shared by the SUMO adapter and M2 candidate preview."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from marl_decision.envs.conflicts import JunctionRequestLink, NetTopology
from marl_decision.envs.observation import VehicleState

if TYPE_CHECKING:
    from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv

FOLLOW_COMFORT_DECEL = 1.8


def _has_any_tls_indicator(topo: NetTopology, link: JunctionRequestLink) -> bool:
    jtype = str(topo.junction_types.get(link.junction_id, link.junction_type))
    return (
        link.tl_id is not None
        or link.tls_link_index is not None
        or jtype.startswith("traffic_light")
    )


def _is_confirmed_tls_connection(topo: NetTopology, link: JunctionRequestLink) -> bool:
    """Confirm a downstream connection explicitly carries valid TLS metadata."""
    if not link.connection_matched:
        return False
    if link.tl_id is None or link.tls_link_index is None:
        return False
    jtype = str(topo.junction_types.get(link.junction_id, link.junction_type))
    if not jtype.startswith("traffic_light"):
        return False
    tl_logic = topo.tls_logics.get(link.tl_id)
    if tl_logic is None or not tl_logic.phases:
        return False
    link_idx = int(link.tls_link_index)
    return all(0 <= link_idx < len(p.state) for p in tl_logic.phases)


def _is_conflict_free_non_tls_junction(topo: NetTopology, junction_id: str) -> bool:
    """Confirm from complete static topology that every request on ``junction_id`` is non-TLS and conflict-free."""
    if not topo.junction_request_complete.get(junction_id, False):
        return False
    junc_links = topo.junction_requests.get(junction_id)
    if not junc_links:
        return False
    int_lanes = topo.junction_int_lanes.get(junction_id)
    if not int_lanes or len(int_lanes) != len(junc_links):
        return False
    jtype = str(topo.junction_types.get(junction_id, junc_links[0].junction_type))
    if jtype.startswith("traffic_light"):
        return False
    outgoing_targets: set[tuple[str, int]] = set()
    for req in junc_links:
        if not (req.request_explicit and req.conflict_bitstrings_valid and req.connection_matched):
            return False
        if req.tl_id is not None or req.tls_link_index is not None:
            return False
        if req.foe_request_indices or req.response_request_indices or req.cont:
            return False
        target = (req.to_edge, int(req.to_lane))
        if target in outgoing_targets:
            return False
        outgoing_targets.add(target)
    return True


def _resolve_internal_route_pair(
    link: JunctionRequestLink, route: tuple[str, ...], route_index: int
) -> int | None:
    if not route or isinstance(route_index, bool) or not isinstance(route_index, int):
        return None
    if not (0 <= route_index < len(route)):
        return None
    hits: list[int] = []
    if (
        route_index + 1 < len(route)
        and route[route_index] == link.from_edge
        and route[route_index + 1] == link.to_edge
    ):
        hits.append(route_index)
    if (
        route_index > 0
        and route[route_index - 1] == link.from_edge
        and route[route_index] == link.to_edge
    ):
        hits.append(route_index - 1)
    return hits[0] if len(hits) == 1 else None


def _downstream_signal_from_conflict_free_connector(
    topo: NetTopology, veh: VehicleState
) -> tuple[JunctionRequestLink, int, float, float] | None:
    """Confirm ``veh`` is on a conflict-free non-TLS internal connector upstream of a live signal.

    Returns ``(link, route_pair_idx, rem_internal_m, static_tls_dist_m)`` only when
    static topology unambiguously proves both conflict-freedom and downstream lane-level
    signal alignment; returns ``None`` on any missing or uncertain topology so callers
    fall back conservatively to in-junction suppression.
    """
    lane_id = str(veh.lane_id or "")
    if not lane_id.startswith(":"):
        return None
    if not veh.tls_state:
        return None
    tls_dist = float(veh.tls_dist)
    if not math.isfinite(tls_dist):
        return None

    link = topo.get_request_by_via(lane_id)
    if link is None or lane_id not in link.via_chain:
        return None
    if not _is_conflict_free_non_tls_junction(topo, link.junction_id):
        return None

    lane_spec_cur = topo.lanes.get(lane_id)
    if lane_spec_cur is None or not math.isfinite(float(lane_spec_cur.length)) or float(lane_spec_cur.length) <= 0.0:
        return None
    lane_len = float(lane_spec_cur.length)
    lane_pos = float(veh.lane_pos)
    if not math.isfinite(lane_pos) or lane_pos < -1e-3 or lane_pos > lane_len + 1e-3:
        return None

    chain_idx = link.via_chain.index(lane_id)
    rem_internal = max(0.0, lane_len - max(0.0, lane_pos))
    for nxt_via in link.via_chain[chain_idx + 1 :]:
        v_spec = topo.lanes.get(nxt_via)
        if v_spec is None or not math.isfinite(float(v_spec.length)) or float(v_spec.length) < 0.0:
            return None
        rem_internal += float(v_spec.length)

    if tls_dist <= rem_internal + 1e-6:
        return None

    route = tuple(str(e) for e in veh.route) if veh.route else ()
    pair_idx = _resolve_internal_route_pair(link, route, veh.route_index)
    if pair_idx is None:
        return None

    d = rem_internal
    cur_lane_idx = int(link.to_lane)
    edge_idx = pair_idx + 1
    while edge_idx < len(route):
        cur_edge = route[edge_idx]
        lane_spec = topo.lanes.get(f"{cur_edge}_{cur_lane_idx}")
        if (
            lane_spec is None
            or lane_spec.edge_id != cur_edge
            or int(lane_spec.index) != cur_lane_idx
            or not math.isfinite(float(lane_spec.length))
            or float(lane_spec.length) <= 0.0
        ):
            return None
        d += float(lane_spec.length)
        if edge_idx + 1 >= len(route):
            return None

        nxt_edge = route[edge_idx + 1]
        # Require explicit lane-level connection from the current lane; never borrow another lane.
        exact_hit = topo.conn_lane_to_request.get((cur_edge, cur_lane_idx, nxt_edge))
        if exact_hit is None:
            return None
        cl = topo.get_request_link(*exact_hit)
        if (
            cl is None
            or not cl.connection_matched
            or cl.from_edge != cur_edge
            or int(cl.from_lane) != cur_lane_idx
            or cl.to_edge != nxt_edge
        ):
            return None

        if _is_confirmed_tls_connection(topo, cl):
            if cl.junction_id == link.junction_id:
                return None
            if d <= rem_internal + 1e-6:
                return None
            tol = max(0.5, 0.05 * d)
            if abs(tls_dist - d) > tol:
                return None
            return (link, pair_idx, rem_internal, d)
        if _has_any_tls_indicator(topo, cl):
            # Junction or connection has partial/missing TLS metadata -> fail closed.
            return None

        # Intermediate non-TLS junction: only traverse if unambiguously complete & conflict-free.
        if not _is_conflict_free_non_tls_junction(topo, cl.junction_id):
            return None
        for via in cl.via_chain:
            v_spec = topo.lanes.get(via)
            if v_spec is None or not math.isfinite(float(v_spec.length)) or float(v_spec.length) < 0.0:
                return None
            d += float(v_spec.length)
        cur_lane_idx = int(cl.to_lane)
        edge_idx += 1

    return None


def stopping_distance(speed: float, brake: float, dt: float, delay: float = 0.0) -> float:
    """Travel after the reaction delay with SUMO semi-implicit Euler braking."""
    if brake <= 0 or dt <= 0 or delay < 0 or speed < 0:
        raise ValueError("Invalid discrete braking parameters")
    n = max(0, math.ceil(speed / (brake * dt)) - 1)
    return speed * delay + dt * n * (speed - 0.5 * (n + 1) * brake * dt)


def stopping_cap(distance: float, brake: float, dt: float) -> float:
    """Largest next speed v with v*dt + stopping_distance(v, brake, dt) <= distance."""
    if brake <= 0 or dt <= 0:
        raise ValueError("Invalid braking parameters")
    d = max(0.0, distance)
    k = int((math.sqrt(1 + 8 * d / (brake * dt * dt)) - 1) / 2)
    return d / (dt * (k + 1)) + 0.5 * brake * dt * k


@dataclass(slots=True)
class MotorLimits:
    """Most restrictive motor guard and comfort target, before actuator bounds."""

    hard: float
    source: str = "lane"
    other_id: str | None = None
    comfort: float | None = None
    dt: float = 0.0
    brake: float | None = None
    stops: list[tuple[float, float, str, str]] = field(default_factory=list)
    transitions: list[tuple[float, float]] = field(default_factory=list)

    def approach(self, distance: float, limit: float) -> None:
        """Reserve the next substep plus braking room before a lower speed limit."""
        if self.brake is None or limit >= self.hard:
            return
        d = max(0., distance)
        self.transitions.append((d, limit))
        # v*dt + (v**2 - limit**2)/(2*b) <= d whenever v > limit.
        step = self.brake * self.dt
        cap = math.sqrt(limit * limit + 2. * self.brake * d + step * step) - step
        self.restrict(max(limit, cap), "lane_approach")

    def stop(self, distance: float, decel: float, source: str, other_id: str) -> None:
        """A continuous envelope alone can overshoot by a fraction of a substep."""
        d = max(0., distance)
        cap = math.sqrt(2.0 * decel * d)
        if self.brake is not None:
            self.stops.append((d, decel, source, other_id))
            cap = min(cap, stopping_cap(d, self.brake, self.dt))
        self.restrict(cap, source, other_id)

    def advanced(self, distance: float) -> MotorLimits:
        """Conservative one-step preview with stationary stop references."""
        if not (self.stops or self.transitions) or distance <= 0.:
            return self
        updated = replace(self, stops=[], transitions=[])
        for d, limit in self.transitions:
            updated.approach(d - distance, limit)
        for d, decel, source, other_id in self.stops:
            updated.stop(d - distance, decel, source, other_id)
        return updated

    def restrict(self, cap: float, source: str, other_id: str | None = None) -> None:
        if cap < self.hard:
            self.hard, self.source, self.other_id = max(0., cap), source, other_id

    @property
    def target(self) -> float:
        return self.hard if self.comfort is None else min(self.hard, self.comfort)


@dataclass(frozen=True, slots=True)
class SpeedCommand:
    speed: float
    raw_speed: float
    hard_cap: float
    min_reachable: float
    max_reachable: float
    residual: float
    source: str = "unspecified"
    other_id: str | None = None
    profile_cap: float | None = None
    profile_source: str | None = None
    reserve_cap: float | None = None

    @property
    def profile_shortfall(self) -> float:
        return max(0., self.speed - self.profile_cap) if self.profile_cap is not None else 0.

    @property
    def reserve_shortfall(self) -> float:
        return max(0., self.speed - self.reserve_cap) if self.reserve_cap is not None else 0.

    @property
    def reserve_infeasible(self) -> bool:
        return self.reserve_cap is not None and self.min_reachable > self.reserve_cap + 1e-8

    @property
    def feasible(self) -> bool:
        return self.residual <= 1e-8


@dataclass(frozen=True, slots=True)
class Actuator:
    dt: float
    mild_accel_delta: float
    accel_delta: float
    strong_accel_delta: float
    mild_decel_delta: float
    decel_delta: float
    yield_decel: float
    smooth_accel_alpha: float
    smooth_yield_alpha: float
    max_jerk_mps3: float
    brake_release_jerk_mps3: float
    smooth_red_light: bool
    enforce_red_light_stop: bool
    # None preserves historical commands exactly, including unrealizable targets.
    bounds: tuple[float, float] | None = None
    # Static topology attached only under M2; None preserves legacy in-junction behavior.
    topology: NetTopology | None = None

    @classmethod
    def from_env(
        cls,
        env: AVCyclistParallelEnv,
        bounds: tuple[float, float] | None = None,
        topology: NetTopology | None = None,
    ) -> Actuator:
        return cls(
            env.sim_step_length, env.mild_accel_delta, env.accel_delta, env.strong_accel_delta,
            env.mild_decel_delta, env.decel_delta, env.yield_decel, env.smooth_accel_alpha,
            env.smooth_yield_alpha, env.max_jerk_mps3, env.brake_release_jerk_mps3,
            env.smooth_red_light, env.enforce_red_light_stop, bounds, topology,
        )

    def suppresses_signal_stop(self, veh: VehicleState) -> bool:
        """Whether ``veh.is_in_junction`` should suppress downstream signal stopping.

        Legacy actuators (``bounds is None``) and missing/uncertain topology always
        fall back conservatively to ``veh.is_in_junction``. Under M2 with static
        topology, confirmed conflict-free non-signalized internal connectors that
        lead directly to a downstream signal stop line retain stopping protection.
        """
        if not veh.is_in_junction:
            return False
        if self.bounds is None or self.topology is None:
            return True
        return _downstream_signal_from_conflict_free_connector(self.topology, veh) is None

    def yellow_dilemma(self, veh: VehicleState) -> bool:
        """Inside the distance required by the configured yield command plus margin."""
        if veh.tls_state not in ("y", "Y"):
            return False
        brake = max(0.5, abs(float(self.yield_decel)))
        speed = max(0.0, float(veh.speed))
        # A speed exactly on the M2 stopping boundary must remain a stop
        # after SUMO subtracts this substep's travel from the remaining distance.
        tol = 1e-8 if self.bounds is not None else 0.
        return float(veh.tls_dist) + tol < speed * speed / (2.0 * brake) + self.stop_margin

    @property
    def stop_margin(self) -> float:
        return 0.5 if self.smooth_red_light else 1.5

    @property
    def signal_decel(self) -> float:
        return 2.0 if self.smooth_red_light else 3.0

    def _profile_target(self, speed: float, curve: float, decel: float) -> float:
        """Only rate-limit the profile's own request. Other brakes remain independent."""
        if self.bounds is None:
            return curve
        return max(curve, speed - decel * self.dt)

    def needs_red_light_stop(self, veh: VehicleState) -> bool:
        """Trigger the signal stop, allowing yellow dilemma-zone clearance."""
        if not self.enforce_red_light_stop:
            return False
        if self.suppresses_signal_stop(veh) or veh.tls_is_green_or_none:
            return False

        speed = max(0.0, float(veh.speed))
        tls_dist = float(veh.tls_dist)
        red_decel = self.signal_decel
        stop_trigger_dist = max(
            8.0,
            (speed * speed) / (2.0 * red_decel) + (4.5 if self.smooth_red_light else 4.0),
        )

        if veh.tls_state in ("y", "Y"):
            return not self.yellow_dilemma(veh) and tls_dist <= stop_trigger_dist

        if self.smooth_red_light:
            # Allow AVs that slowed early to roll smoothly all the way up to the stop line
            # (~0.5-1.0m) instead of getting trapped 4-6m short with accel masked out.
            if tls_dist > stop_trigger_dist:
                return False
            safe_v = self.red_light_safe_speed(veh)
            return tls_dist <= 1.1 or speed >= max(0.0, safe_v - 0.15)

        return tls_dist <= stop_trigger_dist

    def red_light_safe_speed(self, veh: VehicleState) -> float:
        """Kinematic stopping speed envelope to halt before the stop line."""
        rem_dist = max(0.0, float(veh.tls_dist) - self.stop_margin)
        return math.sqrt(2.0 * self.signal_decel * rem_dist)

    def _apply_jerk_smoothing(
        self, v0: float, dt: float, target_speed: float,
        prev_accel: float | None, yielding: bool, cap_up: float,
    ) -> float:
        """Apply jerk limits to target_speed, capping upward smoothing at cap_up."""
        if self.max_jerk_mps3 <= 0.0 or dt <= 1e-6:
            return target_speed
        a_post = (float(target_speed) - v0) / dt
        prev_a_post = a_post if prev_accel is None else prev_accel
        if prev_a_post < 0.0 and a_post > prev_a_post:
            max_up_da = self.brake_release_jerk_mps3 * dt
            a_lim_up = min(a_post, prev_a_post + max_up_da)
            # Once brake release crosses 0 into positive accel, smoothly cap positive onset
            if prev_a_post < 0.0 < a_lim_up:
                a_lim_up = min(a_lim_up, self.max_jerk_mps3 * dt)
            target_speed = min(float(target_speed), max(0.0, v0 + a_lim_up * dt))
            a_post = (float(target_speed) - v0) / dt
        elif a_post > prev_a_post:
            up_jerk = 1.6 if (v0 < 3.5 and a_post > 0.0) else self.max_jerk_mps3
            max_up_da = up_jerk * dt
            if a_post > prev_a_post + max_up_da:
                a_lim_up = prev_a_post + max_up_da
                target_speed = min(float(target_speed), max(0.0, v0 + a_lim_up * dt))
                a_post = (float(target_speed) - v0) / dt
        max_post_da = (1.15 * self.max_jerk_mps3) * dt
        if not yielding and a_post < prev_a_post - max_post_da and a_post > -3.4:
            a_lim = max(-2.8, prev_a_post - max_post_da)
            smoothed_v = max(float(target_speed), max(0.0, v0 + a_lim * dt))
            target_speed = min(cap_up, smoothed_v)
        return target_speed

    def comfort_stopping_distance(
        self,
        v0: float,
        prev_accel: float | None,
        reaction_s: float = 0.0,
        action: str = "decel",
    ) -> float:
        """Exact free-road discrete stopping distance under jerk-limited gentle braking.

        Mirrors ``Actuator.step`` for ``action`` (default ``"decel"``) with no external
        caps so M2 comfort-margin warnings match real actuator deceleration trajectories.
        """
        dt = self.dt
        v = max(0.0, float(v0))
        if v <= 1e-9 or dt <= 1e-6:
            return 0.0
        a_cmd = float(getattr(self, action + "_delta"))
        if not math.isfinite(a_cmd) or a_cmd >= 0.0:
            return math.inf
        delay = math.ceil(max(0.0, float(reaction_s)) / dt)
        dist = 0.0
        for _ in range(delay):
            dist += v * dt
        prev_a: float | None = None if prev_accel is None else float(prev_accel)
        gentle = action in ("mild_decel", "decel")
        use_smooth = (
            self.smooth_accel_alpha < 1.0 - 1e-9
            or self.max_jerk_mps3 > 0.0
        )
        # Derive a kinematic step bound from (v, a_cmd, dt, jerk, alpha) instead of a fixed cap.
        kinematic_steps = math.ceil(v / (abs(a_cmd) * dt))
        jerk_steps = (
            math.ceil((abs(prev_a or 0.0) + abs(a_cmd)) / (self.max_jerk_mps3 * dt))
            if self.max_jerk_mps3 > 1e-9
            else 0
        )
        filter_steps = (
            math.ceil(10.0 / self.smooth_accel_alpha)
            if 1e-6 < self.smooth_accel_alpha < 1.0 - 1e-9
            else 0
        )
        max_steps = max(400, 2 * (kinematic_steps + jerk_steps + filter_steps) + 64)
        for _ in range(max_steps):
            if v <= 1e-9:
                break
            raw_target = max(0.0, v + a_cmd * dt)
            target = raw_target
            if use_smooth:
                a_raw = (raw_target - v) / dt
                pa = a_raw if prev_a is None else prev_a
                a_smooth = self.smooth_accel_alpha * a_raw + (1.0 - self.smooth_accel_alpha) * pa
                a_eff = max(a_raw, a_smooth) if (self.smooth_red_light and gentle) else min(a_raw, a_smooth)
                target = (
                    max(0.0, v + a_eff * dt)
                    if (self.smooth_red_light and gentle)
                    else min(raw_target, max(0.0, v + a_eff * dt))
                )
            if self.bounds is not None:
                target = min(target, v)
            cap_up = v if self.bounds is not None else max(v, target)
            target = self._apply_jerk_smoothing(v, dt, target, prev_a, yielding=False, cap_up=cap_up)
            if self.bounds is not None:
                accel_b, brake_b = self.bounds
                target = max(0.0, min(v, float(target)))
                target = max(max(0.0, v - brake_b * dt), min(v + accel_b * dt, target))
            else:
                target = max(0.0, float(target))
            if target >= v - 1e-12:
                if prev_a is None or prev_a <= 1e-12:
                    # No-progress guard: never return partial distance while still moving.
                    dist += stopping_distance(v, abs(a_cmd), dt, 0.0)
                    v = 0.0
                    break
                # Positive prev_a drops to 0.0 on this substep (no_accel clamp) and brakes next substep.
                prev_a = 0.0
                dist += v * dt
                continue
            prev_a = (target - v) / dt
            v = target
            dist += v * dt
        if v > 1e-9:
            # Never return an under-counted partial distance if not yet at rest.
            dist += stopping_distance(v, abs(a_cmd), dt, 0.0)
        return dist

    def step(
        self, veh: VehicleState, action: str, prev_accel: float | None,
        lane_cap: float, motor_cap: float | MotorLimits | None = None,
    ) -> SpeedCommand:
        """Compute one substep speed command shared by SUMO execution and M2 preview.

        When ``self.bounds is None``, preserves legacy behavior bit-identically.
        When ``self.bounds`` is set (M2), enforces three decoupled priority layers:
        1. Hard physical constraints (lane_cap, motor.hard, discrete signal stopping_cap)
           — always override jerk smoothing.
        2. Stopping-ability reserve (yellow/red dilemma reserve using yield_decel)
           — always overrides jerk smoothing.
        3. Soft comfort requests (follow_comfort, signal_glide, gentle stop glide)
           — pass through jerk smoothing, with an upper cap of max(v0, soft_cap) so an
           active comfort decel request never causes continued acceleration above v0.

        Yielding note: ``min(a_eff, prev_brake)`` combined with ``min(raw_target_speed, ...)``
        cancels ``smooth_yield_alpha < 1.0`` whenever transitioning from zero/positive accel
        or milder braking, yielding immediate ``yield_decel`` braking. M2 therefore fixes
        ``smooth_yield_alpha == 1.0`` to match this executed semantic and preview backup.
        """
        dt = self.dt
        v0 = max(0.0, float(veh.speed))
        max_v = max(lane_cap, v0 - 2.2 * dt) if self.smooth_red_light else lane_cap
        stop_for_red = self.needs_red_light_stop(veh)
        yielding = action == "yield_stop"
        gentle = action in ("mild_decel", "decel")
        braking = yielding or gentle
        if action in ("strong_accel", "accel", "mild_accel"):
            a_cmd = getattr(self, action + "_delta")
            taper_band = 3.0 if self.smooth_red_light else 1.5
            if self.smooth_accel_alpha < 1.0 - 1e-9 and 0.0 < (max_v - v0) < taper_band:
                a_cmd *= max(0.15, (max_v - v0) / taper_band)
            target_speed = min(max_v, v0 + a_cmd * dt)
        elif braking:
            a_cmd = self.yield_decel if yielding else getattr(self, action + "_delta")
            target_speed = max(0.0, v0 + a_cmd * dt)
        else:
            target_speed = min(max_v, v0)

        raw_target_speed = float(target_speed)

        # Optional smooth accel / yield filtering (strictly non-increasing vs RL target:
        # never accelerates above raw_target_speed).
        if (
            not stop_for_red
            and dt > 1e-6
            and (
                (self.smooth_accel_alpha < 1.0 - 1e-9 and not yielding)
                or (self.smooth_yield_alpha < 1.0 - 1e-9 and yielding)
                or self.max_jerk_mps3 > 0.0
            )
        ):
            a_raw = (raw_target_speed - v0) / dt
            prev_a = a_raw if prev_accel is None else prev_accel
            if yielding:
                # Legacy math note: min(a_eff, prev_brake) and min(raw_target_speed, ...)
                # below cancel smooth_yield_alpha < 1.0 whenever prev_a >= a_raw
                # (positive/zero accel or milder braking), producing an immediate
                # yield_decel brake. M2 rejects smooth_yield_alpha != 1.0 in env setup
                # so configuration matches this fixed immediate-brake semantic.
                prev_brake = min(0.0, prev_a)
                alpha_y = self.smooth_yield_alpha
                a_eff = alpha_y * a_raw + (1.0 - alpha_y) * prev_brake
                a_eff = min(a_eff, prev_brake)
            else:
                # Eliminate dead-time launch lag when transitioning from braking/stop to accel
                if a_raw > 0.0 and prev_a < 0.0:
                    prev_a = 0.0
                a_smooth = self.smooth_accel_alpha * a_raw + (1.0 - self.smooth_accel_alpha) * prev_a
                if braking:
                    if self.smooth_red_light and gentle:
                        # Smoothly ramp into gentle decel (no 30 m/s^3 cliff from accel -> decel)
                        a_eff = max(a_raw, a_smooth)
                    else:
                        a_eff = min(a_raw, a_smooth)
                elif a_raw > 0.0:
                    a_eff = min(a_raw, max(0.0, a_smooth))
                else:
                    a_eff = min(0.0, a_smooth)
            target_speed = (
                max(0.0, min(max_v, v0 + a_eff * dt))
                if (self.smooth_red_light and gentle)
                else min(raw_target_speed, max(0.0, v0 + a_eff * dt))
            )

        motor = motor_cap if isinstance(motor_cap, MotorLimits) else None
        safe_stop_v = None
        signal_guard = stop_for_red or (
            self.smooth_red_light
            and self.enforce_red_light_stop
            and not self.suppresses_signal_stop(veh)
            and veh.tls_state in ("r", "R")
            and 0.0 <= float(veh.tls_dist) <= 45.0
        )

        if self.bounds is None:
            # Legacy path: preserve historical commands bit-identically.
            request_cap: float | None = float(max_v) if self.smooth_red_light else None
            legacy_motor_cap = motor.hard if motor is not None else motor_cap
            if motor is not None and motor.comfort is not None:
                legacy_motor_cap = min(
                    legacy_motor_cap,
                    self._profile_target(v0, motor.comfort, FOLLOW_COMFORT_DECEL),
                )
            if legacy_motor_cap is not None:
                target_speed = min(target_speed, legacy_motor_cap)
                request_cap = (
                    legacy_motor_cap
                    if request_cap is None
                    else min(request_cap, legacy_motor_cap)
                )
            # Enforce red/yellow-light stop guard regardless of whether policy respected mask
            if signal_guard:
                safe_stop_v = self.red_light_safe_speed(veh)
                request_cap = (
                    safe_stop_v if request_cap is None else min(request_cap, safe_stop_v)
                )
                target_speed = min(target_speed, safe_stop_v)
            if stop_for_red and not braking:
                if self.smooth_red_light:
                    # Smooth kinematic glide to red stop line without unprovoked -3.5 slam
                    gentle_v = max(0.0, v0 + min(self.decel_delta, -1.2) * dt)
                    target_speed = min(target_speed, gentle_v)
                else:
                    # Masked action (keep/accel/strong_accel/lane) overridden to safe stopping speed
                    braked_v = max(0.0, v0 + self.yield_decel * dt)
                    target_speed = min(target_speed, braked_v)
            cap_up = request_cap if request_cap is not None else max(max_v, float(target_speed))
            target_speed = self._apply_jerk_smoothing(
                v0, dt, target_speed, prev_accel, yielding, cap_up=cap_up,
            )
            if request_cap is not None:
                target_speed = min(target_speed, request_cap)
            final_speed = max(0.0, float(target_speed))
            cap = math.inf if request_cap is None else request_cap
            return SpeedCommand(final_speed, raw_target_speed, cap, 0.0, math.inf, 0.0)

        # Bounded / M2 path: decouple hard physical constraints, stopping-ability
        # reserve, and soft comfort requests so only soft requests are jerk-smoothed.
        accel, brake = self.bounds

        # Layer 1: Hard physical constraints (ALWAYS override jerk smoothing).
        # Note: max_v above is a softened lane-limit transition request when
        # smooth_red_light is True; true lane_cap is enforced physically here.
        hard_cap, source, other = float(lane_cap), "lane", None
        if motor is not None:
            if motor.hard < hard_cap:
                hard_cap, source, other = motor.hard, motor.source, motor.other_id
        elif motor_cap is not None and motor_cap < hard_cap:
            hard_cap, source = float(motor_cap), "motor"
        if self.enforce_red_light_stop and not self.suppresses_signal_stop(veh) and (
            stop_for_red or veh.tls_state in ("r", "R")
        ):
            stop_cap = stopping_cap(veh.tls_dist - self.stop_margin, brake, dt)
            if stop_cap < hard_cap:
                hard_cap, source, other = stop_cap, "signal", None

        # Layer 2: Stopping-ability reserve (ALWAYS override jerk smoothing).
        # Preserve the ability to keep stopping with yield_stop next substep.
        # Without this reserve a late yellow can switch back to "go" as d shrinks:
        # v*dt + v²/(2*b) <= d uses yellow_dilemma's margin.
        reserve_cap: float | None = None
        if stop_for_red:
            d = max(0.0, veh.tls_dist - self.stop_margin)
            b = min(abs(self.yield_decel), brake)
            reserve_cap = math.sqrt(2.0 * b * d + (b * dt) ** 2) - b * dt

        override_cap = hard_cap if reserve_cap is None else min(hard_cap, reserve_cap)

        # Layer 3: Soft comfort requests (MAY pass through jerk smoothing).
        # Retain the raw original curves in profile/profile_source for shortfall stats.
        soft_cap: float | None = None
        profile, profile_source = None, None
        if motor is not None and motor.comfort is not None:
            profile, profile_source = motor.comfort, "follow_comfort"
            soft_cap = self._profile_target(v0, motor.comfort, FOLLOW_COMFORT_DECEL)
        if signal_guard:
            safe_stop_v = self.red_light_safe_speed(veh)
            if profile is None or safe_stop_v < profile:
                profile, profile_source = safe_stop_v, "signal_glide"
            # Include travel during the command itself; retain continuous curve above for audit.
            d = max(0.0, veh.tls_dist - self.stop_margin)
            target = stopping_cap(d, self.signal_decel, dt)
            glide = self._profile_target(v0, target, self.signal_decel)
            soft_cap = glide if soft_cap is None else min(soft_cap, glide)
        if stop_for_red and not braking:
            if self.smooth_red_light:
                # Smooth kinematic glide to red stop line without unprovoked -3.5 slam
                gentle_v = max(0.0, v0 + min(self.decel_delta, -1.2) * dt)
                soft_cap = gentle_v if soft_cap is None else min(soft_cap, gentle_v)
            else:
                # Masked action (keep/accel/strong_accel/lane) overridden to safe stopping speed
                braked_v = max(0.0, v0 + self.yield_decel * dt)
                target_speed = min(target_speed, braked_v)
                override_cap = min(override_cap, braked_v)

        if soft_cap is not None:
            target_speed = min(target_speed, soft_cap)
        target_speed = min(target_speed, override_cap)
        # Under M2, braking actions (decel/mild_decel/yield_stop) and active signal
        # stops (stop_for_red) must never command speed > v0, even via smoothing.
        no_accel = braking or stop_for_red
        if no_accel:
            target_speed = min(target_speed, v0)

        # Guard: when a comfort decel request is active (soft_cap <= v0), jerk
        # smoothing ramps down from at most 0.0 instead of snapping straight to
        # -1.8/-2.0, and MUST NOT keep accelerating above v0. When soft_cap > v0,
        # avoid overshooting soft_cap upward. Hard/reserve caps and no_accel always win.
        cap_up = override_cap if soft_cap is None else min(override_cap, max(v0, soft_cap))
        if no_accel:
            cap_up = min(cap_up, v0)
        target_speed = self._apply_jerk_smoothing(
            v0, dt, target_speed, prev_accel, yielding, cap_up=cap_up,
        )

        # Enforce Layer 1, Layer 2, and no_accel unconditionally after jerk smoothing.
        target_speed = min(target_speed, override_cap)
        if no_accel:
            target_speed = min(target_speed, v0)
        final_speed = max(0.0, float(target_speed))
        lo, hi = max(0.0, v0 - brake * dt), v0 + accel * dt
        # If the interval is empty, command the strongest modeled brake and report the gap.
        final_speed = max(lo, min(hi, hard_cap, final_speed))
        return SpeedCommand(final_speed, raw_target_speed, hard_cap, lo, hi, max(0.0, lo - hard_cap),
                            source, other, profile, profile_source, reserve_cap)
