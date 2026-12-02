"""Episode-level safety and traffic efficiency metrics (collision, TTC, passing rate, speed)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import math
from typing import Any

from marl_decision.envs.observation import (
    SimSnapshot,
    compute_obb_distance,
    compute_obb_ttc,
    is_forward_or_crossing_conflict,
)


@dataclass
class EpisodeMetrics:
    total_collisions: int = 0
    cyclist_collisions: int = 0
    min_ttc: float = float("inf")
    ttc_risk_steps: int = 0
    av_passing_rate: float = 0.0
    cyclist_passing_rate: float = 0.0
    av_mean_speed: float = 0.0
    cyclist_mean_speed: float = 0.0
    av_mean_stop_time: float = 0.0
    total_substeps: int = 0
    av_active_substeps: int = 0
    ttc_risk_rate: float = 0.0
    av_cyclist_min_ttc: float = float("inf")
    av_cyclist_ttc_risk_steps: int = 0
    av_cyclist_coactive_substeps: int = 0
    av_cyclist_ttc_risk_rate: float = 0.0
    max_drac: float = 0.0
    av_cyclist_max_drac: float = 0.0
    drac_risk_steps: int = 0
    drac_risk_rate: float = 0.0
    collision_occurred: bool = False
    cyclist_collision_occurred: bool = False
    av_timeout: bool = False
    cyclist_drain_censored: bool = False
    gridlock: bool = False
    av_spawned: int = 0
    av_arrived_safely: int = 0
    cyclist_spawned: int = 0
    cyclist_arrived_safely: int = 0
    max_connector_queue: int = 0
    connector_edge_queues: dict[str, int] = field(default_factory=dict)
    occluded_idm_blind_substeps: int = 0
    collision_pair_counts: dict[str, int] = field(default_factory=dict)
    collision_events: list[dict[str, Any]] = field(default_factory=list)
    av_in_junction_stop_substeps: int = 0
    av_stopline_stop_substeps: int = 0
    av_in_junction_stop_time: float = 0.0
    av_stopline_stop_time: float = 0.0
    drain_handed_over_av_cyclist: int = 0
    drain_handed_over_av_motor: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a plain Python dictionary."""
        return asdict(self)


class MetricsTracker:
    """Accumulates per-0.1s-substep safety, efficiency, and connector-spillback metrics.

    Notes on TTC metrics:
    - All AV pairwise TTC evaluations filter out non-conflict rear-following vehicles
      and stopped queues via :func:`is_forward_or_crossing_conflict`.
    - ``ttc_risk_rate`` is ``ttc_risk_steps / av_active_substeps``.
    - ``av_cyclist_ttc_risk_rate`` is ``av_cyclist_ttc_risk_steps / av_cyclist_coactive_substeps``
      (fraction of substeps with at least one active AV AND one active cyclist where
      the minimum AV–cyclist forward/crossing OBB-TTC drops below ``ttc_threshold``).
    """

    def __init__(
        self,
        ttc_threshold: float = 3.0,
        cyclist_vclass: str = "bicycle",
        connector_edge_ids: Sequence[str] | None = None,
        ttc_horizon: float = 5.0,
        ttc_margin: float = 0.30,
        step_length: float = 0.1,
        stop_speed_threshold: float = 0.1,
    ) -> None:
        self.ttc_threshold = float(ttc_threshold)
        self.cyclist_vclass = str(cyclist_vclass)
        self.ttc_horizon = max(float(ttc_horizon), self.ttc_threshold)
        self.ttc_margin = max(0.0, float(ttc_margin))
        self.step_length = max(0.0, float(step_length))
        self.stop_speed_threshold = max(0.0, float(stop_speed_threshold))
        self.connector_edge_ids: tuple[str, ...] = tuple(str(e) for e in (connector_edge_ids or ()))
        self.reset()

    def reset(
        self,
        *,
        expected_av_ids: Sequence[str] | None = None,
        expected_cyclist_ids: Sequence[str] | None = None,
        connector_edge_ids: Sequence[str] | None = None,
    ) -> None:
        """Reset all accumulators for a new episode."""
        if connector_edge_ids is not None:
            self.connector_edge_ids = tuple(str(e) for e in connector_edge_ids)

        self._expected_av_ids: set[str] = set(str(a) for a in (expected_av_ids or ()))
        self._expected_cyclist_ids: set[str] = set(str(c) for c in (expected_cyclist_ids or ()))

        self._known_av_ids: set[str] = set(self._expected_av_ids)
        self._known_cyclist_ids: set[str] = set(self._expected_cyclist_ids)
        self._spawned_av_ids: set[str] = set()
        self._spawned_cyclist_ids: set[str] = set()
        self._arrived_av_ids: set[str] = set()
        self._arrived_cyclist_ids: set[str] = set()
        self._collided_vehicles: set[str] = set()

        self._active_collision_pairs: set[frozenset[str]] = set()
        self._active_drain_collision_pairs: set[frozenset[str]] = set()
        self._drain_collided_vehicles: set[str] = set()
        self._total_collisions: int = 0
        self._cyclist_collisions: int = 0
        self._drain_handed_over_av_cyclist: int = 0
        self._drain_handed_over_av_motor: int = 0
        self._collision_pair_counts: dict[str, int] = {
            "av_av": 0,
            "av_hdv": 0,
            "av_cyclist": 0,
            "hdv_hdv": 0,
            "hdv_cyclist": 0,
            "cyclist_cyclist": 0,
            "other": 0,
        }
        self._collision_events: list[dict[str, Any]] = []

        self._min_ttc: float = float("inf")
        self._ttc_risk_steps: int = 0
        self._total_substeps: int = 0
        self._av_active_substeps: int = 0
        self._av_cyclist_min_ttc: float = float("inf")
        self._av_cyclist_ttc_risk_steps: int = 0
        self._av_cyclist_coactive_substeps: int = 0
        self._max_drac: float = 0.0
        self._av_cyclist_max_drac: float = 0.0
        self._drac_risk_steps: int = 0

        self._av_speed_sum: float = 0.0
        self._av_speed_samples: int = 0
        self._av_stop_substeps: int = 0
        self._av_in_junction_stop_substeps: int = 0
        self._av_stopline_stop_substeps: int = 0
        self._cyclist_speed_sum: float = 0.0
        self._cyclist_speed_samples: int = 0

        self._av_timeout: bool = False
        self._cyclist_drain_censored: bool = False
        self._gridlock: bool = False
        self._occluded_idm_blind_substeps: int = 0

        self._max_connector_queue: int = 0
        self._connector_edge_max: dict[str, int] = {e: 0 for e in self.connector_edge_ids}

    def set_episode_flags(
        self,
        *,
        av_timeout: bool | None = None,
        cyclist_drain_censored: bool | None = None,
        gridlock: bool | None = None,
        occluded_idm_blind_substeps: int | None = None,
    ) -> None:
        """Record episode-level timeout, drain-censoring, gridlock, or blind-substep flags."""
        if av_timeout is not None:
            self._av_timeout = bool(av_timeout)
        if cyclist_drain_censored is not None:
            self._cyclist_drain_censored = bool(cyclist_drain_censored)
        if gridlock is not None:
            self._gridlock = bool(gridlock)
        if occluded_idm_blind_substeps is not None:
            self._occluded_idm_blind_substeps = max(0, int(occluded_idm_blind_substeps))

    def record_drain_handed_over_collisions(self, collisions: Sequence[Any]) -> None:
        """Record post-episode collisions of SUMO-handed-over AVs separately from RL collision gates."""
        current_pairs: set[frozenset[str]] = set()
        unique_cols: list[tuple[frozenset[str], bool, bool, Any]] = []
        for col in collisions:
            if not col.collider and not col.victim:
                continue
            pair = frozenset((col.collider, col.victim))
            if pair in current_pairs:
                continue
            current_pairs.add(pair)
            collider_is_cyc = (
                col.collider in self._known_cyclist_ids
                or col.collider_vclass == self.cyclist_vclass
            )
            victim_is_cyc = (
                col.victim in self._known_cyclist_ids
                or col.victim_vclass == self.cyclist_vclass
            )
            unique_cols.append((pair, collider_is_cyc, victim_is_cyc, col))

        unique_cols.sort(key=lambda item: not (item[1] or item[2]))

        for pair, collider_is_cyc, victim_is_cyc, col in unique_cols:
            collider_seen = bool(col.collider) and (
                col.collider in self._collided_vehicles
                or col.collider in self._drain_collided_vehicles
            )
            victim_seen = bool(col.victim) and (
                col.victim in self._collided_vehicles
                or col.victim in self._drain_collided_vehicles
            )
            already = (
                pair in self._active_drain_collision_pairs
                or pair in self._active_collision_pairs
                or collider_seen
                or victim_seen
            )
            if col.collider:
                self._drain_collided_vehicles.add(col.collider)
                if collider_is_cyc:
                    self._collided_vehicles.add(col.collider)
            if col.victim:
                self._drain_collided_vehicles.add(col.victim)
                if victim_is_cyc:
                    self._collided_vehicles.add(col.victim)
            if not already:
                if collider_is_cyc or victim_is_cyc:
                    self._drain_handed_over_av_cyclist += 1
                else:
                    self._drain_handed_over_av_motor += 1
        self._active_drain_collision_pairs = current_pairs

    def update(self, snapshot: SimSnapshot) -> None:
        """Ingest one 0.1s physics sub-step snapshot."""
        self._total_substeps += 1

        # Update known identities from snapshot metadata and active vehicles
        self._known_av_ids.update(snapshot.av_ids)
        for vid, veh in snapshot.vehicles.items():
            if veh.is_av or vid in self._known_av_ids:
                self._known_av_ids.add(vid)
                self._spawned_av_ids.add(vid)
                self._av_speed_sum += float(veh.speed)
                self._av_speed_samples += 1
                if float(veh.speed) < self.stop_speed_threshold:
                    self._av_stop_substeps += 1
                    if bool(veh.is_in_junction):
                        self._av_in_junction_stop_substeps += 1
                    elif float(veh.dist_to_junction) <= 6.0:
                        self._av_stopline_stop_substeps += 1
            if veh.vclass == self.cyclist_vclass:
                self._known_cyclist_ids.add(vid)
                self._spawned_cyclist_ids.add(vid)
                self._cyclist_speed_sum += float(veh.speed)
                self._cyclist_speed_samples += 1

        for vid in snapshot.departed_ids:
            if vid in self._known_av_ids:
                self._spawned_av_ids.add(vid)
            if vid in self._known_cyclist_ids:
                self._spawned_cyclist_ids.add(vid)

        # Collision accumulation with per-vehicle incident deduplication so one
        # stuck/multi-hit vehicle never inflates total_collisions or cyclist_collisions.
        unique_cols: list[tuple[frozenset[str], bool, Any]] = []
        current_pairs: set[frozenset[str]] = set()
        for col in snapshot.collisions:
            if not col.collider and not col.victim:
                continue
            pair = frozenset((col.collider, col.victim))
            if pair in current_pairs:
                continue
            current_pairs.add(pair)

            collider_is_av = col.collider in self._known_av_ids
            victim_is_av = col.victim in self._known_av_ids
            collider_is_cyc = (
                col.collider in self._known_cyclist_ids
                or col.collider_vclass == self.cyclist_vclass
            )
            victim_is_cyc = (
                col.victim in self._known_cyclist_ids
                or col.victim_vclass == self.cyclist_vclass
            )
            is_av_cyc = (collider_is_av and victim_is_cyc) or (victim_is_av and collider_is_cyc)
            unique_cols.append((pair, is_av_cyc, col))

        # Prioritize AV-cyclist records first within the same substep so a simultaneous
        # multi-vehicle crash involving an AV and a cyclist is attributed cleanly once.
        unique_cols.sort(key=lambda item: not item[1])

        for pair, is_av_cyc, col in unique_cols:
            collider_seen = bool(col.collider) and (col.collider in self._collided_vehicles)
            victim_seen = bool(col.victim) and (col.victim in self._collided_vehicles)
            already_counted_incident = (
                pair in self._active_collision_pairs or collider_seen or victim_seen
            )

            if col.collider:
                self._collided_vehicles.add(col.collider)
            if col.victim:
                self._collided_vehicles.add(col.victim)

            if already_counted_incident:
                continue

            self._total_collisions += 1
            if is_av_cyc:
                self._cyclist_collisions += 1

            def _role_tag(vid_s: str, vclass_s: str) -> str:
                if vid_s in self._known_av_ids:
                    return "av"
                if vid_s in self._known_cyclist_ids or vclass_s == self.cyclist_vclass:
                    return "cyclist"
                if vid_s:
                    return "hdv"
                return "other"

            r1 = _role_tag(col.collider, col.collider_vclass)
            r2 = _role_tag(col.victim, col.victim_vclass)
            pair_order = {"av": 0, "hdv": 1, "cyclist": 2, "other": 3}
            a_tag, b_tag = sorted((r1, r2), key=lambda t: pair_order.get(t, 3))
            pair_key = f"{a_tag}_{b_tag}"
            if pair_key not in self._collision_pair_counts:
                pair_key = "other"
            self._collision_pair_counts[pair_key] += 1
            self._collision_events.append(
                {
                    "sim_time": round(float(snapshot.sim_time), 2),
                    "collider": str(col.collider),
                    "victim": str(col.victim),
                    "pair_type": pair_key,
                    "lane_id": str(col.lane_id),
                    "in_junction": bool(str(col.lane_id).startswith(":")),
                    "collision_type": str(col.collision_type),
                }
            )

        self._active_collision_pairs = current_pairs

        # Arrivals (safe arrivals exclude any vehicle that collided earlier or on this step)
        for vid in snapshot.arrived_ids:
            if vid in self._known_av_ids:
                self._spawned_av_ids.add(vid)
                if vid not in self._collided_vehicles:
                    self._arrived_av_ids.add(vid)
            if vid in self._known_cyclist_ids:
                self._spawned_cyclist_ids.add(vid)
                if vid not in self._collided_vehicles:
                    self._arrived_cyclist_ids.add(vid)

        # Pairwise 2D swept OBB/SAT TTC for every active AV vs forward/crossing conflict vehicles
        active_avs = [
            veh
            for vid, veh in snapshot.vehicles.items()
            if veh.is_av or vid in self._known_av_ids
        ]
        if active_avs:
            self._av_active_substeps += 1
            has_active_cyclist = any(
                (veh.vclass == self.cyclist_vclass or vid in self._known_cyclist_ids)
                and not (veh.is_av or vid in self._known_av_ids)
                for vid, veh in snapshot.vehicles.items()
            )
            if has_active_cyclist:
                self._av_cyclist_coactive_substeps += 1

            step_min_ttc = self.ttc_horizon
            step_av_cyc_min_ttc = self.ttc_horizon
            step_max_drac = 0.0
            step_av_cyc_max_drac = 0.0
            for av in active_avs:
                av_speed = float(av.speed)
                av_vx = float(av.vx) if av.vx is not None else av_speed * math.sin(math.radians(float(av.angle_deg)))
                av_vy = float(av.vy) if av.vy is not None else av_speed * math.cos(math.radians(float(av.angle_deg)))
                for other_id, other in snapshot.vehicles.items():
                    if other_id == av.veh_id:
                        continue
                    if not is_forward_or_crossing_conflict(av, other):
                        continue
                    ttc = compute_obb_ttc(
                        av,
                        other,
                        margin=self.ttc_margin,
                        horizon=self.ttc_horizon,
                    )
                    if ttc < step_min_ttc:
                        step_min_ttc = ttc
                    is_other_cyc = (
                        other.vclass == self.cyclist_vclass
                        or other_id in self._known_cyclist_ids
                    )
                    if is_other_cyc and ttc < step_av_cyc_min_ttc:
                        step_av_cyc_min_ttc = ttc

                    if ttc < self.ttc_horizon and av_speed > 0.1:
                        rx = float(other.x) - float(av.x)
                        ry = float(other.y) - float(av.y)
                        dist_c = math.hypot(rx, ry)
                        o_vx = (
                            float(other.vx)
                            if other.vx is not None
                            else float(other.speed) * math.sin(math.radians(float(other.angle_deg)))
                        )
                        o_vy = (
                            float(other.vy)
                            if other.vy is not None
                            else float(other.speed) * math.cos(math.radians(float(other.angle_deg)))
                        )
                        if dist_c > 1e-6:
                            v_close = max(0.0, -(((o_vx - av_vx) * rx + (o_vy - av_vy) * ry) / dist_c))
                        else:
                            v_close = av_speed
                        if v_close > 0.0:
                            d_clear = max(compute_obb_distance(av, other), 0.25)
                            drac = min(20.0, (v_close * v_close) / (2.0 * d_clear))
                            if drac > step_max_drac:
                                step_max_drac = drac
                            if is_other_cyc and drac > step_av_cyc_max_drac:
                                step_av_cyc_max_drac = drac

            if step_min_ttc < self.ttc_horizon:
                self._min_ttc = min(self._min_ttc, step_min_ttc)
            if step_min_ttc < self.ttc_threshold:
                self._ttc_risk_steps += 1

            if step_av_cyc_min_ttc < self.ttc_horizon:
                self._av_cyclist_min_ttc = min(self._av_cyclist_min_ttc, step_av_cyc_min_ttc)
            if step_av_cyc_min_ttc < self.ttc_threshold:
                self._av_cyclist_ttc_risk_steps += 1

            if step_max_drac > self._max_drac:
                self._max_drac = step_max_drac
            if step_av_cyc_max_drac > self._av_cyclist_max_drac:
                self._av_cyclist_max_drac = step_av_cyc_max_drac
            if step_max_drac > 3.4:
                self._drac_risk_steps += 1

        # Connector queue spillback monitoring
        if self.connector_edge_ids:
            for edge_id in self.connector_edge_ids:
                if edge_id in snapshot.edge_vehicle_counts:
                    count = int(snapshot.edge_vehicle_counts[edge_id])
                else:
                    count = sum(1 for v in snapshot.vehicles.values() if v.road_id == edge_id)
                if count > self._connector_edge_max.get(edge_id, 0):
                    self._connector_edge_max[edge_id] = count
                if count > self._max_connector_queue:
                    self._max_connector_queue = count

    def compute(self) -> EpisodeMetrics:
        """Compute summary ``EpisodeMetrics`` from accumulated sub-steps."""
        av_denom = max(len(self._spawned_av_ids), len(self._expected_av_ids))
        cyc_denom = max(len(self._spawned_cyclist_ids), len(self._expected_cyclist_ids))

        # Re-check safe arrivals against all vehicles that ever collided
        safe_av_arrivals = self._arrived_av_ids - self._collided_vehicles
        safe_cyc_arrivals = self._arrived_cyclist_ids - self._collided_vehicles

        av_passing_rate = len(safe_av_arrivals) / av_denom if av_denom > 0 else 0.0
        cyclist_passing_rate = len(safe_cyc_arrivals) / cyc_denom if cyc_denom > 0 else 0.0

        av_mean_speed = (
            self._av_speed_sum / self._av_speed_samples if self._av_speed_samples > 0 else 0.0
        )
        av_mean_stop_time = (
            (self._av_stop_substeps * self.step_length) / float(len(self._spawned_av_ids))
            if self._spawned_av_ids
            else 0.0
        )
        cyclist_mean_speed = (
            self._cyclist_speed_sum / self._cyclist_speed_samples
            if self._cyclist_speed_samples > 0
            else 0.0
        )
        ttc_risk_rate = (
            self._ttc_risk_steps / self._av_active_substeps
            if self._av_active_substeps > 0
            else 0.0
        )
        av_cyclist_ttc_risk_rate = (
            self._av_cyclist_ttc_risk_steps / self._av_cyclist_coactive_substeps
            if self._av_cyclist_coactive_substeps > 0
            else 0.0
        )
        drac_risk_rate = (
            self._drac_risk_steps / self._av_active_substeps
            if self._av_active_substeps > 0
            else 0.0
        )

        av_in_junc_stop_time = (
            (self._av_in_junction_stop_substeps * self.step_length)
            / float(len(self._spawned_av_ids))
            if self._spawned_av_ids
            else 0.0
        )
        av_stopline_stop_time = (
            (self._av_stopline_stop_substeps * self.step_length)
            / float(len(self._spawned_av_ids))
            if self._spawned_av_ids
            else 0.0
        )
        return EpisodeMetrics(
            total_collisions=self._total_collisions,
            cyclist_collisions=self._cyclist_collisions,
            min_ttc=self._min_ttc,
            ttc_risk_steps=self._ttc_risk_steps,
            av_passing_rate=av_passing_rate,
            cyclist_passing_rate=cyclist_passing_rate,
            av_mean_speed=av_mean_speed,
            cyclist_mean_speed=cyclist_mean_speed,
            av_mean_stop_time=av_mean_stop_time,
            total_substeps=self._total_substeps,
            av_active_substeps=self._av_active_substeps,
            ttc_risk_rate=ttc_risk_rate,
            av_cyclist_min_ttc=self._av_cyclist_min_ttc,
            av_cyclist_ttc_risk_steps=self._av_cyclist_ttc_risk_steps,
            av_cyclist_coactive_substeps=self._av_cyclist_coactive_substeps,
            av_cyclist_ttc_risk_rate=av_cyclist_ttc_risk_rate,
            max_drac=self._max_drac,
            av_cyclist_max_drac=self._av_cyclist_max_drac,
            drac_risk_steps=self._drac_risk_steps,
            drac_risk_rate=drac_risk_rate,
            collision_occurred=self._total_collisions > 0,
            cyclist_collision_occurred=self._cyclist_collisions > 0,
            av_timeout=self._av_timeout,
            cyclist_drain_censored=self._cyclist_drain_censored,
            gridlock=self._gridlock,
            av_spawned=len(self._spawned_av_ids),
            av_arrived_safely=len(safe_av_arrivals),
            cyclist_spawned=len(self._spawned_cyclist_ids),
            cyclist_arrived_safely=len(safe_cyc_arrivals),
            max_connector_queue=self._max_connector_queue,
            connector_edge_queues=dict(self._connector_edge_max),
            occluded_idm_blind_substeps=self._occluded_idm_blind_substeps,
            collision_pair_counts=dict(self._collision_pair_counts),
            collision_events=list(self._collision_events),
            av_in_junction_stop_substeps=self._av_in_junction_stop_substeps,
            av_stopline_stop_substeps=self._av_stopline_stop_substeps,
            av_in_junction_stop_time=av_in_junc_stop_time,
            av_stopline_stop_time=av_stopline_stop_time,
            drain_handed_over_av_cyclist=self._drain_handed_over_av_cyclist,
            drain_handed_over_av_motor=self._drain_handed_over_av_motor,
        )
