"""Read-only per-slot cyclist risk evidence aligned with ``PreSamplingShield`` slots.

This module builds immutable, current-snapshot-only structural/kinematic/RoW evidence
for each cyclist occupying a shield observation slot. It STRICTLY never inspects
cyclist future routes (``cyc.route`` / ``cyc.route_index``), future signal phases,
or future braking trajectories.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from marl_decision.envs.conflicts import evaluate_vehicle_conflict_state, validate_snapshot
from marl_decision.envs.observation import PreparedOccluder, SimSnapshot, VehicleState
from marl_decision.envs.row_features import (
    _find_ego_next_site,
    _is_heading_aligned_with_lane,
    _lookup_tls_char,
    _pair_ego_must_yield_checked,
    _validate_cyclist_lane_state,
)

if TYPE_CHECKING:
    from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv


def _finite_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


@dataclass(frozen=True, slots=True)
class CyclistRiskEvidence:
    """Immutable read-only per-slot cyclist evidence aligned with shield cyclist slots."""

    # Identity
    cyclist_id: str
    slot_idx: int
    snapshot_time: float

    # Ego-frame alignment anchor (from the same snapshot as shield_obs)
    rel_long_m: float | None
    rel_lat_m: float | None

    # Topology
    site_id: str | None
    site_valid: bool
    ego_inside_zone: bool
    conflict_relevant: bool
    topology_valid: bool

    # Right-of-way & current signal
    priority_valid: bool
    has_priority: bool
    tls_state: str | None
    tls_valid: bool

    # Spatial (current snapshot only)
    inside_zone: bool
    dist_entry_m: float | None
    dist_exit_m: float | None
    dist_stopline_m: float | None

    # Current motion (current snapshot only)
    speed_mps: float | None
    accel_mps2: float | None
    heading: float | None

    # Evidence quality / ambiguity guards
    motion_valid: bool
    route_ambiguous: bool
    topology_unambiguous: bool
    risk_ambiguous: bool
    evidence_valid: bool
    dist_zone_entry_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return strictly JSON-serializable primitive dictionary (no NaN/Inf)."""
        return {
            "cyclist_id": str(self.cyclist_id),
            "slot_idx": int(self.slot_idx),
            "snapshot_time": _finite_float_or_none(self.snapshot_time),
            "rel_long_m": _finite_float_or_none(self.rel_long_m),
            "rel_lat_m": _finite_float_or_none(self.rel_lat_m),
            "site_id": str(self.site_id) if self.site_id is not None else None,
            "site_valid": bool(self.site_valid),
            "ego_inside_zone": bool(self.ego_inside_zone),
            "conflict_relevant": bool(self.conflict_relevant),
            "topology_valid": bool(self.topology_valid),
            "priority_valid": bool(self.priority_valid),
            "has_priority": bool(self.has_priority),
            "tls_state": str(self.tls_state) if self.tls_state is not None else None,
            "tls_valid": bool(self.tls_valid),
            "inside_zone": bool(self.inside_zone),
            "dist_entry_m": _finite_float_or_none(self.dist_entry_m),
            "dist_exit_m": _finite_float_or_none(self.dist_exit_m),
            "dist_stopline_m": _finite_float_or_none(self.dist_stopline_m),
            "dist_zone_entry_m": _finite_float_or_none(self.dist_zone_entry_m),
            "speed_mps": _finite_float_or_none(self.speed_mps),
            "accel_mps2": _finite_float_or_none(self.accel_mps2),
            "heading": _finite_float_or_none(self.heading),
            "motion_valid": bool(self.motion_valid),
            "route_ambiguous": bool(self.route_ambiguous),
            "topology_unambiguous": bool(self.topology_unambiguous),
            "risk_ambiguous": bool(self.risk_ambiguous),
            "evidence_valid": bool(self.evidence_valid),
        }


def validate_slot_evidence(
    evidence: Any,
    *,
    slot_idx: int,
    obs_present: bool,
    obs_long_m: float,
    obs_lat_m: float,
    expected_snapshot_time: float | None = None,
    require_snapshot_time: bool = False,
    pos_tol_m: float = 0.15,
) -> tuple[bool, str | None]:
    """Validate that a single slot's ``CyclistRiskEvidence`` aligns with ``shield_obs``.

    Returns ``(aligned, reject_reason)``. When ``obs_present`` is False and
    ``evidence`` is None, the slot is cleanly empty (callers should skip auditing).
    """
    if not obs_present:
        if evidence is None:
            return True, None
        return False, "empty_obs_slot"

    if evidence is None:
        return False, "missing_evidence"
    if not isinstance(evidence, CyclistRiskEvidence):
        return False, "invalid_evidence_type"
    if int(evidence.slot_idx) != int(slot_idx):
        return False, "slot_idx_mismatch"
    if not str(evidence.cyclist_id):
        return False, "missing_cyclist_id"
    snap_t = _finite_float_or_none(evidence.snapshot_time)
    if snap_t is None or snap_t < 0.0:
        return False, "invalid_snapshot_time"
    if expected_snapshot_time is None:
        if require_snapshot_time:
            return False, "missing_snapshot_time"
    else:
        exp_t = _finite_float_or_none(expected_snapshot_time)
        if exp_t is None or abs(snap_t - exp_t) > 1e-6:
            return False, "stale_snapshot_time"
    rel_long = _finite_float_or_none(evidence.rel_long_m)
    rel_lat = _finite_float_or_none(evidence.rel_lat_m)
    if rel_long is None or rel_lat is None:
        return False, "missing_rel_pos"
    if (
        abs(float(obs_long_m) - rel_long) > float(pos_tol_m)
        or abs(float(obs_lat_m) - rel_lat) > float(pos_tol_m)
    ):
        return False, "obs_pos_mismatch"
    if not bool(evidence.evidence_valid):
        return False, "evidence_invalid"
    return True, None


def _resolve_outgoing_tls(
    conts: Sequence[Any],
    topology: Any,
    tls_link_states: Mapping[str, str] | None,
    *,
    expected_junction_id: str | None = None,
) -> tuple[str | None, bool, bool]:
    """Inspect current TLS states across all static outgoing continuations.

    Returns ``(unanimous_tls_char, tls_valid, same_junction)`` without reading cyclist
    future routes or future signal phases. ``tls_valid`` is True only when every
    outgoing continuation reaches a signalized link with a valid TLS lookup and all
    continuations agree on the same canonical signal character.
    """
    if not conts or tls_link_states is None:
        return None, False, False

    seen_chars: set[str] = set()
    seen_juncs: set[str] = set()
    for cand in conts:
        jid = getattr(cand, "hit_junction_id", None)
        ridx = getattr(cand, "hit_request_index", None)
        if jid is None or ridx is None:
            return None, False, False
        if expected_junction_id is not None and str(jid) != str(expected_junction_id):
            return None, False, False
        seen_juncs.add(str(jid))
        req_link = topology.get_request_link(jid, ridx)
        if (
            req_link is None
            or req_link.tl_id is None
            or req_link.tls_link_index is None
        ):
            return None, False, False
        ch, ok = _lookup_tls_char(req_link.tl_id, req_link.tls_link_index, tls_link_states)
        if not ok or ch is None:
            return None, False, False
        seen_chars.add(str(ch))

    same_junc = len(seen_juncs) == 1
    if len(seen_chars) == 1 and same_junc:
        return next(iter(seen_chars)), True, True
    return None, False, same_junc


def build_cyclist_risk_evidence_for_slot(
    ctx: Any,
    ego: VehicleState,
    cyc: VehicleState,
    tls_link_states: Mapping[str, str] | None,
    *,
    slot_idx: int,
    snapshot_time: float,
    ego_site_info: tuple[Any, float, float, bool] | None = None,
    ego_route_valid: bool | None = None,
) -> CyclistRiskEvidence:
    """Build immutable ``CyclistRiskEvidence`` for one visible cyclist slot.

    STRICTLY never reads ``cyc.route``, ``cyc.route_index``, future signal timing,
    or future braking behavior.
    """
    fx = float(ego._ux)
    fy = float(ego._uy)
    lx = -fy
    ly = fx
    dx = float(cyc.x) - float(ego.x)
    dy = float(cyc.y) - float(ego.y)
    rel_long_m = _finite_float_or_none(dx * fx + dy * fy)
    rel_lat_m = _finite_float_or_none(dx * lx + dy * ly)

    speed_mps = _finite_float_or_none(cyc.speed)
    if speed_mps is not None and speed_mps < 0.0:
        speed_mps = None
    accel_mps2 = _finite_float_or_none(cyc.accel)
    heading = _finite_float_or_none(cyc.angle_deg)
    snap_t = float(snapshot_time) if math.isfinite(float(snapshot_time)) else -1.0

    # Default invalid/conservative fields when map context or lane validation fails.
    site_id: str | None = None
    site_valid = False
    ego_inside_zone = False
    conflict_relevant = False
    topology_valid = False
    priority_valid = False
    has_priority = False
    tls_state: str | None = None
    tls_valid = False
    inside_zone = False
    dist_entry_m: float | None = None
    dist_exit_m: float | None = None
    dist_stopline_m: float | None = None
    dist_zone_entry_m: float | None = None
    motion_valid = False
    route_ambiguous = True
    topology_unambiguous = False
    risk_ambiguous = True

    if ctx is not None:
        topo = ctx.topology
        if ego_route_valid is None:
            e_route = tuple(str(e) for e in ego.route) if ego.route else ()
            e_lane = str(ego.lane_id) if ego.lane_id else ""
            if e_lane and e_route:
                e_snap = validate_snapshot(
                    str(ego.veh_id),
                    lane_id=e_lane,
                    lane_pos=ego.lane_pos,
                    lane_length=ego.lane_length,
                    route=e_route,
                    route_index=ego.route_index,
                    topology=topo,
                )
                ego_route_valid = bool(e_snap.is_route_snapshot_valid)
            else:
                ego_route_valid = False

        if ego_site_info is None and ego_route_valid:
            ego_site_info = _find_ego_next_site(ctx, ego)

        ego_site = None
        if ego_site_info is not None:
            ego_site = ego_site_info[0]
            site_id = str(ego_site.site_id) if hasattr(ego_site, "site_id") else str(ego_site)
            site_valid = True
            ego_inside_zone = bool(ego_site_info[3])

        lane = _validate_cyclist_lane_state(cyc, topo)
        conts = ctx.lane_continuations.get(lane.lane_id, ()) if lane is not None else ()

        if lane is not None:
            heading_aligned = _is_heading_aligned_with_lane(lane, cyc)
            motion_valid = bool(
                speed_mps is not None
                and accel_mps2 is not None
                and heading is not None
                and heading_aligned
            )
            route_ambiguous = len(conts) != 1

        if bool(ego_route_valid) and lane is not None and bool(conts):
            topology_valid = True
            is_internal_lane = lane.lane_id.startswith(":")

            if ego_site is not None:
                records_by_bike_key: dict[tuple[str, int], list[Any]] = {}
                for rec in ego_site.records:
                    records_by_bike_key.setdefault(
                        (rec.junction_id, rec.tls.bike_request_index), []
                    ).append(rec)

                hits = 0
                any_inside = False
                any_priority = False
                any_non_priority = False
                saw_priority_unknown = False
                d_entries: list[float] = []
                d_exits: list[float] = []
                d_stoplines: list[float] = []
                d_zone_entries: list[float] = []
                missing_zone_entry = False

                for cand in conts:
                    if cand.hit_junction_id is None or cand.hit_request_index is None:
                        continue
                    matched_recs = records_by_bike_key.get(
                        (cand.hit_junction_id, cand.hit_request_index)
                    )
                    if not matched_recs:
                        continue
                    cand_snap = validate_snapshot(
                        str(cyc.veh_id),
                        lane_id=lane.lane_id,
                        lane_pos=cyc.lane_pos,
                        lane_length=cyc.lane_length,
                        route=cand.route,
                        route_index=cand.route_index,
                        topology=topo,
                    )
                    if not cand_snap.is_route_snapshot_valid:
                        continue
                    cand_hit = False
                    for rec in matched_recs:
                        st = evaluate_vehicle_conflict_state(
                            cand_snap, rec, topo, side="bike"
                        )
                        if st.route_progress not in ("approaching", "inside"):
                            continue
                        if (
                            st.dist_to_connection_entry_m is None
                            or st.dist_to_connection_exit_m is None
                        ):
                            continue
                        cand_hit = True
                        if st.route_progress == "inside":
                            any_inside = True
                            d_entries.append(0.0)
                            d_zone_entries.append(0.0)
                        else:
                            d_conn = float(st.dist_to_connection_entry_m)
                            d_entries.append(d_conn)
                            if not is_internal_lane:
                                d_stoplines.append(d_conn)
                            d_ze = _finite_float_or_none(st.dist_to_zone_entry_m)
                            if d_ze is not None:
                                d_zone_entries.append(d_ze)
                            else:
                                missing_zone_entry = True
                        d_exits.append(float(st.dist_to_connection_exit_m))
                        bl = ego_site.bike_links_by_req.get(rec.tls.bike_request_index)
                        if bl is None:
                            saw_priority_unknown = True
                        else:
                            must_yield, valid = _pair_ego_must_yield_checked(
                                ego_site.av_link, bl, rec, tls_link_states
                            )
                            if must_yield and valid:
                                any_priority = True
                            elif (not must_yield) and valid:
                                any_non_priority = True
                            elif not valid:
                                saw_priority_unknown = True
                    if cand_hit:
                        hits += 1

                if hits > 0 and d_entries and d_exits:
                    conflict_relevant = True
                    inside_zone = any_inside
                    cyc_len = (
                        max(0.0, float(cyc.length))
                        if _finite_float_or_none(cyc.length) is not None
                        else 0.0
                    )
                    dist_entry_m = 0.0 if any_inside else float(min(d_entries))
                    dist_exit_m = float(max(d_exits) + cyc_len)
                    if (not any_inside) and d_stoplines:
                        dist_stopline_m = float(min(d_stoplines))
                    if any_inside:
                        dist_zone_entry_m = 0.0
                    elif (not missing_zone_entry) and d_zone_entries:
                        dist_zone_entry_m = float(min(d_zone_entries))
                    if any_priority:
                        has_priority = True
                        priority_valid = True
                    elif saw_priority_unknown:
                        has_priority = False
                        priority_valid = False
                    else:
                        has_priority = False
                        priority_valid = True
                    # Require unanimous valid TLS across ALL static outgoing continuations
                    # at the conflict junction so a non-conflicting green branch cannot mask
                    # signal ambiguity when cyclist route is unknown.
                    tls_state, tls_valid, _ = _resolve_outgoing_tls(
                        conts,
                        topo,
                        tls_link_states,
                        expected_junction_id=str(ego_site.junction_id),
                    )
                    # Pure topological/geometric certainty: all static continuations hit
                    # the same ego conflict site unanimously.
                    topology_unambiguous = bool(hits == len(conts))
                    # Joint conservative risk certainty: requires topological unanimity,
                    # valid unanimous priority, AND unanimous current signal evidence.
                    risk_ambiguous = bool(
                        (not topology_unambiguous)
                        or (not priority_valid)
                        or (any_priority and any_non_priority)
                        or (not tls_valid)
                    )
                else:
                    # Verified topological non-conflict with ego's next site (0/N continuations hit):
                    # pure topological certainty is True, while joint risk_ambiguous stays conservative
                    # whenever current signal evidence is missing or mixed across branches.
                    topology_unambiguous = True
                    tls_state, tls_valid, same_junc = _resolve_outgoing_tls(
                        conts, topo, tls_link_states
                    )
                    risk_ambiguous = not tls_valid
                    if (
                        not is_internal_lane
                        and same_junc
                        and all(len(c.route) == 2 and c.route_index == 0 for c in conts)
                    ):
                        dist_stopline_m = max(0.0, float(lane.length) - float(cyc.lane_pos))
            else:
                # No downstream conflict site for ego (site_valid=False): neither topological
                # certainty nor joint risk certainty can be claimed.
                topology_unambiguous = False
                risk_ambiguous = True
                tls_state, tls_valid, same_junc = _resolve_outgoing_tls(
                    conts, topo, tls_link_states
                )
                if (
                    not is_internal_lane
                    and same_junc
                    and all(len(c.route) == 2 and c.route_index == 0 for c in conts)
                ):
                    dist_stopline_m = max(0.0, float(lane.length) - float(cyc.lane_pos))

    evidence_valid = bool(
        snap_t >= 0.0
        and bool(str(cyc.veh_id))
        and int(slot_idx) >= 0
        and rel_long_m is not None
        and rel_lat_m is not None
        and topology_valid
        and motion_valid
    )

    return CyclistRiskEvidence(
        cyclist_id=str(cyc.veh_id),
        slot_idx=int(slot_idx),
        snapshot_time=snap_t,
        rel_long_m=rel_long_m,
        rel_lat_m=rel_lat_m,
        site_id=site_id,
        site_valid=site_valid,
        ego_inside_zone=ego_inside_zone,
        conflict_relevant=conflict_relevant,
        topology_valid=topology_valid,
        priority_valid=priority_valid,
        has_priority=has_priority,
        tls_state=tls_state,
        tls_valid=tls_valid,
        inside_zone=inside_zone,
        dist_entry_m=dist_entry_m,
        dist_exit_m=dist_exit_m,
        dist_stopline_m=dist_stopline_m,
        speed_mps=speed_mps,
        accel_mps2=accel_mps2,
        heading=heading,
        motion_valid=motion_valid,
        route_ambiguous=route_ambiguous,
        topology_unambiguous=topology_unambiguous,
        risk_ambiguous=risk_ambiguous,
        evidence_valid=evidence_valid,
        dist_zone_entry_m=dist_zone_entry_m,
    )


def build_cyclist_risk_evidence(
    env: AVCyclistParallelEnv,
    snap: SimSnapshot,
    agent_id: str,
    *,
    _prepared_occluders: tuple[PreparedOccluder, ...] | None = None,
) -> tuple[CyclistRiskEvidence | None, ...]:
    """Build fixed-length per-slot ``CyclistRiskEvidence`` aligned with ``build_shield_obs``.

    The returned tuple always has length ``env.obs_builder.shield_max_cyclists``
    (or ``env.obs_builder.config.max_cyclists`` when obs is shared), with ``None``
    in empty cyclist slots.
    """
    ob = env.obs_builder
    max_cyc = (
        int(ob.config.max_cyclists)
        if ob.actor_and_shield_share_obs
        else int(ob.shield_max_cyclists)
    )
    out: list[CyclistRiskEvidence | None] = [None] * max_cyc

    ego = snap.vehicles.get(agent_id)
    if ego is None:
        return tuple(out)

    ctx = getattr(env, "_row_context", None)
    ego_route_valid = False
    ego_site_info = None
    if ctx is not None:
        e_route = tuple(str(e) for e in ego.route) if ego.route else ()
        e_lane = str(ego.lane_id) if ego.lane_id else ""
        if e_lane and e_route:
            e_snap = validate_snapshot(
                str(ego.veh_id),
                lane_id=e_lane,
                lane_pos=ego.lane_pos,
                lane_length=ego.lane_length,
                route=e_route,
                route_index=ego.route_index,
                topology=ctx.topology,
            )
            ego_route_valid = bool(e_snap.is_route_snapshot_valid)
        if ego_route_valid:
            ego_site_info = _find_ego_next_site(ctx, ego)

    slots = ob.get_shield_cyclist_slots(
        snap, agent_id, _prepared_occluders=_prepared_occluders
    )
    for slot_idx, cyc in slots:
        if 0 <= slot_idx < max_cyc:
            out[slot_idx] = build_cyclist_risk_evidence_for_slot(
                ctx,
                ego,
                cyc,
                snap.tls_link_states,
                slot_idx=slot_idx,
                snapshot_time=float(snap.sim_time),
                ego_site_info=ego_site_info,
                ego_route_valid=ego_route_valid,
            )
    return tuple(out)


__all__ = [
    "CyclistRiskEvidence",
    "build_cyclist_risk_evidence",
    "build_cyclist_risk_evidence_for_slot",
    "validate_slot_evidence",
]
