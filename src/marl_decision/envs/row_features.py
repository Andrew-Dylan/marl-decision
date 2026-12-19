"""Pure, TraCI-free right-of-way (RoW) feature extraction for M1 observations.

Reuses static topology, conflict extraction, along-route distance, and live TLS
helpers from :mod:`marl_decision.envs.conflicts` without duplicating geometry.

Information-boundary rules:
- Ego features may inspect ``ego.route`` and ``ego.route_index`` (the ego AV's
  own planned route).
- Cyclist features and relevance ranking are STRICTLY forbidden from reading
  ``cyc.route``, ``cyc.route_index``, or any future signal timing. Cyclist
  candidate continuations are enumerated solely from static net connections
  starting at the cyclist's current lane (and its internal-lane continuation)
  up to the next conflict junction.

TLS category mapping (:data:`TLS_STATE_CATEGORIES`, mutually exclusive one-hot):
- ``0: "G"`` — priority/protected green (``'G'``)
- ``1: "g"`` — permissive green (``'g'``)
- ``2: "y"`` — yellow (``'y'``, ``'Y'``)
- ``3: "r"`` — red / stop (``'r'``, ``'R'``, plus conservative mapping of
  ``'u'`` red-yellow transition and ``'s'`` green-right-turn-after-stop)
- ``4: "off"`` — signal off / blinking (``'o'``, ``'O'``)
- ``5: "no_light"`` — link is not signal-controlled
- ``6: "query_failed"`` — missing/failed TLS query, out-of-bounds linkIndex,
  or unrecognized signal character
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from marl_decision.envs.conflicts import (
    ConflictRecord,
    ConnectionSpec,
    DirectedConnection,
    JunctionRequestLink,
    LaneSpec,
    NetTopology,
    Point2D,
    evaluate_vehicle_conflict_state,
    extract_conflicts,
    parse_net_topology,
    read_conflict_tls_state,
    validate_snapshot,
)
if TYPE_CHECKING:
    from marl_decision.envs.observation import VehicleState


TLS_STATE_CATEGORIES: tuple[str, ...] = (
    "G",
    "g",
    "y",
    "r",
    "off",
    "no_light",
    "query_failed",
)
EGO_ROW_DIM: int = 15
CYC_ROW_DIM: int = 9

STOPPED_SPEED_THRESHOLD_MPS: float = 0.3

# Bounds for static bicycle candidate-continuation DFS (prevents loops/blow-up).
_MAX_CONTINUATION_HOPS: int = 8
_MAX_CONTINUATION_ADDED_DIST_M: float = 200.0
_MAX_CONTINUATION_PATHS: int = 64

_TLS_INDEX_BY_CATEGORY: dict[str, int] = {
    name: idx for idx, name in enumerate(TLS_STATE_CATEGORIES)
}
_TLS_CHAR_TO_CATEGORY: dict[str, str] = {
    "G": "G",
    "g": "g",
    "y": "y",
    "Y": "y",
    "r": "r",
    "R": "r",
    "u": "r",  # red-yellow transition: treat as stop (conservative)
    "s": "r",  # stop-then-right-turn: treat as stop (conservative)
    "o": "off",
    "O": "off",
}
_MAJOR_STATIC_STATES = frozenset({"M", "O"})
_GREEN_OR_YELLOW = frozenset({"G", "g", "y"})
_EPS = 1e-9


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _clip01(value: float) -> float:
    if not math.isfinite(value):
        return 1.0 if value > 0.0 else 0.0
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def _norm_clip01(value: float, scale: float) -> float:
    if not _is_finite_number(value) or value <= 0.0:
        return 0.0
    if not _is_finite_number(scale) or scale <= 0.0:
        return 1.0
    return _clip01(float(value) / float(scale))


def _tls_category(ch: str | None, *, query_ok: bool) -> str:
    if not query_ok:
        return "query_failed"
    if ch is None:
        return "no_light"
    if not isinstance(ch, str) or len(ch) != 1:
        return "query_failed"
    return _TLS_CHAR_TO_CATEGORY.get(ch, "query_failed")


def encode_tls_char(ch: str | None, *, query_ok: bool) -> np.ndarray:
    """Encode a single SUMO TLS character as a 7-dim float32 one-hot vector.

    Mapping order matches :data:`TLS_STATE_CATEGORIES`.
    - ``query_ok=False`` -> ``"query_failed"`` (index 6).
    - ``query_ok=True`` and ``ch is None`` -> ``"no_light"`` (index 5).
    - ``'o'`` / ``'O'`` -> ``"off"`` (index 4).
    - ``'u'`` (red-yellow) and ``'s'`` (stop-then-go) conservatively map to
      ``"r"`` (index 3).
    - Unrecognized or multi-char strings when ``query_ok=True`` map to
      ``"query_failed"`` (index 6).
    """
    out = np.zeros(len(TLS_STATE_CATEGORIES), dtype=np.float32)
    cat = _tls_category(ch, query_ok=bool(query_ok))
    out[_TLS_INDEX_BY_CATEGORY[cat]] = 1.0
    return out


@dataclass(frozen=True)
class _EgoConflictSite:
    """All static AV-vs-bicycle conflict records sharing one ego junction connection."""

    site_id: str
    junction_id: str
    av_request_index: int
    av_connection: DirectedConnection
    av_link: JunctionRequestLink
    records: tuple[ConflictRecord, ...]
    is_crossing: bool
    is_merging: bool
    bike_links_by_req: Mapping[int, JunctionRequestLink]
    representative_record: ConflictRecord


@dataclass(frozen=True)
class _LaneContinuation:
    """One static net continuation from a bicycle lane up to the next conflict junction."""

    route: tuple[str, ...]
    route_index: int
    hit_junction_id: str | None
    hit_request_index: int | None
    via_lane: str | None
    from_edge: str | None
    to_edge: str | None


@dataclass(frozen=True)
class _CyclistEval:
    """Internal result shared by :func:`cyclist_row_features` and :func:`cyclist_relevance_key`."""

    conflict_relevant: bool
    fraction: float
    min_dist_entry_m: float
    inside_zone: bool
    t_entry_lo_norm: float
    t_exit_hi_norm: float
    interval_valid: bool
    has_priority: bool
    priority_valid: bool
    max_dist_exit_m: float = 0.0


def _is_dedicated_bike_conflict(
    record: ConflictRecord, topology: NetTopology
) -> bool:
    bike_link = topology.get_request_link(
        record.junction_id, record.tls.bike_request_index
    )
    if bike_link is None:
        return False
    if not bike_link.allows_vclass("passenger", topology.lanes):
        return True
    from_lane_id = f"{bike_link.from_edge}_{bike_link.from_lane}"
    from_lane = topology.lanes.get(from_lane_id)
    return from_lane is not None and not from_lane.allows_vclass("passenger")


def _build_outgoing_bike_conns(
    topology: NetTopology,
) -> dict[str, tuple[ConnectionSpec, ...]]:
    by_lane: dict[str, list[ConnectionSpec]] = {}
    for conn in topology.normal_connections:
        # Skip U-turns / turnaround edges so dead-end stubs do not loop back.
        if conn.direction == "t":
            continue
        from_lid = f"{conn.from_edge}_{conn.from_lane}"
        to_lid = f"{conn.to_edge}_{conn.to_lane}"
        from_lane = topology.lanes.get(from_lid)
        to_lane = topology.lanes.get(to_lid)
        if from_lane is None or to_lane is None:
            continue
        if not (from_lane.allows_vclass("bicycle") and to_lane.allows_vclass("bicycle")):
            continue
        by_lane.setdefault(from_lid, []).append(conn)
    return {
        lid: tuple(
            sorted(
                conns,
                key=lambda c: (c.to_edge, c.to_lane, c.via, c.direction),
            )
        )
        for lid, conns in by_lane.items()
    }


def _resolve_normal_conn_request(
    conn: ConnectionSpec, topology: NetTopology
) -> tuple[str | None, int | None]:
    hit = topology.conn_lane_to_request.get(
        (conn.from_edge, conn.from_lane, conn.to_edge)
    )
    if hit is not None:
        return hit
    if conn.via:
        hit = topology.via_to_request.get(conn.via)
        if hit is not None:
            return hit
        jid = topology.via_to_junction.get(conn.via)
        if jid is not None:
            return (jid, None)
    return (None, None)


def _find_internal_exit_lane(
    internal_lane_id: str, topology: NetTopology
) -> tuple[str | None, str | None, str | None]:
    """Return ``(from_edge, to_edge, exit_normal_lane_id)`` for an internal lane."""
    from_e = topology.internal_lane_to_from_edge.get(internal_lane_id)
    to_e = topology.internal_lane_to_to_edge.get(internal_lane_id)
    if not from_e or not to_e:
        return (None, None, None)
    chain = topology.internal_lane_to_chain.get(internal_lane_id, (internal_lane_id,))
    first_via = chain[0]
    for conn in topology.normal_connections:
        if conn.from_edge == from_e and conn.to_edge == to_e and conn.via == first_via:
            exit_lid = f"{to_e}_{conn.to_lane}"
            if exit_lid in topology.lanes:
                return (from_e, to_e, exit_lid)
    # Fallback by request link metadata.
    req = topology.get_request_by_via(internal_lane_id)
    if req is not None and req.to_edge == to_e:
        exit_lid = f"{to_e}_{req.to_lane}"
        if exit_lid in topology.lanes:
            return (from_e, to_e, exit_lid)
    return (from_e, to_e, None)


def _enumerate_lane_continuations(
    start_lane_id: str,
    topology: NetTopology,
    conflict_junction_ids: frozenset[str],
    outgoing_bike_conns: Mapping[str, tuple[ConnectionSpec, ...]],
) -> tuple[_LaneContinuation, ...]:
    """Enumerate static bicycle continuations from ``start_lane_id`` to the next conflict junction."""
    if start_lane_id not in topology.lanes:
        return ()

    results: list[_LaneContinuation] = []

    def _expand_from_normal(
        cur_lane_id: str,
        edges: tuple[str, ...],
        visited_edges: frozenset[str],
        hops: int,
        added_dist_m: float,
        emit_dead_end: bool,
    ) -> None:
        if len(results) >= _MAX_CONTINUATION_PATHS:
            return
        conns = outgoing_bike_conns.get(cur_lane_id, ())
        if not conns:
            if emit_dead_end:
                results.append(
                    _LaneContinuation(
                        route=edges,
                        route_index=0,
                        hit_junction_id=None,
                        hit_request_index=None,
                        via_lane=None,
                        from_edge=None,
                        to_edge=None,
                    )
                )
            return

        for conn in conns:
            if len(results) >= _MAX_CONTINUATION_PATHS:
                return
            jid, req_idx = _resolve_normal_conn_request(conn, topology)
            next_edges = edges + (conn.to_edge,)
            if jid is not None and jid in conflict_junction_ids:
                results.append(
                    _LaneContinuation(
                        route=next_edges,
                        route_index=0,
                        hit_junction_id=jid,
                        hit_request_index=req_idx,
                        via_lane=conn.via or None,
                        from_edge=conn.from_edge,
                        to_edge=conn.to_edge,
                    )
                )
                continue

            if (
                conn.to_edge in visited_edges
                or hops >= _MAX_CONTINUATION_HOPS
                or added_dist_m >= _MAX_CONTINUATION_ADDED_DIST_M
            ):
                results.append(
                    _LaneContinuation(
                        route=next_edges,
                        route_index=0,
                        hit_junction_id=None,
                        hit_request_index=None,
                        via_lane=None,
                        from_edge=None,
                        to_edge=None,
                    )
                )
                continue

            next_lane_id = f"{conn.to_edge}_{conn.to_lane}"
            via_len = (
                topology.resolve_edge_pair_via_length(
                    conn.from_edge, conn.to_edge, from_lane=conn.from_lane
                )
                or 0.0
            )
            to_len = topology.lane_lengths.get(next_lane_id, 0.0)
            _expand_from_normal(
                next_lane_id,
                next_edges,
                visited_edges | {conn.to_edge},
                hops + 1,
                added_dist_m + via_len + to_len,
                emit_dead_end=True,
            )

    if start_lane_id.startswith(":"):
        req = topology.get_request_by_via(start_lane_id)
        from_e, to_e, exit_lid = _find_internal_exit_lane(start_lane_id, topology)
        if not from_e or not to_e:
            return ()
        if req is not None and req.junction_id in conflict_junction_ids:
            return (
                _LaneContinuation(
                    route=(from_e, to_e),
                    route_index=0,
                    hit_junction_id=req.junction_id,
                    hit_request_index=req.request_index,
                    via_lane=req.via_lane,
                    from_edge=from_e,
                    to_edge=to_e,
                ),
            )
        if exit_lid is None:
            return ()
        exit_len = topology.lane_lengths.get(exit_lid, 0.0)
        _expand_from_normal(
            exit_lid,
            (from_e, to_e),
            frozenset({from_e, to_e}),
            hops=1,
            added_dist_m=exit_len,
            emit_dead_end=False,
        )
        return tuple(results)

    start_edge = topology.lanes[start_lane_id].edge_id
    _expand_from_normal(
        start_lane_id,
        (start_edge,),
        frozenset({start_edge}),
        hops=0,
        added_dist_m=0.0,
        emit_dead_end=False,
    )
    return tuple(results)


@dataclass(frozen=True)
class RowContext:
    """Immutable per-network cache for right-of-way feature extraction."""

    topology: NetTopology
    conflicts: tuple[ConflictRecord, ...]
    conflict_junction_ids: frozenset[str]
    sites: tuple[_EgoConflictSite, ...]
    sites_by_edge_pair: Mapping[tuple[str, str], tuple[_EgoConflictSite, ...]]
    sites_by_via_lane: Mapping[str, tuple[_EgoConflictSite, ...]]
    outgoing_bike_conns: Mapping[str, tuple[ConnectionSpec, ...]]
    lane_continuations: Mapping[str, tuple[_LaneContinuation, ...]]

    @classmethod
    def from_net_file(cls, net_path: str | Path) -> RowContext:
        """Build an immutable :class:`RowContext` directly from a SUMO ``.net.xml``."""
        topology = parse_net_topology(net_path)
        return cls.from_topology(topology)

    @classmethod
    def from_topology(cls, topology: NetTopology) -> RowContext:
        """Build an immutable :class:`RowContext` from a parsed :class:`NetTopology`.

        Reuses :func:`marl_decision.envs.conflicts.extract_conflicts` over all
        passenger-allowing and bicycle-allowing junction edge pairs (without
        requiring or hardcoding any scenario route pool). When the network
        contains dedicated bicycle-only conflict links, filters out pure
        mixed-on-mixed junctions so downstream signalized cycleway crossings are
        not masked by upstream shared-road priority junctions; otherwise keeps
        all passenger-vs-bicycle conflicts.
        """
        av_pairs = sorted(
            {
                (lnk.from_edge, lnk.to_edge)
                for links in topology.junction_requests.values()
                for lnk in links
                if lnk.from_edge
                and lnk.to_edge
                and lnk.allows_vclass("passenger", topology.lanes)
            }
        )
        bike_pairs = sorted(
            {
                (lnk.from_edge, lnk.to_edge)
                for links in topology.junction_requests.values()
                for lnk in links
                if lnk.from_edge
                and lnk.to_edge
                and lnk.allows_vclass("bicycle", topology.lanes)
            }
        )
        if av_pairs and bike_pairs:
            extraction = extract_conflicts(
                topology,
                av_pairs,
                bike_pairs,
                av_vclass="passenger",
                bike_vclass="bicycle",
            )
            all_conflicts = extraction.conflicts
        else:
            all_conflicts = ()

        dedicated = tuple(
            rec for rec in all_conflicts if _is_dedicated_bike_conflict(rec, topology)
        )
        conflicts = dedicated if dedicated else all_conflicts
        conflict_junction_ids = frozenset(rec.junction_id for rec in conflicts)

        # Group conflict records by ego directed connection (junction_id, av_request_index).
        grouped: dict[tuple[str, int], list[ConflictRecord]] = {}
        for rec in conflicts:
            grouped.setdefault(
                (rec.junction_id, rec.tls.av_request_index), []
            ).append(rec)

        sites_list: list[_EgoConflictSite] = []
        by_pair_mut: dict[tuple[str, str], list[_EgoConflictSite]] = {}
        by_via_mut: dict[str, list[_EgoConflictSite]] = {}

        for (jid, av_req) in sorted(grouped):
            recs = tuple(
                sorted(grouped[(jid, av_req)], key=lambda r: r.tls.bike_request_index)
            )
            av_link = topology.get_request_link(jid, av_req)
            if av_link is None:
                continue
            bike_links_by_req: dict[int, JunctionRequestLink] = {}
            for rec in recs:
                bl = topology.get_request_link(jid, rec.tls.bike_request_index)
                if bl is not None:
                    bike_links_by_req[rec.tls.bike_request_index] = bl
            rep = recs[0]
            site = _EgoConflictSite(
                site_id=f"{jid}:av_r{av_req}",
                junction_id=jid,
                av_request_index=av_req,
                av_connection=rep.av_connection,
                av_link=av_link,
                records=recs,
                is_crossing=any(r.conflict_kind == "crossing" for r in recs),
                is_merging=any(r.conflict_kind == "merging" for r in recs),
                bike_links_by_req=MappingProxyType(bike_links_by_req),
                representative_record=rep,
            )
            sites_list.append(site)
            pair_key = (site.av_connection.from_edge, site.av_connection.to_edge)
            by_pair_mut.setdefault(pair_key, []).append(site)
            for v_lane in site.av_connection.via_chain:
                by_via_mut.setdefault(v_lane, []).append(site)

        outgoing_bike_conns = _build_outgoing_bike_conns(topology)
        lane_conts_mut: dict[str, tuple[_LaneContinuation, ...]] = {}
        for lid, lspec in topology.lanes.items():
            if lspec.allows_vclass("bicycle"):
                lane_conts_mut[lid] = _enumerate_lane_continuations(
                    lid, topology, conflict_junction_ids, outgoing_bike_conns
                )

        return cls(
            topology=topology,
            conflicts=conflicts,
            conflict_junction_ids=conflict_junction_ids,
            sites=tuple(sites_list),
            sites_by_edge_pair=MappingProxyType(
                {k: tuple(v) for k, v in by_pair_mut.items()}
            ),
            sites_by_via_lane=MappingProxyType(
                {k: tuple(v) for k, v in by_via_mut.items()}
            ),
            outgoing_bike_conns=MappingProxyType(outgoing_bike_conns),
            lane_continuations=MappingProxyType(lane_conts_mut),
        )


def _lookup_tls_char(
    tl_id: str | None,
    tls_link_index: int | None,
    tls_link_states: Mapping[str, str] | None,
) -> tuple[str | None, bool]:
    """Return ``(char_or_none, query_ok)`` for one link without guessing."""
    if tl_id is None or tls_link_index is None:
        return (None, True)  # no_light
    if tls_link_states is None:
        return (None, False)
    raw = tls_link_states.get(tl_id)
    if raw is None or not isinstance(raw, str):
        return (None, False)
    if tls_link_index < 0 or tls_link_index >= len(raw):
        return (None, False)
    return (raw[tls_link_index], True)


def _static_av_yields(
    av_link: JunctionRequestLink, bike_link: JunctionRequestLink
) -> bool:
    """Resolve static right-of-way from junction ``response`` and link ``state``."""
    av_resp = bike_link.request_index in av_link.response_request_indices
    bike_resp = av_link.request_index in bike_link.response_request_indices
    if av_resp and not bike_resp:
        return True
    if bike_resp and not av_resp:
        return False
    av_major = av_link.state in _MAJOR_STATIC_STATES
    bike_major = bike_link.state in _MAJOR_STATIC_STATES
    if bike_major and not av_major:
        return True
    if av_major and not bike_major:
        return False
    return bool(av_resp)


def _pair_ego_must_yield_checked(
    av_link: JunctionRequestLink,
    bike_link: JunctionRequestLink,
    record: ConflictRecord,
    tls_link_states: Mapping[str, str] | None,
) -> tuple[bool, bool]:
    """Return ``(must_yield, valid)`` from foes/response and live TLS chars.

    Returns ``(False, True)`` if the pair is not a foe pair, ``(False, False)``
    if either signal-controlled side resolves to ``"query_failed"``, and
    ``(must_yield, True)`` otherwise.
    """
    is_foe = (
        bike_link.request_index in av_link.foe_request_indices
        or av_link.request_index in bike_link.foe_request_indices
    )
    if not is_foe:
        return (False, True)

    live = read_conflict_tls_state(record, tls_link_states)
    av_has_tl = av_link.tl_id is not None and av_link.tls_link_index is not None
    bike_has_tl = bike_link.tl_id is not None and bike_link.tls_link_index is not None

    av_cat = _tls_category(live.av_char, query_ok=(live.av_char is not None)) if av_has_tl else "no_light"
    bike_cat = _tls_category(live.bike_char, query_ok=(live.bike_char is not None)) if bike_has_tl else "no_light"

    if av_cat == "query_failed" or bike_cat == "query_failed":
        return (False, False)
    if av_cat == "no_light" and bike_cat == "no_light":
        return (_static_av_yields(av_link, bike_link), True)
    if av_cat == "no_light":
        if bike_cat in _GREEN_OR_YELLOW:
            return (True, True)
        if bike_cat == "r":
            return (False, True)
        return (_static_av_yields(av_link, bike_link), True)
    if bike_cat == "no_light":
        if av_cat == "r":
            return (True, True)
        if av_cat == "G":
            return (False, True)
        return (_static_av_yields(av_link, bike_link), True)

    # Both sides signal-controlled with valid live chars.
    if av_cat == "G":
        return (False, True)
    if av_cat == "g":
        if bike_cat in ("G", "y"):
            return (True, True)
        if bike_cat == "g":
            return (_static_av_yields(av_link, bike_link), True)
        return (False, True)
    if av_cat == "y":
        return (bike_cat in ("G", "g"), True)
    if av_cat == "r":
        return (bike_cat in ("G", "g", "y", "off"), True)
    # av_cat == "off"
    if bike_cat in _GREEN_OR_YELLOW:
        return (True, True)
    if bike_cat == "r":
        return (False, True)
    return (_static_av_yields(av_link, bike_link), True)


def _site_ego_must_yield_checked(
    site: _EgoConflictSite,
    tls_link_states: Mapping[str, str] | None,
) -> tuple[bool, bool]:
    """Aggregate ``(ego_must_yield, zone_row_valid)`` via three-valued Kleene OR.

    ``True | Unknown = True``, ``False | Unknown = Unknown``. Returns
    ``(False, False)`` if ``site.records`` is empty or no pair yields while at
    least one pair is invalid/unknown.
    """
    if not site.records:
        return (False, False)
    saw_unknown = False
    for rec in site.records:
        bl = site.bike_links_by_req.get(rec.tls.bike_request_index)
        if bl is None:
            saw_unknown = True
            continue
        must_yield, valid = _pair_ego_must_yield_checked(
            site.av_link, bl, rec, tls_link_states
        )
        if must_yield and valid:
            return (True, True)
        if not valid:
            saw_unknown = True
    if saw_unknown:
        return (False, False)
    return (False, True)


def _ego_internal_pair_index(
    lane_id: str, route: tuple[str, ...], route_index: int, topology: NetTopology
) -> int | None:
    from_e = topology.internal_lane_to_from_edge.get(lane_id, "")
    to_e = topology.internal_lane_to_to_edge.get(lane_id, "")
    if not from_e or not to_e:
        return None
    if route_index + 1 < len(route) and route[route_index] == from_e and route[route_index + 1] == to_e:
        return route_index
    if route_index > 0 and route[route_index - 1] == from_e and route[route_index] == to_e:
        return route_index - 1
    return None


def _ego_next_signal_onehot(
    ctx: RowContext,
    ego: VehicleState,
    tls_link_states: Mapping[str, str] | None,
) -> np.ndarray:
    """Return 7-dim one-hot state of ego's controlling link at the next signal on its route."""
    route = tuple(str(e) for e in ego.route) if ego.route else ()
    r_idx = ego.route_index
    if not route or isinstance(r_idx, bool) or not isinstance(r_idx, int) or r_idx < 0 or r_idx >= len(route):
        return encode_tls_char(None, query_ok=True)

    topo = ctx.topology
    lane_id = str(ego.lane_id) if ego.lane_id else ""
    cur_lane_spec = topo.lanes.get(lane_id)

    if lane_id.startswith(":"):
        req = topo.get_request_by_via(lane_id)
        if req is not None and req.tl_id is not None and req.tls_link_index is not None:
            ch, ok = _lookup_tls_char(req.tl_id, req.tls_link_index, tls_link_states)
            return encode_tls_char(ch, query_ok=ok)
        cur_pair = _ego_internal_pair_index(lane_id, route, r_idx, topo)
        if cur_pair is None:
            return encode_tls_char(None, query_ok=True)
        start_idx = cur_pair + 1
    else:
        start_idx = r_idx

    for idx in range(start_idx, len(route) - 1):
        from_e = route[idx]
        to_e = route[idx + 1]
        req_link: JunctionRequestLink | None = None
        if idx == start_idx and not lane_id.startswith(":") and cur_lane_spec is not None and cur_lane_spec.edge_id == from_e:
            exact = topo.conn_lane_to_request.get((from_e, cur_lane_spec.index, to_e))
            if exact is not None:
                req_link = topo.get_request_link(exact[0], exact[1])
        if req_link is None:
            cands = topo.conn_edge_to_requests.get((from_e, to_e), ())
            for jid, r_i in cands:
                cand_link = topo.get_request_link(jid, r_i)
                if cand_link is not None and cand_link.tl_id is not None and cand_link.tls_link_index is not None:
                    req_link = cand_link
                    break
        if req_link is not None and req_link.tl_id is not None and req_link.tls_link_index is not None:
            ch, ok = _lookup_tls_char(req_link.tl_id, req_link.tls_link_index, tls_link_states)
            return encode_tls_char(ch, query_ok=ok)

    return encode_tls_char(None, query_ok=True)


def _find_ego_next_site(
    ctx: RowContext, ego: VehicleState
) -> tuple[_EgoConflictSite, float, float, bool] | None:
    """Locate ego's first not-yet-passed conflict site on its remaining planned route.

    Returns ``(site, dist_entry_m, dist_exit_m, inside)`` or ``None``.
    Uses connection entry/exit distances from
    :func:`marl_decision.envs.conflicts.evaluate_vehicle_conflict_state`
    (accumulating upstream internal connections and counting only remaining
    length when inside an internal lane).
    """
    route = tuple(str(e) for e in ego.route) if ego.route else ()
    r_idx = ego.route_index
    lane_id = str(ego.lane_id) if ego.lane_id else ""
    if not lane_id or not route:
        return None
    topo = ctx.topology
    snap = validate_snapshot(
        str(ego.veh_id),
        lane_id=lane_id,
        lane_pos=ego.lane_pos,
        lane_length=ego.lane_length,
        route=route,
        route_index=r_idx,
        topology=topo,
    )
    if not snap.is_route_snapshot_valid:
        return None

    # Currently inside a conflict site's internal lane chain.
    if lane_id.startswith(":"):
        via_sites = ctx.sites_by_via_lane.get(lane_id, ())
        if via_sites:
            from_e = topo.internal_lane_to_from_edge.get(lane_id, "")
            to_e = topo.internal_lane_to_to_edge.get(lane_id, "")
            chosen = next(
                (
                    s
                    for s in via_sites
                    if s.av_connection.from_edge == from_e
                    and s.av_connection.to_edge == to_e
                ),
                via_sites[0],
            )
            st = evaluate_vehicle_conflict_state(
                snap, chosen.representative_record, topo, side="av"
            )
            if st.route_progress == "inside" and st.dist_to_connection_exit_m is not None:
                return (chosen, 0.0, float(st.dist_to_connection_exit_m), True)
        cur_pair = _ego_internal_pair_index(lane_id, route, int(r_idx), topo)
        if cur_pair is None:
            return None
        start_idx = cur_pair + 1
    else:
        start_idx = int(r_idx)

    cur_lane_spec = topo.lanes.get(lane_id)
    for idx in range(start_idx, len(route) - 1):
        cands = ctx.sites_by_edge_pair.get((route[idx], route[idx + 1]), ())
        if not cands:
            continue
        chosen = cands[0]
        if (
            idx == start_idx
            and not lane_id.startswith(":")
            and cur_lane_spec is not None
            and len(cands) > 1
        ):
            lane_match = next(
                (s for s in cands if s.av_connection.from_lane == cur_lane_spec.index),
                None,
            )
            if lane_match is not None:
                chosen = lane_match
        st = evaluate_vehicle_conflict_state(
            snap, chosen.representative_record, topo, side="av"
        )
        if (
            st.route_progress in ("approaching", "inside")
            and st.dist_to_connection_entry_m is not None
            and st.dist_to_connection_exit_m is not None
        ):
            return (
                chosen,
                float(st.dist_to_connection_entry_m),
                float(st.dist_to_connection_exit_m),
                st.route_progress == "inside",
            )
    return None


def _lane_tangent_at_pos(lane: LaneSpec, lane_pos: float) -> Point2D | None:
    shape = lane.shape
    if len(shape) < 2:
        return None
    seg_lens = [
        math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(shape, shape[1:])
    ]
    total_shape_len = sum(seg_lens)
    if total_shape_len <= _EPS:
        return None
    if lane.length > _EPS and _is_finite_number(lane_pos):
        target_s = max(0.0, min(total_shape_len, float(lane_pos) * (total_shape_len / lane.length)))
    else:
        target_s = 0.0
    cum = 0.0
    for (a, b), seg_len in zip(zip(shape, shape[1:]), seg_lens):
        if seg_len <= _EPS:
            continue
        if cum + seg_len >= target_s - _EPS:
            return ((b[0] - a[0]) / seg_len, (b[1] - a[1]) / seg_len)
        cum += seg_len
    # Fallback to last non-degenerate segment.
    for (a, b), seg_len in zip(reversed(list(zip(shape, shape[1:]))), reversed(seg_lens)):
        if seg_len > _EPS:
            return ((b[0] - a[0]) / seg_len, (b[1] - a[1]) / seg_len)
    return None


def _is_heading_aligned_with_lane(lane: LaneSpec, veh: VehicleState) -> bool:
    """Return False if vehicle heading or velocity points opposite the lane tangent."""
    tangent = _lane_tangent_at_pos(lane, veh.lane_pos)
    if tangent is None:
        return True
    if not _is_finite_number(veh.angle_deg):
        return False
    rad = math.radians(float(veh.angle_deg))
    # SUMO angle convention: 0 = North (+y), clockwise positive.
    hx = math.sin(rad)
    hy = math.cos(rad)
    if hx * tangent[0] + hy * tangent[1] < -1e-6:
        return False
    if _is_finite_number(veh.vx) and _is_finite_number(veh.vy):
        vx = float(veh.vx)
        vy = float(veh.vy)
        v_norm = math.hypot(vx, vy)
        if v_norm >= STOPPED_SPEED_THRESHOLD_MPS:
            if (vx * tangent[0] + vy * tangent[1]) / v_norm < -1e-6:
                return False
    return True


def _validate_cyclist_lane_state(
    cyc: VehicleState, topology: NetTopology
) -> LaneSpec | None:
    """Validate cyclist lane_id/lane_pos/lane_length without reading route fields."""
    lane_id = str(cyc.lane_id) if cyc.lane_id else ""
    if not lane_id:
        return None
    lane = topology.lanes.get(lane_id)
    if lane is None:
        return None
    if not _is_finite_number(cyc.lane_pos) or float(cyc.lane_pos) < 0.0:
        return None
    if not _is_finite_number(cyc.lane_length) or float(cyc.lane_length) <= 0.0:
        return None
    net_len = lane.length
    tol = max(0.05, 0.02 * net_len)
    if abs(float(cyc.lane_length) - net_len) > tol:
        return None
    if float(cyc.lane_pos) > net_len + 0.05:
        return None
    return lane


def _evaluate_cyclist_row(
    ctx: RowContext,
    ego: VehicleState,
    cyc: VehicleState,
    tls_link_states: Mapping[str, str] | None,
    *,
    horizon_s: float,
) -> _CyclistEval:
    """Evaluate cyclist conflict relevance and bounded timing against ego's next site.

    STRICTLY never accesses ``cyc.route``, ``cyc.route_index``, or future signal timing.
    """
    invalid = _CyclistEval(
        conflict_relevant=False,
        fraction=0.0,
        min_dist_entry_m=0.0,
        inside_zone=False,
        t_entry_lo_norm=0.0,
        t_exit_hi_norm=1.0,
        interval_valid=False,
        has_priority=False,
        priority_valid=False,
    )

    ego_site_info = _find_ego_next_site(ctx, ego)
    if ego_site_info is None:
        return invalid
    ego_site = ego_site_info[0]

    lane = _validate_cyclist_lane_state(cyc, ctx.topology)
    if lane is None:
        return invalid

    conts = ctx.lane_continuations.get(lane.lane_id, ())
    if not conts:
        return invalid

    records_by_bike_key: dict[tuple[str, int], list[ConflictRecord]] = {}
    for rec in ego_site.records:
        records_by_bike_key.setdefault(
            (rec.junction_id, rec.tls.bike_request_index), []
        ).append(rec)

    hits = 0
    any_inside = False
    any_priority = False
    saw_priority_unknown = False
    d_entries: list[float] = []
    d_exits: list[float] = []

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
            topology=ctx.topology,
        )
        if not cand_snap.is_route_snapshot_valid:
            continue
        cand_hit = False
        for rec in matched_recs:
            st = evaluate_vehicle_conflict_state(
                cand_snap, rec, ctx.topology, side="bike"
            )
            if st.route_progress not in ("approaching", "inside"):
                continue
            if st.dist_to_connection_entry_m is None or st.dist_to_connection_exit_m is None:
                continue
            cand_hit = True
            if st.route_progress == "inside":
                any_inside = True
                d_entries.append(0.0)
            else:
                d_entries.append(float(st.dist_to_connection_entry_m))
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
                elif not valid:
                    saw_priority_unknown = True
        if cand_hit:
            hits += 1

    if hits == 0 or not d_entries or not d_exits:
        return invalid

    if any_priority:
        has_priority = True
        priority_valid = True
    elif saw_priority_unknown:
        has_priority = False
        priority_valid = False
    else:
        has_priority = False
        priority_valid = True

    fraction = hits / len(conts)
    min_d_entry = 0.0 if any_inside else min(d_entries)
    max_d_exit = max(d_exits)

    speed_ok = (
        _is_finite_number(cyc.speed)
        and float(cyc.speed) >= STOPPED_SPEED_THRESHOLD_MPS
    )
    heading_ok = _is_heading_aligned_with_lane(lane, cyc)

    if speed_ok and heading_ok:
        speed = float(cyc.speed)
        cyc_len = max(0.0, float(cyc.length)) if _is_finite_number(cyc.length) else 0.0
        t_entry_lo_s = min_d_entry / speed
        t_exit_hi_s = (max_d_exit + cyc_len) / speed
        t_entry_lo = _norm_clip01(t_entry_lo_s, horizon_s)
        t_exit_hi = max(t_entry_lo, _norm_clip01(t_exit_hi_s, horizon_s))
        interval_valid = True
    else:
        t_entry_lo = 0.0
        t_exit_hi = 1.0
        interval_valid = False

    return _CyclistEval(
        conflict_relevant=True,
        fraction=float(fraction),
        min_dist_entry_m=float(min_d_entry),
        inside_zone=any_inside,
        t_entry_lo_norm=float(t_entry_lo),
        t_exit_hi_norm=float(t_exit_hi),
        interval_valid=interval_valid,
        has_priority=has_priority,
        priority_valid=priority_valid,
        max_dist_exit_m=max_d_exit + cyc_len if interval_valid else 0.0,
    )


def ego_row_features(
    ctx: RowContext,
    ego: VehicleState,
    tls_link_states: Mapping[str, str] | None,
    *,
    range_m: float,
) -> np.ndarray:
    """Compute the 15-dim ego right-of-way feature vector.

    Layout (``EGO_ROW_DIM = 15``, ``float32``):
    - ``[0:7]``: one-hot state of ego's controlling link at the next signal on
      its planned route (:data:`TLS_STATE_CATEGORIES`).
    - ``[7]``: ``next_zone_valid``.
    - ``[8]``: ``zone_is_crossing``.
    - ``[9]``: ``zone_is_merge``.
    - ``[10]``: ``ego_must_yield`` (0 when invalid or query failed).
    - ``[11]``: along-route distance to zone entry / ``range_m`` clipped ``[0, 1]``
      (0 when inside or invalid).
    - ``[12]``: along-route distance to zone exit / ``range_m`` clipped ``[0, 1]``
      (0 when invalid).
    - ``[13]``: ``ego_inside_zone``.
    - ``[14]``: ``zone_row_valid`` (Kleene three-valued validity of
      ``ego_must_yield`` at the downstream conflict zone; 0 when
      ``next_zone_valid == 0`` or when no pair yields and at least one pair is
      unknown / ``query_failed``).
    """
    out = np.zeros(EGO_ROW_DIM, dtype=np.float32)
    out[0:7] = _ego_next_signal_onehot(ctx, ego, tls_link_states)

    site_info = _find_ego_next_site(ctx, ego)
    if site_info is None:
        return out
    site, dist_entry_m, dist_exit_m, inside = site_info
    must_yield, zone_row_valid = _site_ego_must_yield_checked(site, tls_link_states)
    out[7] = 1.0
    out[8] = 1.0 if site.is_crossing else 0.0
    out[9] = 1.0 if site.is_merging else 0.0
    out[10] = 1.0 if must_yield else 0.0
    out[11] = 0.0 if inside else _norm_clip01(dist_entry_m, range_m)
    out[12] = _norm_clip01(dist_exit_m, range_m)
    out[13] = 1.0 if inside else 0.0
    out[14] = 1.0 if zone_row_valid else 0.0
    return out


def cyclist_row_features(
    ctx: RowContext,
    ego: VehicleState,
    cyc: VehicleState,
    tls_link_states: Mapping[str, str] | None,
    *,
    range_m: float,
    horizon_s: float,
) -> np.ndarray:
    """Compute the 9-dim cyclist right-of-way feature vector.

    Layout (``CYC_ROW_DIM = 9``, ``float32``):
    - ``[0]``: ``conflict_relevant`` (some static continuation from current lane
      passes a zone shared with ego's next zone, not yet passed).
    - ``[1]``: fraction of static candidate continuations hitting that zone.
    - ``[2]``: min along-lane distance to zone entry / ``range_m`` clipped ``[0, 1]``.
    - ``[3]``: ``cyclist_inside_zone``.
    - ``[4]``: lower bound of time-to-entry / ``horizon_s`` clipped ``[0, 1]``.
    - ``[5]``: upper bound of time-to-exit / ``horizon_s`` clipped ``[0, 1]``.
    - ``[6]``: ``interval_valid`` (0 when speed < 0.3 m/s, reversing/opposite
      heading, lane unknown, or irrelevant; then ``[4]=0`` and ``[5]=1``).
    - ``[7]``: ``cyclist_has_priority`` over ego at that zone.
    - ``[8]``: ``priority_valid`` (Kleene three-valued validity of
      ``cyclist_has_priority``; 0 when ``conflict_relevant == 0`` or when no
      matched candidate yields priority and at least one is unknown /
      ``query_failed``).
    """
    ev = _evaluate_cyclist_row(ctx, ego, cyc, tls_link_states, horizon_s=horizon_s)
    out = np.zeros(CYC_ROW_DIM, dtype=np.float32)
    out[0] = 1.0 if ev.conflict_relevant else 0.0
    out[1] = float(ev.fraction) if ev.conflict_relevant else 0.0
    out[2] = _norm_clip01(ev.min_dist_entry_m, range_m) if ev.conflict_relevant else 0.0
    out[3] = 1.0 if ev.inside_zone else 0.0
    out[4] = float(ev.t_entry_lo_norm)
    out[5] = float(ev.t_exit_hi_norm)
    out[6] = 1.0 if ev.interval_valid else 0.0
    out[7] = 1.0 if ev.has_priority else 0.0
    out[8] = 1.0 if ev.priority_valid else 0.0
    return out


def cyclist_relevance_key(
    ctx: RowContext,
    ego: VehicleState,
    cyc: VehicleState,
    tls_link_states: Mapping[str, str] | None,
    *,
    euclid_dist: float,
    horizon_s: float,
) -> tuple[int, float, int, float, str]:
    """Return a sort key where smaller tuples are more relevant to ``ego``.

    - Tier ``0``: ``conflict_relevant`` and not yet passed, ordered by
      ``(t_entry_lo_norm, 0 if inside else 1, euclid_dist, veh_id)``.
    - Tier ``1``: everyone else, ordered by ``(euclid_dist, veh_id)`` (identical
      to legacy nearest ordering when no cyclist is conflict-relevant).
    """
    ev = _evaluate_cyclist_row(ctx, ego, cyc, tls_link_states, horizon_s=horizon_s)
    dist = float(euclid_dist) if _is_finite_number(euclid_dist) else float("inf")
    vid = str(cyc.veh_id)
    if ev.conflict_relevant:
        return (0, float(ev.t_entry_lo_norm), 0 if ev.inside_zone else 1, dist, vid)
    return (1, 0.0, 0, dist, vid)


__all__ = [
    "CYC_ROW_DIM",
    "EGO_ROW_DIM",
    "STOPPED_SPEED_THRESHOLD_MPS",
    "TLS_STATE_CATEGORIES",
    "RowContext",
    "cyclist_relevance_key",
    "cyclist_row_features",
    "ego_row_features",
    "encode_tls_char",
]
