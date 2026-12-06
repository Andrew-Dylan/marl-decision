"""Static SUMO ``.net.xml`` multi-junction motorized right-of-way (RoW) table.

Parses SUMO's native ``<junction><request index="..." response="..." foes="..."/>``
tables once at environment initialization so the low-level motorized controller can:

1. Look ahead across 0.2m–2.2m cycleway micro-junctions (where TraCI's
   ``getJunctionFoes`` stops early) into the main unsignalized priority junction.
2. Map each connection's ``via`` lane using ``intLanes.index(via_lane_id)`` (never
   relying on numeric suffixes like ``_16_0``) and decode SUMO's LSB-0 bitstrings
   (``response[N - 1 - k]`` / ``foes[N - 1 - k]``).
3. Detect short connector edges (``edge_len < max(veh.length, 6.0)``) whose upstream
   node is a conflict junction so vehicles with ``lane_pos < veh.length`` (whose rear
   overhangs the upstream junction box, e.g. ``29278782`` / ``-29278782``) are treated
   as occupying the junction box.

Strictly map-static and vehicle-class-agnostic: callers MUST filter out cyclists
(``other.vclass == cyclist_vclass``) before querying foes so cyclists retain zero
privileged handling in the environment controller.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

from marl_decision.envs.observation import VehicleState


@dataclass(frozen=True)
class StaticJunctionLink:
    """One internal link (one ``intLanes`` entry / ``<request>`` row) of a junction."""

    junction_id: str
    junction_type: str
    link_index: int
    via_lane: str
    all_via_lanes: frozenset[str]
    from_edge: str
    from_lane: int
    to_edge: str
    resp_indices: frozenset[int]
    foe_indices: frozenset[int]
    allows_passenger: bool = True


@dataclass
class StaticJunctionRowTable:
    """Precomputed static junction RoW & short-edge overhang table for a SUMO net."""

    junction_links: dict[str, tuple[StaticJunctionLink, ...]]
    junction_types: dict[str, str]
    via_to_link: dict[str, tuple[str, int]]
    conn_lane_to_link: dict[tuple[str, int, str], tuple[str, int]]
    conn_edge_to_links: dict[tuple[str, str], tuple[tuple[str, int], ...]]
    internal_lane_to_to_edge: dict[str, str]
    all_conn_via_lengths: dict[tuple[str, str], float]
    edge_lengths: dict[str, float]
    lane_lengths: dict[str, float]
    edge_from_node: dict[str, str]
    conflict_junctions: frozenset[str]
    edge_to_node: dict[str, str]
    internal_lane_to_junction: dict[str, str]
    internal_edge_to_junction: dict[str, str]
    motorized_conflict_junctions: frozenset[str]

    def get_link_by_via(self, via_lane_id: str) -> StaticJunctionLink | None:
        """Return the ``StaticJunctionLink`` for a junction ``via`` lane ID, if any."""
        hit = self.via_to_link.get(via_lane_id)
        if hit is None:
            return None
        jid, lidx = hit
        return self.junction_links[jid][lidx]

    def is_motorized_conflict_junction(self, junction_id: str) -> bool:
        """Return True iff ``junction_id`` has at least one passenger-vs-passenger conflict."""
        return junction_id in self.motorized_conflict_junctions

    def junction_id_for_internal(self, lane_or_road_id: str) -> str | None:
        """Resolve an internal lane/edge ID (e.g. ``:322634672_5_0`` or ``:9873830132_8``) to its junction ID."""
        if not lane_or_road_id:
            return None
        jid = self.internal_lane_to_junction.get(lane_or_road_id)
        if jid is not None:
            return jid
        jid = self.internal_edge_to_junction.get(lane_or_road_id)
        if jid is not None:
            return jid
        if lane_or_road_id.startswith(":"):
            raw = lane_or_road_id[1:]
            parts = raw.rsplit("_", 2)
            if len(parts) >= 2:
                cand_edge = raw.rsplit("_", 1)[0]
                if cand_edge in self.junction_types:
                    return cand_edge
                if parts[0] in self.junction_types:
                    return parts[0]
        return None

    def is_in_motorized_junction_box(self, veh: VehicleState) -> str | None:
        """Return motorized conflict junction ID iff ``veh`` is physically inside one, else ``None``.

        Returns ``None`` for vehicles inside pure bicycle-crossing micro-junctions
        (e.g. ``:9873830132_*``, ``:9873830134_*``, ``:401529235_*``, ``:401529236_*``)
        or non-conflict geometry nodes so waiting vehicles outside a main stop line are
        never misclassified as occupying a motorized conflict junction box.
        """
        if not veh.is_in_junction:
            return None
        jid = self.junction_id_for_internal(veh.lane_id) or self.junction_id_for_internal(
            veh.road_id
        )
        if jid is not None and jid in self.motorized_conflict_junctions:
            return jid
        return None

    def is_tail_in_upstream_junction(self, veh: VehicleState) -> bool:
        """Return True iff ``veh`` sits on a short connector edge whose tail overhangs an upstream motorized conflict junction.

        Requires all three guards so normal long-edge starts and stop-line yields downstream
        of bicycle-crossing micro-junctions (e.g. ``-30694533#0`` from ``9873830132``) are
        never flagged:
        1. ``edge_length < max(veh.length, 6.0)`` (e.g. 0.2m median stubs ``29278782`` / ``-29278782``).
        2. ``veh.lane_pos < veh.length`` (rear bumper still physically inside upstream junction).
        3. Upstream node of ``veh.road_id`` is a motorized conflict junction in
           ``self.motorized_conflict_junctions``.
        """
        if veh.is_in_junction or not veh.road_id:
            return False
        edge_len = float(self.edge_lengths.get(veh.road_id, float(veh.lane_length)))
        veh_len = max(0.0, float(veh.length))
        if edge_len >= max(veh_len, 6.0):
            return False
        if float(veh.lane_pos) >= veh_len:
            return False
        up_node = self.edge_from_node.get(veh.road_id, "")
        return up_node in self.motorized_conflict_junctions

    def occupied_motorized_junction(self, veh: VehicleState) -> str | None:
        """Return the motorized conflict junction ID currently occupied or tail-overhung by ``veh``."""
        if veh.is_in_junction:
            return self.is_in_motorized_junction_box(veh)
        if self.is_tail_in_upstream_junction(veh):
            up_node = self.edge_from_node.get(veh.road_id, "")
            if up_node in self.motorized_conflict_junctions:
                return up_node
        return None

    def ego_target_motorized_junctions(
        self,
        veh: VehicleState,
        ego_links: Sequence[tuple[str, int, float, bool]] | None = None,
        *,
        max_dist: float = 35.0,
    ) -> frozenset[str]:
        """Return motorized conflict junction IDs that ``veh`` occupies or approaches within ``max_dist``."""
        targets: set[str] = set()
        if veh.is_in_junction:
            cur_jid = self.is_in_motorized_junction_box(veh)
            if cur_jid is not None:
                targets.add(cur_jid)

        links = (
            ego_links
            if ego_links is not None
            else self.upcoming_links(veh, max_dist=max_dist)
        )
        for jid, _lidx, dist, in_box in links:
            if (in_box or dist <= max_dist) and jid in self.motorized_conflict_junctions:
                targets.add(jid)

        # Fallback when veh.route is empty (e.g. unit tests specifying only road_id)
        if not veh.is_in_junction and not veh.route and veh.road_id:
            to_node = self.edge_to_node.get(veh.road_id, "")
            if to_node in self.motorized_conflict_junctions:
                targets.add(to_node)

        return frozenset(targets)

    def _lookup_edge_pair_link(
        self, from_edge: str, lane_index: int, to_edge: str
    ) -> tuple[str, int] | None:
        exact = self.conn_lane_to_link.get((from_edge, int(lane_index), to_edge))
        if exact is not None:
            return exact
        candidates = self.conn_edge_to_links.get((from_edge, to_edge))
        if not candidates:
            return None
        # Pick the candidate whose from_lane is closest to lane_index
        best = candidates[0]
        best_diff = abs(self.junction_links[best[0]][best[1]].from_lane - int(lane_index))
        for cand in candidates[1:]:
            diff = abs(self.junction_links[cand[0]][cand[1]].from_lane - int(lane_index))
            if diff < best_diff:
                best = cand
                best_diff = diff
        return best

    def upcoming_links(
        self,
        veh: VehicleState,
        *,
        max_dist: float = 45.0,
    ) -> list[tuple[str, int, float, bool]]:
        """Return ``(junction_id, link_index, dist_to_entry, in_box)`` along ``veh.route``.

        Walks past micro-junctions and short connector stubs up to ``max_dist`` meters so
        both ego and approaching motorized foes resolve their exact upcoming conflict link
        at main priority intersections (e.g. ``322634672`` past ``:9873830132``/``:9873830134``).
        """
        results: list[tuple[str, int, float, bool]] = []
        seen_jids: set[str] = set()

        # 1. If vehicle is currently on an internal junction lane, record it as in_box=True
        in_j = veh.is_in_junction
        if in_j and veh.lane_id:
            cur_hit = self.via_to_link.get(veh.lane_id)
            if cur_hit is not None:
                results.append((cur_hit[0], cur_hit[1], 0.0, True))
                seen_jids.add(cur_hit[0])

        route = veh.route
        if not route:
            return results

        n_route = len(route)
        r_idx = veh.route_index
        if r_idx < 0:
            r_idx = 0
        elif r_idx >= n_route:
            r_idx = n_route - 1
        rem_on_lane = veh.lane_length - veh.lane_pos
        if rem_on_lane < 0.0:
            rem_on_lane = 0.0

        edge_lengths = self.edge_lengths
        lane_lengths = self.lane_lengths
        junction_links = self.junction_links
        conn_lane_to_link = self.conn_lane_to_link
        all_conn_via_lengths = self.all_conn_via_lengths

        if in_j:
            next_edge = self.internal_lane_to_to_edge.get(veh.lane_id, "")
            start_i: int | None = None
            if next_edge:
                hi = r_idx + 4
                if hi > n_route:
                    hi = n_route
                for cand_i in range(r_idx, hi):
                    if route[cand_i] == next_edge:
                        start_i = cand_i
                        break
            if start_i is None:
                start_i = r_idx + 1 if r_idx + 1 < n_route else n_route
            if start_i >= n_route:
                return results
            dist = rem_on_lane + edge_lengths.get(route[start_i], 0.0)
            cur_i = start_i
            use_exact_lane = False
        else:
            cur_i = r_idx
            road_id = veh.road_id
            if road_id and route[cur_i] != road_id:
                lo = r_idx - 1 if r_idx > 0 else 0
                hi = r_idx + 3 if r_idx + 3 < n_route else n_route
                for cand_i in range(lo, hi):
                    if route[cand_i] == road_id:
                        cur_i = cand_i
                        break
            dist = rem_on_lane
            use_exact_lane = True

        v_lidx = veh.lane_index
        n_m1 = n_route - 1
        while cur_i < n_m1 and dist <= max_dist:
            e_from = route[cur_i]
            e_to = route[cur_i + 1]
            lane_idx = v_lidx if use_exact_lane else 0
            hit = conn_lane_to_link.get((e_from, lane_idx, e_to))
            if hit is None:
                hit = self._lookup_edge_pair_link(e_from, lane_idx, e_to)
            if hit is not None:
                jid, lidx = hit
                if jid not in seen_jids:
                    results.append((jid, lidx, dist, False))
                    seen_jids.add(jid)
                via_lane = junction_links[jid][lidx].via_lane
                dist += lane_lengths.get(via_lane, 0.0)
            else:
                dist += all_conn_via_lengths.get((e_from, e_to), 0.0)
            dist += edge_lengths.get(e_to, 0.0)
            cur_i += 1
            use_exact_lane = False

        return results


def _decode_sumo_bitstring(bits: str, num_links: int) -> frozenset[int]:
    """Decode SUMO ``<request>`` LSB-0 bitstring (index 0 is the rightmost char)."""
    n = min(len(bits), int(num_links))
    return frozenset(k for k in range(n) if bits[len(bits) - 1 - k] == "1")


def _lane_allows_passenger(lane_el: ET.Element, edge_el: ET.Element) -> bool:
    """Return True iff SUMO lane/edge permissions allow ``passenger`` vehicles."""
    allow_raw = str(lane_el.attrib.get("allow", edge_el.attrib.get("allow", "")))
    disallow_raw = str(lane_el.attrib.get("disallow", edge_el.attrib.get("disallow", "")))
    allow_toks = set(allow_raw.split())
    disallow_toks = set(disallow_raw.split())
    if allow_toks:
        return ("passenger" in allow_toks) or ("all" in allow_toks)
    return ("passenger" not in disallow_toks) and ("all" not in disallow_toks)


def build_static_junction_row_table(net_path: str | Path) -> StaticJunctionRowTable:
    """Parse a SUMO ``.net.xml`` file into a :class:`StaticJunctionRowTable`."""
    tree = ET.parse(str(net_path))
    root = tree.getroot()

    edge_lengths: dict[str, float] = {}
    lane_lengths: dict[str, float] = {}
    lane_allows_passenger: dict[str, bool] = {}
    edge_from_node: dict[str, str] = {}
    edge_to_node: dict[str, str] = {}

    for edge_el in root.findall("edge"):
        eid = str(edge_el.attrib.get("id", ""))
        if not eid:
            continue
        is_internal = eid.startswith(":") or edge_el.attrib.get("function") == "internal"
        first_len: float | None = None
        for lane_el in edge_el.findall("lane"):
            lid = str(lane_el.attrib.get("id", ""))
            try:
                llen = max(0.0, float(lane_el.attrib.get("length", "0.0")))
            except ValueError:
                llen = 0.0
            if lid:
                lane_lengths[lid] = llen
                lane_allows_passenger[lid] = _lane_allows_passenger(lane_el, edge_el)
            if first_len is None:
                first_len = llen
        if not is_internal:
            edge_lengths[eid] = first_len if first_len is not None else 0.0
            from_node = str(edge_el.attrib.get("from", ""))
            if from_node:
                edge_from_node[eid] = from_node
            to_node = str(edge_el.attrib.get("to", ""))
            if to_node:
                edge_to_node[eid] = to_node

    # Collect raw connections so we can map both 1-stage and 2-stage internal via lanes
    raw_conns: list[tuple[str, int, str, str]] = []
    internal_cont_via: dict[str, str] = {}  # internal_edge_id -> continuation via_lane_id
    internal_lane_to_to_edge: dict[str, str] = {}
    all_conn_via_lengths: dict[tuple[str, str], float] = {}

    for conn_el in root.findall("connection"):
        c_from = str(conn_el.attrib.get("from", ""))
        c_to = str(conn_el.attrib.get("to", ""))
        c_via = str(conn_el.attrib.get("via", ""))
        try:
            c_fl = int(conn_el.attrib.get("fromLane", "0"))
        except ValueError:
            c_fl = 0
        if not c_from or not c_to:
            continue
        if c_via and not c_to.startswith(":"):
            internal_lane_to_to_edge[c_via] = c_to
        if c_from.startswith(":"):
            if c_via:
                internal_cont_via[c_from] = c_via
            continue
        raw_conns.append((c_from, c_fl, c_to, c_via))
        if c_via:
            v_len = float(lane_lengths.get(c_via, 0.0))
            via_edge = c_via.rsplit("_", 1)[0]
            cont = internal_cont_via.get(via_edge)
            if cont:
                v_len += float(lane_lengths.get(cont, 0.0))
            all_conn_via_lengths.setdefault((c_from, c_to), v_len)

    # Second pass in case internal continuation connections appeared after primary ones
    for c_from, _c_fl, c_to, c_via in raw_conns:
        if c_via:
            via_edge = c_via.rsplit("_", 1)[0]
            cont = internal_cont_via.get(via_edge)
            if cont:
                v_len = float(lane_lengths.get(c_via, 0.0)) + float(lane_lengths.get(cont, 0.0))
                all_conn_via_lengths[(c_from, c_to)] = v_len
                if cont in internal_lane_to_to_edge:
                    internal_lane_to_to_edge[c_via] = internal_lane_to_to_edge[cont]

    # Map final via_lane -> (from_edge, from_lane, to_edge, all_via_lanes)
    via_meta: dict[str, tuple[str, int, str, set[str]]] = {}
    for c_from, c_fl, c_to, c_via in raw_conns:
        if not c_via:
            continue
        via_edge = c_via.rsplit("_", 1)[0]
        cont = internal_cont_via.get(via_edge)
        final_via = cont if cont else c_via
        via_set = {c_via, final_via}
        prev = via_meta.get(final_via)
        if prev is None:
            via_meta[final_via] = (c_from, c_fl, c_to, via_set)
        else:
            prev[3].update(via_set)

    junction_links: dict[str, tuple[StaticJunctionLink, ...]] = {}
    junction_types: dict[str, str] = {}
    via_to_link: dict[str, tuple[str, int]] = {}
    conn_lane_to_link: dict[tuple[str, int, str], tuple[str, int]] = {}
    conn_edge_to_links_mut: dict[tuple[str, str], list[tuple[str, int]]] = {}
    conflict_junctions: set[str] = set()
    motorized_conflict_junctions: set[str] = set()
    internal_lane_to_junction: dict[str, str] = {}
    internal_edge_to_junction: dict[str, str] = {}

    for j_el in root.findall("junction"):
        jid = str(j_el.attrib.get("id", ""))
        jtype = str(j_el.attrib.get("type", ""))
        if not jid or jid.startswith(":"):
            continue
        int_lanes = [tok for tok in str(j_el.attrib.get("intLanes", "")).split() if tok]
        # Map every internal lane/edge (including micro-junctions and shape nodes) to its junction ID
        for via_lane in int_lanes:
            internal_lane_to_junction[via_lane] = jid
            v_edge = via_lane.rsplit("_", 1)[0]
            if v_edge:
                internal_edge_to_junction[v_edge] = jid
            meta = via_meta.get(via_lane)
            if meta is not None:
                for v_all in meta[3]:
                    internal_lane_to_junction[v_all] = jid
                    v_all_edge = v_all.rsplit("_", 1)[0]
                    if v_all_edge:
                        internal_edge_to_junction[v_all_edge] = jid

        reqs = j_el.findall("request")
        if len(int_lanes) < 2 or len(reqs) != len(int_lanes):
            continue

        num_links = len(int_lanes)
        req_by_idx: dict[int, ET.Element] = {}
        for pos, req_el in enumerate(reqs):
            try:
                r_idx = int(req_el.attrib.get("index", str(pos)))
            except ValueError:
                r_idx = pos
            req_by_idx[r_idx] = req_el

        links_list: list[StaticJunctionLink] = []
        has_conflict = False
        has_motorized_conflict = False
        for via_lane in int_lanes:
            # Rule 1: ALWAYS index by intLanes.index(via_lane), never numeric lane suffix
            link_idx = int_lanes.index(via_lane)
            req_el = req_by_idx.get(link_idx, reqs[link_idx])
            resp_set = _decode_sumo_bitstring(str(req_el.attrib.get("response", "")), num_links)
            foe_set = _decode_sumo_bitstring(str(req_el.attrib.get("foes", "")), num_links)
            if resp_set or foe_set:
                has_conflict = True

            allows_pass = bool(lane_allows_passenger.get(via_lane, True))
            if allows_pass and (resp_set or foe_set):
                if any(
                    lane_allows_passenger.get(int_lanes[k], True)
                    for k in (resp_set | foe_set)
                ):
                    has_motorized_conflict = True

            meta = via_meta.get(via_lane)
            if meta is not None:
                c_from, c_fl, c_to, all_vias = meta
            else:
                c_from, c_fl, c_to, all_vias = "", 0, "", {via_lane}

            link_obj = StaticJunctionLink(
                junction_id=jid,
                junction_type=jtype,
                link_index=link_idx,
                via_lane=via_lane,
                all_via_lanes=frozenset(all_vias),
                from_edge=c_from,
                from_lane=c_fl,
                to_edge=c_to,
                resp_indices=resp_set,
                foe_indices=foe_set,
                allows_passenger=allows_pass,
            )
            links_list.append(link_obj)

        if not has_conflict:
            continue

        junction_links[jid] = tuple(links_list)
        junction_types[jid] = jtype
        conflict_junctions.add(jid)
        if has_motorized_conflict:
            motorized_conflict_junctions.add(jid)

        for link_obj in links_list:
            for v_lane in link_obj.all_via_lanes:
                via_to_link[v_lane] = (jid, link_obj.link_index)
            if link_obj.from_edge and link_obj.to_edge:
                conn_lane_to_link[(link_obj.from_edge, link_obj.from_lane, link_obj.to_edge)] = (
                    jid,
                    link_obj.link_index,
                )
                conn_edge_to_links_mut.setdefault((link_obj.from_edge, link_obj.to_edge), []).append(
                    (jid, link_obj.link_index)
                )

    conn_edge_to_links = {k: tuple(v) for k, v in conn_edge_to_links_mut.items()}

    return StaticJunctionRowTable(
        junction_links=junction_links,
        junction_types=junction_types,
        via_to_link=via_to_link,
        conn_lane_to_link=conn_lane_to_link,
        conn_edge_to_links=conn_edge_to_links,
        internal_lane_to_to_edge=internal_lane_to_to_edge,
        all_conn_via_lengths=all_conn_via_lengths,
        edge_lengths=edge_lengths,
        lane_lengths=lane_lengths,
        edge_from_node=edge_from_node,
        conflict_junctions=frozenset(conflict_junctions),
        edge_to_node=edge_to_node,
        internal_lane_to_junction=internal_lane_to_junction,
        internal_edge_to_junction=internal_edge_to_junction,
        motorized_conflict_junctions=frozenset(motorized_conflict_junctions),
    )
