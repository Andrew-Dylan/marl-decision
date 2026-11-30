"""Seeded, anti-spillback SUMO route generator for UTBM AV-cyclist scenarios.

Inspects a loaded ``sumolib`` network (works cleanly on both ``utbm_2int.net.xml``
and ``utbm_trimmed.net.xml`` / other Belfort crops), discovers valid fringe-to-fringe
passenger and bicycle OD routes with verified lane-level connectivity, automatically
detects single-lane inter-intersection bottleneck connectors (e.g. the 57.8m
``711422949#2`` / ``-711422949#2`` link between SW Techn'Hom and NW Thierry-Mieg),
and generates staggered, balanced episode ``.rou.xml`` files that prevent spillback
gridlock even under dense ``utbm_hard`` traffic (36 vehicles).
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass, field
import heapq
import math
from pathlib import Path
import random
from typing import Any
import xml.etree.ElementTree as ET

import sumolib

from marl_decision.utils.config import load_config


# Cyclist behavioral vType specs (all share vClass="bicycle" for unified observation)
CYCLIST_VTYPE_SPECS: dict[str, dict[str, str]] = {
    "bike": {
        "vClass": "bicycle",
        "color": "255,165,0",
        "accel": "1.2",
        "decel": "3.0",
        "emergencyDecel": "4.5",
        "sigma": "0.3",
        "tau": "1.2",
        "minGap": "1.5",
        "maxSpeed": "6.0",
        "speedFactor": "1.0",
        "speedDev": "0.05",
    },
    "bike_conservative": {
        "vClass": "bicycle",
        "color": "50,200,100",
        "accel": "0.9",
        "decel": "3.5",
        "emergencyDecel": "5.0",
        "sigma": "0.2",
        "tau": "1.6",
        "minGap": "2.0",
        "maxSpeed": "4.8",
        "speedFactor": "0.80",
        "speedDev": "0.05",
        "jmDriveAfterYellowTime": "0.0",
        "jmIgnoreFoeProb": "0.0",
    },
    "bike_aggressive": {
        "vClass": "bicycle",
        "color": "255,60,60",
        "accel": "1.6",
        "decel": "2.2",
        "emergencyDecel": "4.0",
        "sigma": "0.5",
        "tau": "0.9",
        "minGap": "1.0",
        "maxSpeed": "7.5",
        "speedFactor": "1.25",
        "speedDev": "0.08",
    },
}

PASSENGER_VTYPE_SPECS: dict[str, dict[str, str]] = {
    "av_car": {
        "vClass": "passenger",
        "carFollowModel": "IDM",
        "color": "0,120,255",
        "accel": "2.5",
        "decel": "4.5",
        "emergencyDecel": "6.0",
        "sigma": "0.0",
        "tau": "1.5",
        "minGap": "2.5",
        "maxSpeed": "13.89",
        "speedFactor": "1.0",
    },
    "car": {
        "vClass": "passenger",
        "carFollowModel": "IDM",
        "color": "180,180,180",
        "accel": "2.2",
        "decel": "4.5",
        "emergencyDecel": "6.0",
        "sigma": "0.5",
        "tau": "1.2",
        "minGap": "2.5",
        "maxSpeed": "13.89",
        "speedFactor": "normc(0.95,0.1,0.75,1.15)",
    },
}


@dataclass
class RouteGeneratorConfig:
    """Configuration controlling episode traffic composition and anti-spillback pacing."""

    num_avs: int = 4
    num_cyclists: int = 2
    num_hdvs: int = 6
    depart_window_s: float = 28.0
    cyclist_behavior: str = "normal"  # conservative | normal | aggressive | mixed
    min_lane_headway_s: float = 2.5
    min_connector_headway_s: float = 5.0
    connector_route_ratio: float = 0.30
    max_vehicles_per_connector_per_30s: int = 4
    cyclist_depart_window_ratio: float = 0.70
    max_approach_runway_m: float = 110.0
    max_exit_runway_m: float = 90.0
    cyclist_approach_runway_m: float = 65.0
    cyclist_exit_runway_m: float = 60.0
    min_fringe_edge_length_m: float = 15.0
    min_od_separation_m: float = 50.0
    av_prefix: str = "av"
    cyclist_prefix: str = "bike"
    hdv_prefix: str = "hdv"

    # Cyclist route semantics (MDP v2 benchmark policy).
    # ``sidepath_aware`` forbids long mixed-carriageway riding on roads that have a
    # parallel bike-only sidepath, while allowing short (<5 m) junction crossings and
    # genuinely shared residential streets without a parallel cycleway.
    cyclist_route_policy: str = "sidepath_aware"  # sidepath_aware | dedicated_only | balanced_legacy
    max_mixed_crossing_len_m: float = 5.0
    parallel_sidepath_max_dist_m: float = 40.0
    parallel_sidepath_max_angle_deg: float = 35.0
    mixed_carriageway_penalty: float = 100.0
    forbid_unsafe_narrow_cycleway_crossings: bool = True


@dataclass(frozen=True)
class CandidateRoute:
    """Validated, connected OD route discovered on a SUMO network."""

    vclass: str
    entry_edge: str
    exit_edge: str
    edges: tuple[str, ...]
    length_m: float
    entry_lanes: int
    clusters_visited: tuple[int, ...]
    connector_edges_used: tuple[str, ...]
    uses_dedicated_cycleway: bool
    is_arterial_through: bool
    mixed_lane_m: float = 0.0
    longitudinal_mixed_m: float = 0.0
    crossing_mixed_m: float = 0.0
    parallel_sidepath_mixed_m: float = 0.0

    @property
    def mixed_lane_ratio(self) -> float:
        return self.mixed_lane_m / self.length_m if self.length_m > 0.0 else 0.0


@dataclass
class EpisodeRoutePlan:
    """Structured metadata returned by ``RouteGenerator.write_episode_routes``."""

    route_file: Path
    seed: int
    vehicles: list[tuple[str, str, float, list[str]]] = field(default_factory=list)
    zone_center_xy: tuple[float, float] = (0.0, 0.0)
    connector_edge_ids: list[str] = field(default_factory=list)
    cyclist_route_stats: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def av_ids(self) -> list[str]:
        return [vid for vid, role, _, _ in self.vehicles if role == "av"]

    @property
    def cyclist_ids(self) -> list[str]:
        return [vid for vid, role, _, _ in self.vehicles if role == "cyclist"]

    @property
    def hdv_ids(self) -> list[str]:
        return [vid for vid, role, _, _ in self.vehicles if role == "hdv"]

    @property
    def depart_times(self) -> dict[str, float]:
        return {vid: dep for vid, _, dep, _ in self.vehicles}

    @property
    def route_edges_by_id(self) -> dict[str, list[str]]:
        return {vid: list(edges) for vid, _, _, edges in self.vehicles}


def _euclid(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _base_edge_id(edge_id: str) -> str:
    return edge_id[1:] if edge_id.startswith("-") else edge_id


def _has_vclass_connection(e_from: Any, e_to: Any, vclass: str) -> bool:
    for conn in e_from.getConnections(e_to):
        if conn.getFromLane().allows(vclass) and conn.getToLane().allows(vclass):
            return True
    return False


class RouteGenerator:
    """Generates staggered, anti-spillback SUMO episode route files for AV-cyclist MARL.

    Works dynamically on ``maps/utbm/utbm_2int.net.xml`` as well as larger networks
    such as ``maps/utbm/utbm_trimmed.net.xml`` without hardcoding edge IDs.
    """

    def __init__(
        self,
        net_or_path: str | Path | sumolib.net.Net,
        config: RouteGeneratorConfig | dict[str, Any] | None = None,
    ) -> None:
        if isinstance(net_or_path, (str, Path)):
            self._net_path: Path | None = Path(net_or_path).resolve()
            self._net: sumolib.net.Net = sumolib.net.readNet(str(self._net_path))
        else:
            self._net_path = None
            self._net = net_or_path

        self.config: RouteGeneratorConfig = self._parse_config(config)

        # Analyze topology once per loaded network
        self._node_to_cluster, self._cluster_centers, self._zone_center_xy = (
            self._detect_intersection_clusters()
        )
        self._connector_edge_ids: list[str] = self._detect_connector_edges()
        self._connector_edge_set: set[str] = set(self._connector_edge_ids)
        self._micro_median_pairs: list[tuple[str, str]] = self._detect_micro_median_pairs()
        self._unsignalized_micro_mixed_stubs: set[str] = (
            self._detect_unsignalized_micro_mixed_stubs()
        )

        # Cyclist sidepath semantics: map-agnostic edge-level classifications.
        self._bike_only_edges: list[Any] = [
            e for e in self._net.getEdges() if e.allows("bicycle") and not e.allows("passenger")
        ]
        self._parallel_sidepath_mixed_edges: set[str] = (
            self._detect_parallel_sidepath_mixed_edges()
        )
        self._unsafe_narrow_cycleway_connections: set[tuple[str, str]] = (
            self._detect_unsafe_narrow_cycleway_connections()
        )

        self._passenger_routes: list[CandidateRoute] = self._discover_routes("passenger")
        legacy_bike_routes: list[CandidateRoute] = self._discover_routes("bicycle")
        self._legacy_bicycle_routes: list[CandidateRoute] = self._filter_bicycle_routes(
            legacy_bike_routes
        )
        sidepath_bike_routes: list[CandidateRoute] = (
            self._discover_sidepath_bicycle_routes()
        )
        self._sidepath_bicycle_routes: list[CandidateRoute] = self._filter_bicycle_routes(
            sidepath_bike_routes
        )

        if not self._sidepath_bicycle_routes:
            self._sidepath_bicycle_routes = list(self._legacy_bicycle_routes)
        if not self._legacy_bicycle_routes:
            self._legacy_bicycle_routes = list(self._sidepath_bicycle_routes)

        policy = str(self.config.cyclist_route_policy).strip().lower()
        if policy not in ("sidepath_aware", "dedicated_only", "balanced_legacy"):
            raise ValueError(
                f"Unsupported cyclist_route_policy '{self.config.cyclist_route_policy}'. "
                "Expected 'sidepath_aware', 'dedicated_only', or 'balanced_legacy'."
            )
        if policy == "balanced_legacy":
            self._bicycle_routes: list[CandidateRoute] = list(self._legacy_bicycle_routes)
        elif policy == "dedicated_only":
            self._bicycle_routes = [
                r
                for r in self._sidepath_bicycle_routes
                if r.longitudinal_mixed_m <= 1.0e-9
            ]
            if not self._bicycle_routes:
                raise ValueError(
                    "cyclist_route_policy='dedicated_only' yielded 0 pure dedicated-cycleway routes."
                )
        else:
            self._bicycle_routes = [
                r
                for r in self._sidepath_bicycle_routes
                if r.parallel_sidepath_mixed_m <= 1.0e-9
            ]
            if not self._bicycle_routes or not any(
                r.uses_dedicated_cycleway for r in self._bicycle_routes
            ):
                raise ValueError(
                    "cyclist_route_policy='sidepath_aware' yielded 0 dedicated-cycleway routes."
                )

        if not self._passenger_routes:
            raise ValueError("No valid connected passenger routes found in network.")
        if not self._bicycle_routes:
            raise ValueError("No valid connected bicycle routes found in network.")

    @classmethod
    def from_env_config(
        cls,
        env_config: dict[str, Any],
        repo_root: str | Path | None = None,
        net: sumolib.net.Net | None = None,
    ) -> RouteGenerator:
        """Instantiate from a loaded env YAML config dictionary."""
        if net is not None:
            net_or_path: str | Path | sumolib.net.Net = net
        else:
            net_file = Path(env_config["sim"]["net_file"])
            if not net_file.is_absolute():
                base = (
                    Path(repo_root).resolve()
                    if repo_root is not None
                    else Path(__file__).resolve().parents[3]
                )
                net_file = (base / net_file).resolve()
            net_or_path = net_file

        return cls(net_or_path, config=env_config)

    @staticmethod
    def _parse_config(
        config: RouteGeneratorConfig | dict[str, Any] | None,
    ) -> RouteGeneratorConfig:
        if config is None:
            return RouteGeneratorConfig()
        if isinstance(config, RouteGeneratorConfig):
            return config
        scenario = config.get("scenario", config)
        return RouteGeneratorConfig(
            num_avs=int(scenario.get("num_avs", 4)),
            num_cyclists=int(scenario.get("num_cyclists", 2)),
            num_hdvs=int(scenario.get("num_hdvs", 6)),
            depart_window_s=float(scenario.get("depart_window_s", 28.0)),
            cyclist_behavior=str(scenario.get("cyclist_behavior", "normal")),
            min_lane_headway_s=float(scenario.get("min_lane_headway_s", 2.5)),
            min_connector_headway_s=float(scenario.get("min_connector_headway_s", 5.0)),
            connector_route_ratio=float(scenario.get("connector_route_ratio", 0.30)),
            max_vehicles_per_connector_per_30s=int(
                scenario.get("max_vehicles_per_connector_per_30s", 4)
            ),
            cyclist_route_policy=str(
                scenario.get("cyclist_route_policy", "sidepath_aware")
            ),
            max_mixed_crossing_len_m=float(
                scenario.get("max_mixed_crossing_len_m", 5.0)
            ),
            parallel_sidepath_max_dist_m=float(
                scenario.get("parallel_sidepath_max_dist_m", 40.0)
            ),
            parallel_sidepath_max_angle_deg=float(
                scenario.get("parallel_sidepath_max_angle_deg", 35.0)
            ),
            mixed_carriageway_penalty=float(
                scenario.get("mixed_carriageway_penalty", 100.0)
            ),
            forbid_unsafe_narrow_cycleway_crossings=bool(
                scenario.get("forbid_unsafe_narrow_cycleway_crossings", True)
            ),
        )

    @property
    def net(self) -> sumolib.net.Net:
        return self._net

    @property
    def zone_center_xy(self) -> tuple[float, float]:
        """Mean (x, y) coordinate of active intersection controllers/junctions."""
        return self._zone_center_xy

    @property
    def connector_edge_ids(self) -> list[str]:
        """Single-lane inter-intersection connector edges monitored for spillback."""
        return list(self._connector_edge_ids)

    @property
    def passenger_routes(self) -> list[CandidateRoute]:
        return list(self._passenger_routes)

    @property
    def bicycle_routes(self) -> list[CandidateRoute]:
        return list(self._bicycle_routes)

    @property
    def legacy_bicycle_routes(self) -> list[CandidateRoute]:
        """Pre-policy 50:50 route pool, kept for ``balanced_legacy`` ablations."""
        return list(self._legacy_bicycle_routes)

    @property
    def sidepath_bicycle_routes(self) -> list[CandidateRoute]:
        """Sidepath-aware route pool, independent of the active policy."""
        return list(self._sidepath_bicycle_routes)

    # ------------------------------------------------------------------
    # Network topology inspection
    # ------------------------------------------------------------------
    def _detect_intersection_clusters(
        self, cluster_radius_m: float = 45.0
    ) -> tuple[dict[str, int], dict[int, tuple[float, float]], tuple[float, float]]:
        """Group nearby TLS (or multi-way junction) nodes into logical intersections."""
        key_nodes = [n for n in self._net.getNodes() if n.getTLSID()]
        if not key_nodes:
            # Fallback for unsignalized networks: nodes with >= 3 distinct road directions
            for n in self._net.getNodes():
                neighbors = {
                    e.getFromNode().getID()
                    for e in n.getIncoming()
                    if e.allows("passenger")
                } | {
                    e.getToNode().getID()
                    for e in n.getOutgoing()
                    if e.allows("passenger")
                }
                if len(neighbors) >= 3:
                    key_nodes.append(n)

        if not key_nodes:
            bbox = self._net.getBoundary()
            center = ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)
            return {}, {}, center

        # Compute overall zone center as mean of all key intersection nodes
        zx = sum(n.getCoord()[0] for n in key_nodes) / len(key_nodes)
        zy = sum(n.getCoord()[1] for n in key_nodes) / len(key_nodes)

        # Single-linkage clustering within cluster_radius_m
        unvisited = set(range(len(key_nodes)))
        coords = [n.getCoord() for n in key_nodes]
        node_to_cluster: dict[str, int] = {}
        cluster_centers: dict[int, tuple[float, float]] = {}
        cid = 0

        while unvisited:
            start = min(unvisited)
            queue: deque[int] = deque([start])
            unvisited.remove(start)
            members: list[int] = []
            while queue:
                cur = queue.popleft()
                members.append(cur)
                for other in list(unvisited):
                    if _euclid(coords[cur], coords[other]) <= cluster_radius_m:
                        unvisited.remove(other)
                        queue.append(other)

            cx = sum(coords[i][0] for i in members) / len(members)
            cy = sum(coords[i][1] for i in members) / len(members)
            cluster_centers[cid] = (cx, cy)
            for i in members:
                node_to_cluster[key_nodes[i].getID()] = cid
            cid += 1

        # Also tag non-TLS nodes located strictly inside an intersection cluster radius
        # (e.g., center junction node surrounded by 4 pedestrian TLS nodes)
        for n in self._net.getNodes():
            nid = n.getID()
            if nid in node_to_cluster:
                continue
            pt = n.getCoord()
            best_cid: int | None = None
            best_dist = 25.0
            for c_idx, c_xy in cluster_centers.items():
                d = _euclid(pt, c_xy)
                if d < best_dist:
                    best_dist = d
                    best_cid = c_idx
            if best_cid is not None:
                node_to_cluster[nid] = best_cid

        return node_to_cluster, cluster_centers, (round(zx, 2), round(zy, 2))

    def _get_fringe_edges(self, vclass: str) -> tuple[list[Any], list[Any]]:
        """Find external entrance (source) and exit (sink) edges for ``vclass``."""
        vc_edges = [e for e in self._net.getEdges() if e.allows(vclass)]
        vc_set = {e.getID() for e in vc_edges}
        min_len = self.config.min_fringe_edge_length_m

        entries: list[Any] = []
        exits: list[Any] = []
        for e in vc_edges:
            if e.getLength() < min_len:
                continue
            in_es = [
                ie
                for ie in e.getIncoming()
                if ie.getID() in vc_set
                and ie.getFromNode() != e.getToNode()
                and _has_vclass_connection(ie, e, vclass)
            ]
            out_es = [
                oe
                for oe in e.getOutgoing()
                if oe.getID() in vc_set
                and oe.getToNode() != e.getFromNode()
                and _has_vclass_connection(e, oe, vclass)
            ]
            if not in_es:
                entries.append(e)
            if not out_es:
                exits.append(e)

        entries.sort(key=lambda x: x.getID())
        exits.sort(key=lambda x: x.getID())
        return entries, exits

    def _detect_connector_edges(self) -> list[str]:
        """Detect single-lane passenger links connecting two distinct intersection clusters."""
        p_edges = [e for e in self._net.getEdges() if e.allows("passenger")]
        p_set = {e.getID() for e in p_edges}

        fringe_nodes: set[str] = set()
        for e in p_edges:
            in_es = [
                ie
                for ie in e.getIncoming()
                if ie.getID() in p_set and ie.getFromNode() != e.getToNode()
            ]
            out_es = [
                oe
                for oe in e.getOutgoing()
                if oe.getID() in p_set and oe.getToNode() != e.getFromNode()
            ]
            if not in_es:
                fringe_nodes.add(e.getFromNode().getID())
            if not out_es:
                fringe_nodes.add(e.getToNode().getID())

        def nearest_cluster(start_node: Any, direction: str) -> int | None:
            """BFS over short (<25m) passenger transition segments to find adjacent cluster."""
            visited: set[str] = {start_node.getID()}
            queue: deque[tuple[Any, float]] = deque([(start_node, 0.0)])
            while queue:
                node, dist = queue.popleft()
                nid = node.getID()
                if nid in self._node_to_cluster:
                    return self._node_to_cluster[nid]
                if nid in fringe_nodes or dist > 35.0:
                    continue
                next_edges = node.getOutgoing() if direction == "fwd" else node.getIncoming()
                for ne in next_edges:
                    if ne.getID() not in p_set or ne.getLength() > 25.0:
                        continue
                    nxt = ne.getToNode() if direction == "fwd" else ne.getFromNode()
                    if nxt.getID() not in visited:
                        visited.add(nxt.getID())
                        queue.append((nxt, dist + ne.getLength()))
            return None

        connectors: list[str] = []
        for e in p_edges:
            p_lanes = sum(1 for l in e.getLanes() if l.allows("passenger"))
            if p_lanes != 1 or not (20.0 <= e.getLength() <= 95.0):
                continue
            if (
                e.getFromNode().getID() in fringe_nodes
                or e.getToNode().getID() in fringe_nodes
            ):
                continue
            c_from = nearest_cluster(e.getFromNode(), "bwd")
            c_to = nearest_cluster(e.getToNode(), "fwd")
            if c_from is not None and c_to is not None and c_from != c_to:
                connectors.append(e.getID())

        connectors.sort()
        return connectors

    def _detect_micro_median_pairs(self) -> list[tuple[str, str]]:
        """Detect ultra-short (<5m) opposing passenger edge pairs inside divided junctions.

        On OSM-imported divided arterials (e.g. ``29278782`` / ``-29278782``, 0.2m across
        Blvd Anatole France), simultaneous opposing left/through vehicles can enter both
        0.2m stubs at once and deadlock permanently when ``time-to-teleport = -1``.
        """
        p_edges = {e.getID(): e for e in self._net.getEdges() if e.allows("passenger")}
        pairs: list[tuple[str, str]] = []
        seen_bases: set[str] = set()
        for eid, edge in sorted(p_edges.items()):
            base = _base_edge_id(eid)
            if base in seen_bases or edge.getLength() >= 5.0:
                continue
            opp_id = eid[1:] if eid.startswith("-") else f"-{eid}"
            opp = p_edges.get(opp_id)
            if opp is None or opp.getLength() >= 5.0:
                continue
            # Check both endpoints are multi-way passenger junctions (>=3 distinct neighbor nodes)
            n_from = edge.getFromNode()
            n_to = edge.getToNode()
            deg_from = len(
                {e.getFromNode().getID() for e in n_from.getIncoming() if e.allows("passenger")}
                | {e.getToNode().getID() for e in n_from.getOutgoing() if e.allows("passenger")}
            )
            deg_to = len(
                {e.getFromNode().getID() for e in n_to.getIncoming() if e.allows("passenger")}
                | {e.getToNode().getID() for e in n_to.getOutgoing() if e.allows("passenger")}
            )
            if deg_from >= 3 and deg_to >= 3:
                seen_bases.add(base)
                pairs.append(tuple(sorted((eid, opp_id))))  # type: ignore[arg-type]
        return pairs

    def _detect_unsignalized_micro_mixed_stubs(self) -> set[str]:
        """Detect sub-1m mixed motor/bicycle stubs between unsignalized nodes.

        At unsignalized OSM bike-crossing/priority node pairs (e.g. junction ``322634672``
        to nodes ``9873830132`` / ``9873830134`` connected by 0.20 m stubs ``-572710286#3``
        and ``-30694533#0``), a bicycle stopping inside the sub-1m stub to turn onto a
        bike-only path forms a three-vehicle cycle deadlock under ``time-to-teleport = -1``
        and ``contPos="0"``. Leaving signalized crossings untouched preserves full two-way
        arterial motor traffic.
        """
        stubs: set[str] = set()
        for edge in self._net.getEdges():
            if edge.getLength() >= 1.0:
                continue
            if not (edge.allows("passenger") and edge.allows("bicycle")):
                continue
            n_from = edge.getFromNode()
            n_to = edge.getToNode()
            if (not n_from.getTLSID()) and (not n_to.getTLSID()):
                stubs.add(edge.getID())
        return stubs

    def _uses_unsignalized_micro_bike_stub_turn(self, route: CandidateRoute) -> bool:
        """Return True if ``route`` enters/exits an unsignalized <1m mixed stub to/from a bike-only edge."""
        if not self._unsignalized_micro_mixed_stubs:
            return False
        for e1_id, e2_id in zip(route.edges, route.edges[1:]):
            e1 = self._net.getEdge(e1_id)
            e2 = self._net.getEdge(e2_id)
            if (e1_id in self._unsignalized_micro_mixed_stubs and not e2.allows("passenger")) or (
                e2_id in self._unsignalized_micro_mixed_stubs and not e1.allows("passenger")
            ):
                return True
        return False

    # ------------------------------------------------------------------
    # Cyclist sidepath semantics (map-agnostic; no hardcoded cluster IDs)
    # ------------------------------------------------------------------
    @staticmethod
    def _edge_midpoint_and_direction(edge: Any) -> tuple[tuple[float, float], tuple[float, float]]:
        shape = list(edge.getShape())
        if len(shape) < 2:
            shape = [edge.getFromNode().getCoord(), edge.getToNode().getCoord()]
        mid = shape[len(shape) // 2]
        a, b = shape[0], shape[-1]
        dx = float(b[0]) - float(a[0])
        dy = float(b[1]) - float(a[1])
        norm = math.hypot(dx, dy)
        if norm <= 1e-9:
            return (float(mid[0]), float(mid[1])), (1.0, 0.0)
        return (float(mid[0]), float(mid[1])), (dx / norm, dy / norm)

    @staticmethod
    def _direction_angle_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
        dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))
        angle = math.degrees(math.acos(dot))
        return min(angle, 180.0 - angle)

    def _detect_parallel_sidepath_mixed_edges(self) -> set[str]:
        """Flag mixed edges that have a roughly parallel bike-only sidepath nearby.

        This is the map-agnostic replacement for the old "highway.primary == main road"
        heuristic: it works on ``utbm_2int`` and ``utbm_trimmed`` without hardcoding
        cluster IDs or edge names.
        """
        bike_geometry = [
            (edge.getID(), *self._edge_midpoint_and_direction(edge))
            for edge in self._bike_only_edges
        ]
        flagged: set[str] = set()
        max_dist = float(self.config.parallel_sidepath_max_dist_m)
        max_angle = float(self.config.parallel_sidepath_max_angle_deg)
        for edge in self._net.getEdges():
            if not (edge.allows("bicycle") and edge.allows("passenger")):
                continue
            if edge.getLength() < float(self.config.max_mixed_crossing_len_m):
                continue
            mid, direction = self._edge_midpoint_and_direction(edge)
            for _other_id, b_mid, b_direction in bike_geometry:
                dist = math.hypot(mid[0] - b_mid[0], mid[1] - b_mid[1])
                if dist > max_dist:
                    continue
                if self._direction_angle_deg(direction, b_direction) <= max_angle:
                    flagged.add(edge.getID())
                    break
        return flagged

    def _detect_unsafe_narrow_cycleway_connections(self) -> set[tuple[str, str]]:
        """Narrow one-way cycleway links crossing an unsignalized priority junction.

        These are not fixed by a route-level speed penalty: SUMO internal waiting
        points at such junctions can create collision reports when a bicycle crosses
        the side road. Route search simply avoids these edge pairs for sidepath-aware
        and dedicated-only pools.
        """
        unsafe: set[tuple[str, str]] = set()
        for node in self._net.getNodes():
            if node.getTLSID():
                continue
            incoming_bike = [
                e
                for e in node.getIncoming()
                if e.allows("bicycle") and not e.allows("passenger")
            ]
            outgoing_bike = [
                e
                for e in node.getOutgoing()
                if e.allows("bicycle") and not e.allows("passenger")
            ]
            if not incoming_bike or not outgoing_bike:
                continue
            node_edges = list(node.getIncoming()) + list(node.getOutgoing())
            if not any(e.allows("passenger") for e in node_edges):
                continue
            for from_edge in incoming_bike:
                widths_from = [
                    lane.getWidth() for lane in from_edge.getLanes() if lane.allows("bicycle")
                ]
                if not widths_from or min(widths_from) > 1.2:
                    continue
                for to_edge in outgoing_bike:
                    widths_to = [
                        lane.getWidth() for lane in to_edge.getLanes() if lane.allows("bicycle")
                    ]
                    if not widths_to or min(widths_to) > 1.2:
                        continue
                    if _has_vclass_connection(from_edge, to_edge, "bicycle"):
                        unsafe.add((from_edge.getID(), to_edge.getID()))

            # Also forbid unsignalized left-turn transitions from a mixed passenger road
            # cutting across opposing motor traffic directly into a narrow (<=1.2m) bike-only
            # cycleway stub (e.g., -30694533#1 -> -1076769602#0 at node 9873830132).
            for conn in node.getConnections():
                if str(conn.getDirection()).lower() != "l":
                    continue
                fe, te = conn.getFrom(), conn.getTo()
                if fe is None or te is None:
                    continue
                if not (
                    fe.allows("passenger")
                    and fe.allows("bicycle")
                    and (not te.allows("passenger"))
                    and te.allows("bicycle")
                ):
                    continue
                b_widths = [
                    lane.getWidth() for lane in te.getLanes() if lane.allows("bicycle")
                ]
                if b_widths and min(b_widths) <= 1.2:
                    unsafe.add((fe.getID(), te.getID()))
        return unsafe

    def _filter_bicycle_routes(
        self, routes: list[CandidateRoute]
    ) -> list[CandidateRoute]:
        filtered = [
            route
            for route in routes
            if not self._uses_unsignalized_micro_bike_stub_turn(route)
        ]
        return filtered if filtered else list(routes)

    def _route_stats(self, edge_ids: tuple[str, ...]) -> tuple[float, float, float, float]:
        total = 0.0
        mixed = 0.0
        longitudinal = 0.0
        crossing = 0.0
        parallel = 0.0
        max_crossing = float(self.config.max_mixed_crossing_len_m)
        for eid in edge_ids:
            edge = self._net.getEdge(eid)
            length = float(edge.getLength())
            total += length
            if not edge.allows("passenger"):
                continue
            mixed += length
            if length < max_crossing:
                crossing += length
            else:
                longitudinal += length
                if eid in self._parallel_sidepath_mixed_edges:
                    parallel += length
        return total, mixed, longitudinal, crossing, parallel

    def _build_candidate_route(
        self,
        entry_edge: Any,
        exit_edge: Any,
        path: list[Any],
        vclass: str,
    ) -> CandidateRoute:
        eids = tuple(edge.getID() for edge in path)
        clusters: list[int] = []
        for edge in path:
            for node in (edge.getFromNode(), edge.getToNode()):
                cid = self._node_to_cluster.get(node.getID())
                if cid is not None and (not clusters or clusters[-1] != cid):
                    if cid not in clusters:
                        clusters.append(cid)
        connectors_used = tuple(eid for eid in eids if eid in self._connector_edge_set)
        uses_cycleway = any(
            edge.allows("bicycle") and not edge.allows("passenger") for edge in path
        )
        en_lanes = sum(1 for lane in entry_edge.getLanes() if lane.allows(vclass))
        ex_lanes = sum(1 for lane in exit_edge.getLanes() if lane.allows(vclass))
        is_arterial_through = (
            vclass == "passenger"
            and en_lanes >= 2
            and ex_lanes >= 2
            and not connectors_used
        )
        total, mixed, longitudinal, crossing, parallel = self._route_stats(eids)
        return CandidateRoute(
            vclass=vclass,
            entry_edge=entry_edge.getID(),
            exit_edge=exit_edge.getID(),
            edges=eids,
            length_m=total,
            entry_lanes=en_lanes,
            clusters_visited=tuple(clusters),
            connector_edges_used=connectors_used,
            uses_dedicated_cycleway=uses_cycleway,
            is_arterial_through=is_arterial_through,
            mixed_lane_m=mixed,
            longitudinal_mixed_m=longitudinal,
            crossing_mixed_m=crossing,
            parallel_sidepath_mixed_m=parallel,
        )

    def _bicycle_edge_cost(self, edge: Any, *, dedicated_only: bool) -> float:
        length = float(edge.getLength())
        if not edge.allows("passenger"):
            return length
        advanced = {
            "highway.primary",
            "highway.secondary",
            "highway.tertiary",
            "highway.trunk",
        }
        if edge.getType() in advanced:
            return max(length, 10.0) * float(self.config.mixed_carriageway_penalty)
        if length < float(self.config.max_mixed_crossing_len_m):
            return length
        if dedicated_only or edge.getID() in self._parallel_sidepath_mixed_edges:
            return length * float(self.config.mixed_carriageway_penalty)
        return length

    def _discover_sidepath_bicycle_routes(self) -> list[CandidateRoute]:
        """Discover bicycle routes with an explicit sidepath/carriageway penalty.

        Unlike ``sumolib.net.getShortestPath`` (which minimizes geometric length and
        therefore prefers a 57.8m mixed connector over a 64.3m parallel cycleway),
        this search penalizes long mixed edges on main roads / roads with a parallel
        bike-only sidepath, while still allowing short crossing stubs and genuinely
        shared residential streets.
        """
        policy = str(self.config.cyclist_route_policy).strip().lower()
        dedicated_only = policy == "dedicated_only"
        entries, exits = self._get_fringe_edges("bicycle")
        allowed_edges = [e for e in self._net.getEdges() if e.allows("bicycle")]
        unsafe = (
            self._unsafe_narrow_cycleway_connections
            if self.config.forbid_unsafe_narrow_cycleway_crossings
            else set()
        )
        adjacency: dict[str, list[Any]] = {}
        for edge in allowed_edges:
            adjacency[edge.getID()] = [
                nxt
                for nxt in edge.getToNode().getOutgoing()
                if nxt.allows("bicycle")
                and _has_vclass_connection(edge, nxt, "bicycle")
                and (edge.getID(), nxt.getID()) not in unsafe
            ]

        routes: list[CandidateRoute] = []
        max_crossing = float(self.config.max_mixed_crossing_len_m)
        for entry in entries:
            dist: dict[str, float] = {entry.getID(): 0.0}
            prev: dict[str, str] = {}
            queue: list[tuple[float, str]] = [(0.0, entry.getID())]
            while queue:
                current_cost, current = heapq.heappop(queue)
                if current_cost > dist.get(current, 1.0e18) + 1.0e-12:
                    continue
                for nxt in adjacency.get(current, []):
                    next_cost = current_cost + self._bicycle_edge_cost(
                        nxt, dedicated_only=dedicated_only
                    )
                    if next_cost + 1.0e-12 < dist.get(nxt.getID(), 1.0e18):
                        dist[nxt.getID()] = next_cost
                        prev[nxt.getID()] = current
                        heapq.heappush(queue, (next_cost, nxt.getID()))

            for exit_edge in exits:
                if entry == exit_edge or entry.getFromNode() == exit_edge.getToNode():
                    continue
                if _base_edge_id(entry.getID()) == _base_edge_id(exit_edge.getID()):
                    continue
                if _euclid(
                    entry.getFromNode().getCoord(), exit_edge.getToNode().getCoord()
                ) < float(self.config.min_od_separation_m):
                    continue
                if exit_edge.getID() not in dist:
                    continue
                path_edges: list[Any] = []
                current_id: str | None = exit_edge.getID()
                while current_id is not None:
                    path_edges.append(self._net.getEdge(current_id))
                    current_id = prev.get(current_id)
                path_edges.reverse()
                if len(path_edges) < 3:
                    continue
                base_ids = [_base_edge_id(edge.getID()) for edge in path_edges]
                if len(set(base_ids)) != len(base_ids):
                    continue
                if not all(
                    _has_vclass_connection(a, b, "bicycle")
                    for a, b in zip(path_edges, path_edges[1:])
                ):
                    continue
                # Post-filter: never keep a long carriageway edge on a main road or
                # beside a parallel sidepath, even if it was the least-bad path.
                forbidden = False
                advanced = {
                    "highway.primary",
                    "highway.secondary",
                    "highway.tertiary",
                    "highway.trunk",
                }
                for edge in path_edges:
                    if not edge.allows("passenger"):
                        continue
                    # Forbid mixed main-road/arterial/tertiary edges of ANY length
                    # (including <5m split stubs inside 4-lane signalized intersections).
                    if edge.getType() in advanced:
                        forbidden = True
                        break
                    if edge.getLength() < max_crossing:
                        continue
                    if (
                        dedicated_only
                        or edge.getID() in self._parallel_sidepath_mixed_edges
                    ):
                        forbidden = True
                        break
                if forbidden:
                    continue
                candidate = self._build_candidate_route(
                    entry, exit_edge, path_edges, vclass="bicycle"
                )
                if candidate.clusters_visited:
                    routes.append(candidate)
        return routes

    def _discover_routes(self, vclass: str) -> list[CandidateRoute]:
        """Discover all valid, connected, non-U-turn fringe-to-fringe routes for ``vclass``."""
        entries, exits = self._get_fringe_edges(vclass)
        routes: list[CandidateRoute] = []

        for en in entries:
            en_start = en.getFromNode().getCoord()
            en_lanes = sum(1 for l in en.getLanes() if l.allows(vclass))
            for ex in exits:
                if en == ex or en.getFromNode() == ex.getToNode():
                    continue
                if _base_edge_id(en.getID()) == _base_edge_id(ex.getID()):
                    continue
                ex_end = ex.getToNode().getCoord()
                if _euclid(en_start, ex_end) < self.config.min_od_separation_m:
                    continue

                path, _ = self._net.getShortestPath(en, ex, vClass=vclass)
                if path is None or len(path) < 3:
                    continue

                # Verify strict lane-level connectivity & absence of U-turns / duplicate base edges
                valid = True
                seen_edges: set[str] = set()
                seen_bases: set[str] = set()
                for idx, edge in enumerate(path):
                    eid = edge.getID()
                    base = _base_edge_id(eid)
                    if not edge.allows(vclass) or eid in seen_edges or base in seen_bases:
                        valid = False
                        break
                    seen_edges.add(eid)
                    seen_bases.add(base)
                    if idx + 1 < len(path) and not _has_vclass_connection(
                        edge, path[idx + 1], vclass
                    ):
                        valid = False
                        break
                if not valid:
                    continue

                # Determine intersection clusters visited along this route
                clusters: list[int] = []
                for edge in path:
                    for node in (edge.getFromNode(), edge.getToNode()):
                        cid = self._node_to_cluster.get(node.getID())
                        if cid is not None and (not clusters or clusters[-1] != cid):
                            if cid not in clusters:
                                clusters.append(cid)
                if not clusters:
                    continue

                candidate = self._build_candidate_route(en, ex, path, vclass)
                if candidate.clusters_visited:
                    routes.append(candidate)

        return routes

    # ------------------------------------------------------------------
    # Balanced anti-spillback route selection & staggered scheduling
    # ------------------------------------------------------------------
    def _sample_blocked_median_edges(self, rng: random.Random) -> set[str]:
        """Pick one blocked direction per ultra-short (<5m) micro-median pair for this episode."""
        blocked: set[str] = set()
        for e_a, e_b in self._micro_median_pairs:
            blocked.add(e_b if rng.random() < 0.5 else e_a)
        return blocked

    def _select_passenger_routes(
        self,
        count: int,
        depart_window_s: float,
        rng: random.Random,
        blocked_median_edges: set[str] | None = None,
    ) -> list[CandidateRoute]:
        """Select ``count`` balanced passenger routes preventing connector/median spillback."""
        if count <= 0:
            return []

        blocked = blocked_median_edges or set()
        eligible = [
            r
            for r in self._passenger_routes
            if not any(eid in blocked for eid in r.edges)
        ]
        if not eligible:
            eligible = list(self._passenger_routes)

        non_conn = [r for r in eligible if not r.connector_edges_used]
        conn = [r for r in eligible if r.connector_edges_used]

        if not conn or not non_conn:
            return self._balanced_draw_by_entry(eligible, count, rng)

        # Group connector routes by primary bottleneck connector edge (e.g., NB vs SB)
        conn_by_edge: dict[str, list[CandidateRoute]] = defaultdict(list)
        for r in conn:
            conn_by_edge[r.connector_edges_used[0]].append(r)

        # Hard anti-spillback cap per connector direction proportional to depart_window_s
        window_scale = max(depart_window_s, 12.0) / 30.0
        cap_per_conn = max(
            1, int(round(self.config.max_vehicles_per_connector_per_30s * window_scale))
        )
        max_conn_total = cap_per_conn * len(conn_by_edge)
        target_conn = min(
            int(round(count * self.config.connector_route_ratio)),
            max_conn_total,
        )
        target_non_conn = count - target_conn

        selected: list[CandidateRoute] = []

        # 1. Draw cross-connector routes evenly across connector directions (NB vs SB)
        conn_keys = sorted(conn_by_edge.keys())
        rng.shuffle(conn_keys)
        conn_usage: dict[str, int] = defaultdict(int)
        entry_usage: dict[str, int] = defaultdict(int)

        for i in range(target_conn):
            # Pick least-used connector direction
            c_key = min(conn_keys, key=lambda k: (conn_usage[k], rng.random()))
            pool = conn_by_edge[c_key]
            # Prefer least-used entry edge among routes using this connector
            chosen = self._pick_balanced_route(pool, entry_usage, rng)
            selected.append(chosen)
            conn_usage[c_key] += 1
            entry_usage[chosen.entry_edge] += 1

        # 2. Draw non-connector routes balanced across intersection clusters & entry capacity
        by_cluster: dict[int, list[CandidateRoute]] = defaultdict(list)
        for r in non_conn:
            by_cluster[r.clusters_visited[0]].append(r)

        # Weight each cluster by total available entry lanes so high-capacity arterials
        # (2-lane Blvd Anatole France) naturally carry proportionally more traffic
        cluster_weights: dict[int, float] = {}
        for cid, cl_routes in by_cluster.items():
            unique_entries = {r.entry_edge: r.entry_lanes for r in cl_routes}
            cluster_weights[cid] = float(sum(unique_entries.values()))

        cluster_counts: dict[int, int] = defaultdict(int)
        for _ in range(target_non_conn):
            # Pick cluster with smallest normalized load (assigned / lane_capacity)
            cid = min(
                by_cluster.keys(),
                key=lambda c: (
                    cluster_counts[c] / max(cluster_weights[c], 1.0),
                    rng.random(),
                ),
            )
            pool = by_cluster[cid]
            # Slightly prefer arterial straight-through on multi-lane clusters for clean flow
            chosen = self._pick_balanced_route(pool, entry_usage, rng, favor_arterial=True)
            selected.append(chosen)
            cluster_counts[cid] += 1
            entry_usage[chosen.entry_edge] += 1

        return selected

    def _select_cyclist_routes(
        self,
        count: int,
        rng: random.Random,
        blocked_median_edges: set[str] | None = None,
    ) -> list[CandidateRoute]:
        """Select diverse cyclist routes mixing dedicated cycleways and shared streets."""
        if count <= 0:
            return []

        blocked = blocked_median_edges or set()
        # Avoid putting slow cyclists inside single-lane passenger bottleneck connectors
        # or opposing micro-median stubs when flanking cycleways / clean routes exist!
        safe_bike_routes = [
            r
            for r in self._bicycle_routes
            if not r.connector_edges_used and not any(eid in blocked for eid in r.edges)
        ]
        pool = safe_bike_routes if safe_bike_routes else list(self._bicycle_routes)
        policy = str(self.config.cyclist_route_policy).strip().lower()

        if policy == "dedicated_only":
            cycleway_routes = [r for r in pool if r.longitudinal_mixed_m <= 1.0e-9]
            if not cycleway_routes:
                raise ValueError(
                    "cyclist_route_policy='dedicated_only' found 0 pure dedicated-cycleway routes "
                    "(refusing silent fallback to mixed carriageways)."
                )
            mixed_routes: list[CandidateRoute] = []
        elif policy == "sidepath_aware":
            # Use the clean sidepath-aware pool (dedicated cycleway corridors plus genuinely
            # shared residential streets with no parallel sidepath), drawn proportionally by
            # entry load — no forced 50:50 mixed-route alternation and no silent fallback.
            clean_pool = [
                r for r in pool if r.parallel_sidepath_mixed_m <= 1.0e-9
            ]
            if not clean_pool or not any(r.uses_dedicated_cycleway for r in clean_pool):
                raise ValueError(
                    "cyclist_route_policy='sidepath_aware' found 0 dedicated-cycleway routes "
                    "(refusing silent fallback to mixed carriageways)."
                )
            return self._balanced_draw_by_entry(clean_pool, count, rng)
        else:  # balanced_legacy (ablation / backward-compatible stress test)
            cycleway_routes = [r for r in pool if r.uses_dedicated_cycleway]
            mixed_routes = [r for r in pool if not r.uses_dedicated_cycleway]

        entry_usage: dict[str, int] = defaultdict(int)
        selected: list[CandidateRoute] = []

        for idx in range(count):
            # Alternate between dedicated cycleway routes and genuinely shared streets.
            if cycleway_routes and mixed_routes:
                subpool = cycleway_routes if (idx % 2 == 0) else mixed_routes
            elif cycleway_routes:
                subpool = cycleway_routes
            elif mixed_routes:
                subpool = mixed_routes
            else:
                subpool = pool
            chosen = self._pick_balanced_route(subpool, entry_usage, rng)
            selected.append(chosen)
            entry_usage[chosen.entry_edge] += 1

        return selected

    @staticmethod
    def _pick_balanced_route(
        pool: list[CandidateRoute],
        entry_usage: dict[str, int],
        rng: random.Random,
        favor_arterial: bool = False,
    ) -> CandidateRoute:
        """Pick a route preferring under-utilized entry edges (normalized by lane count)."""
        scored: list[tuple[float, CandidateRoute]] = []
        for r in pool:
            load = entry_usage[r.entry_edge] / max(r.entry_lanes, 1)
            bonus = -0.25 if (favor_arterial and r.is_arterial_through) else 0.0
            scored.append((load + bonus + rng.uniform(0.0, 0.35), r))
        scored.sort(key=lambda x: x[0])
        # Sample randomly among the top few lowest-load candidates for seed diversity
        top_k = min(3, len(scored))
        return scored[rng.randrange(top_k)][1]

    def _balanced_draw_by_entry(
        self, pool: list[CandidateRoute], count: int, rng: random.Random
    ) -> list[CandidateRoute]:
        entry_usage: dict[str, int] = defaultdict(int)
        selected: list[CandidateRoute] = []
        for _ in range(count):
            chosen = self._pick_balanced_route(pool, entry_usage, rng)
            selected.append(chosen)
            entry_usage[chosen.entry_edge] += 1
        return selected

    def _choose_cyclist_vtype(self, behavior: str, index: int, rng: random.Random) -> str:
        b = behavior.lower().strip()
        if b == "conservative":
            return "bike_conservative"
        if b == "aggressive":
            return "bike_aggressive"
        if b == "mixed":
            profiles = ("bike_conservative", "bike", "bike_aggressive")
            # Stratified so small cyclist counts still exhibit behavioral diversity
            return profiles[(index + rng.randrange(len(profiles))) % len(profiles)]
        return "bike"

    def _schedule_staggered_departures(
        self,
        specs: list[tuple[str, str, str, CandidateRoute]],
        depart_window_s: float,
        rng: random.Random,
    ) -> list[tuple[str, str, str, float, CandidateRoute]]:
        """Assign staggered depart times enforcing per-lane & per-connector headways."""
        # Group by role to stratify departure times across the window
        by_role: dict[str, list[tuple[str, str, str, CandidateRoute]]] = defaultdict(list)
        for item in specs:
            by_role[item[1]].append(item)

        initial: list[tuple[float, str, str, str, CandidateRoute]] = []
        for role, items in by_role.items():
            n = len(items)
            window = (
                min(depart_window_s * self.config.cyclist_depart_window_ratio, depart_window_s)
                if role == "cyclist"
                else depart_window_s
            )
            # Keep deterministic vehicle ID order while shuffling which routes go early/late
            order = list(range(n))
            if role != "av":
                rng.shuffle(order)
            for slot_idx, item_idx in enumerate(order):
                vid, r_role, vtype, route = items[item_idx]
                if n == 1:
                    base_t = 0.0 if role == "av" else rng.uniform(0.0, max(window * 0.3, 0.5))
                else:
                    step = window / max(n - 1, 1)
                    if role == "av" and slot_idx == 0:
                        # Always launch av_0 at t=0.0 so episodes start with an active agent
                        base_t = 0.0
                    else:
                        jitter = rng.uniform(-0.25 * step, 0.25 * step)
                        base_t = max(0.0, min(window, slot_idx * step + jitter))
                initial.append((base_t, vid, r_role, vtype, route))

        # Sort by initial proposed departure time, then enforce per-lane & connector spacing
        initial.sort(key=lambda x: (x[0], x[1]))

        # Track last departure time per (entry_edge, lane_slot) and per connector edge
        lane_next_free: dict[tuple[str, int], float] = defaultdict(lambda: 0.0)
        conn_next_free: dict[str, float] = defaultdict(lambda: 0.0)

        scheduled: list[tuple[str, str, str, float, CandidateRoute]] = []
        for prop_t, vid, role, vtype, route in initial:
            num_slots = max(1, route.entry_lanes)
            # Pick the entrance lane slot on this entry edge that becomes free earliest
            best_slot = min(
                range(num_slots), key=lambda s: lane_next_free[(route.entry_edge, s)]
            )
            t = max(prop_t, lane_next_free[(route.entry_edge, best_slot)])

            # Also enforce minimum temporal spacing on bottleneck connectors
            if role != "cyclist" and route.connector_edges_used:
                for c_eid in route.connector_edges_used:
                    t = max(t, conn_next_free[c_eid])

            t = round(t, 1)
            headway = (
                2.0 if role == "cyclist" else self.config.min_lane_headway_s
            )
            lane_next_free[(route.entry_edge, best_slot)] = t + headway
            if role != "cyclist" and route.connector_edges_used:
                for c_eid in route.connector_edges_used:
                    conn_next_free[c_eid] = t + self.config.min_connector_headway_s

            scheduled.append((vid, role, vtype, t, route))

        # Final SUMO order: strictly ascending by depart time, tie-broken by vehicle ID
        scheduled.sort(key=lambda x: (x[3], x[0]))
        return scheduled

    # ------------------------------------------------------------------
    # Public plan generation & XML export
    # ------------------------------------------------------------------
    def _build_scheduled_vehicles(
        self,
        seed: int,
        *,
        num_avs: int | None = None,
        num_cyclists: int | None = None,
        num_hdvs: int | None = None,
        depart_window_s: float | None = None,
        cyclist_behavior: str | None = None,
    ) -> list[tuple[str, str, str, float, CandidateRoute]]:
        rng = random.Random(int(seed))
        n_av = self.config.num_avs if num_avs is None else int(num_avs)
        n_cyc = self.config.num_cyclists if num_cyclists is None else int(num_cyclists)
        n_hdv = self.config.num_hdvs if num_hdvs is None else int(num_hdvs)
        window = (
            self.config.depart_window_s
            if depart_window_s is None
            else float(depart_window_s)
        )
        behavior = (
            self.config.cyclist_behavior
            if cyclist_behavior is None
            else str(cyclist_behavior)
        )

        # Select balanced pool of passenger routes and split cleanly between AVs and HDVs
        blocked_median = self._sample_blocked_median_edges(rng)
        car_routes = self._select_passenger_routes(
            n_av + n_hdv, window, rng, blocked_median_edges=blocked_median
        )
        rng.shuffle(car_routes)
        av_routes = car_routes[:n_av]
        hdv_routes = car_routes[n_av : n_av + n_hdv]
        bike_routes = self._select_cyclist_routes(
            n_cyc, rng, blocked_median_edges=blocked_median
        )

        specs: list[tuple[str, str, str, CandidateRoute]] = []
        for i, route in enumerate(av_routes):
            specs.append((f"{self.config.av_prefix}_{i}", "av", "av_car", route))
        for i, route in enumerate(hdv_routes):
            specs.append((f"{self.config.hdv_prefix}_{i}", "hdv", "car", route))
        for i, route in enumerate(bike_routes):
            vtype = self._choose_cyclist_vtype(behavior, i, rng)
            specs.append((f"{self.config.cyclist_prefix}_{i}", "cyclist", vtype, route))

        return self._schedule_staggered_departures(specs, window, rng)

    def _compute_depart_arrival_pos(
        self, role: str, route: CandidateRoute
    ) -> tuple[str | None, str | None]:
        """Trim overly long approach/exit arms so vehicles reach intersections promptly."""
        first_len = self._net.getEdge(route.edges[0]).getLength()
        last_len = self._net.getEdge(route.edges[-1]).getLength()

        if role == "cyclist":
            max_app = self.config.cyclist_approach_runway_m
            max_ext = self.config.cyclist_exit_runway_m
        else:
            max_app = self.config.max_approach_runway_m
            max_ext = self.config.max_exit_runway_m

        depart_pos: str | None = None
        if first_len > max_app + 15.0:
            depart_pos = f"{max(0.0, first_len - max_app):.1f}"

        arrival_pos: str | None = None
        if last_len > max_ext + 15.0:
            arrival_pos = f"{min(last_len, max_ext):.1f}"

        return depart_pos, arrival_pos

    def write_episode_routes(
        self,
        out_rou_path: str | Path,
        seed: int = 42,
        *,
        num_avs: int | None = None,
        num_cyclists: int | None = None,
        num_hdvs: int | None = None,
        depart_window_s: float | None = None,
        cyclist_behavior: str | None = None,
    ) -> EpisodeRoutePlan:
        """Generate a seeded episode ``.rou.xml`` file and return structured metadata.

        Returns
        -------
        EpisodeRoutePlan
            Contains:
            - ``vehicles``: list of ``(veh_id, role, depart_time, route_edges)``
            - ``zone_center_xy``: ``tuple[float, float]`` intersection cluster center
            - ``connector_edge_ids``: ``list[str]`` bottleneck connector edge IDs
            - ``route_file``: resolved ``Path`` to written ``.rou.xml``
        """
        out_path = Path(out_rou_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        scheduled = self._build_scheduled_vehicles(
            seed=seed,
            num_avs=num_avs,
            num_cyclists=num_cyclists,
            num_hdvs=num_hdvs,
            depart_window_s=depart_window_s,
            cyclist_behavior=cyclist_behavior,
        )

        root = ET.Element(
            "routes",
            {
                "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
                "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/routes_file.xsd",
            },
        )

        # Write vTypes
        for vtype_id, attrs in PASSENGER_VTYPE_SPECS.items():
            ET.SubElement(root, "vType", {"id": vtype_id, **attrs})
        for vtype_id, attrs in CYCLIST_VTYPE_SPECS.items():
            ET.SubElement(root, "vType", {"id": vtype_id, **attrs})

        # Write vehicles sorted by depart time
        vehicles_meta: list[tuple[str, str, float, list[str]]] = []
        cyclist_route_stats: dict[str, dict[str, float]] = {}
        cyclist_route_counts: dict[tuple[str, ...], int] = defaultdict(int)
        for _vid, role, _vtype, _depart_t, route in scheduled:
            if role == "cyclist":
                cyclist_route_counts[route.edges] += 1
        for vid, role, vtype, depart_t, route in scheduled:
            veh_attrs: dict[str, str] = {
                "id": vid,
                "type": vtype,
                "depart": f"{depart_t:.1f}",
                "departLane": "best",
                "departSpeed": "max",
            }
            dep_pos, arr_pos = self._compute_depart_arrival_pos(role, route)
            if dep_pos is not None:
                veh_attrs["departPos"] = dep_pos
            if arr_pos is not None:
                veh_attrs["arrivalPos"] = arr_pos

            veh_el = ET.SubElement(root, "vehicle", veh_attrs)
            ET.SubElement(veh_el, "route", {"edges": " ".join(route.edges)})
            vehicles_meta.append((vid, role, depart_t, list(route.edges)))
            if role == "cyclist":
                cyclist_route_stats[vid] = {
                    "mixed_lane_m": round(float(route.mixed_lane_m), 3),
                    "mixed_lane_ratio": round(float(route.mixed_lane_ratio), 4),
                    "longitudinal_mixed_m": round(
                        float(route.longitudinal_mixed_m), 3
                    ),
                    "crossing_mixed_m": round(float(route.crossing_mixed_m), 3),
                    "parallel_sidepath_mixed_m": round(
                        float(route.parallel_sidepath_mixed_m), 3
                    ),
                    "uses_dedicated_cycleway": 1.0 if route.uses_dedicated_cycleway else 0.0,
                    "route_reuse_count": float(cyclist_route_counts[route.edges]),
                }

        ET.indent(root, space="    ")
        tree = ET.ElementTree(root)
        tree.write(out_path, encoding="utf-8", xml_declaration=True)

        return EpisodeRoutePlan(
            route_file=out_path,
            seed=int(seed),
            vehicles=vehicles_meta,
            zone_center_xy=self._zone_center_xy,
            connector_edge_ids=list(self._connector_edge_ids),
            cyclist_route_stats=cyclist_route_stats,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a standalone UTBM SUMO .rou.xml file from an env config."
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default="configs/env/utbm_medium.yaml",
        help="Path to env YAML config.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="maps/utbm/utbm_2int.rou.xml",
        help="Destination .rou.xml file path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    cfg = load_config(repo_root / args.env_config)
    gen = RouteGenerator.from_env_config(cfg, repo_root=repo_root)
    plan = gen.write_episode_routes(repo_root / args.output, seed=args.seed)
    print(
        f"Generated {plan.route_file} (seed={plan.seed}): "
        f"{len(plan.av_ids)} AVs, {len(plan.cyclist_ids)} cyclists, {len(plan.hdv_ids)} HDVs | "
        f"zone_center_xy={plan.zone_center_xy} | connectors={plan.connector_edge_ids}"
    )


if __name__ == "__main__":
    main()
