"""Route-policy tests for sidepath-aware cyclist routing (MDP v2 benchmark)."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from marl_decision.envs.route_generator import (
    RouteGenerator,
    RouteGeneratorConfig,
)
from marl_decision.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
ADVANCED_MIXED_TYPES = {
    "highway.primary",
    "highway.secondary",
    "highway.tertiary",
    "highway.trunk",
}


def _cfg() -> dict:
    return load_config(REPO_ROOT / "configs" / "env" / "utbm_hard_v2.yaml")


class TestRouteSidepathPolicy(unittest.TestCase):
    def test_sidepath_aware_2int_has_no_long_carriageway_riding(self) -> None:
        rg = RouteGenerator.from_env_config(_cfg(), repo_root=REPO_ROOT)
        self.assertEqual(rg.config.cyclist_route_policy, "sidepath_aware")
        self.assertGreaterEqual(len(rg.legacy_bicycle_routes), 50)
        self.assertGreaterEqual(len(rg.sidepath_bicycle_routes), 10)
        self.assertGreaterEqual(len(rg.bicycle_routes), 10)

        unsafe = rg._unsafe_narrow_cycleway_connections
        for route in rg.bicycle_routes:
            self.assertLessEqual(route.parallel_sidepath_mixed_m, 1.0e-9)
            edge_pairs = set(zip(route.edges, route.edges[1:]))
            self.assertTrue(edge_pairs.isdisjoint(unsafe))
            for eid in route.edges:
                edge = rg.net.getEdge(eid)
                if edge.allows("passenger") and edge.getLength() >= 5.0:
                    self.assertNotIn(edge.getType(), ADVANCED_MIXED_TYPES)
                    self.assertNotIn(eid, rg._parallel_sidepath_mixed_edges)

        with tempfile.TemporaryDirectory(prefix="route_sidepath_") as tmp:
            plan = rg.write_episode_routes(
                Path(tmp) / "easy.rou.xml",
                seed=0,
                num_avs=4,
                num_cyclists=2,
                num_hdvs=6,
                depart_window_s=28.0,
            )
            self.assertEqual(len(plan.cyclist_ids), 2)
            self.assertEqual(len(plan.cyclist_route_stats), 2)
            for vid, edges in plan.route_edges_by_id.items():
                if not vid.startswith("bike"):
                    continue
                stats = plan.cyclist_route_stats[vid]
                self.assertLessEqual(stats["parallel_sidepath_mixed_m"], 1.0e-9)
                for eid in edges:
                    edge = rg.net.getEdge(eid)
                    if edge.allows("passenger") and edge.getLength() >= 5.0:
                        self.assertNotIn(edge.getType(), ADVANCED_MIXED_TYPES)

    def test_dedicated_only_pool_has_no_long_mixed_edges(self) -> None:
        cfg = RouteGeneratorConfig(cyclist_route_policy="dedicated_only")
        rg = RouteGenerator(
            REPO_ROOT / "maps" / "utbm" / "utbm_2int.net.xml",
            config=cfg,
        )
        self.assertGreaterEqual(len(rg.bicycle_routes), 2)
        for route in rg.bicycle_routes:
            self.assertLessEqual(route.longitudinal_mixed_m, 1.0e-9)

    def test_sidepath_aware_trimmed_map_is_map_agnostic(self) -> None:
        rg = RouteGenerator(
            REPO_ROOT / "maps" / "utbm" / "utbm_trimmed.net.xml",
            config=_cfg(),
        )
        self.assertEqual(rg.config.cyclist_route_policy, "sidepath_aware")
        self.assertGreaterEqual(len(rg.sidepath_bicycle_routes), 5)
        for route in rg.bicycle_routes:
            self.assertLessEqual(route.parallel_sidepath_mixed_m, 1.0e-9)
            for eid in route.edges:
                edge = rg.net.getEdge(eid)
                if edge.allows("passenger") and edge.getLength() >= 5.0:
                    self.assertNotIn(edge.getType(), ADVANCED_MIXED_TYPES)

    def test_balanced_legacy_preserves_old_pool(self) -> None:
        cfg = RouteGeneratorConfig(cyclist_route_policy="balanced_legacy")
        rg = RouteGenerator(
            REPO_ROOT / "maps" / "utbm" / "utbm_2int.net.xml",
            config=cfg,
        )
        self.assertGreaterEqual(len(rg.bicycle_routes), 50)


if __name__ == "__main__":
    unittest.main()
