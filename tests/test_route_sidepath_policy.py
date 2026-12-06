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
from tests.test_utils import sumo_integration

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
        # Exact composition contract on utbm_2int:
        # 11 corridors = 2 pure dedicated (longitudinal_mixed_m == 0)
        #              + 7 dedicated-cycleway with residential feeder (122.9–145.4m mixed)
        #              + 2 NW shared residential only (268.2m mixed)
        self.assertEqual(len(rg.sidepath_bicycle_routes), 11)
        self.assertEqual(len(rg.bicycle_routes), 11)
        ded_routes = [r for r in rg.bicycle_routes if r.uses_dedicated_cycleway]
        pure_ded_routes = [r for r in ded_routes if r.longitudinal_mixed_m <= 1.0e-9]
        feeder_ded_routes = [r for r in ded_routes if r.longitudinal_mixed_m > 1.0e-9]
        shared_routes = [r for r in rg.bicycle_routes if not r.uses_dedicated_cycleway]
        self.assertEqual(len(ded_routes), 9)
        self.assertEqual(len(pure_ded_routes), 2)
        self.assertEqual(len(feeder_ded_routes), 7)
        self.assertEqual(len(shared_routes), 2)
        for r in feeder_ded_routes:
            self.assertGreaterEqual(r.longitudinal_mixed_m, 120.0)
            self.assertLessEqual(r.longitudinal_mixed_m, 150.0)
        for r in shared_routes:
            self.assertGreaterEqual(r.longitudinal_mixed_m, 260.0)

        unsafe = rg._unsafe_narrow_cycleway_connections
        forbidden_diag_pairs = {
            ("-30765041#0", "29278782"),
            ("29278782", "711422949#0"),
            ("-711422949#0", "-29278782"),
            ("-29278782", "30765041#0"),
            ("-30694533#1", "-1076769602#0"),
        }
        for route in rg.bicycle_routes:
            self.assertLessEqual(route.parallel_sidepath_mixed_m, 1.0e-9)
            edge_pairs = set(zip(route.edges, route.edges[1:]))
            self.assertTrue(edge_pairs.isdisjoint(unsafe))
            self.assertTrue(edge_pairs.isdisjoint(forbidden_diag_pairs))
            for eid in route.edges:
                edge = rg.net.getEdge(eid)
                if edge.allows("passenger"):
                    # Forbid primary/secondary/tertiary/trunk mixed edges of ANY length
                    self.assertNotIn(edge.getType(), ADVANCED_MIXED_TYPES)
                    if edge.getLength() >= 5.0:
                        self.assertNotIn(eid, rg._parallel_sidepath_mixed_edges)

        with tempfile.TemporaryDirectory(prefix="route_sidepath_") as tmp:
            total_ded_sampled = 0
            total_shared_sampled = 0
            total_pure_ded_sampled = 0
            total_feeder_sampled = 0
            total_sampled = 0
            for seed in range(20):
                plan = rg.write_episode_routes(
                    Path(tmp) / f"hard_s{seed}.rou.xml",
                    seed=seed,
                    num_avs=11,
                    num_cyclists=6,
                    num_hdvs=19,
                    depart_window_s=28.0,
                )
                self.assertEqual(len(plan.cyclist_ids), 6)
                self.assertEqual(len(plan.cyclist_route_stats), 6)
                for vid, edges in plan.route_edges_by_id.items():
                    if not vid.startswith("bike"):
                        continue
                    stats = plan.cyclist_route_stats[vid]
                    total_sampled += 1
                    is_ded = stats["uses_dedicated_cycleway"] >= 0.5
                    long_mix = float(stats["longitudinal_mixed_m"])
                    if is_ded:
                        total_ded_sampled += 1
                        if long_mix <= 1.0e-9:
                            total_pure_ded_sampled += 1
                        else:
                            total_feeder_sampled += 1
                    else:
                        total_shared_sampled += 1
                    self.assertGreaterEqual(stats["route_reuse_count"], 1.0)
                    self.assertLessEqual(stats["parallel_sidepath_mixed_m"], 1.0e-9)
                    epairs = set(zip(edges, edges[1:]))
                    self.assertTrue(epairs.isdisjoint(forbidden_diag_pairs))
                    for eid in edges:
                        edge = rg.net.getEdge(eid)
                        if edge.allows("passenger"):
                            self.assertNotIn(edge.getType(), ADVANCED_MIXED_TYPES)
            # Two-sided composition bounds: preserve dedicated-cycleway majority (~83%)
            # while guaranteeing shared-residential (C2 mixed-street) and pure-dedicated coverage.
            ded_frac = total_ded_sampled / max(total_sampled, 1)
            self.assertGreaterEqual(ded_frac, 0.70)
            self.assertLessEqual(ded_frac, 0.90)
            self.assertGreaterEqual(total_shared_sampled, 1)
            self.assertGreaterEqual(total_pure_ded_sampled, 1)
            self.assertGreaterEqual(total_feeder_sampled, 1)

    def test_dedicated_only_pool_has_no_long_mixed_edges(self) -> None:
        cfg = RouteGeneratorConfig(cyclist_route_policy="dedicated_only")
        rg = RouteGenerator(
            REPO_ROOT / "maps" / "utbm" / "utbm_2int.net.xml",
            config=cfg,
        )
        self.assertGreaterEqual(len(rg.bicycle_routes), 2)
        for route in rg.bicycle_routes:
            self.assertTrue(route.uses_dedicated_cycleway)
            self.assertLessEqual(route.longitudinal_mixed_m, 1.0e-9)

    def test_sidepath_aware_refuses_silent_fallback_to_mixed_pool(self) -> None:
        rg = RouteGenerator.from_env_config(_cfg(), repo_root=REPO_ROOT)
        rg._bicycle_routes = [
            r for r in rg._legacy_bicycle_routes if not r.uses_dedicated_cycleway
        ]
        with self.assertRaises(ValueError):
            rg._select_cyclist_routes(2, __import__("random").Random(0))

    def test_sidepath_aware_trimmed_map_is_map_agnostic(self) -> None:
        rg = RouteGenerator(
            REPO_ROOT / "maps" / "utbm" / "utbm_trimmed.net.xml",
            config=_cfg(),
        )
        self.assertEqual(rg.config.cyclist_route_policy, "sidepath_aware")
        self.assertGreaterEqual(len(rg.sidepath_bicycle_routes), 5)
        self.assertGreaterEqual(len(rg.bicycle_routes), 5)
        for route in rg.bicycle_routes:
            self.assertTrue(route.uses_dedicated_cycleway)
            self.assertLessEqual(route.parallel_sidepath_mixed_m, 1.0e-9)
            for eid in route.edges:
                edge = rg.net.getEdge(eid)
                if edge.allows("passenger"):
                    self.assertNotIn(edge.getType(), ADVANCED_MIXED_TYPES)

    def test_coordinated_tls_randomization_keeps_paired_lights_in_phase(self) -> None:
        from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv

        env = AVCyclistParallelEnv(_cfg(), backend="libsumo", control_mode="idm")
        try:
            env.reset(seed=7)
            conn = env._backend.conn
            applied = env._backend.randomize_tls_phases(rng=123, force=True)
            self.assertIn("401529235", applied)
            self.assertIn("401529236", applied)
            p1, r1 = applied["401529235"]
            p2, r2 = applied["401529236"]
            self.assertEqual(p1, p2)
            self.assertAlmostEqual(r1, r2, places=6)
            self.assertEqual(conn.trafficlight.getPhase("401529235"), conn.trafficlight.getPhase("401529236"))
        finally:
            env.close()

    def test_balanced_legacy_preserves_old_pool(self) -> None:
        cfg = RouteGeneratorConfig(cyclist_route_policy="balanced_legacy")
        rg = RouteGenerator(
            REPO_ROOT / "maps" / "utbm" / "utbm_2int.net.xml",
            config=cfg,
        )
        self.assertGreaterEqual(len(rg.bicycle_routes), 50)

    @sumo_integration
    def test_utbm_trimmed_v2_ood_config_zero_shot_shape_and_step(self) -> None:
        import numpy as np
        from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv

        cfg = load_config(REPO_ROOT / "configs" / "env" / "utbm_trimmed_v2.yaml")
        self.assertEqual(cfg["scenario"]["name"], "utbm_trimmed_v2")
        self.assertEqual(cfg["scenario"]["max_steps"], 1200)
        self.assertTrue(str(cfg["sim"]["net_file"]).endswith("utbm_trimmed.net.xml"))

        env = AVCyclistParallelEnv(cfg, backend="libsumo", gui=False)
        try:
            obs, infos = env.reset(seed=0)
            self.assertEqual(len(env.possible_agents), 11)
            self.assertEqual(env.num_actions, 7)
            for aid, vec in obs.items():
                self.assertEqual(vec.shape, (92,))
                self.assertTrue(np.all(np.isfinite(vec)))
                self.assertIn("action_mask", infos[aid])
            state = env.state()
            self.assertEqual(state.shape, (228,))
            self.assertTrue(np.all(np.isfinite(state)))
            self.assertIsNotNone(env._static_row)
            self.assertGreater(len(env._static_row.junction_links), 20)

            keep_idx = env._action_to_idx["keep"]
            for _ in range(5):
                acts = {aid: keep_idx for aid in env.agents}
                obs, rews, terms, truncs, infos = env.step(acts)
                self.assertEqual(len(obs), 11)
                if all(terms.get(a, False) or truncs.get(a, False) for a in rews):
                    break
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
