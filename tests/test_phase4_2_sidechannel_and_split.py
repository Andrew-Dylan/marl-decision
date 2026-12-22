"""Phase 4.2.1 regression tests for P1-2 (Actor M1 slot-order sidechannel) & P2-1 (eval split interval guards)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marl_decision.envs.conflicts import (
    extract_conflicts,
    parse_net_topology,
    summarize_exposure_and_missed_selection,
    validate_snapshot,
)
from marl_decision.envs.observation import (
    ObservationBuilder,
    ObservationConfig,
    SimSnapshot,
)
from marl_decision.envs.row_features import RowContext
from marl_decision.protocol import (
    CONFIRM_EVAL_SEED_RANGE,
    CONFIRM_EVAL_SEEDS,
    DEV_REGRESSION_EVAL_SEED_RANGE,
    DEV_REGRESSION_EVAL_SEEDS,
    SCREENING_EVAL_SEED_RANGE,
    SCREENING_EVAL_SEEDS,
    validate_eval_split,
)
from marl_decision.utils.config import load_config
from scripts import run_baseline as rb_mod
from scripts.analysis.phase1_sidechannel_audit import (
    Phase1SideChannelObserver,
    RealSubstepSnapshot,
    compute_selected_cyclist_ids,
)
from tests.test_obs_m1 import (
    AV_ROUTE_401529235,
    BIKE_ROUTE_401529235,
    SOUTH_NET,
    _build_real_conflict_snapshot,
)

CFG_A1_NONE = REPO_ROOT / "configs" / "env" / "south_9a_m2_enforce.yaml"
CFG_S0_FULL = REPO_ROOT / "configs" / "env" / "south_9a_m1_m2_enforce.yaml"
TLS_GG_STATE_401529235 = "GGGggrr"  # phase 3: av link 3='g', bike link 1='G' -> g/G


def _make_builder_from_yaml(
    cfg_path: Path,
    *,
    row_ctx: RowContext | None,
    **obs_overrides,
) -> ObservationBuilder:
    cfg = load_config(cfg_path)
    obs_dict = dict(cfg["observation"])
    obs_dict.update(obs_overrides)
    obs_cfg = ObservationConfig.from_dict(obs_dict, max_speed=float(cfg["action"]["max_speed"]))
    ctx = row_ctx if (obs_cfg.row_features or obs_cfg.cyclist_slot_order == "relevance") else None
    return ObservationBuilder(obs_cfg, row_context=ctx)


def _sim_to_real_substep_snapshot(
    sim_snap: SimSnapshot,
    topology,
    *,
    live_tls_states: dict[str, str],
) -> RealSubstepSnapshot:
    """Convert real-topology SimSnapshot into a RealSubstepSnapshot with full cyclist route metadata."""
    vehicles = {}
    active_avs: list[str] = []
    active_cycs: list[str] = []
    for vid, vs in sim_snap.vehicles.items():
        if vs.is_av:
            role = "av"
            route = vs.route
            route_idx = vs.route_index
            active_avs.append(vid)
        elif vs.vclass == "bicycle":
            role = "cyclist"
            if vid == "cyc_rel":
                route = BIKE_ROUTE_401529235
                route_idx = 1
            else:
                route = (vs.road_id,) if vs.road_id else ()
                route_idx = 0
            active_cycs.append(vid)
        else:
            role = "hdv"
            route = (vs.road_id,) if vs.road_id else ()
            route_idx = 0

        heading_rad = math.radians(90.0 - float(vs.angle_deg))
        lane_spec = topology.lanes.get(vs.lane_id)
        lane_len = float(lane_spec.length) if lane_spec is not None else float(vs.lane_length)
        vehicles[vid] = validate_snapshot(
            vid,
            lane_id=vs.lane_id,
            lane_pos=float(vs.lane_pos),
            lane_length=lane_len,
            route=route,
            route_index=route_idx,
            x=float(vs.x),
            y=float(vs.y),
            heading_rad=heading_rad,
            length=float(vs.length),
            width=float(vs.width),
            speed=float(vs.speed),
            role=role,
            vclass=str(vs.vclass),
            topology=topology,
        )

    return RealSubstepSnapshot(
        sim_time=float(sim_snap.sim_time),
        phase="main",
        decision_step=0,
        substep=0,
        vehicles=vehicles,
        live_tls_states=dict(live_tls_states),
        departed_ids=tuple(sorted(vehicles.keys())),
        arrived_ids=(),
        collisions=(),
        active_av_ids=tuple(sorted(active_avs)),
        active_cyclist_ids=tuple(sorted(active_cycs)),
    )


class TestPhase1SidechannelActorSlotOrder(unittest.TestCase):
    """P1-2: Phase 1 side-channel must mirror Actor's M1 relevance slot order without mutating snapshot."""

    row_ctx: RowContext

    @classmethod
    def setUpClass(cls) -> None:
        cls.row_ctx = RowContext.from_net_file(SOUTH_NET)
        cls.topology = parse_net_topology(SOUTH_NET)
        cls.extraction = extract_conflicts(
            cls.topology,
            av_routes=[AV_ROUTE_401529235],
            bike_routes=[BIKE_ROUTE_401529235],
            tls_phase_buckets=("g/G",),
        )

    def test_mixed_cyclists_a1_nearest_vs_s0_relevance_actor_and_observer_parity(self) -> None:
        """6 closer non-conflicting cyclists + 1 farther conflicting cyclist (cyc_rel), capacity 6."""
        self.assertGreaterEqual(len(self.extraction.conflicts), 1)
        b_a1 = _make_builder_from_yaml(CFG_A1_NONE, row_ctx=self.row_ctx)
        b_s0 = _make_builder_from_yaml(CFG_S0_FULL, row_ctx=self.row_ctx)

        self.assertEqual(b_a1.config.cyclist_slot_order, "nearest")
        self.assertEqual(b_a1.config.max_cyclists, 6)
        self.assertEqual(b_s0.config.cyclist_slot_order, "relevance")
        self.assertEqual(b_s0.config.shield_cyclist_slot_order, "nearest")
        self.assertEqual(b_s0.config.max_cyclists, 6)

        snap = _build_real_conflict_snapshot(
            num_irrelevant=6,
            include_relevant=True,
            tls_link_states={"401529235": TLS_GG_STATE_401529235},
        )
        ego = snap.vehicles["av_0"]
        cyc_rel = snap.vehicles["cyc_rel"]
        expected_rel_long = (
            (cyc_rel.x - ego.x) * ego._ux + (cyc_rel.y - ego.y) * ego._uy
        ) / float(b_s0.config.perception_range)

        # 1) A1-none (nearest): neither real Actor nor Phase 1 side-channel selects cyc_rel.
        obs_a1 = b_a1.build_obs(snap, "av_0")
        a1_slot_rel_longs = [float(obs_a1[b_a1.ego_dim + k * b_a1.cyclist_slot_dim + 1]) for k in range(6)]
        self.assertFalse(any(abs(v - expected_rel_long) < 1e-5 for v in a1_slot_rel_longs))

        sel_a1 = compute_selected_cyclist_ids(snap, "av_0", b_a1.config, obs_builder=b_a1)
        self.assertEqual(len(sel_a1), 6)
        self.assertNotIn("cyc_rel", sel_a1)

        obs_hook_a1 = Phase1SideChannelObserver(topology=self.topology, extraction=self.extraction)
        obs_hook_a1.begin_episode(
            run_id="r",
            env_id="e",
            episode_id="ep_a1",
            possible_agents=("av_0",),
        )
        obs_hook_a1._last_real_snap = _sim_to_real_substep_snapshot(
            snap, self.topology, live_tls_states={"401529235": TLS_GG_STATE_401529235}
        )
        env_a1 = SimpleNamespace(obs_builder=b_a1, obs_config=b_a1.config, _last_snapshot=snap)
        obs_hook_a1.record_decision_exposure(
            decision_step=0,
            env=env_a1,
            infos={"av_0": {"active": True}},
        )
        self.assertEqual(len(obs_hook_a1._exposure_observations), 1)
        self.assertFalse(obs_hook_a1._exposure_observations[0].selected)
        exp_a1 = summarize_exposure_and_missed_selection(obs_hook_a1._exposure_observations)
        self.assertEqual(exp_a1.approaching.overall.qualifying_instances, 1)
        self.assertEqual(exp_a1.approaching.overall.missed_instances, 1)
        self.assertAlmostEqual(float(exp_a1.approaching.overall.instance_missed_rate), 1.0)
        self.assertEqual(exp_a1.approaching_or_inside.overall.missed_instances, 1)
        self.assertEqual(len(obs_hook_a1._event_windows), 1)
        self.assertEqual(obs_hook_a1._event_windows[0].event_type, "missed_selection")

        # 2) S0 (M1 relevance): real Actor selects cyc_rel at slot 0, AND Phase 1 side-channel
        #    MUST report cyc_rel as selected (NOT missed!), even though shield uses nearest order.
        snap_s0 = _build_real_conflict_snapshot(
            num_irrelevant=6,
            include_relevant=True,
            tls_link_states={"401529235": TLS_GG_STATE_401529235},
        )
        obs_s0 = b_s0.build_obs(snap_s0, "av_0")
        self.assertAlmostEqual(float(obs_s0[b_s0.ego_dim + 1]), expected_rel_long, places=5)
        self.assertEqual(float(obs_s0[b_s0.ego_dim + 9]), 1.0)  # conflict_relevant == 1.0
        # Confirm shield obs still excludes cyc_rel (nearest order), proving side-channel uses Actor.
        shield_obs_s0 = b_s0.build_shield_obs(snap_s0, "av_0")
        sh_rel_longs = [float(shield_obs_s0[b_s0.shield_ego_dim + k * 9 + 1]) for k in range(6)]
        self.assertFalse(any(abs(v - expected_rel_long) < 1e-5 for v in sh_rel_longs))

        cache_before = copy.deepcopy(snap_s0._cyc_vis_cache)
        sel_s0 = compute_selected_cyclist_ids(snap_s0, "av_0", b_s0.config, obs_builder=b_s0)
        self.assertEqual(len(sel_s0), 6)
        self.assertIn("cyc_rel", sel_s0)
        self.assertEqual(snap_s0._cyc_vis_cache, cache_before)

        obs_hook_s0 = Phase1SideChannelObserver(topology=self.topology, extraction=self.extraction)
        obs_hook_s0.begin_episode(
            run_id="r",
            env_id="e",
            episode_id="ep_s0",
            possible_agents=("av_0",),
        )
        obs_hook_s0._last_real_snap = _sim_to_real_substep_snapshot(
            snap_s0, self.topology, live_tls_states={"401529235": TLS_GG_STATE_401529235}
        )
        env_s0 = SimpleNamespace(obs_builder=b_s0, obs_config=b_s0.config, _last_snapshot=snap_s0)
        obs_hook_s0.record_decision_exposure(
            decision_step=0,
            env=env_s0,
            infos={"av_0": {"active": True}},
        )
        self.assertEqual(len(obs_hook_s0._exposure_observations), 1)
        self.assertTrue(obs_hook_s0._exposure_observations[0].selected)
        exp_s0 = summarize_exposure_and_missed_selection(obs_hook_s0._exposure_observations)
        self.assertEqual(exp_s0.approaching.overall.qualifying_instances, 1)
        self.assertEqual(exp_s0.approaching.overall.missed_instances, 0)
        self.assertAlmostEqual(float(exp_s0.approaching.overall.instance_missed_rate), 0.0)
        self.assertEqual(exp_s0.approaching_or_inside.overall.missed_instances, 0)
        self.assertEqual(len(obs_hook_s0._event_windows), 0)
        self.assertEqual(snap_s0._cyc_vis_cache, cache_before)

    def test_los_occlusion_strictly_readonly_never_mutates_snapshot_cache(self) -> None:
        """With cyclist_los_occlusion=True, side-channel must never mutate snapshot._cyc_vis_cache."""
        b_s0_los = _make_builder_from_yaml(
            CFG_S0_FULL,
            row_ctx=self.row_ctx,
            cyclist_los_occlusion=True,
            shield_max_cyclists=8,  # Distinct from Actor's max_cyclists=6
        )
        snap_clear = _build_real_conflict_snapshot(
            num_irrelevant=6,
            include_relevant=True,
            tls_link_states={"401529235": TLS_GG_STATE_401529235},
            add_occluder_before_relevant=False,
        )
        self.assertEqual(snap_clear._cyc_vis_cache, {})

        # Pre-seed a sentinel cache entry to prove neither top-level nor nested dicts are touched.
        vis_key = (
            float(b_s0_los.config.perception_range),
            float(b_s0_los.config.los_min_vis_ratio),
            int(b_s0_los.config.los_num_rays),
            str(b_s0_los.config.cyclist_vclass),
        )
        sentinel = {vis_key: {("av_0", "sentinel_bike"): True}}
        snap_clear._cyc_vis_cache = copy.deepcopy(sentinel)

        sel_clear = compute_selected_cyclist_ids(
            snap_clear, "av_0", b_s0_los.config, obs_builder=b_s0_los
        )
        # Uses Actor's max_cyclists=6 (NOT shield_max_cyclists=8) and relevance order.
        self.assertEqual(len(sel_clear), 6)
        self.assertIn("cyc_rel", sel_clear)
        self.assertEqual(snap_clear._cyc_vis_cache, sentinel)

        # Also check via record_decision_exposure on a fresh empty cache.
        snap_empty_cache = _build_real_conflict_snapshot(
            num_irrelevant=6,
            include_relevant=True,
            tls_link_states={"401529235": TLS_GG_STATE_401529235},
            add_occluder_before_relevant=False,
        )
        obs_hook = Phase1SideChannelObserver(topology=self.topology, extraction=self.extraction)
        obs_hook.begin_episode(run_id="r", env_id="e", episode_id="ep_los", possible_agents=("av_0",))
        obs_hook._last_real_snap = _sim_to_real_substep_snapshot(
            snap_empty_cache, self.topology, live_tls_states={"401529235": TLS_GG_STATE_401529235}
        )
        env_los = SimpleNamespace(
            obs_builder=b_s0_los, obs_config=b_s0_los.config, _last_snapshot=snap_empty_cache
        )
        obs_hook.record_decision_exposure(decision_step=0, env=env_los, infos={"av_0": {"active": True}})
        self.assertEqual(snap_empty_cache._cyc_vis_cache, {})
        self.assertEqual(len(obs_hook._exposure_observations), 1)
        self.assertTrue(obs_hook._exposure_observations[0].selected)

        # Occluded cyc_rel must still be excluded by both Actor and side-channel without mutating cache.
        snap_occ = _build_real_conflict_snapshot(
            num_irrelevant=2,
            include_relevant=True,
            tls_link_states={"401529235": TLS_GG_STATE_401529235},
            add_occluder_before_relevant=True,
        )
        sel_occ = compute_selected_cyclist_ids(snap_occ, "av_0", b_s0_los.config, obs_builder=b_s0_los)
        self.assertEqual(sel_occ, frozenset({"cyc_irr_0", "cyc_irr_1"}))
        self.assertNotIn("cyc_rel", sel_occ)
        self.assertEqual(snap_occ._cyc_vis_cache, {})

    def test_backward_compat_without_obs_builder_and_zero_capacity_edge_case(self) -> None:
        snap = _build_real_conflict_snapshot(
            num_irrelevant=6,
            include_relevant=True,
            tls_link_states={"401529235": TLS_GG_STATE_401529235},
        )
        # Legacy signature without obs_builder uses nearest distance cleanly.
        obs_cfg = ObservationConfig(max_cyclists=6, perception_range=60.0, cyclist_vclass="bicycle")
        sel_legacy = compute_selected_cyclist_ids(snap, "av_0", obs_cfg)
        self.assertEqual(len(sel_legacy), 6)
        self.assertNotIn("cyc_rel", sel_legacy)

        # max_cyclists=0 must return empty set (never untruncated all-cyclists from select_visible_cyclists).
        b_zero = _make_builder_from_yaml(CFG_S0_FULL, row_ctx=self.row_ctx, max_cyclists=0)
        self.assertEqual(
            compute_selected_cyclist_ids(snap, "av_0", b_zero.config, obs_builder=b_zero),
            frozenset(),
        )
        self.assertEqual(
            compute_selected_cyclist_ids(snap, "av_0", ObservationConfig(max_cyclists=0)),
            frozenset(),
        )


class TestEvalSplitClosedIntervalGuards(unittest.TestCase):
    """P2-1: validate_eval_split() must enforce closed [seed, seed + episodes - 1] boundaries."""

    def test_eval_split_constants_and_cli_help_string(self) -> None:
        self.assertEqual(SCREENING_EVAL_SEEDS, frozenset({1000}))
        self.assertEqual(SCREENING_EVAL_SEED_RANGE, (1000, 1099))
        self.assertEqual(DEV_REGRESSION_EVAL_SEEDS, frozenset({2000}))
        self.assertEqual(DEV_REGRESSION_EVAL_SEED_RANGE, (2000, 2099))
        self.assertEqual(CONFIRM_EVAL_SEEDS, frozenset({3000}))
        self.assertEqual(CONFIRM_EVAL_SEED_RANGE, (3000, 3099))

        src = (REPO_ROOT / "scripts" / "run_baseline.py").read_text(encoding="utf-8")
        self.assertIn("'screening' guards 1000..1099", src)
        self.assertNotIn("'screening' allows 1000/2000", src)
        # Verify CLI parser accepts all three splits cleanly.
        args = rb_mod.parse_args(["--split", "screening"])
        self.assertEqual(args.split, "screening")

    def test_screening_full_closed_interval_and_ood_guard(self) -> None:
        env_p = "configs/env/south_9a_m1_m2_enforce.yaml"
        ood_p = "configs/env/south_9a_trimmed.yaml"

        # Valid intervals inside [1000, 1099]
        validate_eval_split("screening", seed=1000, env_config_path=env_p, episodes=100)
        validate_eval_split("screening", seed=1050, env_config_path=env_p, episodes=50)
        validate_eval_split("screening", seed=1099, env_config_path=env_p, episodes=1)

        # Invalid intervals or episode counts
        for bad_seed, bad_ep in (
            (1000, 101),
            (1050, 51),
            (2000, 1),
            (2000, 1001),
            (1000, 0),
            (1000, -5),
            (999, 1),
            (999, 2),
            (3000, 100),
        ):
            with self.subTest(split="screening", seed=bad_seed, episodes=bad_ep):
                with self.assertRaises(ValueError):
                    validate_eval_split("screening", seed=bad_seed, env_config_path=env_p, episodes=bad_ep)

        # OOD env remains forbidden even for an in-range screening interval.
        with self.assertRaises(ValueError):
            validate_eval_split("screening", seed=1000, env_config_path=ood_p, episodes=10)

    def test_regression_full_closed_interval_guard(self) -> None:
        env_p = "configs/env/south_9a_m1_m2_enforce.yaml"

        # Valid intervals inside [2000, 2099]
        validate_eval_split("regression", seed=2000, env_config_path=env_p, episodes=100)
        validate_eval_split("regression", seed=2050, env_config_path=env_p, episodes=50)
        validate_eval_split("regression", seed=2099, env_config_path=env_p, episodes=1)

        # Invalid intervals or episode counts
        for bad_seed, bad_ep in (
            (2000, 101),
            (2050, 51),
            (3000, 1),
            (2000, 0),
            (2000, -1),
            (1999, 1),
            (1999, 2),
            (1000, 100),
        ):
            with self.subTest(split="regression", seed=bad_seed, episodes=bad_ep):
                with self.assertRaises(ValueError):
                    validate_eval_split("regression", seed=bad_seed, env_config_path=env_p, episodes=bad_ep)

    def test_confirm_exact_closed_interval_guard(self) -> None:
        env_p = "configs/env/south_9a_m1_m2_enforce.yaml"

        # Exact [3000, 3099] only
        validate_eval_split("confirm", seed=3000, env_config_path=env_p, episodes=100)

        for bad_seed, bad_ep in (
            (3000, 99),
            (3000, 101),
            (2000, 100),
            (3001, 100),
            (2999, 100),
            (3000, 0),
        ):
            with self.subTest(split="confirm", seed=bad_seed, episodes=bad_ep):
                with self.assertRaises(ValueError):
                    validate_eval_split("confirm", seed=bad_seed, env_config_path=env_p, episodes=bad_ep)


if __name__ == "__main__":
    unittest.main()
