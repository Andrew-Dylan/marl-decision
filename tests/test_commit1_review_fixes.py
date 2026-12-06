"""Regression unit tests for Code Review Commit 1 (algo, eval, and hot-path optimizations)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.ppo import CheckpointPolicy, MAPPOTrainer
from tests.test_utils import sumo_integration
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import CollisionRecord, SimSnapshot, collect_snapshot
from marl_decision.utils.config import load_config


class _MockObsConfig:
    perception_range: float = 60.0
    ttc_horizon: float = 5.0
    cyclist_vclass: str = "bicycle"
    los_min_vis_ratio: float = 0.30
    los_num_rays: int = 5


class _DelayedSpawnMockEnv:
    """Synthetic 2-AV env where av_0 starts active and av_1 spawns during step 0."""

    max_speed: float = 13.89

    def __init__(self) -> None:
        self.obs_config = _MockObsConfig()
        self.possible_agents = ["av_0", "av_1"]
        self.agents: list[str] = []
        self._last_snapshot = None
        self._t = 0

    def reset(self, seed: int | None = None) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        del seed
        self._t = 0
        self.agents = ["av_0", "av_1"]
        obs = {
            "av_0": np.full((92,), 0.25, dtype=np.float32),
            "av_1": np.zeros((92,), dtype=np.float32),
        }
        keep_only = np.array([True, False, False, False, False, False, False], dtype=bool)
        infos = {
            "av_0": {"active": True, "spawned": True, "action_mask": np.ones((7,), dtype=bool)},
            "av_1": {"active": False, "spawned": False, "action_mask": keep_only},
        }
        return obs, infos

    def state(self) -> np.ndarray:
        return np.zeros((228,), dtype=np.float32)

    def step(
        self, actions: dict[str, int]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        del actions
        self._t += 1
        # av_1 departs inside step 1 (self._t == 1), then both run actively on steps 2 & 3.
        obs = {
            "av_0": np.full((92,), 0.30 + 0.05 * self._t, dtype=np.float32),
            "av_1": np.full((92,), 0.15 * self._t, dtype=np.float32),
        }
        rews = {"av_0": 1.0, "av_1": 0.5}
        done = self._t >= 4
        terms = {"av_0": False, "av_1": False}
        truncs = {"av_0": done, "av_1": done}
        infos = {
            "av_0": {"active": not done, "spawned": True, "action_mask": np.ones((7,), dtype=bool)},
            "av_1": {"active": not done, "spawned": True, "action_mask": np.ones((7,), dtype=bool)},
        }
        if done:
            self.agents = []
        return obs, rews, terms, truncs, infos


class _MultiAgentEpisodeMockEnv:
    """Synthetic 3-AV env completing staggered terminations within each episode."""

    max_speed: float = 13.89

    def __init__(self) -> None:
        self.obs_config = _MockObsConfig()
        self.possible_agents = ["av_0", "av_1", "av_2"]
        self.agents: list[str] = []
        self._last_snapshot = None
        self._step_in_ep = 0

    def reset(self, seed: int | None = None) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        del seed
        self._step_in_ep = 0
        self.agents = list(self.possible_agents)
        obs = {a: np.full((92,), 0.2, dtype=np.float32) for a in self.agents}
        infos = {
            a: {"active": True, "spawned": True, "action_mask": np.ones((7,), dtype=bool)}
            for a in self.agents
        }
        return obs, infos

    def state(self) -> np.ndarray:
        return np.zeros((228,), dtype=np.float32)

    def get_episode_metrics(self) -> Any:
        class _DummyMetrics:
            def to_dict(self) -> dict[str, Any]:
                return {"av_passing_rate": 1.0, "collision_occurred": False}

        return _DummyMetrics()

    def step(
        self, actions: dict[str, int]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        step_agents = list(actions.keys())
        self._step_in_ep += 1
        obs: dict[str, np.ndarray] = {}
        rews: dict[str, float] = {}
        terms: dict[str, bool] = {}
        truncs: dict[str, bool] = {}
        infos: dict[str, dict[str, Any]] = {}

        for aid in step_agents:
            obs[aid] = np.full((92,), 0.2 + 0.05 * self._step_in_ep, dtype=np.float32)
            rews[aid] = 1.0
            term = (aid == "av_0" and self._step_in_ep >= 1) or (
                aid == "av_1" and self._step_in_ep >= 2
            )
            trunc = (not term) and self._step_in_ep >= 3
            terms[aid] = term
            truncs[aid] = trunc
            infos[aid] = {
                "active": not (term or trunc),
                "spawned": True,
                "action_mask": np.ones((7,), dtype=bool),
            }

        self.agents = [a for a in step_agents if not (terms[a] or truncs[a])]
        return obs, rews, terms, truncs, infos


class TestCommit1ReviewFixes(unittest.TestCase):
    @sumo_integration
    def test_blocker2_delayed_spawn_excludes_dummy_step_and_zeroes_initial_rnn(self) -> None:
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=True,
            use_entity_attn=True,
            use_belief=True,
            use_shield=False,
            rollout_steps=3,
        )
        trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            agent_ids=["av_0", "av_1"],
            algo_cfg=cfg,
            seed=11,
        )
        env = _DelayedSpawnMockEnv()
        buf = trainer.collect_rollout(env)

        # Step 0: av_0 was active pre-step; av_1 only spawned mid-step -> av_1 MUST be inactive!
        self.assertTrue(bool(buf.pre_step_active[0, 0]))
        self.assertFalse(bool(buf.pre_step_active[0, 1]))
        self.assertEqual(float(buf.advantages[0, 1]), 0.0)
        self.assertEqual(float(buf.returns[0, 1]), 0.0)

        # Step 1: av_1's first real active step MUST start from an exact all-zero GRU hidden state!
        self.assertTrue(bool(buf.pre_step_active[1, 1]))
        self.assertTrue(np.all(buf.rnn_states[1, 1] == 0.0))
        # Meanwhile av_0 was already active at step 0, so its step-1 GRU hidden state evolved non-zero.
        self.assertFalse(np.all(buf.rnn_states[1, 0] == 0.0))
        # Step 0 pre_active=False reward (0.5) for av_1 MUST NOT be accumulated into _cur_ep_returns
        # (only steps 1 & 2 are active -> 1.0, while av_0 was active all 3 steps -> 3.0).
        self.assertAlmostEqual(trainer._cur_ep_returns["av_1"], 1.0, places=6)
        self.assertAlmostEqual(trainer._cur_ep_returns["av_0"], 3.0, places=6)

    def test_major4_conformal_recalibration_records_once_per_episode(self) -> None:
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=True,
            use_entity_attn=True,
            use_belief=True,
            use_shield=True,
            shield_static_calib=False,
            shield_calib_window_episodes=40,
            rollout_steps=7,  # Ep 1 = 3 steps (complete), Ep 2 = 3 steps (complete), Ep 3 = 1 step (partial)
        )
        trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            agent_ids=["av_0", "av_1", "av_2"],
            algo_cfg=cfg,
            seed=5,
        )
        env = _MultiAgentEpisodeMockEnv()
        trainer.collect_rollout(env)

        # Exactly 2 completed SUMO episodes -> 2 entries in _calib_episodes (NOT 2 * 3 = 6!).
        self.assertEqual(len(trainer.shield._calib_episodes), 2)
        for probs_ep, targs_ep in trainer.shield._calib_episodes:
            # av_0 (1 step) + av_1 (2 steps) + av_2 (3 steps) = 6 concatenated rows per episode
            self.assertEqual(probs_ep.shape, (6, cfg.belief_dim))
            self.assertEqual(targs_ep.shape, (6, cfg.belief_dim))

        # Partial Ep 3 (1 step) must be discarded cleanly on reset_rollout_cursor, never flushed.
        trainer.reset_rollout_cursor()
        self.assertEqual(len(trainer.shield._calib_episodes), 2)

    def test_major8_drain_isolates_handed_over_av_collisions_in_rl_mode(self) -> None:
        import marl_decision.envs.av_cyclist_env as env_mod

        cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"))
        cfg["scenario"]["max_steps"] = 2
        env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="rl")
        try:
            env.reset(seed=1)
            while env.agents:
                _, _, terms, truncs, _ = env.step({aid: 0 for aid in env.agents})
                if all(terms[a] or truncs[a] for a in terms):
                    break

            pre = env.get_episode_metrics()
            self.assertEqual(pre.total_collisions, 0)
            self.assertEqual(pre.cyclist_collisions, 0)

            real_collect = env_mod.collect_snapshot
            injected_step = {"n": 0}

            def _fake_collect(*args: Any, **kwargs: Any) -> SimSnapshot:
                snap = real_collect(*args, **kwargs)
                injected_step["n"] += 1
                if injected_step["n"] == 1:
                    # Inject handed-over AV collisions + one pure HDV-cyclist collision
                    snap.collisions = (
                        CollisionRecord("av_0", "bike_0", "passenger", "bicycle"),
                        CollisionRecord("av_1", "hdv_0", "passenger", "passenger"),
                        CollisionRecord("hdv_1", "bike_1", "passenger", "bicycle"),
                    )
                elif injected_step["n"] == 2:
                    # Even if bike_0 later appears in arrived_ids, it collided so must not count safe
                    snap.arrived_ids = tuple(list(snap.arrived_ids) + ["bike_0"])
                return snap

            env_mod.collect_snapshot = _fake_collect  # type: ignore[assignment]
            try:
                drained = env.drain_remaining_cyclists(max_extra_steps=2)
            finally:
                env_mod.collect_snapshot = real_collect  # type: ignore[assignment]

            # Handed-over AV collisions are split into av_cyclist vs av_motor audit counters:
            self.assertEqual(drained.drain_handed_over_av_cyclist, 1)
            self.assertEqual(drained.drain_handed_over_av_motor, 1)
            self.assertEqual(drained.cyclist_collisions, 0)
            self.assertFalse(drained.cyclist_collision_occurred)
            self.assertEqual(drained.collision_pair_counts["av_cyclist"], 0)
            self.assertEqual(drained.collision_pair_counts["av_hdv"], 0)
            self.assertEqual(drained.collision_pair_counts["av_av"], 0)
            # Non-AV HDV-cyclist drain collision is still tracked:
            self.assertEqual(drained.collision_pair_counts["hdv_cyclist"], 1)
            self.assertEqual(drained.total_collisions, 1)
            # Only involved cyclist is added to _collided_vehicles (conservative CycPass);
            # handed-over AVs (and their motor counterparty) are NOT added to _collided_vehicles:
            self.assertIn("bike_0", env._metrics_tracker._collided_vehicles)
            self.assertNotIn("av_0", env._metrics_tracker._collided_vehicles)
            self.assertNotIn("av_1", env._metrics_tracker._collided_vehicles)
            self.assertNotIn("hdv_0", env._metrics_tracker._collided_vehicles)
        finally:
            env.close()

    def test_major8_drain_split_occluded_idm_and_aggregate_metrics(self) -> None:
        import json
        import marl_decision.envs.av_cyclist_env as env_mod
        import scripts.run_baseline as rb

        cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"))
        cfg["scenario"]["max_steps"] = 2
        env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode="occluded_idm")
        try:
            env.reset(seed=2)
            while env.agents:
                _, _, terms, truncs, _ = env.step({aid: 0 for aid in env.agents})
                if all(terms[a] or truncs[a] for a in terms):
                    break

            real_collect = env_mod.collect_snapshot
            injected_step = {"n": 0}

            def _fake_collect(*args: Any, **kwargs: Any) -> SimSnapshot:
                snap = real_collect(*args, **kwargs)
                injected_step["n"] += 1
                if injected_step["n"] == 1:
                    snap.collisions = (
                        CollisionRecord("av_0", "bike_0", "passenger", "bicycle"),
                        CollisionRecord("av_1", "hdv_0", "passenger", "passenger"),
                        CollisionRecord("av_2", "av_3", "passenger", "passenger"),
                    )
                return snap

            env_mod.collect_snapshot = _fake_collect  # type: ignore[assignment]
            try:
                occ_drained = env.drain_remaining_cyclists(max_extra_steps=2)
            finally:
                env_mod.collect_snapshot = real_collect  # type: ignore[assignment]

            self.assertEqual(occ_drained.drain_handed_over_av_cyclist, 1)
            self.assertEqual(occ_drained.drain_handed_over_av_motor, 2)
            self.assertEqual(occ_drained.cyclist_collisions, 0)
            self.assertEqual(occ_drained.total_collisions, 0)
            self.assertIn("bike_0", env._metrics_tracker._collided_vehicles)
            self.assertNotIn("av_0", env._metrics_tracker._collided_vehicles)
            self.assertNotIn("av_1", env._metrics_tracker._collided_vehicles)
            self.assertNotIn("av_2", env._metrics_tracker._collided_vehicles)
            self.assertNotIn("av_3", env._metrics_tracker._collided_vehicles)

            rec_occ = occ_drained.to_dict()
            rec_occ["mean_av_return"] = 10.0
            rec_occ["num_avs"] = len(env.possible_agents)

            rec_rl = copy.deepcopy(rec_occ)
            rec_rl["drain_handed_over_av_cyclist"] = 1
            rec_rl["drain_handed_over_av_motor"] = 1

            rec_clean = copy.deepcopy(rec_occ)
            rec_clean["drain_handed_over_av_cyclist"] = 0
            rec_clean["drain_handed_over_av_motor"] = 0

            summary = rb.aggregate_metrics([rec_rl, rec_occ, rec_clean])
            self.assertEqual(summary["drain_handed_over_av_cyclist_total"], 2)
            self.assertEqual(summary["drain_handed_over_av_motor_total"], 3)
            self.assertEqual(summary["drain_handed_over_av_cyclist"]["count"], 3)
            self.assertAlmostEqual(summary["drain_handed_over_av_cyclist"]["mean"], 2.0 / 3.0, places=6)
            self.assertEqual(summary["drain_handed_over_av_cyclist"]["max"], 1.0)
            self.assertEqual(summary["drain_handed_over_av_motor"]["count"], 3)
            self.assertAlmostEqual(summary["drain_handed_over_av_motor"]["mean"], 1.0, places=6)
            self.assertEqual(summary["drain_handed_over_av_motor"]["max"], 2.0)
            # Summary JSON serialization stays valid
            payload = json.loads(json.dumps(summary))
            self.assertEqual(payload["drain_handed_over_av_cyclist_total"], 2)
            self.assertEqual(payload["drain_handed_over_av_motor_total"], 3)
        finally:
            env.close()

    def test_major9_collect_snapshot_caches_routes_and_skips_non_av_ego_queries(self) -> None:
        counts = {
            "getRoute": 0,
            "getVehicleClass": 0,
            "getLeader": 0,
            "getNextLinks": 0,
            "getDistance": 0,
            "getNextTLS": 0,
        }
        vclasses = {
            "av_0": "passenger",
            "bike_0": "bicycle",
            "hdv_0": "passenger",
            "hdv_1": "passenger",
        }

        class _Sim:
            def getTime(self) -> float:
                return 5.0

            def getDepartedIDList(self) -> tuple[str, ...]:
                return ()

            def getArrivedIDList(self) -> tuple[str, ...]:
                return ()

            def getCollisions(self) -> tuple[object, ...]:
                return ()

        class _Veh:
            def getIDList(self) -> tuple[str, ...]:
                return ("av_0", "bike_0", "hdv_0", "hdv_1")

            def getPosition(self, vid: str) -> tuple[float, float]:
                del vid
                return (10.0, 20.0)

            def getSpeed(self, vid: str) -> float:
                del vid
                return 4.0

            def getAngle(self, vid: str) -> float:
                del vid
                return 0.0

            def getAcceleration(self, vid: str) -> float:
                del vid
                return 0.5

            def getVehicleClass(self, vid: str) -> str:
                counts["getVehicleClass"] += 1
                return vclasses[vid]

            def getRoadID(self, vid: str) -> str:
                del vid
                return "e0"

            def getLaneID(self, vid: str) -> str:
                del vid
                return "e0_0"

            def getLaneIndex(self, vid: str) -> int:
                del vid
                return 0

            def getLanePosition(self, vid: str) -> float:
                del vid
                return 10.0

            def getDistance(self, vid: str) -> float:
                del vid
                counts["getDistance"] += 1
                return 10.0

            def getLength(self, vid: str) -> float:
                return 1.8 if vid == "bike_0" else 4.5

            def getWidth(self, vid: str) -> float:
                return 0.65 if vid == "bike_0" else 1.8

            def getMaxSpeed(self, vid: str) -> float:
                del vid
                return 13.89

            def getAllowedSpeed(self, vid: str) -> float:
                del vid
                return 13.89

            def getRoute(self, vid: str) -> tuple[str, ...]:
                del vid
                counts["getRoute"] += 1
                return ("e0", "e1")

            def getRouteIndex(self, vid: str) -> int:
                del vid
                return 0

            def getNextLinks(self, vid: str) -> tuple[tuple[object, ...], ...]:
                del vid
                counts["getNextLinks"] += 1
                return (("e1_0", True, False, False, "", "M", "l", 100.0),)

            def getLeader(self, vid: str, dist: float) -> tuple[str, float] | None:
                del vid, dist
                counts["getLeader"] += 1
                return ("hdv_0", 12.0)

            def getNextTLS(self, vid: str) -> tuple[tuple[object, ...], ...]:
                del vid
                counts["getNextTLS"] += 1
                return (("tls_0", 0, 18.0, "r"),)

        class _Lane:
            def getLength(self, lane_id: str) -> float:
                del lane_id
                return 100.0

        class _Edge:
            def getLaneNumber(self, road_id: str) -> int:
                del road_id
                return 2

        class _Conn:
            simulation = _Sim()
            vehicle = _Veh()
            lane = _Lane()
            edge = _Edge()
            trafficlight = None

        vclass_cache: dict[str, str] = {}
        route_cache: dict[str, tuple[str, ...]] = {}
        conn = _Conn()
        for _ in range(3):
            snap = collect_snapshot(
                conn,
                av_ids=("av_0",),
                vclass_cache=vclass_cache,
                route_cache=route_cache,
            )

        # Route & vClass queried ONLY once per unique vehicle across 3 substeps (4, not 12)
        self.assertEqual(counts["getRoute"], 4)
        self.assertEqual(counts["getVehicleClass"], 4)
        # Ego-only queries executed strictly for av_0 (3 calls across 3 substeps, 0 for non-AVs)
        self.assertEqual(counts["getLeader"], 3)
        self.assertEqual(counts["getNextLinks"], 3)
        self.assertEqual(counts["getDistance"], 3)
        # TLS queried only for av_0 + bike_0 (2 * 3 = 6 calls; skipped for both HDVs)
        self.assertEqual(counts["getNextTLS"], 6)

        self.assertEqual(snap.vehicles["av_0"].next_turn_intent, (1.0, 0.0, 0.0))
        self.assertEqual(snap.vehicles["bike_0"].next_turn_intent, (0.0, 1.0, 0.0))
        self.assertFalse(snap.vehicles["bike_0"].tls_is_green_or_none)
        for vid in vclasses:
            self.assertAlmostEqual(snap.vehicles[vid].remaining_distance, 190.0, places=6)

    @sumo_integration
    def test_major9_checkpoint_policy_batched_vs_single_agent_under_1e5(self) -> None:
        cfg = AlgoConfig(
            algo="mappo",
            use_recurrent=True,
            use_entity_attn=True,
            use_belief=True,
            belief_dim=18,
            use_shield=True,
            shield_ordered_projection=True,
            shield_hysteresis_steps=2,
            use_lagrangian=True,
        )
        agent_ids = [f"av_{i}" for i in range(11)]
        trainer = MAPPOTrainer(
            obs_dim=92,
            state_dim=228,
            num_actions=7,
            agent_ids=agent_ids,
            algo_cfg=cfg,
            seed=99,
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = trainer.save_checkpoint(Path(tmp) / "batch_eq.pt")
            pol_batch = CheckpointPolicy.from_path(ckpt_path, stochastic=False)
            pol_serial = CheckpointPolicy.from_path(ckpt_path, stochastic=False)

        pol_batch.reset(seed=0)
        pol_serial.reset(seed=0)
        rng = np.random.default_rng(1234)

        for step_idx in range(12):
            obs_dict: dict[str, np.ndarray] = {}
            info_dict: dict[str, dict[str, Any]] = {}
            for idx, aid in enumerate(agent_ids):
                # Mix inactive, newly active, and continuing agents with visible cyclists/vehicles
                active = not ((idx + step_idx) % 5 == 0)
                vec = rng.uniform(-0.5, 0.8, size=(92,)).astype(np.float32) if active else np.zeros((92,), dtype=np.float32)
                if active:
                    vec[0] = float(rng.uniform(0.0, 0.9))
                    vec[4] = float(rng.uniform(0.02, 0.4))
                    vec[5] = 1.0 if (idx % 3 == 0) else 0.0
                    vec[11] = 1.0 if (idx % 2 == 0) else 0.0  # cyclist vis_ratio
                    vec[16] = float(rng.uniform(0.15, 1.0))    # cyclist TTC
                    vec[47] = 1.0                              # occluder vehicle present
                mask = np.ones((7,), dtype=bool)
                if idx % 4 == 0:
                    mask[0] = False
                    mask[1] = False
                    mask[2] = False
                mask[5] = bool((idx + step_idx) % 2 == 0)
                obs_dict[aid] = vec
                info_dict[aid] = {"active": active, "action_mask": mask}

            # 1. Direct tensor-level probability & RNN equivalence (< 1e-5) on active batch
            act_ids = [a for a in agent_ids if info_dict[a]["active"]]
            obs_b = torch.as_tensor(
                np.stack([obs_dict[a] for a in act_ids], axis=0), dtype=torch.float32
            )
            rnn_b = torch.stack(
                [
                    pol_batch._rnn_states.get(a, pol_batch.policy.init_rnn_state(1)[0])
                    for a in act_ids
                ],
                dim=0,
            )
            mask_b = torch.as_tensor(
                np.stack([info_dict[a]["action_mask"] for a in act_ids], axis=0), dtype=torch.bool
            )
            with torch.no_grad():
                feat_b, next_rnn_b, bel_b, _ = pol_batch.policy.encode_actor_step(obs_b, rnn_b)
                logits_b, _, _, _ = pol_batch.policy.logits_from_features(
                    feat_b, bel_b, env_mask=mask_b
                )
                probs_b = torch.softmax(logits_b, dim=-1).numpy()

                for row_i, aid in enumerate(act_ids):
                    f_1, nr_1, bl_1, _ = pol_serial.policy.encode_actor_step(
                        obs_b[row_i : row_i + 1], rnn_b[row_i : row_i + 1]
                    )
                    lg_1, _, _, _ = pol_serial.policy.logits_from_features(
                        f_1, bl_1, env_mask=mask_b[row_i : row_i + 1]
                    )
                    pr_1 = torch.softmax(lg_1[0], dim=-1).numpy()
                    self.assertLess(float(np.max(np.abs(probs_b[row_i] - pr_1))), 1e-5)
                    self.assertLess(
                        float(torch.max(torch.abs(next_rnn_b[row_i] - nr_1[0])).item()), 1e-5
                    )

            # 2. End-to-end select_actions (batched) vs per-agent select_action (serial)
            acts_batch = pol_batch.select_actions(obs_dict, info_dict)
            acts_serial = {
                aid: pol_serial.select_action(
                    obs_dict[aid],
                    info_dict[aid]["action_mask"],
                    agent_id=aid,
                    active=info_dict[aid]["active"],
                )
                for aid in agent_ids
            }
            self.assertEqual(acts_batch, acts_serial)
            for aid in agent_ids:
                rnn_diff = float(
                    torch.max(
                        torch.abs(pol_batch._rnn_states[aid] - pol_serial._rnn_states[aid])
                    ).item()
                )
                self.assertLess(rnn_diff, 1e-5)

        self.assertEqual(pol_batch.get_episode_shield_stats(), pol_serial.get_episode_shield_stats())

    @sumo_integration
    def test_major6_major7_minor12_curriculum_and_logging_contracts(self) -> None:
        # Major #6: load_weights_only restores lagrangian_state value while resetting counters to 0
        cfg = AlgoConfig(use_belief=True, use_shield=True, use_lagrangian=True, lambda_max=3.0)
        src_trainer = MAPPOTrainer(
            obs_dim=92, state_dim=228, num_actions=7, agent_ids=["av_0"], algo_cfg=cfg, seed=1
        )
        src_trainer.lagrangian.value = 1.65
        src_trainer.total_env_steps = 50_000
        src_trainer.update_count = 25

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = src_trainer.save_checkpoint(Path(tmp) / "stage1.pt")
            dst_trainer = MAPPOTrainer(
                obs_dim=92, state_dim=228, num_actions=7, agent_ids=["av_0"], algo_cfg=cfg, seed=2
            )
            dst_trainer.load_weights_only(ckpt)
            self.assertAlmostEqual(dst_trainer.lagrangian.value, 1.65, places=6)
            self.assertEqual(dst_trainer.total_env_steps, 0)
            self.assertEqual(dst_trainer.update_count, 0)

            # Target stage with tighter lambda_max clamps restored dual variable cleanly
            cfg_tight = AlgoConfig(use_belief=True, use_shield=True, use_lagrangian=True, lambda_max=1.2)
            tight_trainer = MAPPOTrainer(
                obs_dim=92, state_dim=228, num_actions=7, agent_ids=["av_0"], algo_cfg=cfg_tight
            )
            tight_trainer.load_weights_only(ckpt)
            self.assertTrue(tight_trainer.lagrangian.enabled)
            self.assertAlmostEqual(tight_trainer.lagrangian.value, 1.2, places=6)

        # Major #7: run_v7_curriculum.sh isolates Screening (seed>=1000 -> eval 2000) vs Confirmation (seed<1000 -> eval 0)
        env_dry = {**os.environ, "DRY_RUN": "1"}
        res_scr = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "run_v7_curriculum.sh"), "1000"],
            env=env_dry,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--seed 2000", res_scr.stdout)
        self.assertNotIn("--seed 0 ", res_scr.stdout)

        res_conf = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "run_v7_curriculum.sh"), "0"],
            env=env_dry,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--seed 0", res_conf.stdout)

        res_ovr = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "run_v7_curriculum.sh"), "0"],
            env={**env_dry, "EVAL_SEED": "2050"},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--seed 2050", res_ovr.stdout)

        # Minor #12b: run_baseline XAI export excludes _collect_xai_context from mean_inference_ms
        import scripts.run_baseline as rb_mod

        env_cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"))
        env_cfg["scenario"]["max_steps"] = 3
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = src_trainer.save_checkpoint(Path(tmp) / "xai_smoke.pt")
            xai_json = Path(tmp) / "xai_out.json"
            orig_ctx = rb_mod._collect_xai_context

            def _slow_xai_ctx(*args: Any, **kwargs: Any) -> dict[str, Any]:
                time.sleep(0.015)  # 15ms per active AV (~60-150ms/step if mistakenly timed!)
                return orig_ctx(*args, **kwargs)

            rb_mod._collect_xai_context = _slow_xai_ctx  # type: ignore[assignment]
            try:
                recs, _ = rb_mod.evaluate_baseline(
                    env_config=env_cfg,
                    policy_name="checkpoint",
                    episodes=1,
                    seed=2000,
                    backend="libsumo",
                    checkpoint_path=ckpt,
                    export_xai_path=xai_json,
                    xai_max_frames=10,
                    verbose=False,
                    show_progress=False,
                )
            finally:
                rb_mod._collect_xai_context = orig_ctx  # type: ignore[assignment]

            self.assertTrue(xai_json.exists())
            # Pure policy inference per step is < 10ms, whereas _slow_xai_ctx slept >= 45ms/step
            self.assertLess(float(recs[0]["mean_inference_ms"]), 15.0)

        # Minor #12a: train.py preserves extra["metrics"] on latest.pt at loop completion
        from scripts.train import train as run_train

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "train_extra_smoke"
            latest_pt = run_train(
                [
                    "--env-config",
                    str(REPO_ROOT / "configs" / "env" / "utbm_easy_v2.yaml"),
                    "--algo-config",
                    str(REPO_ROOT / "configs" / "algo" / "mappo.yaml"),
                    "--backend",
                    "libsumo",
                    "--rollout-steps",
                    "8",
                    "--total-timesteps",
                    "8",
                    "--eval-episodes",
                    "0",
                    "--threads",
                    "1",
                    "--no-progress",
                    "--run-dir",
                    str(run_dir),
                ]
            )
            saved = torch.load(str(latest_pt), map_location="cpu", weights_only=False)
            self.assertIn("extra", saved)
            self.assertIn("metrics", saved["extra"])
            self.assertEqual(int(saved["extra"]["metrics"]["update"]), 1)


if __name__ == "__main__":
    unittest.main()
