"""Stage S0 verification suite for MDP v2 visibility, 92-dim obs, 24d/18d polar belief, SE(2) invariance, latency, v1-vs-v2 parity, and OccludedIDMPolicy."""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import time
import unittest

import numpy as np
from tests.test_utils import sumo_integration

from marl_decision.baselines.idm_policy import IDMPolicy
from marl_decision.baselines.occluded_idm_policy import OccludedIDMPolicy
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import (
    ObservationBuilder,
    ObservationConfig,
    SimSnapshot,
    VehicleState,
    _clamp,
)
from marl_decision.envs.visibility import (
    POLAR_BELIEF_DIM,
    POLAR_BELIEF_DIM_18,
    POLAR_BELIEF_DIM_24,
    compute_cyclist_visibility,
    compute_cyclist_visibility_prepared,
    compute_polar_hidden_belief_target,
    cyclist_obb_sample_points,
    get_polar_region_masks,
    polar_bin_index,
    prepare_occluders,
    segment_intersects_obb,
)
from marl_decision.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_vehicle(
    veh_id: str,
    *,
    x: float,
    y: float,
    speed: float = 5.0,
    angle_deg: float = 0.0,
    accel: float = 0.0,
    vclass: str = "passenger",
    is_av: bool = False,
    length: float = 4.5,
    width: float = 1.8,
) -> VehicleState:
    return VehicleState(
        veh_id=veh_id,
        x=x,
        y=y,
        speed=speed,
        angle_deg=angle_deg,
        accel=accel,
        vclass=vclass,
        is_av=is_av,
        length=length,
        width=width,
    )


def _reference_cyclist_visibility(
    ego: VehicleState,
    cyc: VehicleState,
    vehicles: dict[str, VehicleState],
    *,
    perception_range: float = 60.0,
    min_vis_ratio: float = 0.30,
    num_rays: int = 5,
) -> tuple[bool, int, int]:
    """Slow, independent reference for the pre-optimization LOS semantics."""
    dist = math.hypot(float(cyc.x) - float(ego.x), float(cyc.y) - float(ego.y))
    if dist > float(perception_range):
        return False, 0, num_rays

    sample_points = cyclist_obb_sample_points(cyc, num_rays=num_rays)
    occluders = [
        v
        for v in vehicles.values()
        if v.veh_id not in (ego.veh_id, cyc.veh_id) and v.vclass != "bicycle"
    ]
    clear_rays = 0
    for px, py in sample_points:
        if not any(
            segment_intersects_obb((ego.x, ego.y), (px, py), occ) for occ in occluders
        ):
            clear_rays += 1
    total = max(len(sample_points), 1)
    return (float(clear_rays) / float(total)) >= float(min_vis_ratio), clear_rays, total


def _se2_transform_snapshot(
    snap: SimSnapshot,
    *,
    rot_ccw_deg: float,
    dx_shift: float,
    dy_shift: float,
) -> SimSnapshot:
    """Apply a rigid 2D translation + rotation to every vehicle in ``snap``.

    Since SUMO ``angle_deg`` increases clockwise from +y, a counterclockwise world rotation
    by ``rot_ccw_deg`` decreases ``angle_deg`` by ``rot_ccw_deg``.
    """
    theta = math.radians(rot_ccw_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    new_vehicles: dict[str, VehicleState] = {}
    for vid, v in snap.vehicles.items():
        nx = c * v.x - s * v.y + dx_shift
        ny = s * v.x + c * v.y + dy_shift
        new_angle = (v.angle_deg - rot_ccw_deg) % 360.0
        new_vehicles[vid] = VehicleState(
            veh_id=v.veh_id,
            x=nx,
            y=ny,
            speed=v.speed,
            angle_deg=new_angle,
            accel=v.accel,
            vclass=v.vclass,
            is_av=v.is_av,
            road_id=v.road_id,
            lane_id=v.lane_id,
            lane_index=v.lane_index,
            num_lanes=v.num_lanes,
            lane_pos=v.lane_pos,
            lane_length=v.lane_length,
            route_progress=v.route_progress,
            distance_traveled=v.distance_traveled,
            dist_to_junction=v.dist_to_junction,
            is_in_junction=v.is_in_junction,
            tls_dist=v.tls_dist,
            tls_state=v.tls_state,
            tls_is_green_or_none=v.tls_is_green_or_none,
            length=v.length,
            width=v.width,
            max_speed=v.max_speed,
            remaining_distance=v.remaining_distance,
            next_turn_intent=v.next_turn_intent,
            leader_gap=v.leader_gap,
            allowed_speed=v.allowed_speed,
        )
    return SimSnapshot(sim_time=snap.sim_time, vehicles=new_vehicles, tls_states=snap.tls_states)


class TestMDPV2Spec(unittest.TestCase):
    def test_v1_v2_config_dimensions_and_backward_compat(self) -> None:
        for name in ("utbm_easy", "utbm_medium", "utbm_hard"):
            cfg_v1 = load_config(REPO_ROOT / "configs" / "env" / f"{name}.yaml")
            obs_cfg_v1 = ObservationConfig.from_dict(
                cfg_v1["observation"],
                max_speed=float(cfg_v1["action"]["max_speed"]),
            )
            builder_v1 = ObservationBuilder(obs_cfg_v1)
            self.assertFalse(obs_cfg_v1.cyclist_los_occlusion)
            self.assertFalse(obs_cfg_v1.include_neighbor_heading_accel)
            self.assertEqual(builder_v1.obs_dim, 53)
            self.assertEqual(builder_v1.state_dim, 228)

            cfg_v2 = load_config(REPO_ROOT / "configs" / "env" / f"{name}_v2.yaml")
            obs_cfg_v2 = ObservationConfig.from_dict(
                cfg_v2["observation"],
                max_speed=float(cfg_v2["action"]["max_speed"]),
            )
            builder_v2 = ObservationBuilder(obs_cfg_v2)
            self.assertTrue(obs_cfg_v2.cyclist_los_occlusion)
            self.assertTrue(obs_cfg_v2.include_neighbor_heading_accel)
            self.assertAlmostEqual(obs_cfg_v2.los_min_vis_ratio, 0.30)
            self.assertEqual(obs_cfg_v2.los_num_rays, 5)
            self.assertEqual(obs_cfg_v2.max_cyclists, 4)
            self.assertEqual(obs_cfg_v2.max_vehicles, 5)
            self.assertEqual(builder_v2.obs_dim, 92)
            self.assertEqual(builder_v2.state_dim, 228)

    def test_5ray_obb_visibility_ratio_threshold_and_1ray_sensitivity(self) -> None:
        ego = _make_vehicle("av_0", x=0.0, y=0.0, angle_deg=0.0, is_av=True)
        cyc = _make_vehicle(
            "bike_0",
            x=0.0,
            y=25.0,
            speed=4.0,
            angle_deg=90.0,
            vclass="bicycle",
            length=1.8,
            width=0.65,
        )

        # 1. Unobstructed: 5/5 rays clear -> vis_ratio = 1.0
        vis_clear = compute_cyclist_visibility(ego, cyc, {})
        self.assertTrue(vis_clear.visible)
        self.assertEqual(vis_clear.visible_rays, 5)
        self.assertAlmostEqual(vis_clear.vis_ratio, 1.0)
        self.assertIsNone(vis_clear.primary_occluder_id)

        # 2. Wide truck sideways across y=12 blocks all 5 rays -> vis_ratio = 0.0
        truck = _make_vehicle(
            "truck_0",
            x=0.0,
            y=12.0,
            angle_deg=90.0,
            length=8.0,
            width=2.5,
        )
        self.assertTrue(segment_intersects_obb((0.0, 0.0), (0.0, 25.0), truck))
        vis_blocked = compute_cyclist_visibility(ego, cyc, {"truck_0": truck})
        self.assertFalse(vis_blocked.visible)
        self.assertEqual(vis_blocked.visible_rays, 0)
        self.assertAlmostEqual(vis_blocked.vis_ratio, 0.0)
        self.assertEqual(vis_blocked.primary_occluder_id, "truck_0")

        # 3. Partially offset car blocking left side (e.g., 2 or 3 rays blocked -> vis_ratio >= 0.40)
        partial_car = _make_vehicle(
            "hdv_partial",
            x=-0.9,
            y=18.0,
            angle_deg=0.0,
            length=4.0,
            width=1.8,
        )
        vis_partial = compute_cyclist_visibility(ego, cyc, {"hdv_partial": partial_car})
        self.assertTrue(vis_partial.visible)
        self.assertGreaterEqual(vis_partial.visible_rays, 2)
        self.assertLess(vis_partial.visible_rays, 5)

        # 4. Single-corner grazing (1/5 rays clear -> vis_ratio = 0.20 < 0.30 -> OCCLUDED at default, VISIBLE at 0.20)
        # Box spans x in [-1.125, +0.875], y in [24.2, 24.8]:
        # - blocks center, both left corners, and top-right (+0.9, 25.325 -> enters y=24.2 at x=+0.860)
        # - misses bottom-right (+0.9, 24.675 -> enters y=24.2 at x=+0.883 > +0.875) -> exactly 1/5 clear!
        grazing_blocker = _make_vehicle(
            "hdv_graze",
            x=-0.125,
            y=24.5,
            angle_deg=90.0,
            length=2.0,
            width=0.6,
        )
        v_def = compute_cyclist_visibility(ego, cyc, {"hdv_graze": grazing_blocker}, min_vis_ratio=0.30)
        self.assertEqual(v_def.visible_rays, 1)
        self.assertAlmostEqual(v_def.vis_ratio, 0.2)
        self.assertFalse(v_def.visible)
        v_020 = compute_cyclist_visibility(ego, cyc, {"hdv_graze": grazing_blocker}, min_vis_ratio=0.20)
        self.assertTrue(v_020.visible)

        # 5. 1-ray center sensitivity mode
        vis_1ray = compute_cyclist_visibility(ego, cyc, {"truck_0": truck}, num_rays=1)
        self.assertFalse(vis_1ray.visible)
        self.assertEqual(vis_1ray.total_rays, 1)

        # 6. Another bicycle never occludes a cyclist
        other_bike = _make_vehicle(
            "bike_1",
            x=0.0,
            y=12.0,
            angle_deg=90.0,
            vclass="bicycle",
            length=5.0,
            width=2.0,
        )
        vis_by_bike = compute_cyclist_visibility(ego, cyc, {"bike_1": other_bike})
        self.assertTrue(vis_by_bike.visible)
        self.assertEqual(vis_by_bike.visible_rays, 5)

        # 7. Beyond perception range
        far_cyc = _make_vehicle("bike_far", x=0.0, y=61.0, vclass="bicycle", length=1.8, width=0.65)
        vis_far = compute_cyclist_visibility(ego, far_cyc, {}, perception_range=60.0)
        self.assertFalse(vis_far.visible)
        self.assertEqual(vis_far.visible_rays, 0)

    def test_zero_label_leakage_fractional_vis_ratio_and_se2_invariance(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs" / "env" / "utbm_hard_v2.yaml")
        builder = ObservationBuilder(
            ObservationConfig.from_dict(cfg_v2["observation"], max_speed=float(cfg_v2["action"]["max_speed"]))
        )
        ego = _make_vehicle("av_0", x=10.0, y=20.0, speed=7.0, angle_deg=30.0, is_av=True)
        rad = math.radians(30.0)
        fx, fy = math.sin(rad), math.cos(rad)
        lx, ly = -fy, fx

        blocker = _make_vehicle(
            "hdv_block",
            x=ego.x + 12.0 * fx,
            y=ego.y + 12.0 * fy,
            speed=2.0,
            accel=-3.0,
            angle_deg=120.0,
            length=7.0,
            width=2.4,
        )
        cyc_a = _make_vehicle(
            "bike_occ",
            x=ego.x + 25.0 * fx,
            y=ego.y + 25.0 * fy,
            speed=4.5,
            angle_deg=120.0,
            vclass="bicycle",
            length=1.8,
            width=0.65,
        )
        cyc_b = _make_vehicle(
            "bike_occ",
            x=ego.x + 27.0 * fx,
            y=ego.y + 27.0 * fy,
            speed=7.2,
            accel=1.8,
            angle_deg=295.0,
            vclass="bicycle",
            length=1.8,
            width=0.65,
        )
        # Partially occluded visible cyclist on the right-front to test fractional vis_ratio in obs[11]
        partial_occ = _make_vehicle(
            "hdv_part",
            x=ego.x - 10.0 * fx + 15.0 * lx,  # out of rear/left path
            y=ego.y - 10.0 * fy + 15.0 * ly,
            speed=3.0,
        )
        vis_cyc = _make_vehicle(
            "bike_vis",
            x=ego.x + 20.0 * lx,  # 20m directly to ego's left
            y=ego.y + 20.0 * ly,
            speed=3.5,
            accel=0.5,
            angle_deg=30.0,
            vclass="bicycle",
            length=1.8,
            width=0.65,
        )
        part_side = _make_vehicle(
            "hdv_side",
            x=ego.x + 12.0 * lx - 1.1 * fx,
            y=ego.y + 12.0 * ly - 1.1 * fy,
            angle_deg=120.0,
            length=4.0,
            width=1.8,
        )

        snap_a = SimSnapshot(sim_time=10.0, vehicles={"av_0": ego, "hdv_block": blocker, "bike_occ": cyc_a})
        snap_b = SimSnapshot(sim_time=10.0, vehicles={"av_0": ego, "hdv_block": blocker, "bike_occ": cyc_b})

        obs_a = builder.build_obs(snap_a, "av_0")
        obs_b = builder.build_obs(snap_b, "av_0")
        self.assertEqual(obs_a.shape, (92,))
        self.assertTrue(np.all(obs_a[11:47] == 0.0))
        self.assertTrue(np.array_equal(obs_a, obs_b))

        state_a = builder.build_state(snap_a, zone_center_xy=(10.0, 20.0))
        state_b = builder.build_state(snap_b, zone_center_xy=(10.0, 20.0))
        self.assertEqual(state_a.shape, (228,))
        self.assertFalse(np.allclose(state_a, state_b))

        # SE(2) invariance on mixed visible (including partial vis_ratio) + occluded snapshot
        snap_mix = SimSnapshot(
            sim_time=10.0,
            vehicles={
                "av_0": ego,
                "hdv_block": blocker,
                "hdv_part": partial_occ,
                "hdv_side": part_side,
                "bike_occ": cyc_a,
                "bike_vis": vis_cyc,
            },
        )
        snap_rot = _se2_transform_snapshot(snap_mix, rot_ccw_deg=137.3, dx_shift=412.5, dy_shift=-189.2)
        obs_mix = builder.build_obs(snap_mix, "av_0")
        obs_rot = builder.build_obs(snap_rot, "av_0")
        # Verify fractional or full vis_ratio is stored in slot 0 and preserved under SE(2)
        self.assertGreaterEqual(float(obs_mix[11]), 0.4)
        self.assertLess(float(np.max(np.abs(obs_mix - obs_rot))), 1e-5)

        bel24_mix = compute_polar_hidden_belief_target(snap_mix, "av_0", grid_dim=24)
        bel24_rot = compute_polar_hidden_belief_target(snap_rot, "av_0", grid_dim=24)
        bel18_mix = compute_polar_hidden_belief_target(snap_mix, "av_0", grid_dim=18)
        bel18_rot = compute_polar_hidden_belief_target(snap_rot, "av_0", grid_dim=18)
        self.assertEqual(bel24_mix.shape, (POLAR_BELIEF_DIM_24,))
        self.assertEqual(bel18_mix.shape, (POLAR_BELIEF_DIM_18,))
        self.assertTrue(np.array_equal(bel24_mix, bel24_rot))
        self.assertTrue(np.array_equal(bel18_mix, bel18_rot))

    def test_polar_hidden_belief_24d_18d_and_region_masks(self) -> None:
        # 24d sector mapping
        self.assertEqual(polar_bin_index(10.0, 0.0, grid_dim=24), 0)
        self.assertEqual(polar_bin_index(20.0, 20.0, grid_dim=24), 8 + 1)
        self.assertEqual(polar_bin_index(0.0, 40.0, grid_dim=24), 16 + 2)
        self.assertEqual(polar_bin_index(-5.0, 0.0, grid_dim=24), 4)
        self.assertEqual(polar_bin_index(0.0, -5.0, grid_dim=24), 6)
        self.assertIsNone(polar_bin_index(61.0, 0.0, grid_dim=24))

        # 18d actionable grid: keeps Front(0), FL(1), L(2), RR(5->3), R(6->4), FR(7->5); drops RL(3) & Rear(4)
        self.assertEqual(polar_bin_index(10.0, 0.0, grid_dim=18), 0)
        self.assertEqual(polar_bin_index(0.0, -5.0, grid_dim=18), 4)  # sector8=6 -> local=4
        self.assertEqual(polar_bin_index(-15.0, -15.0, grid_dim=18), 6 + 3)  # hypot=21.21 -> ring 1, rear-right -> 6*1+3=9
        self.assertIsNone(polar_bin_index(-5.0, 0.0, grid_dim=18))  # pure rear dropped
        self.assertIsNone(polar_bin_index(-10.0, 10.0, grid_dim=18))  # rear-left dropped

        # Verify region masks strictly partition 24d and 18d grids
        for dim in (24, 18):
            masks = get_polar_region_masks(dim)
            stacked = np.stack(list(masks.values()), axis=0)
            self.assertEqual(stacked.shape[1], dim)
            self.assertTrue(np.all(stacked.sum(axis=0) == 1))

        ego = _make_vehicle("av_0", x=0.0, y=0.0, angle_deg=0.0, is_av=True)
        blocker_f = _make_vehicle("occ_f", x=0.0, y=10.0, angle_deg=90.0, length=7.0, width=2.4)
        blocker_b = _make_vehicle("occ_b", x=0.0, y=-10.0, angle_deg=90.0, length=7.0, width=2.4)
        cyc_f = _make_vehicle("b_f", x=0.0, y=22.0, angle_deg=90.0, vclass="bicycle", length=1.8, width=0.65)
        cyc_b = _make_vehicle("b_b", x=0.0, y=-22.0, angle_deg=90.0, vclass="bicycle", length=1.8, width=0.65)
        snap = SimSnapshot(
            sim_time=1.0,
            vehicles={"av_0": ego, "occ_f": blocker_f, "occ_b": blocker_b, "b_f": cyc_f, "b_b": cyc_b},
        )
        b24 = compute_polar_hidden_belief_target(snap, "av_0", grid_dim=24)
        b18 = compute_polar_hidden_belief_target(snap, "av_0", grid_dim=18)
        self.assertEqual(float(b24.sum()), 2.0)  # both front (8) and rear (12) occluded
        self.assertEqual(float(b24[8]), 1.0)
        self.assertEqual(float(b24[12]), 1.0)
        self.assertEqual(float(b18.sum()), 1.0)  # only front actionable bin (6) kept in 18d
        self.assertEqual(float(b18[6]), 1.0)

        # Default polar dimension must match Gate G2 selected 18d grid
        self.assertEqual(POLAR_BELIEF_DIM, 18)
        self.assertEqual(get_polar_region_masks()["front_near"].shape, (18,))
        self.assertEqual(compute_polar_hidden_belief_target(snap, "av_0").shape, (18,))

    def test_prepared_visibility_matches_independent_reference(self) -> None:
        rng = np.random.default_rng(17)
        for _ in range(2):
            vehicles: dict[str, VehicleState] = {}
            for i in range(11):
                vehicles[f"av_{i}"] = _make_vehicle(
                    f"av_{i}",
                    x=float(rng.uniform(-45, 45)),
                    y=float(rng.uniform(-45, 45)),
                    angle_deg=float(rng.uniform(0, 360)),
                    is_av=True,
                )
            for i in range(6):
                vehicles[f"bike_{i}"] = _make_vehicle(
                    f"bike_{i}",
                    x=float(rng.uniform(-45, 45)),
                    y=float(rng.uniform(-45, 45)),
                    angle_deg=float(rng.uniform(0, 360)),
                    vclass="bicycle",
                    length=1.8,
                    width=0.65,
                )
            for i in range(19):
                vehicles[f"hdv_{i}"] = _make_vehicle(
                    f"hdv_{i}",
                    x=float(rng.uniform(-45, 45)),
                    y=float(rng.uniform(-45, 45)),
                    angle_deg=float(rng.uniform(0, 360)),
                )
            prepared = prepare_occluders(vehicles.values(), cyclist_vclass="bicycle")
            for av_id in (f"av_{i}" for i in range(11)):
                for bike_id in (f"bike_{i}" for i in range(6)):
                    ego = vehicles[av_id]
                    cyc = vehicles[bike_id]
                    expected_visible, expected_rays, expected_total = (
                        _reference_cyclist_visibility(ego, cyc, vehicles)
                    )
                    fast = compute_cyclist_visibility_prepared(ego, cyc, prepared)
                    self.assertEqual(fast.total_rays, expected_total)
                    self.assertEqual(fast.visible_rays, expected_rays)
                    self.assertEqual(fast.visible, expected_visible)
                    wrapper = compute_cyclist_visibility(ego, cyc, vehicles)
                    self.assertEqual(wrapper.visible_rays, expected_rays)
                    self.assertEqual(wrapper.visible, expected_visible)

    def test_scalar_clamp_matches_numpy_clip(self) -> None:
        for lo, hi in ((0.0, 1.0), (-1.0, 1.0), (0.0, 1.5), (-3.5, 2.0)):
            for value in (
                float("nan"),
                float("-inf"),
                -1.0e9,
                -3.5,
                -1.0,
                0.0,
                0.5,
                1.0,
                2.0,
                float("inf"),
            ):
                expected = float(np.clip(value, lo, hi))
                actual = _clamp(value, lo, hi)
                if math.isnan(expected):
                    self.assertTrue(math.isnan(actual))
                else:
                    self.assertEqual(actual, expected)

    @sumo_integration
    def test_hard_density_visibility_and_obs_latency(self) -> None:
        cfg_v2 = load_config(REPO_ROOT / "configs" / "env" / "utbm_hard_v2.yaml")
        builder = ObservationBuilder(
            ObservationConfig.from_dict(cfg_v2["observation"], max_speed=float(cfg_v2["action"]["max_speed"]))
        )
        rng = np.random.default_rng(7)
        vehicles: dict[str, VehicleState] = {}
        for i in range(11):
            vehicles[f"av_{i}"] = _make_vehicle(
                f"av_{i}",
                x=float(rng.uniform(-40, 40)),
                y=float(rng.uniform(-40, 40)),
                angle_deg=float(rng.uniform(0, 360)),
                is_av=True,
            )
        for i in range(6):
            vehicles[f"bike_{i}"] = _make_vehicle(
                f"bike_{i}",
                x=float(rng.uniform(-40, 40)),
                y=float(rng.uniform(-40, 40)),
                angle_deg=float(rng.uniform(0, 360)),
                vclass="bicycle",
                length=1.8,
                width=0.65,
            )
        for i in range(19):
            vehicles[f"hdv_{i}"] = _make_vehicle(
                f"hdv_{i}",
                x=float(rng.uniform(-40, 40)),
                y=float(rng.uniform(-40, 40)),
                angle_deg=float(rng.uniform(0, 360)),
            )
        snap = SimSnapshot(sim_time=12.0, vehicles=vehicles)

        all_obs = builder.build_all_obs(snap, snap.av_ids)
        for aid in snap.av_ids:
            self.assertTrue(np.array_equal(all_obs[aid], builder.build_obs(snap, aid)))

        t0 = time.perf_counter()
        for _ in range(200):
            builder.build_all_obs(snap, snap.av_ids)
        obs_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
        obs_limit = float(os.environ.get("MARL_OBS_LATENCY_LIMIT_MS", "5.0"))
        self.assertLess(
            obs_ms, obs_limit, f"Per-step v2 build_all_obs took {obs_ms:.3f} ms (>= {obs_limit:.1f} ms)"
        )

        t0 = time.perf_counter()
        for _ in range(200):
            builder.build_all_obs(snap, snap.av_ids)
            prep = prepare_occluders(snap.vehicles.values(), cyclist_vclass="bicycle")
            for aid in snap.av_ids:
                compute_polar_hidden_belief_target(snap, aid, grid_dim=24, prepared_occluders=prep)
        both_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
        both_limit = float(os.environ.get("MARL_OBS_BELIEF_LATENCY_LIMIT_MS", "8.0"))
        self.assertLess(
            both_ms, both_limit, f"Per-step v2 obs+belief took {both_ms:.3f} ms (>= {both_limit:.1f} ms)"
        )

    @sumo_integration
    def test_live_sumo_v1_vs_v2_idm_exact_parity_and_occluded_idm(self) -> None:
        cfg_v1 = load_config(REPO_ROOT / "configs" / "env" / "utbm_hard.yaml")
        cfg_v2 = load_config(REPO_ROOT / "configs" / "env" / "utbm_hard_v2.yaml")
        cfg_v2_unocc = copy.deepcopy(cfg_v2)
        cfg_v2_unocc["observation"]["cyclist_los_occlusion"] = False
        # This test isolates the v1/v2 observation contract: keep the route pool
        # identical so only the 53-vs-92 obs semantics vary.
        for cfg in (cfg_v1, cfg_v2, cfg_v2_unocc):
            cfg.setdefault("scenario", {})["cyclist_route_policy"] = "balanced_legacy"
        idm = IDMPolicy()
        occ_idm = OccludedIDMPolicy()

        def run_short(cfg: dict, policy: IDMPolicy, mode: str, n_steps: int = 150) -> tuple[list[tuple], list[np.ndarray], int, int]:
            env = AVCyclistParallelEnv(cfg, backend="libsumo", control_mode=mode, gui=False, repo_root=REPO_ROOT)
            try:
                rows: list[tuple] = []
                states: list[np.ndarray] = []
                dropped_obs_events = 0
                for seed in (0, 1, 2):
                    obs, infos = env.reset(seed=seed)
                    if seed == 0:
                        first_dim = next(iter(obs.values())).shape[0]
                    for step_idx in range(n_steps):
                        actions = {
                            aid: policy.select_action(obs[aid], infos[aid].get("action_mask"))
                            for aid in env.agents
                        }
                        obs, _, terms, _, infos = env.step(actions)
                        snap = env._last_snapshot
                        if snap is not None and env.obs_config.cyclist_los_occlusion:
                            for aid in env.agents:
                                ego = snap.vehicles.get(aid)
                                if ego is None:
                                    continue
                                total_in_range = sum(
                                    1
                                    for v in snap.vehicles.values()
                                    if v.vclass == "bicycle"
                                    and math.hypot(v.x - ego.x, v.y - ego.y) <= env.obs_config.perception_range
                                )
                                slots = sum(1 for k in range(env.obs_config.max_cyclists) if obs[aid][11 + k * 9] > 0.05)
                                if total_in_range > slots and total_in_range <= env.obs_config.max_cyclists:
                                    dropped_obs_events += 1
                        if step_idx in (30, 80) and seed == 0:
                            states.append(env.state().copy())
                        if all(terms.values()):
                            break
                    m = env.get_episode_metrics()
                    rows.append(
                        (
                            seed,
                            first_dim,
                            env._step_count,
                            m.total_substeps,
                            m.total_collisions,
                            m.cyclist_collisions,
                            round(m.av_passing_rate, 6),
                            round(m.cyclist_passing_rate, 6),
                        )
                    )
                return rows, states, dropped_obs_events, env._occluded_idm_blind_substeps
            finally:
                env.close()

        rows_v1, states_v1, _, _ = run_short(cfg_v1, idm, "idm")
        rows_v2, states_v2, dropped_v2, _ = run_short(cfg_v2, idm, "idm")
        rows_occ_oracle, _, _, blind_oracle = run_short(cfg_v2_unocc, occ_idm, "occluded_idm")
        rows_occ_live, _, _, blind_live = run_short(cfg_v2, occ_idm, "occluded_idm")

        self.assertEqual(rows_v1[0][1], 53)
        self.assertEqual(rows_v2[0][1], 92)
        for r1, r2, ro in zip(rows_v1, rows_v2, rows_occ_oracle):
            self.assertEqual((r1[0], r1[2:]), (r2[0], r2[2:]))
            self.assertEqual((r1[0], r1[2:]), (ro[0], ro[2:]))
        for s1, s2 in zip(states_v1, states_v2):
            self.assertTrue(np.allclose(s1, s2, atol=1e-6))
        self.assertGreater(dropped_v2, 0)
        self.assertEqual(blind_oracle, 0)
        self.assertEqual(len(rows_occ_live), 3)
        self.assertGreaterEqual(blind_live, 0)


if __name__ == "__main__":
    unittest.main()
