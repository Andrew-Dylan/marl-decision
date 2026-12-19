"""M2 regression checks. Frozen-policy rollouts only, no optimizer updates."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.ppo import MAPPOTrainer
from marl_decision.algos.shield.m2 import resolve_support
from marl_decision.algos.shield.projection import apply_action_mask_and_projection, complete_project_logits
from marl_decision.envs.actuator import MotorLimits, SpeedCommand, stopping_cap, stopping_distance
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.observation import SimSnapshot
from marl_decision.envs.preview import (
    Candidate, Window, Zone, assess, cyclist_leaders, following_margin, lane_sweep_clear,
    parallel_through_links, planned_links, preview_actions, preview_commands,
)
from marl_decision.envs.static_row import build_static_junction_row_table
from marl_decision.envs.vec_env import SubprocAVCyclistVecEnv
from marl_decision.utils.config import load_config
from tests.test_fix_occ_corridor_stationary_ttc import _make_ego, _make_other, _motor_cap
from tests.test_row_features import _RouteTrapCyclist
from tests.test_utils import sumo_integration

CFG = Path(__file__).resolve().parents[1] / "configs/env/south_9a_m2.yaml"


def _cmd(speed):
    return SpeedCommand(speed, speed, 14., 0., 14., 0.)


class TestPreview(unittest.TestCase):
    def setUp(self):
        self.env = AVCyclistParallelEnv(load_config(CFG), backend="libsumo")
        self.addCleanup(self.env.close)
        self.cfg = self.env.m2

    def test_discrete_stop_and_delay(self):
        for d in (0, .001, .045, .18, 2, 10, 20, 45):
            v = stopping_cap(d, 4.5, .1)
            dist = 0.
            while v > 0:
                dist += v * .1
                v -= .45
            self.assertAlmostEqual(dist, d)
        self.assertAlmostEqual(stopping_distance(10, 4.5, .1, .3) - stopping_distance(10, 4.5, .1), 3.)

    def test_reachable_and_infeasible_each_substep(self):
        ego = _make_ego(speed=10.)
        commands = preview_commands(self.env.actuator, ego, "accel", 1., 6., 8., 2)
        for i, c in enumerate(commands):
            self.assertFalse(c.feasible)
            self.assertAlmostEqual(c.speed, 10 - .45 * (i + 1))
            self.assertAlmostEqual(c.residual, c.speed - 6.)
        self.assertTrue(assess(self.cfg, .1, commands, None).blocked)
        self.assertEqual(self.env._prev_cmd_accel, {})
        released = preview_commands(self.env.actuator, ego, "strong_accel", 4., 13., None, 2)
        self.assertLessEqual(released[-1].speed, 10.5)
        self.assertTrue(all(c.feasible for c in released))

    def test_following_target_and_true_infeasibility_are_separate(self):
        car = _make_ego(speed=13.89)
        limits = MotorLimits(13.89, "follow", "lead", comfort=12.265)
        cmds = preview_commands(self.env.actuator, car, "keep", None, 13.89, limits, 2)
        self.assertAlmostEqual(cmds[0].speed, 13.71)
        self.assertAlmostEqual(cmds[1].speed, 13.53)
        self.assertAlmostEqual(cmds[0].profile_shortfall, 13.71 - 12.265)
        limits.restrict(13.685, "follow", "lead")
        c = self.env.actuator.step(car, "keep", None, 13.89, limits)
        self.assertAlmostEqual(c.speed, 13.685)
        self.assertAlmostEqual(c.profile_shortfall, 13.685 - 12.265)
        self.assertEqual(c.profile_source, "follow_comfort")
        self.assertTrue(c.feasible)
        limits.restrict(11., "follow", "lead")
        hard = self.env.actuator.step(car, "yield_stop", None, 13.89, limits)
        self.assertFalse(hard.feasible)
        self.assertAlmostEqual(hard.speed, 13.44)
        self.assertAlmostEqual(hard.residual, 2.44)
        self.assertEqual(hard.other_id, "lead")

    def test_signal_glide_preserves_braking_and_unreachable_stop(self):
        car = replace(_make_ego(speed=6.811), tls_state="y", tls_dist=8.62, tls_is_green_or_none=False)
        glide = self.env.actuator.step(car, "decel", None, 13.)
        self.assertAlmostEqual(glide.speed, 6.611)
        self.assertAlmostEqual(glide.profile_cap, self.env.actuator.red_light_safe_speed(car))
        cmd = self.env.actuator.step(car, "yield_stop", None, 13.)
        self.assertTrue(cmd.feasible)
        self.assertAlmostEqual(cmd.speed, 6.461)
        self.assertGreater(cmd.profile_shortfall, .6)
        self.assertEqual(cmd.profile_source, "signal_glide")
        red = replace(car, tls_state="r", tls_dist=1.)
        hard = self.env.actuator.step(red, "yield_stop", None, 13.)
        self.assertFalse(hard.feasible)
        self.assertAlmostEqual(hard.speed, 6.361)
        self.assertEqual(hard.source, "signal")

    def test_signal_glide_accounts_for_next_step_and_preserves_legacy(self):
        car = replace(_make_ego(speed=6.), tls_state="r", tls_dist=9.5, tls_is_green_or_none=False)
        kernel = self.env.actuator
        cmd = kernel.step(car, "mild_decel", None, 13.)
        self.assertAlmostEqual(cmd.profile_cap, 6.)
        self.assertAlmostEqual(cmd.speed * kernel.dt + stopping_distance(cmd.speed, 2., kernel.dt), 9.)
        legacy = replace(kernel, bounds=None)
        old = legacy.step(car, "mild_decel", None, 13.)
        self.assertAlmostEqual(old.speed, 6. + kernel.mild_decel_delta * kernel.dt)
        self.assertGreater(old.speed, cmd.speed)
        motor = MotorLimits(13., comfort=4.)
        self.assertEqual(legacy.step(_make_ego(speed=6.), "keep", None, 13., motor).speed, 4.)

    def test_yellow_stop_does_not_switch_back_to_clearance(self):
        # Seed 2001 av_10. A -2 glide alone can leave too little room to stop
        # before red. Include the short connector at the approach.
        car = replace(_make_ego(speed=9.32), tls_dist=19.826, tls_is_green_or_none=False)
        kernel = self.env.actuator
        prev = None
        for i in range(55):
            car = replace(car, tls_state="y" if i < 30 else "r", is_in_junction=i == 20)
            if not car.is_in_junction:
                self.assertTrue(kernel.needs_red_light_stop(car))
            c = kernel.step(car, "decel", prev, 13.89)
            self.assertTrue(c.feasible)
            prev = (c.speed - car.speed) / kernel.dt
            self.assertGreaterEqual(prev, kernel.yield_decel - 1e-8)
            car = replace(car, speed=c.speed, tls_dist=car.tls_dist - c.speed * kernel.dt)
            self.assertGreaterEqual(car.tls_dist, kernel.stop_margin - 1e-8)
            if car.speed < 1e-6:
                break
        self.assertLess(car.speed, 1e-6)

    def test_yellow_dilemma_keeps_leader_guard_without_red_staging(self):
        car = replace(_make_ego(speed=4.11), tls_state="y", tls_is_green_or_none=False,
                      tls_dist=1.69, dist_to_junction=1.69)
        leader = _make_other(speed=1.45)
        vehicles = {c.veh_id: c for c in (car, leader)}
        conn = SimpleNamespace(vehicle=SimpleNamespace(
            getFollowSpeed=lambda *_: 4.2, getLeader=lambda *_: (leader.veh_id, 13.13),
        ))
        def motor(ego):
            return self.env._motorized_speed_limits(conn, ego.veh_id, ego, vehicles)
        self.assertEqual(motor(car).source, "follow")
        self.assertEqual(motor(replace(car, tls_state="r")).source, "box_exit")
        self.assertEqual(motor(replace(car, tls_dist=15.)).source, "box_exit")

    def test_downstream_yield_is_continuous_while_clearing_upstream_box(self):
        # Yielding to a downstream junction while still inside or tail-overhanging
        # an upstream motorized box must track the conflict point continuously
        # (never pulling stop_ref back to entry - 1.5 == 0 inside the upstream box).
        self.env._static_row = build_static_junction_row_table(CFG.parents[2] / "maps/utbm_south.net.xml")
        other = _make_other(x=12., y=4., speed=4., is_in_junction=False)

        def eval_at(ego, ego_dist, foe_dist=9.56):
            foe = (other.veh_id, ego_dist, foe_dist, ego_dist + 3.1, foe_dist + 3.2,
                   ":321625749_7_0", ":321625749_3_0", True, False)
            conn = SimpleNamespace(vehicle=SimpleNamespace(getJunctionFoes=lambda *_: [foe]))
            return self.env._motorized_speed_limits(
                conn, ego.veh_id, ego, {v.veh_id: v for v in (ego, other)}
            )

        upstream = replace(_make_ego(speed=1., is_in_junction=True), road_id=":321625750_3",
                           lane_id=":321625750_3_0", lane_length=10.74, lane_pos=10.65,
                           route=("929173018#8", "-29278782", "30765041#0"))
        connector = replace(_make_ego(speed=1., is_in_junction=False), road_id="-29278782",
                            lane_id="-29278782_0", lane_length=0.20, lane_pos=0.05,
                            dist_to_junction=0.15, route=("-29278782", "30765041#0"))
        downstream = replace(_make_ego(speed=1., is_in_junction=True), road_id=":321625749_7",
                             lane_id=":321625749_7_0", lane_length=10.50, lane_pos=0.05,
                             route=("-29278782", "30765041#0"))
        lim_up = eval_at(upstream, 7.25)
        lim_conn = eval_at(connector, 7.11)
        lim_down = eval_at(downstream, 6.91)
        for lim in (lim_up, lim_conn, lim_down):
            self.assertEqual(lim.source, "yield")
            self.assertGreater(lim.hard, 4.0)
        # Monotonic smooth transition with no stop-line jump across -29278782_0.
        self.assertGreater(lim_up.hard, lim_conn.hard)
        self.assertGreater(lim_conn.hard, lim_down.hard)
        self.assertLess(lim_up.hard - lim_conn.hard, 0.2)
        self.assertLess(lim_conn.hard - lim_down.hard, 0.2)
        # Confirm normal approach outside any upstream motorized box still stops at entry - 1.5.
        approach = replace(_make_ego(speed=1., is_in_junction=False), road_id="929173018#8",
                           lane_id="929173018#8_1", lane_length=10.50, lane_pos=9.50,
                           dist_to_junction=1.00, route=("929173018#8", "-29278782", "30765041#0"))
        foe_up = (other.veh_id, 8.40, 9.56, 11.50, 12.76,
                  ":321625750_3_0", ":321625750_1_1", True, False)
        conn_up = SimpleNamespace(vehicle=SimpleNamespace(getJunctionFoes=lambda *_: [foe_up]))
        lim_app = self.env._motorized_speed_limits(
            conn_up, approach.veh_id, approach, {v.veh_id: v for v in (approach, other)}
        )
        self.assertEqual(lim_app.source, "yield")
        self.assertEqual(lim_app.hard, 0.)

    def test_occupied_reference_is_continuous_across_bicycle_junction(self):
        self.env._static_row = build_static_junction_row_table(CFG.parents[2] / "maps/utbm_south.net.xml")
        ego = replace(_make_ego(speed=8.), x=1078.6, y=5041.4, angle_deg=266., vx=None, vy=None,
                      lane_id="929173018#7_1", road_id="929173018#7", lane_index=1,
                      lane_length=7.6, lane_pos=7.1, dist_to_junction=.5,
                      route=("929173018#7", "929173018#8", "93392008#0"))
        other = replace(_make_other(x=1058.6, y=5036.7, speed=0., angle_deg=213.,
                                   is_in_junction=False), road_id="-29278782", lane_id="-29278782_0",
                        lane_length=.20, lane_pos=.06)
        def cap(car):
            return self.env._motorized_speed_limits(
                SimpleNamespace(vehicle=SimpleNamespace()), car.veh_id, car,
                {c.veh_id: c for c in (car, other)}
            )
        before = cap(ego)
        after = cap(replace(ego, lane_id="929173018#8_1", road_id="929173018#8", route_index=1,
                            lane_pos=.22, lane_length=10.50, dist_to_junction=10.28))
        self.assertEqual((before.source, after.source), ("occupied", "occupied"))
        self.assertGreater(before.hard, after.hard)
        self.assertLess(before.hard - after.hard, .45)


    def test_discrete_last_braking_step_and_preview_are_consistent(self):
        limits = MotorLimits(13.89, dt=.1, brake=4.5)
        limits.stop(.0444, 2.4, "occupied", "other")
        car = _make_ego(speed=.76)
        a, b = preview_commands(self.env.actuator, car, "mild_accel", -2.7, 13., limits, 2)
        self.assertTrue(a.feasible and b.feasible)
        self.assertAlmostEqual(a.speed, .444)
        self.assertAlmostEqual(b.speed, 0)
        self.assertAlmostEqual(limits.stops[0][0], .0444)
        self.assertAlmostEqual(limits.hard, .444)

    def test_lower_speed_on_next_internal_lane(self):
        limits = MotorLimits(13.89, dt=.1, brake=4.5)
        limits.approach(1.66, 6.74)
        car = _make_ego(speed=7.5)
        prev = 1.
        distance = 1.66
        for _ in range(5):
            c = self.env.actuator.step(car, "keep", prev, 13.89, limits)
            self.assertTrue(c.feasible)
            distance -= c.speed * .1
            if distance <= 0:
                self.assertLessEqual(c.speed, 6.74)
                return
            limits = limits.advanced(c.speed * .1)
            prev = (c.speed - car.speed) / .1
            car = replace(car, speed=c.speed)
        self.fail("Did not enter the next lane")

    def test_south_lane_continuation_across_micro_junctions(self):
        topo = self.env._row_context.topology
        road = "929173018#6"
        lane = topo.lanes[road + "_1"]
        ego = replace(_make_ego(), lane_id=lane.lane_id, road_id=road, lane_index=1,
                      lane_length=lane.length, lane_pos=lane.length - 2.14,
                      route=(road, "929173018#7", "929173018#8", "93392008#0"))
        link, d = planned_links(topo, ego, 35.)["321625750"]
        self.assertEqual(link.via_lane, ":321625750_1_1")
        self.assertAlmostEqual(d, 20.35, places=2)
        other = topo.get_request_by_via(":321625750_1_0")
        self.assertTrue(parallel_through_links(link, other))
        self.assertFalse(parallel_through_links(link, replace(other, to_lane=link.to_lane)))
        self.assertFalse(parallel_through_links(link, replace(
            other, foe_request_indices=frozenset({link.request_index})
        )))

    def test_terminal_reserve_uses_executable_yield(self):
        zone = Zone(4.4, 14., False, (Window(2.5, 5.5),))
        cmds = (_cmd(5.), _cmd(5.))
        self.assertFalse(assess(self.cfg, .1, cmds, zone, backup_brake=4.5).blocked)
        self.assertTrue(assess(self.cfg, .1, cmds, zone, backup_brake=3.5).blocked)

    def test_stop_line_actual_position_under_repeated_commands(self):
        for initial in (3., 10.):
            ego = replace(_make_ego(speed=initial), tls_state="r", tls_dist=30., tls_is_green_or_none=False)
            prev = None
            for _ in range(200):
                c = self.env.actuator.step(ego, "accel", prev, 13.89)
                self.assertGreaterEqual(ego.tls_dist - c.speed * .1, .5 - 1e-8)
                prev = (c.speed - ego.speed) / .1
                ego = replace(ego, speed=c.speed, tls_dist=ego.tls_dist - .1 * c.speed)
                if c.speed < 1e-6:
                    break
            self.assertLess(ego.speed, 1e-6)

    def test_stationary_pair_unlocks_after_leader_clears(self):
        ego = _make_ego(speed=0., is_in_junction=True)
        previous = 0.
        speeds = []
        for i in range(40):
            shift = max(0, i - 5) * .2
            leader = _make_other(x=1.5 + shift, y=5.8 + shift, speed=0. if not shift else 2.83)
            cap = _motor_cap(self.env, ego, leader)
            c = self.env.actuator.step(ego, "accel", previous, ego.allowed_speed, cap)
            previous = (c.speed - ego.speed) / .1
            ego = replace(ego, y=ego.y + c.speed * .1, speed=c.speed, vy=c.speed)
            speeds.append(c.speed)
        self.assertEqual(speeds[:6], [0.] * 6)
        self.assertGreater(speeds[-1], 1.)
        self.assertGreater(ego.y, 1.)

    def test_windows_and_terminal_braking(self):
        moving = (_cmd(5.), _cmd(5.))
        zone = Zone(2., 8., False, (Window(.1, 1.), Window(.2, 3.)))
        result = assess(self.cfg, .1, moving, zone)
        self.assertEqual(result.status, "overlap")
        self.assertAlmostEqual(result.margin_s, .4 - 3 - .5)
        self.assertTrue(result.blocked)
        clear = replace(zone, windows=(Window(3., None),))
        self.assertEqual(assess(self.cfg, .1, moving, clear).status, "clear_first")
        inside = replace(zone, inside=True, entry_m=0.)
        self.assertTrue(assess(self.cfg, .1, (_cmd(0.), _cmd(0.)), inside).blocked)
        unknown = replace(zone, windows=(Window(0., None),))
        self.assertTrue(assess(self.cfg, .1, moving, unknown).blocked)
        short = replace(self.cfg, preview_s=.25)
        beyond = assess(short, .1, moving, zone)
        self.assertEqual(beyond.status, "beyond_preview")
        self.assertTrue(beyond.blocked)
        self.assertLess(beyond.stop_margin_m, 0)
        self.assertFalse(assess(short, .1, (_cmd(0.), _cmd(0.)), zone).blocked)
        self.assertFalse(assess(self.cfg, .1, moving, None).blocked)

    def test_following_after_merge_with_no_future_crossing(self):
        commands = (_cmd(12.), _cmd(12.))
        margin = following_margin(self.cfg, self.env.actuator, commands, 8., 6.)
        self.assertLess(margin, 0)
        self.assertGreater(following_margin(self.cfg, self.env.actuator, commands, 25., 6.), 0)
        self.assertAlmostEqual(following_margin(self.cfg, self.env.actuator, (_cmd(0.),), 2., 0.), 1.)

    def test_following_across_short_connector_and_from_inside(self):
        topo = self.env._row_context.topology
        route = ("93656334#4", "93656334#5", "93656334#6")
        lane = topo.lanes["93656334#4_0"]
        via = topo.lanes[":2164489622_0_0"]
        car = replace(_make_ego(), lane_id=lane.lane_id, road_id=lane.edge_id, route=route,
                      lane_length=lane.length, lane_pos=lane.length - .5)
        rider = replace(_make_other(), is_av=False, vclass="bicycle", length=1.8,
                        lane_id=via.lane_id, lane_pos=.1)
        def gaps(ego, bike, horizon=35.):
            return [d for d, _ in cyclist_leaders(topo, ego, [_RouteTrapCyclist(bike)], horizon)]
        self.assertAlmostEqual(gaps(car, rider)[0], .5 + .1 - 1.8)
        ahead = replace(rider, lane_id="93656334#5_0", lane_pos=2.)
        self.assertAlmostEqual(gaps(car, ahead)[0], .5 + .26 + 2. - 1.8)
        self.assertEqual(gaps(car, ahead, 2.), [])
        self.assertEqual(gaps(car, replace(ahead, lane_id="93656334#5_1")), [])
        self.assertEqual(gaps(replace(car, route=()), ahead), [])
        self.assertEqual(gaps(replace(car, route=(route[0], route[2])), ahead), [])
        self.assertEqual(gaps(car, replace(rider, lane_id=car.lane_id, lane_pos=car.lane_pos - .1)), [])
        for index in (0, 1):
            inside = replace(car, lane_id=via.lane_id, road_id=via.edge_id, is_in_junction=True,
                             lane_length=via.length, lane_pos=.1, route_index=index)
            self.assertAlmostEqual(gaps(inside, ahead)[0], .16 + 2. - 1.8)

    def test_cross_edge_rider_blocks_preview_only_on_planned_lane(self):
        self.env.motorized_row_guard = False
        topo = self.env._row_context.topology
        lane = topo.lanes["929173018#8_1"]
        car = replace(_make_ego(speed=6.), road_id=lane.edge_id, lane_id=lane.lane_id, lane_index=1,
                      lane_length=lane.length, lane_pos=lane.length - 2., route=(lane.edge_id, "93392008#0"))
        legal = np.arange(len(self.env.action_names)) == 0
        def preview(lane_id, y=4.):
            rider = replace(_make_other(x=0., y=y, speed=0.), is_av=False, vclass="bicycle",
                            lane_id=lane_id, lane_pos=2., length=1.8)
            snap = SimSnapshot(0., {car.veh_id: car, rider.veh_id: _RouteTrapCyclist(rider)})
            return preview_actions(self.env, snap, car.veh_id, legal)[0]
        same = preview(":321625750_1_1")
        self.assertTrue(same.blocked)
        self.assertLess(same.following_margin_m, 0)
        for other in (":321625750_1_0", ":321625750_3_0"):
            self.assertIsNone(preview(other).following_margin_m)
        self.assertIsNone(preview(":321625750_1_1", y=100.).following_margin_m)

    def test_lane_sweep_catches_faster_rear_vehicle(self):
        ego = replace(_make_ego(speed=5.), lane_id="edge_0", lane_length=100.)
        other = replace(_make_other(x=3., y=-10., speed=18.), lane_id="edge_1")
        self.assertFalse(lane_sweep_clear(ego, [other], "edge_1", 1., 2.))
        self.assertTrue(lane_sweep_clear(ego, [replace(other, speed=5.)], "edge_1", 1., 2.))


class TestM2Projection(unittest.TestCase):
    def test_all_nonempty_supports_and_gradient(self):
        for n in (7, 9):
            masks = (torch.arange(1, 2**n)[:, None] & (1 << torch.arange(n))) != 0
            x = torch.linspace(-2., 2., n).expand(len(masks), n).clone().requires_grad_()
            q = complete_project_logits(x, masks).softmax(-1)
            self.assertTrue(torch.allclose(q.sum(-1), torch.ones(len(masks))))
            self.assertTrue((q[~masks] == 0).all())
            self.assertTrue((q[masks] + 1e-6 >= x.softmax(-1)[masks]).all())
            q.square().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            with self.assertRaises(ValueError):
                complete_project_logits(x, masks & False)

    def test_replay_for_nontrivial_support_and_empty_intersection(self):
        env = torch.tensor([[True, True, True, False, False, False, False]])
        allowed = torch.tensor([[True, True, False, False, False, False, False]])
        logits = torch.tensor([[0., 0., 3., 8., 1., 1., 1.]])
        for mode in ("off", "shadow", "enforce"):
            kw = dict(use_action_mask=True, use_ordered_projection=False, m2_mode=mode, env_mask=env)
            out, raw, saved, _ = apply_action_mask_and_projection(logits, shield_mask=allowed, **kw)
            replay, *_ = apply_action_mask_and_projection(logits, eff_mask=saved, **kw)
            self.assertEqual(raw.item(), 2)
            self.assertEqual(out.argmax().item(), 1 if mode == "enforce" else 2)
            torch.testing.assert_close(out, replay)
        with self.assertRaises(ValueError):
            apply_action_mask_and_projection(logits, shield_mask=~env, **kw)

    def test_tail_mass_no_loss_and_flip(self):
        x = torch.tensor([.40, .25, .20, .0, .15, .0, .0]).log()
        feasible = torch.tensor([1, 1, 0, 0, 0, 0, 0], dtype=torch.bool)
        q = complete_project_logits(x, feasible).softmax(-1)
        self.assertAlmostEqual(float(q[0]), .55, places=6)
        q = complete_project_logits(torch.tensor([.4,.35,.25,0.,0.,0.,0.]).log(), feasible).softmax(-1)
        self.assertEqual(int(q.argmax()), 1)
        self.assertAlmostEqual(float(q[1]), .60, places=6)

    def test_recovery_and_emergency_never_inject_yield(self):
        env = np.array([True, True] + [False] * 7)
        c = Candidate((_cmd(1.),), "disjoint", None, None, False)
        rows = (c, c) + (None,) * 7
        out, safe, blocked, emergency = resolve_support(env, env, ~env, rows)
        np.testing.assert_array_equal(out, env)
        self.assertFalse(emergency or blocked.any())
        out, safe, _, emergency = resolve_support(env, ~env, ~env, rows)
        self.assertTrue(emergency)
        self.assertFalse(safe.any())
        self.assertEqual(np.flatnonzero(out).tolist(), [0])
        with self.assertRaises(ValueError):
            resolve_support(env & False, env, env, rows)
        with self.assertRaises(ValueError):
            resolve_support(env, env, env, None)

    def test_inside_overlap_emergency_skips_same_lane_rear_end(self):
        env = np.array([True] * 7)
        rows = tuple(
            Candidate((_cmd(s),), "inside_overlap", -1., None, True, following_margin_m=m)
            for s, m in ((5., -1.), (6.5, -2.), (7.3, -2.5), (3.6, .2), (1.5, .5), (5., -1.), (5., -1.))
        )
        out, _, _, emergency = resolve_support(env, env, env, rows)
        self.assertTrue(emergency)
        self.assertEqual(np.flatnonzero(out).tolist(), [3])
        all_rear_end = tuple(
            Candidate((_cmd(s),), "inside_overlap", -1., None, True, following_margin_m=-1.)
            for s in (5., 6.5, 7.3, 3.6, 1.5, 5., 5.)
        )
        out2, _, _, emergency2 = resolve_support(env, env, env, all_rear_end)
        self.assertTrue(emergency2)
        self.assertEqual(np.flatnonzero(out2).tolist(), [4])


@sumo_integration
class TestM2Rollout(unittest.TestCase):
    def test_frozen_ratio_and_reset_cursor(self):
        for mode, parallel in (("off", False), ("shadow", False), ("enforce", False), ("enforce", True)):
            cfg = load_config(CFG)
            cfg["action"]["m2"]["mode"] = mode
            cfg["scenario"].update(max_steps=3, depart_window_s=1.)
            base = AVCyclistParallelEnv(cfg, backend="libsumo")
            env = SubprocAVCyclistVecEnv(cfg, num_envs=2) if parallel else base
            try:
                layout = base.obs_builder.obs_layout
                trainer = MAPPOTrainer(
                    obs_dim=layout.obs_dim, state_dim=base.obs_builder.state_dim, num_actions=9,
                    obs_layout=layout, ego_dim=layout.ego_dim, max_cyclists=layout.max_cyclists,
                    max_vehicles=layout.max_vehicles, agent_ids=env.possible_agents,
                    algo_cfg=AlgoConfig(use_shield=True, use_entity_attn=True, use_recurrent=True,
                                        rollout_steps=8, device="cpu"),
                )
                buf = trainer.collect_rollout(env)
                audit = trainer.audit_rollout_ratio_consistency(buf)
                self.assertGreater(audit["valid_decisions"], 0)
                self.assertLess(audit["init_ratio_max_dev"], 1e-5)
                self.assertEqual(trainer.update_count, 0)
                self.assertEqual(trainer.policy.m2_mode, mode)
                if mode != "off":
                    self.assertGreater(trainer.shield.m2.counts["decisions"], 0)
                if mode == "shadow":
                    self.assertFalse(trainer.shield._hyst_state)
            finally:
                env.close()
                if parallel:
                    base.close()
