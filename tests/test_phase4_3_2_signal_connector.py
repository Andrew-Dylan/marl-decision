"""Phase 4.3.2 unit tests: M2 conflict-free internal connector signal continuity & red-light substep audit."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
import unittest
import xml.etree.ElementTree as ET

from marl_decision.envs.actuator import Actuator
from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv
from marl_decision.envs.conflicts import (
    extract_conflicts,
    parse_net_topology,
    parse_net_topology_from_string,
)
from marl_decision.envs.observation import SimSnapshot
from marl_decision.envs.preview import _advance_preview_ego, preview_commands
from marl_decision.utils.config import load_config
from scripts.analysis.phase1_sidechannel_audit import (
    Phase1SideChannelObserver,
    RED_LIGHT_SUBSTEP_CLASSES,
    ReadOnlyBackendProxy,
    _aggregate_tls_crossing_summaries,
    _classify_red_light_crossing_substep,
)
from tests.test_fix_occ_corridor_stationary_ttc import _make_ego
from tests.test_phase1_audit import (
    _StubBackend,
    _StubTraCIConn,
    _synthetic_short_connectors_tls_xml,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NET_PATH = REPO_ROOT / "maps/utbm_south.net.xml"
CFG_M2 = REPO_ROOT / "configs/env/south_9a_m1_m2_enforce.yaml"
CFG_M1_LEGACY = REPO_ROOT / "configs/env/south_9a_m1_legacy_explicit.yaml"
CFG_LEGACY = REPO_ROOT / "configs/env/south_9a_legacy_explicit.yaml"


class TestPhase432SignalConnectorContinuity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.topo = parse_net_topology(NET_PATH)

    def setUp(self) -> None:
        self.env_m2 = AVCyclistParallelEnv(load_config(CFG_M2), backend="libsumo")
        self.addCleanup(self.env_m2.close)
        self.env_m1_leg = AVCyclistParallelEnv(load_config(CFG_M1_LEGACY), backend="libsumo")
        self.addCleanup(self.env_m1_leg.close)
        self.env_leg = AVCyclistParallelEnv(load_config(CFG_LEGACY), backend="libsumo")
        self.addCleanup(self.env_leg.close)

    def _ego_on_connector(
        self,
        *,
        lane_id: str = ":2164489622_0_0",
        lane_pos: float = 0.1156,
        speed: float = 5.9068,
        tls_state: str = "y",
        tls_dist: float = 5.4844,
        route: tuple[str, ...] = ("93656334#4", "93656334#5", "93656334#6"),
        route_index: int = 0,
    ):
        lane = self.topo.lanes[lane_id]
        return replace(
            _make_ego(speed=speed),
            is_in_junction=True,
            road_id=lane.edge_id,
            lane_id=lane_id,
            lane_index=lane.index,
            lane_pos=lane_pos,
            lane_length=lane.length,
            tls_state=tls_state,
            tls_dist=tls_dist,
            tls_is_green_or_none=(tls_state in ("", "g", "G", "o", "O")),
            route=route,
            route_index=route_index,
        )

    def test_conflict_free_connector_maintains_stop_in_mask_actuator_and_preview(self) -> None:
        kernel = self.env_m2.actuator
        self.assertIsNotNone(kernel.bounds)
        self.assertIsNotNone(kernel.topology)

        for r_idx in (0, 1):
            ego = self._ego_on_connector(route_index=r_idx)
            self.assertFalse(kernel.suppresses_signal_stop(ego))
            self.assertTrue(kernel.needs_red_light_stop(ego))

            # Action mask forbids keep/accel and allows braking actions identically to approach lane.
            snap = SimSnapshot(sim_time=13.8, vehicles={"av_0": ego}, av_ids=("av_0",))
            mask = self.env_m2.get_action_mask("av_0", snapshot=snap)
            self.assertFalse(bool(mask[0]))  # keep
            self.assertFalse(bool(mask[1]))  # accel
            self.assertFalse(bool(mask[2]))  # strong_accel
            self.assertFalse(bool(mask[7]))  # mild_accel
            self.assertTrue(bool(mask[3]))   # decel
            self.assertTrue(bool(mask[4]))   # yield_stop
            self.assertTrue(bool(mask[8]))   # mild_decel

            # Actuator keeps reserve_cap active on the connector.
            cmd = kernel.step(ego, "decel", -3.402, 13.89)
            self.assertTrue(cmd.feasible)
            self.assertIsNotNone(cmd.reserve_cap)
            self.assertAlmostEqual(cmd.speed, 5.5672, places=3)

            # Preview advances cleanly across connector exit onto 93656334#5_0 and matches live step.
            cmds = preview_commands(kernel, ego, "decel", -3.402, 13.89, None, 2)
            self.assertEqual(len(cmds), 2)
            self.assertAlmostEqual(cmds[0].speed, cmd.speed, places=6)
            self.assertIsNotNone(cmds[1].reserve_cap)
            self.assertAlmostEqual(cmds[1].speed, 5.2282, places=3)
            self.assertTrue(all(c.feasible for c in cmds))

        # Slow creep staying inside the connector at substep 1 preserves both yellow reserve_cap
        # and red signal_guard/hard_cap across both preview substeps.
        slow_y = self._ego_on_connector(lane_pos=0.02, speed=0.5, tls_state="y", tls_dist=5.58)
        slow_y_cmds = preview_commands(kernel, slow_y, "decel", -0.5, 13.89, None, 2)
        self.assertTrue(all(c.reserve_cap is not None and c.feasible for c in slow_y_cmds))
        slow_r = self._ego_on_connector(lane_pos=0.02, speed=0.5, tls_state="r", tls_dist=5.58)
        slow_r_cmds = preview_commands(kernel, slow_r, "keep", 0.0, 13.89, None, 2)
        self.assertTrue(all(c.profile_source == "signal_glide" and c.hard_cap < 13.89 and c.feasible for c in slow_r_cmds))

    def test_10003_and_10018_discrete_stop_stays_feasible_without_yd_flip(self) -> None:
        kernel = self.env_m2.actuator
        for v0, d0, lpos in ((5.9068, 5.4844, 0.1156), (5.9726, 5.5960, 0.004)):
            ego = self._ego_on_connector(lane_pos=lpos, speed=v0, tls_state="y", tls_dist=d0)
            prev_a = -3.4
            for step_i in range(30):
                self.assertFalse(kernel.yellow_dilemma(ego))
                self.assertTrue(kernel.needs_red_light_stop(ego))
                cmd = kernel.step(ego, "decel", prev_a, 13.89)
                self.assertTrue(cmd.feasible)
                prev_a = (cmd.speed - ego.speed) / kernel.dt
                self.assertGreaterEqual(prev_a, kernel.yield_decel - 1e-6)
                next_d = ego.tls_dist - cmd.speed * kernel.dt
                self.assertGreaterEqual(next_d, kernel.stop_margin - 1e-6)
                if step_i == 0:
                    # Exited onto 93656334#5_0
                    ego = replace(
                        ego,
                        is_in_junction=False,
                        road_id="93656334#5",
                        lane_id="93656334#5_0",
                        lane_pos=max(0.0, 5.34 - next_d),
                        lane_length=5.34,
                        speed=cmd.speed,
                        tls_dist=next_d,
                        route_index=1,
                    )
                else:
                    ego = replace(ego, speed=cmd.speed, tls_dist=next_d)
                if ego.speed <= 1e-6:
                    break
            self.assertLessEqual(ego.speed, 1e-6)
            self.assertGreaterEqual(ego.tls_dist, kernel.stop_margin - 1e-6)

    def test_other_conflict_free_connectors_and_away_directions(self) -> None:
        kernel = self.env_m2.actuator
        # Toward downstream TLS: confirmed conflict-free connectors keep protection.
        toward_cases = [
            (":2164489623_0_0", 0.10, ("929173018#6", "929173018#7", "929173018#8"), 0.20 + 7.31),
            (":2164489620_0_0", 0.10, ("-30765041#2", "-30765041#1", "-30765041#0"), 0.18 + 2.95),
            (":2164489632_1_0", 0.10, ("-711422949#2", "-711422949#1", "-711422949#0"), 0.13 + 3.03),
            # Chained conflict-free connectors: 321833284 -> 93656334#4 -> 2164489622 -> 93656334#5 -> 5496253485
            (
                ":321833284_0_0",
                0.05,
                ("93656334#3", "93656334#4", "93656334#5", "93656334#6"),
                0.05 + 46.87 + 0.26 + 5.34,
            ),
        ]
        for lid, lpos, route, d_tls in toward_cases:
            ego = self._ego_on_connector(
                lane_id=lid, lane_pos=lpos, speed=4.0, tls_state="r", tls_dist=d_tls, route=route
            )
            self.assertFalse(kernel.suppresses_signal_stop(ego), msg=f"expected keep for {lid}")

        # Away from TLS (heading to dead-end / non-TLS): conservatively suppress.
        away_ego = self._ego_on_connector(
            lane_id=":2164489632_0_0",
            lane_pos=0.10,
            speed=4.0,
            tls_state="r",
            tls_dist=20.0,
            route=("711422949#1", "711422949#2"),
        )
        self.assertTrue(kernel.suppresses_signal_stop(away_ego))

    def test_real_conflicting_and_signalized_junctions_preserve_clearing_logic(self) -> None:
        kernel = self.env_m2.actuator
        # Real conflicting unsignalized junction (321625749 -> 5496253483)
        conflicting_ego = self._ego_on_connector(
            lane_id=":321625749_4_0",
            lane_pos=5.0,
            speed=5.0,
            tls_state="r",
            tls_dist=(14.62 - 5.0) + 10.09,
            route=("93656334#6", "929171240#0", "929171240#1"),
        )
        self.assertTrue(kernel.suppresses_signal_stop(conflicting_ego))
        self.assertFalse(kernel.needs_red_light_stop(conflicting_ego))
        cmd = kernel.step(conflicting_ego, "keep", 0.0, 13.89)
        self.assertIsNone(cmd.reserve_cap)
        self.assertAlmostEqual(cmd.speed, 5.0, places=4)

        # Signalized non-conflicting junction (:5496253485_0_0) heading to downstream TLS via 321625749
        tls_junc_ego = self._ego_on_connector(
            lane_id=":5496253485_0_0",
            lane_pos=0.10,
            speed=5.0,
            tls_state="r",
            tls_dist=0.16 + 10.58 + 14.62 + 10.09,
            route=("93656334#5", "93656334#6", "929171240#0", "929171240#1"),
        )
        self.assertTrue(kernel.suppresses_signal_stop(tls_junc_ego))

        # Signalized conflicting junction (:401529236_1_0)
        tls_conf_ego = self._ego_on_connector(
            lane_id=":401529236_1_0",
            lane_pos=1.0,
            speed=5.0,
            tls_state="r",
            tls_dist=2.75 + 0.20 + 8.42 + 10.09,
            route=("-30765041#1", "-30765041#0", "929171240#0", "929171240#1"),
        )
        self.assertTrue(kernel.suppresses_signal_stop(tls_conf_ego))

    def test_uncertain_or_mismatched_topology_falls_back_conservatively(self) -> None:
        kernel = self.env_m2.actuator
        base = self._ego_on_connector()

        # Missing topology
        self.assertTrue(replace(kernel, topology=None).suppresses_signal_stop(base))
        # Unknown internal lane ID
        self.assertTrue(kernel.suppresses_signal_stop(replace(base, lane_id=":unknown_0_0")))
        # Non-internal lane_id while is_in_junction=True
        self.assertTrue(kernel.suppresses_signal_stop(replace(base, lane_id="93656334#5_0")))
        # Missing route / out-of-range route_index / wrong route
        self.assertTrue(kernel.suppresses_signal_stop(replace(base, route=())))
        self.assertTrue(kernel.suppresses_signal_stop(replace(base, route_index=5)))
        self.assertTrue(
            kernel.suppresses_signal_stop(replace(base, route=("93656334#4", "other_edge")))
        )
        # Missing tls_state or tls_dist mismatch or tls_dist <= rem_internal
        self.assertTrue(kernel.suppresses_signal_stop(replace(base, tls_state="")))
        self.assertTrue(kernel.suppresses_signal_stop(replace(base, tls_dist=0.10)))
        self.assertTrue(kernel.suppresses_signal_stop(replace(base, tls_dist=9.0)))
        # Out-of-bounds lane_pos
        self.assertTrue(kernel.suppresses_signal_stop(replace(base, lane_pos=-0.5)))
        self.assertTrue(kernel.suppresses_signal_stop(replace(base, lane_pos=1.5)))

        # Synthetic malformed topology: two links merging into same outgoing lane without foes
        orig_links = self.topo.junction_requests["2164489622"]
        merged_links = (
            orig_links[0],
            replace(orig_links[1], to_lane=orig_links[0].to_lane),
        )
        merged_topo = replace(
            self.topo,
            junction_requests={**self.topo.junction_requests, "2164489622": merged_links},
        )
        self.assertTrue(replace(kernel, topology=merged_topo).suppresses_signal_stop(base))

        # Synthetic cont=True link -> conservatively suppress
        cont_links = (replace(orig_links[0], cont=True), orig_links[1])
        cont_topo = replace(
            self.topo,
            junction_requests={**self.topo.junction_requests, "2164489622": cont_links},
        )
        self.assertTrue(replace(kernel, topology=cont_topo).suppresses_signal_stop(base))

        # Synthetic partially-parsed junction (missing internal lane in junction_requests) -> suppress
        partial_topo = replace(
            self.topo,
            junction_int_lanes={
                **self.topo.junction_int_lanes,
                "2164489622": (*self.topo.junction_int_lanes["2164489622"], ":2164489622_extra_0"),
            },
        )
        self.assertTrue(replace(kernel, topology=partial_topo).suppresses_signal_stop(base))

    def test_xml_malformed_or_missing_topology_fields_fail_closed(self) -> None:
        """Reproduce all 5 Codex Review XML-deletion anomalies through parse_net_topology_from_string."""
        raw_xml = NET_PATH.read_text(encoding="utf-8")
        kernel = self.env_m2.actuator
        ego = self._ego_on_connector()
        # Sanity baseline: intact XML confirms protection.
        intact_topo = parse_net_topology_from_string(raw_xml)
        self.assertTrue(intact_topo.junction_request_complete["2164489622"])
        self.assertFalse(replace(kernel, topology=intact_topo).suppresses_signal_stop(ego))

        def _mutated_topo(mutator) -> Any:
            root = ET.fromstring(raw_xml)
            mutator(root)
            return parse_net_topology_from_string(ET.tostring(root, encoding="unicode"))

        # 1. Delete one <request> element on junction 2164489622 -> fail closed
        def _del_request(root: ET.Element) -> None:
            j = root.find("./junction[@id='2164489622']")
            assert j is not None
            req = j.find("request")
            assert req is not None
            j.remove(req)

        topo_del_req = _mutated_topo(_del_request)
        self.assertFalse(topo_del_req.junction_request_complete["2164489622"])
        k_del_req = replace(kernel, topology=topo_del_req)
        self.assertTrue(k_del_req.suppresses_signal_stop(ego))
        self.assertFalse(k_del_req.needs_red_light_stop(ego))

        # 2. Delete foes attribute (and separately response / invalid bitstring) -> fail closed
        def _del_foes(root: ET.Element) -> None:
            j = root.find("./junction[@id='2164489622']")
            assert j is not None
            req = j.find("request[@index='0']")
            assert req is not None
            del req.attrib["foes"]

        topo_del_foes = _mutated_topo(_del_foes)
        self.assertFalse(topo_del_foes.junction_request_complete["2164489622"])
        self.assertTrue(replace(kernel, topology=topo_del_foes).suppresses_signal_stop(ego))

        def _del_resp(root: ET.Element) -> None:
            j = root.find("./junction[@id='2164489622']")
            assert j is not None
            req = j.find("request[@index='0']")
            assert req is not None
            del req.attrib["response"]

        topo_del_resp = _mutated_topo(_del_resp)
        self.assertFalse(topo_del_resp.junction_request_complete["2164489622"])
        self.assertTrue(replace(kernel, topology=topo_del_resp).suppresses_signal_stop(ego))

        def _bad_bits(root: ET.Element) -> None:
            j = root.find("./junction[@id='2164489622']")
            assert j is not None
            req = j.find("request[@index='0']")
            assert req is not None
            req.attrib["foes"] = "0?"

        topo_bad_bits = _mutated_topo(_bad_bits)
        self.assertFalse(topo_bad_bits.junction_request_complete["2164489622"])
        self.assertTrue(replace(kernel, topology=topo_bad_bits).suppresses_signal_stop(ego))

        # 3. Delete target approach lane 93656334#5_0 -> fail closed & preview stays consistent
        def _del_target_lane(root: ET.Element) -> None:
            e = root.find("./edge[@id='93656334#5']")
            assert e is not None
            ln = e.find("lane[@id='93656334#5_0']")
            assert ln is not None
            e.remove(ln)

        topo_del_lane = _mutated_topo(_del_target_lane)
        k_del_lane = replace(kernel, topology=topo_del_lane)
        self.assertTrue(k_del_lane.suppresses_signal_stop(ego))
        adv = _advance_preview_ego(k_del_lane, ego, 5.5)
        self.assertTrue(adv.is_in_junction)
        self.assertEqual(adv.lane_id, ego.lane_id)

        # 4. Delete current lane's downstream signal connection (93656334#5 fromLane=0 -> 93656334#6)
        #    while lane 1 still has its connection -> fail closed (no cross-lane borrowing)
        def _del_lane0_conn(root: ET.Element) -> None:
            c = root.find("./connection[@from='93656334#5'][@fromLane='0'][@to='93656334#6']")
            assert c is not None
            root.remove(c)

        topo_del_conn = _mutated_topo(_del_lane0_conn)
        self.assertIn(("93656334#5", 1, "93656334#6"), topo_del_conn.conn_lane_to_request)
        self.assertNotIn(("93656334#5", 0, "93656334#6"), topo_del_conn.conn_lane_to_request)
        self.assertTrue(replace(kernel, topology=topo_del_conn).suppresses_signal_stop(ego))

        # 5. Delete current connection's TLS metadata (tl / linkIndex) -> fail closed
        def _del_tls_meta(root: ET.Element) -> None:
            c = root.find("./connection[@from='93656334#5'][@fromLane='0'][@to='93656334#6']")
            assert c is not None
            c.attrib.pop("tl", None)
            c.attrib.pop("linkIndex", None)

        topo_del_tls = _mutated_topo(_del_tls_meta)
        self.assertTrue(replace(kernel, topology=topo_del_tls).suppresses_signal_stop(ego))

    def test_legacy_path_completely_unchanged_even_with_m1_row_context(self) -> None:
        ego = self._ego_on_connector()
        for env in (self.env_leg, self.env_m1_leg):
            kernel = env.actuator
            self.assertIsNone(kernel.bounds)
            self.assertIsNone(kernel.topology)
            self.assertTrue(kernel.suppresses_signal_stop(ego))
            self.assertFalse(kernel.needs_red_light_stop(ego))
            # Even if topology were manually supplied on bounds=None, legacy still suppresses.
            self.assertTrue(replace(kernel, topology=self.topo).suppresses_signal_stop(ego))
        # Confirm M1+Legacy indeed has _row_context loaded yet still keeps actuator legacy.
        self.assertIsNotNone(self.env_m1_leg._row_context)


class TestPhase432RedLightSubstepClassification(unittest.TestCase):
    def test_classifier_exhaustive_labels(self) -> None:
        self.assertEqual(_classify_red_light_crossing_substep("r"), "strict_red")
        self.assertEqual(_classify_red_light_crossing_substep("R"), "strict_red")
        self.assertEqual(_classify_red_light_crossing_substep("y"), "yellow_to_red_boundary")
        self.assertEqual(_classify_red_light_crossing_substep("Y"), "yellow_to_red_boundary")
        self.assertEqual(_classify_red_light_crossing_substep("G"), "other_to_red_transition")
        self.assertEqual(_classify_red_light_crossing_substep(None), "unknown_prev_signal")

    def test_observer_and_aggregation_preserve_total_and_classify_substeps(self) -> None:
        topology = parse_net_topology_from_string(_synthetic_short_connectors_tls_xml())
        route = ("E0", "E1", "E_short", "E2", "E3", "E4")
        extraction = extract_conflicts(topology, av_routes=[route], bike_routes=[])

        def _f(
            t: float,
            lane_id: str,
            lane_pos: float,
            ridx: int,
            y: float,
            tls: dict[str, str],
        ) -> dict[str, Any]:
            return {
                "sim_time": t,
                "tls": dict(tls),
                "departed_ids": ("av_0",) if t == 0.1 else (),
                "arrived_ids": (),
                "vehicles": {
                    "av_0": {
                        "vclass": "passenger",
                        "front_xy": (0.0, y),
                        "speed": 6.0,
                        "angle_deg": 0.0,
                        "length": 4.0,
                        "width": 1.8,
                        "lane_id": lane_id,
                        "lane_pos": lane_pos,
                        "route": route,
                        "route_index": ridx,
                    }
                },
            }

        frames: list[dict[str, Any]] = [
            # t=0.1: approach TL1 while TL1="r", TL2="y", TL3="G", TL4="G"
            _f(0.1, "E0_0", 19.0, 0, 19.0, {"TL1": "r", "TL2": "y", "TL3": "G", "TL4": "G"}),
            # t=0.2: cross TL1 on r->r (strict_red)
            _f(0.2, ":T1_0_0", 0.5, 0, 20.5, {"TL1": "r", "TL2": "y", "TL3": "G", "TL4": "G"}),
            _f(0.3, "E1_0", 5.0, 1, 29.0, {"TL1": "r", "TL2": "y", "TL3": "G", "TL4": "G"}),
            # t=0.4: approach TL2 while TL2="y"
            _f(0.4, ":U1_0_0", 4.5, 1, 38.5, {"TL1": "r", "TL2": "y", "TL3": "G", "TL4": "G"}),
            # t=0.5: cross TL2 on y->r (yellow_to_red_boundary)
            _f(0.5, ":T2_0_0", 1.5, 2, 40.7, {"TL1": "r", "TL2": "r", "TL3": "G", "TL4": "G"}),
            _f(0.6, "E2_0", 14.0, 3, 57.2, {"TL1": "r", "TL2": "r", "TL3": "G", "TL4": "G"}),
            # t=0.7: cross TL3 on G->R (other_to_red_transition, normal_to_normal_skip)
            _f(0.7, "E3_0", 14.0, 4, 72.3, {"TL1": "r", "TL2": "r", "TL3": "R", "TL4": "G"}),
            # t=0.8: cross TL4 on G->G (non-red)
            _f(0.8, ":T4_0_0", 1.5, 4, 74.8, {"TL1": "r", "TL2": "r", "TL3": "R", "TL4": "G"}),
            _f(0.9, "E4_0", 5.0, 5, 84.3, {"TL1": "r", "TL2": "r", "TL3": "R", "TL4": "G"}),
        ]

        conn = _StubTraCIConn(frames, topology.lane_lengths)
        backend = _StubBackend(conn)
        observer = Phase1SideChannelObserver(topology=topology, extraction=extraction)
        proxy = ReadOnlyBackendProxy(backend, observer._on_after_substep)
        observer.begin_episode(
            run_id="t432",
            env_id="e0",
            episode_id="ep0",
            possible_agents=["av_0"],
            control_mode="rl",
            sim_step_length=0.1,
        )
        proxy.start()
        for _ in frames:
            proxy.step()
        report, _, _ = observer.finalize_episode(
            av_timeout=False,
            main_gridlock=False,
            drain_enabled=False,
            cyclist_drain_censored=False,
            drain_gridlock=False,
        )

        # Total count unchanged: 3 red crossings out of 4 opportunities
        self.assertEqual(report.completeness_main.red_light_opportunities, 4)
        self.assertEqual(report.completeness_main.red_light_crossings, 3)

        tls_main = observer.last_tls_stop_line_crossings["main"]
        self.assertEqual(tls_main["red_light_crossings"], 3)
        self.assertEqual(tls_main["strict_red_light_crossings"], 1)
        self.assertEqual(tls_main["yellow_to_red_boundary_crossings"], 1)
        self.assertEqual(
            tls_main["red_light_crossings_by_substep_class"],
            {
                "strict_red": 1,
                "yellow_to_red_boundary": 1,
                "other_to_red_transition": 1,
                "unknown_prev_signal": 0,
            },
        )
        self.assertEqual(
            sum(tls_main["red_light_crossings_by_substep_class"].values()),
            tls_main["red_light_crossings"],
        )
        red_failures = [f for f in report.failure_samples if f.event_type == "red_light_crossing"]
        self.assertEqual(
            [f.payload["substep_class"] for f in red_failures],
            ["strict_red", "yellow_to_red_boundary", "other_to_red_transition"],
        )

        # Multi-episode aggregation + backward compatibility with legacy unannotated summary
        legacy_ep = {
            "main": {
                "opportunities": 2,
                "red_light_crossings": 1,
                "by_signal_char": {"G": 1, "r": 1},
                "by_transition_kind": {"normal_to_internal": 2},
                "by_tl_id": {
                    "TL1": {"opportunities": 2, "red_light_crossings": 1, "by_signal_char": {"G": 1, "r": 1}}
                },
                "prev_curr_signal_diff_count": 0,
            },
            "drain": {"opportunities": 0, "red_light_crossings": 0},
        }
        agg = _aggregate_tls_crossing_summaries([observer.last_tls_stop_line_crossings, legacy_ep])
        m = agg["main"]
        self.assertEqual(m["red_light_crossings"], 4)
        self.assertEqual(m["strict_red_light_crossings"], 1)
        self.assertEqual(m["yellow_to_red_boundary_crossings"], 1)
        self.assertEqual(
            m["red_light_crossings_by_substep_class"],
            {
                "strict_red": 1,
                "yellow_to_red_boundary": 1,
                "other_to_red_transition": 1,
                "unknown_prev_signal": 1,
            },
        )
        self.assertEqual(
            sum(m["red_light_crossings_by_substep_class"].values()),
            m["red_light_crossings"],
        )
        self.assertEqual(set(m["red_light_crossings_by_substep_class"].keys()), set(RED_LIGHT_SUBSTEP_CLASSES))


if __name__ == "__main__":
    unittest.main()
