"""PettingZoo ParallelEnv for multi-AV and cyclist interaction in SUMO."""

from __future__ import annotations

import copy
from dataclasses import replace
import math
from pathlib import Path
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pettingzoo import ParallelEnv
import sumolib

from marl_decision.envs.metrics import EpisodeMetrics, MetricsTracker
from marl_decision.envs.observation import (
    ObservationBuilder,
    ObservationConfig,
    SimSnapshot,
    SnapshotStaticCache,
    VehicleState,
    _obb_ttc_raw,
    collect_snapshot,
    compute_obb_distance,
    compute_obb_ttc,
)
from marl_decision.envs.reward import RewardCalculator, RewardConfig
from marl_decision.envs.route_generator import EpisodeRoutePlan, RouteGenerator
from marl_decision.envs.static_row import (
    StaticJunctionLink,
    StaticJunctionRowTable,
    build_static_junction_row_table,
)
from marl_decision.envs.sumo_backend import SumoBackend, SumoBackendConfig
from marl_decision.envs.visibility import compute_cyclist_visibility


class AVCyclistParallelEnv(ParallelEnv):
    """Multi-agent SUMO environment with discrete high-level AV actions.

    Exposes:
    - ``observation_space(agent)`` and ``action_space(agent)`` required by PettingZoo's
      ``parallel_api_test``.
    - Fixed-capacity masked ``state()`` / ``state_space`` so CTDE critics (MAPPO / QMIX)
      handle mid-episode vehicle arrivals and transfer seamlessly across
      ``utbm_easy`` -> ``utbm_medium`` -> ``utbm_hard``.
    - Per-agent ``infos[agent]["action_mask"]`` (bool array of shape ``(num_actions,)``)
      masking invalid lane changes into non-existent or dedicated ``bicycle`` lanes
      (and enforcing red-light stopping when ``enforce_red_light_stop`` is enabled).
    - Switchable ``traci`` / ``libsumo`` SUMO backend and ``rl`` / ``idm`` / ``occluded_idm`` control modes.
    """

    metadata = {"name": "av_cyclist_sumo_v0", "render_modes": ["human"]}

    DEFAULT_ACTIONS: tuple[str, ...] = (
        "keep",
        "accel",
        "strong_accel",
        "decel",
        "yield_stop",
        "lane_left",
        "lane_right",
    )
    BASELINE_LANE_CHANGE_MODE: int = 1621
    RED_LIGHT_BRAKE_DECEL: float = 3.0
    RED_LIGHT_STOP_MARGIN_M: float = 1.5
    LANE_CHANGE_DURATION_S: float = 2.0
    # A network is flagged as gridlocked when all remaining vehicles stay below
    # this speed for at least GRIDLOCK_STALL_S seconds (normal TLS red stops are
    # <=42 s, so 60 s avoids flagging ordinary red-light queues).
    MOVING_SPEED_THRESHOLD: float = 0.1
    GRIDLOCK_STALL_S: float = 60.0

    def __init__(
        self,
        config: dict[str, Any],
        *,
        backend: str | None = None,
        control_mode: str | None = None,
        gui: bool | None = None,
        repo_root: str | Path | None = None,
    ) -> None:
        self.config: dict[str, Any] = copy.deepcopy(config)
        self._repo_root: Path = (
            Path(repo_root).resolve()
            if repo_root is not None
            else Path(__file__).resolve().parents[3]
        )

        sim_cfg = self.config.setdefault("sim", {})
        if backend is not None:
            sim_cfg["backend"] = str(backend)
        if gui is not None:
            sim_cfg["gui"] = bool(gui)

        self.mode: str = str(sim_cfg.get("mode", "offline"))
        self.backend_name: str = str(sim_cfg.get("backend", "traci"))
        self.gui: bool = bool(sim_cfg.get("gui", False))
        self.render_mode: str | None = "human" if self.gui else None
        self.sim_step_length: float = float(sim_cfg.get("sim_step_length", 0.1))
        self.action_repeat: int = int(sim_cfg.get("action_repeat", 2))
        self.collision_check_junctions: bool = bool(
            sim_cfg.get("collision_check_junctions", True)
        )
        self.collision_mingap_factor: float = float(
            sim_cfg.get("collision_mingap_factor", 0.0)
        )
        self.collision_action: str = str(sim_cfg.get("collision_action", "warn"))
        self.time_to_teleport: int = int(sim_cfg.get("time_to_teleport", -1))
        self.randomize_tls_phase: bool = bool(sim_cfg.get("randomize_tls_phase", True))
        self._base_seed: int = int(sim_cfg.get("seed", 42))

        act_cfg = self.config.get("action", {})
        self.action_names: list[str] = list(act_cfg.get("actions", self.DEFAULT_ACTIONS))
        self.num_actions: int = len(self.action_names)
        self._action_to_idx: dict[str, int] = {
            name: idx for idx, name in enumerate(self.action_names)
        }
        self._keep_idx: int | None = self._action_to_idx.get("keep")
        self._mild_accel_idx: int | None = self._action_to_idx.get("mild_accel")
        self._accel_idx: int | None = self._action_to_idx.get("accel")
        self._strong_accel_idx: int | None = self._action_to_idx.get("strong_accel")
        self._mild_decel_idx: int | None = self._action_to_idx.get("mild_decel")
        self._decel_idx: int | None = self._action_to_idx.get("decel")
        self._yield_idx: int | None = self._action_to_idx.get("yield_stop")
        self._left_idx: int | None = self._action_to_idx.get("lane_left")
        self._right_idx: int | None = self._action_to_idx.get("lane_right")
        self.use_action_mask: bool = bool(act_cfg.get("use_action_mask", True))
        self.enforce_red_light_stop: bool = bool(act_cfg.get("enforce_red_light_stop", True))
        self.av_speed_mode: int = int(act_cfg.get("av_speed_mode", 6))
        self.baseline_speed_mode: int = int(act_cfg.get("baseline_speed_mode", 31))
        self.av_lane_change_mode: int = int(act_cfg.get("av_lane_change_mode", 256))
        self.baseline_lane_change_mode: int = int(
            act_cfg.get("baseline_lane_change_mode", self.BASELINE_LANE_CHANGE_MODE)
        )
        self.mild_accel_delta: float = float(act_cfg.get("mild_accel_delta", 0.65))
        self.accel_delta: float = float(act_cfg.get("accel_delta", 2.0))
        self.strong_accel_delta: float = float(act_cfg.get("strong_accel_delta", 2.5))
        self.mild_decel_delta: float = float(act_cfg.get("mild_decel_delta", -0.65))
        self.decel_delta: float = float(act_cfg.get("decel_delta", -1.0))
        self.yield_decel: float = float(act_cfg.get("yield_decel", -3.5))
        self.max_speed: float = float(act_cfg.get("max_speed", 13.89))
        self.motorized_row_guard: bool = bool(act_cfg.get("motorized_row_guard", False))
        self.smooth_accel_alpha: float = float(
            min(1.0, max(0.05, float(act_cfg.get("smooth_accel_alpha", 1.0))))
        )
        self.smooth_yield_alpha: float = float(
            min(1.0, max(0.10, float(act_cfg.get("smooth_yield_alpha", 1.0))))
        )
        self.max_jerk_mps3: float = max(0.0, float(act_cfg.get("max_jerk_mps3", 0.0)))
        self.brake_release_jerk_mps3: float = max(
            0.5, float(act_cfg.get("brake_release_jerk_mps3", 3.2))
        )
        self.strict_box_deadlock_break: bool = bool(act_cfg.get("strict_box_deadlock_break", False))
        self.smooth_red_light: bool = bool(act_cfg.get("smooth_red_light", False))
        self.occ_stationary_ttc_speed_mps: float = max(
            0.0, float(act_cfg.get("occ_stationary_ttc_speed_mps", 2.5))
        )

        resolved_mode = (
            str(control_mode)
            if control_mode is not None
            else str(act_cfg.get("control_mode", "rl"))
        )
        self.control_mode: str = "rl"
        self.set_control_mode(resolved_mode)

        obs_cfg_dict = self.config.get("observation", {})
        self.obs_config = ObservationConfig.from_dict(
            obs_cfg_dict,
            max_speed=self.max_speed,
        )
        self.obs_builder = ObservationBuilder(self.obs_config)

        rew_cfg_dict = self.config.get("reward", {})
        self.reward_config = RewardConfig.from_dict(
            rew_cfg_dict,
            max_speed=self.max_speed,
            cyclist_vclass=self.obs_config.cyclist_vclass,
        )
        self.reward_calculator = RewardCalculator(self.reward_config)

        scenario_cfg = self.config.get("scenario", {})
        num_avs = int(scenario_cfg.get("num_avs", 0))
        num_cyclists = int(scenario_cfg.get("num_cyclists", 0))
        num_hdvs = int(scenario_cfg.get("num_hdvs", 0))
        if num_avs > self.obs_config.max_global_avs:
            raise ValueError(
                f"scenario.num_avs ({num_avs}) exceeds observation.max_global_avs "
                f"({self.obs_config.max_global_avs}); increase max_global_avs to avoid "
                f"silently truncating global CTDE state slots."
            )
        if num_cyclists > self.obs_config.max_global_cyclists:
            raise ValueError(
                f"scenario.num_cyclists ({num_cyclists}) exceeds observation.max_global_cyclists "
                f"({self.obs_config.max_global_cyclists}); increase max_global_cyclists to avoid "
                f"silently truncating global CTDE state slots."
            )
        if num_hdvs > self.obs_config.max_global_hdvs:
            raise ValueError(
                f"scenario.num_hdvs ({num_hdvs}) exceeds observation.max_global_hdvs "
                f"({self.obs_config.max_global_hdvs}); increase max_global_hdvs to avoid "
                f"silently truncating global CTDE state slots."
            )
        self.max_steps: int = int(scenario_cfg.get("max_steps", 400))
        self.possible_agents: list[str] = [f"av_{i}" for i in range(num_avs)]
        self._av_id_set: set[str] = set(self.possible_agents)
        self.agents: list[str] = []

        self._observation_spaces: dict[str, spaces.Box] = {
            agent: spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.obs_builder.obs_dim,),
                dtype=np.float32,
            )
            for agent in self.possible_agents
        }
        self._action_spaces: dict[str, spaces.Discrete] = {
            agent: spaces.Discrete(self.num_actions) for agent in self.possible_agents
        }
        self._state_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_builder.state_dim,),
            dtype=np.float32,
        )

        # Resolve SUMO file paths and prepare backend adapter
        self._net_path: Path | None = self._resolve_optional_path(sim_cfg.get("net_file"))
        self._route_path: Path | None = self._resolve_optional_path(sim_cfg.get("route_file"))
        self._sumocfg_path: Path | None = self._resolve_optional_path(sim_cfg.get("sumocfg_file"))

        backend_cfg_dict = dict(sim_cfg)
        backend_cfg_dict["collision_mingap_factor"] = self.collision_mingap_factor
        backend_cfg_dict["net_file"] = str(self._net_path) if self._net_path is not None else None
        backend_cfg_dict["route_file"] = (
            str(self._route_path) if self._route_path is not None else None
        )
        if self._sumocfg_path is not None:
            backend_cfg_dict["sumocfg_file"] = str(self._sumocfg_path)
        self._backend_config = SumoBackendConfig.from_dict(backend_cfg_dict)
        self._backend = SumoBackend(self._backend_config)

        # Lazily initialized network & route generator (fast __init__ for unit tests)
        self._net: sumolib.net.Net | None = None
        self._static_row: StaticJunctionRowTable | None = None
        self._row_context: Any | None = None
        self._snapshot_static_cache: SnapshotStaticCache | None = None
        self._route_generator: RouteGenerator | None = None
        if self.obs_builder.needs_row_context:
            self._ensure_row_context_loaded(required=False)
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._last_tmp_rou_path: Path | None = None
        self._episode_counter: int = 0

        # Episode runtime state
        self._rng: np.random.Generator = np.random.default_rng(self._base_seed)
        self._step_count: int = 0
        self._drained_substeps: int = 0
        self._current_plan: EpisodeRoutePlan | None = None
        self._zone_center_xy: tuple[float, float] = (0.0, 0.0)
        self._connector_edge_ids: list[str] = []
        self._vclass_cache: dict[str, str] = {}
        self._route_cache: dict[str, tuple[str, ...]] = {}
        self._last_action_masks: dict[str, np.ndarray] = {}
        self._configured_avs: set[str] = set()
        self._spawned_avs: set[str] = set()
        self._expected_cyclists: set[str] = set()
        self._spawned_cyclists: set[str] = set()
        self._finished_cyclists: set[str] = set()
        self._removed_vehicles: set[str] = set()
        self._last_snapshot: SimSnapshot | None = None
        self._last_movement_sim_time: float = -1.0
        self._gridlock: bool = False
        self._occluded_idm_blind_substeps: int = 0
        self._prev_cmd_accel: dict[str, float] = {}
        self._speed_cmd_failures: int = 0
        self._speed_cmd_failure_reasons: dict[str, int] = {}
        self._last_speed_cmd_error: str | None = None
        self._metrics_tracker = MetricsTracker(
            ttc_threshold=self.reward_config.ttc_threshold,
            cyclist_vclass=self.obs_config.cyclist_vclass,
            ttc_horizon=self.obs_config.ttc_horizon,
            ttc_margin=self.obs_config.ttc_margin,
            step_length=self.sim_step_length,
        )
        self._last_episode_metrics: EpisodeMetrics | None = None

    def _resolve_optional_path(self, raw_path: str | Path | None) -> Path | None:
        if not raw_path:
            return None
        path = Path(raw_path)
        if path.is_absolute():
            return path
        if path.exists():
            return path.resolve()
        candidate = (self._repo_root / path).resolve()
        return candidate

    def _resolve_net_path_from_sumocfg(self) -> Path | None:
        """Extract and resolve ``<net-file value="..."/>`` from ``self._sumocfg_path``."""
        if self._sumocfg_path is None or not self._sumocfg_path.exists():
            return None
        try:
            root = ET.parse(self._sumocfg_path).getroot()
        except Exception:
            return None
        net_elem = root.find(".//net-file")
        if net_elem is None:
            return None
        raw_val = (net_elem.attrib.get("value") or "").strip()
        if not raw_val:
            return None
        net_path = Path(raw_val)
        if not net_path.is_absolute():
            net_path = (self._sumocfg_path.parent / net_path).resolve()
        return net_path

    def _resolve_sumolib_net_path(self) -> Path | None:
        """Return network XML path for ``sumolib`` (explicit ``sim.net_file`` or ``sumocfg`` fallback)."""
        if self._net_path is not None:
            return self._net_path
        return self._resolve_net_path_from_sumocfg()

    def _ensure_row_context_loaded(self, *, required: bool = True) -> None:
        """Build ``RowContext`` once from the resolved SUMO net file when M1 switches are enabled."""
        if not self.obs_builder.needs_row_context:
            return
        if self._row_context is not None:
            self.obs_builder.row_context = self._row_context
            return
        sumolib_net_path = self._resolve_sumolib_net_path()
        if sumolib_net_path is None or not sumolib_net_path.exists():
            if required:
                raise FileNotFoundError(
                    f"SUMO network file not found for M1 RowContext: {sumolib_net_path}"
                )
            return
        from marl_decision.envs.row_features import RowContext

        self._row_context = RowContext.from_net_file(sumolib_net_path)
        self.obs_builder.row_context = self._row_context

    def _ensure_network_loaded(self) -> None:
        """Lazily load ``sumolib`` network and ``RouteGenerator`` once per env instance."""
        if self._net is None:
            sumolib_net_path = self._resolve_sumolib_net_path()
            if sumolib_net_path is None or not sumolib_net_path.exists():
                raise FileNotFoundError(
                    f"SUMO network file not found: {sumolib_net_path}"
                )
            self._net = sumolib.net.readNet(str(sumolib_net_path))
            self._static_row = build_static_junction_row_table(sumolib_net_path)
            self._snapshot_static_cache = SnapshotStaticCache(self._net)
        elif self._static_row is None:
            sumolib_net_path = self._resolve_sumolib_net_path()
            if sumolib_net_path is not None and sumolib_net_path.exists():
                self._static_row = build_static_junction_row_table(sumolib_net_path)
        if self._snapshot_static_cache is None and self._net is not None:
            self._snapshot_static_cache = SnapshotStaticCache(self._net)
        if self.obs_builder.needs_row_context:
            self._ensure_row_context_loaded(required=True)

        if self._route_generator is None and self.mode == "offline":
            self._route_generator = RouteGenerator.from_env_config(
                self.config,
                repo_root=self._repo_root,
                net=self._net,
            )
            self._zone_center_xy = self._route_generator.zone_center_xy
            self._connector_edge_ids = list(self._route_generator.connector_edge_ids)
        elif self._zone_center_xy == (0.0, 0.0) and self._net is not None:
            bbox = self._net.getBoundary()
            self._zone_center_xy = (
                0.5 * (float(bbox[0]) + float(bbox[2])),
                0.5 * (float(bbox[1]) + float(bbox[3])),
            )

    def set_control_mode(self, mode: str) -> None:
        """Switch AV control mode between ``"rl"``, ``"idm"``, and ``"occluded_idm"``."""
        normalized = str(mode).strip().lower()
        if normalized not in ("rl", "idm", "occluded_idm"):
            raise ValueError(
                f"Unsupported control_mode '{mode}'. Expected 'rl', 'idm', or 'occluded_idm'."
            )
        self.control_mode = normalized

    @property
    def obs_version(self) -> str:
        return self.obs_builder.obs_version

    @property
    def shield_obs_dim(self) -> int:
        return self.obs_builder.shield_obs_dim

    @property
    def shield_ego_dim(self) -> int:
        return self.obs_builder.shield_ego_dim

    @property
    def shield_max_cyclists(self) -> int:
        return self.obs_builder.shield_max_cyclists

    @property
    def zone_center_xy(self) -> tuple[float, float]:
        return self._zone_center_xy

    @property
    def connector_edge_ids(self) -> list[str]:
        return list(self._connector_edge_ids)

    @property
    def state_space(self) -> gym.spaces.Space:
        return self._state_space

    def observation_space(self, agent: str) -> gym.spaces.Space:
        if agent not in self._observation_spaces:
            self._observation_spaces[agent] = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.obs_builder.obs_dim,),
                dtype=np.float32,
            )
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> gym.spaces.Discrete:
        if agent not in self._action_spaces:
            self._action_spaces[agent] = spaces.Discrete(self.num_actions)
        return self._action_spaces[agent]

    def state(self, snapshot: SimSnapshot | None = None) -> np.ndarray:
        """Return fixed-capacity zone-relative global CTDE state vector of shape ``(state_dim,)``."""
        snap = snapshot if snapshot is not None else self._last_snapshot
        if snap is None:
            return np.zeros(self.obs_builder.state_dim, dtype=np.float32)
        return self.obs_builder.build_state(
            snap,
            self._zone_center_xy,
            av_ids=self.possible_agents,
        )

    def get_episode_metrics(self) -> EpisodeMetrics:
        """Return completed episode metrics (or current accumulated metrics mid-episode)."""
        if self._last_episode_metrics is not None:
            return self._last_episode_metrics
        self._metrics_tracker.set_episode_flags(
            occluded_idm_blind_substeps=self._occluded_idm_blind_substeps
        )
        return self._metrics_tracker.compute()

    # ------------------------------------------------------------------
    # Action masking & red-light safety helpers
    # ------------------------------------------------------------------
    def _idx(self, action_name: str, fallback: int) -> int:
        return self._action_to_idx.get(action_name, fallback)

    def _opt_idx(self, action_name: str) -> int | None:
        return self._action_to_idx.get(action_name)

    def _adjacent_lane_id(self, veh: VehicleState, delta: int) -> str | None:
        """Return SUMO lane ID for ``lane_index + delta`` on the current edge, or None."""
        if veh.is_in_junction or not veh.road_id or veh.road_id.startswith(":"):
            return None
        target_idx = int(veh.lane_index) + int(delta)
        if target_idx < 0:
            return None
        if self._net is not None:
            try:
                lanes = self._net.getEdge(veh.road_id).getLanes()
                if 0 <= target_idx < len(lanes):
                    return str(lanes[target_idx].getID())
                return None
            except Exception:
                return None
        return f"{veh.road_id}_{target_idx}"

    def _get_best_lane_continuation_map(
        self,
        agent: str,
        veh: VehicleState,
        snapshot: SimSnapshot | None,
    ) -> dict[str, bool] | None:
        """Query SUMO ``getBestLanes`` continuation flags when running live in RL mode.

        Returns ``None`` when no live SUMO state applies (e.g., unit tests with synthetic
        snapshots or non-RL mode), so callers gracefully fall back to static ``sumolib``
        passenger-permission checks.
        """
        if self.control_mode != "rl" or not self._backend.is_running:
            return None
        if agent in self._removed_vehicles:
            return None
        if veh.is_in_junction or not veh.road_id or veh.road_id.startswith(":"):
            return None
        if snapshot is not None and snapshot is not self._last_snapshot:
            return None
        try:
            best_lanes = self._backend.conn.vehicle.getBestLanes(agent)
        except Exception:
            return None
        if not best_lanes:
            return None
        continuation: dict[str, bool] = {}
        for entry in best_lanes:
            if len(entry) >= 5:
                continuation[str(entry[0])] = bool(entry[4])
        return continuation if continuation else None

    def _adjacent_lane_allows_passenger(self, veh: VehicleState, delta: int) -> bool:
        """Check via ``sumolib`` whether ``lane_index + delta`` exists and allows ``passenger``."""
        if veh.is_in_junction or not veh.road_id or veh.road_id.startswith(":"):
            return False

        target_idx = int(veh.lane_index) + int(delta)
        if target_idx < 0:
            return False

        if self._net is None:
            sumolib_net_path = self._resolve_sumolib_net_path()
            if sumolib_net_path is not None and sumolib_net_path.exists():
                self._net = sumolib.net.readNet(str(sumolib_net_path))

        if self._net is not None:
            try:
                edge = self._net.getEdge(veh.road_id)
                lanes = edge.getLanes()
                if 0 <= target_idx < len(lanes):
                    return bool(lanes[target_idx].allows("passenger"))
                return False
            except Exception:
                return False

        # Fallback when no sumolib net is loaded (e.g., pure synthetic test without net file)
        return target_idx < max(1, int(veh.num_lanes))

    def _needs_red_light_stop(self, veh: VehicleState) -> bool:
        """Return True when approaching a red/yellow traffic light that requires stopping.

        Distinguishes yellow (``"y"`` / ``"Y"``) from red (``"r"`` / ``"R"``):
        - Yellow dilemma zone: if ``veh.tls_dist < d_min_stop`` where
          ``d_min_stop = v^2 / (2 * |yield_decel|) + 1.5``, the AV cannot physically stop
          before the stop line and is allowed to clear the intersection safely.
        - Yellow outside dilemma zone: stop only when ``d_min_stop <= veh.tls_dist <= stop_trigger_dist``.
        - Red (or other non-green states): stop when ``veh.tls_dist <= stop_trigger_dist``.
        """
        if not self.enforce_red_light_stop:
            return False
        if veh.is_in_junction or veh.tls_is_green_or_none:
            return False

        speed = max(0.0, float(veh.speed))
        tls_dist = float(veh.tls_dist)
        red_decel = 2.0 if self.smooth_red_light else self.RED_LIGHT_BRAKE_DECEL
        stop_trigger_dist = max(
            8.0,
            (speed * speed) / (2.0 * red_decel) + (4.5 if self.smooth_red_light else 4.0),
        )

        if veh.tls_state in ("y", "Y"):
            max_brake = max(0.5, abs(float(self.yield_decel)))
            stop_margin = 0.5 if self.smooth_red_light else self.RED_LIGHT_STOP_MARGIN_M
            d_min_stop = (speed * speed) / (2.0 * max_brake) + stop_margin
            if tls_dist < d_min_stop:
                return False
            return d_min_stop <= tls_dist <= stop_trigger_dist

        if self.smooth_red_light:
            # Allow AVs that slowed early to roll smoothly all the way up to the stop line
            # (~0.5-1.0m) instead of getting trapped 4-6m short with accel masked out.
            if tls_dist > stop_trigger_dist:
                return False
            safe_v = self._red_light_safe_speed(veh)
            return tls_dist <= 1.1 or speed >= max(0.0, safe_v - 0.15)

        return tls_dist <= stop_trigger_dist

    def _red_light_safe_speed(self, veh: VehicleState) -> float:
        """Kinematic stopping speed envelope to halt before the stop line."""
        stop_margin = 0.5 if self.smooth_red_light else self.RED_LIGHT_STOP_MARGIN_M
        rem_dist = max(0.0, float(veh.tls_dist) - stop_margin)
        red_decel = 2.0 if self.smooth_red_light else self.RED_LIGHT_BRAKE_DECEL
        return math.sqrt(2.0 * red_decel * rem_dist)

    def get_action_mask(
        self,
        agent: str,
        snapshot: SimSnapshot | None = None,
    ) -> np.ndarray:
        """Return boolean mask of shape ``(num_actions,)`` for valid discrete AV actions.

        - Waiting-to-spawn (or inactive) AVs receive a valid ``keep``-only dummy mask.
        - Active AVs always allow ``decel`` (3) and ``yield_stop`` (4) so the mask is
          never all-False.
        - ``lane_left`` (5) and ``lane_right`` (6) are enabled only when the adjacent lane
          exists on the current edge, permits ``vClass="passenger"``, AND (when live SUMO
          ``getBestLanes`` is available in RL mode) allows route continuation.
        - When ``enforce_red_light_stop=True`` and stopping for a red/yellow signal is
          required, ``keep`` (0), ``accel`` (1), and ``strong_accel`` (2) are masked out.
        """
        mask = np.zeros(self.num_actions, dtype=bool)
        keep_idx = self._keep_idx
        mild_accel_idx = self._mild_accel_idx
        accel_idx = self._accel_idx
        strong_accel_idx = self._strong_accel_idx
        mild_decel_idx = self._mild_decel_idx
        decel_idx = self._decel_idx
        yield_idx = self._yield_idx
        left_idx = self._left_idx
        right_idx = self._right_idx

        snap = snapshot if snapshot is not None else self._last_snapshot
        veh = snap.vehicles.get(agent) if snap is not None else None
        if veh is None:
            # Waiting-to-spawn or finished dummy state: keep-only valid mask.
            if keep_idx is not None:
                mask[keep_idx] = True
            elif self.num_actions > 0:
                mask[0] = True
            return mask

        if not self.use_action_mask:
            mask[:] = True
            return mask

        # Base longitudinal actions
        if keep_idx is not None:
            mask[keep_idx] = True
        if mild_accel_idx is not None:
            mask[mild_accel_idx] = True
        if accel_idx is not None:
            mask[accel_idx] = True
        if strong_accel_idx is not None:
            mask[strong_accel_idx] = True
        if mild_decel_idx is not None:
            mask[mild_decel_idx] = True
        if decel_idx is not None:
            mask[decel_idx] = True
        if yield_idx is not None:
            mask[yield_idx] = True

        # Fast-reject lane-change checks BEFORE querying SUMO getBestLanes:
        # inside junctions or on single-lane edges no adjacent passenger lane exists.
        left_ok = (left_idx is not None) and self._adjacent_lane_allows_passenger(veh, +1)
        right_ok = (right_idx is not None) and self._adjacent_lane_allows_passenger(veh, -1)
        if left_ok or right_ok:
            best_lane_cont = self._get_best_lane_continuation_map(agent, veh, snapshot)
            if best_lane_cont is not None:
                if left_ok:
                    target_l = self._adjacent_lane_id(veh, +1)
                    if target_l is not None and target_l in best_lane_cont and not best_lane_cont[target_l]:
                        left_ok = False
                if right_ok:
                    target_r = self._adjacent_lane_id(veh, -1)
                    if target_r is not None and target_r in best_lane_cont and not best_lane_cont[target_r]:
                        right_ok = False
        if left_idx is not None:
            mask[left_idx] = left_ok
        if right_idx is not None:
            mask[right_idx] = right_ok

        # Red/yellow-light guard: forbid keep/mild_accel/accel/strong_accel when stop is required
        if self._needs_red_light_stop(veh):
            if keep_idx is not None:
                mask[keep_idx] = False
            if mild_accel_idx is not None:
                mask[mild_accel_idx] = False
            if accel_idx is not None:
                mask[accel_idx] = False
            if strong_accel_idx is not None:
                mask[strong_accel_idx] = False
            if mild_decel_idx is not None:
                mask[mild_decel_idx] = True
            if decel_idx is not None:
                mask[decel_idx] = True
            if yield_idx is not None:
                mask[yield_idx] = True

        # Defensive invariant: mask must never be all-False
        if not bool(mask.any()) and self.num_actions > 0:
            mask[yield_idx if yield_idx is not None else 0] = True

        return mask

    # ------------------------------------------------------------------
    # SUMO vehicle control helpers
    # ------------------------------------------------------------------
    def _configure_newly_departed_avs(self, conn: Any, departed_ids: tuple[str, ...] | list[str]) -> None:
        """Apply speedMode and laneChangeMode as soon as each AV enters SUMO."""
        active_set = set(conn.vehicle.getIDList())
        candidates = (set(departed_ids) | active_set) & self._av_id_set
        for vid in candidates:
            if vid in self._configured_avs or vid not in active_set:
                continue
            try:
                if self.control_mode in ("idm", "occluded_idm"):
                    conn.vehicle.setSpeedMode(vid, self.baseline_speed_mode)
                    conn.vehicle.setLaneChangeMode(vid, self.baseline_lane_change_mode)
                    conn.vehicle.setSpeed(vid, -1.0)
                else:
                    conn.vehicle.setSpeedMode(vid, self.av_speed_mode)
                    conn.vehicle.setLaneChangeMode(vid, self.av_lane_change_mode)
                self._configured_avs.add(vid)
            except Exception:
                continue

    def _edge_speed_limit(self, veh: VehicleState) -> float:
        """Return effective speed limit respecting SUMO's per-lane & junction turning limit."""
        allowed = float(veh.allowed_speed)
        if math.isfinite(allowed) and allowed > 0.0:
            return min(self.max_speed, max(0.0, allowed))

        max_v = min(self.max_speed, max(1.0, float(veh.max_speed)))
        if self._net is not None and veh.road_id and not veh.is_in_junction:
            try:
                edge_spd = float(self._net.getEdge(veh.road_id).getSpeed())
                if edge_spd > 0.0:
                    max_v = min(max_v, edge_spd)
            except Exception:
                pass
        return max_v

    def _remove_collided_vehicles(self, conn: Any, vehicle_ids: set[str]) -> None:
        """Remove collided vehicles (AVs, HDVs, cyclists) from SUMO to prevent stuck cascades."""
        if not vehicle_ids:
            return
        try:
            active_now = set(conn.vehicle.getIDList())
        except Exception:
            active_now = set()
        for vid in vehicle_ids:
            if not vid:
                continue
            if vid in active_now:
                try:
                    conn.vehicle.remove(vid)
                except Exception:
                    pass
            self._removed_vehicles.add(vid)
            if vid in self._expected_cyclists or vid in self._spawned_cyclists:
                self._finished_cyclists.add(vid)

    def _motorized_safe_speed_cap(
        self,
        conn: Any,
        agent: str,
        veh: VehicleState,
        current_vehicles: dict[str, VehicleState],
        *,
        upcoming_links_cache: dict[str, list[tuple[str, int, float, bool]]] | None = None,
        motorized_vehicles: Sequence[tuple[str, VehicleState]] | None = None,
        occupied_motor_vehicles: Sequence[tuple[str, VehicleState, str | None, str | None]] | None = None,
    ) -> float:
        """Compute non-privileged motorized-only speed cap (leader follow + junction RoW + turn ramp).

        Strictly ignores ALL cyclists (``vclass == cyclist_vclass``) so both visible and
        occluded cyclist safety remain 100% controlled by RL + Belief + PreSamplingShield.
        Only ever returns a speed upper bound (never actively accelerates or overrides braking).
        """
        raw_edge_v = self._edge_speed_limit(veh)
        v0 = max(0.0, float(veh.speed))
        v_cap = (
            max(raw_edge_v, v0 - 2.2 * float(self.sim_step_length))
            if (self.smooth_red_light and v0 > raw_edge_v)
            else raw_edge_v
        )
        r_range = float(self.obs_config.perception_range)
        cyc_vclass = self.obs_config.cyclist_vclass

        # 1. Smooth turn-entry lookahead ramp so approaching turns glide smoothly down
        #    at -1.8 m/s^2 from cruise speed (~46m out) without a step-braking spike,
        #    including across short OSM turn-pocket split edges (<46m ahead on ego route).
        if not veh.is_in_junction:
            dist_to_turn: float | None = None
            if (
                0.0 <= float(veh.dist_to_junction) <= 46.0
                and (veh.next_turn_intent[0] > 0.5 or veh.next_turn_intent[2] > 0.5)
            ):
                dist_to_turn = float(veh.dist_to_junction)
            elif (
                self._net is not None
                and veh.route
                and 0 <= int(veh.route_index) < len(veh.route) - 1
            ):
                sc = self._snapshot_static_cache
                d_scan = max(0.0, float(veh.lane_length) - float(veh.lane_pos))
                n_r = len(veh.route)
                for r_i in range(int(veh.route_index), n_r - 1):
                    if d_scan > 46.0:
                        break
                    fe_id = veh.route[r_i]
                    te_id = veh.route[r_i + 1]
                    c_dir = sc.get_conn_dir(fe_id, te_id) if sc is not None else None
                    if c_dir in ("l", "L", "r", "R", "t"):
                        dist_to_turn = d_scan
                        break
                    e_len = sc.edge_lengths.get(te_id) if sc is not None else None
                    if e_len is None:
                        break
                    d_scan += float(e_len)
            if dist_to_turn is not None and 0.0 <= dist_to_turn <= 46.0:
                v_turn = 5.5
                turn_decel = 1.6 if self.smooth_red_light else 1.8
                d_rem = max(0.0, dist_to_turn - 1.0)
                v_turn_env = math.sqrt(v_turn * v_turn + 2.0 * turn_decel * d_rem)
                if self.smooth_red_light:
                    # Never drop faster than comfortable -2.0 m/s^2 on a turn-entry lookahead
                    v_turn_env = max(v_turn_env, v0 - 2.0 * float(self.sim_step_length))
                v_cap = min(v_cap, v_turn_env)

        # 2. Motorized-only car-following via SUMO getLeader + getFollowSpeed
        leader_id: str | None = None
        get_follow = getattr(conn.vehicle, "getFollowSpeed", None)
        if callable(get_follow):
            cached_ldr_id = getattr(veh, "_leader_id", None)
            if cached_ldr_id is not None:
                ldr = (cached_ldr_id, veh.leader_gap) if cached_ldr_id else None
            else:
                get_leader = getattr(conn.vehicle, "getLeader", None)
                if callable(get_leader):
                    try:
                        ldr = get_leader(agent, r_range)
                    except Exception:
                        ldr = None
                else:
                    ldr = None
            if ldr is not None and len(ldr) >= 2 and ldr[0] in current_vehicles:
                lv = current_vehicles[ldr[0]]
                if lv.vclass != cyc_vclass:
                    leader_id = str(ldr[0])
                    try:
                        # Pass true leader max decel (4.5 m/s^2) to SUMO getFollowSpeed.
                        # In smooth mode, layer a strictly speed-LOWERING comfortable kinematic
                        # envelope on top of getFollowSpeed so AVs start decelerating earlier
                        # at -1.8 m/s^2 instead of waiting until getFollowSpeed slams -4.5 m/s^2.
                        gap_l = max(0.0, float(ldr[1]))
                        v_l = max(0.0, float(lv.speed))
                        v_follow = get_follow(
                            agent,
                            v0,
                            gap_l,
                            v_l,
                            4.5,
                            lv.veh_id,
                        )
                        if math.isfinite(float(v_follow)):
                            vf = max(0.0, float(v_follow))
                            if self.smooth_red_light and gap_l > 4.0 and v0 > v_l + 0.5:
                                d_eff = max(0.0, gap_l - 2.5 - 0.6 * v0)
                                v_comf = math.sqrt(v_l * v_l + 2.0 * 1.8 * d_eff)
                                v_cap = min(v_cap, min(vf, v_comf))
                            else:
                                v_cap = min(v_cap, vf)
                    except Exception:
                        pass
                    # 2b. Motorized-only "Don't Block the Box" guard: if ego is approaching
                    #     a junction outside the box while its exit signal is RED and a
                    #     motorized leader is already stopped/slow inside the box ahead,
                    #     hold cleanly behind the entry stop line instead of trapping ego
                    #     in the middle of the intersection / median crossing.
                    if (
                        not veh.is_in_junction
                        and not veh.tls_is_green_or_none
                        and float(veh.tls_dist) <= 32.0
                        and 0.0 <= float(veh.dist_to_junction) <= 22.0
                        and lv.is_in_junction
                        and float(lv.speed) < 1.5
                        and float(ldr[1]) <= 20.0
                    ):
                        d_stop_box = max(0.0, float(veh.dist_to_junction) - 1.5)
                        v_cap = min(v_cap, math.sqrt(2.0 * 2.4 * d_stop_box))

        static_row = self._static_row
        ego_links: list[tuple[str, int, float, bool]] | None = None
        ego_link_dist_by_jid: dict[str, float] = {}
        if static_row is not None and len(current_vehicles) > 1:
            if upcoming_links_cache is not None and agent in upcoming_links_cache:
                ego_links = [item for item in upcoming_links_cache[agent] if item[2] <= 35.0]
            else:
                ego_links = static_row.upcoming_links(veh, max_dist=35.0)
            for jid_l, _lidx_l, dist_l, _in_box_l in ego_links:
                prev_d = ego_link_dist_by_jid.get(jid_l)
                if prev_d is None or dist_l < prev_d:
                    ego_link_dist_by_jid[jid_l] = float(dist_l)

        # 3. Motorized-only junction priority / stop-line right-of-way via SUMO
        #    getJunctionFoes (egoResponse=True -> minor yields to major; major never
        #    falsely stops for waiting minor vehicles) + getNextLinks state.
        s3_covered_jids: set[str] = set()
        s3_active_conflict_dist: dict[tuple[str, str], float] = {}
        get_foes = getattr(conn.vehicle, "getJunctionFoes", None)
        if callable(get_foes):
            try:
                foes = get_foes(agent, r_range)
            except Exception:
                foes = ()
            # Keep only the nearest active motorized foe per conflict via-lane (`f[6]`):
            # trailing vehicles queued 15-50m behind a stopped front car on the same lane
            # cannot teleport through it and must not lock an in-box ego vehicle at 0 m/s.
            nearest_foe_by_lane: dict[str, tuple[Any, VehicleState]] = {}
            for f in foes:
                if len(f) < 8 or f[0] not in current_vehicles:
                    continue
                fv = current_vehicles[f[0]]
                # Zero cyclist privilege: ignore every bicycle foe (visible or occluded)
                if fv.vclass == cyc_vclass:
                    continue
                ego_dist_f = float(f[1])
                foe_dist_f = float(f[2])
                foe_exit_f = float(f[4])
                if static_row is not None and f[5]:
                    f_jid = static_row.junction_id_for_internal(str(f[5]))
                    if f_jid is not None:
                        s3_covered_jids.add(f_jid)
                        if ego_dist_f >= -0.5 and foe_exit_f > 0.0:
                            prev_cd = s3_active_conflict_dist.get((f_jid, str(f[0])))
                            if prev_cd is None or foe_dist_f < prev_cd:
                                s3_active_conflict_dist[(f_jid, str(f[0]))] = foe_dist_f
                if ego_dist_f < -0.5 or foe_exit_f <= 0.0:
                    continue
                # If this vehicle is already our direct same-corridor leader past the
                # conflict point (foe_dist < -1.0), Section 2 getFollowSpeed already
                # maintains safe car-following; do not falsely freeze ego inside a
                # preceding carriageway box.
                if leader_id is not None and str(f[0]) == leader_id and foe_dist_f < -1.0:
                    continue
                foe_lane_key = str(f[6]) if f[6] else str(f[0])
                prev = nearest_foe_by_lane.get(foe_lane_key)
                if prev is None or foe_dist_f < float(prev[0][2]):
                    nearest_foe_by_lane[foe_lane_key] = (f, fv)

            for f, fv in nearest_foe_by_lane.values():
                ego_dist = float(f[1])
                foe_dist = float(f[2])
                foe_exit = float(f[4])
                ego_must_yield = bool(f[7])
                foe_speed = max(0.0, float(fv.speed))

                if ego_must_yield:
                    foe_ego_jid = (
                        static_row.junction_id_for_internal(str(f[5]))
                        if (static_row is not None and len(f) > 5 and f[5])
                        else None
                    )
                    ego_box_jid_s3 = (
                        static_row.is_in_motorized_junction_box(veh)
                        if (static_row is not None and veh.is_in_junction)
                        else None
                    )
                    ego_in_this_box = bool(
                        veh.is_in_junction
                        and (
                            foe_ego_jid is None
                            or ego_box_jid_s3 is None
                            or ego_box_jid_s3 == foe_ego_jid
                        )
                    )
                    # Minor / permissive arm: realistic gap acceptance (2.3s + 3m),
                    # with slight launch hysteresis when stopped outside this conflict
                    # box to avoid 0.1s creep-and-slam twitches.
                    if (not ego_in_this_box) and v0 < 0.35:
                        foe_window = max(13.0, foe_speed * 2.5 + 3.5)
                    else:
                        foe_window = max(12.0, foe_speed * 2.3 + 3.0)
                    foe_active = (foe_dist <= 3.0) or (
                        foe_dist <= foe_window and (foe_speed > 0.35 or foe_dist <= 6.0)
                    )
                    if foe_active:
                        d_obb_f = compute_obb_distance(veh, fv)
                        ego_exit = max(0.0, float(f[3]))
                        t_foe = foe_dist / max(foe_speed, 0.5)
                        t_ego_clear = (ego_exit + 2.0) / max(v0, 4.5)
                        in_box_clear_first = (
                            ego_in_this_box
                            and (not fv.is_in_junction)
                            and foe_dist > 8.0
                            and d_obb_f > 6.0
                            and t_foe > (t_ego_clear + 1.1)
                        )
                        in_box_foe_yielded = (
                            ego_in_this_box
                            and foe_speed < 0.20
                            and d_obb_f > 3.5
                            and (
                                (fv.is_in_junction and foe_dist > 0.5)
                                or ((not fv.is_in_junction) and foe_dist > 1.2)
                                or (
                                    fv.is_in_junction
                                    and foe_dist > -0.2
                                    and _obb_ttc_raw(
                                        veh.x,
                                        veh.y,
                                        3.0 * veh._ux,
                                        3.0 * veh._uy,
                                        veh._ux,
                                        veh._uy,
                                        veh._hl,
                                        veh._hw,
                                        veh._radius,
                                        fv.x,
                                        fv.y,
                                        fv.vx if fv.vx is not None else fv.speed * fv._ux,
                                        fv.vy if fv.vy is not None else fv.speed * fv._uy,
                                        fv._ux,
                                        fv._uy,
                                        fv._hl,
                                        fv._hw,
                                        fv._radius,
                                        0.225,
                                        2.5,
                                    )
                                    >= 2.5
                                )
                            )
                        )
                        if (
                            (not in_box_foe_yielded)
                            and self.strict_box_deadlock_break
                            and ego_in_this_box
                            and v0 < 0.25
                            and foe_speed < 0.20
                            and d_obb_f > 1.4
                            and _obb_ttc_raw(
                                veh.x,
                                veh.y,
                                3.0 * veh._ux,
                                3.0 * veh._uy,
                                veh._ux,
                                veh._uy,
                                veh._hl,
                                veh._hw,
                                veh._radius,
                                fv.x,
                                fv.y,
                                0.0,
                                0.0,
                                fv._ux,
                                fv._uy,
                                fv._hl,
                                fv._hw,
                                fv._radius,
                                0.225,
                                1.8,
                            )
                            >= 1.8
                        ):
                            in_box_foe_yielded = True
                        in_box_foe_braking_yield = (
                            ego_in_this_box
                            and (not fv.is_in_junction)
                            and foe_dist > 4.5
                            and d_obb_f > 5.0
                            and float(fv.accel) < -0.8
                            and ((foe_speed * foe_speed) / (2.0 * abs(float(fv.accel))))
                            < (foe_dist - 1.5)
                        )
                        if in_box_clear_first or in_box_foe_braking_yield:
                            pass
                        elif in_box_foe_yielded:
                            v_cap = min(v_cap, 3.0)
                        else:
                            if not veh.is_in_junction:
                                # Divided-boulevard two-stage staging: when the conflicting
                                # junction's entry stop bar is >= 7.0m past the immediate
                                # junction (a genuine median storage bay, never a 2m bike
                                # crossing) and the downstream exit signal is green/none,
                                # advance smoothly to the median yield bar instead of
                                # stalling outside the first non-conflicting carriageway.
                                foe_entry_dist = (
                                    ego_link_dist_by_jid.get(foe_ego_jid)
                                    if foe_ego_jid is not None
                                    else None
                                )
                                if (
                                    foe_entry_dist is not None
                                    and veh.tls_is_green_or_none
                                    and foe_entry_dist >= float(veh.dist_to_junction) + 7.0
                                ):
                                    stop_ref = min(ego_dist, foe_entry_dist)
                                else:
                                    stop_ref = min(ego_dist, float(veh.dist_to_junction))
                            else:
                                stop_ref = ego_dist
                            d_stop = max(0.0, stop_ref - 1.5)
                            v_cap = min(v_cap, math.sqrt(2.0 * 2.6 * d_stop))
                else:
                    # Major priority arm: never yield to waiting minor traffic outside
                    # the box; only cap for motorized foes already inside THIS conflict
                    # junction box (not waiting in an adjacent pure bicycle-crossing
                    # micro-junction such as :9873830132) and still clearing the corridor.
                    fv_in_conflict_box = fv.is_in_junction
                    if static_row is not None and (fv.road_id or fv.lane_id):
                        fv_box_jid = static_row.is_in_motorized_junction_box(fv)
                        foe_via_jid = (
                            static_row.junction_id_for_internal(str(f[6]))
                            if len(f) > 6 and f[6]
                            else None
                        )
                        if foe_via_jid is not None:
                            fv_in_conflict_box = fv_box_jid == foe_via_jid
                        else:
                            fv_in_conflict_box = fv_box_jid is not None
                    if (
                        fv_in_conflict_box
                        and foe_exit > 0.5
                        and foe_dist <= max(2.0, foe_speed * 0.8)
                        and not (self.strict_box_deadlock_break and foe_speed < 0.25 and foe_dist > 0.3)
                    ):
                        d_stop = max(0.0, ego_dist - 1.5)
                        v_cap = min(v_cap, math.sqrt(2.0 * 3.0 * d_stop))

        # 4. Stage 2A.2 static .net.xml multi-junction motorized-only RoW
        #    Looks ahead past 0.2m-2.2m cycleway micro-junctions (:9873830132/:9873830134)
        #    into the main unsignalized priority junction (:322634672 etc.) using SUMO's
        #    static <request response/foes> bitmasks indexed by intLanes.index(via_lane).
        #    Strictly ignores vclass == cyclist_vclass BEFORE link lookup (zero cyclist
        #    privilege; empty or bicycle-only foe links are never treated as conflicts).
        if static_row is not None and ego_links is not None and len(current_vehicles) > 1:
            fx_e, fy_e = veh._ux, veh._uy
            ego_curr_motor_jid = (
                static_row.is_in_motorized_junction_box(veh)
                if veh.is_in_junction
                else None
            )
            mot_items = (
                motorized_vehicles
                if motorized_vehicles is not None
                else tuple(
                    (oid, ov)
                    for oid, ov in current_vehicles.items()
                    if ov.vclass != cyc_vclass
                )
            )

            for jid, ego_lidx, ego_dist, ego_in_box in ego_links:
                if ego_in_box or jid not in static_row.motorized_conflict_junctions:
                    continue
                jtype = static_row.junction_types.get(jid, "")
                ego_link = static_row.junction_links[jid][ego_lidx]
                if not ego_link.resp_indices and not ego_link.foe_indices:
                    continue

                # Keep only the nearest motorized foe per conflicting link index on `jid`
                # so cars queued far behind a stopped front car do not cause phantom locks.
                nearest_by_lidx: dict[int, tuple[str, VehicleState, float, bool, float, float]] = {}
                for other_id, other in mot_items:
                    # Zero cyclist privilege: skip every bicycle before inspecting any link
                    if other_id == agent or other.vclass == cyc_vclass:
                        continue
                    dx_s = other.x - veh.x
                    dy_s = other.y - veh.y
                    if dx_s * dx_s + dy_s * dy_s > 4225.0:
                        continue

                    if upcoming_links_cache is not None and other_id in upcoming_links_cache:
                        other_links = upcoming_links_cache[other_id]
                    else:
                        other_links = static_row.upcoming_links(other, max_dist=48.0)
                        if upcoming_links_cache is not None:
                            upcoming_links_cache[other_id] = other_links

                    for foe_jid, foe_lidx, foe_dist, foe_in_box in other_links:
                        if foe_jid != jid:
                            continue
                        if (
                            foe_lidx in ego_link.resp_indices
                            and jtype != "traffic_light"
                            and leader_id is not None
                            and other_id == leader_id
                            and foe_in_box
                        ):
                            continue
                        eff_foe_dist = float(foe_dist)
                        if (
                            ego_curr_motor_jid is not None
                            and ego_curr_motor_jid != jid
                            and jid in s3_covered_jids
                        ):
                            s3_cd = s3_active_conflict_dist.get((jid, other_id))
                            if s3_cd is not None:
                                # When ego is already inside a DIFFERENT upstream motorized
                                # carriageway box (e.g. divided-boulevard turn from 321625750
                                # into the green median before 321625749 — NEVER a pure bike
                                # crossing like :9873830132 or :401529236!) and Section 3
                                # already tracks this exact (jid, other_id) foe, defer to
                                # Section 3's exact conflict-point stop bar so ego clears
                                # the upstream carriageway cleanly into the median.
                                if ego_dist <= 3.0 and ((not foe_in_box) or float(other.speed) > 1.5):
                                    continue
                                eff_foe_dist = max(eff_foe_dist, s3_cd)
                            elif (
                                foe_in_box
                                and float(other.speed) > 2.5
                                and compute_obb_distance(veh, other) > 2.5
                            ):
                                # SUMO's exact conflict geometry already confirmed this moving
                                # in-box foe has cleared our conflict zone (foe_exit <= 0).
                                continue
                        prev_entry = nearest_by_lidx.get(foe_lidx)
                        if prev_entry is None or eff_foe_dist < prev_entry[2]:
                            nearest_by_lidx[foe_lidx] = (
                                other_id,
                                other,
                                eff_foe_dist,
                                bool(foe_in_box),
                                dx_s,
                                dy_s,
                            )

                for foe_lidx, (other_id, other, foe_dist, foe_in_box, dx_s, dy_s) in nearest_by_lidx.items():
                    foe_speed = max(0.0, float(other.speed))
                    if foe_lidx in ego_link.resp_indices and jtype != "traffic_light":
                        # Minor / permissive arm on unsignalized priority junction:
                        # realistic gap acceptance (2.3s + 3m) matching Section 3.
                        foe_window = max(12.0, foe_speed * 2.3 + 3.0)
                        foe_active = (
                            foe_in_box
                            or (foe_dist <= 3.0)
                            or (foe_dist <= foe_window and (foe_speed > 0.35 or foe_dist <= 6.0))
                        )
                        if foe_active:
                            d_obb_s = compute_obb_distance(veh, other) if veh.is_in_junction else 0.0
                            if (
                                veh.is_in_junction
                                and (not foe_in_box)
                                and foe_dist > 4.5
                                and d_obb_s > 5.0
                                and float(other.accel) < -0.8
                                and ((foe_speed * foe_speed) / (2.0 * abs(float(other.accel))))
                                < (foe_dist - 1.5)
                            ):
                                pass
                            elif (
                                veh.is_in_junction
                                and (not foe_in_box)
                                and foe_speed < 0.20
                                and foe_dist > 1.2
                                and d_obb_s > 3.5
                            ):
                                v_cap = min(v_cap, 3.0)
                            else:
                                d_stop = max(0.0, ego_dist - 1.5)
                                v_cap = min(v_cap, math.sqrt(2.0 * 2.6 * d_stop))
                    elif foe_lidx in ego_link.foe_indices:
                        # Major priority arm (or TLS junction): NEVER yield to waiting
                        # minor traffic outside the box; only cap for a motorized foe
                        # already physically inside this junction box and ahead of ego.
                        rel_long_s = dx_s * fx_e + dy_s * fy_e
                        if foe_in_box and rel_long_s > -1.0:
                            d_stop = max(0.0, ego_dist - 1.5)
                            v_cap = min(v_cap, math.sqrt(2.0 * 3.0 * d_stop))

        # 5. Stage 2A.2 narrow 4a ONLY — motorized junction-box + short-edge overhanging-tail
        #    occupancy fallback (broad 4b deleted to prevent false stop-line braking).
        #    Scoped strictly to ego's current/target motorized conflict junction(s) so
        #    vehicles waiting in pure bicycle-crossing micro-junctions (:9873830132 /
        #    :9873830134 / :401529235 / :401529236) or adjacent non-target junctions never
        #    trigger cross-junction mutual deadlocks. Aligns low-speed in-box stalemate
        #    breaking with Section 3. Strictly ignores vclass == cyclist_vclass.
        near_junc = bool(veh.is_in_junction or float(veh.dist_to_junction) <= 35.0)
        if near_junc and len(current_vehicles) > 1:
            ego_has_topo = bool(veh.road_id or veh.lane_id or veh.route)
            if static_row is not None and ego_has_topo:
                ego_motor_jids: frozenset[str] | None = (
                    static_row.ego_target_motorized_junctions(veh, ego_links, max_dist=35.0)
                )
                ego_box_jid: str | None = static_row.is_in_motorized_junction_box(veh)
            else:
                ego_motor_jids = None
                ego_box_jid = "" if veh.is_in_junction else None

            if ego_motor_jids is None or ego_motor_jids:
                fx, fy = veh._ux, veh._uy
                lx, ly = -fy, fx
                ego_via_link: StaticJunctionLink | None = (
                    static_row.get_link_by_via(veh.lane_id)
                    if (static_row is not None and ego_box_jid is not None and veh.lane_id)
                    else None
                )

                if occupied_motor_vehicles is not None:
                    sec5_iter = occupied_motor_vehicles
                else:
                    sec5_list: list[tuple[str, VehicleState, str | None, str | None]] = []
                    for oid, ov in current_vehicles.items():
                        if ov.vclass == cyc_vclass:
                            continue
                        if static_row is not None and (ov.road_id or ov.lane_id):
                            o_occ = static_row.occupied_motorized_junction(ov)
                            if o_occ is None and not ov.is_in_junction:
                                continue
                            o_box = static_row.is_in_motorized_junction_box(ov) if o_occ is not None else None
                            sec5_list.append((oid, ov, o_occ, o_box))
                        elif ov.is_in_junction:
                            sec5_list.append((oid, ov, "", ""))
                    sec5_iter = sec5_list

                for other_id, other, other_occ_jid, other_box_jid in sec5_iter:
                    if other_id == agent or other.vclass == cyc_vclass:
                        continue
                    other_micro_overhang = False
                    if static_row is not None and (other.road_id or other.lane_id):
                        if other_occ_jid is None:
                            if ego_box_jid is not None and other.is_in_junction:
                                other_micro_overhang = True
                            else:
                                continue
                        elif ego_motor_jids is not None and other_occ_jid not in ego_motor_jids:
                            continue

                    dx = other.x - veh.x
                    dy = other.y - veh.y
                    if dx * dx + dy * dy > 1764.0:
                        continue
                    rel_long = dx * fx + dy * fy
                    if rel_long <= 0.0:
                        continue
                    rel_lat = dx * lx + dy * ly

                    if other_micro_overhang:
                        if abs(rel_lat) <= 3.2 and (
                            abs(rel_lat) < 2.2
                            or veh.next_turn_intent[0] > 0.5
                            or veh.next_turn_intent[2] > 0.5
                        ):
                            d_obb = compute_obb_distance(veh, other)
                            if d_obb < 1.5:
                                d_clear = max(0.0, d_obb - 1.2)
                                v_cap = min(v_cap, math.sqrt(2.0 * 2.4 * d_clear))
                        continue

                    ofx, ofy = other._ux, other._uy
                    cos_dt = ofx * fx + ofy * fy
                    sin_dt = ofx * lx + ofy * ly

                    # Exclude truly parallel same-direction adjacent lane (never a crossing conflict);
                    # keep angled merging/turning vehicles inside the junction box (e.g. cos_dt~0.81)
                    # eligible for OBB-TTC checks so fast approachers brake in time.
                    if cos_dt > 0.94 and abs(sin_dt) < 0.34 and abs(rel_lat) >= 2.2:
                        continue
                    # Exclude pure opposite-lane oncoming traffic in separate lane
                    if cos_dt < -0.90 and abs(sin_dt) < 0.20 and abs(rel_lat) >= 2.4:
                        continue

                    d_obb = compute_obb_distance(veh, other)
                    if d_obb < 34.0:
                        # Only skip clearly receding same-direction vehicles pulling away ahead
                        if (
                            self.smooth_red_light
                            and cos_dt > 0.70
                            and float(other.speed) >= v0 + 1.0
                            and d_obb > 6.0
                        ):
                            continue
                        # For slow foes in the outer occupancy corridor (2.2 < |rel_lat| <= 3.6 m),
                        # constant-velocity TTC can miss a corner overhanging ego's swept path if
                        # the foe stops abruptly; also test against a stationary foe hypothesis.
                        in_occ_corridor = abs(rel_lat) <= 2.2
                        if not in_occ_corridor and abs(rel_lat) <= 3.6:
                            if d_obb < 2.2:
                                in_occ_corridor = True
                            else:
                                ttc_occ = compute_obb_ttc(veh, other, margin=0.35, horizon=3.2)
                                if (
                                    self.occ_stationary_ttc_speed_mps > 0.0
                                    and float(other.speed) < self.occ_stationary_ttc_speed_mps
                                    and ttc_occ >= 3.0
                                ):
                                    ttc_occ = min(
                                        ttc_occ,
                                        _obb_ttc_raw(
                                            veh.x,
                                            veh.y,
                                            veh.vx if veh.vx is not None else veh.speed * veh._ux,
                                            veh.vy if veh.vy is not None else veh.speed * veh._uy,
                                            veh._ux,
                                            veh._uy,
                                            veh._hl,
                                            veh._hw,
                                            veh._radius,
                                            other.x,
                                            other.y,
                                            0.0,
                                            0.0,
                                            other._ux,
                                            other._uy,
                                            other._hl,
                                            other._hw,
                                            other._radius,
                                            0.175,
                                            3.2,
                                        ),
                                    )
                                in_occ_corridor = ttc_occ < 3.0
                        if in_occ_corridor:
                            same_box_foe_yielded = (
                                ego_box_jid is not None
                                and other_box_jid is not None
                                and ego_box_jid == other_box_jid
                                and float(other.speed) < 0.20
                            )
                            if same_box_foe_yielded and d_obb > 3.5:
                                # Aligned with Section 3 mutual in-box stalemate break
                                v_cap = min(v_cap, 3.0)
                            elif (
                                self.strict_box_deadlock_break
                                and same_box_foe_yielded
                                and d_obb > 0.65
                                and _obb_ttc_raw(
                                    veh.x,
                                    veh.y,
                                    3.0 * veh._ux,
                                    3.0 * veh._uy,
                                    veh._ux,
                                    veh._uy,
                                    veh._hl,
                                    veh._hw,
                                    veh._radius,
                                    other.x,
                                    other.y,
                                    0.0,
                                    0.0,
                                    other._ux,
                                    other._uy,
                                    other._hl,
                                    other._hw,
                                    other._radius,
                                    0.15,
                                    1.8,
                                )
                                >= 1.8
                            ):
                                # Stopped car inside the same box is clear of ego's forward path:
                                # creep out smoothly instead of locking both vehicles for 60s.
                                v_cap = min(v_cap, 3.2)
                            elif (
                                same_box_foe_yielded
                                and d_obb > 0.50
                                and abs(rel_lat) > 2.2
                                and static_row is not None
                                and ego_via_link is not None
                                and other.lane_id
                            ):
                                # Non-conflicting opposite/diverging in-box lanes with
                                # verified collision-free creep path (e.g. :322634672_0 vs _13)
                                other_via_link = static_row.get_link_by_via(other.lane_id)
                                non_conflicting = (
                                    other_via_link is not None
                                    and other_via_link.junction_id == ego_via_link.junction_id
                                    and (ego_via_link.from_edge, ego_via_link.from_lane)
                                    != (other_via_link.from_edge, other_via_link.from_lane)
                                    and other_via_link.link_index not in ego_via_link.resp_indices
                                    and other_via_link.link_index not in ego_via_link.foe_indices
                                    and ego_via_link.link_index not in other_via_link.resp_indices
                                    and ego_via_link.link_index not in other_via_link.foe_indices
                                )
                                if (
                                    non_conflicting
                                    and _obb_ttc_raw(
                                        veh.x,
                                        veh.y,
                                        2.5 * veh._ux,
                                        2.5 * veh._uy,
                                        veh._ux,
                                        veh._uy,
                                        veh._hl,
                                        veh._hw,
                                        veh._radius,
                                        other.x,
                                        other.y,
                                        other.vx if other.vx is not None else other.speed * other._ux,
                                        other.vy if other.vy is not None else other.speed * other._uy,
                                        other._ux,
                                        other._uy,
                                        other._hl,
                                        other._hw,
                                        other._radius,
                                        0.15,
                                        2.5,
                                    )
                                    >= 2.5
                                ):
                                    v_cap = min(v_cap, 2.5)
                                else:
                                    d_clear = max(0.0, d_obb - 1.6)
                                    v_cap = min(v_cap, math.sqrt(2.0 * 2.4 * d_clear))
                            else:
                                if (
                                    not veh.is_in_junction
                                    and d_obb <= float(veh.dist_to_junction) + 8.0
                                ):
                                    d_clear = max(
                                        0.0,
                                        min(float(veh.dist_to_junction) - 1.2, d_obb - 1.8),
                                    )
                                else:
                                    d_clear = max(0.0, d_obb - 1.6)
                                v_cap = min(v_cap, math.sqrt(2.0 * 2.4 * d_clear))

        return max(0.0, float(v_cap))

    def _apply_rl_substep_actions(
        self,
        conn: Any,
        step_agents: list[str],
        actions: dict[str, int],
        current_vehicles: dict[str, VehicleState],
        pre_step_masks: dict[str, np.ndarray],
        substep_idx: int,
    ) -> None:
        """Apply discrete RL speed/lane commands for one 0.1s physics sub-step."""
        keep_idx = self._keep_idx
        default_keep = keep_idx if keep_idx is not None else 0
        mild_accel_idx = self._mild_accel_idx
        accel_idx = self._accel_idx
        strong_accel_idx = self._strong_accel_idx
        mild_decel_idx = self._mild_decel_idx
        decel_idx = self._decel_idx
        yield_idx = self._yield_idx
        left_idx = self._left_idx
        right_idx = self._right_idx
        gentle_brake_actions = {i for i in (mild_decel_idx, decel_idx) if i is not None}
        braking_actions = {i for i in (mild_decel_idx, decel_idx, yield_idx) if i is not None}

        active_ids = set(conn.vehicle.getIDList())
        dt = float(self.sim_step_length)
        upcoming_links_cache: dict[str, list[tuple[str, int, float, bool]]] | None = (
            {} if (self.motorized_row_guard and self._static_row is not None) else None
        )
        motorized_vehicles: list[tuple[str, VehicleState]] | None = None
        occupied_motor_vehicles: list[tuple[str, VehicleState, str | None, str | None]] | None = None
        if self.motorized_row_guard and len(current_vehicles) > 1:
            cyc_vclass = self.obs_config.cyclist_vclass
            sr = self._static_row
            motorized_vehicles = []
            occupied_motor_vehicles = []
            for oid, ov in current_vehicles.items():
                if ov.vclass == cyc_vclass:
                    continue
                motorized_vehicles.append((oid, ov))
                if sr is not None and (ov.road_id or ov.lane_id):
                    o_occ = sr.occupied_motorized_junction(ov)
                    if o_occ is not None:
                        occupied_motor_vehicles.append(
                            (oid, ov, o_occ, sr.is_in_motorized_junction_box(ov))
                        )
                    elif ov.is_in_junction:
                        occupied_motor_vehicles.append((oid, ov, None, None))
                elif ov.is_in_junction:
                    occupied_motor_vehicles.append((oid, ov, "", ""))

        for agent in step_agents:
            if agent not in active_ids:
                continue
            veh = current_vehicles.get(agent)
            if veh is None:
                continue

            raw_act = int(actions.get(agent, default_keep))
            if not (0 <= raw_act < self.num_actions):
                raw_act = default_keep

            mask = pre_step_masks.get(agent)
            v0 = max(0.0, float(veh.speed))
            raw_max_v = self._edge_speed_limit(veh)
            # In smooth mode, avoid instantaneous -4.5 m/s^2 step-down slams when entering
            # a lower-speed internal junction lane; ramp smoothly down at -2.2 m/s^2.
            max_v = (
                max(raw_max_v, v0 - 2.2 * dt)
                if (self.smooth_red_light and v0 > raw_max_v)
                else raw_max_v
            )
            stop_for_red = self._needs_red_light_stop(veh)

            # Determine target speed for this 0.1s substep incrementally from current state
            taper_band = 3.0 if self.smooth_red_light else 1.5
            if strong_accel_idx is not None and raw_act == strong_accel_idx:
                a_cmd = self.strong_accel_delta
                if self.smooth_accel_alpha < 1.0 - 1e-9 and 0.0 < (max_v - v0) < taper_band:
                    a_cmd *= max(0.15, (max_v - v0) / taper_band)
                target_speed = min(max_v, v0 + a_cmd * dt)
            elif accel_idx is not None and raw_act == accel_idx:
                a_cmd = self.accel_delta
                if self.smooth_accel_alpha < 1.0 - 1e-9 and 0.0 < (max_v - v0) < taper_band:
                    a_cmd *= max(0.15, (max_v - v0) / taper_band)
                target_speed = min(max_v, v0 + a_cmd * dt)
            elif mild_accel_idx is not None and raw_act == mild_accel_idx:
                a_cmd = self.mild_accel_delta
                if self.smooth_accel_alpha < 1.0 - 1e-9 and 0.0 < (max_v - v0) < taper_band:
                    a_cmd *= max(0.15, (max_v - v0) / taper_band)
                target_speed = min(max_v, v0 + a_cmd * dt)
            elif mild_decel_idx is not None and raw_act == mild_decel_idx:
                target_speed = max(0.0, v0 + self.mild_decel_delta * dt)
            elif decel_idx is not None and raw_act == decel_idx:
                target_speed = max(0.0, v0 + self.decel_delta * dt)
            elif yield_idx is not None and raw_act == yield_idx:
                target_speed = max(0.0, v0 + self.yield_decel * dt)
            elif (left_idx is not None and raw_act == left_idx) or (
                right_idx is not None and raw_act == right_idx
            ):
                target_speed = min(max_v, v0)
                if substep_idx == 0 and not stop_for_red:
                    delta = +1 if raw_act == left_idx else -1
                    allowed_by_mask = mask is None or bool(mask[raw_act])
                    if allowed_by_mask and self._adjacent_lane_allows_passenger(veh, delta):
                        target_lane = int(veh.lane_index) + delta
                        try:
                            conn.vehicle.changeLane(
                                agent, target_lane, self.LANE_CHANGE_DURATION_S
                            )
                        except Exception:
                            pass
            else:
                # Default: keep current speed
                target_speed = min(max_v, v0)

            raw_target_speed = float(target_speed)

            # Optional smooth accel / yield filtering (strictly non-increasing vs RL target:
            # never accelerates above raw_target_speed).
            if (
                not stop_for_red
                and dt > 1e-6
                and (
                    (self.smooth_accel_alpha < 1.0 - 1e-9 and raw_act != yield_idx)
                    or (self.smooth_yield_alpha < 1.0 - 1e-9 and raw_act == yield_idx)
                    or self.max_jerk_mps3 > 0.0
                )
            ):
                a_raw = (raw_target_speed - v0) / dt
                prev_a = float(self._prev_cmd_accel.get(agent, a_raw))
                if raw_act == yield_idx:
                    # Smooth yield ramp: eliminate positive-accel lag, ramp braking smoothly
                    prev_brake = min(0.0, prev_a)
                    alpha_y = self.smooth_yield_alpha
                    a_eff = alpha_y * a_raw + (1.0 - alpha_y) * prev_brake
                    a_eff = min(a_eff, prev_brake)
                else:
                    # Eliminate dead-time launch lag when transitioning from braking/stop to accel
                    if a_raw > 0.0 and prev_a < 0.0:
                        prev_a = 0.0
                    a_smooth = self.smooth_accel_alpha * a_raw + (1.0 - self.smooth_accel_alpha) * prev_a
                    if raw_act in braking_actions:
                        if self.smooth_red_light and raw_act in gentle_brake_actions:
                            # Smoothly ramp into gentle decel (no 30 m/s^3 cliff from accel -> decel)
                            a_eff = max(a_raw, a_smooth) if a_smooth < a_raw else a_smooth
                        else:
                            a_eff = min(a_raw, a_smooth)
                    elif a_raw > 0.0:
                        a_eff = min(a_raw, max(0.0, a_smooth))
                    else:
                        a_eff = min(0.0, a_smooth)
                target_speed = (
                    max(0.0, min(max_v, v0 + a_eff * dt))
                    if (self.smooth_red_light and raw_act in gentle_brake_actions)
                    else min(raw_target_speed, max(0.0, v0 + a_eff * dt))
                )

            hard_cap: float | None = float(max_v) if self.smooth_red_light else None

            # Optional motorized-only low-level safety/RoW cap (strictly speed-lowering,
            # zero cyclist inspection, enabled on v2 presets only).
            if self.motorized_row_guard:
                motor_cap = self._motorized_safe_speed_cap(
                    conn,
                    agent,
                    veh,
                    current_vehicles,
                    upcoming_links_cache=upcoming_links_cache,
                    motorized_vehicles=motorized_vehicles,
                    occupied_motor_vehicles=occupied_motor_vehicles,
                )
                target_speed = min(target_speed, motor_cap)
                hard_cap = motor_cap if hard_cap is None else min(hard_cap, motor_cap)

            # Enforce red/yellow-light stop guard regardless of whether policy respected mask
            if stop_for_red:
                safe_stop_v = self._red_light_safe_speed(veh)
                hard_cap = safe_stop_v if hard_cap is None else min(hard_cap, safe_stop_v)
                if raw_act in braking_actions:
                    target_speed = min(target_speed, safe_stop_v)
                elif self.smooth_red_light:
                    # Smooth kinematic glide to red stop line without unprovoked -3.5 slam
                    gentle_v = max(0.0, v0 + min(self.decel_delta, -1.2) * dt)
                    target_speed = min(target_speed, gentle_v, safe_stop_v)
                else:
                    # Masked action (keep/accel/strong_accel/lane) overridden to safe stopping speed
                    braked_v = max(0.0, v0 + self.yield_decel * dt)
                    target_speed = min(target_speed, braked_v, safe_stop_v)
            elif (
                self.smooth_red_light
                and self.enforce_red_light_stop
                and (not veh.is_in_junction)
                and veh.tls_state in ("r", "R")
                and 0.0 <= float(veh.tls_dist) <= 45.0
            ):
                # Continuous kinematic envelope while creeping up to the red stop line
                safe_stop_v = self._red_light_safe_speed(veh)
                target_speed = min(target_speed, safe_stop_v)
                hard_cap = safe_stop_v if hard_cap is None else min(hard_cap, safe_stop_v)

            if self.max_jerk_mps3 > 0.0 and dt > 1e-6:
                a_post = (float(target_speed) - v0) / dt
                prev_a_post = float(self._prev_cmd_accel.get(agent, a_post))
                # Unified Waymo-style smooth actuator:
                # 1) Releasing brake (prev_a < 0 and rising): fast clean release (8.0 m/s^3 -> ~0.3s)
                #    so brake lights turn off immediately when pressing gas (never drags red lights).
                # 2) Normal acceleration ramp (prev_a >= 0): silky ISO comfort (max_jerk_mps3 ~ 1.4-1.6).
                # 3) Non-emergency braking onset: silky comfort ramp; emergency yield_stop is instant.
                if prev_a_post < 0.0 and a_post > prev_a_post:
                    max_up_da = self.brake_release_jerk_mps3 * dt
                    a_lim_up = min(a_post, prev_a_post + max_up_da)
                    # Once brake release crosses 0 into positive accel, smoothly cap positive onset
                    if prev_a_post < 0.0 < a_lim_up:
                        a_lim_up = min(a_lim_up, self.max_jerk_mps3 * dt)
                    target_speed = min(float(target_speed), max(0.0, v0 + a_lim_up * dt))
                    a_post = (float(target_speed) - v0) / dt
                elif a_post > prev_a_post:
                    up_jerk = 1.6 if (v0 < 3.5 and a_post > 0.0) else self.max_jerk_mps3
                    max_up_da = up_jerk * dt
                    if a_post > prev_a_post + max_up_da:
                        a_lim_up = prev_a_post + max_up_da
                        target_speed = min(float(target_speed), max(0.0, v0 + a_lim_up * dt))
                        a_post = (float(target_speed) - v0) / dt
                max_post_da = (1.15 * self.max_jerk_mps3) * dt
                if raw_act != yield_idx and a_post < prev_a_post - max_post_da and a_post > -3.4:
                    a_lim = max(-2.8, prev_a_post - max_post_da)
                    smoothed_v = max(float(target_speed), max(0.0, v0 + a_lim * dt))
                    cap_up = hard_cap if hard_cap is not None else max(max_v, float(target_speed))
                    target_speed = min(cap_up, smoothed_v)

            if hard_cap is not None:
                target_speed = min(target_speed, hard_cap)
            final_speed = max(0.0, float(target_speed))
            try:
                conn.vehicle.setSpeed(agent, final_speed)
            except Exception as exc:
                self._speed_cmd_failures += 1
                msg = str(exc).strip()
                reason = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
                self._speed_cmd_failure_reasons[reason] = (
                    self._speed_cmd_failure_reasons.get(reason, 0) + 1
                )
                self._last_speed_cmd_error = reason
                continue

            if dt > 1e-6:
                self._prev_cmd_accel[agent] = (final_speed - v0) / dt

    def _apply_occluded_idm_substep(
        self,
        conn: Any,
        step_agents: list[str],
        current_vehicles: dict[str, VehicleState],
    ) -> None:
        """Suppress SUMO omniscient yielding solely when active foes/leaders are LOS-occluded cyclists."""
        active_ids = set(conn.vehicle.getIDList())
        if not self.obs_config.cyclist_los_occlusion:
            for vid in step_agents:
                if vid in active_ids:
                    try:
                        conn.vehicle.setSpeedMode(vid, self.baseline_speed_mode)
                        conn.vehicle.setSpeed(vid, -1.0)
                    except Exception:
                        continue
            return

        r_range = float(self.obs_config.perception_range)
        cyc_vclass = self.obs_config.cyclist_vclass
        min_vis_ratio = float(self.obs_config.los_min_vis_ratio)
        num_rays = int(self.obs_config.los_num_rays)
        motorized_all = tuple(
            v for v in current_vehicles.values() if v.vclass != cyc_vclass
        )

        for vid in step_agents:
            if vid not in active_ids:
                continue
            ego = current_vehicles.get(vid)
            if ego is None:
                continue
            m_other = tuple(v for v in motorized_all if v.veh_id != vid)
            try:
                foes = conn.vehicle.getJunctionFoes(vid, r_range)
            except Exception:
                foes = ()
            resp_foes = [f for f in foes if len(f) > 7 and f[7] and f[0] in current_vehicles]

            has_vis_junc_foe = False
            has_occ_junc_cyc = False
            for f in resp_foes:
                fv = current_vehicles[f[0]]
                if fv.vclass != cyc_vclass:
                    has_vis_junc_foe = True
                    break
                vis = compute_cyclist_visibility(
                    ego,
                    fv,
                    m_other,
                    perception_range=r_range,
                    cyclist_vclass=cyc_vclass,
                    min_vis_ratio=min_vis_ratio,
                    num_rays=num_rays,
                )
                if vis.visible:
                    has_vis_junc_foe = True
                    break
                has_occ_junc_cyc = True

            try:
                ldr = conn.vehicle.getLeader(vid, r_range)
            except Exception:
                ldr = None
            has_occ_leader_cyc = False
            vis_leader: tuple[VehicleState, float] | None = None
            if ldr is not None and ldr[0] in current_vehicles:
                lv = current_vehicles[ldr[0]]
                if lv.vclass == cyc_vclass:
                    lvis = compute_cyclist_visibility(
                        ego,
                        lv,
                        m_other,
                        perception_range=r_range,
                        cyclist_vclass=cyc_vclass,
                        min_vis_ratio=min_vis_ratio,
                        num_rays=num_rays,
                    )
                    if lvis.visible:
                        vis_leader = (lv, float(ldr[1]))
                    else:
                        has_occ_leader_cyc = True
                else:
                    vis_leader = (lv, float(ldr[1]))

            if (has_occ_junc_cyc and not has_vis_junc_foe) or has_occ_leader_cyc:
                v_des = self._edge_speed_limit(ego)
                if vis_leader is not None:
                    try:
                        v_follow = conn.vehicle.getFollowSpeed(
                            vid,
                            float(ego.speed),
                            max(0.0, vis_leader[1]),
                            float(vis_leader[0].speed),
                            4.5,
                            vis_leader[0].veh_id,
                        )
                        v_des = min(v_des, max(0.0, float(v_follow)))
                    except Exception:
                        pass
                if self._needs_red_light_stop(ego):
                    v_des = min(v_des, self._red_light_safe_speed(ego))
                target_v = min(v_des, max(0.0, float(ego.speed) + 2.6 * float(self.sim_step_length)))
                try:
                    conn.vehicle.setSpeedMode(vid, 22)
                    conn.vehicle.setSpeed(vid, max(0.0, float(target_v)))
                    self._occluded_idm_blind_substeps += 1
                except Exception:
                    continue
            else:
                try:
                    conn.vehicle.setSpeedMode(vid, self.baseline_speed_mode)
                    conn.vehicle.setSpeed(vid, -1.0)
                except Exception:
                    continue

    def _record_cyclist_lifecycle(self, snap: SimSnapshot) -> None:
        """Track spawned and finished cyclists across substeps for unbiased post-episode drain."""
        cyc_vclass = self.obs_config.cyclist_vclass
        for vid, veh in snap.vehicles.items():
            if veh.vclass == cyc_vclass:
                self._spawned_cyclists.add(vid)
        for vid in snap.departed_ids:
            if vid in self._expected_cyclists:
                self._spawned_cyclists.add(vid)
        for vid in snap.arrived_ids:
            if vid in self._expected_cyclists or vid in self._spawned_cyclists:
                self._spawned_cyclists.add(vid)
                self._finished_cyclists.add(vid)
        for vid in list(self._spawned_cyclists - self._finished_cyclists):
            if vid not in snap.vehicles:
                self._finished_cyclists.add(vid)

    def _has_remaining_cyclists(self, conn: Any, snap: SimSnapshot | None) -> bool:
        """Return True if any cyclist is currently active in SUMO or still pending departure."""
        try:
            min_expected = int(conn.simulation.getMinExpectedNumber())
        except Exception:
            min_expected = 0
        if min_expected <= 0:
            return False

        cyc_vclass = self.obs_config.cyclist_vclass
        active_cyclists = (
            {vid for vid, veh in snap.vehicles.items() if veh.vclass == cyc_vclass}
            if snap is not None
            else set()
        )
        if active_cyclists:
            return True
        if self._expected_cyclists:
            return bool(self._expected_cyclists - self._finished_cyclists)
        return True

    def _update_motion_tracker(self, snap: SimSnapshot) -> None:
        """Track the most recent simulation time at which any vehicle was moving.

        Used together with :meth:`_is_gridlocked` to distinguish a genuine
        network gridlock (all remaining vehicles immobile for >=60 s) from a
        normal TLS red-light queue (<=42 s).
        """
        if not snap.vehicles:
            return
        if any(
            float(veh.speed) >= self.MOVING_SPEED_THRESHOLD
            for veh in snap.vehicles.values()
        ):
            self._last_movement_sim_time = float(snap.sim_time)
        elif self._last_movement_sim_time < 0.0:
            # First snapshot with vehicles but nothing moving yet (e.g. all
            # vehicles spawn behind a red light): anchor the stall timer here.
            self._last_movement_sim_time = float(snap.sim_time)

    def _is_gridlocked(
        self, sim_time: float, snap: SimSnapshot | None = None
    ) -> bool:
        """Return True if vehicles remain but nothing moved for GRIDLOCK_STALL_S."""
        current = self._last_snapshot if snap is None else snap
        if current is None or not current.vehicles:
            return False
        if self._last_movement_sim_time < 0.0:
            return False
        return (float(sim_time) - self._last_movement_sim_time) >= self.GRIDLOCK_STALL_S

    def drain_remaining_cyclists(
        self, max_extra_steps: int | None = None
    ) -> EpisodeMetrics:
        """Advance SUMO in 0.1s substeps after episode end so remaining cyclists finish.

        Designed for unbiased cyclist reporting (e.g. ``scripts/run_baseline.py``) without
        altering PettingZoo RL training termination semantics. Uses a safety cap of ``3000``
        0.1s substeps (300 s) when ``max_extra_steps`` is None, exiting immediately once no
        active/pending cyclists remain, and sets ``cyclist_drain_censored`` if any cyclists
        are still unfinished at cap exhaustion. Any leftover RL AVs are handed back to SUMO
        ``baseline_speed_mode`` (31) before stepping, and collisions during drain are
        forwarded cleanly to ``MetricsTracker`` without touching AV TTC/speed/queue stats.
        """
        if not self._backend.is_running:
            return self.get_episode_metrics()

        conn = self._backend.conn
        if max_extra_steps is None:
            extra_budget = 3000
        else:
            extra_budget = max(0, int(max_extra_steps))

        now = float(self._last_snapshot.sim_time) if self._last_snapshot is not None else 0.0
        already_gridlocked = self._is_gridlocked(now)
        if extra_budget <= 0 or not self._has_remaining_cyclists(conn, self._last_snapshot):
            censored = self._has_remaining_cyclists(conn, self._last_snapshot)
            self._gridlock = bool(self._gridlock or already_gridlocked)
            self._metrics_tracker.set_episode_flags(
                cyclist_drain_censored=censored,
                gridlock=already_gridlocked,
                occluded_idm_blind_substeps=self._occluded_idm_blind_substeps,
            )
            ep_metrics = self._metrics_tracker.compute()
            self._last_episode_metrics = ep_metrics
            return ep_metrics

        # If the link is already fully stalled (>= 60 s without any moving vehicle),
        # do not waste the full 3000-substep budget: flag the trailer and exit.
        if already_gridlocked:
            self._gridlock = True
            censored = self._has_remaining_cyclists(conn, self._last_snapshot)
            self._metrics_tracker.set_episode_flags(
                cyclist_drain_censored=censored,
                gridlock=True,
                occluded_idm_blind_substeps=self._occluded_idm_blind_substeps,
            )
            ep_metrics = self._metrics_tracker.compute()
            self._last_episode_metrics = ep_metrics
            return ep_metrics

        # If the episode ended by max_steps truncation while any RL AV is still active,
        # hand control back to SUMO's safe IDM so it does not stall or block cyclists.
        isolate_handed_over_avs = self.control_mode in ("rl", "occluded_idm")
        if isolate_handed_over_avs:
            active_now = set(conn.vehicle.getIDList())
            for aid in active_now & self._av_id_set:
                try:
                    conn.vehicle.setSpeedMode(aid, self.baseline_speed_mode)
                    conn.vehicle.setLaneChangeMode(aid, self.baseline_lane_change_mode)
                    conn.vehicle.setSpeed(aid, -1.0)
                except Exception:
                    continue

        cyc_vclass = self.obs_config.cyclist_vclass
        zero_connector_queues = {edge_id: 0 for edge_id in self._connector_edge_ids}

        for _ in range(extra_budget):
            if not self._has_remaining_cyclists(conn, self._last_snapshot):
                break

            self._backend.step()
            self._drained_substeps += 1
            snap = collect_snapshot(
                conn,
                av_ids=self.possible_agents,
                cyclist_vclass=cyc_vclass,
                net=self._net,
                perception_range=self.obs_config.perception_range,
                monitored_edges=self._connector_edge_ids,
                vclass_cache=self._vclass_cache,
                route_cache=self._route_cache,
                static_cache=self._snapshot_static_cache,
                only_av_allowed_speed=True,
            )
            self._last_snapshot = snap
            self._record_cyclist_lifecycle(snap)
            self._update_motion_tracker(snap)
            if self._is_gridlocked(snap.sim_time):
                self._gridlock = True
                break

            if self.collision_action == "warn" and snap.collisions:
                drain_collided: set[str] = set()
                for col in snap.collisions:
                    if col.collider:
                        drain_collided.add(col.collider)
                    if col.victim:
                        drain_collided.add(col.victim)
                self._remove_collided_vehicles(conn, drain_collided)

            cyc_vehicles = {
                vid: veh
                for vid, veh in snap.vehicles.items()
                if veh.vclass == cyc_vclass
            }
            known_cyclists = self._expected_cyclists | self._spawned_cyclists | set(cyc_vehicles)
            cyc_departed = tuple(
                vid for vid in snap.departed_ids if vid in known_cyclists
            )
            cyc_arrived = tuple(
                vid for vid in snap.arrived_ids if vid in known_cyclists
            )
            if isolate_handed_over_avs:
                handed_over_cols = tuple(
                    col
                    for col in snap.collisions
                    if col.collider in self._av_id_set or col.victim in self._av_id_set
                )
                forwarded_cols = tuple(
                    col
                    for col in snap.collisions
                    if col.collider not in self._av_id_set
                    and col.victim not in self._av_id_set
                )
                self._metrics_tracker.record_drain_handed_over_collisions(handed_over_cols)
            else:
                forwarded_cols = snap.collisions

            drain_snap = SimSnapshot(
                sim_time=snap.sim_time,
                vehicles=cyc_vehicles,
                collisions=forwarded_cols,
                departed_ids=cyc_departed,
                arrived_ids=cyc_arrived,
                av_ids=(),
                cyclist_ids=snap.cyclist_ids,
                edge_vehicle_counts=zero_connector_queues,
            )
            self._metrics_tracker.update(drain_snap)

        censored = self._has_remaining_cyclists(conn, self._last_snapshot)
        now = float(self._last_snapshot.sim_time) if self._last_snapshot is not None else 0.0
        gridlock = bool(self._gridlock or self._is_gridlocked(now))
        self._gridlock = gridlock
        self._metrics_tracker.set_episode_flags(
            cyclist_drain_censored=censored,
            gridlock=gridlock,
            occluded_idm_blind_substeps=self._occluded_idm_blind_substeps,
        )
        ep_metrics = self._metrics_tracker.compute()
        self._last_episode_metrics = ep_metrics
        return ep_metrics

    # ------------------------------------------------------------------
    # PettingZoo ParallelEnv lifecycle
    # ------------------------------------------------------------------
    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        """Start a fresh SUMO episode with seeded routes and randomized TLS phases."""
        if options and isinstance(options, dict):
            opt_mode = options.get("control_mode")
            if opt_mode in ("rl", "idm"):
                self.set_control_mode(str(opt_mode))

        if seed is not None:
            episode_seed = int(seed)
            self._rng = np.random.default_rng(episode_seed)
        else:
            episode_seed = int(self._rng.integers(0, 2**31 - 1))

        # Cleanly terminate any existing SUMO session and delete previous episode's temp route file
        self._backend.close()
        if self._last_tmp_rou_path is not None:
            try:
                self._last_tmp_rou_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._last_tmp_rou_path = None

        self._ensure_network_loaded()

        self._episode_counter += 1
        self._step_count = 0
        self._drained_substeps = 0
        self._vclass_cache = {}
        self._route_cache = {}
        if self._snapshot_static_cache is not None:
            self._snapshot_static_cache.reset_episode()
        self._configured_avs = set()
        self._spawned_avs = set()
        self._expected_cyclists = set()
        self._spawned_cyclists = set()
        self._finished_cyclists = set()
        self._removed_vehicles = set()
        self._last_episode_metrics = None
        self._last_movement_sim_time = -1.0
        self._gridlock = False
        self._occluded_idm_blind_substeps = 0
        self._prev_cmd_accel = {}
        self._speed_cmd_failures = 0
        self._speed_cmd_failure_reasons = {}
        self._last_speed_cmd_error = None
        self.reward_calculator.reset()

        route_file_arg: str | None = None
        expected_cyclist_ids: list[str] = []

        if self.mode == "offline" and self._route_generator is not None:
            if self._tmp_dir is None:
                self._tmp_dir = tempfile.TemporaryDirectory(prefix="marl_utbm_")
            rou_path = Path(self._tmp_dir.name) / f"episode_{self._episode_counter}.rou.xml"
            plan = self._route_generator.write_episode_routes(rou_path, seed=episode_seed)
            self._last_tmp_rou_path = plan.route_file
            self._current_plan = plan
            self._zone_center_xy = plan.zone_center_xy
            self._connector_edge_ids = list(plan.connector_edge_ids)
            route_file_arg = str(plan.route_file)
            expected_cyclist_ids = list(plan.cyclist_ids)
        else:
            self._current_plan = None
            if self._route_path is not None:
                route_file_arg = str(self._route_path)

        self._expected_cyclists = set(expected_cyclist_ids)
        self._metrics_tracker.reset(
            expected_av_ids=self.possible_agents,
            expected_cyclist_ids=expected_cyclist_ids,
            connector_edge_ids=self._connector_edge_ids,
        )

        explicit_net_file = str(self._net_path) if self._net_path is not None else None
        conn = self._backend.start(
            route_file=route_file_arg,
            seed=episode_seed,
            net_file=explicit_net_file,
        )

        if self.randomize_tls_phase:
            self._backend.randomize_tls_phases(rng=np.random.default_rng(episode_seed))

        # Advance 1 initial 0.1s physics step so depart=0.0 vehicles enter SUMO immediately
        self._backend.step()
        initial_departed = tuple(str(v) for v in conn.simulation.getDepartedIDList())
        self._configure_newly_departed_avs(conn, initial_departed)

        initial_snap = collect_snapshot(
            conn,
            av_ids=self.possible_agents,
            cyclist_vclass=self.obs_config.cyclist_vclass,
            net=self._net,
            perception_range=self.obs_config.perception_range,
            monitored_edges=self._connector_edge_ids,
            vclass_cache=self._vclass_cache,
            route_cache=self._route_cache,
            static_cache=self._snapshot_static_cache,
            only_av_allowed_speed=True,
            collect_cyclist_lane_state=self.obs_builder.needs_row_context,
            collect_tls_link_states=self.obs_builder.needs_row_context,
        )
        self._metrics_tracker.update(initial_snap)
        self._record_cyclist_lifecycle(initial_snap)
        self._update_motion_tracker(initial_snap)
        if self.collision_action == "warn" and initial_snap.collisions:
            init_collided: set[str] = set()
            for col in initial_snap.collisions:
                if col.collider:
                    init_collided.add(col.collider)
                if col.victim:
                    init_collided.add(col.victim)
            self._remove_collided_vehicles(conn, init_collided)
        self._last_snapshot = initial_snap

        for aid in self.possible_agents:
            if aid in initial_snap.vehicles or aid in initial_snap.departed_ids:
                self._spawned_avs.add(aid)

        # All possible AVs start in self.agents; unspawned AVs get zero-padded obs + keep mask
        self.agents = list(self.possible_agents)

        observations = self.obs_builder.build_all_obs(initial_snap, self.agents)
        shield_observations = (
            observations
            if self.obs_builder.actor_and_shield_share_obs
            else self.obs_builder.build_all_shield_obs(initial_snap, self.agents)
        )
        init_masks: dict[str, np.ndarray] = {
            agent: self.get_action_mask(agent, snapshot=initial_snap)
            for agent in self.agents
        }
        self._last_action_masks = init_masks
        infos: dict[str, dict[str, Any]] = {
            agent: {
                "action_mask": init_masks[agent],
                "shield_obs": shield_observations[agent],
                "spawned": agent in self._spawned_avs,
                "active": agent in initial_snap.vehicles,
            }
            for agent in self.agents
        }
        return observations, infos

    def step(
        self, actions: dict[str, int]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Execute ``action_repeat`` 0.1s physics sub-steps and return parallel transitions."""
        step_agents = list(self.agents)
        if not step_agents:
            return {}, {}, {}, {}, {}

        if not self._backend.is_running:
            raise RuntimeError("Environment must be reset() before calling step().")

        conn = self._backend.conn
        self._step_count += 1

        pre_snap = self._last_snapshot
        pre_vehicles = dict(pre_snap.vehicles) if pre_snap is not None else {}
        cached_masks = self._last_action_masks
        pre_masks = {
            agent: (
                cached_masks[agent]
                if agent in cached_masks
                else self.get_action_mask(agent, snapshot=pre_snap)
            )
            for agent in step_agents
        }

        substeps: list[SimSnapshot] = []
        arrived_this_step: set[str] = set()
        collided_this_step: set[str] = set()

        for substep_idx in range(self.action_repeat):
            step_vehicles = (
                pre_vehicles if substep_idx == 0 else substeps[-1].vehicles
            )
            if self.control_mode == "rl":
                self._apply_rl_substep_actions(
                    conn=conn,
                    step_agents=step_agents,
                    actions=actions,
                    current_vehicles=step_vehicles,
                    pre_step_masks=pre_masks,
                    substep_idx=substep_idx,
                )
            elif self.control_mode == "occluded_idm":
                self._apply_occluded_idm_substep(
                    conn=conn,
                    step_agents=step_agents,
                    current_vehicles=step_vehicles,
                )

            self._backend.step()
            departed_now = tuple(str(v) for v in conn.simulation.getDepartedIDList())
            self._configure_newly_departed_avs(conn, departed_now)

            is_last_substep = substep_idx == self.action_repeat - 1
            snap = collect_snapshot(
                conn,
                av_ids=self.possible_agents,
                cyclist_vclass=self.obs_config.cyclist_vclass,
                net=self._net,
                perception_range=self.obs_config.perception_range,
                monitored_edges=self._connector_edge_ids,
                vclass_cache=self._vclass_cache,
                route_cache=self._route_cache,
                static_cache=self._snapshot_static_cache,
                only_av_allowed_speed=True,
                collect_tls_states=is_last_substep,
                collect_cyclist_lane_state=(
                    self.obs_builder.needs_row_context and is_last_substep
                ),
                collect_tls_link_states=(
                    self.obs_builder.needs_row_context and is_last_substep
                ),
            )
            self._metrics_tracker.update(snap)
            self._record_cyclist_lifecycle(snap)
            self._update_motion_tracker(snap)
            substeps.append(snap)

            for aid in step_agents:
                if aid in snap.vehicles or aid in snap.departed_ids:
                    self._spawned_avs.add(aid)
                if aid in snap.arrived_ids:
                    arrived_this_step.add(aid)

            substep_collided_all: set[str] = set()
            for col in snap.collisions:
                if col.collider:
                    substep_collided_all.add(col.collider)
                    if col.collider in self._av_id_set:
                        collided_this_step.add(col.collider)
                if col.victim:
                    substep_collided_all.add(col.victim)
                    if col.victim in self._av_id_set:
                        collided_this_step.add(col.victim)

            # P0-1: Under collision_action="warn", remove BOTH collider and victim
            # (AVs, HDVs, AND cyclists) immediately so collided vehicles never remain
            # frozen in junctions causing cascading false hits.
            if self.collision_action == "warn" and substep_collided_all:
                self._remove_collided_vehicles(conn, substep_collided_all)

        final_snap = substeps[-1]
        self._last_snapshot = final_snap

        rewards, breakdowns = self.reward_calculator.compute_step_rewards(
            step_agents, substeps
        )

        # Remove any remaining collided AVs from SUMO after logging (e.g., non-warn modes)
        if collided_this_step:
            self._remove_collided_vehicles(conn, collided_this_step)

        time_limit_reached = self._step_count >= self.max_steps
        try:
            sim_exhausted = int(conn.simulation.getMinExpectedNumber()) <= 0
        except Exception:
            sim_exhausted = False

        terminations: dict[str, bool] = {}
        truncations: dict[str, bool] = {}
        # Build all step-agent observations in one pass so v2 LOS prepares the
        # motorized-occluder OBB geometry once per step (not once per agent).
        observations = self.obs_builder.build_all_obs(final_snap, step_agents)
        shield_observations = (
            observations
            if self.obs_builder.actor_and_shield_share_obs
            else self.obs_builder.build_all_shield_obs(final_snap, step_agents)
        )
        infos: dict[str, dict[str, Any]] = {}

        next_action_masks: dict[str, np.ndarray] = {}
        for aid in step_agents:
            is_collided = aid in collided_this_step
            is_arrived = aid in arrived_this_step
            disappeared = (aid in self._spawned_avs) and (aid not in final_snap.vehicles)
            terminated = bool(is_collided or is_arrived or disappeared)
            truncated = bool((not terminated) and (time_limit_reached or sim_exhausted))

            terminations[aid] = terminated
            truncations[aid] = truncated
            amask = self.get_action_mask(aid, snapshot=final_snap)
            if not (terminated or truncated):
                next_action_masks[aid] = amask
            infos[aid] = {
                "action_mask": amask,
                "shield_obs": shield_observations[aid],
                "spawned": aid in self._spawned_avs,
                "active": (aid in final_snap.vehicles) and not is_collided,
                "collided": is_collided,
                "arrived": is_arrived,
                "reward_breakdown": breakdowns[aid].to_dict(),
            }
        self._last_action_masks = next_action_masks

        self.agents = [
            aid
            for aid in step_agents
            if not (terminations[aid] or truncations[aid])
        ]

        if not self.agents:
            av_timeout = bool(time_limit_reached and any(truncations.values()))
            gridlock = bool(self._gridlock or self._is_gridlocked(final_snap.sim_time))
            self._gridlock = gridlock
            self._metrics_tracker.set_episode_flags(
                av_timeout=av_timeout,
                gridlock=gridlock,
                occluded_idm_blind_substeps=self._occluded_idm_blind_substeps,
            )
            ep_metrics = self._metrics_tracker.compute()
            self._last_episode_metrics = ep_metrics
            ep_metrics_dict = ep_metrics.to_dict()
            for aid in step_agents:
                infos[aid]["episode_metrics"] = dict(ep_metrics_dict)

        return observations, rewards, terminations, truncations, infos

    def render(self) -> None:
        """Render current frame (handled natively by ``sumo-gui`` when ``gui=True``)."""
        return None

    def close(self) -> None:
        """Idempotently close the SUMO connection and clean up temporary route files."""
        self._backend.close()
        self._last_tmp_rou_path = None
        if self._tmp_dir is not None:
            try:
                self._tmp_dir.cleanup()
            except Exception:
                pass
            self._tmp_dir = None
