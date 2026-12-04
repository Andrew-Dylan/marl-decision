"""Milestone M4: Two-layer pre-sampling safety shield (kinematic OBB/TTC + Mondrian conformal belief) and Lagrangian dual."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
import torch

from marl_decision.algos.config import AlgoConfig
from marl_decision.envs.observation import (
    VehicleState,
    compute_obb_distance,
    compute_obb_ttc,
)
from marl_decision.envs.visibility import (
    POLAR_ACTIONABLE_SECTORS_18,
    POLAR_ANGULAR_SECTORS_24,
    POLAR_BELIEF_DIM,
    POLAR_BELIEF_DIM_24,
    POLAR_RADIAL_RINGS,
    get_polar_region_masks,
)


class LagrangianMultiplier:
    """Dual ascent multiplier for CMDP expected episode-level safety cost constraint E[ep_cost] <= d."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        lambda_init: float = 0.0,
        lr: float = 1e-2,
        cost_limit: float = 0.05,
        lambda_max: float = 10.0,
    ) -> None:
        self.enabled = bool(enabled)
        self.lr = max(0.0, float(lr))
        self.cost_limit = float(cost_limit)
        self.lambda_max = max(0.0, float(lambda_max))
        self.value = float(np.clip(float(lambda_init), 0.0, self.lambda_max)) if self.enabled else 0.0

    def update(self, mean_episode_cost: float) -> float:
        """Projected dual gradient ascent: ``lambda <- clip(lambda + lr * (J_c - d_c), 0, lambda_max)``."""
        if not self.enabled:
            self.value = 0.0
            return 0.0
        new_val = self.value + self.lr * (float(mean_episode_cost) - self.cost_limit)
        self.value = float(np.clip(new_val, 0.0, self.lambda_max))
        return self.value

    def combine_advantages(
        self,
        rew_adv: torch.Tensor,
        cost_adv: torch.Tensor,
    ) -> torch.Tensor:
        """Combine normalized reward and cost advantages with stabilized scaling."""
        if not self.enabled or self.value <= 0.0:
            return rew_adv
        return (rew_adv - self.value * cost_adv) / (1.0 + self.value)

    def state_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "value": self.value,
            "lr": self.lr,
            "cost_limit": self.cost_limit,
            "lambda_max": self.lambda_max,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "enabled" in state:
            self.enabled = bool(state["enabled"])
        if "lambda_max" in state:
            self.lambda_max = max(0.0, float(state["lambda_max"]))
        if "value" in state:
            val = float(state["value"])
            self.value = float(np.clip(val, 0.0, self.lambda_max)) if self.enabled else 0.0


class PreSamplingShield:
    """Two-layer discrete pre-sampling shield operating strictly on ego-observable features and predicted belief.

    Layer 1 (Visible Kinematic Shield): blocks unsafe accelerating actions against visible
    cyclists and motorized leaders / crossing vehicles directly from ego ``obs``.

    Layer 2 (Occlusion Conformal Belief Shield): uses predicted polar belief probabilities
    and Region-Mondrian calibrated conformal thresholds ``tau_r`` near occluded junctions to
    prevent high-speed entry into blind cyclist risk zones while allowing smooth creeping.
    """

    ACT_KEEP: int = 0
    ACT_ACCEL: int = 1
    ACT_STRONG_ACCEL: int = 2
    ACT_DECEL: int = 3
    ACT_YIELD_STOP: int = 4
    ACT_LANE_LEFT: int = 5
    ACT_LANE_RIGHT: int = 6

    ACTIONABLE_REGIONS: tuple[str, ...] = ("front_near", "front_mid", "right_hook_lateral")

    def __init__(
        self,
        algo_cfg: AlgoConfig | None = None,
        *,
        enabled: bool | None = None,
        belief_dim: int | None = None,
        obs_dim: int = 92,
        num_actions: int = 7,
        ego_dim: int = 11,
        max_cyclists: int = 4,
        max_vehicles: int = 5,
        max_speed: float = 13.89,
        perception_range: float = 60.0,
        ttc_horizon: float = 5.0,
    ) -> None:
        cfg = algo_cfg if algo_cfg is not None else AlgoConfig()
        self.enabled = bool(cfg.use_shield if enabled is None else enabled)
        self.belief_dim = int(cfg.belief_dim if belief_dim is None else belief_dim)
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.ego_dim = int(ego_dim)
        self.max_cyclists = int(max_cyclists)
        self.max_vehicles = int(max_vehicles)
        total_slots = max(1, self.max_cyclists + self.max_vehicles)
        rem = self.obs_dim - self.ego_dim
        self.slot_dim = rem // total_slots if rem > 0 and rem % total_slots == 0 else 9
        self.max_speed = float(max_speed)
        self.perception_range = float(perception_range)
        self.ttc_horizon = float(ttc_horizon)

        self.ttc_threshold = float(cfg.shield_ttc_threshold)
        self.hard_ttc_threshold = min(float(cfg.shield_hard_ttc_threshold), self.ttc_threshold)
        self.min_headway_m = float(cfg.shield_min_headway_m)
        self.alpha = float(np.clip(float(cfg.shield_conformal_alpha), 0.01, 0.50))
        self.creep_speed_mps = float(cfg.shield_creep_speed_mps)
        self.min_calib_episodes = max(1, int(cfg.shield_min_calib_episodes))
        self.static_calib = bool(cfg.shield_static_calib)
        self.motor_vehicle_gating = bool(cfg.shield_motor_vehicle_gating)
        self.hysteresis_steps = max(0, int(cfg.shield_hysteresis_steps))
        self._hyst_state: dict[str, tuple[int, int]] = {}

        grid_dim = self.belief_dim if self.belief_dim in (18, 24) else POLAR_BELIEF_DIM
        self.region_masks = get_polar_region_masks(grid_dim)
        active_sectors = (
            tuple(range(POLAR_ANGULAR_SECTORS_24))
            if grid_dim == POLAR_BELIEF_DIM_24
            else POLAR_ACTIONABLE_SECTORS_18
        )
        stride = len(active_sectors)
        self.left_lateral_mask = np.zeros(grid_dim, dtype=bool)
        self.right_lateral_mask = np.zeros(grid_dim, dtype=bool)
        for ring_idx in range(min(2, POLAR_RADIAL_RINGS)):
            for local_s_idx, s8 in enumerate(active_sectors):
                cell = ring_idx * stride + local_s_idx
                if s8 == 2:
                    self.left_lateral_mask[cell] = True
                elif s8 in (5, 6):
                    self.right_lateral_mask[cell] = True
        base_t0 = float(cfg.shield_default_tau0)
        base_t1 = float(cfg.shield_default_tau1)
        scale_t0 = {
            "front_near": 0.85,
            "front_mid": 1.10,
            "right_hook_lateral": 0.80,
            "far_ring": 1.40,
            "rear_nonconflict": 1.80,
        }
        scale_t1 = {
            "front_near": 0.90,
            "front_mid": 1.10,
            "right_hook_lateral": 0.85,
            "far_ring": 1.30,
            "rear_nonconflict": 1.60,
        }
        self.tau0_by_region: dict[str, float] = {}
        self.tau1_by_region: dict[str, float] = {}
        for r_name in self.region_masks:
            t1 = float(np.clip(base_t1 * scale_t1.get(r_name, 1.0), 0.08, 0.60))
            t0 = float(np.clip(max(base_t0 * scale_t0.get(r_name, 1.0), t1 + 0.06), 0.18, 0.90))
            self.tau1_by_region[r_name] = t1
            self.tau0_by_region[r_name] = t0

        self.recalib_count: int = 0
        self._calib_episodes: deque[tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=max(1, int(cfg.shield_calib_window_episodes))
        )

    def _block(self, mask_row: np.ndarray, action_indices: tuple[int, ...]) -> None:
        for a in action_indices:
            if 0 <= a < self.num_actions:
                mask_row[a] = False

    def reset_hysteresis(self, agent_ids: Sequence[str] | None = None) -> None:
        """Clear per-agent longitudinal mask hysteresis state at episode boundaries."""
        if agent_ids is None:
            self._hyst_state.clear()
        else:
            for aid in agent_ids:
                self._hyst_state.pop(str(aid), None)

    def _longitudinal_tier(self, mask_row: np.ndarray) -> int:
        if self.num_actions <= self.ACT_YIELD_STOP:
            return 0
        if bool(mask_row[self.ACT_STRONG_ACCEL]):
            return 0
        if bool(mask_row[self.ACT_ACCEL]):
            return 1
        if bool(mask_row[self.ACT_KEEP]):
            return 2
        if bool(mask_row[self.ACT_DECEL]):
            return 3
        return 4

    def _enforce_tier(self, mask_row: np.ndarray, tier: int) -> None:
        if tier >= 1:
            self._block(mask_row, (self.ACT_STRONG_ACCEL,))
        if tier >= 2:
            self._block(mask_row, (self.ACT_ACCEL,))
        if tier >= 3:
            self._block(mask_row, (self.ACT_KEEP,))
        if tier >= 4:
            self._block(mask_row, (self.ACT_DECEL,))

    def _apply_belief_speed_gate(
        self,
        mask_row: np.ndarray,
        p_reg: float,
        tau0: float,
        tau1: float,
        ego_speed: float,
        *,
        creep_speed: float | None = None,
    ) -> None:
        """Apply two-tier Region-Mondrian conformal speed/lane gating for a high-risk belief sector.

        Allows low-speed creep acceleration (``ego_speed < c_spd - 0.6``) so a stopped vehicle
        is never deadlocked at 0 m/s by Layer 2 alone when Layer 1 has no short-TTC conflict.
        """
        c_spd = self.creep_speed_mps if creep_speed is None else float(creep_speed)
        if p_reg >= tau0:
            self._block(
                mask_row,
                (
                    self.ACT_STRONG_ACCEL,
                    self.ACT_LANE_LEFT,
                    self.ACT_LANE_RIGHT,
                ),
            )
            if ego_speed >= (c_spd - 0.6):
                self._block(mask_row, (self.ACT_ACCEL,))
            if ego_speed > c_spd:
                self._block(mask_row, (self.ACT_KEEP,))
            if ego_speed > (c_spd + 3.0):
                self._block(mask_row, (self.ACT_DECEL,))
        elif p_reg >= tau1 and ego_speed > (c_spd + 1.5):
            self._block(
                mask_row,
                (
                    self.ACT_STRONG_ACCEL,
                    self.ACT_LANE_LEFT,
                    self.ACT_LANE_RIGHT,
                ),
            )

    def evaluate_masks(
        self,
        obs: np.ndarray,
        env_mask: np.ndarray,
        *,
        belief_probs: np.ndarray | None = None,
        active_mask: np.ndarray | None = None,
        agent_ids: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(shield_mask, visible_shield_mask, belief_shield_mask)`` boolean arrays."""
        env_b = np.asarray(env_mask, dtype=bool)
        if not self.enabled:
            ones = np.ones_like(env_b, dtype=bool)
            return ones, ones.copy(), ones.copy()

        obs_arr = np.asarray(obs, dtype=np.float32)
        is_1d = obs_arr.ndim == 1
        obs_2d = obs_arr[None, :] if is_1d else obs_arr
        bsz = obs_2d.shape[0]

        bel_2d: np.ndarray | None = None
        if belief_probs is not None:
            b_arr = np.asarray(belief_probs, dtype=np.float32)
            bel_2d = b_arr[None, :] if (is_1d and b_arr.ndim == 1) else b_arr

        act_2d: np.ndarray | None = None
        if active_mask is not None:
            a_arr = np.asarray(active_mask, dtype=bool)
            act_2d = a_arr[None] if (is_1d and a_arr.ndim == 0) else a_arr.reshape(-1)

        vis_mask = np.ones((bsz, self.num_actions), dtype=bool)
        bel_mask = np.ones((bsz, self.num_actions), dtype=bool)

        cyc_start = self.ego_dim
        veh_start = self.ego_dim + self.max_cyclists * self.slot_dim

        for i in range(bsz):
            if act_2d is not None and not bool(act_2d[i]):
                continue
            row = obs_2d[i]
            if float(np.max(np.abs(row[: self.ego_dim]))) <= 1e-8:
                continue

            ego_speed = max(0.0, float(row[0]) * self.max_speed)
            dist_junc = float(row[4]) * self.perception_range
            in_junc = float(row[5]) > 0.5
            turn_l = (self.ego_dim >= 9) and (float(row[6]) > 0.5)
            turn_r = (self.ego_dim >= 9) and (float(row[8]) > 0.5)
            near_junc = in_junc or (dist_junc <= 22.0)
            has_junc_foe = False
            has_tight_foe = False
            has_cyc_junc_foe = False
            has_cyc_tight_foe = False

            def _ego_heading_state(tag: str, spd: float, ang_deg: float) -> VehicleState:
                rad = math.radians(ang_deg)
                return VehicleState(
                    tag,
                    0.0,
                    0.0,
                    speed=spd,
                    angle_deg=ang_deg,
                    vx=spd * math.sin(rad),
                    vy=spd * math.cos(rad),
                    length=4.5,
                    width=1.8,
                )

            ego_cur = _ego_heading_state("ego", ego_speed, 0.0)
            v_surge = min(self.max_speed, max(ego_speed + 1.6, 1.2))
            ego_surge = _ego_heading_state("ego_s", v_surge, 0.0)
            v_strong = min(self.max_speed, max(ego_speed + 2.6, 2.2))
            ego_strong = _ego_heading_state("ego_sa", v_strong, 0.0)

            # Speed-aware stopping thresholds: keep moderate-speed behavior aligned with
            # (hard_ttc_threshold, +0.5s) while extending braking runway at higher speeds.
            t_warn = self.ttc_threshold
            t_hard = min(self.ttc_threshold, max(self.hard_ttc_threshold, (ego_speed - 3.0) / 3.2))
            t_mod = min(self.ttc_threshold, max(self.hard_ttc_threshold + 0.5, t_hard + 0.4))

            act_accel = (self.ACT_ACCEL, self.ACT_STRONG_ACCEL)
            act_mod = (
                self.ACT_KEEP,
                self.ACT_ACCEL,
                self.ACT_STRONG_ACCEL,
                self.ACT_LANE_LEFT,
                self.ACT_LANE_RIGHT,
            )
            act_hard = (
                self.ACT_KEEP,
                self.ACT_ACCEL,
                self.ACT_STRONG_ACCEL,
                self.ACT_DECEL,
                self.ACT_LANE_LEFT,
                self.ACT_LANE_RIGHT,
            )

            # Layer 1a: Visible cyclists in ego observation slots
            for k in range(self.max_cyclists):
                base = cyc_start + k * self.slot_dim
                if base + 6 > self.obs_dim:
                    break
                if float(row[base]) <= 0.05:
                    continue
                c_long = float(row[base + 1]) * self.perception_range
                c_lat = float(row[base + 2]) * self.perception_range
                c_dvlong = float(row[base + 3]) * 15.0
                c_dvlat = float(row[base + 4]) * 15.0
                ttc_cyc = float(row[base + 5]) * self.ttc_horizon
                if self.slot_dim >= 9 and base + 8 <= self.obs_dim:
                    cos_dt = float(row[base + 6])
                    sin_dt = float(row[base + 7])
                else:
                    cos_dt, sin_dt = 0.0, 0.0
                c_ang = (
                    math.degrees(math.atan2(-sin_dt, cos_dt))
                    if (abs(cos_dt) + abs(sin_dt)) > 1e-4
                    else 0.0
                )
                vx_c = -c_dvlat
                vy_c = ego_speed + c_dvlong
                c_dist = math.hypot(c_long, c_lat)
                c_spd = math.hypot(vx_c, vy_c)

                cyc_vs = VehicleState(
                    "cyc",
                    -c_lat,
                    c_long,
                    speed=c_spd,
                    angle_deg=c_ang,
                    vx=vx_c,
                    vy=vy_c,
                    length=1.8,
                    width=0.65,
                )
                d_obb = compute_obb_distance(ego_cur, cyc_vs)
                ttc_s = compute_obb_ttc(
                    ego_surge, cyc_vs, margin=0.45, horizon=self.ttc_horizon
                )
                ttc_sa = compute_obb_ttc(
                    ego_strong, cyc_vs, margin=0.45, horizon=self.ttc_horizon
                )
                ttc_c = compute_obb_ttc(
                    ego_cur, cyc_vs, margin=0.45, horizon=self.ttc_horizon
                )
                if c_long > -0.8:
                    ttc_c = min(ttc_cyc, ttc_c)
                cyc_lat_closing = (c_lat * c_dvlat) < -0.20
                ego_turning_toward_cyc = (turn_r and c_lat <= 0.5) or (turn_l and c_lat >= -0.5)
                cyc_conflict_relevant = (
                    abs(c_lat) <= 3.0
                    or cyc_lat_closing
                    or ego_turning_toward_cyc
                    or ttc_c < 4.0
                    or ttc_s < 3.5
                )
                if (
                    near_junc
                    and c_long > -0.8
                    and c_dist <= 24.0
                    and abs(c_lat) <= 14.0
                    and cyc_conflict_relevant
                ):
                    has_junc_foe = True
                    has_cyc_junc_foe = True
                    if c_dist <= 14.0:
                        has_tight_foe = True
                        has_cyc_tight_foe = True
                in_front_cone = c_long > -0.8 and abs(c_lat) < 2.4
                standstill_blocked = (in_front_cone and d_obb < 2.8) or (
                    c_long > -0.8 and d_obb < 1.4
                )

                if c_long > -0.8:
                    if (
                        standstill_blocked
                        or ttc_c < max(t_warn, 3.3)
                        or (c_dist < 26.0 and ttc_s < 3.0)
                    ):
                        self._block(vis_mask[i], act_accel)
                    elif c_dist < 32.0 and ttc_sa < 3.5:
                        self._block(vis_mask[i], (self.ACT_STRONG_ACCEL,))
                    if ego_speed > 0.02 and (standstill_blocked or ttc_c < t_mod):
                        self._block(vis_mask[i], act_mod)
                    if ego_speed > 0.35 and (d_obb < 1.8 or ttc_c < t_hard):
                        self._block(vis_mask[i], act_hard)

                # Visible cyclist pre-stop-line yielding envelope (pure 92d obs):
                # halt cleanly behind the stop line instead of stopping on top of the bike crossing,
                # and start smooth deceleration early at high approach speeds so CycTTC stays >= 3s.
                if (
                    not in_junc
                    and 0.0 <= dist_junc <= 26.0
                    and c_long > -0.8
                    and c_dist <= 32.0
                    and abs(c_lat) <= 12.0
                    and c_long <= (dist_junc + 6.0)
                    and (
                        ttc_c < 3.6
                        or ttc_s < 3.2
                        or (
                            dist_junc <= 16.0
                            and c_dist <= 22.0
                            and c_spd > 0.5
                            and abs(c_lat) <= 8.0
                            and cyc_conflict_relevant
                        )
                    )
                ):
                    d_stop_cyc = max(0.0, dist_junc - 1.5)
                    v_stop_cyc = math.sqrt(2.0 * 2.6 * d_stop_cyc)
                    if ego_speed > v_stop_cyc + 1.2:
                        self._block(vis_mask[i], act_hard)
                    elif ego_speed > v_stop_cyc + 0.2:
                        self._block(vis_mask[i], act_mod)
                    elif ego_speed > max(0.0, v_stop_cyc - 0.4):
                        self._block(vis_mask[i], act_accel)

                # Stage 2B: Visible right-hook & turning-cyclist conflict envelope (pure 92d obs).
                # Catches parallel sidepath cyclists slightly behind ego's bumper (e.g. c_long in
                # [-8, 14], c_lat in [-8.5, -0.8] for right turns) before ego accelerates into the turn.
                if (
                    turn_r
                    and (in_junc or (0.0 <= dist_junc <= 18.0))
                    and (-8.0 <= c_long <= 14.0)
                    and (-8.5 <= c_lat <= -0.8)
                    and (c_spd > 0.5 or c_long > -2.5)
                ):
                    if (not in_junc) and dist_junc <= 16.0 and (vy_c > 0.8 or c_long > -2.0):
                        d_stop_rh = max(0.0, dist_junc - 1.5)
                        v_stop_rh = math.sqrt(2.0 * 2.6 * d_stop_rh)
                        if ego_speed > v_stop_rh + 1.2:
                            self._block(vis_mask[i], act_hard)
                        elif ego_speed > v_stop_rh + 0.2:
                            self._block(vis_mask[i], act_mod)
                        elif ego_speed > max(0.0, v_stop_rh - 0.4):
                            self._block(vis_mask[i], act_accel)
                    for ang in (28.0, 48.0):
                        tc_rh = compute_obb_ttc(
                            _ego_heading_state("rh_c", ego_speed, ang),
                            cyc_vs,
                            margin=0.50,
                            horizon=self.ttc_horizon,
                        )
                        ts_rh = compute_obb_ttc(
                            _ego_heading_state("rh_s", v_surge, ang),
                            cyc_vs,
                            margin=0.50,
                            horizon=self.ttc_horizon,
                        )
                        if ts_rh < 3.0 or tc_rh < 3.2:
                            self._block(vis_mask[i], act_accel)
                        if ego_speed > 0.02 and tc_rh < max(t_mod, 2.5):
                            self._block(vis_mask[i], act_mod)
                        if ego_speed > 0.35 and tc_rh < max(t_hard, 1.8):
                            self._block(vis_mask[i], act_hard)
                    if in_junc and (-5.0 <= c_long <= 8.0) and (-7.0 <= c_lat <= -0.8) and (vy_c > 0.8 or c_long > -1.5):
                        if ego_speed > 2.2:
                            self._block(vis_mask[i], act_accel)
                        if ego_speed > 3.2:
                            self._block(vis_mask[i], act_mod)
                        if ego_speed > 4.6:
                            self._block(vis_mask[i], act_hard)

                if (
                    turn_l
                    and (in_junc or (0.0 <= dist_junc <= 18.0))
                    and (-3.0 <= c_long <= 16.0)
                    and (0.8 <= c_lat <= 9.0)
                    and (c_spd > 0.5 or c_long > -1.0)
                ):
                    for ang in (-28.0, -48.0):
                        tc_lh = compute_obb_ttc(
                            _ego_heading_state("lh_c", ego_speed, ang),
                            cyc_vs,
                            margin=0.50,
                            horizon=self.ttc_horizon,
                        )
                        ts_lh = compute_obb_ttc(
                            _ego_heading_state("lh_s", v_surge, ang),
                            cyc_vs,
                            margin=0.50,
                            horizon=self.ttc_horizon,
                        )
                        if ts_lh < 2.8 or tc_lh < 3.0:
                            self._block(vis_mask[i], act_accel)
                        if ego_speed > 0.02 and tc_lh < t_mod:
                            self._block(vis_mask[i], act_mod)
                        if ego_speed > 0.35 and tc_lh < t_hard:
                            self._block(vis_mask[i], act_hard)
                if -6.0 <= c_long <= 10.0:
                    if 1.0 <= c_lat <= 4.5:
                        self._block(vis_mask[i], (self.ACT_LANE_LEFT,))
                    if -4.5 <= c_lat <= -1.0:
                        self._block(vis_mask[i], (self.ACT_LANE_RIGHT,))
                if (
                    in_junc
                    and c_long > -0.5
                    and c_dist <= 15.0
                    and (ego_speed > 2.5 or c_spd > 0.8)
                    and ego_speed > 1.5
                ):
                    for ang in (-22.0, 22.0):
                        tc = compute_obb_ttc(
                            _ego_heading_state("ec", ego_speed, ang),
                            cyc_vs,
                            margin=0.45,
                            horizon=self.ttc_horizon,
                        )
                        if tc < t_hard:
                            self._block(vis_mask[i], act_hard)
                        elif tc < t_mod:
                            self._block(vis_mask[i], act_mod)

            # Layer 1b: Visible motorized vehicles (exact OBB distance/TTC + occluder proxy)
            has_occluder_35m = False
            for m in range(self.max_vehicles):
                base = veh_start + m * self.slot_dim
                if base + 6 > self.obs_dim:
                    break
                if float(row[base]) <= 0.5:
                    continue
                v_long = float(row[base + 1]) * self.perception_range
                v_lat = float(row[base + 2]) * self.perception_range
                v_dvlong = float(row[base + 3]) * 15.0
                v_dvlat = float(row[base + 4]) * 15.0
                v_dist = math.hypot(v_long, v_lat)
                if v_dist <= 35.0 and v_long > -5.0:
                    has_occluder_35m = True

                if self.slot_dim >= 9 and base + 9 <= self.obs_dim:
                    cos_dt = float(row[base + 6])
                    sin_dt = float(row[base + 7])
                    v_acc = float(row[base + 8]) * 5.0
                else:
                    cos_dt, sin_dt, v_acc = 1.0, 0.0, 0.0

                if abs(cos_dt) + abs(sin_dt) <= 1e-4:
                    v_ang = 0.0
                    same_dir_ok = abs(v_lat) < 2.1
                else:
                    v_ang = math.degrees(math.atan2(-sin_dt, cos_dt))
                    same_dir_ok = cos_dt > 0.2

                vx_o = -v_dvlat
                vy_o = ego_speed + v_dvlong
                v_spd = math.hypot(vx_o, vy_o)
                is_pure_opp = (cos_dt < -0.94) and (abs(sin_dt) < 0.12) and (abs(v_lat) > 2.5)
                if (
                    near_junc
                    and not (v_long < -1.5 and abs(v_lat) < 2.2 and cos_dt > 0.7)
                    and v_long > -1.0
                    and v_dist <= 26.0
                    and not is_pure_opp
                ):
                    if (abs(sin_dt) > 0.18 and v_spd > 0.5) or (
                        cos_dt < -0.5 and abs(v_lat) <= 10.0 and v_spd > 1.0
                    ):
                        has_junc_foe = True
                        if v_dist <= 16.0:
                            has_tight_foe = True

                veh_vs = VehicleState(
                    "veh",
                    -v_lat,
                    v_long,
                    speed=v_spd,
                    angle_deg=v_ang,
                    vx=vx_o,
                    vy=vy_o,
                    length=4.7,
                    width=1.9,
                )
                d_obb = compute_obb_distance(ego_cur, veh_vs)

                # Adjacent-lane side-swipe & junction stop-line lane-change guards
                if 1.2 <= v_lat <= 5.2 and (
                    -9.0 <= v_long <= 12.0 or (-18.0 <= v_long < -9.0 and v_dvlong > 2.0)
                ):
                    self._block(vis_mask[i], (self.ACT_LANE_LEFT,))
                if -5.2 <= v_lat <= -1.2 and (
                    -9.0 <= v_long <= 12.0 or (-18.0 <= v_long < -9.0 and v_dvlong > 2.0)
                ):
                    self._block(vis_mask[i], (self.ACT_LANE_RIGHT,))
                if (in_junc or dist_junc < 12.0) and v_dist < 20.0:
                    self._block(vis_mask[i], (self.ACT_LANE_LEFT, self.ACT_LANE_RIGHT))

                # When Stage 2A motorized low-level controller handles motor-vehicle
                # following and priority RoW, disable shield longitudinal motor-vehicle
                # gating to avoid double-braking while keeping occluder & lane-change guards.
                if not self.motor_vehicle_gating:
                    continue

                # Same-corridor forward leader kinematics
                if v_long > 0.5 and abs(v_lat) < 2.1 and same_dir_ok:
                    gap = max(0.0, d_obb)
                    v_close = max(0.0, -v_dvlong)
                    ldr_brake = max(0.0, -v_acc)
                    ttc_long = gap / max(v_close, 1e-4)
                    eff_gap = max(0.2, gap - 2.0)
                    a_req = (v_close * v_close) / (2.0 * eff_gap) + 0.35 * ldr_brake
                    d_warn = (v_close * v_close) / 4.2 + ego_speed * 1.05 + self.min_headway_m
                    d_strong = (
                        (v_close * v_close) / 3.8
                        + ego_speed * 1.35
                        + self.min_headway_m
                        + 1.5
                    )
                    d_mod = (
                        (v_close * v_close) / 5.0
                        + ego_speed * 0.50
                        + max(2.6, self.min_headway_m - 1.2)
                    )
                    if gap < (self.min_headway_m - 0.3) or gap < d_warn or ttc_long < t_warn:
                        self._block(vis_mask[i], act_accel)
                    elif gap < d_strong or ttc_long < (t_warn + 0.6):
                        self._block(vis_mask[i], (self.ACT_STRONG_ACCEL,))
                    if ego_speed > 0.02 and (gap < 2.6 or gap < d_mod or ttc_long < t_mod):
                        self._block(vis_mask[i], (self.ACT_KEEP, self.ACT_ACCEL, self.ACT_STRONG_ACCEL))
                    if ego_speed > 0.35 and (a_req > 1.5 or gap < 2.0 or ttc_long < t_hard):
                        self._block(vis_mask[i], act_hard)
                elif v_long > -1.5:
                    # Crossing / merging / opposite / angled vehicles via exact OBB TTC
                    ttc_cur = compute_obb_ttc(
                        ego_cur, veh_vs, margin=0.35, horizon=self.ttc_horizon
                    )
                    ttc_srg = compute_obb_ttc(
                        ego_surge, veh_vs, margin=0.35, horizon=self.ttc_horizon
                    )
                    ttc_sa_v = compute_obb_ttc(
                        ego_strong, veh_vs, margin=0.35, horizon=self.ttc_horizon
                    )
                    if (in_junc or dist_junc <= 10.0) and (turn_l or turn_r):
                        ang_turn = -22.0 if turn_l else 22.0
                        ttc_srg = min(
                            ttc_srg,
                            compute_obb_ttc(
                                _ego_heading_state("ego_t", v_surge, ang_turn),
                                veh_vs,
                                margin=0.35,
                                horizon=self.ttc_horizon,
                            ),
                        )
                        ttc_sa_v = min(
                            ttc_sa_v,
                            compute_obb_ttc(
                                _ego_heading_state("ego_tsa", v_strong, ang_turn),
                                veh_vs,
                                margin=0.35,
                                horizon=self.ttc_horizon,
                            ),
                        )
                        if ego_speed > 0.2:
                            ttc_cur = min(
                                ttc_cur,
                                compute_obb_ttc(
                                    _ego_heading_state("ego_tc", ego_speed, ang_turn),
                                    veh_vs,
                                    margin=0.35,
                                    horizon=self.ttc_horizon,
                                ),
                            )

                    blocking_ahead = v_long > 0.0 and abs(v_lat) < 2.2 and d_obb < 2.6
                    if (
                        blocking_ahead
                        or ttc_cur < t_warn
                        or ((in_junc or dist_junc <= 25.0) and ttc_srg < 2.6)
                    ):
                        self._block(vis_mask[i], act_accel)
                    elif (in_junc or dist_junc <= 28.0) and ttc_sa_v < 3.2:
                        self._block(vis_mask[i], (self.ACT_STRONG_ACCEL,))
                    if ego_speed > 0.02 and (blocking_ahead or ttc_cur < t_mod):
                        self._block(vis_mask[i], act_mod)
                    if ego_speed > 0.35 and (
                        (blocking_ahead and d_obb < 1.8) or ttc_cur < t_hard
                    ):
                        self._block(vis_mask[i], act_hard)

                if in_junc and v_long > -0.5 and v_dist <= 20.0 and not is_pure_opp:
                    closing = (v_long * v_dvlong + v_lat * v_dvlat) < -0.3
                    if (
                        v_long > 1.5
                        and abs(v_lat) < 2.8
                        and abs(sin_dt) > 0.22
                        and d_obb < 3.4
                        and (closing or d_obb < 2.0)
                    ):
                        self._block(vis_mask[i], act_accel)
                        if ego_speed > 0.02:
                            self._block(vis_mask[i], act_mod)
                        if ego_speed > 0.35 and d_obb < 2.4:
                            self._block(vis_mask[i], act_hard)

                    if (abs(sin_dt) > 0.15 or (cos_dt < -0.5 and abs(v_lat) < 4.5)) and (
                        ego_speed > 2.5 or v_spd > 1.0
                    ):
                        for ang in (-20.0, 20.0):
                            if ego_speed > 2.5:
                                t_es = compute_obb_ttc(
                                    _ego_heading_state("es", v_surge, ang),
                                    veh_vs,
                                    margin=0.35,
                                    horizon=self.ttc_horizon,
                                )
                                if t_es < 2.2:
                                    self._block(vis_mask[i], act_accel)
                            if ego_speed > 2.0:
                                tc = compute_obb_ttc(
                                    _ego_heading_state("ec", ego_speed, ang),
                                    veh_vs,
                                    margin=0.35,
                                    horizon=self.ttc_horizon,
                                )
                                if tc < t_hard and ego_speed > 2.8:
                                    self._block(vis_mask[i], act_hard)
                                elif tc < t_mod and ego_speed > 2.2:
                                    self._block(vis_mask[i], act_mod)
                            elif v_spd > 1.5 and v_long > 1.0:
                                t_es = compute_obb_ttc(
                                    _ego_heading_state("es", v_surge, ang),
                                    veh_vs,
                                    margin=0.35,
                                    horizon=self.ttc_horizon,
                                )
                                if t_es < 1.8:
                                    self._block(vis_mask[i], act_accel)

            # Smooth junction-entry speed cap when turning or actively contested
            if self.motor_vehicle_gating:
                if near_junc and (turn_l or turn_r or has_junc_foe):
                    v_cap = 5.5 if (turn_l or turn_r or has_tight_foe) else 7.0
                    if ego_speed > v_cap - 0.3:
                        self._block(vis_mask[i], act_accel)
                    if ego_speed > v_cap + 1.2:
                        self._block(vis_mask[i], act_mod)
                    if ego_speed > v_cap + 2.6:
                        self._block(vis_mask[i], act_hard)
            elif near_junc and has_cyc_junc_foe:
                v_cap = 5.5 if (turn_l or turn_r or has_cyc_tight_foe) else 7.0
                if ego_speed > v_cap - 0.3:
                    self._block(vis_mask[i], act_accel)
                if ego_speed > v_cap + 1.2:
                    self._block(vis_mask[i], act_mod)
                if ego_speed > v_cap + 2.6:
                    self._block(vis_mask[i], act_hard)

            # Layer 2: Occlusion conformal belief gate (turn-aware for lateral blind spots, graded creep by zone)
            if bel_2d is not None and (in_junc or dist_junc <= 22.0) and has_occluder_35m:
                b_row = bel_2d[i]
                # Stage 2B safe clear-box pulse: if ego is already inside the junction box at
                # low speed AND Layer 1a sees zero visible cyclist threat, allow slightly higher
                # clearing creep (still strictly preserving ACT_YIELD_STOP=True and immediate
                # abort whenever any hidden cyclist emerges in Layer 1a).
                vis_clear_in_box = bool(
                    in_junc
                    and ego_speed < 2.2
                    and (0 <= self.ACT_ACCEL < self.num_actions)
                    and bool(vis_mask[i, self.ACT_ACCEL])
                )
                for r_name in ("front_near", "front_mid"):
                    r_mask = self.region_masks.get(r_name)
                    if r_mask is None or not np.any(r_mask):
                        continue
                    r_creep = (
                        self.creep_speed_mps
                        if r_name == "front_near"
                        else (self.creep_speed_mps + 1.5)
                    )
                    if vis_clear_in_box:
                        r_creep = max(r_creep, 2.6 if r_name == "front_near" else 3.5)
                    self._apply_belief_speed_gate(
                        bel_mask[i],
                        float(np.max(b_row[r_mask])),
                        float(self.tau0_by_region.get(r_name, 0.25)),
                        float(self.tau1_by_region.get(r_name, 0.14)),
                        ego_speed,
                        creep_speed=r_creep,
                    )

                if "right_hook_lateral" in self.region_masks:
                    tau0_lat = float(self.tau0_by_region.get("right_hook_lateral", 0.25))
                    tau1_lat = float(self.tau1_by_region.get("right_hook_lateral", 0.14))
                    p_left = (
                        float(np.max(b_row[self.left_lateral_mask]))
                        if np.any(self.left_lateral_mask)
                        else 0.0
                    )
                    p_right = (
                        float(np.max(b_row[self.right_lateral_mask]))
                        if np.any(self.right_lateral_mask)
                        else 0.0
                    )
                    if p_left >= tau1_lat:
                        self._block(bel_mask[i], (self.ACT_LANE_LEFT,))
                    if p_right >= tau1_lat:
                        self._block(bel_mask[i], (self.ACT_LANE_RIGHT,))
                    if turn_l or turn_r:
                        p_turn = max(p_left if turn_l else 0.0, p_right if turn_r else 0.0)
                        self._apply_belief_speed_gate(
                            bel_mask[i],
                            p_turn,
                            tau0_lat,
                            tau1_lat,
                            ego_speed,
                        )

            # Invariant: emergency yield_stop (-3.5 m/s^2) always permitted in shield_mask
            if 0 <= self.ACT_YIELD_STOP < self.num_actions:
                vis_mask[i, self.ACT_YIELD_STOP] = True
                bel_mask[i, self.ACT_YIELD_STOP] = True

        comb_mask = vis_mask & bel_mask

        # Longitudinal hysteresis anti-chatter when per-agent IDs are provided:
        # escalate immediately on new danger (zero lag); hold release for `hysteresis_steps`
        # while moving so consecutive frames straddling a threshold do not flip every step.
        if agent_ids is not None and self.hysteresis_steps > 0:
            for i in range(bsz):
                if i >= len(agent_ids):
                    break
                if act_2d is not None and not bool(act_2d[i]):
                    continue
                aid = str(agent_ids[i])
                ego_spd = max(0.0, float(obs_2d[i, 0]) * self.max_speed)
                ego_in_junc = float(obs_2d[i, 5]) > 0.5
                new_tier = self._longitudinal_tier(comb_mask[i])
                prev_tier, hold_rem = self._hyst_state.get(aid, (0, 0))
                if new_tier >= prev_tier:
                    if new_tier > 0:
                        self._hyst_state[aid] = (new_tier, self.hysteresis_steps)
                    else:
                        self._hyst_state[aid] = (0, 0)
                elif ego_spd < 0.25 or (ego_in_junc and ego_spd < 1.5 and new_tier == 0) or hold_rem <= 0:
                    self._hyst_state[aid] = (new_tier, self.hysteresis_steps if new_tier > 0 else 0)
                else:
                    held_tier = min(prev_tier, 2) if new_tier == 0 else min(prev_tier, max(new_tier, 2))
                    if held_tier > new_tier:
                        self._enforce_tier(comb_mask[i], held_tier)
                    self._hyst_state[aid] = (held_tier, hold_rem - 1)
                if 0 <= self.ACT_YIELD_STOP < self.num_actions:
                    comb_mask[i, self.ACT_YIELD_STOP] = True

        if is_1d:
            return comb_mask[0], vis_mask[0], bel_mask[0]
        return comb_mask, vis_mask, bel_mask

    def get_shield_mask(
        self,
        obs: np.ndarray,
        env_mask: np.ndarray,
        *,
        belief_probs: np.ndarray | None = None,
        active_mask: np.ndarray | None = None,
        agent_ids: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Convenience wrapper returning combined ``shield_mask`` matching ``env_mask.shape``."""
        comb_mask, _, _ = self.evaluate_masks(
            obs,
            env_mask,
            belief_probs=belief_probs,
            active_mask=active_mask,
            agent_ids=agent_ids,
        )
        return comb_mask

    def region_max_probs(self, belief_probs: np.ndarray) -> dict[str, float]:
        """Summarize max predicted belief probability per polar region for one step."""
        b = np.asarray(belief_probs, dtype=np.float32).reshape(-1)
        return {
            r_name: float(np.max(b[r_mask])) if np.any(r_mask) else 0.0
            for r_name, r_mask in self.region_masks.items()
        }

    def record_episode(
        self,
        belief_probs: np.ndarray,
        belief_targets: np.ndarray,
    ) -> None:
        """Append one completed agent trajectory ``(T, belief_dim)`` for closed-loop recalibration."""
        if not self.enabled or self.static_calib:
            return
        probs = np.asarray(belief_probs, dtype=np.float32)
        targs = np.asarray(belief_targets, dtype=np.float32)
        if probs.ndim != 2 or probs.shape[0] <= 0 or probs.shape != targs.shape:
            return
        self._calib_episodes.append((probs.copy(), targs.copy()))

    def recalibrate(
        self,
        rng: np.random.Generator | None = None,
    ) -> dict[str, float]:
        """Refresh Region-Mondrian conformal thresholds from the rolling on-policy episode buffer."""
        if (
            not self.enabled
            or self.static_calib
            or len(self._calib_episodes) < self.min_calib_episodes
        ):
            return dict(self.tau0_by_region)

        gen = rng if rng is not None else np.random.default_rng(0)
        min_samples = max(3, self.min_calib_episodes // 2)
        for r_name, r_mask in self.region_masks.items():
            if not np.any(r_mask):
                continue
            pos_scores: list[float] = []
            neg_scores: list[float] = []
            for probs_ep, targs_ep in self._calib_episodes:
                p_reg = np.max(probs_ep[:, r_mask], axis=1)
                y_reg = np.any(targs_ep[:, r_mask] > 0.5, axis=1)
                pos_idx = np.flatnonzero(y_reg)
                neg_idx = np.flatnonzero(~y_reg)
                if pos_idx.size > 0:
                    pos_scores.append(1.0 - float(np.quantile(p_reg[pos_idx], 0.50)))
                if neg_idx.size > 0:
                    pick_n = int(neg_idx[int(gen.integers(neg_idx.size))])
                    neg_scores.append(float(p_reg[pick_n]))

            if len(pos_scores) >= min_samples:
                arr_p = np.asarray(pos_scores, dtype=np.float64)
                lvl_p = min(1.0, math.ceil((len(arr_p) + 1) * (1.0 - self.alpha)) / float(len(arr_p)))
                q1 = float(np.quantile(arr_p, lvl_p, method="higher"))
                new_t1 = float(np.clip(1.0 - q1, 0.14, 0.55))
                self.tau1_by_region[r_name] = 0.5 * self.tau1_by_region[r_name] + 0.5 * new_t1

            if len(neg_scores) >= min_samples:
                arr_n = np.asarray(neg_scores, dtype=np.float64)
                lvl_n = min(1.0, math.ceil((len(arr_n) + 1) * (1.0 - self.alpha)) / float(len(arr_n)))
                q0 = float(np.quantile(arr_n, lvl_n, method="higher"))
                new_t0 = float(np.clip(q0, 0.24, 0.85))
                blended_t0 = 0.5 * self.tau0_by_region[r_name] + 0.5 * new_t0
                self.tau0_by_region[r_name] = float(
                    np.clip(max(blended_t0, self.tau1_by_region[r_name] + 0.06), 0.24, 0.85)
                )
            else:
                self.tau0_by_region[r_name] = float(
                    np.clip(
                        max(self.tau0_by_region[r_name], self.tau1_by_region[r_name] + 0.06),
                        0.24,
                        0.85,
                    )
                )

        self.recalib_count += 1
        return dict(self.tau0_by_region)

    def state_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "belief_dim": self.belief_dim,
            "tau0_by_region": dict(self.tau0_by_region),
            "tau1_by_region": dict(self.tau1_by_region),
            "recalib_count": int(self.recalib_count),
            "static_calib": bool(self.static_calib),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "tau0_by_region" in state and isinstance(state["tau0_by_region"], Mapping):
            for k, v in state["tau0_by_region"].items():
                if k in self.tau0_by_region:
                    self.tau0_by_region[k] = float(v)
        if "tau1_by_region" in state and isinstance(state["tau1_by_region"], Mapping):
            for k, v in state["tau1_by_region"].items():
                if k in self.tau1_by_region:
                    self.tau1_by_region[k] = float(v)
        if "recalib_count" in state:
            self.recalib_count = int(state["recalib_count"])
