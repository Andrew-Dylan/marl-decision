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
    _obb_distance_raw,
    _obb_ttc_raw,
)
from marl_decision.envs.visibility import (
    POLAR_ACTIONABLE_SECTORS_18,
    POLAR_ANGULAR_SECTORS_24,
    POLAR_BELIEF_DIM,
    POLAR_BELIEF_DIM_24,
    POLAR_RADIAL_RINGS,
    get_polar_region_masks,
)

# Precomputed OBB half-extents, circumradii, and heading (sin, cos) constants for
# zero-allocation pure-float safety shield queries.
_EGO_HL: float = 2.25
_EGO_HW: float = 0.90
_EGO_R: float = math.hypot(_EGO_HL, _EGO_HW)
_CYC_HL: float = 0.90
_CYC_HW: float = 0.325
_CYC_R: float = math.hypot(_CYC_HL, _CYC_HW)
_VEH_HL: float = 2.35
_VEH_HW: float = 0.95
_VEH_R: float = math.hypot(_VEH_HL, _VEH_HW)
_SHIELD_ANG_SC: dict[float, tuple[float, float]] = {
    deg: (math.sin(math.radians(deg)), math.cos(math.radians(deg)))
    for deg in (-68.0, -60.0, -48.0, -28.0, -22.0, -20.0, 20.0, 22.0, 28.0, 48.0, 68.0)
}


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
        cost_f = float(mean_episode_cost)
        if not math.isfinite(cost_f):
            raise FloatingPointError(
                f"Non-finite mean_episode_cost={mean_episode_cost!r} passed to LagrangianMultiplier.update()."
            )
        if not self.enabled:
            self.value = 0.0
            return 0.0
        new_val = self.value + self.lr * (cost_f - self.cost_limit)
        if not math.isfinite(new_val):
            raise FloatingPointError(
                f"Non-finite Lagrangian update result={new_val!r} from value={self.value!r}, cost={cost_f!r}."
            )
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
    ACT_MILD_ACCEL: int = 7
    ACT_MILD_DECEL: int = 8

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
        self.early_smooth_yield = bool(getattr(cfg, "shield_early_smooth_yield", False))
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
        self._region_indices: dict[str, tuple[int, ...]] = {
            r_name: tuple(int(idx) for idx in np.flatnonzero(r_mask))
            for r_name, r_mask in self.region_masks.items()
        }
        self._left_lat_indices: tuple[int, ...] = tuple(
            int(idx) for idx in np.flatnonzero(self.left_lateral_mask)
        )
        self._right_lat_indices: tuple[int, ...] = tuple(
            int(idx) for idx in np.flatnonzero(self.right_lateral_mask)
        )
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
        if bool(mask_row[self.ACT_ACCEL]) or (
            self.num_actions >= 9 and bool(mask_row[self.ACT_MILD_ACCEL])
        ):
            return 1
        if bool(mask_row[self.ACT_KEEP]):
            return 2
        if bool(mask_row[self.ACT_DECEL]) or (
            self.num_actions >= 9 and bool(mask_row[self.ACT_MILD_DECEL])
        ):
            return 3
        return 4

    def _enforce_tier(self, mask_row: np.ndarray, tier: int) -> None:
        if tier >= 1:
            self._block(mask_row, (self.ACT_STRONG_ACCEL,))
        if tier >= 2:
            if self.num_actions >= 9:
                self._block(mask_row, (self.ACT_ACCEL, self.ACT_MILD_ACCEL))
            else:
                self._block(mask_row, (self.ACT_ACCEL,))
        if tier >= 3:
            self._block(mask_row, (self.ACT_KEEP,))
        if tier >= 4:
            if self.num_actions >= 9:
                self._block(mask_row, (self.ACT_DECEL, self.ACT_MILD_DECEL))
            else:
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
                self._block(
                    mask_row,
                    (self.ACT_ACCEL, self.ACT_MILD_ACCEL)
                    if self.num_actions >= 9
                    else (self.ACT_ACCEL,),
                )
            if ego_speed > c_spd:
                self._block(mask_row, (self.ACT_KEEP,))
            if ego_speed > (c_spd + 3.0):
                self._block(
                    mask_row,
                    (self.ACT_DECEL, self.ACT_MILD_DECEL)
                    if self.num_actions >= 9
                    else (self.ACT_DECEL,),
                )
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
        env_2d = env_b[None, :] if (is_1d and env_b.ndim == 1) else env_b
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
        midblock_stall_flags = [False] * bsz

        cyc_start = self.ego_dim
        veh_start = self.ego_dim + self.max_cyclists * self.slot_dim

        obs_rows = obs_2d.tolist()
        bel_rows = bel_2d.tolist() if bel_2d is not None else None
        ego_dim = self.ego_dim
        obs_dim = self.obs_dim
        max_spd = self.max_speed
        p_range = self.perception_range
        ttc_h = self.ttc_horizon

        for i in range(bsz):
            if act_2d is not None and not bool(act_2d[i]):
                continue
            row = obs_rows[i]
            non_zero = False
            for j_e in range(ego_dim):
                v_e = row[j_e]
                if v_e > 1e-8 or v_e < -1e-8:
                    non_zero = True
                    break
            if not non_zero:
                continue

            ego_speed = row[0] * max_spd
            if ego_speed < 0.0:
                ego_speed = 0.0
            dist_junc = row[4] * p_range
            in_junc = row[5] > 0.5
            turn_l = (ego_dim >= 9) and (row[6] > 0.5)
            turn_r = (ego_dim >= 9) and (row[8] > 0.5)
            if ego_dim >= 11:
                tls_dist = row[9] * p_range
                tls_green = row[10] > 0.5
            elif ego_dim >= 8:
                tls_dist = row[6] * p_range
                tls_green = row[7] > 0.5
            else:
                tls_dist = p_range
                tls_green = True
            near_junc = in_junc or (dist_junc <= 22.0)
            has_junc_foe = False
            has_tight_foe = False
            has_cyc_junc_foe = False
            has_cyc_tight_foe = False
            has_close_ahead_cyc = False
            has_close_ahead_veh = False

            v_surge = min(self.max_speed, max(ego_speed + 1.6, 1.2))
            v_strong = min(self.max_speed, max(ego_speed + 2.6, 2.2))
            ttc_h = self.ttc_horizon

            # Speed-aware stopping thresholds: keep moderate-speed behavior aligned with
            # (hard_ttc_threshold, +0.5s) while extending braking runway at higher speeds.
            t_warn = self.ttc_threshold
            t_hard = min(self.ttc_threshold, max(self.hard_ttc_threshold, (ego_speed - 3.0) / 3.2))
            t_mod = min(self.ttc_threshold, max(self.hard_ttc_threshold + 0.5, t_hard + 0.4))

            if self.num_actions >= 9:
                act_accel: tuple[int, ...] = (
                    self.ACT_MILD_ACCEL,
                    self.ACT_ACCEL,
                    self.ACT_STRONG_ACCEL,
                )
                act_gentle_mod: tuple[int, ...] = (
                    self.ACT_KEEP,
                    self.ACT_MILD_ACCEL,
                    self.ACT_ACCEL,
                    self.ACT_STRONG_ACCEL,
                    self.ACT_LANE_LEFT,
                    self.ACT_LANE_RIGHT,
                )
                act_mod: tuple[int, ...] = (
                    self.ACT_KEEP,
                    self.ACT_MILD_ACCEL,
                    self.ACT_ACCEL,
                    self.ACT_STRONG_ACCEL,
                    self.ACT_MILD_DECEL,
                    self.ACT_LANE_LEFT,
                    self.ACT_LANE_RIGHT,
                )
                act_hard: tuple[int, ...] = (
                    self.ACT_KEEP,
                    self.ACT_MILD_ACCEL,
                    self.ACT_ACCEL,
                    self.ACT_STRONG_ACCEL,
                    self.ACT_MILD_DECEL,
                    self.ACT_DECEL,
                    self.ACT_LANE_LEFT,
                    self.ACT_LANE_RIGHT,
                )
            else:
                act_accel = (self.ACT_ACCEL, self.ACT_STRONG_ACCEL)
                act_gentle_mod = (
                    self.ACT_KEEP,
                    self.ACT_ACCEL,
                    self.ACT_STRONG_ACCEL,
                    self.ACT_LANE_LEFT,
                    self.ACT_LANE_RIGHT,
                )
                act_mod = act_gentle_mod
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
                ttc_cyc = float(row[base + 5]) * ttc_h
                if self.slot_dim >= 9 and base + 8 <= self.obs_dim:
                    cos_dt = float(row[base + 6])
                    sin_dt = float(row[base + 7])
                else:
                    cos_dt, sin_dt = 0.0, 0.0
                if (abs(cos_dt) + abs(sin_dt)) > 1e-4:
                    norm_c = math.hypot(cos_dt, sin_dt)
                    cu_x = -sin_dt / norm_c
                    cu_y = cos_dt / norm_c
                else:
                    cu_x, cu_y = 0.0, 1.0
                vx_c = -c_dvlat
                vy_c = ego_speed + c_dvlong
                c_dist = math.hypot(c_long, c_lat)
                c_spd = math.hypot(vx_c, vy_c)
                cx_rel = -c_lat
                cy_rel = c_long

                d_obb = _obb_distance_raw(
                    0.0, 0.0, 0.0, 1.0, _EGO_HL, _EGO_HW,
                    cx_rel, cy_rel, cu_x, cu_y, _CYC_HL, _CYC_HW,
                )
                ttc_s = _obb_ttc_raw(
                    0.0, 0.0, 0.0, v_surge, 0.0, 1.0, _EGO_HL, _EGO_HW, _EGO_R,
                    cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, _CYC_HL, _CYC_HW, _CYC_R,
                    0.225, ttc_h,
                )
                ttc_sa = _obb_ttc_raw(
                    0.0, 0.0, 0.0, v_strong, 0.0, 1.0, _EGO_HL, _EGO_HW, _EGO_R,
                    cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, _CYC_HL, _CYC_HW, _CYC_R,
                    0.225, ttc_h,
                )
                ttc_c = _obb_ttc_raw(
                    0.0, 0.0, 0.0, ego_speed, 0.0, 1.0, _EGO_HL, _EGO_HW, _EGO_R,
                    cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, _CYC_HL, _CYC_HW, _CYC_R,
                    0.225, ttc_h,
                )
                if c_long > -0.8:
                    ttc_c = min(ttc_cyc, ttc_c)
                cyc_lat_receding = (abs(c_lat) > 3.5) and ((c_lat * c_dvlat) > 0.25)
                ego_turning_toward_cyc = (in_junc or dist_junc <= 18.0) and (
                    (turn_r and c_lat <= 0.5) or (turn_l and c_lat >= -0.5)
                )
                cyc_conflict_relevant = (
                    (not cyc_lat_receding)
                    or ego_turning_toward_cyc
                    or ttc_c < 4.0
                    or ttc_s < 3.5
                )
                if -1.0 < c_long <= 12.0 and abs(c_lat) <= 3.0:
                    has_close_ahead_cyc = True
                cyc_stopped_side_clear = bool(
                    c_spd < 0.25
                    and d_obb >= 0.85
                    and abs(c_lat) >= 1.6
                    and ttc_s >= 3.5
                    and ttc_c >= 3.5
                ) or bool(
                    self.early_smooth_yield
                    and in_junc
                    and ego_speed < 0.15
                    and c_spd < 0.15
                    and d_obb >= 1.1
                )
                cyc_stopped_far_side = bool(
                    c_spd < 0.30
                    and d_obb >= 1.5
                    and abs(c_lat) >= 2.2
                    and ttc_s >= 3.5
                    and ttc_c >= 3.5
                )
                cyc_stopped_side_yielding = bool(
                    (in_junc or dist_junc <= 4.0) and ego_speed < 3.5 and cyc_stopped_side_clear
                )
                cyc_heading_parallel = (
                    (abs(cos_dt) + abs(sin_dt) > 1e-4)
                    and (abs(cos_dt) > 0.85)
                    and (abs(sin_dt) < 0.45)
                )
                cyc_parallel_lane_clear = bool(
                    cyc_heading_parallel
                    and abs(c_lat) >= 2.35
                    and (
                        (
                            abs(c_dvlat) <= 0.65
                            and ttc_c >= 3.5
                            and ttc_s >= 3.2
                            and d_obb >= 0.90
                        )
                        or (
                            # Waymo separated sidepath rule: on an open straight road segment
                            # away from the junction, a cyclist riding strictly parallel on the
                            # separated bike path (>=2.4m lateral, >=1.0m OBB gap) is NOT a conflict
                            # even if a gentle 4-5 deg boulevard curve induces slight apparent c_dvlat.
                            self.early_smooth_yield
                            and (not in_junc)
                            and dist_junc > 12.0
                            and abs(cos_dt) > 0.92
                            and abs(c_lat) >= 2.45
                            and abs(c_dvlat) <= 1.5
                            and d_obb >= 1.0
                        )
                    )
                )
                cyc_parallel_adjacent = bool(
                    cyc_parallel_lane_clear and not ego_turning_toward_cyc
                )
                # Zone 30 narrow one-way contraflow cyclist (Double-sens cyclable):
                # strictly parallel oncoming cyclist in tight lateral throat
                # (1.35 <= |c_lat| < 2.25 -> 0.125..1.025m physical lateral gap,
                # below the 1.0m urban passing clearance without head-on overlap).
                # Uses early smooth ACT_DECEL moderation instead of late panic slamming.
                cyc_narrow_contraflow = bool(
                    (abs(cos_dt) + abs(sin_dt) > 1e-4)
                    and (cos_dt < -0.85)
                    and (abs(sin_dt) < 0.25)
                    and (abs(c_dvlat) <= 0.45)
                    and (vy_c < -0.5)
                    and (1.35 <= abs(c_lat) < 2.25)
                    and (d_obb >= 0.20)
                    and not ego_turning_toward_cyc
                )
                if cyc_narrow_contraflow and 0.0 < c_long <= 28.0:
                    if ego_speed > 5.8 and c_long <= 15.0:
                        self._block(vis_mask[i], act_hard)
                    elif ego_speed > 4.0:
                        self._block(vis_mask[i], act_mod)
                    elif ego_speed > 3.5:
                        self._block(vis_mask[i], act_accel)
                if (
                    near_junc
                    and c_long > -0.8
                    and c_dist <= 24.0
                    and abs(c_lat) <= 14.0
                    and cyc_conflict_relevant
                    and not cyc_parallel_adjacent
                    and not (cyc_stopped_far_side and ego_speed < 5.0)
                ):
                    has_junc_foe = True
                    has_cyc_junc_foe = True
                    if c_dist <= 14.0:
                        has_tight_foe = True
                        has_cyc_tight_foe = True
                cyc_lat_closing = (c_lat * c_dvlat) < (-0.45 * abs(c_lat))
                in_front_cone = c_long > -0.8 and abs(c_lat) < (
                    1.6 if (in_junc and c_spd < 0.25) else 2.4
                )
                standstill_blocked = (in_front_cone and d_obb < 2.8) or (
                    c_long > -0.8 and d_obb < 1.4 and (not cyc_stopped_side_clear) and (not cyc_parallel_adjacent)
                )
                if (
                    self.early_smooth_yield
                    and (in_junc or (dist_junc <= 12.0 and tls_green))
                    and ego_speed < 0.25
                    and c_spd < 0.20
                    and d_obb >= 0.30
                    and _obb_ttc_raw(
                        0.0, 0.0, 0.0, 2.5, 0.0, 1.0, _EGO_HL, _EGO_HW, _EGO_R,
                        cx_rel, cy_rel, 0.0, 0.0, cu_x, cu_y, _CYC_HL, _CYC_HW, _CYC_R,
                        0.12, 1.5,
                    )
                    >= 1.5
                ):
                    # Mutual dead-stop on or right past a bike crossing where the stopped cyclist
                    # is clear of ego's forward path: allow gentle exit so both clear instead of locking.
                    standstill_blocked = False
                    ttc_s = max(ttc_s, 3.5)
                    ttc_c = max(ttc_c, 3.5)
                    ttc_sa = max(ttc_sa, 3.8)

                if c_long > -0.8 and not (self.early_smooth_yield and cyc_parallel_adjacent):
                    if (
                        standstill_blocked
                        or ttc_c < max(t_warn, 3.3)
                        or (ego_speed > 5.0 and ttc_c < 3.85 and c_dist <= 36.0 and cyc_conflict_relevant)
                        or (c_dist < 26.0 and ttc_s < 3.0)
                        or (
                            0.0 < c_long <= 10.0
                            and abs(c_lat) <= 2.4
                            and c_spd > 1.5
                            and (c_dvlong <= 0.8 or (c_lat * c_dvlat) < -0.5)
                        )
                    ):
                        self._block(vis_mask[i], act_accel)
                    elif c_dist < 32.0 and ttc_sa < 3.5:
                        self._block(vis_mask[i], (self.ACT_STRONG_ACCEL,))
                    if ego_speed > 0.02 and (
                        standstill_blocked
                        or ttc_c < t_mod
                        or (
                            ego_speed > 2.5
                            and ttc_c < 3.25
                            and (in_junc or c_long <= (dist_junc + 6.0) or c_dist <= 18.0)
                        )
                    ):
                        self._block(vis_mask[i], act_mod)
                    elif (
                        self.early_smooth_yield
                        and ego_speed > 3.0
                        and cyc_conflict_relevant
                        and (not cyc_parallel_adjacent)
                        and (not cyc_stopped_side_clear)
                        and not (c_spd < 1.5 and c_dist > 8.0)
                        and (
                            (ego_turning_toward_cyc and c_dist <= 18.0 and c_spd > 0.5)
                            or (c_dist <= 22.0 and (ttc_c < 3.8 or ttc_s < 3.4))
                        )
                    ):
                        self._block(vis_mask[i], act_gentle_mod)
                    if ego_speed > 0.35 and (
                        (
                            d_obb < 1.8
                            and (not cyc_stopped_side_clear)
                            and (not cyc_parallel_adjacent)
                            and (not (cyc_parallel_lane_clear and not in_junc and dist_junc > 3.0))
                            and (not (cyc_narrow_contraflow and ego_speed <= 5.8))
                        )
                        or (ttc_c < t_hard and not (cyc_narrow_contraflow and ego_speed <= 5.8))
                    ):
                        self._block(vis_mask[i], act_hard)

                # 2D Closest-Point-of-Approach (CPA) proactive cyclist moderation (pure 92d obs):
                # detects fast perpendicular approaching cyclists (5-8 m/s, 15-38m out) BEFORE
                # they enter a curved crossing so high-speed AVs glide down smoothly (~-1.8 m/s^2)
                # instead of emergency slamming (-4.5 m/s^2) with high CycDRAC / low CycTTC.
                # Strictly exclude parallel cyclists on separated sidepaths (never slam on open straightaways).
                if (
                    ego_speed > 5.5
                    and c_long > 2.0
                    and c_dist <= 38.0
                    and 1.2 <= abs(c_lat) <= 24.0
                    and (c_lat * c_dvlat) < -0.5
                    and not (self.early_smooth_yield and (cyc_parallel_adjacent or (cyc_heading_parallel and abs(c_lat) >= 2.35 and not ego_turning_toward_cyc)))
                ):
                    rvx = vx_c
                    rvy = vy_c - ego_speed
                    rv2 = rvx * rvx + rvy * rvy
                    if rv2 > 1.0:
                        t_cpa = -(cx_rel * rvx + cy_rel * rvy) / rv2
                        if 0.3 <= t_cpa <= 3.8:
                            d_cpa = math.hypot(cx_rel + rvx * t_cpa, cy_rel + rvy * t_cpa)
                            cpa_lat_lim = 3.2 if self.early_smooth_yield else 5.5
                            if d_cpa <= cpa_lat_lim:
                                v_cpa = math.sqrt(5.5 * 5.5 + 2.0 * 1.8 * max(0.0, c_long - 8.0))
                                if ego_speed > v_cpa + 2.5:
                                    self._block(vis_mask[i], act_hard)
                                elif ego_speed > v_cpa + 0.8:
                                    self._block(vis_mask[i], act_gentle_mod)
                                elif ego_speed > v_cpa - 0.2:
                                    self._block(vis_mask[i], act_accel)

                # Visible cyclist pre-stop-line yielding envelope (pure 92d obs):
                # halt cleanly behind the stop line instead of stopping on top of the bike crossing,
                # and start smooth deceleration early at high approach speeds so CycTTC stays >= 3s
                # without abrupt high-jerk slam braking or false stops for parallel adjacent bikes.
                if (
                    not in_junc
                    and 0.0 <= dist_junc <= 38.0
                    and c_long > -0.8
                    and c_dist <= 40.0
                    and abs(c_lat) <= 12.0
                    and c_long <= (dist_junc + 6.0)
                    and not (cyc_stopped_far_side and ego_speed < 5.0)
                    and not cyc_parallel_adjacent
                    and not cyc_narrow_contraflow
                    and (
                        ttc_c < 3.6
                        or ttc_s < 3.2
                        or (
                            dist_junc <= 20.0
                            and c_dist <= 24.0
                            and c_spd > 0.5
                            and abs(c_lat) <= 8.0
                            and (
                                abs(c_lat) <= 2.35
                                or cyc_lat_closing
                                or (not cyc_heading_parallel and not cyc_lat_receding)
                                or (
                                    ego_turning_toward_cyc
                                    and abs(c_lat) <= 6.5
                                    and not cyc_lat_receding
                                    and (vy_c > 0.5 or c_long > 0.0)
                                )
                            )
                        )
                    )
                ):
                    d_stop_cyc = max(0.0, dist_junc - 1.5)
                    v_hard_cyc = math.sqrt(2.0 * 2.2 * d_stop_cyc)
                    v_gentle_cyc = math.sqrt(2.0 * 0.8 * d_stop_cyc)
                    if ego_speed > v_hard_cyc + 1.5:
                        self._block(vis_mask[i], act_hard)
                    elif ego_speed > v_gentle_cyc + 0.2:
                        self._block(vis_mask[i], act_mod)
                    elif ego_speed >= max(0.0, v_gentle_cyc - 0.4):
                        self._block(vis_mask[i], act_accel)

                # Stage 2B: Visible right-hook & turning-cyclist conflict envelope (pure 92d obs).
                # Protects against genuine right-hook & bidirectional contraflow conflicts
                # without freezing for motionless side cyclists waiting at red lights or
                # slamming emergency brakes 10-16m before the stop line.
                cyc_side_stationary_clear = bool(
                    cyc_stopped_side_yielding or cyc_stopped_far_side
                )
                rh_rear_ok = (
                    c_long >= -0.5
                    or (
                        -5.5 <= c_long < -0.5
                        and -6.0 <= c_lat <= -0.8
                        and vy_c > max(min(ego_speed, 4.5) - 0.5, 2.2)
                        and (not in_junc or c_long >= -2.5)
                    )
                    or (
                        self.early_smooth_yield
                        and in_junc
                        and -7.5 <= c_long < -0.5
                        and -7.0 <= c_lat <= -0.8
                        and c_spd > 2.2
                    )
                    or (
                        not in_junc
                        and -7.5 <= c_long < -5.5
                        and -5.5 <= c_lat <= -0.8
                        and vy_c >= 5.5
                    )
                )
                rh_oncoming = vy_c < -1.0
                rh_max_long = 36.0 if rh_oncoming else 14.0
                rh_slower_trailing = (
                    (not in_junc)
                    and (dist_junc > 3.0)
                    and (c_long <= 0.5)
                    and (0.0 <= vy_c < max(ego_speed - 1.0, 2.8))
                )
                if (
                    turn_r
                    and (in_junc or (0.0 <= dist_junc <= (22.0 if rh_oncoming else 18.0)))
                    and (-7.5 <= c_long <= rh_max_long)
                    and (-8.5 <= c_lat <= -0.8)
                    and not (0.0 <= vy_c < 0.3 and c_long < 1.0)
                    and not (c_dvlat < -0.4 and c_lat < -2.5)
                    and not rh_slower_trailing
                    and rh_rear_ok
                    and (c_spd > 0.35 or c_long > -1.5)
                ):
                    min_tc_rh = ttc_h
                    min_ts_rh = ttc_h
                    rh_angles = (28.0, 48.0, 68.0) if (self.early_smooth_yield and in_junc) else (28.0, 48.0)
                    for ang in rh_angles:
                        au_x, au_y = _SHIELD_ANG_SC[ang]
                        tc_rh = _obb_ttc_raw(
                            0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, _CYC_HL, _CYC_HW, _CYC_R,
                            0.25, ttc_h,
                        )
                        ts_rh = _obb_ttc_raw(
                            0.0, 0.0, v_surge * au_x, v_surge * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, _CYC_HL, _CYC_HW, _CYC_R,
                            0.25, ttc_h,
                        )
                        if tc_rh < min_tc_rh:
                            min_tc_rh = tc_rh
                        if ts_rh < min_ts_rh:
                            min_ts_rh = ts_rh
                        if ts_rh < 2.8 or tc_rh < 3.0:
                            if cyc_side_stationary_clear:
                                self._block(vis_mask[i], (self.ACT_STRONG_ACCEL,))
                            elif in_junc or dist_junc <= 3.0:
                                self._block(vis_mask[i], act_accel)
                        if (
                            (in_junc or dist_junc <= 3.0)
                            and (not cyc_side_stationary_clear)
                            and ego_speed > 0.02
                            and tc_rh < max(t_mod, 2.4)
                        ):
                            self._block(vis_mask[i], act_mod)
                        if (
                            (in_junc or dist_junc <= 3.0)
                            and (not cyc_side_stationary_clear)
                            and ego_speed > 0.35
                            and tc_rh < max(t_hard, 1.8)
                        ):
                            self._block(vis_mask[i], act_hard)
                    rh_rear_catchup = bool(
                        (not in_junc)
                        and (-7.5 <= c_long < -0.5)
                        and (-5.5 <= c_lat <= -0.8)
                        and (vy_c > ego_speed + 0.8)
                        and ((-c_long) / max(vy_c - ego_speed, 0.5)) <= (dist_junc / max(ego_speed, 1.0) + 1.2)
                    )
                    if (
                        (not in_junc)
                        and (not cyc_side_stationary_clear)
                        and dist_junc <= (20.0 if rh_oncoming else 16.0)
                        and (
                            min_ts_rh < 2.8
                            or min_tc_rh < 3.0
                            or rh_rear_catchup
                            or (
                                rh_oncoming
                                and c_long > dist_junc
                                and abs(c_lat) <= 5.5
                                and ((c_long - dist_junc) / max(-vy_c, 1.0)) <= 4.2
                            )
                        )
                    ):
                        d_stop_rh = max(0.0, dist_junc - 1.5)
                        v_hard_rh = math.sqrt(2.0 * 2.2 * d_stop_rh)
                        v_gentle_rh = math.sqrt(2.0 * 0.8 * d_stop_rh)
                        if ego_speed > v_hard_rh + 1.5:
                            self._block(vis_mask[i], act_hard)
                        elif ego_speed > v_gentle_rh + 0.2:
                            self._block(vis_mask[i], act_mod)
                        elif ego_speed >= max(0.0, v_gentle_rh - 0.4):
                            self._block(vis_mask[i], act_accel)
                    if (
                        in_junc
                        and (not cyc_side_stationary_clear)
                        and ((-7.5 if self.early_smooth_yield else -2.5) <= c_long <= 8.0)
                        and ((-7.0 if self.early_smooth_yield else -6.0) <= c_lat <= -0.8)
                        and (
                            min_tc_rh < 3.0
                            or min_ts_rh < 2.8
                            or (c_long > -0.5 and abs(c_lat) < 3.6 and vy_c > 0.8)
                            or (self.early_smooth_yield and c_long >= -7.0 and c_spd > 2.5 and ego_speed > 3.5)
                        )
                    ):
                        if ego_speed > 2.2:
                            self._block(vis_mask[i], act_accel)
                        if ego_speed > 3.2:
                            self._block(vis_mask[i], act_mod)
                        if ego_speed > 4.6 and (c_long > -3.5 or min_tc_rh < 1.8):
                            self._block(vis_mask[i], act_hard)

                lh_oncoming = vy_c < -1.0
                lh_max_long = 46.0 if lh_oncoming else 16.0
                lh_max_dist_j = 22.0 if lh_oncoming else 18.0
                if (
                    turn_l
                    and (in_junc or (0.0 <= dist_junc <= lh_max_dist_j))
                    and (-3.0 <= c_long <= lh_max_long)
                    and (0.5 <= c_lat <= 9.0)
                    and (c_spd > 0.5 or c_long > -1.0)
                ):
                    min_tc_lh = ttc_h
                    min_ts_lh = ttc_h
                    lh_angles = (-28.0, -48.0, -60.0) if lh_oncoming else (-28.0, -48.0)
                    for ang in lh_angles:
                        au_x, au_y = _SHIELD_ANG_SC[ang]
                        tc_lh = _obb_ttc_raw(
                            0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, _CYC_HL, _CYC_HW, _CYC_R,
                            0.25, ttc_h,
                        )
                        ts_lh = _obb_ttc_raw(
                            0.0, 0.0, v_surge * au_x, v_surge * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, _CYC_HL, _CYC_HW, _CYC_R,
                            0.25, ttc_h,
                        )
                        if tc_lh < min_tc_lh:
                            min_tc_lh = tc_lh
                        if ts_lh < min_ts_lh:
                            min_ts_lh = ts_lh
                        if ts_lh < 2.8 or tc_lh < 3.0:
                            if cyc_side_stationary_clear:
                                self._block(vis_mask[i], (self.ACT_STRONG_ACCEL,))
                            elif in_junc or dist_junc <= 3.0:
                                self._block(vis_mask[i], act_accel)
                        if (
                            (in_junc or dist_junc <= 3.0)
                            and (not cyc_side_stationary_clear)
                            and ego_speed > 0.02
                            and tc_lh < t_mod
                        ):
                            self._block(vis_mask[i], act_mod)
                        if (
                            (in_junc or dist_junc <= 3.0)
                            and (not cyc_side_stationary_clear)
                            and ego_speed > 0.35
                            and tc_lh < t_hard
                        ):
                            self._block(vis_mask[i], act_hard)
                    lh_tc_thresh = 3.6 if lh_oncoming else 3.0
                    lh_ts_thresh = 3.4 if lh_oncoming else 2.8
                    if (
                        (not in_junc)
                        and (not cyc_side_stationary_clear)
                        and dist_junc <= lh_max_dist_j
                        and (
                            min_ts_lh < lh_ts_thresh
                            or min_tc_lh < lh_tc_thresh
                            or (
                                lh_oncoming
                                and c_long > dist_junc
                                and c_lat <= 5.0
                                and ((c_long - dist_junc) / max(-vy_c, 1.0)) <= 4.0
                            )
                        )
                    ):
                        d_stop_lh = max(0.0, dist_junc - 1.5)
                        v_hard_lh = math.sqrt(2.0 * 2.2 * d_stop_lh)
                        v_gentle_lh = math.sqrt(2.0 * 0.8 * d_stop_lh)
                        if ego_speed > v_hard_lh + 1.5:
                            self._block(vis_mask[i], act_hard)
                        elif ego_speed > v_gentle_lh + 0.2:
                            self._block(vis_mask[i], act_mod)
                        elif ego_speed >= max(0.0, v_gentle_lh - 0.4):
                            self._block(vis_mask[i], act_accel)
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
                    and not (c_spd < 0.25 and (not turn_l) and (not turn_r) and ttc_c >= 3.5 and d_obb >= 0.85)
                ):
                    for ang in (-22.0, 22.0):
                        au_x, au_y = _SHIELD_ANG_SC[ang]
                        tc = _obb_ttc_raw(
                            0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                            cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, _CYC_HL, _CYC_HW, _CYC_R,
                            0.225, ttc_h,
                        )
                        if tc < t_hard:
                            self._block(vis_mask[i], act_hard)
                        elif tc < t_mod:
                            self._block(vis_mask[i], act_mod)
                    if self.early_smooth_yield and c_spd > 0.8 and ego_speed > 2.2:
                        for ang in (-48.0, -28.0, 28.0, 48.0):
                            au_x, au_y = _SHIELD_ANG_SC[ang]
                            tc_w = _obb_ttc_raw(
                                0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                                cx_rel, cy_rel, vx_c, vy_c, cu_x, cu_y, _CYC_HL, _CYC_HW, _CYC_R,
                                0.25, ttc_h,
                            )
                            if tc_w < 1.35 and ego_speed > 3.2:
                                self._block(vis_mask[i], act_hard)
                            elif tc_w < 2.6:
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
                if 0.0 < v_long <= 14.0 and abs(v_lat) <= 2.3:
                    has_close_ahead_veh = True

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
                # following and priority RoW, skip normal motor OBB/TTC checks (keep only
                # occluder proxy, lane-change guards above, and cross-junction OBB guard
                # under early_smooth_yield for high-speed vehicles approaching an occupied
                # adjacent sub-junction).
                if not self.motor_vehicle_gating:
                    if (
                        self.early_smooth_yield
                        and near_junc
                        and ego_speed > 5.0
                        and 0.0 < v_long <= 24.0
                        and abs(v_lat) <= 4.0
                        and self.slot_dim >= 9
                        and base + 9 <= self.obs_dim
                    ):
                        cos_dt_x = float(row[base + 6])
                        sin_dt_x = float(row[base + 7])
                        is_opp_x = (cos_dt_x < -0.94) and (abs(sin_dt_x) < 0.12) and (abs(v_lat) > 2.5)
                        if abs(sin_dt_x) > 0.30 and not is_opp_x:
                            norm_vx = math.hypot(cos_dt_x, sin_dt_x)
                            if norm_vx > 1e-4:
                                vux_x = -sin_dt_x / norm_vx
                                vuy_x = cos_dt_x / norm_vx
                                ttc_xm = _obb_ttc_raw(
                                    0.0, 0.0, 0.0, ego_speed, 0.0, 1.0, _EGO_HL, _EGO_HW, _EGO_R,
                                    -v_lat, v_long, -v_dvlat, ego_speed + v_dvlong, vux_x, vuy_x,
                                    _VEH_HL, _VEH_HW, _VEH_R, 0.175, ttc_h,
                                )
                                if ttc_xm < t_hard:
                                    self._block(vis_mask[i], act_hard)
                                elif ttc_xm < t_mod:
                                    self._block(vis_mask[i], act_mod)
                                elif ttc_xm < t_warn:
                                    self._block(vis_mask[i], act_accel)
                    continue

                if self.slot_dim >= 9 and base + 9 <= self.obs_dim:
                    cos_dt = float(row[base + 6])
                    sin_dt = float(row[base + 7])
                    v_acc = float(row[base + 8]) * 5.0
                else:
                    cos_dt, sin_dt, v_acc = 1.0, 0.0, 0.0

                if abs(cos_dt) + abs(sin_dt) <= 1e-4:
                    vu_x, vu_y = 0.0, 1.0
                    same_dir_ok = abs(v_lat) < 2.1
                else:
                    norm_v = math.hypot(cos_dt, sin_dt)
                    vu_x = -sin_dt / norm_v
                    vu_y = cos_dt / norm_v
                    same_dir_ok = cos_dt > 0.2

                vx_o = -v_dvlat
                vy_o = ego_speed + v_dvlong
                v_spd = math.hypot(vx_o, vy_o)
                vx_rel = -v_lat
                vy_rel = v_long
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

                d_obb = _obb_distance_raw(
                    0.0, 0.0, 0.0, 1.0, _EGO_HL, _EGO_HW,
                    vx_rel, vy_rel, vu_x, vu_y, _VEH_HL, _VEH_HW,
                )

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
                    ttc_cur = _obb_ttc_raw(
                        0.0, 0.0, 0.0, ego_speed, 0.0, 1.0, _EGO_HL, _EGO_HW, _EGO_R,
                        vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, _VEH_HL, _VEH_HW, _VEH_R,
                        0.175, ttc_h,
                    )
                    ttc_srg = _obb_ttc_raw(
                        0.0, 0.0, 0.0, v_surge, 0.0, 1.0, _EGO_HL, _EGO_HW, _EGO_R,
                        vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, _VEH_HL, _VEH_HW, _VEH_R,
                        0.175, ttc_h,
                    )
                    ttc_sa_v = _obb_ttc_raw(
                        0.0, 0.0, 0.0, v_strong, 0.0, 1.0, _EGO_HL, _EGO_HW, _EGO_R,
                        vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, _VEH_HL, _VEH_HW, _VEH_R,
                        0.175, ttc_h,
                    )
                    if (in_junc or dist_junc <= 10.0) and (turn_l or turn_r):
                        ang_turn = -22.0 if turn_l else 22.0
                        au_x, au_y = _SHIELD_ANG_SC[ang_turn]
                        ttc_srg = min(
                            ttc_srg,
                            _obb_ttc_raw(
                                0.0, 0.0, v_surge * au_x, v_surge * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                                vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, _VEH_HL, _VEH_HW, _VEH_R,
                                0.175, ttc_h,
                            ),
                        )
                        ttc_sa_v = min(
                            ttc_sa_v,
                            _obb_ttc_raw(
                                0.0, 0.0, v_strong * au_x, v_strong * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                                vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, _VEH_HL, _VEH_HW, _VEH_R,
                                0.175, ttc_h,
                            ),
                        )
                        if ego_speed > 0.2:
                            ttc_cur = min(
                                ttc_cur,
                                _obb_ttc_raw(
                                    0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                                    vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, _VEH_HL, _VEH_HW, _VEH_R,
                                    0.175, ttc_h,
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
                            au_x, au_y = _SHIELD_ANG_SC[ang]
                            if ego_speed > 2.5:
                                t_es = _obb_ttc_raw(
                                    0.0, 0.0, v_surge * au_x, v_surge * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                                    vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, _VEH_HL, _VEH_HW, _VEH_R,
                                    0.175, ttc_h,
                                )
                                if t_es < 2.2:
                                    self._block(vis_mask[i], act_accel)
                            if ego_speed > 2.0:
                                tc = _obb_ttc_raw(
                                    0.0, 0.0, ego_speed * au_x, ego_speed * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                                    vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, _VEH_HL, _VEH_HW, _VEH_R,
                                    0.175, ttc_h,
                                )
                                if tc < t_hard and ego_speed > 2.8:
                                    self._block(vis_mask[i], act_hard)
                                elif tc < t_mod and ego_speed > 2.2:
                                    self._block(vis_mask[i], act_mod)
                            elif v_spd > 1.5 and v_long > 1.0:
                                t_es = _obb_ttc_raw(
                                    0.0, 0.0, v_surge * au_x, v_surge * au_y, au_x, au_y, _EGO_HL, _EGO_HW, _EGO_R,
                                    vx_rel, vy_rel, vx_o, vy_o, vu_x, vu_y, _VEH_HL, _VEH_HW, _VEH_R,
                                    0.175, ttc_h,
                                )
                                if t_es < 1.8:
                                    self._block(vis_mask[i], act_accel)

            # Smooth junction-entry speed cap when turning or actively contested
            if self.motor_vehicle_gating:
                if near_junc and (turn_l or turn_r or has_junc_foe):
                    v_base = 5.5 if (turn_l or turn_r or has_tight_foe) else 7.0
                    v_cap = (
                        v_base
                        if in_junc
                        else math.sqrt(v_base * v_base + 2.0 * 1.8 * max(0.0, dist_junc - 2.0))
                    )
                    if ego_speed > v_cap - 0.3:
                        self._block(vis_mask[i], act_accel)
                    if ego_speed > v_cap + 1.2:
                        self._block(vis_mask[i], act_mod)
                    if ego_speed > v_cap + 2.6:
                        self._block(vis_mask[i], act_hard)
            elif near_junc and has_cyc_junc_foe:
                v_base = 5.5 if (turn_l or turn_r or has_cyc_tight_foe) else 7.0
                v_cap = (
                    v_base
                    if in_junc
                    else math.sqrt(v_base * v_base + 2.0 * 1.8 * max(0.0, dist_junc - 2.0))
                )
                if ego_speed > v_cap - 0.3:
                    self._block(vis_mask[i], act_accel)
                if ego_speed > v_cap + 1.2:
                    self._block(vis_mask[i], act_gentle_mod)
                if ego_speed > v_cap + 2.6:
                    self._block(vis_mask[i], act_hard)

            # Layer 2: Occlusion conformal belief gate (turn-aware for lateral blind spots, graded creep by zone)
            if bel_rows is not None and (in_junc or dist_junc <= 22.0) and has_occluder_35m:
                b_row = bel_rows[i]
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
                    r_idxs = self._region_indices.get(r_name)
                    if not r_idxs:
                        continue
                    p_reg = max(b_row[idx] for idx in r_idxs)
                    r_creep = (
                        self.creep_speed_mps
                        if r_name == "front_near"
                        else (self.creep_speed_mps + 1.5)
                    )
                    if vis_clear_in_box:
                        r_creep = max(r_creep, 2.6 if r_name == "front_near" else 3.5)
                    tau0_r = self.tau0_by_region.get(r_name, 0.25)
                    tau1_r = self.tau1_by_region.get(r_name, 0.14)
                    self._apply_belief_speed_gate(
                        bel_mask[i],
                        p_reg,
                        tau0_r,
                        tau1_r,
                        ego_speed,
                        creep_speed=r_creep,
                    )
                    # High-speed occluded-junction moderation: when approaching an occluded
                    # junction at >7.5 m/s and front belief is elevated (>= min(tau1, 0.18)),
                    # smoothly glide down before an occluded cyclist emerges (e.g. seed=2046).
                    if (
                        not in_junc
                        and dist_junc <= 22.0
                        and ego_speed > 7.5
                        and p_reg >= min(tau1_r, 0.18)
                    ):
                        if ego_speed > 10.0 and dist_junc <= 15.0:
                            self._block(bel_mask[i], act_hard)
                        elif ego_speed > 8.5:
                            self._block(bel_mask[i], act_mod)
                        else:
                            self._block(bel_mask[i], act_accel)

                if "right_hook_lateral" in self._region_indices:
                    tau0_lat = self.tau0_by_region.get("right_hook_lateral", 0.25)
                    tau1_lat = self.tau1_by_region.get("right_hook_lateral", 0.14)
                    p_left = (
                        max(b_row[idx] for idx in self._left_lat_indices)
                        if self._left_lat_indices
                        else 0.0
                    )
                    p_right = (
                        max(b_row[idx] for idx in self._right_lat_indices)
                        if self._right_lat_indices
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

            # Invariant: emergency yield_stop (-3.5 m/s^2) always permitted in vis_mask / bel_mask
            if 0 <= self.ACT_YIELD_STOP < self.num_actions:
                vis_mask[i, self.ACT_YIELD_STOP] = True
                bel_mask[i, self.ACT_YIELD_STOP] = True

            # Record wide-open mid-block stall candidate (pure 92d obs): stopped/creeping on
            # clear exit/mid-block road far from junction & red stop line with zero nearby foes.
            if (
                ego_speed < 1.2
                and not in_junc
                and dist_junc > 15.0
                and (tls_green or tls_dist > 22.0)
                and not has_close_ahead_veh
                and not has_close_ahead_cyc
            ):
                midblock_stall_flags[i] = True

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
                elif ego_spd < 0.25 or (ego_in_junc and ego_spd < 1.5 and new_tier == 0):
                    # Avoid 1-step whiplash directly from emergency YIELD_STOP (tier 4) to
                    # STRONG_ACCEL (tier 0) while still rolling; step through KEEP (tier 2)
                    # for one decision tick when transitioning out of an active slam.
                    if prev_tier >= 4 and new_tier == 0 and ego_spd > 0.05:
                        self._enforce_tier(comb_mask[i], 2)
                        self._hyst_state[aid] = (2, 0)
                    else:
                        self._hyst_state[aid] = (new_tier, self.hysteresis_steps if new_tier > 0 else 0)
                elif hold_rem <= 0:
                    # Belief-assisted occlusion continuity: if a visible cyclist threat
                    # just vanished behind an occluder while Layer 2 front belief stays
                    # >= tau1, avoid an immediate blind STRONG_ACCEL burst.
                    front_bel_alert = False
                    if bel_rows is not None and prev_tier >= 2 and new_tier == 0 and ego_spd >= 2.5:
                        b_row_h = bel_rows[i]
                        for r_h in ("front_near", "front_mid"):
                            r_idxs_h = self._region_indices.get(r_h)
                            if r_idxs_h and max(b_row_h[idx] for idx in r_idxs_h) >= self.tau1_by_region.get(r_h, 0.14):
                                front_bel_alert = True
                                break
                    if front_bel_alert:
                        self._enforce_tier(comb_mask[i], 2)
                        self._hyst_state[aid] = (2, 0)
                    else:
                        self._hyst_state[aid] = (new_tier, self.hysteresis_steps if new_tier > 0 else 0)
                else:
                    held_tier = min(prev_tier, 2) if new_tier == 0 else min(prev_tier, max(new_tier, 2))
                    if held_tier > new_tier:
                        self._enforce_tier(comb_mask[i], held_tier)
                    self._hyst_state[aid] = (held_tier, hold_rem - 1)
                if 0 <= self.ACT_YIELD_STOP < self.num_actions:
                    comb_mask[i, self.ACT_YIELD_STOP] = True

        # Layer 3 (Anti-mid-block-parking guard): if ALL visible + belief + env safety checks
        # allow acceleration on a wide-open mid-block road far from junctions and red stop lines,
        # disallow braking/parking at <1.2 m/s so AVs never stall motionless after clearing a junction.
        for i in range(bsz):
            if (
                midblock_stall_flags[i]
                and 0 <= self.ACT_ACCEL < self.num_actions
                and bool(comb_mask[i, self.ACT_ACCEL])
                and bool(env_2d[i, self.ACT_ACCEL])
            ):
                blk_stall = (
                    (self.ACT_KEEP, self.ACT_MILD_DECEL, self.ACT_DECEL, self.ACT_YIELD_STOP)
                    if self.num_actions >= 9
                    else (self.ACT_KEEP, self.ACT_DECEL, self.ACT_YIELD_STOP)
                )
                for a_blk in blk_stall:
                    if 0 <= a_blk < self.num_actions:
                        comb_mask[i, a_blk] = False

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
            "calibration_history": [
                (
                    np.asarray(probs, dtype=np.float32).copy(),
                    np.asarray(targs, dtype=np.float32).copy(),
                )
                for probs, targs in self._calib_episodes
            ],
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        restore_calibration_history: bool = True,
    ) -> None:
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
        if restore_calibration_history and "calibration_history" in state:
            hist = state["calibration_history"]
            if isinstance(hist, Sequence):
                self._calib_episodes.clear()
                for item in hist:
                    if isinstance(item, (tuple, list)) and len(item) == 2:
                        probs = np.asarray(item[0], dtype=np.float32)
                        targs = np.asarray(item[1], dtype=np.float32)
                        if probs.ndim == 2 and probs.shape[0] > 0 and probs.shape == targs.shape:
                            self._calib_episodes.append((probs.copy(), targs.copy()))
