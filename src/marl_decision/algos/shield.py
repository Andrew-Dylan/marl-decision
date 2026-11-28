"""Milestone M4: Two-layer pre-sampling safety shield (kinematic OBB/TTC + Mondrian conformal belief) and Lagrangian dual."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import math
from typing import Any

import numpy as np
import torch

from marl_decision.algos.config import AlgoConfig
from marl_decision.envs.observation import compute_2d_ttc
from marl_decision.envs.visibility import POLAR_BELIEF_DIM, get_polar_region_masks


class LagrangianMultiplier:
    """Dual ascent multiplier for CMDP expected step safety cost constraint."""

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

    def update(self, mean_step_cost: float) -> float:
        """Projected dual gradient ascent: ``lambda <- clip(lambda + lr * (J_c - d_c), 0, lambda_max)``."""
        if not self.enabled:
            self.value = 0.0
            return 0.0
        new_val = self.value + self.lr * (float(mean_step_cost) - self.cost_limit)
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

        self.region_masks = get_polar_region_masks(
            self.belief_dim if self.belief_dim in (18, 24) else POLAR_BELIEF_DIM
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
            t1 = float(np.clip(base_t1 * scale_t1.get(r_name, 1.0), 0.03, 0.60))
            t0 = float(np.clip(max(base_t0 * scale_t0.get(r_name, 1.0), t1 + 0.05), 0.08, 0.90))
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

    def evaluate_masks(
        self,
        obs: np.ndarray,
        env_mask: np.ndarray,
        *,
        belief_probs: np.ndarray | None = None,
        active_mask: np.ndarray | None = None,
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

            # Layer 1a: Visible cyclists in ego observation slots
            for k in range(self.max_cyclists):
                base = cyc_start + k * self.slot_dim
                if base + 6 > self.obs_dim:
                    break
                if float(row[base]) <= 0.05:
                    continue
                rel_long = float(row[base + 1]) * self.perception_range
                rel_lat = float(row[base + 2]) * self.perception_range
                rel_vlong = float(row[base + 3]) * 15.0
                rel_vlat = float(row[base + 4]) * 15.0
                ttc_cyc = float(row[base + 5]) * self.ttc_horizon
                dist_c = math.hypot(rel_long, rel_lat)
                closing_c = (rel_long * rel_vlong + rel_lat * rel_vlat) < -0.5

                if ego_speed > 0.3 and (
                    ttc_cyc < self.ttc_threshold
                    or (rel_long > -1.5 and dist_c < 8.0 and closing_c)
                ):
                    self._block(vis_mask[i], (self.ACT_ACCEL, self.ACT_STRONG_ACCEL))
                if ego_speed > 0.8 and (
                    ttc_cyc < self.hard_ttc_threshold
                    or (-0.5 <= rel_long < 5.5 and abs(rel_lat) < 2.5 and closing_c)
                ):
                    self._block(
                        vis_mask[i],
                        (
                            self.ACT_KEEP,
                            self.ACT_ACCEL,
                            self.ACT_STRONG_ACCEL,
                            self.ACT_LANE_LEFT,
                            self.ACT_LANE_RIGHT,
                        ),
                    )

            # Layer 1b: Visible motorized vehicles (rear-end leader + crossing TTC + occluder proxy)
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

                # Same-lane forward leader kinematics
                if v_long > 1.0 and abs(v_lat) < 2.2:
                    gap = max(0.0, v_long - 4.8)
                    v_close = max(0.0, -v_dvlong)
                    ttc_long = gap / max(v_close, 1e-4)
                    d_warn = (v_close * v_close) / 6.0 + ego_speed * 0.6 + self.min_headway_m
                    d_hard = (v_close * v_close) / 7.0 + self.min_headway_m
                    if ego_speed > 0.4 and (gap < d_warn or ttc_long < self.ttc_threshold):
                        self._block(vis_mask[i], (self.ACT_ACCEL, self.ACT_STRONG_ACCEL))
                    if ego_speed > 0.8 and (gap < d_hard or ttc_long < self.hard_ttc_threshold):
                        self._block(
                            vis_mask[i],
                            (self.ACT_KEEP, self.ACT_ACCEL, self.ACT_STRONG_ACCEL),
                        )
                elif v_long > -1.0 and abs(v_lat) >= 2.2:
                    # Crossing / merging vehicle conflict via 2D constant-velocity TTC
                    ttc_2d = compute_2d_ttc(
                        (0.0, 0.0),
                        (ego_speed, 0.0),
                        (v_long, v_lat),
                        (ego_speed + v_dvlong, v_dvlat),
                        radius_sum=2.8,
                        horizon=self.ttc_horizon,
                    )
                    if ego_speed > 0.5 and ttc_2d < self.ttc_threshold:
                        self._block(vis_mask[i], (self.ACT_ACCEL, self.ACT_STRONG_ACCEL))
                    if ego_speed > 1.0 and ttc_2d < self.hard_ttc_threshold:
                        self._block(
                            vis_mask[i],
                            (
                                self.ACT_KEEP,
                                self.ACT_ACCEL,
                                self.ACT_STRONG_ACCEL,
                                self.ACT_LANE_LEFT,
                                self.ACT_LANE_RIGHT,
                            ),
                        )

            # Layer 2: Occlusion conformal belief gate (strictly predicted belief + obs context)
            if bel_2d is not None and (in_junc or dist_junc <= 28.0) and has_occluder_35m:
                b_row = bel_2d[i]
                for r_name in self.ACTIONABLE_REGIONS:
                    r_mask = self.region_masks.get(r_name)
                    if r_mask is None or not np.any(r_mask):
                        continue
                    p_reg = float(np.max(b_row[r_mask]))
                    tau0 = float(self.tau0_by_region.get(r_name, 0.25))
                    tau1 = float(self.tau1_by_region.get(r_name, 0.10))
                    if p_reg >= tau0:
                        self._block(
                            bel_mask[i],
                            (
                                self.ACT_ACCEL,
                                self.ACT_STRONG_ACCEL,
                                self.ACT_LANE_LEFT,
                                self.ACT_LANE_RIGHT,
                            ),
                        )
                        if ego_speed > self.creep_speed_mps:
                            self._block(bel_mask[i], (self.ACT_KEEP,))
                    elif p_reg >= tau1 and ego_speed > (self.creep_speed_mps + 1.5):
                        self._block(
                            bel_mask[i],
                            (
                                self.ACT_STRONG_ACCEL,
                                self.ACT_LANE_LEFT,
                                self.ACT_LANE_RIGHT,
                            ),
                        )

            # Invariant: braking actions always permitted in shield_mask
            for safe_act in (self.ACT_DECEL, self.ACT_YIELD_STOP):
                if 0 <= safe_act < self.num_actions:
                    vis_mask[i, safe_act] = True
                    bel_mask[i, safe_act] = True

        comb_mask = vis_mask & bel_mask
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
    ) -> np.ndarray:
        """Convenience wrapper returning combined ``shield_mask`` matching ``env_mask.shape``."""
        comb_mask, _, _ = self.evaluate_masks(
            obs,
            env_mask,
            belief_probs=belief_probs,
            active_mask=active_mask,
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
                    pick = int(pos_idx[int(gen.integers(pos_idx.size))])
                    pos_scores.append(1.0 - float(p_reg[pick]))
                if neg_idx.size > 0:
                    pick_n = int(neg_idx[int(gen.integers(neg_idx.size))])
                    neg_scores.append(float(p_reg[pick_n]))

            if len(pos_scores) >= 3:
                arr_p = np.asarray(pos_scores, dtype=np.float64)
                lvl_p = min(1.0, math.ceil((len(arr_p) + 1) * (1.0 - self.alpha)) / float(len(arr_p)))
                q1 = float(np.quantile(arr_p, lvl_p, method="higher"))
                new_t1 = float(np.clip(1.0 - q1, 0.03, 0.60))
                self.tau1_by_region[r_name] = 0.5 * self.tau1_by_region[r_name] + 0.5 * new_t1

            if len(neg_scores) >= 3:
                arr_n = np.asarray(neg_scores, dtype=np.float64)
                lvl_n = min(1.0, math.ceil((len(arr_n) + 1) * (1.0 - self.alpha)) / float(len(arr_n)))
                q0 = float(np.quantile(arr_n, lvl_n, method="higher"))
                new_t0 = float(np.clip(q0, 0.10, 0.85))
                blended_t0 = 0.5 * self.tau0_by_region[r_name] + 0.5 * new_t0
                self.tau0_by_region[r_name] = float(
                    np.clip(max(blended_t0, self.tau1_by_region[r_name] + 0.03), 0.10, 0.85)
                )
            else:
                self.tau0_by_region[r_name] = float(
                    np.clip(
                        max(self.tau0_by_region[r_name], self.tau1_by_region[r_name] + 0.03),
                        0.10,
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
