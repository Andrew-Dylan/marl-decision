"""Layer 2 (isolated legacy): Occlusion polar-belief conformal gate & rolling recalibration.

Lazy initialization (P5): when ``use_belief=False``, polar region masks and calibration
buffers are NOT allocated at startup unless explicitly invoked by a legacy caller/checkpoint.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from marl_decision.algos.shield.types import (
    ACT_ACCEL,
    ACT_DECEL,
    ACT_KEEP,
    ACT_LANE_LEFT,
    ACT_LANE_RIGHT,
    ACT_MILD_ACCEL,
    ACT_MILD_DECEL,
    ACT_STRONG_ACCEL,
    ActionSets,
    EgoShieldContext,
    block_actions,
)
from marl_decision.envs.visibility import (
    POLAR_ACTIONABLE_SECTORS_18,
    POLAR_ANGULAR_SECTORS_24,
    POLAR_BELIEF_DIM,
    POLAR_BELIEF_DIM_24,
    POLAR_RADIAL_RINGS,
    get_polar_region_masks,
)


class BeliefConformalGate:
    """Isolated Region-Mondrian occlusion belief gate with lazy polar-grid initialization."""

    ACTIONABLE_REGIONS: tuple[str, ...] = ("front_near", "front_mid", "right_hook_lateral")

    def __init__(
        self,
        *,
        use_belief: bool,
        belief_dim: int,
        num_actions: int,
        alpha: float,
        creep_speed_mps: float,
        default_tau0: float,
        default_tau1: float,
        calib_window_episodes: int,
        min_calib_episodes: int,
        static_calib: bool,
    ) -> None:
        self.use_belief = bool(use_belief)
        self.belief_dim = int(belief_dim)
        self.num_actions = int(num_actions)
        self.alpha = float(np.clip(float(alpha), 0.01, 0.50))
        self.creep_speed_mps = float(creep_speed_mps)
        self._default_tau0 = float(default_tau0)
        self._default_tau1 = float(default_tau1)
        self._calib_window_episodes = max(1, int(calib_window_episodes))
        self.min_calib_episodes = max(1, int(min_calib_episodes))
        self.static_calib = bool(static_calib)

        self._initialized: bool = False
        self.region_masks: dict[str, np.ndarray] = {}
        self.left_lateral_mask: np.ndarray | None = None
        self.right_lateral_mask: np.ndarray | None = None
        self._region_indices: dict[str, tuple[int, ...]] = {}
        self._left_lat_indices: tuple[int, ...] = ()
        self._right_lat_indices: tuple[int, ...] = ()
        self.tau0_by_region: dict[str, float] = {}
        self.tau1_by_region: dict[str, float] = {}
        self.recalib_count: int = 0
        self._calib_episodes: deque[tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=self._calib_window_episodes
        )

        if self.use_belief:
            self.ensure_initialized()

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def ensure_initialized(self) -> None:
        """Lazily build polar region masks and default conformal thresholds on first use."""
        if self._initialized:
            return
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
        self._region_indices = {
            r_name: tuple(int(idx) for idx in np.flatnonzero(r_mask))
            for r_name, r_mask in self.region_masks.items()
        }
        self._left_lat_indices = tuple(int(idx) for idx in np.flatnonzero(self.left_lateral_mask))
        self._right_lat_indices = tuple(int(idx) for idx in np.flatnonzero(self.right_lateral_mask))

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
        self.tau0_by_region = {}
        self.tau1_by_region = {}
        for r_name in self.region_masks:
            t1 = float(np.clip(self._default_tau1 * scale_t1.get(r_name, 1.0), 0.08, 0.60))
            t0 = float(np.clip(max(self._default_tau0 * scale_t0.get(r_name, 1.0), t1 + 0.06), 0.18, 0.90))
            self.tau1_by_region[r_name] = t1
            self.tau0_by_region[r_name] = t0
        self._initialized = True

    def apply_speed_gate(
        self,
        mask_row: np.ndarray,
        p_reg: float,
        tau0: float,
        tau1: float,
        ego_speed: float,
        *,
        creep_speed: float | None = None,
    ) -> None:
        """Apply two-tier Region-Mondrian conformal speed/lane gating for a high-risk belief sector."""
        c_spd = self.creep_speed_mps if creep_speed is None else float(creep_speed)
        if p_reg >= tau0:
            block_actions(
                mask_row,
                (ACT_STRONG_ACCEL, ACT_LANE_LEFT, ACT_LANE_RIGHT),
                self.num_actions,
            )
            if ego_speed >= (c_spd - 0.6):
                block_actions(
                    mask_row,
                    (ACT_ACCEL, ACT_MILD_ACCEL) if self.num_actions >= 9 else (ACT_ACCEL,),
                    self.num_actions,
                )
            if ego_speed > c_spd:
                block_actions(mask_row, (ACT_KEEP,), self.num_actions)
            if ego_speed > (c_spd + 3.0):
                block_actions(
                    mask_row,
                    (ACT_DECEL, ACT_MILD_DECEL) if self.num_actions >= 9 else (ACT_DECEL,),
                    self.num_actions,
                )
        elif p_reg >= tau1 and ego_speed > (c_spd + 1.5):
            block_actions(
                mask_row,
                (ACT_STRONG_ACCEL, ACT_LANE_LEFT, ACT_LANE_RIGHT),
                self.num_actions,
            )

    def evaluate_row(
        self,
        b_row: list[float],
        vis_mask_row: np.ndarray,
        bel_mask_row: np.ndarray,
        ctx: EgoShieldContext,
        acts: ActionSets,
        *,
        has_occluder_35m: bool,
    ) -> None:
        """Evaluate Layer 2 occlusion belief gating for a single agent step."""
        if not ((ctx.in_junc or ctx.dist_junc <= 22.0) and has_occluder_35m):
            return
        self.ensure_initialized()

        ego_speed = ctx.ego_speed
        dist_junc = ctx.dist_junc
        in_junc = ctx.in_junc

        vis_clear_in_box = bool(
            in_junc
            and ego_speed < 2.2
            and (0 <= ACT_ACCEL < self.num_actions)
            and bool(vis_mask_row[ACT_ACCEL])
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
            self.apply_speed_gate(
                bel_mask_row,
                p_reg,
                tau0_r,
                tau1_r,
                ego_speed,
                creep_speed=r_creep,
            )
            if (
                not in_junc
                and dist_junc <= 22.0
                and ego_speed > 7.5
                and p_reg >= min(tau1_r, 0.18)
            ):
                if ego_speed > 10.0 and dist_junc <= 15.0:
                    block_actions(bel_mask_row, acts.hard, self.num_actions)
                elif ego_speed > 8.5:
                    block_actions(bel_mask_row, acts.mod, self.num_actions)
                else:
                    block_actions(bel_mask_row, acts.accel, self.num_actions)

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
                block_actions(bel_mask_row, (ACT_LANE_LEFT,), self.num_actions)
            if p_right >= tau1_lat:
                block_actions(bel_mask_row, (ACT_LANE_RIGHT,), self.num_actions)
            if ctx.turn_l or ctx.turn_r:
                p_turn = max(p_left if ctx.turn_l else 0.0, p_right if ctx.turn_r else 0.0)
                self.apply_speed_gate(bel_mask_row, p_turn, tau0_lat, tau1_lat, ego_speed)

    def has_front_alert(self, b_row: list[float]) -> bool:
        """Check whether front belief exceeds warning threshold tau1 (used by hysteresis)."""
        self.ensure_initialized()
        for r_h in ("front_near", "front_mid"):
            r_idxs_h = self._region_indices.get(r_h)
            if r_idxs_h and max(b_row[idx] for idx in r_idxs_h) >= self.tau1_by_region.get(r_h, 0.14):
                return True
        return False

    def region_max_probs(self, belief_probs: np.ndarray) -> dict[str, float]:
        """Summarize max predicted belief probability per polar region for one step."""
        self.ensure_initialized()
        b = np.asarray(belief_probs, dtype=np.float32).reshape(-1)
        return {
            r_name: float(np.max(b[r_mask])) if np.any(r_mask) else 0.0
            for r_name, r_mask in self.region_masks.items()
        }

    def record_episode(
        self,
        belief_probs: np.ndarray,
        belief_targets: np.ndarray,
        *,
        shield_enabled: bool,
    ) -> None:
        if not shield_enabled or self.static_calib:
            return
        self.ensure_initialized()
        probs = np.asarray(belief_probs, dtype=np.float32)
        targs = np.asarray(belief_targets, dtype=np.float32)
        if probs.ndim != 2 or probs.shape[0] <= 0 or probs.shape != targs.shape:
            return
        self._calib_episodes.append((probs.copy(), targs.copy()))

    def recalibrate(
        self,
        *,
        shield_enabled: bool,
        rng: np.random.Generator | None = None,
    ) -> dict[str, float]:
        if (
            not shield_enabled
            or self.static_calib
            or len(self._calib_episodes) < self.min_calib_episodes
        ):
            return dict(self.tau0_by_region)
        self.ensure_initialized()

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

    def load_state(
        self,
        state: Mapping[str, Any],
        *,
        restore_calibration_history: bool = True,
    ) -> None:
        if not self.use_belief:
            return
        has_tau = bool(
            (isinstance(state.get("tau0_by_region"), Mapping) and state["tau0_by_region"])
            or (isinstance(state.get("tau1_by_region"), Mapping) and state["tau1_by_region"])
        )
        has_hist = bool(
            restore_calibration_history
            and isinstance(state.get("calibration_history"), Sequence)
            and len(state["calibration_history"]) > 0
        )
        if has_tau or has_hist:
            self.ensure_initialized()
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
