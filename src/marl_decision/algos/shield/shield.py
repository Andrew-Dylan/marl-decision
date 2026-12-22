"""Modular pre-sampling safety shield orchestrator.

Delegates to dedicated submodules:
- ``cyclist_risk.py``: Layer 1a visible cyclist kinematic/CPA/hook/junction sweeps
- ``vehicle_risk.py``: Layer 1b visible motor-vehicle guards & junction-entry speed cap
- ``belief_gate.py``: Layer 2 isolated legacy occlusion belief gate (lazy when ``use_belief=False``)
- ``hysteresis.py``: Longitudinal anti-chatter hold/release state machine
- ``recovery.py``: Layer 3 anti-mid-block-parking recovery guard
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.shield.m2 import M2Runtime
from marl_decision.algos.shield.belief_gate import BeliefConformalGate
from marl_decision.algos.shield.cyclist_risk import evaluate_visible_cyclist_risk
from marl_decision.algos.shield.hysteresis import (
    apply_longitudinal_hysteresis,
    enforce_longitudinal_tier,
    longitudinal_tier,
)
from marl_decision.algos.shield.recovery import (
    apply_midblock_stall_recovery,
    is_midblock_stall_candidate,
)
from marl_decision.algos.shield.types import (
    ACT_ACCEL,
    ACT_DECEL,
    ACT_KEEP,
    ACT_LANE_LEFT,
    ACT_LANE_RIGHT,
    ACT_MILD_ACCEL,
    ACT_MILD_DECEL,
    ACT_STRONG_ACCEL,
    ACT_YIELD_STOP,
    RiskFlags,
    block_actions,
    build_action_sets,
    parse_ego_context,
)
from marl_decision.algos.shield.vehicle_risk import evaluate_visible_vehicle_risk


class PreSamplingShield:
    """Discrete pre-sampling safety shield operating on ego-observable features (and optional belief)."""

    ACT_KEEP: int = ACT_KEEP
    ACT_ACCEL: int = ACT_ACCEL
    ACT_STRONG_ACCEL: int = ACT_STRONG_ACCEL
    ACT_DECEL: int = ACT_DECEL
    ACT_YIELD_STOP: int = ACT_YIELD_STOP
    ACT_LANE_LEFT: int = ACT_LANE_LEFT
    ACT_LANE_RIGHT: int = ACT_LANE_RIGHT
    ACT_MILD_ACCEL: int = ACT_MILD_ACCEL
    ACT_MILD_DECEL: int = ACT_MILD_DECEL

    ACTIONABLE_REGIONS: tuple[str, ...] = BeliefConformalGate.ACTIONABLE_REGIONS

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
        self.use_belief = bool(cfg.use_belief)
        self.belief_dim = int(cfg.belief_dim if belief_dim is None else belief_dim)
        self.num_actions = int(num_actions)
        self.configure_obs_layout(
            obs_dim=obs_dim,
            ego_dim=ego_dim,
            max_cyclists=max_cyclists,
            max_vehicles=max_vehicles,
        )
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
        self.m2 = M2Runtime()
        self._hyst_state: dict[str, tuple[int, int]] = {}
        self.last_obs: np.ndarray | None = None
        self.last_safety_mask: np.ndarray | None = None
        self.last_recovery_mask: np.ndarray | None = None
        self.last_recovery_blocked_mask: np.ndarray | None = None
        self.last_diag_safety_mask: np.ndarray | None = None
        self.last_diag_available: bool = False

        # Isolated legacy belief gate: skips polar-grid allocation when use_belief=False
        self._belief_gate = BeliefConformalGate(
            use_belief=self.use_belief,
            belief_dim=self.belief_dim,
            num_actions=self.num_actions,
            alpha=self.alpha,
            creep_speed_mps=self.creep_speed_mps,
            default_tau0=float(cfg.shield_default_tau0),
            default_tau1=float(cfg.shield_default_tau1),
            calib_window_episodes=int(cfg.shield_calib_window_episodes),
            min_calib_episodes=self.min_calib_episodes,
            static_calib=self.static_calib,
        )

    @property
    def belief_gate_initialized(self) -> bool:
        return self._belief_gate.is_initialized

    @property
    def region_masks(self) -> dict[str, np.ndarray]:
        return self._belief_gate.region_masks

    @property
    def tau0_by_region(self) -> dict[str, float]:
        return self._belief_gate.tau0_by_region

    @property
    def tau1_by_region(self) -> dict[str, float]:
        return self._belief_gate.tau1_by_region

    @property
    def recalib_count(self) -> int:
        return self._belief_gate.recalib_count

    @recalib_count.setter
    def recalib_count(self, value: int) -> None:
        self._belief_gate.recalib_count = int(value)

    @property
    def _calib_episodes(self):
        return self._belief_gate._calib_episodes

    def _block(self, mask_row: np.ndarray, action_indices: tuple[int, ...]) -> None:
        block_actions(mask_row, action_indices, self.num_actions)

    def configure_obs_layout(
        self,
        *,
        obs_dim: int,
        ego_dim: int,
        max_cyclists: int,
        max_vehicles: int,
    ) -> None:
        """Update observation dimensions decoded by the shield (decoupled Actor/Shield support)."""
        self.obs_dim = int(obs_dim)
        self.ego_dim = int(ego_dim)
        self.max_cyclists = int(max_cyclists)
        self.max_vehicles = int(max_vehicles)
        total_slots = max(1, self.max_cyclists + self.max_vehicles)
        rem = self.obs_dim - self.ego_dim
        self.slot_dim = rem // total_slots if rem > 0 and rem % total_slots == 0 else 9

    def reset_hysteresis(self, agent_ids: Sequence[str] | None = None) -> None:
        """Clear per-agent longitudinal mask hysteresis state at episode boundaries."""
        if agent_ids is None:
            self._hyst_state.clear()
            self.m2.reset_state()
        else:
            for aid in agent_ids:
                self._hyst_state.pop(str(aid), None)
            self.m2.reset_state(agent_ids)

    def _longitudinal_tier(self, mask_row: np.ndarray) -> int:
        return longitudinal_tier(mask_row, self.num_actions)

    def _enforce_tier(self, mask_row: np.ndarray, tier: int) -> None:
        enforce_longitudinal_tier(mask_row, tier, self.num_actions)

    def evaluate_masks(
        self,
        obs: np.ndarray,
        env_mask: np.ndarray,
        *,
        candidates=None,
        cyclist_evidence=None,
        snapshot_times=None,
        belief_probs: np.ndarray | None = None,
        active_mask: np.ndarray | None = None,
        agent_ids: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.m2.mode is not None:
            return self.m2.resolve(
                self, obs, env_mask, candidates,
                cyclist_evidence=cyclist_evidence,
                snapshot_times=snapshot_times,
                belief_probs=belief_probs,
                active_mask=active_mask, agent_ids=agent_ids,
            )
        return self._legacy_masks(
            obs, env_mask,
            cyclist_evidence=cyclist_evidence,
            snapshot_times=snapshot_times,
            belief_probs=belief_probs,
            active_mask=active_mask, agent_ids=agent_ids,
        )

    def _legacy_masks(
        self,
        obs: np.ndarray,
        env_mask: np.ndarray,
        *,
        cyclist_evidence=None,
        snapshot_times=None,
        belief_probs: np.ndarray | None = None,
        active_mask: np.ndarray | None = None,
        agent_ids: Sequence[str] | None = None,
        _audit_out: list[dict[str, Any] | None] | None = None,
        _require_evidence_audit: bool = False,
        _m2_candidates: Sequence[Any] | None = None,
        _brake_history: dict[str, dict[str, Any]] | None = None,
        _coord_enabled: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(shield_mask, visible_shield_mask, belief_shield_mask)`` boolean arrays."""
        env_b = np.asarray(env_mask, dtype=bool)
        if not self.enabled:
            ones = np.ones_like(env_b, dtype=bool)
            self.last_safety_mask = ones.copy()
            self.last_recovery_mask = ones.copy()
            self.last_recovery_blocked_mask = np.zeros_like(env_b, dtype=bool)
            self.last_diag_safety_mask = None
            self.last_diag_available = False
            return ones, ones.copy(), ones.copy()

        obs_arr = np.asarray(obs, dtype=np.float32)
        if obs_arr.ndim not in (1, 2) or obs_arr.shape[-1] != self.obs_dim:
            raise ValueError(f"Expected shield_obs width {self.obs_dim}, got {obs_arr.shape}")
        self.last_obs = obs_arr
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
        row_events_by_idx: list[list[dict[str, Any]] | None] = (
            [None] * bsz if _audit_out is not None else []
        )
        row_ev_audit_by_idx: list[list[dict[str, Any]] | None] = (
            [None] * bsz if _audit_out is not None else []
        )
        row_coord_audit_by_idx: list[list[dict[str, Any]] | None] = (
            [None] * bsz if _audit_out is not None else []
        )
        ev_rows: list[Any] | None = None
        ev_batch_error: str | None = None
        if cyclist_evidence is not None:
            if is_1d and isinstance(cyclist_evidence, (list, tuple)):
                first_non_none = next((x for x in cyclist_evidence if x is not None), None)
                if isinstance(first_non_none, (list, tuple)):
                    if len(cyclist_evidence) == 1:
                        ev_rows = list(cyclist_evidence)
                    else:
                        ev_batch_error = "batch_length_mismatch"
                        ev_rows = [None] * bsz
                elif len(cyclist_evidence) == 1 and first_non_none is None:
                    ev_rows = [None]
                else:
                    ev_rows = [cyclist_evidence]
            elif isinstance(cyclist_evidence, (list, tuple)) and len(cyclist_evidence) == bsz:
                ev_rows = list(cyclist_evidence)
            else:
                ev_batch_error = "batch_length_mismatch"
                ev_rows = [None] * bsz

        snap_time_rows: list[float | None] | None = None
        snap_time_batch_error: str | None = None
        if snapshot_times is not None:
            if is_1d and isinstance(snapshot_times, (int, float, np.floating)):
                snap_time_rows = [float(snapshot_times)]
            elif (
                isinstance(snapshot_times, (list, tuple))
                or (isinstance(snapshot_times, np.ndarray) and snapshot_times.ndim == 1)
            ) and len(snapshot_times) == bsz:
                snap_time_rows = [
                    None if t is None else float(t) for t in snapshot_times
                ]
            else:
                snap_time_batch_error = "snapshot_time_batch_mismatch"
                snap_time_rows = [None] * bsz

        cyc_start = self.ego_dim
        veh_start = self.ego_dim + self.max_cyclists * self.slot_dim
        acts = build_action_sets(self.num_actions)
        obs_rows = obs_2d.tolist()
        bel_rows = bel_2d.tolist() if bel_2d is not None else None

        for i in range(bsz):
            if act_2d is not None and not bool(act_2d[i]):
                continue
            row = obs_rows[i]
            ctx = parse_ego_context(
                row,
                ego_dim=self.ego_dim,
                max_speed=self.max_speed,
                perception_range=self.perception_range,
                ttc_threshold=self.ttc_threshold,
                hard_ttc_threshold=self.hard_ttc_threshold,
                ttc_horizon=self.ttc_horizon,
            )
            if ctx is None:
                continue

            flags = RiskFlags()
            audit_events: list[dict[str, Any]] | None = [] if _audit_out is not None else None
            ev_row_i = ev_rows[i] if ev_rows is not None else None
            exp_snap_t_i = snap_time_rows[i] if snap_time_rows is not None else None
            ev_audit_i: list[dict[str, Any]] | None = (
                []
                if (
                    _audit_out is not None
                    and (
                        _require_evidence_audit
                        or ev_row_i is not None
                        or ev_batch_error is not None
                        or snap_time_batch_error is not None
                    )
                )
                else None
            )
            coord_audit_i: list[dict[str, Any]] | None = [] if _audit_out is not None else None
            cand_row_i = (
                _m2_candidates[i]
                if (_m2_candidates is not None and i < len(_m2_candidates))
                else None
            )
            aid_i = (
                str(agent_ids[i])
                if (agent_ids is not None and i < len(agent_ids))
                else None
            )
            agent_brake_hist_i = (
                _brake_history.setdefault(aid_i, {})
                if (_brake_history is not None and aid_i is not None)
                else None
            )

            # Layer 1a: Visible cyclists
            evaluate_visible_cyclist_risk(
                row,
                vis_mask[i],
                ctx,
                acts,
                flags,
                cyc_start=cyc_start,
                max_cyclists=self.max_cyclists,
                slot_dim=self.slot_dim,
                obs_dim=self.obs_dim,
                perception_range=self.perception_range,
                num_actions=self.num_actions,
                early_smooth_yield=self.early_smooth_yield,
                audit_events=audit_events,
                cyclist_evidence=ev_row_i,
                evidence_audit_out=ev_audit_i,
                expected_snapshot_time=exp_snap_t_i,
                require_evidence_audit=_require_evidence_audit,
                require_snapshot_time=_require_evidence_audit,
                evidence_batch_error=ev_batch_error,
                snapshot_time_batch_error=snap_time_batch_error,
                env_mask_row=env_2d[i],
                m2_candidates=cand_row_i,
                brake_history=agent_brake_hist_i,
                coord_enabled=_coord_enabled,
                coord_audit_out=coord_audit_i,
            )

            # Layer 1b: Visible motorized vehicles + junction-entry speed cap
            evaluate_visible_vehicle_risk(
                row,
                vis_mask[i],
                ctx,
                acts,
                flags,
                veh_start=veh_start,
                max_vehicles=self.max_vehicles,
                slot_dim=self.slot_dim,
                obs_dim=self.obs_dim,
                perception_range=self.perception_range,
                num_actions=self.num_actions,
                min_headway_m=self.min_headway_m,
                motor_vehicle_gating=self.motor_vehicle_gating,
                early_smooth_yield=self.early_smooth_yield,
                audit_events=audit_events,
            )

            # Layer 2 (isolated legacy): Occlusion belief gate (skipped when belief_probs is None)
            if bel_rows is not None:
                self._belief_gate.evaluate_row(
                    bel_rows[i],
                    vis_mask[i],
                    bel_mask[i],
                    ctx,
                    acts,
                    has_occluder_35m=flags.has_occluder_35m,
                )
                if audit_events is not None:
                    bel_blk = tuple(
                        int(a) for a in range(self.num_actions)
                        if a != self.ACT_YIELD_STOP and not bool(bel_mask[i, a])
                    )
                    if bel_blk:
                        audit_events.append({
                            "rule": "belief_gate",
                            "actions": bel_blk,
                            "newly_blocked": bel_blk,
                            "obj_type": "belief",
                            "slot": "belief_gate",
                            "slot_idx": -1,
                            "ttc_s": None,
                            "dist_m": ctx.dist_junc,
                        })

            # Invariant: emergency yield_stop always permitted in vis_mask / bel_mask
            if 0 <= self.ACT_YIELD_STOP < self.num_actions:
                vis_mask[i, self.ACT_YIELD_STOP] = True
                bel_mask[i, self.ACT_YIELD_STOP] = True

            if is_midblock_stall_candidate(ctx, flags):
                midblock_stall_flags[i] = True
            if _audit_out is not None:
                row_events_by_idx[i] = audit_events
                row_ev_audit_by_idx[i] = ev_audit_i
                row_coord_audit_by_idx[i] = coord_audit_i

        comb_mask = vis_mask & bel_mask
        hyst_records: list[dict[str, Any] | None] | None = (
            [None] * bsz if _audit_out is not None else None
        )

        # Longitudinal hysteresis anti-chatter
        apply_longitudinal_hysteresis(
            comb_mask,
            obs_2d,
            hyst_state=self._hyst_state,
            hysteresis_steps=self.hysteresis_steps,
            num_actions=self.num_actions,
            max_speed=self.max_speed,
            agent_ids=agent_ids,
            act_2d=act_2d,
            bel_rows=bel_rows,
            has_front_belief_alert=(
                self._belief_gate.has_front_alert if bel_rows is not None else None
            ),
            audit_hyst=hyst_records,
        )

        # Layer 3: Anti-mid-block-parking recovery guard (kept separate from safety_mask)
        safety_mask = comb_mask
        recovery_blocked_mask = apply_midblock_stall_recovery(
            safety_mask,
            env_2d,
            midblock_stall_flags,
            self.num_actions,
        )
        recovery_mask = ~recovery_blocked_mask
        comb_mask = safety_mask & recovery_mask

        if _audit_out is not None and hyst_records is not None:
            _audit_out.clear()
            for i in range(bsz):
                ev = row_events_by_idx[i]
                h_rec = hyst_records[i]
                if ev is None and h_rec is None:
                    _audit_out.append(None)
                    continue
                events_i = list(ev) if ev is not None else []
                if h_rec is not None and h_rec["actions_blocked"]:
                    events_i.append({
                        "rule": f"hysteresis.{h_rec['held_reason'] or 'hold'}",
                        "actions": h_rec["actions_blocked"],
                        "newly_blocked": h_rec["actions_blocked"],
                        "obj_type": "hysteresis",
                        "slot": "hysteresis_state",
                        "slot_idx": -1,
                        "ttc_s": None,
                        "dist_m": None,
                        "pre_tier": h_rec["pre_tier"],
                        "post_tier": h_rec["post_tier"],
                        "prev_tier": h_rec["prev_tier"],
                        "hold_rem_before": h_rec["hold_rem_before"],
                        "hold_rem_after": h_rec["hold_rem_after"],
                    })
                rec_blk_i = tuple(
                    int(a) for a in range(self.num_actions) if bool(recovery_blocked_mask[i, a])
                )
                if rec_blk_i:
                    events_i.append({
                        "rule": "recovery.midblock_stall",
                        "actions": rec_blk_i,
                        "newly_blocked": rec_blk_i,
                        "obj_type": "recovery",
                        "slot": "midblock_stall_recovery",
                        "slot_idx": -1,
                        "ttc_s": None,
                        "dist_m": None,
                    })
                _audit_out.append({
                    "events": events_i,
                    "hyst": h_rec,
                    "recovery_blocked_actions": rec_blk_i,
                    "cyclist_evidence": row_ev_audit_by_idx[i],
                    "cyclist_coordination": row_coord_audit_by_idx[i],
                })

        if is_1d:
            self.last_safety_mask = safety_mask[0]
            self.last_recovery_mask = recovery_mask[0]
            self.last_recovery_blocked_mask = recovery_blocked_mask[0]
            self.last_diag_safety_mask = safety_mask[0].copy()
            self.last_diag_available = True
            return comb_mask[0], vis_mask[0], bel_mask[0]
        self.last_safety_mask = safety_mask
        self.last_recovery_mask = recovery_mask
        self.last_recovery_blocked_mask = recovery_blocked_mask
        self.last_diag_safety_mask = safety_mask.copy()
        self.last_diag_available = True
        return comb_mask, vis_mask, bel_mask

    def evaluate_masks_detailed(
        self,
        obs: np.ndarray,
        env_mask: np.ndarray,
        *,
        candidates=None,
        cyclist_evidence=None,
        snapshot_times=None,
        belief_probs: np.ndarray | None = None,
        active_mask: np.ndarray | None = None,
        agent_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Return combined, layer-specific safety, and Layer 3 recovery masks."""
        comb_mask, vis_mask, bel_mask = self.evaluate_masks(
            obs,
            env_mask,
            belief_probs=belief_probs,
            active_mask=active_mask,
            agent_ids=agent_ids,
            candidates=candidates,
            cyclist_evidence=cyclist_evidence,
            snapshot_times=snapshot_times,
        )
        assert self.last_safety_mask is not None
        assert self.last_recovery_mask is not None
        assert self.last_recovery_blocked_mask is not None
        return {
            "shield_mask": comb_mask,
            "visible_shield_mask": vis_mask,
            "belief_shield_mask": bel_mask,
            "safety_mask": self.last_safety_mask,
            "recovery_mask": self.last_recovery_mask,
            "recovery_blocked_mask": self.last_recovery_blocked_mask,
            "diag_safety_mask": self.last_diag_safety_mask,
            "safety_diag_available": bool(self.last_diag_available),
        }

    def get_shield_mask(
        self,
        obs: np.ndarray,
        env_mask: np.ndarray,
        *,
        candidates=None,
        cyclist_evidence=None,
        snapshot_times=None,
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
            candidates=candidates,
            cyclist_evidence=cyclist_evidence,
            snapshot_times=snapshot_times,
        )
        return comb_mask

    def region_max_probs(self, belief_probs: np.ndarray) -> dict[str, float]:
        return self._belief_gate.region_max_probs(belief_probs)

    def record_episode(
        self,
        belief_probs: np.ndarray,
        belief_targets: np.ndarray,
    ) -> None:
        self._belief_gate.record_episode(
            belief_probs,
            belief_targets,
            shield_enabled=self.enabled,
        )

    def recalibrate(
        self,
        rng: np.random.Generator | None = None,
    ) -> dict[str, float]:
        return self._belief_gate.recalibrate(shield_enabled=self.enabled, rng=rng)

    def state_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "belief_dim": self.belief_dim,
            "tau0_by_region": dict(self._belief_gate.tau0_by_region),
            "tau1_by_region": dict(self._belief_gate.tau1_by_region),
            "recalib_count": int(self._belief_gate.recalib_count),
            "static_calib": bool(self.static_calib),
            "calibration_history": [
                (
                    np.asarray(probs, dtype=np.float32).copy(),
                    np.asarray(targs, dtype=np.float32).copy(),
                )
                for probs, targs in self._belief_gate._calib_episodes
            ],
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        restore_calibration_history: bool = True,
    ) -> None:
        self._belief_gate.load_state(
            state,
            restore_calibration_history=restore_calibration_history,
        )
