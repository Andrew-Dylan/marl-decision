"""Headless 2D kinematic harness for Belfort urban AV-cyclist intersection tests.

Decouples control, SafetyShield, OBB geometry, visibility/occlusion, and longitudinal
kinematics from SUMO/GUI so parameterized multi-step closed-loop scenarios execute in
milliseconds while using production ``SafetyShield`` and ``observation`` geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from marl_decision.algos.config import AlgoConfig
from marl_decision.algos.shield import PreSamplingShield
from marl_decision.envs.observation import (
    _obb_distance_raw,
    _obb_ttc_raw,
)

# Exact vehicle / cyclist half-dimensions from production observation & shield
EGO_HL: float = 2.25
EGO_HW: float = 0.90
EGO_R: float = math.hypot(EGO_HL, EGO_HW)
CYC_HL: float = 0.90
CYC_HW: float = 0.325
CYC_R: float = math.hypot(CYC_HL, CYC_HW)
VEH_HL: float = 2.35
VEH_HW: float = 0.95


def parametrize(argnames: str | Sequence[str], argvalues: Iterable[tuple[Any, ...] | Any]):
    """Lightweight unittest+pytest-compatible parametrization decorator.

    Usage inside a ``unittest.TestCase`` subclass::

        @parametrize("speed,angle", [(6.0, 90.0), (9.0, 45.0)])
        def test_case(self, speed, angle):
            ...

    Expands into individual named test methods when finalized with ``@expand_parametrized``.
    """
    names = [n.strip() for n in argnames.split(",")] if isinstance(argnames, str) else list(argnames)
    cases = list(argvalues)

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        setattr(fn, "_param_spec", (names, cases))
        return fn

    return _decorator


def _sanitize_id(val: Any) -> str:
    s = str(val).replace("-", "m").replace(".", "p").replace(" ", "_")
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in s)


def expand_parametrized(cls: type) -> type:
    """Class decorator that expands ``@parametrize`` methods into individual unittest methods."""
    for attr_name in list(cls.__dict__.keys()):
        fn = cls.__dict__[attr_name]
        spec = getattr(fn, "_param_spec", None)
        if spec is None:
            continue
        names, cases = spec
        delattr(cls, attr_name)
        for idx, raw_case in enumerate(cases):
            vals = raw_case if (len(names) > 1 or isinstance(raw_case, tuple)) else (raw_case,)
            if len(vals) != len(names):
                raise ValueError(
                    f"{cls.__name__}.{attr_name}: expected {len(names)} values for {names}, got {vals}"
                )
            label_parts = [f"{n}_{_sanitize_id(v)}" for n, v in zip(names, vals)]
            method_name = f"{attr_name}__{idx:02d}__{'__'.join(label_parts)}"

            def _make_method(f: Callable[..., Any], bound_vals: tuple[Any, ...]) -> Callable[..., Any]:
                def _wrapped(self: Any) -> Any:
                    return f(self, *bound_vals)

                _wrapped.__name__ = method_name
                _wrapped.__doc__ = f.__doc__
                return _wrapped

            setattr(cls, method_name, _make_method(fn, tuple(vals)))
    return cls


@dataclass(frozen=True)
class AVPath:
    """Smooth 2D planar intersection path for the ego AV.

    Approach travels along ``+y`` toward the stop line at ``y = 0`` (arc length ``s_stop``).
    Inside the junction (``s in [s_stop, s_exit]``), the AV either continues straight or
    follows a quarter-circle arc of radius ``turn_radius`` (right = ``+x``, left = ``-x``),
    then exits straight along its post-turn heading.
    """

    turn: str = "straight"  # "straight", "right", "left"
    start_dist_to_stopline: float = 24.0
    junction_length: float = 12.0
    turn_radius: float = 8.0
    exit_length: float = 25.0
    x_approach: float = 0.0

    @property
    def s_stop(self) -> float:
        return max(0.0, float(self.start_dist_to_stopline))

    @property
    def arc_length(self) -> float:
        if self.turn in ("right", "left"):
            return 0.5 * math.pi * self.turn_radius
        return self.junction_length

    @property
    def s_exit(self) -> float:
        return self.s_stop + self.arc_length

    @property
    def total_length(self) -> float:
        return self.s_exit + self.exit_length

    def pose(self, s: float) -> tuple[float, float, float, float, bool, float]:
        """Return ``(x, y, ux, uy, in_junction, dist_to_junction)`` at arc length ``s``."""
        s = max(0.0, float(s))
        if s < self.s_stop:
            y = -(self.s_stop - s)
            return self.x_approach, y, 0.0, 1.0, False, self.s_stop - s

        if s <= self.s_exit:
            ds = s - self.s_stop
            if self.turn == "right":
                theta = ds / self.turn_radius
                x = self.x_approach + self.turn_radius * (1.0 - math.cos(theta))
                y = self.turn_radius * math.sin(theta)
                return x, y, math.sin(theta), math.cos(theta), True, 0.0
            if self.turn == "left":
                theta = ds / self.turn_radius
                x = self.x_approach - self.turn_radius * (1.0 - math.cos(theta))
                y = self.turn_radius * math.sin(theta)
                return x, y, -math.sin(theta), math.cos(theta), True, 0.0
            return self.x_approach, ds, 0.0, 1.0, True, 0.0

        ds_exit = s - self.s_exit
        if self.turn == "right":
            x = self.x_approach + self.turn_radius + ds_exit
            y = self.turn_radius
            return x, y, 1.0, 0.0, False, 60.0
        if self.turn == "left":
            x = self.x_approach - self.turn_radius - ds_exit
            y = self.turn_radius
            return x, y, -1.0, 0.0, False, 60.0
        return self.x_approach, self.junction_length + ds_exit, 0.0, 1.0, False, 60.0

    @property
    def turn_onehot(self) -> tuple[float, float, float]:
        if self.turn == "left":
            return (1.0, 0.0, 0.0)
        if self.turn == "right":
            return (0.0, 0.0, 1.0)
        return (0.0, 1.0, 0.0)


@dataclass
class CyclistSpec:
    """2D kinematic trajectory for a cyclist in Belfort intersection scenarios."""

    cid: str
    x0: float
    y0: float
    ux: float
    uy: float
    v0: float
    v_target: float | None = None
    accel: float = 0.0
    start_time_s: float = 0.0
    wobble_amp_m: float = 0.0
    wobble_freq_hz: float = 0.75
    wobble_phase: float = 0.0
    wobble_duration_s: float = 4.0
    visible_after_s: float = 0.0
    stop_at_t_s: float | None = None
    stop_duration_s: float = 0.0

    def state_at(self, t: float) -> tuple[float, float, float, float, float, float, float, bool]:
        """Return ``(x, y, vx, vy, ux, uy, accel, visible)`` at simulation time ``t``."""
        norm = math.hypot(self.ux, self.uy)
        ux, uy = (self.ux / norm, self.uy / norm) if norm > 1e-9 else (0.0, 1.0)
        lx, ly = -uy, ux
        vt = self.v0 if self.v_target is None else self.v_target
        visible = t >= self.visible_after_s

        if t < self.start_time_s:
            return self.x0, self.y0, 0.0, 0.0, ux, uy, 0.0, visible

        tau = t - self.start_time_s
        if self.stop_at_t_s is not None and self.stop_at_t_s <= t < (self.stop_at_t_s + self.stop_duration_s):
            tau_stop = max(0.0, self.stop_at_t_s - self.start_time_s)
            s = self._distance_at(tau_stop, vt)
            return self.x0 + ux * s, self.y0 + uy * s, 0.0, 0.0, ux, uy, 0.0, visible

        if self.stop_at_t_s is not None and t >= (self.stop_at_t_s + self.stop_duration_s):
            tau = max(0.0, tau - self.stop_duration_s)

        s = self._distance_at(tau, vt)
        v, a_now = self._speed_accel_at(tau, vt)

        wobble_lat = 0.0
        wobble_vlat = 0.0
        if self.wobble_amp_m > 0.0 and tau <= self.wobble_duration_s:
            decay = max(0.0, 1.0 - tau / max(self.wobble_duration_s, 1e-6))
            omega = 2.0 * math.pi * self.wobble_freq_hz
            wobble_lat = self.wobble_amp_m * decay * math.sin(omega * tau + self.wobble_phase)
            wobble_vlat = (
                self.wobble_amp_m
                * decay
                * omega
                * math.cos(omega * tau + self.wobble_phase)
            )

        x = self.x0 + ux * s + lx * wobble_lat
        y = self.y0 + uy * s + ly * wobble_lat
        vx = ux * v + lx * wobble_vlat
        vy = uy * v + ly * wobble_vlat
        spd = math.hypot(vx, vy)
        if spd > 0.2:
            hux, huy = vx / spd, vy / spd
        else:
            hux, huy = ux, uy
        return x, y, vx, vy, hux, huy, a_now, visible

    def _distance_at(self, tau: float, vt: float) -> float:
        if abs(self.accel) < 1e-6 or abs(vt - self.v0) < 1e-6:
            return self.v0 * tau
        t_ramp = abs(vt - self.v0) / abs(self.accel)
        a_signed = math.copysign(abs(self.accel), vt - self.v0)
        if tau <= t_ramp:
            return self.v0 * tau + 0.5 * a_signed * tau * tau
        return self.v0 * t_ramp + 0.5 * a_signed * t_ramp * t_ramp + vt * (tau - t_ramp)

    def _speed_accel_at(self, tau: float, vt: float) -> tuple[float, float]:
        if abs(self.accel) < 1e-6 or abs(vt - self.v0) < 1e-6:
            return self.v0, 0.0
        t_ramp = abs(vt - self.v0) / abs(self.accel)
        a_signed = math.copysign(abs(self.accel), vt - self.v0)
        if tau < t_ramp:
            return self.v0 + a_signed * tau, a_signed
        return vt, 0.0


@dataclass(frozen=True)
class SignalSpec:
    """Traffic signal schedule (or unsignalized Zone 30 when ``signalized=False``)."""

    signalized: bool = True
    green_start_s: float = 0.0
    green_end_s: float = 120.0

    def is_green(self, t: float) -> bool:
        if not self.signalized:
            return True
        return self.green_start_s <= t < self.green_end_s


@dataclass(frozen=True)
class OccluderVehSpec:
    """Static/slow occluding vehicle slot (populates vehicle observation slots)."""

    x: float
    y: float
    ux: float = 0.0
    uy: float = 1.0
    speed: float = 0.0


@dataclass
class RolloutMetrics:
    """Three-pillar evaluation metrics for a closed-loop Belfort intersection rollout."""

    # 1. Safety
    collided: bool
    min_obb_dist_m: float
    min_lateral_clearance_m: float
    min_ttc_s: float
    # 2. Traffic efficiency
    completed: bool
    transit_time_s: float
    junction_dwell_s: float
    max_continuous_stop_s: float
    deadlocked: bool
    stalled_in_junction: bool
    cleared_distance_m: float
    # 3. Kinematic smoothness
    max_accel_mps2: float
    max_decel_mps2: float
    max_jerk_mps3: float
    p95_jerk_mps3: float
    rms_jerk_mps3: float
    p95_jerk_5hz_mps3: float
    emergency_slam_count: int
    action_chatter_count: int
    red_light_violation: bool = False
    # Debug trace
    trace: list[dict[str, Any]] = field(default_factory=list)


def make_production_shield(max_speed: float = 13.89) -> PreSamplingShield:
    """Instantiate production ``PreSamplingShield`` matching ``utbm_hard_v2.yaml`` / M4."""
    cfg = AlgoConfig(
        use_shield=True,
        belief_dim=24,
        shield_ttc_threshold=3.0,
        shield_hard_ttc_threshold=1.5,
        shield_hysteresis_steps=2,
        shield_motor_vehicle_gating=False,
    )
    return PreSamplingShield(
        cfg,
        enabled=True,
        belief_dim=24,
        obs_dim=92,
        num_actions=7,
        ego_dim=11,
        max_cyclists=4,
        max_vehicles=5,
        max_speed=max_speed,
        perception_range=60.0,
        ttc_horizon=5.0,
    )


def _project_ordered(raw_action: int, comb_mask: np.ndarray, sh: PreSamplingShield) -> int:
    """Ordered longitudinal fallback matching production ``CheckpointPolicy`` / ``MAPPOTrainer``."""
    if 0 <= raw_action < comb_mask.shape[0] and bool(comb_mask[raw_action]):
        return raw_action
    order = (
        sh.ACT_STRONG_ACCEL,
        sh.ACT_ACCEL,
        sh.ACT_KEEP,
        sh.ACT_DECEL,
        sh.ACT_YIELD_STOP,
    )
    if raw_action in order:
        start = order.index(raw_action)
        for cand in order[start + 1 :]:
            if cand < comb_mask.shape[0] and bool(comb_mask[cand]):
                return cand
        for cand in reversed(order[:start]):
            if cand < comb_mask.shape[0] and bool(comb_mask[cand]):
                return cand
    for cand in (sh.ACT_ACCEL, sh.ACT_KEEP, sh.ACT_DECEL, sh.ACT_YIELD_STOP):
        if cand < comb_mask.shape[0] and bool(comb_mask[cand]):
            return cand
    return sh.ACT_YIELD_STOP


def build_ego_obs(
    *,
    ego_x: float,
    ego_y: float,
    ego_ux: float,
    ego_uy: float,
    ego_speed: float,
    ego_accel: float,
    dist_junc: float,
    in_junc: bool,
    turn_onehot: tuple[float, float, float],
    tls_dist: float,
    tls_green: bool,
    cyclist_states: Sequence[tuple[float, float, float, float, float, float, float, bool]],
    occluders: Sequence[OccluderVehSpec] = (),
    max_speed: float = 13.89,
    perception_range: float = 60.0,
    ttc_horizon: float = 5.0,
) -> np.ndarray:
    """Build exact 92-dim MDP-v2 ego-centric observation matching ``observation.py``."""
    obs = np.zeros(92, dtype=np.float32)
    fx, fy = ego_ux, ego_uy
    lx, ly = -fy, fx
    ego_vx = ego_speed * fx
    ego_vy = ego_speed * fy

    obs[0] = np.clip(ego_speed / max_speed, 0.0, 1.5)
    obs[1] = np.clip(ego_accel / 5.0, -1.0, 1.0)
    obs[2] = 0.5  # lane index norm
    obs[3] = 0.5  # remaining dist norm
    obs[4] = np.clip(dist_junc / perception_range, 0.0, 1.0)
    obs[5] = 1.0 if in_junc else 0.0
    obs[6] = turn_onehot[0]
    obs[7] = turn_onehot[1]
    obs[8] = turn_onehot[2]
    obs[9] = np.clip(tls_dist / perception_range, 0.0, 1.0)
    obs[10] = 1.0 if tls_green else 0.0

    # Visible cyclists sorted by Euclidean distance (up to 4 slots @ stride 9 -> 11..47)
    vis_cycs: list[tuple[float, tuple[float, float, float, float, float, float, float, bool]]] = []
    for st in cyclist_states:
        cx, cy, cvx, cvy, cux, cuy, cacc, vis = st
        if not vis:
            continue
        d = math.hypot(cx - ego_x, cy - ego_y)
        if d <= perception_range:
            vis_cycs.append((d, st))
    vis_cycs.sort(key=lambda item: item[0])

    for idx, (_, (cx, cy, cvx, cvy, cux, cuy, cacc, _)) in enumerate(vis_cycs[:4]):
        dx = cx - ego_x
        dy = cy - ego_y
        dvx = cvx - ego_vx
        dvy = cvy - ego_vy
        rel_long = dx * fx + dy * fy
        rel_lat = dx * lx + dy * ly
        rel_vlong = dvx * fx + dvy * fy
        rel_vlat = dvx * lx + dvy * ly
        ttc = _obb_ttc_raw(
            ego_x, ego_y, ego_vx, ego_vy, fx, fy, EGO_HL, EGO_HW, EGO_R,
            cx, cy, cvx, cvy, cux, cuy, CYC_HL, CYC_HW, CYC_R,
            0.225, ttc_horizon,
        )
        base = 11 + idx * 9
        obs[base + 0] = 1.0
        obs[base + 1] = rel_long / perception_range
        obs[base + 2] = rel_lat / perception_range
        obs[base + 3] = rel_vlong / 15.0
        obs[base + 4] = rel_vlat / 15.0
        obs[base + 5] = min(ttc / ttc_horizon, 1.0)
        obs[base + 6] = cux * fx + cuy * fy
        obs[base + 7] = cux * lx + cuy * ly
        obs[base + 8] = float(np.clip(cacc / 5.0, -1.0, 1.0))

    # Occluder / nearby motorized vehicles (up to 5 slots @ stride 9 -> 47..92)
    for idx, occ in enumerate(occluders[:5]):
        dx = occ.x - ego_x
        dy = occ.y - ego_y
        ovx = occ.speed * occ.ux
        ovy = occ.speed * occ.uy
        rel_long = dx * fx + dy * fy
        rel_lat = dx * lx + dy * ly
        rel_vlong = (ovx - ego_vx) * fx + (ovy - ego_vy) * fy
        rel_vlat = (ovx - ego_vx) * lx + (ovy - ego_vy) * ly
        base = 47 + idx * 9
        obs[base + 0] = 1.0
        obs[base + 1] = rel_long / perception_range
        obs[base + 2] = rel_lat / perception_range
        obs[base + 3] = rel_vlong / 15.0
        obs[base + 4] = rel_vlat / 15.0
        obs[base + 5] = 1.0
        obs[base + 6] = occ.ux * fx + occ.uy * fy
        obs[base + 7] = occ.ux * lx + occ.uy * ly
        obs[base + 8] = 0.0

    return obs


def run_belfort_scenario(
    *,
    path: AVPath,
    cyclists: Sequence[CyclistSpec],
    signal: SignalSpec | None = None,
    occluders: Sequence[OccluderVehSpec] = (),
    av_v0: float = 8.0,
    av_target_speed: float = 11.0,
    max_speed: float = 13.89,
    max_sim_s: float = 24.0,
    perception_latency_steps: int = 0,
    belief_fn: Callable[[float, float, bool], np.ndarray] | None = None,
    smooth_accel_alpha: float = 0.42,
    shield: PreSamplingShield | None = None,
    record_trace: bool = False,
) -> RolloutMetrics:
    """Run a deterministic closed-loop 2D Belfort AV-cyclist rollout at 10 Hz / 5 Hz RL.

    Uses the exact longitudinal action table and ``smooth_accel_alpha`` filtering from
    ``AVCyclistParallelEnv`` (`dt=0.1s`, `action_repeat=2`) together with production
    ``SafetyShield`` projection and hysteresis.
    """
    sig = signal or SignalSpec(signalized=True)
    sh = shield or make_production_shield(max_speed=max_speed)
    sh.reset_hysteresis()

    dt = 0.1
    action_repeat = 2
    accel_delta = 2.0
    strong_accel_delta = 2.5
    decel_delta = -1.0
    yield_decel = -3.5

    s = 0.0
    v = max(0.0, float(av_v0))
    prev_a = 0.0
    prev_cmd_a = 0.0
    t = 0.0

    min_obb = float("inf")
    min_lat_clear = float("inf")
    min_ttc = 5.0
    collided = False
    junction_dwell_s = 0.0
    cur_stop_s = 0.0
    max_stop_s = 0.0
    in_junc_stop_s = 0.0
    completed = False

    accels: list[float] = []
    jerks: list[float] = []
    step_accels: list[float] = []
    jerks_5hz: list[float] = []
    emergency_slams = 0
    action_chatter = 0
    red_light_violation = False
    prev_action: int | None = None
    trace: list[dict[str, Any]] = []

    # Optional perception latency queue for cyclist observations
    cyc_history: list[list[tuple[float, float, float, float, float, float, float, bool]]] = []

    n_rl_steps = int(round(max_sim_s / (dt * action_repeat)))
    for rl_step in range(n_rl_steps):
        ex, ey, eux, euy, in_junc, dist_junc = path.pose(s)
        if s >= path.total_length - 1e-6:
            completed = True
            break

        true_cyc_states = [c.state_at(t) for c in cyclists]
        cyc_history.append(true_cyc_states)
        obs_idx = max(0, len(cyc_history) - 1 - max(0, int(perception_latency_steps)))
        obs_cyc_states = cyc_history[obs_idx]

        tls_green = sig.is_green(t)
        tls_dist = dist_junc if (sig.signalized and not in_junc and s < path.s_stop) else 60.0

        obs = build_ego_obs(
            ego_x=ex,
            ego_y=ey,
            ego_ux=eux,
            ego_uy=euy,
            ego_speed=v,
            ego_accel=prev_a,
            dist_junc=dist_junc,
            in_junc=in_junc,
            turn_onehot=path.turn_onehot if (in_junc or s < path.s_stop) else (0.0, 1.0, 0.0),
            tls_dist=tls_dist,
            tls_green=tls_green,
            cyclist_states=obs_cyc_states,
            occluders=occluders,
            max_speed=max_speed,
        )

        # Env action mask: lane changes disabled on single-lane test geometry;
        # red light stopping enforced before stop line (identical to av_cyclist_env).
        env_mask = np.array([True, True, True, True, True, False, False], dtype=bool)
        if sig.signalized and (not tls_green) and (not in_junc) and dist_junc <= 25.0:
            v_red = math.sqrt(max(0.0, 2.0 * 3.0 * max(0.0, dist_junc - 1.5)))
            if v > v_red + 0.5:
                env_mask[0] = False
                env_mask[1] = False
                env_mask[2] = False
            elif v >= v_red - 0.3:
                env_mask[1] = False
                env_mask[2] = False

        belief = None
        if belief_fn is not None:
            belief = belief_fn(t, dist_junc, in_junc)

        # Nominal eager AV desired action: reach target cruise speed (with realistic turn speed limit)
        turn_cap = 6.0 if (path.turn in ("left", "right") and (in_junc or dist_junc <= 12.0)) else av_target_speed
        v_des = min(av_target_speed, max_speed, turn_cap)
        if v < v_des - 1.5:
            raw_action = sh.ACT_STRONG_ACCEL
        elif v < v_des - 0.25:
            raw_action = sh.ACT_ACCEL
        elif v > v_des + 0.6:
            raw_action = sh.ACT_DECEL
        else:
            raw_action = sh.ACT_KEEP

        comb_mask, vis_mask, bel_mask = sh.evaluate_masks(
            obs,
            env_mask,
            belief_probs=belief,
            active_mask=np.array([True], dtype=bool),
            agent_ids=("av_0",),
        )
        eff_mask = env_mask & comb_mask
        if not np.any(eff_mask):
            eff_mask = env_mask
        act = _project_ordered(raw_action, eff_mask, sh)
        vis_int = bool(not vis_mask[raw_action])
        bel_int = bool(not bel_mask[raw_action])
        if act == sh.ACT_YIELD_STOP:
            emergency_slams += 1
        if prev_action is not None:
            if (prev_action in (sh.ACT_ACCEL, sh.ACT_STRONG_ACCEL) and act == sh.ACT_YIELD_STOP) or (
                prev_action == sh.ACT_YIELD_STOP and act in (sh.ACT_ACCEL, sh.ACT_STRONG_ACCEL)
            ):
                action_chatter += 1
        prev_action = act

        if record_trace:
            trace.append(
                {
                    "t": round(t, 2),
                    "s": round(s, 2),
                    "v": round(v, 2),
                    "a": round(prev_a, 2),
                    "dist_j": round(dist_junc, 2),
                    "in_j": in_junc,
                    "raw": raw_action,
                    "act": act,
                    "vis_int": vis_int,
                    "bel_int": bel_int,
                }
            )

        # Integrate 2 x 0.1s physics substeps (exact production av_cyclist_env.py equations)
        v_step_start = v
        was_before_stop = s < path.s_stop - 1e-6
        for _ in range(action_repeat):
            ex, ey, eux, euy, in_junc, dist_junc = path.pose(s)
            v0 = v
            max_v = min(max_speed, 7.5 if (path.turn in ("left", "right") and in_junc) else max_speed)

            if act == sh.ACT_STRONG_ACCEL:
                a_cmd = strong_accel_delta
                if smooth_accel_alpha < 1.0 - 1e-9 and 0.0 < (max_v - v0) < 1.5:
                    a_cmd *= max(0.25, (max_v - v0) / 1.5)
                target_speed = min(max_v, v0 + a_cmd * dt)
            elif act == sh.ACT_ACCEL:
                a_cmd = accel_delta
                if smooth_accel_alpha < 1.0 - 1e-9 and 0.0 < (max_v - v0) < 1.5:
                    a_cmd *= max(0.25, (max_v - v0) / 1.5)
                target_speed = min(max_v, v0 + a_cmd * dt)
            elif act == sh.ACT_DECEL:
                target_speed = max(0.0, v0 + decel_delta * dt)
            elif act == sh.ACT_YIELD_STOP:
                target_speed = max(0.0, v0 + yield_decel * dt)
            else:
                target_speed = min(max_v, v0)

            raw_target_speed = float(target_speed)
            stop_for_red = (
                sig.signalized and (not sig.is_green(t)) and (not in_junc) and dist_junc <= 2.5
            )
            if smooth_accel_alpha < 1.0 - 1e-9 and act != sh.ACT_YIELD_STOP and not stop_for_red:
                a_raw = (raw_target_speed - v0) / dt
                pa = prev_cmd_a
                if a_raw > 0.0 and pa < 0.0:
                    pa = 0.0
                a_smooth = smooth_accel_alpha * a_raw + (1.0 - smooth_accel_alpha) * pa
                if act in (sh.ACT_DECEL, sh.ACT_YIELD_STOP):
                    a_eff = min(a_raw, a_smooth)
                elif a_raw > 0.0:
                    a_eff = min(a_raw, max(0.0, a_smooth))
                else:
                    a_eff = min(0.0, a_smooth)
                target_speed = min(raw_target_speed, max(0.0, v0 + a_eff * dt))

            # Red-light stop line clamp
            if sig.signalized and (not sig.is_green(t)) and (not in_junc) and dist_junc <= 1.8:
                target_speed = 0.0

            v_new = max(0.0, target_speed)
            a_real = (v_new - v0) / dt
            if accels:
                jerks.append(abs(a_real - prev_a) / dt)
            accels.append(a_real)
            prev_a = a_real
            prev_cmd_a = a_real

            s += 0.5 * (v0 + v_new) * dt
            v = v_new
            t += dt

            ex, ey, eux, euy, in_junc, dist_junc = path.pose(s)
            if in_junc:
                junction_dwell_s += dt
                if v < 0.5:
                    in_junc_stop_s += dt
            if v < 0.5 and sig.is_green(t):
                cur_stop_s += dt
                max_stop_s = max(max_stop_s, cur_stop_s)
            else:
                cur_stop_s = 0.0

            # Exact OBB distance & TTC against every cyclist at 10 Hz
            ego_vx, ego_vy = v * eux, v * euy
            lx, ly = -euy, eux
            for c in cyclists:
                cx, cy, cvx, cvy, cux, cuy, _, _ = c.state_at(t)
                d_obb = _obb_distance_raw(
                    ex, ey, eux, euy, EGO_HL, EGO_HW,
                    cx, cy, cux, cuy, CYC_HL, CYC_HW,
                )
                if d_obb < min_obb:
                    min_obb = d_obb
                if d_obb <= 0.0:
                    collided = True
                # Lateral clearance when longitudinally overlapping during passing
                dx, dy = cx - ex, cy - ey
                rel_long = dx * eux + dy * euy
                rel_lat = abs(dx * lx + dy * ly)
                if abs(rel_long) <= (EGO_HL + CYC_HL + 0.5):
                    lat_clear = max(0.0, rel_lat - EGO_HW - CYC_HW)
                    if lat_clear < min_lat_clear:
                        min_lat_clear = lat_clear
                ttc = _obb_ttc_raw(
                    ex, ey, ego_vx, ego_vy, eux, euy, EGO_HL, EGO_HW, EGO_R,
                    cx, cy, cvx, cvy, cux, cuy, CYC_HL, CYC_HW, CYC_R,
                    0.225, 5.0,
                )
                if ttc < min_ttc:
                    min_ttc = ttc

            if s >= path.total_length - 1e-6:
                completed = True
                break

        a_step = (v - v_step_start) / (dt * action_repeat)
        if step_accels:
            jerks_5hz.append(abs(a_step - step_accels[-1]) / (dt * action_repeat))
        step_accels.append(a_step)
        if was_before_stop and (s >= path.s_stop) and sig.signalized and (not sig.is_green(t)):
            red_light_violation = True

    max_accel = max(accels) if accels else 0.0
    max_decel = min(accels) if accels else 0.0
    max_jerk = max(jerks) if jerks else 0.0
    p95_jerk = float(np.percentile(jerks, 95)) if jerks else 0.0
    rms_jerk = float(math.sqrt(float(np.mean(np.square(jerks))))) if jerks else 0.0
    p95_jerk_5hz = float(np.percentile(jerks_5hz, 95)) if jerks_5hz else 0.0

    return RolloutMetrics(
        collided=collided,
        min_obb_dist_m=min_obb if math.isfinite(min_obb) else 99.0,
        min_lateral_clearance_m=min_lat_clear if math.isfinite(min_lat_clear) else 99.0,
        min_ttc_s=min_ttc,
        completed=completed,
        transit_time_s=t,
        junction_dwell_s=junction_dwell_s,
        max_continuous_stop_s=max_stop_s,
        deadlocked=(not completed and max_stop_s >= 8.0),
        stalled_in_junction=(in_junc_stop_s >= 4.0),
        cleared_distance_m=s,
        max_accel_mps2=max_accel,
        max_decel_mps2=max_decel,
        max_jerk_mps3=max_jerk,
        p95_jerk_mps3=p95_jerk,
        rms_jerk_mps3=rms_jerk,
        p95_jerk_5hz_mps3=p95_jerk_5hz,
        emergency_slam_count=emergency_slams,
        action_chatter_count=action_chatter,
        red_light_violation=red_light_violation,
        trace=trace,
    )
