#!/usr/bin/env python3
"""Capture crisp 1:1 square SUMO-GUI screenshots of the UTBM South Intersection.

Generates:
  1. south_map_topology_square.png   - Clean 1200x1200 square map overview (no vehicles)
  2. south_map_interaction_square.png - Clean 1200x1200 square active AV-cyclist interaction frame (Ours)
  3. compare_{ours,idm,mappo,ippo}_square.png - 1200x1200 square synchronized comparison frames on a showcase seed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baseline import AVCyclistParallelEnv, CheckpointPolicy, IDMPolicy, load_config


# Exact geometric center of UTBM South Intersection (utbm_south.net.xml)
SOUTH_CX = 1058.6
SOUTH_CY = 5035.0


def _get_traci(env: AVCyclistParallelEnv):
    b = env._backend
    for attr in ("_traci", "_conn", "api", "_api", "conn", "traci"):
        obj = getattr(b, attr, None)
        if obj is not None:
            return obj
    raise RuntimeError("Could not locate TraCI handle on SUMO backend.")


def _make_fast_gui_settings(path: Path) -> Path:
    """Create a zero-delay real-world GUI settings XML for crisp fast screenshots."""
    path.parent.mkdir(parents=True, exist_ok=True)
    xml = """<viewsettings>
    <scheme name="real world">
        <vehicles vehicleMode="0" vehicleQuality="2" vehicle_minSize="0.00" vehicle_exaggeration="1.60" vehicle_constantSize="0" showBlinker="1"
                  vehicleName_show="0" vehicleName_size="35.00" vehicleName_color="255,255,255" vehicleName_bgColor="128,0,0,0" vehicleName_constantSize="1"/>
    </scheme>
    <viewport x="1058.6" y="5035.0" zoom="230"/>
    <delay value="0"/>
</viewsettings>
"""
    path.write_text(xml, encoding="utf-8")
    return path


def capture_episode_frames(
    *,
    env_cfg: dict,
    policy_kind: str,
    checkpoint: str | None,
    seed: int,
    capture_steps: dict[int, Path],
    half_span_m: float = 42.0,
    size_px: int = 1200,
) -> dict:
    """Run one episode in SUMO-GUI (0ms delay) and save exact 1:1 square screenshots."""
    cfg = dict(env_cfg)
    fast_gui = _make_fast_gui_settings(Path("outputs/presentations/assets/_fast_gui_settings.xml"))
    cfg["gui_settings_file"] = str(fast_gui.resolve())

    env = AVCyclistParallelEnv(cfg, backend="traci", gui=True)
    if policy_kind == "idm":
        policy = IDMPolicy(env=env, num_actions=env.num_actions, seed=seed)
    elif policy_kind == "checkpoint":
        assert checkpoint is not None
        policy = CheckpointPolicy.from_path(checkpoint, stochastic=False, device="cpu")
    else:
        raise ValueError(policy_kind)
    policy.configure_env(env)

    obs, info = env.reset(seed=seed)
    policy.reset(seed=seed)
    tr = _get_traci(env)
    vid = tr.gui.getIDList()[0]
    tr.gui.setSchema(vid, "real world")
    tr.gui.setBoundary(
        vid,
        SOUTH_CX - half_span_m,
        SOUTH_CY - half_span_m,
        SOUTH_CX + half_span_m,
        SOUTH_CY + half_span_m,
    )

    max_target = max(capture_steps.keys()) + 3
    captured: set[int] = set()
    first_coll_step: int | None = None
    warmup_png = Path("outputs/presentations/assets/_fbo_warmup.png").resolve()

    for step in range(max_target + 20):
        # SUMO OpenGL FBO resizes to (size_px, size_px) on the first screenshot call;
        # fire a single warmup screenshot at step=0 so all real frames are perfectly centered.
        if step == 0:
            tr.gui.setBoundary(
                vid,
                SOUTH_CX - half_span_m,
                SOUTH_CY - half_span_m,
                SOUTH_CX + half_span_m,
                SOUTH_CY + half_span_m,
            )
            tr.gui.screenshot(vid, str(warmup_png), width=size_px, height=size_px)
        elif step <= 2:
            tr.gui.setBoundary(
                vid,
                SOUTH_CX - half_span_m,
                SOUTH_CY - half_span_m,
                SOUTH_CX + half_span_m,
                SOUTH_CY + half_span_m,
            )
        if step in capture_steps:
            out_path = capture_steps[step]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tr.gui.screenshot(vid, str(out_path.resolve()), width=size_px, height=size_px)
            captured.add(step)

        actions = policy.select_actions(obs, info)
        obs, rew, term, trunc, info = env.step(actions)
        if first_coll_step is None and len(getattr(env._metrics_tracker, "collision_events", [])) > 0:
            first_coll_step = step

        if not env.agents:
            break
        if len(captured) == len(capture_steps) and step >= max(capture_steps.keys()) + 2:
            break

    metrics = env.get_episode_metrics()
    env.close()
    if warmup_png.exists():
        warmup_png.unlink()
    return {
        "policy": policy_kind,
        "seed": seed,
        "first_coll_step": first_coll_step,
        "collisions": metrics.total_collisions,
        "cyc_collisions": metrics.cyclist_collisions,
        "av_pass": metrics.av_passing_rate,
        "cyc_drac": metrics.av_cyclist_max_drac,
        "cyc_min_ttc": metrics.av_cyclist_min_ttc,
        "jerk": metrics.av_mean_abs_jerk,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-config", default="configs/env/south_7a.yaml")
    parser.add_argument("--ours-ckpt", default="outputs/runs/south_av_cyc10_converged/ours_s0/best_model.pt")
    parser.add_argument("--mappo-ckpt", default="outputs/runs/south_av_cyc10_converged/mappo_s0/best_model.pt")
    parser.add_argument("--ippo-ckpt", default="outputs/runs/south_av_cyc10_converged/ippo_s0/best_model.pt")
    parser.add_argument("--seed", type=int, default=2049)
    parser.add_argument("--compare-step", type=int, default=95)
    parser.add_argument("--overview-step", type=int, default=95)
    parser.add_argument("--half-span", type=float, default=42.0)
    parser.add_argument("--size", type=int, default=1200)
    parser.add_argument("--out-dir", default="outputs/presentations/assets/sumo_square")
    args = parser.parse_args()

    env_cfg = load_config(args.env_config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Ours: topology (step=2) + overview interaction + comparison frame
    ours_targets = {
        2: out_dir / "south_map_topology_square.png",
        args.overview_step: out_dir / "south_map_interaction_square.png",
        args.compare_step: out_dir / "compare_ours_square.png",
    }
    print("Capturing Ours...", flush=True)
    res_ours = capture_episode_frames(
        env_cfg=env_cfg,
        policy_kind="checkpoint",
        checkpoint=args.ours_ckpt,
        seed=args.seed,
        capture_steps=ours_targets,
        half_span_m=args.half_span,
        size_px=args.size,
    )
    print("  Ours:", res_ours, flush=True)

    # 2) IDM
    print("Capturing IDM...", flush=True)
    res_idm = capture_episode_frames(
        env_cfg=env_cfg,
        policy_kind="idm",
        checkpoint=None,
        seed=args.seed,
        capture_steps={args.compare_step: out_dir / "compare_idm_square.png"},
        half_span_m=args.half_span,
        size_px=args.size,
    )
    print("  IDM:", res_idm, flush=True)

    # 3) MAPPO
    print("Capturing MAPPO...", flush=True)
    res_mappo = capture_episode_frames(
        env_cfg=env_cfg,
        policy_kind="checkpoint",
        checkpoint=args.mappo_ckpt,
        seed=args.seed,
        capture_steps={args.compare_step: out_dir / "compare_mappo_square.png"},
        half_span_m=args.half_span,
        size_px=args.size,
    )
    print("  MAPPO:", res_mappo, flush=True)

    # 4) IPPO
    print("Capturing IPPO...", flush=True)
    res_ippo = capture_episode_frames(
        env_cfg=env_cfg,
        policy_kind="checkpoint",
        checkpoint=args.ippo_ckpt,
        seed=args.seed,
        capture_steps={args.compare_step: out_dir / "compare_ippo_square.png"},
        half_span_m=args.half_span,
        size_px=args.size,
    )
    print("  IPPO:", res_ippo, flush=True)


if __name__ == "__main__":
    main()
