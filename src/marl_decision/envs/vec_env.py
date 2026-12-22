"""Multi-process vectorized SUMO environment (spawn-isolated libsumo workers)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
from pathlib import Path
import traceback
from typing import Any

import numpy as np


def _compute_step_safety_cost_worker(
    info: Mapping[str, Any],
    *,
    w_ttc: float,
    ttc_threshold: float,
) -> float:
    """Compute scalar per-agent safety cost without importing torch in worker processes."""
    collided = 1.0 if bool(info.get("collided", False)) else 0.0
    breakdown = info.get("reward_breakdown", {})
    min_ttc = float(breakdown.get("min_ttc", 5.0)) if isinstance(breakdown, Mapping) else 5.0
    margin_pen = float(w_ttc) * max(0.0, 1.0 - min_ttc / max(float(ttc_threshold), 1e-6))
    return float(collided + margin_pen)


def _compute_belief_targets_worker(
    snapshot: Any,
    agent_ids: Sequence[str],
    *,
    perception_range: float,
    cyclist_vclass: str,
    min_vis_ratio: float,
    num_rays: int,
    grid_dim: int,
) -> np.ndarray:
    """Compute ``(num_agents, grid_dim)`` polar occlusion targets inside the worker process."""
    from marl_decision.envs.visibility import (
        compute_polar_hidden_belief_target,
        prepare_occluders,
    )

    dim = int(grid_dim)
    out = np.zeros((len(agent_ids), dim), dtype=np.float32)
    if snapshot is None or not snapshot.vehicles:
        return out
    vis_cache_all = getattr(snapshot, "_cyc_vis_cache", None)
    has_vis_cache = bool(
        vis_cache_all
        and (float(perception_range), float(min_vis_ratio), int(num_rays), str(cyclist_vclass))
        in vis_cache_all
    )
    prep = (
        None
        if has_vis_cache
        else prepare_occluders(snapshot.vehicles.values(), cyclist_vclass=cyclist_vclass)
    )
    for i, aid in enumerate(agent_ids):
        if aid not in snapshot.vehicles:
            continue
        out[i] = compute_polar_hidden_belief_target(
            snapshot,
            aid,
            perception_range=perception_range,
            cyclist_vclass=cyclist_vclass,
            min_vis_ratio=min_vis_ratio,
            num_rays=num_rays,
            grid_dim=dim,
            prepared_occluders=prep,
        )
    return out


def _pack_state_arrays(
    env: Any,
    obs_dict: Mapping[str, np.ndarray],
    infos_dict: Mapping[str, Mapping[str, Any]],
    agent_ids: tuple[str, ...],
    *,
    obs_dim: int,
    num_actions: int,
    use_belief: bool,
    belief_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_ag = len(agent_ids)
    obs_arr = np.zeros((n_ag, obs_dim), dtype=np.float32)
    env_mask_arr = np.ones((n_ag, num_actions), dtype=bool)
    active_arr = np.zeros((n_ag,), dtype=bool)

    for i, aid in enumerate(agent_ids):
        if aid in obs_dict:
            obs_arr[i] = obs_dict[aid]
        info = infos_dict.get(aid, {})
        if "action_mask" in info:
            env_mask_arr[i] = np.asarray(info["action_mask"], dtype=bool)
        active_arr[i] = bool(info.get("active", False))

    g_state = np.asarray(env.state(), dtype=np.float32)
    if use_belief:
        belief_targets = _compute_belief_targets_worker(
            getattr(env, "_last_snapshot", None),
            agent_ids,
            perception_range=float(env.obs_config.perception_range),
            cyclist_vclass=str(env.obs_config.cyclist_vclass),
            min_vis_ratio=float(env.obs_config.los_min_vis_ratio),
            num_rays=int(env.obs_config.los_num_rays),
            grid_dim=belief_dim,
        )
    else:
        belief_targets = np.zeros((n_ag, belief_dim), dtype=np.float32)

    return obs_arr, g_state, env_mask_arr, active_arr, belief_targets


def _pack_shield_obs_array(
    infos_dict: Mapping[str, Mapping[str, Any]],
    agent_ids: tuple[str, ...],
    *,
    shield_obs_dim: int,
    share_obs: bool,
) -> np.ndarray | None:
    if share_obs:
        return None
    out = np.zeros((len(agent_ids), int(shield_obs_dim)), dtype=np.float32)
    for i, aid in enumerate(agent_ids):
        info = infos_dict.get(aid, {})
        sh_obs = info.get("shield_obs")
        if sh_obs is None and not info.get("active", False):
            continue
        if np.shape(sh_obs) != (shield_obs_dim,):
            raise ValueError(f"Missing or malformed shield_obs for {aid}, expected ({shield_obs_dim},)")
        out[i] = sh_obs
    return out


def _vec_worker_main(
    remote: Connection,
    parent_remote: Connection,
    env_cfg: dict[str, Any],
    backend: str,
    repo_root: str | None,
    use_belief: bool,
    belief_dim: int,
    cost_ttc_weight: float,
    cost_ttc_threshold: float,
) -> None:
    """Isolated subprocess loop owning one ``AVCyclistParallelEnv`` (and its ``libsumo`` singleton)."""
    parent_remote.close()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    env: Any = None
    try:
        from marl_decision.envs.av_cyclist_env import AVCyclistParallelEnv

        env = AVCyclistParallelEnv(
            env_cfg,
            backend=backend,
            control_mode="rl",
            gui=False,
            repo_root=repo_root,
        )
        agent_ids = tuple(env.possible_agents)
        agent_to_idx = {aid: i for i, aid in enumerate(agent_ids)}
        n_ag = len(agent_ids)
        obs_dim = int(env.obs_builder.obs_dim)
        state_dim = int(env.obs_builder.state_dim)
        num_actions = int(env.num_actions)
        shield_obs_dim = int(env.shield_obs_dim)
        share_obs = bool(env.obs_builder.actor_and_shield_share_obs)

        meta = {
            "obs_dim": obs_dim,
            "state_dim": state_dim,
            "num_actions": num_actions,
            "possible_agents": list(agent_ids),
            "ego_dim": int(env.obs_builder.ego_dim),
            "max_cyclists": int(env.obs_config.max_cyclists),
            "max_vehicles": int(env.obs_config.max_vehicles),
            "max_speed": float(env.max_speed),
            "perception_range": float(env.obs_config.perception_range),
            "ttc_horizon": float(env.obs_config.ttc_horizon),
            "action_names": list(env.action_names),
            "obs_version": str(env.obs_version),
            "obs_layout": env.obs_builder.obs_layout,
            "shield_obs_dim": shield_obs_dim,
            "m2_mode": env.m2_mode,
            "m2": env.m2,
            "shield_ego_dim": int(env.shield_ego_dim),
            "shield_max_cyclists": int(env.shield_max_cyclists),
            "actor_and_shield_share_obs": share_obs,
        }

        while True:
            try:
                cmd, payload = remote.recv()
            except EOFError:
                break

            if cmd == "meta":
                remote.send(("ok", meta))
            elif cmd == "reset":
                seed = int(payload)
                obs_d, infos_d = env.reset(seed=seed)
                packed = _pack_state_arrays(
                    env,
                    obs_d,
                    infos_d,
                    agent_ids,
                    obs_dim=obs_dim,
                    num_actions=num_actions,
                    use_belief=use_belief,
                    belief_dim=belief_dim,
                )
                r_sh_obs = _pack_shield_obs_array(
                    infos_d,
                    agent_ids,
                    shield_obs_dim=shield_obs_dim,
                    share_obs=share_obs,
                )
                candidates = [infos_d.get(a, {}).get("m2") for a in agent_ids] if env.m2 else []
                evidences = (
                    [infos_d.get(a, {}).get("cyclist_evidence") for a in agent_ids]
                    if env.m2
                    else []
                )
                snap_times = [infos_d.get(a, {}).get("snapshot_time") for a in agent_ids]
                remote.send(("ok", (*packed, r_sh_obs, candidates, evidences, snap_times)))
            elif cmd == "step":
                action_vec, next_reset_seed = payload
                step_agents = list(env.agents)
                action_dict = {
                    aid: int(action_vec[agent_to_idx[aid]])
                    for aid in step_agents
                    if aid in agent_to_idx
                }
                next_obs_d, rewards_d, terms_d, truncs_d, next_infos_d = env.step(action_dict)
                next_g_state = np.asarray(env.state(), dtype=np.float32)

                next_obs_arr = np.zeros((n_ag, obs_dim), dtype=np.float32)
                next_env_mask_arr = np.ones((n_ag, num_actions), dtype=bool)
                rew_arr = np.zeros((n_ag,), dtype=np.float32)
                cost_arr = np.zeros((n_ag,), dtype=np.float32)
                collided_arr = np.zeros((n_ag,), dtype=bool)
                term_arr = np.zeros((n_ag,), dtype=bool)
                trunc_arr = np.zeros((n_ag,), dtype=bool)
                post_active_arr = np.zeros((n_ag,), dtype=bool)

                for i, aid in enumerate(agent_ids):
                    if aid in next_obs_d:
                        next_obs_arr[i] = next_obs_d[aid]
                    if aid in rewards_d:
                        rew_arr[i] = float(rewards_d[aid])
                    n_info = next_infos_d.get(aid, {})
                    if "action_mask" in n_info:
                        next_env_mask_arr[i] = np.asarray(n_info["action_mask"], dtype=bool)
                    term_arr[i] = bool(terms_d.get(aid, False))
                    trunc_arr[i] = bool(truncs_d.get(aid, False))
                    post_active_arr[i] = bool(n_info.get("active", False))
                    collided_arr[i] = bool(n_info.get("collided", False))
                    cost_arr[i] = _compute_step_safety_cost_worker(
                        n_info,
                        w_ttc=cost_ttc_weight,
                        ttc_threshold=cost_ttc_threshold,
                    )

                ep_done = not bool(env.agents)
                if ep_done:
                    ep_m: dict[str, Any] | None = None
                    for info in next_infos_d.values():
                        if "episode_metrics" in info:
                            ep_m = dict(info["episode_metrics"])
                            break
                    if ep_m is None:
                        ep_m = env.get_episode_metrics().to_dict()

                    r_obs_d, r_infos_d = env.reset(seed=int(next_reset_seed))
                    cur_obs, cur_g_state, cur_env_mask, cur_active, cur_belief = _pack_state_arrays(
                        env,
                        r_obs_d,
                        r_infos_d,
                        agent_ids,
                        obs_dim=obs_dim,
                        num_actions=num_actions,
                        use_belief=use_belief,
                        belief_dim=belief_dim,
                    )
                    cur_shield_obs = _pack_shield_obs_array(
                        r_infos_d,
                        agent_ids,
                        shield_obs_dim=shield_obs_dim,
                        share_obs=share_obs,
                    )
                else:
                    ep_m = None
                    cur_obs = next_obs_arr
                    cur_g_state = next_g_state
                    cur_env_mask = next_env_mask_arr
                    cur_active = post_active_arr
                    cur_shield_obs = _pack_shield_obs_array(
                        next_infos_d,
                        agent_ids,
                        shield_obs_dim=shield_obs_dim,
                        share_obs=share_obs,
                    )
                    if use_belief:
                        cur_belief = _compute_belief_targets_worker(
                            getattr(env, "_last_snapshot", None),
                            agent_ids,
                            perception_range=float(env.obs_config.perception_range),
                            cyclist_vclass=str(env.obs_config.cyclist_vclass),
                            min_vis_ratio=float(env.obs_config.los_min_vis_ratio),
                            num_rays=int(env.obs_config.los_num_rays),
                            grid_dim=belief_dim,
                        )
                    else:
                        cur_belief = np.zeros((n_ag, belief_dim), dtype=np.float32)

                remote.send(
                    (
                        "ok",
                        (
                            next_obs_arr,
                            next_g_state,
                            rew_arr,
                            cost_arr,
                            collided_arr,
                            term_arr,
                            trunc_arr,
                            post_active_arr,
                            ep_done,
                            ep_m,
                            cur_obs if ep_done else None,
                            cur_g_state if ep_done else None,
                            cur_env_mask,
                            cur_active if ep_done else None,
                            cur_belief,
                            cur_shield_obs,
                            [(r_infos_d if ep_done else next_infos_d).get(a, {}).get("m2")
                             for a in agent_ids] if env.m2 else [],
                            [(r_infos_d if ep_done else next_infos_d).get(a, {}).get("cyclist_evidence")
                             for a in agent_ids] if env.m2 else [],
                            [(r_infos_d if ep_done else next_infos_d).get(a, {}).get("snapshot_time")
                             for a in agent_ids],
                        ),
                    )
                )
            elif cmd == "close":
                remote.send(("ok", None))
                break
            else:
                raise ValueError(f"Unknown worker command: {cmd!r}")
    except BaseException:
        try:
            remote.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            remote.close()
        except Exception:
            pass


class SubprocAVCyclistVecEnv:
    """Spawn-based multi-process wrapper running ``num_envs`` independent ``libsumo`` workers."""

    is_vector_env: bool = True

    def __init__(
        self,
        env_config: Mapping[str, Any],
        *,
        num_envs: int,
        backend: str = "libsumo",
        repo_root: str | Path | None = None,
        use_belief: bool = False,
        belief_dim: int = 18,
        cost_ttc_weight: float = 0.1,
        cost_ttc_threshold: float = 2.0,
    ) -> None:
        if int(num_envs) < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        self.num_envs = int(num_envs)
        self.backend_name = str(backend)
        self.use_belief = bool(use_belief)
        self.belief_dim = int(belief_dim)
        self._closed = False
        self._waiting = False

        cfg_copy = copy.deepcopy(dict(env_config))
        root_str = str(Path(repo_root).resolve()) if repo_root is not None else None

        ctx = mp.get_context("spawn")
        self._remotes: list[Connection] = []
        self._processes: list[mp.process.BaseProcess] = []
        try:
            for idx in range(self.num_envs):
                parent_conn, child_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_vec_worker_main,
                    name=f"av_sumo_worker_{idx}",
                    args=(
                        child_conn,
                        parent_conn,
                        cfg_copy,
                        self.backend_name,
                        root_str,
                        self.use_belief,
                        self.belief_dim,
                        float(cost_ttc_weight),
                        float(cost_ttc_threshold),
                    ),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._remotes.append(parent_conn)
                self._processes.append(proc)

            for r in self._remotes:
                r.send(("meta", None))
            metas = [self._recv_checked(r) for r in self._remotes]
        except Exception:
            self.close()
            raise

        meta0 = metas[0]
        self.obs_dim: int = int(meta0["obs_dim"])
        self.state_dim: int = int(meta0["state_dim"])
        self.num_actions: int = int(meta0["num_actions"])
        self.possible_agents: list[str] = list(meta0["possible_agents"])
        self.num_agents: int = len(self.possible_agents)
        self.ego_dim: int = int(meta0["ego_dim"])
        self.max_cyclists: int = int(meta0["max_cyclists"])
        self.max_vehicles: int = int(meta0["max_vehicles"])
        self.max_speed: float = float(meta0["max_speed"])
        self.perception_range: float = float(meta0["perception_range"])
        self.ttc_horizon: float = float(meta0["ttc_horizon"])
        self.action_names: list[str] = list(meta0["action_names"])
        self.obs_layout = meta0["obs_layout"]
        self.obs_version: str = str(meta0.get("obs_version", "legacy"))
        self.shield_obs_dim: int = int(meta0.get("shield_obs_dim", self.obs_dim))
        self.shield_ego_dim: int = int(meta0.get("shield_ego_dim", self.ego_dim))
        self.shield_max_cyclists: int = int(
            meta0.get("shield_max_cyclists", self.max_cyclists)
        )
        self.actor_and_shield_share_obs: bool = bool(
            meta0.get("actor_and_shield_share_obs", True)
        )
        self.last_shield_obs: np.ndarray | None = None
        self.m2_mode = meta0.get("m2_mode")
        self.m2 = meta0.get("m2")
        self.last_m2 = []
        self.last_cyclist_evidence = []
        self.last_snapshot_times: list[float | None] = []

    def _recv_checked(self, remote: Connection) -> Any:
        try:
            status, data = remote.recv()
        except (EOFError, ConnectionResetError, BrokenPipeError) as exc:
            raise RuntimeError("Vector env worker terminated unexpectedly.") from exc
        if status == "error":
            raise RuntimeError(f"Vector env worker raised an exception:\n{data}")
        return data

    def reset(
        self,
        seeds: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Reset all ``num_envs`` workers in parallel and return stacked cursor arrays."""
        if self._closed:
            raise RuntimeError("SubprocAVCyclistVecEnv is already closed.")
        if len(seeds) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} seeds, got {len(seeds)}")
        for r, s in zip(self._remotes, seeds):
            r.send(("reset", int(s)))
        results = [self._recv_checked(r) for r in self._remotes]
        obs = np.stack([res[0] for res in results], axis=0)
        g_states = np.stack([res[1] for res in results], axis=0)
        env_masks = np.stack([res[2] for res in results], axis=0)
        actives = np.stack([res[3] for res in results], axis=0)
        belief_targets = np.stack([res[4] for res in results], axis=0)
        if self.actor_and_shield_share_obs:
            self.last_shield_obs = obs
        else:
            self.last_shield_obs = np.stack([res[5] for res in results], axis=0)
        self.last_m2 = [row for res in results for row in res[6]]
        self.last_cyclist_evidence = [row for res in results for row in res[7]]
        self.last_snapshot_times = [t for res in results for t in res[8]]
        return obs, g_states, env_masks, actives, belief_targets

    def step_async(
        self,
        actions: np.ndarray,
        next_reset_seeds: Sequence[int],
    ) -> None:
        """Dispatch one synchronized step to all workers."""
        if self._closed:
            raise RuntimeError("SubprocAVCyclistVecEnv is already closed.")
        acts = np.asarray(actions, dtype=np.int64)
        if acts.shape != (self.num_envs, self.num_agents):
            raise ValueError(
                f"Expected actions shape {(self.num_envs, self.num_agents)}, got {acts.shape}"
            )
        if len(next_reset_seeds) != self.num_envs:
            raise ValueError(
                f"Expected {self.num_envs} next_reset_seeds, got {len(next_reset_seeds)}"
            )
        for i, r in enumerate(self._remotes):
            r.send(("step", (acts[i], int(next_reset_seeds[i]))))
        self._waiting = True

    def step_wait(self) -> dict[str, Any]:
        """Wait for all workers and stack transition + next-cursor arrays."""
        if not self._waiting:
            raise RuntimeError("step_wait() called without a matching step_async().")
        self._waiting = False
        results = [self._recv_checked(r) for r in self._remotes]
        next_obs = np.stack([res[0] for res in results], axis=0)
        next_gs = np.stack([res[1] for res in results], axis=0)
        post_act = np.stack([res[7] for res in results], axis=0)
        cur_obs = np.stack(
            [res[10] if res[10] is not None else res[0] for res in results], axis=0
        )
        if self.actor_and_shield_share_obs:
            cur_shield_obs = cur_obs
        else:
            cur_shield_obs = np.stack([res[15] for res in results], axis=0)
        self.last_shield_obs = cur_shield_obs
        self.last_m2 = [row for res in results for row in res[16]]
        self.last_cyclist_evidence = [row for res in results for row in res[17]]
        self.last_snapshot_times = [t for res in results for t in res[18]]
        return {
            "next_obs": next_obs,
            "next_global_states": next_gs,
            "rewards": np.stack([res[2] for res in results], axis=0),
            "costs": np.stack([res[3] for res in results], axis=0),
            "collided": np.stack([res[4] for res in results], axis=0),
            "terminated": np.stack([res[5] for res in results], axis=0),
            "truncated": np.stack([res[6] for res in results], axis=0),
            "post_active": post_act,
            "ep_done": np.asarray([bool(res[8]) for res in results], dtype=bool),
            "episode_metrics": [res[9] for res in results],
            "cur_obs": cur_obs,
            "cur_shield_obs": cur_shield_obs,
            "cur_global_states": np.stack([res[11] if res[11] is not None else res[1] for res in results], axis=0),
            "cur_env_masks": np.stack([res[12] for res in results], axis=0),
            "cur_active": np.stack([res[13] if res[13] is not None else res[7] for res in results], axis=0),
            "cur_belief_targets": np.stack([res[14] for res in results], axis=0),
        }

    def step(
        self,
        actions: np.ndarray,
        next_reset_seeds: Sequence[int],
    ) -> dict[str, Any]:
        self.step_async(actions, next_reset_seeds)
        return self.step_wait()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._waiting:
            for r in self._remotes:
                try:
                    if r.poll(timeout=0.5):
                        r.recv()
                except Exception:
                    pass
            self._waiting = False
        for r in self._remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for r in self._remotes:
            try:
                if r.poll(timeout=2.0):
                    r.recv()
            except Exception:
                pass
            try:
                r.close()
            except Exception:
                pass
        for p in self._processes:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
        self._remotes.clear()
        self._processes.clear()

    def __enter__(self) -> SubprocAVCyclistVecEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
