"""SUMO / IDM rule-based baseline controller for AV-cyclist interaction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


class IDMPolicy:
    """SUMO / IDM rule-based baseline controller.

    Sets ``control_mode="idm"`` on ``AVCyclistParallelEnv`` so SUMO retains native IDM/Krauss
    car-following and intersection yielding (``baseline_speed_mode=31``) as well as autonomous
    lane-changing (``laneChangeMode=1621``), while returning valid discrete no-op actions for
    full PettingZoo ParallelEnv API compatibility and identical metric logging.
    """

    name: str = "idm"
    control_mode: str = "idm"

    def __init__(
        self,
        env: Any | None = None,
        default_action: int = 0,
        num_actions: int = 6,
        seed: int | None = None,
    ) -> None:
        del seed  # Deterministic SUMO/IDM rule-based controller.
        if num_actions <= 0:
            raise ValueError(f"num_actions must be positive, got {num_actions}")
        if not (0 <= default_action < num_actions):
            raise ValueError(
                f"default_action must be in [0, {num_actions}), got {default_action}"
            )
        self.default_action = int(default_action)
        self.num_actions = int(num_actions)
        if env is not None:
            self.configure_env(env)

    def configure_env(self, env: Any) -> None:
        """Switch the environment to SUMO/IDM native control mode."""
        if hasattr(env, "set_control_mode"):
            env.set_control_mode(self.control_mode)
        elif hasattr(env, "control_mode"):
            env.control_mode = self.control_mode

    def reset(self, seed: int | None = None) -> None:
        """No-op reset for API parity with stateful / stochastic policies."""
        del seed

    def select_action(
        self,
        obs: np.ndarray | None = None,
        action_mask: np.ndarray | None = None,
    ) -> int:
        """Return a valid discrete no-op action compatible with ``action_mask``."""
        del obs
        if action_mask is not None:
            mask = np.asarray(action_mask, dtype=bool)
            if mask.size > self.default_action and bool(mask[self.default_action]):
                return self.default_action
            valid_actions = np.flatnonzero(mask)
            if valid_actions.size > 0:
                # Prefer yield_stop (3) or decel (2) when keep is masked (e.g., red light).
                for preferred in (3, 2):
                    if preferred < mask.size and bool(mask[preferred]):
                        return preferred
                return int(valid_actions[0])
        return self.default_action

    def select_actions(
        self,
        observations: Mapping[str, np.ndarray],
        infos: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, int]:
        """Return valid no-op actions for all currently active agents."""
        actions: dict[str, int] = {}
        for agent, obs in observations.items():
            mask = infos.get(agent, {}).get("action_mask") if infos is not None else None
            actions[agent] = self.select_action(obs=obs, action_mask=mask)
        return actions

    def __call__(
        self,
        observations: Mapping[str, np.ndarray],
        infos: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, int]:
        return self.select_actions(observations, infos)
