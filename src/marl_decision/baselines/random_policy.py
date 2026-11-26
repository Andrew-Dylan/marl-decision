"""Random discrete action baseline for environment sanity checks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


class RandomPolicy:
    """Seeded masked random discrete action policy for PettingZoo ParallelEnv.

    Samples uniformly over valid actions indicated by ``action_mask`` (falling back to
    uniform sampling over ``[0, num_actions)`` when no mask is provided).
    """

    name: str = "random"
    control_mode: str = "rl"

    def __init__(self, num_actions: int = 7, seed: int | None = None) -> None:
        if num_actions <= 0:
            raise ValueError(f"num_actions must be positive, got {num_actions}")
        self.num_actions = int(num_actions)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def configure_env(self, env: Any) -> None:
        """Ensure the environment runs in RL discrete action mode and sync action count."""
        if hasattr(env, "set_control_mode"):
            env.set_control_mode(self.control_mode)
        elif hasattr(env, "control_mode"):
            env.control_mode = self.control_mode
        env_num_actions = getattr(env, "num_actions", None)
        if env_num_actions is not None and int(env_num_actions) > 0:
            self.num_actions = int(env_num_actions)

    def reset(self, seed: int | None = None) -> None:
        """Reset RNG state when an explicit episode seed is supplied."""
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)

    def select_action(
        self,
        obs: np.ndarray | None = None,
        action_mask: np.ndarray | None = None,
    ) -> int:
        """Sample a single discrete action respecting ``action_mask`` when present."""
        del obs  # Random policy does not depend on observation values.
        if action_mask is not None:
            mask = np.asarray(action_mask, dtype=bool)
            valid_actions = np.flatnonzero(mask)
            if valid_actions.size > 0:
                return int(self.rng.choice(valid_actions))
            return 0
        return int(self.rng.integers(0, self.num_actions))

    def select_actions(
        self,
        observations: Mapping[str, np.ndarray],
        infos: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, int]:
        """Select masked random actions for all currently active agents."""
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
