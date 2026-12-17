"""Lagrangian dual multiplier for CMDP episode-level safety cost constraints."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import numpy as np
import torch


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
