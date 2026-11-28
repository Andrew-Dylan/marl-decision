"""Milestone M3: online 18d/24d polar hidden-cyclist belief head and BCE utilities."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from marl_decision.envs.visibility import (
    DEFAULT_LOS_MIN_VIS_RATIO,
    DEFAULT_LOS_NUM_RAYS,
    POLAR_BELIEF_DIM,
    POLAR_BELIEF_DIM_18,
    POLAR_BELIEF_DIM_24,
    compute_polar_hidden_belief_target,
    prepare_occluders,
)

if TYPE_CHECKING:
    from marl_decision.envs.observation import SimSnapshot


class BeliefModule(nn.Module):
    """Auxiliary spatial belief head predicting occluded cyclist occupancy probabilities."""

    def __init__(
        self,
        in_dim: int,
        belief_dim: int = POLAR_BELIEF_DIM,
        *,
        hidden_dim: int = 64,
        init_bias: float = -3.0,
    ) -> None:
        super().__init__()
        if int(belief_dim) not in (POLAR_BELIEF_DIM_18, POLAR_BELIEF_DIM_24):
            raise ValueError(f"Unsupported belief_dim={belief_dim}; expected 18 or 24.")
        self.in_dim = int(in_dim)
        self.belief_dim = int(belief_dim)
        self.hidden_dim = int(hidden_dim)

        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(self.hidden_dim, self.belief_dim)

        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=1.0)
        nn.init.constant_(self.fc2.bias, float(init_bias))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Predict raw binary belief logits of shape ``(..., belief_dim)``."""
        return self.fc2(self.act(self.fc1(feat)))

    def predict_probs(self, feat: torch.Tensor) -> torch.Tensor:
        """Predict sigmoid occupancy probabilities in ``(0, 1)``."""
        return torch.sigmoid(self.forward(feat))


def compute_batch_belief_targets(
    snapshot: SimSnapshot | None,
    agent_ids: Sequence[str],
    *,
    perception_range: float = 60.0,
    cyclist_vclass: str = "bicycle",
    min_vis_ratio: float = DEFAULT_LOS_MIN_VIS_RATIO,
    num_rays: int = DEFAULT_LOS_NUM_RAYS,
    grid_dim: int = POLAR_BELIEF_DIM,
) -> np.ndarray:
    """Compute privileged ``(len(agent_ids), grid_dim)`` polar occlusion targets for training."""
    dim = int(grid_dim)
    out = np.zeros((len(agent_ids), dim), dtype=np.float32)
    if snapshot is None or not snapshot.vehicles:
        return out

    prep = prepare_occluders(snapshot.vehicles.values(), cyclist_vclass=cyclist_vclass)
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


def compute_masked_belief_loss(
    belief_logits: torch.Tensor,
    belief_targets: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    pos_weight: float = 4.0,
) -> torch.Tensor:
    """Weighted BCE loss for sparse occluded-cyclist cells with optional step validity mask."""
    pw = torch.full(
        (belief_logits.shape[-1],),
        float(pos_weight),
        dtype=belief_logits.dtype,
        device=belief_logits.device,
    )
    loss_elem = F.binary_cross_entropy_with_logits(
        belief_logits,
        belief_targets,
        pos_weight=pw,
        reduction="none",
    )
    if valid_mask is None:
        return loss_elem.mean()
    w = valid_mask.to(dtype=loss_elem.dtype).unsqueeze(-1)
    denom = (w.sum() * float(loss_elem.shape[-1])).clamp_min(1.0)
    return (loss_elem * w).sum() / denom
