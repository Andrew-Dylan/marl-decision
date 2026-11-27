"""PyTorch MARL algorithms (IPPO, MAPPO-MLP, MAPPO-GRU, MAPPO-EntityAttn-GRU) and M3/M4 stubs."""

from marl_decision.algos.buffer import RolloutBatch, RolloutBuffer, compute_step_safety_cost
from marl_decision.algos.config import SCHEMA_VERSION, AlgoConfig
from marl_decision.algos.networks import ActorCriticPolicy, EntityAttnEncoder, MLPEncoder
from marl_decision.algos.ppo import CheckpointPolicy, MAPPOTrainer
from marl_decision.algos.stubs import (
    BeliefModuleStub,
    LagrangianMultiplierStub,
    PreSamplingShieldStub,
    ensure_feasible_mask_np,
    ensure_feasible_mask_torch,
)

__all__ = [
    "SCHEMA_VERSION",
    "AlgoConfig",
    "ActorCriticPolicy",
    "EntityAttnEncoder",
    "MLPEncoder",
    "RolloutBatch",
    "RolloutBuffer",
    "compute_step_safety_cost",
    "MAPPOTrainer",
    "CheckpointPolicy",
    "BeliefModuleStub",
    "PreSamplingShieldStub",
    "LagrangianMultiplierStub",
    "ensure_feasible_mask_np",
    "ensure_feasible_mask_torch",
]
