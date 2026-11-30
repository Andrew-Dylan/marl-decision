"""PyTorch MARL algorithms (IPPO, MAPPO, EntityAttn-GRU, M3 Polar Belief, M4 Conformal Shield)."""

from marl_decision.algos.belief import (
    BeliefModule,
    compute_batch_belief_targets,
    compute_masked_belief_loss,
)
from marl_decision.algos.buffer import RolloutBatch, RolloutBuffer, compute_step_safety_cost
from marl_decision.algos.config import (
    COMPATIBLE_SCHEMA_VERSIONS,
    SCHEMA_VERSION,
    AlgoConfig,
)
from marl_decision.algos.networks import (
    ActorCriticPolicy,
    EntityAttnEncoder,
    MLPEncoder,
    ordered_shield_project_logits,
)
from marl_decision.algos.ppo import CheckpointPolicy, MAPPOTrainer
from marl_decision.algos.shield import LagrangianMultiplier, PreSamplingShield
from marl_decision.algos.stubs import (
    BeliefModuleStub,
    LagrangianMultiplierStub,
    PreSamplingShieldStub,
    ensure_feasible_mask_np,
    ensure_feasible_mask_torch,
)

__all__ = [
    "SCHEMA_VERSION",
    "COMPATIBLE_SCHEMA_VERSIONS",
    "AlgoConfig",
    "ActorCriticPolicy",
    "EntityAttnEncoder",
    "MLPEncoder",
    "ordered_shield_project_logits",
    "BeliefModule",
    "compute_batch_belief_targets",
    "compute_masked_belief_loss",
    "PreSamplingShield",
    "LagrangianMultiplier",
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
