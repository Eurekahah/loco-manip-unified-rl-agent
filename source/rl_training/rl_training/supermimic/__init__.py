"""SuperMimic-style world-model training for the AS2W-PiperX velocity task.

The package is intentionally split into three layers:

* ``state`` / ``rewards`` / ``models`` / ``buffer`` are pure Torch and testable
  without Isaac Sim;
* ``env_adapter`` is the only module that knows about Isaac Lab;
* ``trainer`` implements the collect -> fit world model -> imagined BPTT loop.
"""

from .buffer import ReplayBuffer
from .models import Critic, HistoryActor, RunningNorm, WorldModel, normed_mlp
from .rewards import RewardWeights, termination_prob, velocity_reward
from .state import ContextLayout, StateLayout

__all__ = [
    "ContextLayout",
    "Critic",
    "HistoryActor",
    "ReplayBuffer",
    "RewardWeights",
    "RunningNorm",
    "StateLayout",
    "WorldModel",
    "normed_mlp",
    "termination_prob",
    "velocity_reward",
]
