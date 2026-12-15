"""Real-environment on-policy rollout storage for corrective fine-tuning.

The SuperMimic scratch learner optimizes a differentiable world model.  This
module stores simulator transitions and computes PPO quantities without
changing the ``HistoryActor`` observation/history interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def gaussian_log_prob(
    action: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Diagonal Gaussian log probability, ignoring deterministic dimensions."""
    if action.shape != mean.shape or action.shape[-1] != std.shape[-1]:
        raise ValueError(
            "action/mean/std dimensions must match: "
            f"{action.shape}, {mean.shape}, {std.shape}"
        )
    active = (std > 0.0).to(action.dtype)
    safe_std = std.clamp_min(1e-8)
    normalized = (action - mean) / safe_std
    elementwise = (
        -0.5 * normalized.square()
        - torch.log(safe_std)
        - 0.5 * math.log(2.0 * math.pi)
    )
    return (elementwise * active).sum(dim=-1)


def compute_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE for ``(time, env)`` tensors with per-env episode masks."""
    if rewards.shape != dones.shape or rewards.shape != values.shape:
        raise ValueError("rewards, dones, and values must have the same shape")
    if rewards.shape != next_values.shape:
        raise ValueError("next_values must match rewards shape")
    if rewards.ndim != 2:
        raise ValueError("GAE inputs must be (time, env)")

    masks = 1.0 - dones.to(rewards.dtype)
    advantages = torch.zeros_like(rewards)
    running = torch.zeros(
        rewards.shape[1], dtype=rewards.dtype, device=rewards.device
    )
    for step in reversed(range(rewards.shape[0])):
        delta = (
            rewards[step]
            + float(gamma) * masks[step] * next_values[step]
            - values[step]
        )
        running = (
            delta
            + float(gamma) * float(lam) * masks[step] * running
        )
        advantages[step] = running
    return advantages, advantages + values


@dataclass
class RealPPOBatch:
    """Flattened transitions and their sequence layout."""

    flat: dict[str, torch.Tensor]
    sequence: dict[str, torch.Tensor]


class RealPPORollout:
    """Preallocated ``(time, env, feature)`` storage for simulator PPO."""

    def __init__(
        self,
        steps: int,
        num_envs: int,
        device: str | torch.device,
        policy_obs_dim: int,
        history_dim: int,
        goal_dim: int,
        state_dim: int,
        context_dim: int,
        action_dim: int,
    ):
        self.steps = int(steps)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        if self.steps <= 0 or self.num_envs <= 0:
            raise ValueError("rollout steps and num_envs must be positive")
        shape = (self.steps, self.num_envs)
        self.policy_obs = torch.zeros(
            shape + (policy_obs_dim,), device=self.device
        )
        self.history = torch.zeros(shape + (history_dim,), device=self.device)
        self.goal = torch.zeros(shape + (goal_dim,), device=self.device)
        self.state = torch.zeros(shape + (state_dim,), device=self.device)
        self.next_state = torch.zeros(shape + (state_dim,), device=self.device)
        self.context = torch.zeros(shape + (context_dim,), device=self.device)
        self.next_context = torch.zeros(
            shape + (context_dim,), device=self.device
        )
        self.prev_action = torch.zeros(
            shape + (action_dim,), device=self.device
        )
        self.next_prev_action = torch.zeros(
            shape + (action_dim,), device=self.device
        )
        self.action = torch.zeros(shape + (action_dim,), device=self.device)
        self.exec_action = torch.zeros(
            shape + (action_dim,), device=self.device
        )
        self.log_prob = torch.zeros(shape, device=self.device)
        self.reward = torch.zeros(shape, device=self.device)
        self.done = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.ptr = 0

    @property
    def full(self) -> bool:
        return self.ptr >= self.steps

    def reset(self) -> None:
        self.ptr = 0

    def add(
        self,
        *,
        policy_obs: torch.Tensor,
        history: torch.Tensor,
        goal: torch.Tensor,
        state: torch.Tensor,
        next_state: torch.Tensor,
        context: torch.Tensor,
        next_context: torch.Tensor,
        prev_action: torch.Tensor,
        next_prev_action: torch.Tensor,
        action: torch.Tensor,
        exec_action: torch.Tensor,
        log_prob: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        if self.full:
            raise RuntimeError("real PPO rollout is already full")
        index = self.ptr
        self.policy_obs[index].copy_(policy_obs)
        self.history[index].copy_(history)
        self.goal[index].copy_(goal)
        self.state[index].copy_(state)
        self.next_state[index].copy_(next_state)
        self.context[index].copy_(context)
        self.next_context[index].copy_(next_context)
        self.prev_action[index].copy_(prev_action)
        self.next_prev_action[index].copy_(next_prev_action)
        self.action[index].copy_(action)
        self.exec_action[index].copy_(exec_action)
        self.log_prob[index].copy_(log_prob)
        self.reward[index].copy_(reward)
        self.done[index].copy_(done)
        self.ptr += 1

    def batch(self) -> RealPPOBatch:
        """Return copied sequence and flattened views of a full rollout."""
        if not self.full:
            raise RuntimeError(
                f"real PPO rollout has {self.ptr}/{self.steps} steps"
            )
        sequence = {
            "policy_obs": self.policy_obs,
            "history": self.history,
            "goal": self.goal,
            "state": self.state,
            "next_state": self.next_state,
            "context": self.context,
            "next_context": self.next_context,
            "prev_action": self.prev_action,
            "next_prev_action": self.next_prev_action,
            "action": self.action,
            "exec_action": self.exec_action,
            "log_prob": self.log_prob,
            "reward": self.reward,
            "done": self.done,
        }
        flat = {
            name: value.reshape(-1, *value.shape[2:])
            for name, value in sequence.items()
        }
        return RealPPOBatch(flat=flat, sequence=sequence)


__all__ = [
    "RealPPOBatch",
    "RealPPORollout",
    "compute_gae",
    "gaussian_log_prob",
]
