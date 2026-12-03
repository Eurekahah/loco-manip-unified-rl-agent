"""Differentiable velocity-control reward used during imagined rollouts.

The real environment sums 23 reward terms.  A world model can only evaluate
the subset that is observable from the compact state; contact, torque, and
terrain-ray terms are intentionally left to the simulator.  The task-critical
terms and the main regularizers are mirrored here:

* linear / yaw velocity tracking;
* upright and body-height tracking;
* stand-still velocity and wheel-speed penalties;
* action-rate and joint-acceleration smoothness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .state import ContextLayout, StateLayout


@dataclass(frozen=True)
class RewardWeights:
    track_lin_vel: float = 2.0
    track_ang_vel: float = 1.0
    upward: float = 0.08
    body_height: float = 0.001
    stand_still_vel: float = -0.2
    stand_still_wheel_vel: float = -5e-5
    joint_pos: float = -0.1
    action_rate: float = -0.01
    joint_acc: float = -2e-7

    def max_step_reward(self, step_dt: float) -> float:
        return step_dt * (
            self.track_lin_vel + self.track_ang_vel + self.upward + max(self.body_height, 0.0)
        )


def _track_lin_vel(command: torch.Tensor, lin_vel: torch.Tensor) -> torch.Tensor:
    error = (command[..., :2] - lin_vel[..., :2]).square().sum(dim=-1)
    return 0.5 * torch.exp(-error / 2.0) + 0.5 * torch.exp(-error / 0.1)


def _track_ang_vel(command: torch.Tensor, ang_vel: torch.Tensor) -> torch.Tensor:
    error = (command[..., 2] - ang_vel[..., 2]).square()
    return torch.exp(-error / 0.2)


def termination_prob(
    state: torch.Tensor,
    layout: StateLayout,
    tilt_limit: float = 0.8,
    min_height: float = 0.28,
    softness: float = 0.05,
) -> torch.Tensor:
    """Soft termination probability for imagined rollouts."""
    s = layout.split(state)
    gravity_z = (-s["gravity"][..., 2]).clamp(-1.0, 1.0)
    tilt = torch.acos(gravity_z)
    p_tilt = torch.sigmoid((tilt - tilt_limit) / softness)
    p_height = torch.sigmoid((min_height - s["body_height"].squeeze(-1)) / softness)
    return (p_tilt + p_height).clamp(0.0, 1.0)


def velocity_reward(
    state: torch.Tensor,
    next_state: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    context: torch.Tensor,
    layout: StateLayout,
    context_layout: ContextLayout,
    weights: RewardWeights,
    step_dt: float = 0.02,
    wheel_ids: Sequence[int] | None = None,
) -> torch.Tensor:
    """Per-step reward with the same semantics as the Isaac Lab task."""
    current = layout.split(state)
    nxt = layout.split(next_state)
    command = context[..., context_layout.command]
    body_pose = context[..., context_layout.body_pose]

    track_lin = _track_lin_vel(command, nxt["lin_vel"])
    track_ang = _track_ang_vel(command, nxt["ang_vel"])
    upright = (1.0 - nxt["gravity"][..., 2]).square()
    height = torch.exp(-(nxt["body_height"].squeeze(-1) - body_pose[..., 0]).square() / (2.0 * 0.04**2))

    stand_lin = (command[..., :2].norm(dim=-1) < 0.1).float()
    stand_yaw = (command[..., 2].abs() < 0.1).float()
    stand_vel = nxt["lin_vel"][..., :2].square().sum(dim=-1) * stand_lin
    stand_vel = stand_vel + nxt["ang_vel"][..., 2].square() * stand_yaw

    if wheel_ids:
        wheel_vel = nxt["joint_vel"][..., list(wheel_ids)]
        stand_wheel = wheel_vel.square().sum(dim=-1) * stand_lin
    else:
        stand_wheel = torch.zeros_like(stand_vel)

    action_rate = (action - prev_action).square().sum(dim=-1)
    joint_acc = ((nxt["joint_vel"] - current["joint_vel"]) / step_dt).square().sum(dim=-1)
    joint_pos = nxt["joint_pos"].square().sum(dim=-1) * stand_lin

    reward = (
        weights.track_lin_vel * track_lin
        + weights.track_ang_vel * track_ang
        + weights.upward * upright
        + weights.body_height * height
        + weights.stand_still_vel * stand_vel
        + weights.stand_still_wheel_vel * stand_wheel
        + weights.joint_pos * joint_pos
        + weights.action_rate * action_rate
        + weights.joint_acc * joint_acc
    )
    return reward * step_dt


__all__ = ["RewardWeights", "termination_prob", "velocity_reward"]
