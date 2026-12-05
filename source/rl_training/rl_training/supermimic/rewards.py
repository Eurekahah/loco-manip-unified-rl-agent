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
    # atan2(||g_xy||, -g_z) is the tilt angle without the acos singularity at
    # upright. The official implementation scores tilt from gravity-z directly
    # and clamps acos inputs in its angle helpers; the wheel-legged
    # reproduction thresholds the cosine directly.
    gravity = s["gravity"]
    tilt = torch.atan2(
        torch.linalg.vector_norm(gravity[..., :2], dim=-1),
        -gravity[..., 2],
    )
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
    return sum(
        velocity_reward_components(
            state,
            next_state,
            action,
            prev_action,
            context,
            layout,
            context_layout,
            weights,
            step_dt,
            wheel_ids,
        ).values()
    )


def velocity_reward_components(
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
) -> dict[str, torch.Tensor]:
    """Return weighted per-step reward terms for diagnostics and logging."""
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

    return {
        "track_lin_vel_xy_exp": weights.track_lin_vel * track_lin * step_dt,
        "track_ang_vel_z_exp": weights.track_ang_vel * track_ang * step_dt,
        "upward": weights.upward * upright * step_dt,
        "body_height_tracking": weights.body_height * height * step_dt,
        "stand_still_vel": weights.stand_still_vel * stand_vel * step_dt,
        "stand_still_wheel_vel": weights.stand_still_wheel_vel * stand_wheel * step_dt,
        "joint_pos": weights.joint_pos * joint_pos * step_dt,
        "action_rate_l2": weights.action_rate * action_rate * step_dt,
        "joint_acc_l2": weights.joint_acc * joint_acc * step_dt,
    }


__all__ = [
    "RewardWeights",
    "termination_prob",
    "velocity_reward",
    "velocity_reward_components",
]
