"""State and observation layouts shared by collection and imagination.

The AS2W-PiperX deployment policy consumes ``policy_obs`` (83) plus a flattened
history window (10 x 70).  SuperMimic needs the same observations to be
reconstructible from a compact physical state, because the world model cannot
call Isaac Lab's observation manager during imagination.

Compact state (58 for the 24-DoF AS2W-PiperX):

    [base_lin_vel(3), base_ang_vel(3), projected_gravity(3),
     joint_pos_rel(24), joint_vel_rel(24), body_height(1)]

Command/context (67 by default):

    [base_velocity(3), body_pose(3), ee_goal(7), privileged(54)]

The policy observation and history are then pure functions of
``(state, context, previous_action)``.  This is what makes the imagined
rollout differentiable and keeps the deployment interface unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class StateLayout:
    """Slice layout for the compact physical state."""

    num_joints: int
    num_actions: int
    num_feet: int = 4

    @property
    def lin_vel(self) -> slice:
        return slice(0, 3)

    @property
    def ang_vel(self) -> slice:
        return slice(3, 6)

    @property
    def gravity(self) -> slice:
        return slice(6, 9)

    @property
    def joint_pos(self) -> slice:
        return slice(9, 9 + self.num_joints)

    @property
    def joint_vel(self) -> slice:
        return slice(9 + self.num_joints, 9 + 2 * self.num_joints)

    @property
    def body_height(self) -> slice:
        return slice(9 + 2 * self.num_joints, 10 + 2 * self.num_joints)

    @property
    def state_dim(self) -> int:
        return 10 + 2 * self.num_joints

    @property
    def history_step_dim(self) -> int:
        return 6 + 2 * self.num_joints + self.num_actions

    @property
    def policy_obs_dim(self) -> int:
        return 6 + 3 + 2 * self.num_joints + self.num_actions + 7 + 3

    def split(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        """Split ``(..., state_dim)`` into named tensors."""
        return {
            "lin_vel": state[..., self.lin_vel],
            "ang_vel": state[..., self.ang_vel],
            "gravity": state[..., self.gravity],
            "joint_pos": state[..., self.joint_pos],
            "joint_vel": state[..., self.joint_vel],
            "body_height": state[..., self.body_height],
        }

    def pack(
        self,
        lin_vel: torch.Tensor,
        ang_vel: torch.Tensor,
        gravity: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        body_height: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([lin_vel, ang_vel, gravity, joint_pos, joint_vel, body_height], dim=-1)

    def state_scales(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """Bryson-style scales used to balance the world-model loss."""
        scales = torch.cat(
            [
                torch.full((3,), 0.20),  # lin vel [m/s]
                torch.full((3,), 0.50),  # ang vel [rad/s]
                torch.full((3,), 0.05),  # projected gravity
                torch.full((self.num_joints,), 0.10),  # joint pos [rad]
                torch.full((self.num_joints,), 1.00),  # joint vel [rad/s]
                torch.full((1,), 0.02),  # body height [m]
            ]
        )
        return scales.to(device)


@dataclass(frozen=True)
class ContextLayout:
    """Slice layout for command and environment context."""

    sim_dim: int = 54

    @property
    def command(self) -> slice:
        return slice(0, 3)

    @property
    def body_pose(self) -> slice:
        return slice(3, 6)

    @property
    def ee_goal(self) -> slice:
        return slice(6, 13)

    @property
    def sim(self) -> slice:
        return slice(13, 13 + self.sim_dim)

    @property
    def context_dim(self) -> int:
        return 13 + self.sim_dim


def _zero_wheels(joint_pos: torch.Tensor, wheel_ids: Sequence[int] | None) -> torch.Tensor:
    if not wheel_ids:
        return joint_pos
    out = joint_pos.clone()
    out[..., list(wheel_ids)] = 0.0
    return out


def policy_obs_from_state(
    state: torch.Tensor,
    context: torch.Tensor,
    prev_action: torch.Tensor,
    layout: StateLayout,
    context_layout: ContextLayout,
    wheel_ids: Sequence[int] | None = None,
) -> torch.Tensor:
    """Reconstruct the 83-D policy observation without the observation manager."""
    s = layout.split(state)
    cmd = context[..., context_layout.command]
    body_pose = context[..., context_layout.body_pose]
    ee_goal = context[..., context_layout.ee_goal]
    joint_pos = _zero_wheels(s["joint_pos"], wheel_ids)
    return torch.cat(
        [
            s["ang_vel"] * 0.25,
            s["gravity"],
            cmd,
            joint_pos,
            s["joint_vel"] * 0.05,
            prev_action,
            ee_goal,
            body_pose,
        ],
        dim=-1,
    )


def history_step_from_state(
    state: torch.Tensor,
    prev_action: torch.Tensor,
    layout: StateLayout,
) -> torch.Tensor:
    """Reconstruct one 70-D adaptation-history frame."""
    s = layout.split(state)
    return torch.cat([s["ang_vel"], s["gravity"], s["joint_pos"], s["joint_vel"], prev_action], dim=-1)


def history_window_from_states(
    states: torch.Tensor,
    prev_actions: torch.Tensor,
    layout: StateLayout,
) -> torch.Tensor:
    """Build ``(B, H, history_step_dim)`` from a state/action window."""
    steps = [history_step_from_state(states[:, i], prev_actions[:, i], layout) for i in range(states.shape[1])]
    return torch.stack(steps, dim=1)


def sanitize_state(
    state: torch.Tensor,
    layout: StateLayout,
    joint_limits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Keep imagined states finite and inside broad physical bounds."""
    s = layout.split(state)
    lin_vel = torch.nan_to_num(s["lin_vel"], nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
    ang_vel = torch.nan_to_num(s["ang_vel"], nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
    gravity = torch.nan_to_num(s["gravity"], nan=0.0)
    norm = gravity.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(gravity)
    fallback[..., 2] = -1.0
    gravity = torch.where(norm > 1e-3, gravity / norm.clamp_min(1e-6), fallback)
    joint_pos = torch.nan_to_num(s["joint_pos"], nan=0.0).clamp(-10.0, 10.0)
    if joint_limits is not None:
        lo = joint_limits[..., 0]
        hi = joint_limits[..., 1]
        joint_pos = torch.maximum(torch.minimum(joint_pos, hi), lo)
    joint_vel = torch.nan_to_num(s["joint_vel"], nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
    body_height = torch.nan_to_num(s["body_height"], nan=0.0).clamp(0.0, 1.5)
    return layout.pack(lin_vel, ang_vel, gravity, joint_pos, joint_vel, body_height)


__all__ = [
    "ContextLayout",
    "StateLayout",
    "history_step_from_state",
    "history_window_from_states",
    "policy_obs_from_state",
    "sanitize_state",
]
