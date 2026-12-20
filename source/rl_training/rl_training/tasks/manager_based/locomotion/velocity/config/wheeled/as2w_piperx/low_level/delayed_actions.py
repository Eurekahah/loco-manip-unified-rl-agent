# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""Action terms with one-step delay randomization for stair fine-tuning.

The deploy stack has a finite control-loop latency.  Training with an
occasional one-step delay at 50 Hz approximates the 20 ms latency used by the
blind stair-climbing literature and prevents high-frequency action chatter.
"""

from __future__ import annotations

import torch
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.envs.mdp.actions import JointVelocityAction, JointVelocityActionCfg
from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.actions import (
    ActionsCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
)


_PROFILE = AS2W_PIPERX_PROFILE


class _DelayedActionMixin:
    """Apply a fixed per-environment one-step action delay."""

    cfg: JointPositionActionCfg | JointVelocityActionCfg

    def _setup_delay(self) -> None:
        self._delay_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._needs_previous_fill = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._previous_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)

    def _apply_delay(self, actions: torch.Tensor) -> torch.Tensor:
        actions = actions.to(device=self.device)
        fill = self._needs_previous_fill
        if bool(fill.any()):
            self._previous_actions[fill] = actions[fill]
            self._needs_previous_fill[fill] = False
        effective = torch.where(self._delay_mask.unsqueeze(-1), self._previous_actions, actions)
        self._previous_actions.copy_(actions)
        return effective

    def reset(self, env_ids=None):
        result = super().reset(env_ids)
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        elif isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.numel() > 0:
            probability = float(getattr(self.cfg, "delay_probability", 0.0))
            self._delay_mask[ids] = torch.rand(ids.numel(), device=self.device) < probability
            self._needs_previous_fill[ids] = True
        return result

    @property
    def delay_mask(self) -> torch.Tensor:
        return self._delay_mask


class DelayedJointPositionAction(_DelayedActionMixin, JointPositionAction):
    """Joint-position action with optional one-step delay."""

    cfg: "DelayedJointPositionActionCfg"

    def __init__(self, cfg: "DelayedJointPositionActionCfg", env):
        super().__init__(cfg, env)
        self._setup_delay()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(self._apply_delay(actions))


class DelayedJointVelocityAction(_DelayedActionMixin, JointVelocityAction):
    """Joint-velocity action with optional one-step delay."""

    cfg: "DelayedJointVelocityActionCfg"

    def __init__(self, cfg: "DelayedJointVelocityActionCfg", env):
        super().__init__(cfg, env)
        self._setup_delay()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(self._apply_delay(actions))


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    delay_probability: float = 0.5


@configclass
class DelayedJointVelocityActionCfg(JointVelocityActionCfg):
    class_type: type = DelayedJointVelocityAction
    delay_probability: float = 0.5


def _leg_scale_dict() -> dict[str, float]:
    return {f".*_{kind}": float(scale) for kind, scale in _PROFILE.leg_action_scale}


@configclass
class DelayedActionsCfg(ActionsCfg):
    """AS2W actions with delayed leg-position and wheel-velocity terms."""

    joint_pos: DelayedJointPositionActionCfg = DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(_PROFILE.joint_groups.legs),
        scale=_leg_scale_dict(),
        use_default_offset=True,
        preserve_order=True,
        clip={".*": (-100.0, 100.0)},
        delay_probability=0.5,
    )

    joint_vel: DelayedJointVelocityActionCfg = DelayedJointVelocityActionCfg(
        asset_name="robot",
        joint_names=list(_PROFILE.joint_groups.wheels),
        scale=float(_PROFILE.wheel_action_scale),
        use_default_offset=True,
        preserve_order=True,
        clip={".*": (-100.0, 100.0)},
        delay_probability=0.5,
    )
