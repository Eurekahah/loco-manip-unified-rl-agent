# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""AS2W-PiperX H85D435 teleoperation environment.

The high-level 13-D interface, cameras, observations, and reset behavior are
shared with the existing AS2W teleop tasks. This task only swaps in the full
H85D435 asset, its command geometry, and the H85D435 attitude low-level policy.
"""

from __future__ import annotations

from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.highlevel.mdp as mdp
from rl_training.tasks.manager_based.locomotion.highlevel.config.as2w_piperx_teleop.env_cfg import (
    AS2WPiperXTeleopEventsCfg,
    AS2WPiperXTeleopObservationsCfg,
    AS2WPiperXTeleopRewardsCfg,
    AS2WPiperXTeleopTerminationsCfg,
    make_as2w_teleop_action_cfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.mdp.low_level_replay import (
    resolve_policy_path,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.profile import (
    AS2W_PIPERX_PROFILE,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.low_level.env_cfg import (
    AS2WPiperXH85D435FlatEnvCfg,
)


_PROFILE = AS2W_PIPERX_PROFILE

# Best H85D435 flat speed/attitude checkpoint exported with the history encoder.
# Override with RL_TRAINING_LOW_LEVEL_POLICY_AS2W_H85D435_TELEOP_HISTORY.
_LOW_LEVEL_TELEOP_POLICY = resolve_policy_path(
    "logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/"
    "2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/"
    "exported_deploy/policy.pt",
    key="as2w_h85d435_teleop_history",
)

_low_level_env_cfg = AS2WPiperXH85D435FlatEnvCfg()


def _make_h85d435_teleop_action_cfg() -> mdp.TeleopLLActionCfg:
    """Match the high-level command ranges to the attitude checkpoint training."""
    cfg = make_as2w_teleop_action_cfg(
        low_level_env_cfg=_low_level_env_cfg,
        profile=_PROFILE,
        policy_path=_LOW_LEVEL_TELEOP_POLICY,
    )
    ranges = cfg.low_level_command_ranges
    ranges.lin_vel_x = (-1.0, 1.0)
    ranges.lin_vel_y = (-1.0, 1.0)
    ranges.ang_vel_z = (-1.0, 1.0)
    ranges.target_height = _PROFILE.base_height_range
    ranges.target_pitch = (-0.35, 0.35)
    ranges.target_roll = (0.0, 0.0)
    return cfg


@configclass
class AS2WPiperXH85D435TeleopActionsCfg:
    """13-D teleop actions backed by the H85D435 attitude policy."""

    pre_trained_pick_action = _make_h85d435_teleop_action_cfg()

    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(_PROFILE.joint_groups.gripper),
        open_command_expr={"gripper_joint1": 0.05, "gripper_joint2": -0.05},
        close_command_expr={"gripper_joint1": 0.0, "gripper_joint2": 0.0},
    )


@configclass
class AS2WPiperXH85D435TeleopEnvCfg(AS2WPiperXH85D435FlatEnvCfg):
    """Interactive teleoperation task for the full AS2W-PiperX H85D435."""

    actions: AS2WPiperXH85D435TeleopActionsCfg = AS2WPiperXH85D435TeleopActionsCfg()
    observations: AS2WPiperXTeleopObservationsCfg = AS2WPiperXTeleopObservationsCfg()
    rewards: AS2WPiperXTeleopRewardsCfg = AS2WPiperXTeleopRewardsCfg()
    events: AS2WPiperXTeleopEventsCfg = AS2WPiperXTeleopEventsCfg()
    terminations: AS2WPiperXTeleopTerminationsCfg = AS2WPiperXTeleopTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 4
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
        self.curriculum = None
