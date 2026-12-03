# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""AS2W-PiperX HeadMount teleoperation environment.

This task uses the rigid ``AS2W_PiperX_HeadMount`` asset and its matching
history-adaptive low-level policy.  The 13-D high-level interface and camera
rig are shared with the regular AS2W teleop task.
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
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.low_level.env_cfg import (
    AS2WPiperXFlatEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.profile import (
    AS2W_PIPERX_PROFILE,
)


_PROFILE = AS2W_PIPERX_PROFILE

_LOW_LEVEL_TELEOP_POLICY = resolve_policy_path(
    "logs/rsl_rl/history_anchor_as2w_piperx_headmount/"
    "2026-11-29_22-21-37_headmount_rigid_20k_1460/"
    "exported_deploy/policy.pt",
    key="as2w_headmount_teleop_history",
)

_low_level_env_cfg = AS2WPiperXFlatEnvCfg()


@configclass
class AS2WPiperXHeadMountTeleopActionsCfg:
    """13-D high-level teleop actions for the rigid head-mounted robot."""

    pre_trained_pick_action = make_as2w_teleop_action_cfg(
        low_level_env_cfg=_low_level_env_cfg,
        profile=_PROFILE,
        policy_path=_LOW_LEVEL_TELEOP_POLICY,
    )

    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(_PROFILE.joint_groups.gripper),
        open_command_expr={"gripper_joint1": 0.05, "gripper_joint2": -0.05},
        close_command_expr={"gripper_joint1": 0.0, "gripper_joint2": 0.0},
    )


@configclass
class AS2WPiperXHeadMountTeleopEnvCfg(AS2WPiperXFlatEnvCfg):
    """Interactive teleoperation task for AS2W-PiperX-HeadMount."""

    actions: AS2WPiperXHeadMountTeleopActionsCfg = AS2WPiperXHeadMountTeleopActionsCfg()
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
