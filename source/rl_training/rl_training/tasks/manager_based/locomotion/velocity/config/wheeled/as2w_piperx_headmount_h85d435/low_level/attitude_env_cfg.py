# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""Full H85 platform attitude fine-tune on flat ground.

Training envelope:

* vx fixed to [-1, 1] m/s; no vx-widening curriculum;
* body height starts at the default standing height and opens to the profile
  range at 25k steps, matching the previous WBC curriculum;
* body pitch starts at 0 and opens to [-0.35, 0.35] rad at 50k steps;
* body roll stays 0 for the whole run;
* no ``upward`` reward;
* the original three EE-goal stages are inherited unchanged, including EE
  orientation; EE roll is independent of the body-roll command.

The original H85 task and the HeadMount runner stay untouched.
"""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.low_level.curriculum import (
    CurriculumCfg as HeadMountCurriculumCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.low_level.rewards import (
    RewardsCfg as HeadMountRewardsCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.profile import (
    AS2W_PIPERX_PROFILE,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.low_level.env_cfg import (
    AS2WPiperXH85D435FlatEnvCfg,
)


_PROFILE = AS2W_PIPERX_PROFILE


@configclass
class AttitudeCurriculumCfg(HeadMountCurriculumCfg):
    """Keep command-shaping curricula, but freeze speed and body attitude."""

    body_pose_roll_range_s3 = None
    base_velocity_lin_vel_x_s4 = None
    base_velocity_lin_vel_x_s5 = None
    base_velocity_lin_vel_x_s6 = None
    base_velocity_lin_vel_x_s7 = None

    body_pose_height_range_s2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.body_pose.height_range",
            "modify_fn": mdp.override_value,
            "modify_params": {"value": _PROFILE.base_height_range, "num_steps": 25000},
        },
    )


@configclass
class AttitudeRewardsCfg(HeadMountRewardsCfg):
    """Drop the uprightness reward that fights commanded pitch."""

    upward = None


@configclass
class AS2WPiperXH85D435AttitudeEnvCfg(AS2WPiperXH85D435FlatEnvCfg):
    """Flat-ground fine-tune with staged height/pitch, zero body roll and vx in [-1, 1]."""

    rewards: AttitudeRewardsCfg = AttitudeRewardsCfg()
    curriculum: AttitudeCurriculumCfg = AttitudeCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.body_pose.height_range = (_PROFILE.default_base_height, _PROFILE.default_base_height)
        self.commands.body_pose.pitch_range = (0.0, 0.0)
        self.commands.body_pose.roll_range = (0.0, 0.0)
        self.commands.body_pose.default_pitch = 0.0
        self.commands.body_pose.default_roll = 0.0


@configclass
class AS2WPiperXH85D435AttitudeEnvCfg_PLAY(AS2WPiperXH85D435AttitudeEnvCfg):
    """Evaluation profile at the final curriculum difficulty, without curriculum drift."""

    curriculum: object | None = None

    def __post_init__(self):
        super().__post_init__()

        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.body_pose.height_range = _PROFILE.base_height_range
        self.commands.body_pose.pitch_range = (-0.35, 0.35)
        self.commands.body_pose.roll_range = (0.0, 0.0)
        self.commands.ee_pose.ranges.p_l = _PROFILE.ee_workspace[0]
        self.commands.ee_pose.ranges.p_pitch = _PROFILE.ee_workspace[1]
        self.commands.ee_pose.ranges.p_yaw = _PROFILE.ee_workspace[2]
        self.commands.ee_pose.ranges.o_roll = (-math.pi / 8.0, math.pi / 8.0)
        self.commands.ee_pose.ranges.o_pitch = (-math.pi / 8.0, math.pi / 8.0)
        self.commands.ee_pose.ranges.o_yaw = (-math.pi, math.pi)
