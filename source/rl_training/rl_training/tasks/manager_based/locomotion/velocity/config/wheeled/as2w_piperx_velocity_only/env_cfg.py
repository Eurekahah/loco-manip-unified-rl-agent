"""Shared velocity-only environment for the SuperMimic/PPO comparison."""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.profile import (
    AS2W_PIPERX_PROFILE,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.low_level.attitude_env_cfg import (
    AS2WPiperXH85D435AttitudeEnvCfg,
)

from .observations import VelocityOnlyObservationsCfg
from .rewards import VelocityOnlyRewardsCfg


_PROFILE = AS2W_PIPERX_PROFILE


@configclass
class AS2WPiperXVelocityOnlyEnvCfg(AS2WPiperXH85D435AttitudeEnvCfg):
    """Same robot/randomization, but only ``[vx, vy, wz]`` is commanded."""

    observations: VelocityOnlyObservationsCfg = VelocityOnlyObservationsCfg()
    rewards: VelocityOnlyRewardsCfg = VelocityOnlyRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 4096
        self.episode_length_s = 20.0
        self.curriculum = None

        # No push or reset external force. The remaining reset joint noise and
        # actuator/friction/mass/inertia/COM randomization match both tasks.
        self.events.randomize_apply_external_force_torque = None
        self.events.randomize_push_robot = None
        self.events.randomize_reset_base = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {
                    "x": (-1.0, 1.0),
                    "y": (-1.0, 1.0),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {
                    "x": (0.0, 0.0),
                    "y": (0.0, 0.0),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (0.0, 0.0),
                },
            },
        )

        # Exact 10% zero / 40% vx / 10% vy / 20% wz / 20% uniform 3-D mix.
        command = self.commands.base_velocity
        command.resampling_time_range = (8.0, 12.0)
        command.heading_command = False
        command.rel_standing_envs = 0.0
        command.rel_heading_envs = 0.0
        command.rel_zero_cmd_envs = 0.10
        command.rel_only_lin_x_envs = 0.40
        command.rel_only_lin_y_envs = 0.10
        command.rel_only_ang_z_envs = 0.20
        command.ranges.lin_vel_x = (-1.0, 1.0)
        command.ranges.lin_vel_y = (-1.0, 1.0)
        command.ranges.ang_vel_z = (-1.0, 1.0)

        # Body pose and EE goal are fixed. The pose command remains available
        # only to the joint-position reward gate; it is absent from actor input
        # and has no tracking reward.
        self.commands.body_pose.resampling_time_range = (1.0e9, 1.0e9)
        self.commands.body_pose.height_range = (
            _PROFILE.default_base_height,
            _PROFILE.default_base_height,
        )
        self.commands.body_pose.pitch_range = (0.0, 0.0)
        self.commands.body_pose.roll_range = (0.0, 0.0)
        self.commands.body_pose.default_height = _PROFILE.default_base_height
        self.commands.body_pose.default_pitch = 0.0
        self.commands.body_pose.default_roll = 0.0

        self.commands.ee_pose.resampling_time_range = (1.0e9, 1.0e9)
        self.commands.ee_pose.ranges.p_l = (
            _PROFILE.ee_anchor.p_l,
            _PROFILE.ee_anchor.p_l,
        )
        self.commands.ee_pose.ranges.p_pitch = (
            _PROFILE.ee_anchor.p_pitch,
            _PROFILE.ee_anchor.p_pitch,
        )
        self.commands.ee_pose.ranges.p_yaw = (
            _PROFILE.ee_anchor.p_yaw,
            _PROFILE.ee_anchor.p_yaw,
        )
        self.commands.ee_pose.ranges.o_roll = (0.0, 0.0)
        self.commands.ee_pose.ranges.o_pitch = (0.0, 0.0)
        self.commands.ee_pose.ranges.o_yaw = (0.0, 0.0)


@configclass
class AS2WPiperXVelocityOnlyEnvCfg_PLAY(AS2WPiperXVelocityOnlyEnvCfg):
    """Four-environment fixed-command playback/evaluation profile."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4


__all__ = [
    "AS2WPiperXVelocityOnlyEnvCfg",
    "AS2WPiperXVelocityOnlyEnvCfg_PLAY",
]
