"""AS2W-PiperX environment variants for SuperMimic training.

The flat task is the default.  The stair task reuses the existing stair
environment so the same world-model trainer can be evaluated on multi-terrain
velocity commands without duplicating the robot, observation, or reward code.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.env_cfg import (
    AS2WPiperXFlatEnvCfg,
    AS2WPiperXFlatEnvCfg_PLAY,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.stair_env_cfg import (
    AS2WPiperXStairEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.low_level.attitude_env_cfg import (
    AS2WPiperXH85D435AttitudeEnvCfg,
    AS2WPiperXH85D435AttitudeEnvCfg_PLAY,
)


@configclass
class AS2WPiperXSupermimicEnvCfg(AS2WPiperXFlatEnvCfg):
    """Flat-ground SuperMimic training task."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096
        self.episode_length_s = 20.0
        self.commands.base_velocity.resampling_time_range = (8.0, 12.0)
        # The SuperMimic world model iterates a 16-D leg/wheel action while the
        # policy has no direct arm action. Keep the arm at its default pose with
        # active PD torque instead of letting command-driven IK inject an
        # unobserved control channel into the learned dynamics.
        self.actions.ee_ik = mdp.HoldJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(AS2W_PIPERX_PROFILE.joint_groups.arm),
        )
        self.commands.ee_pose.resampling_time_range = (1.0e9, 1.0e9)
        self.curriculum.ee_goal_stages = None


@configclass
class AS2WPiperXSupermimicEnvCfg_PLAY(AS2WPiperXFlatEnvCfg_PLAY):
    """Play variant for visual inspection."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.actions.ee_ik = mdp.HoldJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(AS2W_PIPERX_PROFILE.joint_groups.arm),
        )
        self.commands.ee_pose.resampling_time_range = (1.0e9, 1.0e9)
        self.curriculum.ee_goal_stages = None


@configclass
class AS2WPiperXSupermimicStairEnvCfg(AS2WPiperXStairEnvCfg):
    """Stair / multi-terrain SuperMimic training task."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096
        self.actions.ee_ik = mdp.HoldJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(AS2W_PIPERX_PROFILE.joint_groups.arm),
        )
        self.commands.ee_pose.resampling_time_range = (1.0e9, 1.0e9)
        self.curriculum.ee_goal_stages = None


@configclass
class AS2WPiperXSupermimicH85D435EnvCfg(AS2WPiperXH85D435AttitudeEnvCfg):
    """H85D435 attitude task adapted to SuperMimic training."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096
        self.episode_length_s = 20.0
        self.commands.base_velocity.resampling_time_range = (8.0, 12.0)
        # Keep the arm at the same fixed IK target used by the PPO teacher.
        self.commands.ee_pose.resampling_time_range = (1.0e9, 1.0e9)
        self.curriculum.ee_goal_stages = None


@configclass
class AS2WPiperXSupermimicH85D435EnvCfg_PLAY(AS2WPiperXH85D435AttitudeEnvCfg_PLAY):
    """Play variant for the H85D435 SuperMimic task."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.commands.ee_pose.resampling_time_range = (1.0e9, 1.0e9)
        self.curriculum = None


@configclass
class AS2WPiperXSupermimicScratchEnvCfg(AS2WPiperXSupermimicH85D435EnvCfg):
    """Minimal-difficulty H85 task for no-prior SuperMimic training.

    The first curriculum stage only randomizes planar pose, yaw, and the vx
    command. Reset attitude, initial velocity, external force/torque, and push
    disturbances are disabled until velocity tracking is demonstrated.
    """

    def __post_init__(self):
        super().__post_init__()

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
                    "yaw": (-3.14, 3.14),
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

        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.body_pose.height_range = (
            AS2W_PIPERX_PROFILE.default_base_height,
            AS2W_PIPERX_PROFILE.default_base_height,
        )
        self.commands.body_pose.pitch_range = (0.0, 0.0)
        self.commands.body_pose.roll_range = (0.0, 0.0)
        # This first-stage protocol keeps reset, commands, posture, and rewards
        # fixed. Later stages must opt into one curriculum axis at a time.
        self.curriculum = None


@configclass
class AS2WPiperXSupermimicScratchEnvCfg_PLAY(
    AS2WPiperXSupermimicScratchEnvCfg
):
    """Four-environment playback variant with the scratch reset envelope."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.curriculum = None


@configclass
class AS2WPiperXSupermimicScratch3DEnvCfg(AS2WPiperXSupermimicScratchEnvCfg):
    """Scratch S2: direct 3-D body-velocity commands with the easy reset."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
