# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""No-stair rough-terrain training for the full AS2W-PiperX H85D435 platform.

The policy layout stays identical to the flat and stair tasks: policy 83,
history 700 and action 16.  The effective command space is
``[vx, vy, wz, height, pitch]`` with body roll fixed to zero.  Arm motion is a
command-driven IK disturbance: ``ee_pose`` samples reachable targets while the
IK action remains outside the policy action vector.
"""

import math

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.assets.deeprobotics import AS2W_PIPERX_HEADMOUNT_H85D435_CFG
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
    wheel_body_cfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.stair_scene_cfg import (
    _stair_terrain_generator,
    _stair_terrain_importer,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.scene_cfg import (
    AS2WPiperXSceneCfg as HeadMountSceneCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.low_level.env_cfg import (
    H85D435EventCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.low_level.stair_env_cfg import (
    H85D435StairCurriculumCfg,
    H85D435StairRewardsCfg,
    H85D435StairTerminationsCfg,
    _H85D435StairBaseEnvCfg,
    _pyramid_stairs,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.stair_curriculum import (
    disturbance_levels_fall_gated,
)


_PROFILE = AS2W_PIPERX_PROFILE

_VELOCITY_STAGE_1 = {
    "lin_vel_x": (0.0, 0.5),
    "lin_vel_y": (-0.15, 0.15),
    "ang_vel_z": (-0.25, 0.25),
}
_VELOCITY_STAGE_2 = {
    "lin_vel_x": (-0.3, 0.8),
    "lin_vel_y": (-0.35, 0.35),
    "ang_vel_z": (-0.55, 0.55),
}
_VELOCITY_STAGE_3 = {
    "lin_vel_x": (-0.6, 1.0),
    "lin_vel_y": (-0.45, 0.45),
    "ang_vel_z": (-0.75, 0.75),
}

_BODY_STAGE_1 = {
    "height_range": (0.40, 0.445),
    "pitch_range": (-0.10, 0.10),
    "roll_range": (0.0, 0.0),
}
_BODY_STAGE_2 = {
    "height_range": (0.35, 0.45),
    "pitch_range": (-0.22, 0.22),
    "roll_range": (0.0, 0.0),
}
_BODY_STAGE_3 = {
    "height_range": _PROFILE.base_height_range,
    "pitch_range": (-0.30, 0.30),
    "roll_range": (0.0, 0.0),
}

_EE_STAGE_1 = {
    "p_l": (0.40, 0.47),
    "p_pitch": (-0.30, 0.02),
    "p_yaw": (-0.35, 0.35),
    "o_roll": (-0.10, 0.10),
    "o_pitch": (-0.10, 0.10),
    "o_yaw": (-0.60, 0.60),
    "T_traj": (1.5, 3.0),
}
_EE_STAGE_2 = {
    "p_l": (0.34, 0.50),
    "p_pitch": (-0.55, 0.15),
    "p_yaw": (-0.85, 0.85),
    "o_roll": (-math.pi / 8.0, math.pi / 8.0),
    "o_pitch": (-math.pi / 8.0, math.pi / 8.0),
    "o_yaw": (-0.80, 0.80),
    "T_traj": (1.0, 2.0),
}
_EE_STAGE_3 = {
    "p_l": _PROFILE.ee_workspace[0],
    "p_pitch": _PROFILE.ee_workspace[1],
    "p_yaw": _PROFILE.ee_workspace[2],
    "o_roll": (-math.pi / 8.0, math.pi / 8.0),
    "o_pitch": (-math.pi / 8.0, math.pi / 8.0),
    "o_yaw": (-math.pi, math.pi),
    "T_traj": (0.6, 1.5),
}


def _rough_terrain_importer(
    *,
    flat: float,
    rough: float,
    up: float,
    down: float,
    rough_noise: tuple[float, float],
    rough_step: float,
    slope_range: tuple[float, float],
    boxes: float = 0.0,
    box_height: tuple[float, float] = (0.03, 0.10),
    max_init_terrain_level: int = 1,
):
    sub_terrains = {
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=flat, size=(8.0, 8.0)),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=rough,
            noise_range=rough_noise,
            noise_step=rough_step,
            border_width=0.25,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=up,
            slope_range=slope_range,
            platform_width=2.0,
            border_width=0.25,
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=down,
            slope_range=slope_range,
            platform_width=2.0,
            border_width=0.25,
        ),
    }
    if boxes > 0.0:
        sub_terrains["boxes"] = terrain_gen.MeshRandomGridTerrainCfg(
            proportion=boxes,
            grid_width=0.45,
            grid_height_range=box_height,
            platform_width=2.0,
        )
    generator = _stair_terrain_generator(sub_terrains)
    importer = _stair_terrain_importer(generator)
    importer.max_init_terrain_level = max_init_terrain_level
    return importer


def _hybrid_stair_terrain_importer():
    """Mixed stairs/rough/slope terrain for the hybrid retrain."""
    sub_terrains = {
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.15, size=(8.0, 8.0)),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.25,
            noise_range=(0.01, 0.05),
            noise_step=0.01,
            border_width=0.25,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, 0.40),
            platform_width=2.0,
            border_width=0.25,
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, 0.40),
            platform_width=2.0,
            border_width=0.25,
        ),
        "pyramid_stairs_inv": _pyramid_stairs(
            0.20,
            (0.03, 0.08),
            inverted=True,
        ),
        "pyramid_stairs": _pyramid_stairs(
            0.20,
            (0.03, 0.07),
            inverted=False,
        ),
    }
    generator = _stair_terrain_generator(sub_terrains)
    importer = _stair_terrain_importer(generator)
    importer.max_init_terrain_level = 4
    return importer


@configclass
class H85D435RoughSceneCfg(HeadMountSceneCfg):
    robot = AS2W_PIPERX_HEADMOUNT_H85D435_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    terrain = _rough_terrain_importer(
        flat=0.10,
        rough=0.40,
        up=0.25,
        down=0.25,
        rough_noise=(0.01, 0.05),
        rough_step=0.01,
        slope_range=(0.0, 0.4),
        max_init_terrain_level=1,
    )


@configclass
class H85D435RoughEasySceneCfg(H85D435RoughSceneCfg):
    terrain = _rough_terrain_importer(
        flat=0.15,
        rough=0.45,
        up=0.20,
        down=0.20,
        rough_noise=(0.01, 0.035),
        rough_step=0.01,
        slope_range=(0.0, 0.25),
        max_init_terrain_level=0,
    )


@configclass
class H85D435RoughHardSceneCfg(H85D435RoughSceneCfg):
    terrain = _rough_terrain_importer(
        flat=0.15,
        rough=0.35,
        up=0.20,
        down=0.20,
        rough_noise=(0.02, 0.08),
        rough_step=0.01,
        slope_range=(0.0, 0.4),
        boxes=0.10,
        box_height=(0.03, 0.10),
        max_init_terrain_level=2,
    )


@configclass
class H85D435HybridTerrainSceneCfg(H85D435RoughSceneCfg):
    terrain = _hybrid_stair_terrain_importer()


@configclass
class H85D435RoughRewardsCfg(H85D435StairRewardsCfg):
    """Stair-proven compact rewards with body tracking and no EE tracking terms."""

    body_height_tracking = RewTerm(
        func=mdp.body_height_tracking,
        weight=0.5,
        params={
            "command_name": "body_pose",
            "std": 0.04,
            "asset_cfg": SceneEntityCfg("robot"),
            "feet_cfg": wheel_body_cfg(),
            "feet_radius": _PROFILE.wheel_radius,
        },
    )
    body_pitch_tracking = RewTerm(
        func=mdp.body_pitch_tracking,
        weight=0.4,
        params={"command_name": "body_pose", "std": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )
    body_roll_tracking = RewTerm(
        func=mdp.body_roll_tracking,
        weight=0.2,
        params={"command_name": "body_pose", "std": 0.04, "asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class H85D435RoughRetrainRewardsCfg(H85D435RoughRewardsCfg):
    """Rough rewards with the first isolated yaw-weight correction."""

    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.5,
        params={"command_name": "base_velocity", "std": 0.3},
    )


@configclass
class H85D435RoughCurriculumCfg(H85D435StairCurriculumCfg):
    base_velocity_stages = CurrTerm(
        func=mdp.apply_range_stages,
        params={
            "command_name": "base_velocity",
            "stages": [
                {"num_steps": 24_000, "ranges": _VELOCITY_STAGE_2},
                {"num_steps": 96_000, "ranges": _VELOCITY_STAGE_3},
            ],
        },
    )
    body_pose_stages = CurrTerm(
        func=mdp.apply_body_pose_stages,
        params={
            "command_name": "body_pose",
            "stages": [
                {"num_steps": 24_000, "ranges": _BODY_STAGE_2},
                {"num_steps": 96_000, "ranges": _BODY_STAGE_3},
            ],
        },
    )

    def __post_init__(self):
        super().__post_init__()
        self.ee_goal_stages = CurrTerm(
            func=mdp.apply_range_stages,
            params={
                "command_name": "ee_pose",
                "stages": [
                    {"num_steps": 24_000, "ranges": _EE_STAGE_2},
                    {"num_steps": 96_000, "ranges": _EE_STAGE_3},
                ],
            },
        )
        self.disturbance_ramp = CurrTerm(
            func=mdp.apply_event_scale,
            params={
                "num_steps": 96_000,
                "start_scale": 0.2,
                "spec": [
                    {
                        "term": "randomize_push_robot",
                        "param": "velocity_range",
                        "base": {"x": (-0.6, 0.6), "y": (-0.3, 0.3), "yaw": (-0.25, 0.25)},
                    }
                ],
            },
        )
        self.standing_env_ratio_ramp = CurrTerm(
            func=mdp.ramp_command_param,
            params={
                "term_name": "base_velocity",
                "param": "rel_standing_envs",
                "start": 0.05,
                "end": 0.10,
                "num_steps": 96_000,
            },
        )


@configclass
class H85D435RoughRetrainCurriculumCfg(H85D435RoughCurriculumCfg):
    """Fall-gated terrain plus fall-rate-gated push disturbance."""

    disturbance_levels_fall_gated = CurrTerm(
        func=disturbance_levels_fall_gated,
        params={
            "initial_scale": 0.20,
            "min_scale": 0.10,
            "max_scale": 1.00,
            "window_episodes": 200,
            "window_steps": 4000,
            "target_fall_rate_low": 0.01,
            "target_fall_rate_high": 0.03,
            "increase_step": 0.02,
            "decrease_factor": 0.85,
            "cooldown_steps": 1500,
            "min_mean_distance": 0.5,
            "min_command_speed": 0.1,
            "spec": [
                {
                    "term": "randomize_push_robot",
                    "param": "velocity_range",
                    "base": {"x": (-0.6, 0.6), "y": (-0.3, 0.3), "yaw": (-0.25, 0.25)},
                }
            ],
        },
    )

    def __post_init__(self):
        super().__post_init__()
        self.disturbance_ramp = None
        self.standing_env_ratio_ramp = None


def _set_command_ranges(cfg, velocity: dict, body: dict, ee: dict) -> None:
    cfg.commands.base_velocity.ranges.lin_vel_x = velocity["lin_vel_x"]
    cfg.commands.base_velocity.ranges.lin_vel_y = velocity["lin_vel_y"]
    cfg.commands.base_velocity.ranges.ang_vel_z = velocity["ang_vel_z"]
    cfg.commands.body_pose.height_range = body["height_range"]
    cfg.commands.body_pose.pitch_range = body["pitch_range"]
    cfg.commands.body_pose.roll_range = body["roll_range"]
    for name, value in ee.items():
        setattr(cfg.commands.ee_pose.ranges, name, value)


def _enable_axis_command_sampling(cfg) -> None:
    """Enable teleoperation-style pure-axis command sampling.

    The special samples use the ranges captured when the command manager is
    created, so callers must set the final velocity ranges before env creation.
    ``rel_standing_envs`` is disabled to avoid stacking zero sampling with
    ``rel_zero_cmd_envs`` and changing the intended distribution.
    """
    velocity_cfg = cfg.commands.base_velocity
    velocity_cfg.rel_zero_cmd_envs = 0.20
    velocity_cfg.rel_only_lin_x_envs = 0.15
    velocity_cfg.rel_only_lin_y_envs = 0.15
    velocity_cfg.rel_only_ang_z_envs = 0.15
    velocity_cfg.rel_standing_envs = 0.0
    cfg.curriculum.standing_env_ratio_ramp = None


def _configure_retrain_commands(cfg, *, pure_axis_sampling: bool) -> None:
    """Use the flat model's full command space from the first rough step."""
    _set_command_ranges(cfg, _VELOCITY_STAGE_3, _BODY_STAGE_3, _EE_STAGE_3)
    cfg.curriculum.base_velocity_stages = None
    cfg.curriculum.body_pose_stages = None
    cfg.curriculum.ee_goal_stages = None
    cfg.curriculum.standing_env_ratio_ramp = None
    cfg.commands.body_pose.rel_default_pose_envs = 0.10

    velocity_cfg = cfg.commands.base_velocity
    velocity_cfg.rel_zero_cmd_envs = 0.10 if pure_axis_sampling else 0.0
    velocity_cfg.rel_only_lin_x_envs = 0.10 if pure_axis_sampling else 0.0
    velocity_cfg.rel_only_lin_y_envs = 0.10 if pure_axis_sampling else 0.0
    velocity_cfg.rel_only_ang_z_envs = 0.10 if pure_axis_sampling else 0.0
    velocity_cfg.rel_standing_envs = 0.0 if pure_axis_sampling else 0.10


@configclass
class _H85D435RoughBaseEnvCfg(_H85D435StairBaseEnvCfg):
    scene: H85D435RoughSceneCfg = H85D435RoughSceneCfg(num_envs=4096, env_spacing=2.5)
    rewards: H85D435RoughRewardsCfg = H85D435RoughRewardsCfg()
    curriculum: H85D435RoughCurriculumCfg = H85D435RoughCurriculumCfg()
    terminations: H85D435StairTerminationsCfg = H85D435StairTerminationsCfg()
    events: H85D435EventCfg = H85D435EventCfg()

    def __post_init__(self):
        super().__post_init__()
        _set_command_ranges(self, _VELOCITY_STAGE_1, _BODY_STAGE_1, _EE_STAGE_1)

        self.commands.base_velocity.resampling_time_range = (8.0, 12.0)
        self.commands.base_velocity.rel_standing_envs = 0.05
        self.commands.body_pose.resampling_time_range = (5.0, 8.0)
        self.commands.body_pose.rel_default_pose_envs = 0.10
        self.commands.ee_pose.resampling_time_range = (3.0, 5.0)
        self.commands.ee_pose.target_blend_pos = 1.0
        self.commands.ee_pose.target_blend_orn = 1.0

        pose_range = self.events.randomize_reset_base.params["pose_range"]
        pose_range["x"] = (-0.8, 0.8)
        pose_range["y"] = (-0.8, 0.8)
        pose_range["roll"] = (-0.10, 0.10)
        pose_range["pitch"] = (-0.10, 0.10)
        self.events.randomize_push_robot.params["velocity_range"] = {
            "x": (-0.6, 0.6),
            "y": (-0.3, 0.3),
            "yaw": (-0.25, 0.25),
        }
        self.events.randomize_apply_external_force_torque = None

        material = self.events.randomize_rigid_body_material.params
        material["static_friction_range"] = (0.35, 1.10)
        material["dynamic_friction_range"] = (0.30, 0.90)
        material["restitution_range"] = (0.0, 0.20)


@configclass
class AS2WPiperXH85D435RoughEasyEnvCfg(_H85D435RoughBaseEnvCfg):
    scene: H85D435RoughEasySceneCfg = H85D435RoughEasySceneCfg(
        num_envs=4096, env_spacing=2.5
    )


@configclass
class AS2WPiperXH85D435RoughEnvCfg(_H85D435RoughBaseEnvCfg):
    pass


@configclass
class AS2WPiperXH85D435RoughHardEnvCfg(_H85D435RoughBaseEnvCfg):
    scene: H85D435RoughHardSceneCfg = H85D435RoughHardSceneCfg(
        num_envs=4096, env_spacing=2.5
    )

    def __post_init__(self):
        super().__post_init__()
        _set_command_ranges(self, _VELOCITY_STAGE_3, _BODY_STAGE_3, _EE_STAGE_3)
        self.curriculum.base_velocity_stages = None
        self.curriculum.body_pose_stages = None
        self.curriculum.ee_goal_stages = None
        self.curriculum.disturbance_ramp = None
        self.curriculum.standing_env_ratio_ramp = None
        self.commands.base_velocity.rel_standing_envs = 0.10


@configclass
class AS2WPiperXH85D435RoughAxisEnvCfg(AS2WPiperXH85D435RoughEnvCfg):
    """Pure-axis command fine-tune on the main rough terrain.

    This is a focused fine-tune from the Main checkpoint.  Velocity, body pose,
    and EE ranges start at their final curriculum values so the special command
    categories do not silently sample from the easier Stage 1 ranges.
    """

    def __post_init__(self):
        super().__post_init__()
        _set_command_ranges(self, _VELOCITY_STAGE_3, _BODY_STAGE_3, _EE_STAGE_3)
        self.curriculum.base_velocity_stages = None
        self.curriculum.body_pose_stages = None
        self.curriculum.ee_goal_stages = None
        _enable_axis_command_sampling(self)


@configclass
class AS2WPiperXH85D435RoughHardAxisEnvCfg(AS2WPiperXH85D435RoughHardEnvCfg):
    """Pure-axis command hardening on the maximum-difficulty rough terrain."""

    def __post_init__(self):
        super().__post_init__()
        _enable_axis_command_sampling(self)


@configclass
class _H85D435RoughRetrainBaseEnvCfg(_H85D435RoughBaseEnvCfg):
    """Common retrain configuration starting from the flat attitude model."""

    rewards: H85D435RoughRetrainRewardsCfg = H85D435RoughRetrainRewardsCfg()
    curriculum: H85D435RoughRetrainCurriculumCfg = H85D435RoughRetrainCurriculumCfg()
    initial_terrain_level: int | None = None


@configclass
class AS2WPiperXH85D435RoughRetrainEasyEnvCfg(_H85D435RoughRetrainBaseEnvCfg):
    scene: H85D435RoughEasySceneCfg = H85D435RoughEasySceneCfg(
        num_envs=4096, env_spacing=2.5
    )

    def __post_init__(self):
        super().__post_init__()
        _configure_retrain_commands(self, pure_axis_sampling=False)


@configclass
class AS2WPiperXH85D435RoughRetrainEnvCfg(_H85D435RoughRetrainBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_retrain_commands(self, pure_axis_sampling=True)


@configclass
class AS2WPiperXH85D435RoughRetrainHardEnvCfg(_H85D435RoughRetrainBaseEnvCfg):
    scene: H85D435RoughHardSceneCfg = H85D435RoughHardSceneCfg(
        num_envs=4096, env_spacing=2.5
    )
    initial_terrain_level: int | None = 6

    def __post_init__(self):
        super().__post_init__()
        _configure_retrain_commands(self, pure_axis_sampling=True)
        self.curriculum.disturbance_levels_fall_gated.params["initial_scale"] = 1.0


@configclass
class AS2WPiperXH85D435RoughRetrainMainContinuationEnvCfg(
    AS2WPiperXH85D435RoughRetrainEnvCfg
):
    """Emergency continuation with the Main curriculum state reconstructed."""

    initial_terrain_level: int | None = 6

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.disturbance_levels_fall_gated.params["initial_scale"] = 1.0


@configclass
class AS2WPiperXH85D435RoughRetrainHybridStairsEnvCfg(
    _H85D435RoughRetrainBaseEnvCfg
):
    """Hybrid terrain with centered spawns and simplified vx-only stairs."""

    scene: H85D435HybridTerrainSceneCfg = H85D435HybridTerrainSceneCfg(
        num_envs=4096, env_spacing=2.5
    )
    initial_terrain_level: int | None = None

    def __post_init__(self):
        super().__post_init__()
        _configure_retrain_commands(self, pure_axis_sampling=True)
        stair_names = ("pyramid_stairs", "pyramid_stairs_inv")
        self.commands.base_velocity.stair_terrain_names = stair_names
        self.commands.base_velocity.stair_lin_vel_x_range = (0.2, 0.4)
        self.commands.body_pose.stair_terrain_names = stair_names
        self.commands.body_pose.stair_height = _PROFILE.default_base_height
        self.commands.body_pose.stair_pitch = 0.0
        self.commands.body_pose.stair_roll = 0.0
        self.commands.ee_pose.stair_terrain_names = stair_names
        self.curriculum.disturbance_levels_fall_gated.params["initial_scale"] = 1.0
        # Stair platforms are only 1.5 m wide. Keep every hybrid environment on
        # its generated tile center instead of inheriting the rough +-0.8 m spawn.
        pose_range = self.events.randomize_reset_base.params["pose_range"]
        pose_range["x"] = (0.0, 0.0)
        pose_range["y"] = (0.0, 0.0)
        pose_range["roll"] = (-0.05, 0.05)
        pose_range["pitch"] = (-0.05, 0.05)


def _configure_play(cfg, difficulty_range: tuple[float, float]) -> None:
    cfg.curriculum.terrain_levels = None
    cfg.curriculum.base_velocity_stages = None
    cfg.curriculum.body_pose_stages = None
    cfg.curriculum.ee_goal_stages = None
    cfg.curriculum.disturbance_ramp = None
    cfg.curriculum.standing_env_ratio_ramp = None
    cfg.scene.terrain.terrain_generator.curriculum = False
    cfg.scene.terrain.terrain_generator.difficulty_range = difficulty_range
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.events.randomize_push_robot = None
    cfg.events.randomize_apply_external_force_torque = None
    _set_command_ranges(cfg, _VELOCITY_STAGE_3, _BODY_STAGE_3, _EE_STAGE_3)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.3, 0.3)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands.base_velocity.rel_standing_envs = 0.0


@configclass
class AS2WPiperXH85D435RoughEnvCfg_PLAY(AS2WPiperXH85D435RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_play(self, (0.4, 0.6))


@configclass
class AS2WPiperXH85D435RoughHardEnvCfg_PLAY(AS2WPiperXH85D435RoughHardEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_play(self, (1.0, 1.0))
