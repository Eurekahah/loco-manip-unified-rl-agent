# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""Blind stair training for the full AS2W-PiperX H85D435 platform.

The policy layout is unchanged from the flat H85D435 task. The stair task uses
a compact seven-step pyramid, a 0.12 m maximum riser, a fall-gated curriculum,
and a reduced reward set. The arm remains on its fixed IK anchor and has no
tracking reward.
"""

import math

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.assets.deeprobotics import AS2W_PIPERX_HEADMOUNT_H85D435_CFG
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.curriculum import (
    CurriculumCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.delayed_actions import (
    DelayedActionsCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.env_cfg import (
    AS2WPiperXFlatEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.rewards import (
    RewardsCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.stair_curriculum import (
    stair_terrain_levels_fall_gated,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.terminations import (
    TerminationsCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
    wheel_body_cfg,
    wheel_joint_cfg,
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
    _apply_h85d435_command_geometry,
)


_PROFILE = AS2W_PIPERX_PROFILE
_PLATFORM_WIDTH = 1.5
_STEP_WIDTH = 0.35
_BORDER_WIDTH = 1.0


def _pyramid_stairs(proportion: float, step_height_range: tuple[float, float], *, inverted: bool):
    cfg_cls = (
        terrain_gen.MeshInvertedPyramidStairsTerrainCfg
        if inverted
        else terrain_gen.MeshPyramidStairsTerrainCfg
    )
    return cfg_cls(
        proportion=proportion,
        size=(8.0, 8.0),
        step_height_range=step_height_range,
        step_width=_STEP_WIDTH,
        platform_width=_PLATFORM_WIDTH,
        border_width=_BORDER_WIDTH,
        holes=False,
    )


def _terrain_importer(
    flat: float,
    up: float,
    down: float,
    up_height: tuple[float, float],
    down_height: tuple[float, float],
    *,
    max_init_terrain_level: int = 0,
):
    sub_terrains = {}
    if flat > 0.0:
        sub_terrains["flat"] = terrain_gen.MeshPlaneTerrainCfg(proportion=flat, size=(8.0, 8.0))
    if down > 0.0:
        sub_terrains["pyramid_stairs"] = _pyramid_stairs(
            down,
            down_height,
            inverted=False,
        )
    if up > 0.0:
        sub_terrains["pyramid_stairs_inv"] = _pyramid_stairs(
            up,
            up_height,
            inverted=True,
        )
    generator = _stair_terrain_generator(sub_terrains)
    importer = _stair_terrain_importer(generator)
    importer.max_init_terrain_level = max_init_terrain_level
    return importer


@configclass
class H85D435StairSceneCfg(HeadMountSceneCfg):
    robot = AS2W_PIPERX_HEADMOUNT_H85D435_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    terrain = _terrain_importer(
        0.30,
        0.50,
        0.20,
        (0.04, 0.12),
        (0.04, 0.10),
    )


@configclass
class H85D435StairEasySceneCfg(H85D435StairSceneCfg):
    terrain = _terrain_importer(
        0.40,
        0.50,
        0.10,
        (0.03, 0.08),
        (0.03, 0.06),
    )


@configclass
class H85D435StairLongSceneCfg(H85D435StairSceneCfg):
    """Mixed refinement with an initial curriculum cap above level zero."""

    terrain = _terrain_importer(
        0.30,
        0.50,
        0.20,
        (0.04, 0.12),
        (0.04, 0.10),
        max_init_terrain_level=4,
    )


@configclass
class H85D435StairUpFocusSceneCfg(H85D435StairSceneCfg):
    terrain = _terrain_importer(
        0.20,
        0.80,
        0.00,
        (0.04, 0.10),
        (0.04, 0.08),
    )


def _foot_sensor_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("contact_forces", body_names=_PROFILE.foot_body_regex)


@configclass
class H85D435StairRewardsCfg(RewardsCfg):
    """Thirteen-term stair reward set with no arm tracking or duplicate anti-exploit terms."""

    is_terminated = RewTerm(func=mdp.is_terminated, weight=-5.0)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.35},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.15,
        params={"command_name": "base_velocity", "std": 0.3},
    )
    upward = None
    feet_contact_without_cmd = None

    body_height_tracking = None
    body_pitch_tracking = None
    body_roll_tracking = None
    stand_still_vel = None
    stand_still_wheel_vel = None
    hip_joint_pos_penalty = None
    thigh_joint_pos_penalty = None
    calf_joint_pos_penalty = None
    joint_mirror = None

    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(_PROFILE.joint_groups.legs))},
    )
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(_PROFILE.joint_groups.legs))},
    )
    joint_acc_wheel_l2 = None
    joint_power = None
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(_PROFILE.joint_groups.legs))},
    )

    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=r"^(?!.*_foot)(?!base_link$).*",
            ),
            "threshold": 1.0,
        },
    )
    undesired_base_link_contacts = None
    contact_forces = None

    feet_air_time = RewTerm(
        func=mdp.feet_air_time_capped,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": _foot_sensor_cfg(),
            "threshold": 0.15,
            "max_bonus": 0.10,
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-0.05,
        params={"sensor_cfg": _foot_sensor_cfg()},
    )
    feet_clearance = RewTerm(
        func=mdp.feet_clearance_above_stance,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": _foot_sensor_cfg(),
            "asset_cfg": wheel_body_cfg(),
            "min_clearance": 0.02,
            "max_clearance": 0.10,
            "speed_scale": 0.2,
        },
    )
    velocity_stall = RewTerm(
        func=mdp.velocity_stall,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "fraction": 0.5,
            "min_command": 0.1,
        },
    )
    wheel_spin_excess = RewTerm(
        func=mdp.wheel_spin_excess,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": wheel_joint_cfg(),
            "feet_cfg": wheel_body_cfg(),
            "wheel_radius": _PROFILE.wheel_radius,
            "speed_margin": 0.10,
            "slip_ratio": 0.80,
            "command_threshold": 0.05,
        },
    )


@configclass
class H85D435StairCurriculumCfg(CurriculumCfg):
    terrain_levels = CurrTerm(
        func=stair_terrain_levels_fall_gated,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "promotion_distance": 2.0,
            "demotion_fraction": 0.25,
            "max_demotion_distance": 1.0,
            "max_fall_rate": 0.02,
            "min_required_distance": 0.2,
        },
    )

    def __post_init__(self):
        self.base_velocity_lin_vel_x_s4 = None
        self.base_velocity_lin_vel_x_s5 = None
        self.base_velocity_lin_vel_x_s6 = None
        self.base_velocity_lin_vel_x_s7 = None
        self.body_pose_pitch_range_s3 = None
        self.body_pose_roll_range_s3 = None
        self.body_height_rew_s2 = None
        self.body_pitch_rew_s3 = None
        self.body_roll_rew_s3 = None
        self.ee_goal_stages = None
        self.disturbance_ramp = None
        self.standing_env_ratio_ramp = None
        self.stand_still_vel_ramp = None
        self.stand_still_wheel_vel_ramp = None


@configclass
class H85D435StairEasyCurriculumCfg(H85D435StairCurriculumCfg):
    terrain_levels = CurrTerm(
        func=stair_terrain_levels_fall_gated,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "promotion_distance": 1.6,
            "demotion_fraction": 0.25,
            "max_demotion_distance": 0.8,
            "max_fall_rate": 0.02,
            "min_required_distance": 0.2,
        },
    )


@configclass
class H85D435StairTerminationsCfg(TerminationsCfg):
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_PROFILE.body_groups.base),
            "threshold": 1.0,
        },
    )
    foot_penetration = DoneTerm(
        func=mdp.excessive_negative_foot_contact,
        params={
            "sensor_cfg": _foot_sensor_cfg(),
            "threshold": 1000.0,
        },
    )

    def __post_init__(self):
        self.root_height_below_minimum = None


@configclass
class _H85D435StairBaseEnvCfg(AS2WPiperXFlatEnvCfg):
    scene: H85D435StairSceneCfg = H85D435StairSceneCfg(num_envs=4096, env_spacing=2.5)
    actions: DelayedActionsCfg = DelayedActionsCfg()
    rewards: H85D435StairRewardsCfg = H85D435StairRewardsCfg()
    curriculum: H85D435StairCurriculumCfg = H85D435StairCurriculumCfg()
    terminations: H85D435StairTerminationsCfg = H85D435StairTerminationsCfg()
    events: H85D435EventCfg = H85D435EventCfg()

    def __post_init__(self):
        super().__post_init__()
        _apply_h85d435_command_geometry(self)

        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.resampling_time_range = (12.0, 15.0)

        default_height = _PROFILE.default_base_height
        self.commands.body_pose.height_range = (default_height, default_height)
        self.commands.body_pose.pitch_range = (0.0, 0.0)
        self.commands.body_pose.roll_range = (0.0, 0.0)
        self.commands.body_pose.rel_default_pose_envs = 0.0

        self.actions.joint_pos.delay_probability = 0.0
        self.actions.joint_vel.delay_probability = 0.0

        pose_range = self.events.randomize_reset_base.params["pose_range"]
        # The stair tile has a 1.5 m x 1.5 m center platform. The inherited
        # +-1.0 m reset range can place the robot outside the platform and on
        # a riser before the episode starts.
        pose_range["x"] = (0.0, 0.0)
        pose_range["y"] = (0.0, 0.0)
        pose_range["roll"] = (-0.05, 0.05)
        pose_range["pitch"] = (-0.05, 0.05)
        self.events.randomize_push_robot.params["velocity_range"] = {
            "x": (-0.4, 0.4),
            "y": (-0.2, 0.2),
            "yaw": (-0.15, 0.15),
        }
        self.events.randomize_apply_external_force_torque = None

        material = self.events.randomize_rigid_body_material.params
        material["static_friction_range"] = (0.35, 1.10)
        material["dynamic_friction_range"] = (0.30, 0.90)
        material["restitution_range"] = (0.0, 0.20)


@configclass
class AS2WPiperXH85D435StairEasyEnvCfg(_H85D435StairBaseEnvCfg):
    scene: H85D435StairEasySceneCfg = H85D435StairEasySceneCfg(num_envs=4096, env_spacing=2.5)
    curriculum: H85D435StairEasyCurriculumCfg = H85D435StairEasyCurriculumCfg()


@configclass
class AS2WPiperXH85D435StairEnvCfg(_H85D435StairBaseEnvCfg):
    pass


@configclass
class AS2WPiperXH85D435StairLongEnvCfg(_H85D435StairBaseEnvCfg):
    """Long mixed fine-tune with a warm-started curriculum."""

    scene: H85D435StairLongSceneCfg = H85D435StairLongSceneCfg(
        num_envs=4096, env_spacing=2.5
    )


@configclass
class AS2WPiperXH85D435StairUpFocusEnvCfg(_H85D435StairBaseEnvCfg):
    """Upstairs-focused continuation after the mixed Easy/Main stages."""

    scene: H85D435StairUpFocusSceneCfg = H85D435StairUpFocusSceneCfg(
        num_envs=4096, env_spacing=2.5
    )


@configclass
class AS2WPiperXH85D435StairEnvCfg_PLAY(AS2WPiperXH85D435StairEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.curriculum.terrain_levels = None
        self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.terrain_generator.difficulty_range = (1.0, 1.0)
        self.scene.terrain.max_init_terrain_level = None
        self.events.randomize_push_robot = None
        self.commands.base_velocity.ranges.lin_vel_x = (0.3, 0.3)


@configclass
class AS2WPiperXH85D435StairEnvCfg_PLAY_MID(AS2WPiperXH85D435StairEnvCfg_PLAY):
    """Evaluation at the Easy-stage convergence band (difficulty 0.4-0.5)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.difficulty_range = (0.4, 0.5)


def _keep_only_upstairs(cfg) -> None:
    generator = cfg.scene.terrain.terrain_generator
    upstairs = generator.sub_terrains["pyramid_stairs_inv"]
    upstairs.proportion = 1.0
    generator.sub_terrains = {"pyramid_stairs_inv": upstairs}


def _keep_only_downstairs(cfg) -> None:
    generator = cfg.scene.terrain.terrain_generator
    downstairs = generator.sub_terrains["pyramid_stairs"]
    downstairs.proportion = 1.0
    generator.sub_terrains = {"pyramid_stairs": downstairs}


@configclass
class AS2WPiperXH85D435StairEnvCfg_PLAY_UP_MID(AS2WPiperXH85D435StairEnvCfg_PLAY_MID):
    """Upstairs-only evaluation at difficulty 0.4-0.5."""

    def __post_init__(self):
        super().__post_init__()
        _keep_only_upstairs(self)


@configclass
class AS2WPiperXH85D435StairEnvCfg_PLAY_UP_HARD(AS2WPiperXH85D435StairEnvCfg_PLAY):
    """Upstairs-only evaluation at the maximum 0.12 m riser."""

    def __post_init__(self):
        super().__post_init__()
        _keep_only_upstairs(self)


@configclass
class AS2WPiperXH85D435StairEnvCfg_PLAY_DOWN_MID(AS2WPiperXH85D435StairEnvCfg_PLAY_MID):
    """Downstairs-only evaluation at difficulty 0.4-0.5."""

    def __post_init__(self):
        super().__post_init__()
        _keep_only_downstairs(self)


@configclass
class AS2WPiperXH85D435StairEnvCfg_PLAY_DOWN_HARD(AS2WPiperXH85D435StairEnvCfg_PLAY):
    """Downstairs-only evaluation at the maximum 0.10 m riser."""

    def __post_init__(self):
        super().__post_init__()
        _keep_only_downstairs(self)
