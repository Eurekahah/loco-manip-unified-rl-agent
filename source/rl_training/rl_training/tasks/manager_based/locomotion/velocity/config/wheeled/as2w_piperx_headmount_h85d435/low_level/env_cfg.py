# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""Full AS2_H85_D435 platform flat-ground environment.

Everything except the robot asset and the arm-base-dependent EE geometry is
inherited from the HeadMount task.  The 24 actuated joints, observation
dimensions, action dimensions, rewards and curriculum are untouched.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.assets.deeprobotics import AS2W_PIPERX_HEADMOUNT_H85D435_URDF_PATH
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.low_level.env_cfg import (
    AS2WPiperXFlatEnvCfg,
    AS2WPiperXFlatEnvCfg_PLAY,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.low_level.events import (
    EventCfg as HeadMountEventCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.scene_cfg import (
    AS2WPiperXH85D435SceneCfg,
)


@configclass
class H85D435EventCfg(HeadMountEventCfg):
    """Keep the platform and D435 parts at their authored mass/inertia/friction.

    The platform is a 1.678 kg structural aluminium assembly; randomizing its
    mass independently would make the checkpoint evaluation meaningless.  The
    three new bodies therefore stay at their STEP-derived values, while the
    rest of the robot keeps the HeadMount domain randomization.
    """

    randomize_rigid_body_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=r"^(?!h85_platform_link$)(?!d435_.*).*"),
            "static_friction_range": (0.35, 1.5),
            "dynamic_friction_range": (0.35, 1.5),
            "restitution_range": (0.0, 0.7),
            "num_buckets": 1024,
        },
    )
    randomize_rigid_body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=r"^(?!.*base_link)(?!h85_platform_link$)(?!d435_.*).*"
            ),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    randomize_rigid_body_inertia = EventTerm(
        func=mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=r"^(?!h85_platform_link$)(?!d435_.*).*"
            ),
            "inertia_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )
    fix_h85_platform_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=r"^h85_platform_link$"),
            "static_friction_range": (0.60, 0.60),
            "dynamic_friction_range": (0.45, 0.45),
            "restitution_range": (0.05, 0.05),
            "num_buckets": 1,
        },
    )
    fix_d435_aluminium_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=r"^d435_bracket_link$"),
            "static_friction_range": (0.60, 0.60),
            "dynamic_friction_range": (0.45, 0.45),
            "restitution_range": (0.05, 0.05),
            "num_buckets": 1,
        },
    )
    fix_d435_camera_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=r"^d435_camera_link$"),
            "static_friction_range": (0.50, 0.50),
            "dynamic_friction_range": (0.40, 0.40),
            "restitution_range": (0.05, 0.05),
            "num_buckets": 1,
        },
    )


def _apply_h85d435_command_geometry(cfg) -> None:
    """Shift the EE command frame with the platform arm seat.

    HeadMount arm base: (0.20, 0, 0.145).
    H85D435 arm base:   (0.203, 0, 0.1793).
    The body is therefore 3 mm behind and 34.3 mm below the new arm base.
    ``sampled_height`` is measured from the standing root after the platform
    mass is added; it is kept in sync with the probe report.
    """
    cfg.commands.ee_pose.sampled_height = 0.6274
    cfg.commands.ee_pose.collision_lower_limits = [-0.523, -0.28, -0.6395]
    cfg.commands.ee_pose.collision_upper_limits = [0.137, 0.28, -0.0495]
    cfg.commands.ee_pose.urdf_path = AS2W_PIPERX_HEADMOUNT_H85D435_URDF_PATH


@configclass
class AS2WPiperXH85D435FlatEnvCfg(AS2WPiperXFlatEnvCfg):
    scene: AS2WPiperXH85D435SceneCfg = AS2WPiperXH85D435SceneCfg(num_envs=4096, env_spacing=2.5)
    events: H85D435EventCfg = H85D435EventCfg()

    def __post_init__(self):
        super().__post_init__()
        _apply_h85d435_command_geometry(self)


@configclass
class AS2WPiperXH85D435FlatEnvCfg_PLAY(AS2WPiperXFlatEnvCfg_PLAY):
    scene: AS2WPiperXH85D435SceneCfg = AS2WPiperXH85D435SceneCfg(num_envs=50, env_spacing=2.5)
    events: H85D435EventCfg = H85D435EventCfg()

    def __post_init__(self):
        super().__post_init__()
        _apply_h85d435_command_geometry(self)
