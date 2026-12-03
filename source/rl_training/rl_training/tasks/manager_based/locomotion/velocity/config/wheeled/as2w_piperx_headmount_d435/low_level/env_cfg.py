# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""HeadMount-D435 flat-ground environment.

Everything except the robot asset and the arm-base-dependent EE geometry is
inherited from the HeadMount task.  The 24 actuated joints, observation
dimensions, action dimensions, rewards and curriculum are untouched.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.assets.deeprobotics import AS2W_PIPERX_HEADMOUNT_D435_URDF_PATH
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.low_level.env_cfg import (
    AS2WPiperXFlatEnvCfg,
    AS2WPiperXFlatEnvCfg_PLAY,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.low_level.events import (
    EventCfg as HeadMountEventCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_d435.scene_cfg import (
    AS2WPiperXD435SceneCfg,
)


@configclass
class D435EventCfg(HeadMountEventCfg):
    """Keep the D435 parts at their authored mass/inertia/friction.

    The main randomization terms exclude ``d435_*`` links; a separate
    constant-range term then writes the milled-aluminium / polycarbonate
    friction values.  This keeps a checkpoint evaluation deterministic while
    leaving the rest of the robot's domain randomization unchanged.
    """

    randomize_rigid_body_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=r"^(?!d435_.*).*"),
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
            "asset_cfg": SceneEntityCfg("robot", body_names=r"^(?!.*base_link)(?!d435_.*).*"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    randomize_rigid_body_inertia = EventTerm(
        func=mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=r"^(?!d435_.*).*"),
            "inertia_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )
    fix_d435_aluminium_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=r"^d435_(head_adapter|bracket)_link$"),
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


def _apply_d435_command_geometry(cfg) -> None:
    """Shift EE command geometry with the arm base (0.20/0.145 -> 0.215/0.1475)."""
    cfg.commands.ee_pose.sampled_height = 0.5941
    cfg.commands.ee_pose.collision_lower_limits = [-0.535, -0.28, -0.6077]
    cfg.commands.ee_pose.collision_upper_limits = [0.125, 0.28, -0.0177]
    cfg.commands.ee_pose.urdf_path = AS2W_PIPERX_HEADMOUNT_D435_URDF_PATH


@configclass
class AS2WPiperXD435FlatEnvCfg(AS2WPiperXFlatEnvCfg):
    scene: AS2WPiperXD435SceneCfg = AS2WPiperXD435SceneCfg(num_envs=4096, env_spacing=2.5)
    events: D435EventCfg = D435EventCfg()

    def __post_init__(self):
        super().__post_init__()
        _apply_d435_command_geometry(self)


@configclass
class AS2WPiperXD435FlatEnvCfg_PLAY(AS2WPiperXFlatEnvCfg_PLAY):
    scene: AS2WPiperXD435SceneCfg = AS2WPiperXD435SceneCfg(num_envs=50, env_spacing=2.5)
    events: D435EventCfg = D435EventCfg()

    def __post_init__(self):
        super().__post_init__()
        _apply_d435_command_geometry(self)
