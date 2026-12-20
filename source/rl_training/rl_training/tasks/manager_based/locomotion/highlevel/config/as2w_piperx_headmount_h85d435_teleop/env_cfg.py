# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""AS2W-PiperX H85D435 teleoperation environments.

The high-level 13-D interface, cameras, observations, reset behavior, and
low-level observation/action layout are shared by every H85D435 policy.  The
model variants therefore only change:

* the exported low-level checkpoint;
* the generated terrain;
* the command ranges enforced before the low-level policy.

This keeps one teleoperation implementation while making the runtime envelope
match each training task.
"""

from __future__ import annotations

import copy

from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.highlevel.mdp as mdp
from rl_training.assets.deeprobotics import AS2W_PIPERX_HEADMOUNT_H85D435_CFG
from rl_training.tasks.manager_based.locomotion.highlevel.config.as2w_piperx_teleop.env_cfg import (
    AS2WPiperXTeleopEventsCfg,
    AS2WPiperXTeleopObservationsCfg,
    AS2WPiperXTeleopRewardsCfg,
    AS2WPiperXTeleopTerminationsCfg,
    make_as2w_teleop_action_cfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.as2w_piperx_headmount_h85d435_teleop.model_profiles import (
    LEGACY_POLICY_ENV_KEY,
    MODEL_PROFILES,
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
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.low_level.rough_env_cfg import (
    H85D435RoughHardSceneCfg,
    H85D435RoughSceneCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.low_level.stair_env_cfg import (
    H85D435StairSceneCfg,
)


_PROFILE = AS2W_PIPERX_PROFILE

# Model-specific deployment exports.  All four use the same history layout:
# policy_obs 83, history 10 x 70, action 16 (12 legs + 4 wheels + 0 IK).
_ATTITUDE_LOW_LEVEL_TELEOP_POLICY = resolve_policy_path(
    MODEL_PROFILES["attitude"].default_policy,
    # Keep the original key so existing H85D435 teleop commands still work.
    key=LEGACY_POLICY_ENV_KEY,
)
_ATTITUDE_EXPLICIT_LOW_LEVEL_TELEOP_POLICY = resolve_policy_path(
    MODEL_PROFILES["attitude"].default_policy,
    key=MODEL_PROFILES["attitude"].policy_env_key,
)
_STAIRS_LOW_LEVEL_TELEOP_POLICY = resolve_policy_path(
    MODEL_PROFILES["stairs"].default_policy,
    key=MODEL_PROFILES["stairs"].policy_env_key,
)
_ROUGH_LOW_LEVEL_TELEOP_POLICY = resolve_policy_path(
    MODEL_PROFILES["rough"].default_policy,
    key=MODEL_PROFILES["rough"].policy_env_key,
)
_ROUGH_HARD_LOW_LEVEL_TELEOP_POLICY = resolve_policy_path(
    MODEL_PROFILES["rough-hard"].default_policy,
    key=MODEL_PROFILES["rough-hard"].policy_env_key,
)

# The policy layout is identical across attitude/stairs/rough.  Reuse the flat
# cfg as the action/observation template; scene and command ranges carry the
# model-specific differences.
_low_level_env_cfg = AS2WPiperXH85D435FlatEnvCfg()


def _make_h85d435_teleop_action_cfg(policy_path: str) -> mdp.TeleopLLActionCfg:
    """Build the shared H85D435 teleoperation action term."""
    cfg = make_as2w_teleop_action_cfg(
        low_level_env_cfg=_low_level_env_cfg,
        profile=_PROFILE,
        policy_path=policy_path,
    )
    return cfg


def _apply_attitude_command_ranges(cfg: mdp.TeleopLLActionCfg) -> mdp.TeleopLLActionCfg:
    """Match the high-level command ranges to the attitude checkpoint training."""
    ranges = cfg.low_level_command_ranges
    ranges.lin_vel_x = (-1.0, 1.0)
    ranges.lin_vel_y = (-1.0, 1.0)
    ranges.ang_vel_z = (-1.0, 1.0)
    ranges.target_height = _PROFILE.base_height_range
    ranges.target_pitch = (-0.35, 0.35)
    ranges.target_roll = (0.0, 0.0)
    return cfg


def _apply_stairs_command_ranges(cfg: mdp.TeleopLLActionCfg) -> mdp.TeleopLLActionCfg:
    """Match the stair checkpoint's forward-only, fixed-body-pose training."""
    ranges = cfg.low_level_command_ranges
    ranges.lin_vel_x = (0.0, 1.0)
    ranges.lin_vel_y = (0.0, 0.0)
    ranges.ang_vel_z = (0.0, 0.0)
    ranges.target_height = (_PROFILE.default_base_height, _PROFILE.default_base_height)
    ranges.target_pitch = (0.0, 0.0)
    ranges.target_roll = (0.0, 0.0)
    return cfg


def _apply_rough_command_ranges(cfg: mdp.TeleopLLActionCfg) -> mdp.TeleopLLActionCfg:
    """Match the final rough 5-D command envelope (roll fixed at zero)."""
    ranges = cfg.low_level_command_ranges
    ranges.lin_vel_x = (-0.6, 1.0)
    ranges.lin_vel_y = (-0.45, 0.45)
    ranges.ang_vel_z = (-0.75, 0.75)
    ranges.target_height = _PROFILE.base_height_range
    ranges.target_pitch = (-0.30, 0.30)
    ranges.target_roll = (0.0, 0.0)
    return cfg


@configclass
class AS2WPiperXH85D435TeleopActionsCfg:
    """13-D teleop actions backed by the H85D435 attitude policy."""

    pre_trained_pick_action = _apply_attitude_command_ranges(
        _make_h85d435_teleop_action_cfg(_ATTITUDE_LOW_LEVEL_TELEOP_POLICY)
    )

    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(_PROFILE.joint_groups.gripper),
        open_command_expr={"gripper_joint1": 0.05, "gripper_joint2": -0.05},
        close_command_expr={"gripper_joint1": 0.0, "gripper_joint2": 0.0},
    )


@configclass
class AS2WPiperXH85D435AttitudeTeleopActionsCfg(AS2WPiperXH85D435TeleopActionsCfg):
    """13-D teleop actions backed by the explicit attitude model variant."""

    pre_trained_pick_action = _apply_attitude_command_ranges(
        _make_h85d435_teleop_action_cfg(_ATTITUDE_EXPLICIT_LOW_LEVEL_TELEOP_POLICY)
    )


@configclass
class AS2WPiperXH85D435StairsTeleopActionsCfg(AS2WPiperXH85D435TeleopActionsCfg):
    """13-D teleop actions backed by the blind-stairs model."""

    pre_trained_pick_action = _apply_stairs_command_ranges(
        _make_h85d435_teleop_action_cfg(_STAIRS_LOW_LEVEL_TELEOP_POLICY)
    )


@configclass
class AS2WPiperXH85D435RoughTeleopActionsCfg(AS2WPiperXH85D435TeleopActionsCfg):
    """13-D teleop actions backed by the main rough-terrain model."""

    pre_trained_pick_action = _apply_rough_command_ranges(
        _make_h85d435_teleop_action_cfg(_ROUGH_LOW_LEVEL_TELEOP_POLICY)
    )


@configclass
class AS2WPiperXH85D435RoughHardTeleopActionsCfg(AS2WPiperXH85D435TeleopActionsCfg):
    """13-D teleop actions backed by the hard rough-terrain model."""

    pre_trained_pick_action = _apply_rough_command_ranges(
        _make_h85d435_teleop_action_cfg(_ROUGH_HARD_LOW_LEVEL_TELEOP_POLICY)
    )


def _configure_teleop_env(env_cfg) -> None:
    """Apply the shared high-level teleoperation runtime settings."""
    env_cfg.decimation = 4
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.episode_length_s = 20.0
    env_cfg.curriculum = None


def _freeze_generated_terrain(env_cfg, difficulty_range: tuple[float, float]) -> None:
    """Use a fixed terrain difficulty instead of advancing a training curriculum."""
    terrain = env_cfg.scene.terrain
    generator = getattr(terrain, "terrain_generator", None)
    if generator is None:
        return
    generator.curriculum = False
    generator.difficulty_range = difficulty_range
    terrain.max_init_terrain_level = None


@configclass
class _AS2WPiperXH85D435TeleopEnvCfgBase(AS2WPiperXH85D435FlatEnvCfg):
    """Shared teleop observation/reward/event/termination configuration."""

    observations: AS2WPiperXTeleopObservationsCfg = AS2WPiperXTeleopObservationsCfg()
    rewards: AS2WPiperXTeleopRewardsCfg = AS2WPiperXTeleopRewardsCfg()
    events: AS2WPiperXTeleopEventsCfg = AS2WPiperXTeleopEventsCfg()
    terminations: AS2WPiperXTeleopTerminationsCfg = AS2WPiperXTeleopTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _configure_teleop_env(self)


@configclass
class AS2WPiperXH85D435TeleopEnvCfg(_AS2WPiperXH85D435TeleopEnvCfgBase):
    """Backward-compatible flat attitude teleoperation task."""

    actions: AS2WPiperXH85D435TeleopActionsCfg = AS2WPiperXH85D435TeleopActionsCfg()


@configclass
class AS2WPiperXH85D435AttitudeTeleopEnvCfg(_AS2WPiperXH85D435TeleopEnvCfgBase):
    """Explicit attitude-model teleoperation task on flat ground."""

    actions: AS2WPiperXH85D435AttitudeTeleopActionsCfg = (
        AS2WPiperXH85D435AttitudeTeleopActionsCfg()
    )


@configclass
class AS2WPiperXH85D435StairsTeleopEnvCfg(_AS2WPiperXH85D435TeleopEnvCfgBase):
    """Blind-stairs teleoperation on the mixed stair terrain."""

    scene: H85D435StairSceneCfg = H85D435StairSceneCfg(num_envs=1, env_spacing=5.0)
    actions: AS2WPiperXH85D435StairsTeleopActionsCfg = (
        AS2WPiperXH85D435StairsTeleopActionsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        _freeze_generated_terrain(self, (1.0, 1.0))


@configclass
class AS2WPiperXH85D435RoughTeleopEnvCfg(_AS2WPiperXH85D435TeleopEnvCfgBase):
    """Main rough-model teleoperation on the mid-difficulty terrain."""

    scene: H85D435RoughSceneCfg = H85D435RoughSceneCfg(num_envs=1, env_spacing=5.0)
    actions: AS2WPiperXH85D435RoughTeleopActionsCfg = (
        AS2WPiperXH85D435RoughTeleopActionsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        _freeze_generated_terrain(self, (0.4, 0.6))


@configclass
class AS2WPiperXH85D435RoughHardTeleopEnvCfg(_AS2WPiperXH85D435TeleopEnvCfgBase):
    """Hard rough-model teleoperation at maximum terrain difficulty."""

    scene: H85D435RoughHardSceneCfg = H85D435RoughHardSceneCfg(
        num_envs=1, env_spacing=5.0
    )
    actions: AS2WPiperXH85D435RoughHardTeleopActionsCfg = (
        AS2WPiperXH85D435RoughHardTeleopActionsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        _freeze_generated_terrain(self, (1.0, 1.0))


_M20_ONLY_SCENE_FIELDS = (
    "arm_camera",
    "nav_camera",
    "front_camera",
    "workcell_camera",
    "wrist_camera",
    "top_camera",
    "height_scanner",
    "height_scanner_base",
    "contact_forces",
    "gripper_link1_contact_forces",
    "gripper_link2_contact_forces",
    "arm_contact_forces",
)


def apply_h85d435_scene_teleop_overrides(env_cfg) -> None:
    """Re-target a themed high-level scene from M20-Piper to H85D435 teleop.

    Scene objects, task events and task success/failure terminations are kept.
    Robot geometry, low-level action terms, command geometry, teleop
    observations and physics floor are swapped to the H85D435 training domain.
    """
    env_cfg.scene.robot = AS2W_PIPERX_HEADMOUNT_H85D435_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    # Match the low-level policy's flat-ground contact model. The themed M20
    # scenes use a bouncier high-level floor material by default.
    env_cfg.scene.terrain = copy.deepcopy(_low_level_env_cfg.scene.terrain)
    env_cfg.sim.physics_material = env_cfg.scene.terrain.physics_material
    env_cfg.sim.dt = _low_level_env_cfg.sim.dt
    env_cfg.sim.physx = copy.deepcopy(_low_level_env_cfg.sim.physx)

    # The original scenes are state-only (cameras are opt-in) and teleop does
    # not use M20 contact sensors or height scanners. Teleop scripts attach the
    # H85D435 front/wrist/fisheye cameras after parsing this config.
    for field_name in _M20_ONLY_SCENE_FIELDS:
        if hasattr(env_cfg.scene, field_name):
            setattr(env_cfg.scene, field_name, None)

    env_cfg.actions = AS2WPiperXH85D435TeleopActionsCfg()
    env_cfg.commands = copy.deepcopy(_low_level_env_cfg.commands)
    env_cfg.observations = AS2WPiperXTeleopObservationsCfg()
    env_cfg.rewards = AS2WPiperXTeleopRewardsCfg()
    env_cfg.decimation = 4
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.curriculum = None
