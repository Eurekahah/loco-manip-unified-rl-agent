# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause
"""Standstill visualization for the full H85 platform asset."""

from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.stand_env_cfg import (
    AS2WPiperXStandEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.scene_cfg import (
    AS2WPiperXH85D435SceneCfg,
)


@configclass
class AS2WPiperXH85D435StandEnvCfg(AS2WPiperXStandEnvCfg):
    scene: AS2WPiperXH85D435SceneCfg = AS2WPiperXH85D435SceneCfg(num_envs=1, env_spacing=3.0)
