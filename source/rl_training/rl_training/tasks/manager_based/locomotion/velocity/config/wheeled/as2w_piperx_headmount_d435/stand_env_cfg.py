# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause
"""Standstill visualization for the HeadMount-D435 asset."""

from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.stand_env_cfg import (
    AS2WPiperXStandEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_d435.scene_cfg import (
    AS2WPiperXD435SceneCfg,
)


@configclass
class AS2WPiperXD435StandEnvCfg(AS2WPiperXStandEnvCfg):
    scene: AS2WPiperXD435SceneCfg = AS2WPiperXD435SceneCfg(num_envs=1, env_spacing=3.0)
