# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""Flat-ground scene with the HeadMount-D435 robot."""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

from rl_training.assets.deeprobotics import AS2W_PIPERX_HEADMOUNT_D435_CFG
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.scene_cfg import (
    AS2WPiperXSceneCfg,
)


@configclass
class AS2WPiperXD435SceneCfg(AS2WPiperXSceneCfg):
    """Same terrain/lighting/contact sensor as HeadMount, new robot asset."""

    robot: ArticulationCfg = AS2W_PIPERX_HEADMOUNT_D435_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
