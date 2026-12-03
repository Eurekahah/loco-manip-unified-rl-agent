# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""AS2-W X + Piper X head-mount with the front D435 camera bracket.

The robot asset is :class:`AS2W_PIPERX_HEADMOUNT_D435_CFG`.  It keeps the
HeadMount 24-DOF layout, names, limits and actuators; only the fixed
``base_to_arm`` pose and three fixed accessory links differ.  HeadMount
checkpoints therefore load without any shape change.
"""

import gymnasium as gym

from . import agents

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-D435-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.env_cfg:AS2WPiperXD435FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXHistoryPPORunnerCfg",
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-D435-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.env_cfg:AS2WPiperXD435FlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXHistoryPPORunnerCfg",
    },
)

gym.register(
    id="Visualize-AS2W-PiperX-HeadMount-D435-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stand_env_cfg:AS2WPiperXD435StandEnvCfg",
    },
)
