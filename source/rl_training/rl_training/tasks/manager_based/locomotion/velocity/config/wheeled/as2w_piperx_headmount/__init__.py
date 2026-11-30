# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""AS2-W X + Piper X head-mount task registration.

The original ``AS2W-PiperX`` tasks stay registered and unchanged. This package
uses the ``AS2W_PiperX_HeadMount`` asset (arm base above the front sensor hood)
with the same control / observation / reward layout as the original.

Tasks:

* ``History-Adaptation-AS2W-PiperX-HeadMount-v0``       - flat-ground low-level training;
* ``History-Adaptation-AS2W-PiperX-HeadMount-play-v0``  - matching PLAY task;
* ``Visualize-AS2W-PiperX-HeadMount-v0``                - standstill visualization.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.env_cfg:AS2WPiperXFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXHistoryPPORunnerCfg",
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.env_cfg:AS2WPiperXFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXHistoryPPORunnerCfg",
    },
)

gym.register(
    id="Visualize-AS2W-PiperX-HeadMount-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stand_env_cfg:AS2WPiperXStandEnvCfg",
    },
)
