# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""AS2-W X + Piper X 任务注册。

平地（交接单 D-03）与楼梯任务：

* ``History-Adaptation-AS2W-PiperX-v0``              —— 平地低层训练（Anchor 口径）；
* ``History-Adaptation-AS2W-PiperX-play-v0``         —— 对应 PLAY；
* ``History-Adaptation-AS2W-PiperX-Stairs-v0``       —— 楼梯低层训练（慢速前进 + 上下楼梯）；
* ``History-Adaptation-AS2W-PiperX-Stairs-play-v0``  —— 对应 PLAY（最高难度楼梯）；
* ``History-Adaptation-AS2W-PiperX-Stairs-play-mid-v0`` —— PLAY（训练档 ≈0.20 m，便于可视化）；
* ``Visualize-AS2W-PiperX-v0``                       —— 静止可视化（zero_agent）。
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="History-Adaptation-AS2W-PiperX-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.env_cfg:AS2WPiperXFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXHistoryPPORunnerCfg",
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.env_cfg:AS2WPiperXFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXHistoryPPORunnerCfg",
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-Stairs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.stair_env_cfg:AS2WPiperXStairEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXStairPPORunnerCfg",
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-Stairs-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.stair_env_cfg:AS2WPiperXStairEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXStairPPORunnerCfg",
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-Stairs-play-mid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.stair_env_cfg:AS2WPiperXStairEnvCfg_PLAY_MID",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXStairPPORunnerCfg",
    },
)

gym.register(
    id="Visualize-AS2W-PiperX-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stand_env_cfg:AS2WPiperXStandEnvCfg",
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-StandstillAnchor-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.env_cfg:AS2WPiperXFlatEnvCfg_StandstillAnchor",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXStandstillAnchorPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-StandstillAnchor-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.env_cfg:AS2WPiperXFlatEnvCfg_StandstillAnchor_PLAY",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXStandstillAnchorPPORunnerCfg"
        ),
    },
)
