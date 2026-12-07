# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""AS2W-PiperX H85D435 teleoperation task registration."""

import gymnasium as gym


_RUNNER_CFG = (
    "rl_training.tasks.manager_based.locomotion.highlevel.config.high_level.agents."
    "rsl_rl_ppo_cfg:HighLevelPickFlatTeacherPPORunnerCfg"
)


gym.register(
    id="AS2W-PiperX-HeadMount-H85D435-Teleop-History-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AS2WPiperXH85D435TeleopEnvCfg",
        "rsl_rl_cfg_entry_point": _RUNNER_CFG,
    },
)

gym.register(
    id="Isaac-AS2W-PiperX-HeadMount-H85D435-Teleop-History-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AS2WPiperXH85D435TeleopEnvCfg",
        "rsl_rl_cfg_entry_point": _RUNNER_CFG,
    },
)
