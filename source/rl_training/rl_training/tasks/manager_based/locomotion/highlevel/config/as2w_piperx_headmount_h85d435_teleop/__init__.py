# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""AS2W-PiperX H85D435 teleoperation task registration."""

import gymnasium as gym

from .model_profiles import (
    LEGACY_ENV_CFG_CLASS,
    LEGACY_TASK_ID,
    MODEL_PROFILES,
)


_RUNNER_CFG = (
    "rl_training.tasks.manager_based.locomotion.highlevel.config.high_level.agents."
    "rsl_rl_ppo_cfg:HighLevelPickFlatTeacherPPORunnerCfg"
)


_TELEOP_TASKS = {
    # Backward-compatible flat attitude task.
    LEGACY_TASK_ID: LEGACY_ENV_CFG_CLASS,
    **{profile.task_id: profile.env_cfg_class for profile in MODEL_PROFILES.values()},
}


for _task_id, _cfg_name in _TELEOP_TASKS.items():
    for _registered_id in (_task_id, f"Isaac-{_task_id}"):
        gym.register(
            id=_registered_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.env_cfg:{_cfg_name}",
                "rsl_rl_cfg_entry_point": _RUNNER_CFG,
            },
        )
