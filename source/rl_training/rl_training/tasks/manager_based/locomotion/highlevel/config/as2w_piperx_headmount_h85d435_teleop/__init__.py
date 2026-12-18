# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""AS2W-PiperX HeadMount-H85D435 teleoperation task registration."""

import gymnasium as gym


_RUNNER_CFG = (
    "rl_training.tasks.manager_based.locomotion.highlevel.config.high_level.agents."
    "rsl_rl_ppo_cfg:HighLevelPickFlatTeacherPPORunnerCfg"
)

_SPECIAL_TASKS = {
    "LowShelf": "AS2WPiperXH85D435LowShelfTeleopEnvCfg",
    "TwoCylinder": "AS2WPiperXH85D435TwoCylinderTeleopEnvCfg",
    "RearPick": "AS2WPiperXH85D435RearPickTeleopEnvCfg",
    "BlindIntercept": "AS2WPiperXH85D435BlindInterceptTeleopEnvCfg",
    "PeekOver": "AS2WPiperXH85D435PeekOverTeleopEnvCfg",
    "DrawerLadder": "AS2WPiperXH85D435DrawerLadderTeleopEnvCfg",
    "DoorBrace": "AS2WPiperXH85D435DoorBraceTeleopEnvCfg",
    "HighLowServe": "AS2WPiperXH85D435HighLowServeTeleopEnvCfg",
    "HomeMission": "AS2WPiperXH85D435HomeMissionTeleopEnvCfg",
    "FrontDeskPickup": "AS2WPiperXH85D435FrontDeskPickupTeleopEnvCfg",
    "WardDelivery": "AS2WPiperXH85D435WardDeliveryTeleopEnvCfg",
    "KitchenDrawerServe": "AS2WPiperXH85D435KitchenDrawerServeTeleopEnvCfg",
    "SupplyRestock": "AS2WPiperXH85D435SupplyRestockTeleopEnvCfg",
}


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


for _scene_name, _cfg_name in _SPECIAL_TASKS.items():
    _task_id = (
        f"AS2W-PiperX-HeadMount-H85D435-{_scene_name}-Teleop-History-v0"
    )
    _env_cfg_class = f"{__name__}.special_env_cfg:{_cfg_name}"
    for _registered_id in (_task_id, f"Isaac-{_task_id}"):
        gym.register(
            id=_registered_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": _env_cfg_class,
                "rsl_rl_cfg_entry_point": _RUNNER_CFG,
            },
        )
