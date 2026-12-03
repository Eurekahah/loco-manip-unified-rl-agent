# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""AS2-W X + Piper X HeadMount with the full AS2_H85_D435 platform.

The platform is the complete low-profile 6061-T6 assembly from
``deep_robotics_model/前置D435低位版/AS2_H85_D435.step``: deck, transverse ties,
shoulder splices, arm backing, head bridge, six rear seats, four head bosses,
D435 backplate and D435 envelope.  The arm base sits on the platform at CAD
``(148, 0, 89) mm``; the D435 datum is exactly 39 mm ahead.

Tasks:

* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-v0``      - flat-ground training;
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-play-v0`` - matching PLAY task;
* ``Visualize-AS2W-PiperX-HeadMount-H85D435-v0``               - standstill visualization.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-v0`` - local
  fine-tune: vx in [-1, 1], pitch +/-0.35 rad, roll = 0, no upward reward.
"""

import gymnasium as gym

from . import agents

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.env_cfg:AS2WPiperXH85D435FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXHistoryPPORunnerCfg",
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.env_cfg:AS2WPiperXH85D435FlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXHistoryPPORunnerCfg",
    },
)

gym.register(
    id="Visualize-AS2W-PiperX-HeadMount-H85D435-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stand_env_cfg:AS2WPiperXH85D435StandEnvCfg",
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.attitude_env_cfg:AS2WPiperXH85D435AttitudeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.attitude_rsl_rl_ppo_cfg:AS2WPiperXH85D435AttitudePPORunnerCfg",
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.attitude_env_cfg:AS2WPiperXH85D435AttitudeEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.attitude_rsl_rl_ppo_cfg:AS2WPiperXH85D435AttitudePPORunnerCfg",
    },
)
