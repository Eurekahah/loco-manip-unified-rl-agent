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
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-Easy-v0`` - blind
  stair warm-up with 0.03-0.08 m risers.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-v0`` - blind stair
  training with 0.04-0.12 m risers and a fall-gated curriculum.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-Long-v0`` - long
  mixed-stair refinement from the best short-run checkpoint.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Easy-v0`` - no-stair
  rough/slope rehab with a 5D command curriculum and moving IK targets.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-v0`` - main
  no-stair rough/slope training.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-v0`` - hardening
  with full commands, faster IK targets and low boxes.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Axis-v0`` - Main
  rough fine-tune with pure vx / vy / yaw command sampling.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-Axis-v0`` -
  pure-axis hardening on the maximum-difficulty rough terrain.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Easy-v0`` -
  full-attitude rough rehab from the flat checkpoint.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-v0`` -
  retrained rough Main with fall-gated push disturbance and 10/10/10/10/60 sampling.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Hard-v0`` -
  final rough hardening with boxes and the same mixed command distribution.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Main-Continuation-v0``
  - emergency Main continuation with terrain level and disturbance reconstructed.
* ``History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-v0`` -
  stairs plus rough/slope/boxes, with vx-only commands on stairs and 5D elsewhere.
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

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-Easy-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.stair_env_cfg:AS2WPiperXH85D435StairEasyEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435StairWarmupPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.stair_env_cfg:AS2WPiperXH85D435StairEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435StairPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-Long-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.stair_env_cfg:AS2WPiperXH85D435StairLongEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435StairLongPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-UpFocus-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.stair_env_cfg:AS2WPiperXH85D435StairUpFocusEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435StairUpFocusPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.stair_env_cfg:AS2WPiperXH85D435StairEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435StairPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-mid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.stair_env_cfg:AS2WPiperXH85D435StairEnvCfg_PLAY_MID"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435StairPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-up-mid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.stair_env_cfg:AS2WPiperXH85D435StairEnvCfg_PLAY_UP_MID"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435StairPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-up-hard-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.stair_env_cfg:AS2WPiperXH85D435StairEnvCfg_PLAY_UP_HARD"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435StairPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-down-mid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.stair_env_cfg:AS2WPiperXH85D435StairEnvCfg_PLAY_DOWN_MID"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435StairPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-down-hard-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.stair_env_cfg:AS2WPiperXH85D435StairEnvCfg_PLAY_DOWN_HARD"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435StairPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Easy-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:AS2WPiperXH85D435RoughEasyEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435RoughWarmupPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.low_level.rough_env_cfg:AS2WPiperXH85D435RoughEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435RoughPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:AS2WPiperXH85D435RoughHardEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435RoughHardPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Axis-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:AS2WPiperXH85D435RoughAxisEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435RoughAxisPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-Axis-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:AS2WPiperXH85D435RoughHardAxisEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435RoughHardAxisPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Easy-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:AS2WPiperXH85D435RoughRetrainEasyEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435RoughRetrainEasyPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:AS2WPiperXH85D435RoughRetrainEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435RoughRetrainPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Hard-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:AS2WPiperXH85D435RoughRetrainHardEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435RoughRetrainHardPPORunnerCfg"
        ),
    },
)

gym.register(
    id=(
        "History-Adaptation-AS2W-PiperX-HeadMount-H85D435-"
        "Rough-Retrain-Main-Continuation-v0"
    ),
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:"
            "AS2WPiperXH85D435RoughRetrainMainContinuationEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "AS2WPiperXH85D435RoughRetrainMainContinuationPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:"
            "AS2WPiperXH85D435RoughRetrainHybridStairsEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:"
            "AS2WPiperXH85D435RoughRetrainHybridStairsPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:AS2WPiperXH85D435RoughEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435RoughPPORunnerCfg"
        ),
    },
)

gym.register(
    id="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.low_level.rough_env_cfg:AS2WPiperXH85D435RoughHardEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:AS2WPiperXH85D435RoughHardPPORunnerCfg"
        ),
    },
)


for suffix, env_class, runner_class in (
    ("RewardFix", "RewardFix", "RewardFixRunner"),
    ("RewardFix-SingleKernel", "SingleKernel", "SingleKernelRunner"),
    ("RewardFix-SingleKernel-3D", "SingleKernel3D", "SingleKernel3DRunner"),
    ("RewardFix-CriticPriv", "CriticPriv", "CriticPrivRunner"),
    ("RewardFix-CriticPriv-play", "CriticPrivPlay", "CriticPrivRunner"),
    ("RewardFix-V4-Scan-Recon", "HybridV4Scan", "HybridV4ScanRunner"),
    ("RewardFix-V4-Scan-NoRecon", "HybridV4Scan", "HybridV4ScanNoReconRunner"),
    ("RewardFix-V4-NoScan-Recon", "HybridV4Base", "HybridV4Runner"),
    ("RewardFix-V4-Scan-Recon-play", "HybridV4ScanPlay", "HybridV4ScanRunner"),
    ("RewardFix-V4-Scan-NoRecon-play", "HybridV4ScanPlay", "HybridV4ScanNoReconRunner"),
):
    gym.register(
        id=f"History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-{suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.low_level.ab_cfg:{env_class}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{runner_class}",
        },
    )
