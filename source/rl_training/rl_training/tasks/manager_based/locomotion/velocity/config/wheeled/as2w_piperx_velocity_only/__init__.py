"""Independent velocity-only tasks for the SuperMimic/PPO comparison."""

import gymnasium as gym

from . import agents


gym.register(
    id="PPO-AS2W-PiperX-VelocityOnly-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AS2WPiperXVelocityOnlyEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.ppo_cfg:AS2WPiperXVelocityOnlyPPORunnerCfg"
        ),
    },
)

gym.register(
    id="PPO-AS2W-PiperX-VelocityOnly-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AS2WPiperXVelocityOnlyEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.ppo_cfg:AS2WPiperXVelocityOnlyPPORunnerCfg"
        ),
    },
)

gym.register(
    id="Supermimic-AS2W-PiperX-VelocityOnly-Official-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AS2WPiperXVelocityOnlyEnvCfg",
    },
)

gym.register(
    id="Supermimic-AS2W-PiperX-VelocityOnly-Official-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AS2WPiperXVelocityOnlyEnvCfg_PLAY",
    },
)


__all__ = []
