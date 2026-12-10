"""Gym registrations for SuperMimic-style AS2W-PiperX training."""

import gymnasium as gym


gym.register(
    id="Supermimic-AS2W-PiperX-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.config.as2w_piperx_env_cfg:AS2WPiperXSupermimicEnvCfg"},
)

gym.register(
    id="Supermimic-AS2W-PiperX-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.config.as2w_piperx_env_cfg:AS2WPiperXSupermimicEnvCfg_PLAY"},
)

gym.register(
    id="Supermimic-AS2W-PiperX-Stairs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.config.as2w_piperx_env_cfg:AS2WPiperXSupermimicStairEnvCfg"},
)

gym.register(
    id="Supermimic-AS2W-PiperX-H85D435-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.config.as2w_piperx_env_cfg:AS2WPiperXSupermimicH85D435EnvCfg"
        )
    },
)

gym.register(
    id="Supermimic-AS2W-PiperX-H85D435-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.config.as2w_piperx_env_cfg:AS2WPiperXSupermimicH85D435EnvCfg_PLAY"
        )
    },
)

gym.register(
    id="Supermimic-AS2W-PiperX-Scratch-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.config.as2w_piperx_env_cfg:AS2WPiperXSupermimicScratchEnvCfg"
        )
    },
)

gym.register(
    id="Supermimic-AS2W-PiperX-Scratch-play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.config.as2w_piperx_env_cfg:"
            "AS2WPiperXSupermimicScratchEnvCfg_PLAY"
        )
    },
)

gym.register(
    id="Supermimic-AS2W-PiperX-Scratch-3D-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.config.as2w_piperx_env_cfg:"
            "AS2WPiperXSupermimicScratch3DEnvCfg"
        )
    },
)

gym.register(
    id="Supermimic-AS2W-PiperX-Scratch-3D-PPOReward-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.config.as2w_piperx_env_cfg:"
            "AS2WPiperXSupermimicScratch3DEnvCfg"
        )
    },
)
