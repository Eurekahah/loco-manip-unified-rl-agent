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
