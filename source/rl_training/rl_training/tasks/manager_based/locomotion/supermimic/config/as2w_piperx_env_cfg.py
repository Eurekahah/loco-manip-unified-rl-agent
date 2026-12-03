"""AS2W-PiperX environment variants for SuperMimic training.

The flat task is the default.  The stair task reuses the existing stair
environment so the same world-model trainer can be evaluated on multi-terrain
velocity commands without duplicating the robot, observation, or reward code.
"""

from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.env_cfg import (
    AS2WPiperXFlatEnvCfg,
    AS2WPiperXFlatEnvCfg_PLAY,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.stair_env_cfg import (
    AS2WPiperXStairEnvCfg,
)


@configclass
class AS2WPiperXSupermimicEnvCfg(AS2WPiperXFlatEnvCfg):
    """Flat-ground SuperMimic training task."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096
        self.episode_length_s = 20.0
        self.commands.base_velocity.resampling_time_range = (8.0, 12.0)


@configclass
class AS2WPiperXSupermimicEnvCfg_PLAY(AS2WPiperXFlatEnvCfg_PLAY):
    """Play variant for visual inspection."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4


@configclass
class AS2WPiperXSupermimicStairEnvCfg(AS2WPiperXStairEnvCfg):
    """Stair / multi-terrain SuperMimic training task."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096
