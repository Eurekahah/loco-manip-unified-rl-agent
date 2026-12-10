"""PPO-aligned reward without body-pose tracking for velocity-only tests."""

from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount_h85d435.low_level.attitude_env_cfg import (
    AttitudeRewardsCfg,
)


@configclass
class VelocityOnlyRewardsCfg(AttitudeRewardsCfg):
    """The 19 terms shared by SuperMimic and PPO in experiments A/B."""

    body_height_tracking = None
    body_pitch_tracking = None
    body_roll_tracking = None


__all__ = ["VelocityOnlyRewardsCfg"]
