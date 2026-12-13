# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""H85D435 runners with the HeadMount checkpoint layout."""

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.agents.rsl_rl_ppo_cfg import (  # noqa: F401
    AS2WPiperXHistoryPPORunnerCfg,
)

from isaaclab.utils import configclass


@configclass
class AS2WPiperXH85D435StairPPORunnerCfg(AS2WPiperXHistoryPPORunnerCfg):
    """From-scratch H85D435 blind-stair runner."""

    experiment_name = "history_anchor_as2w_piperx_headmount_h85d435_stairs"
    max_iterations = 1200
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.5
        self.policy.max_noise_std = 0.8
        self.algorithm.learning_rate = 5.0e-4


@configclass
class AS2WPiperXH85D435StairWarmupPPORunnerCfg(AS2WPiperXH85D435StairPPORunnerCfg):
    """Low-noise, low-learning-rate from-scratch stair warm-up."""

    max_iterations = 800

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.3
        self.policy.max_noise_std = 0.5
        self.algorithm.learning_rate = 3.0e-4


@configclass
class AS2WPiperXH85D435StairUpFocusPPORunnerCfg(AS2WPiperXH85D435StairWarmupPPORunnerCfg):
    """Low-noise continuation focused on upstairs progress."""

    max_iterations = 800


@configclass
class AS2WPiperXH85D435StairLongPPORunnerCfg(AS2WPiperXH85D435StairPPORunnerCfg):
    """Long mixed-stair refinement from the reset-fixed short-run checkpoint."""

    max_iterations = 10500
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.35
        self.policy.max_noise_std = 0.55
        self.algorithm.learning_rate = 2.0e-4
        self.algorithm.constraint_coef_schedule = (0.05, 0.10, 0, 10500)


@configclass
class AS2WPiperXH85D435RoughWarmupPPORunnerCfg(AS2WPiperXHistoryPPORunnerCfg):
    """Short no-stair rough-terrain rehab after the successful stair run."""

    experiment_name = "history_anchor_as2w_piperx_headmount_h85d435_rough"
    max_iterations = 1000
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.25
        self.policy.max_noise_std = 0.45
        self.algorithm.learning_rate = 2.0e-4
        self.algorithm.constraint_coef_schedule = (0.0, 0.05, 0, 1000)


@configclass
class AS2WPiperXH85D435RoughPPORunnerCfg(AS2WPiperXH85D435RoughWarmupPPORunnerCfg):
    """Main no-stair rough-terrain run with 5D commands and moving IK targets."""

    max_iterations = 10000
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.35
        self.policy.max_noise_std = 0.55
        self.algorithm.learning_rate = 2.0e-4
        self.algorithm.constraint_coef_schedule = (0.05, 0.10, 0, 10000)


@configclass
class AS2WPiperXH85D435RoughHardPPORunnerCfg(AS2WPiperXH85D435RoughPPORunnerCfg):
    """Hardening run with full commands, fast IK targets and low obstacles."""

    max_iterations = 4000
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.25
        self.policy.max_noise_std = 0.45
        self.algorithm.learning_rate = 1.0e-4
        self.algorithm.constraint_coef_schedule = (0.10, 0.10, 0, 4000)
