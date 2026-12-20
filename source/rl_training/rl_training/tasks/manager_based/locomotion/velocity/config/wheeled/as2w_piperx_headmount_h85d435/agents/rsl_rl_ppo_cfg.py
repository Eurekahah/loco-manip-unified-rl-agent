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


@configclass
class AS2WPiperXH85D435RoughAxisPPORunnerCfg(AS2WPiperXH85D435RoughPPORunnerCfg):
    """Short pure-axis fine-tune from the selected Main rough checkpoint."""

    max_iterations = 3000
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.20
        self.policy.max_noise_std = 0.40
        self.algorithm.learning_rate = 1.0e-4
        self.algorithm.constraint_coef_schedule = (0.10, 0.10, 0, 3000)


@configclass
class AS2WPiperXH85D435RoughHardAxisPPORunnerCfg(AS2WPiperXH85D435RoughAxisPPORunnerCfg):
    """Pure-axis hardening from the Main pure-axis fine-tune."""

    max_iterations = 2000
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.15
        self.policy.max_noise_std = 0.35
        self.algorithm.learning_rate = 8.0e-5
        self.algorithm.constraint_coef_schedule = (0.10, 0.10, 0, 2000)


@configclass
class AS2WPiperXH85D435RoughRetrainEasyPPORunnerCfg(AS2WPiperXH85D435RoughWarmupPPORunnerCfg):
    """Rough rehab from the flat full-attitude checkpoint."""

    max_iterations = 2000
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.20
        self.policy.max_noise_std = 0.40
        self.algorithm.learning_rate = 1.0e-4
        self.algorithm.constraint_coef_schedule = (0.0, 0.05, 0, 2000)


@configclass
class AS2WPiperXH85D435RoughRetrainPPORunnerCfg(AS2WPiperXH85D435RoughRetrainEasyPPORunnerCfg):
    """Main rough run with mixed 5D command sampling and higher yaw reward."""

    max_iterations = 10000
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.constraint_coef_schedule = (0.05, 0.10, 0, 10000)


@configclass
class AS2WPiperXH85D435RoughRetrainHardPPORunnerCfg(AS2WPiperXH85D435RoughRetrainPPORunnerCfg):
    """Hard rough/slope/boxes run from the retrained Main checkpoint."""

    max_iterations = 4000
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.15
        self.policy.max_noise_std = 0.35
        self.algorithm.learning_rate = 8.0e-5
        self.algorithm.constraint_coef_schedule = (0.10, 0.10, 0, 4000)


@configclass
class AS2WPiperXH85D435RoughRetrainMainContinuationPPORunnerCfg(
    AS2WPiperXH85D435RoughRetrainPPORunnerCfg
):
    """Finish the interrupted Main run from model_3000 with reconstructed state."""

    max_iterations = 7000
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 1.0e-4
        self.algorithm.constraint_coef_schedule = (0.065, 0.10, 0, 7000)


@configclass
class AS2WPiperXH85D435RoughRetrainHybridStairsPPORunnerCfg(
    AS2WPiperXH85D435RoughRetrainPPORunnerCfg
):
    """Add stairs to the multi-terrain retrain while simplifying stair commands."""

    experiment_name = "history_anchor_as2w_piperx_headmount_h85d435_hybrid"
    max_iterations = 6000
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.15
        self.policy.max_noise_std = 0.35
        self.algorithm.learning_rate = 8.0e-5
        self.algorithm.constraint_coef_schedule = (0.10, 0.10, 0, 6000)


@configclass
class RewardFixRunner(AS2WPiperXH85D435RoughRetrainHybridStairsPPORunnerCfg):
    max_iterations = 2000


@configclass
class CriticPrivRunner(RewardFixRunner):
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = dict(self.obs_groups, critic=["critic", "privileged", "critic_extra"])

@configclass
class SingleKernelRunner(RewardFixRunner):
    max_iterations = 6000

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.30
        self.policy.max_noise_std = 0.50
        self.algorithm.learning_rate = 3.0e-4


@configclass
class SingleKernel3DRunner(SingleKernelRunner):
    experiment_name = "history_anchor_as2w_piperx_headmount_h85d435_hybrid_v3"
    max_iterations = 15000

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.constraint_coef_schedule = (0.0, 0.10, 3000, 7000)


@configclass
class HybridV4Runner(SingleKernel3DRunner):
    experiment_name = "history_anchor_as2w_piperx_headmount_h85d435_hybrid_v4"

    def __post_init__(self):
        super().__post_init__()
        self.seed = 42
        self.policy.init_noise_std = 1.0
        self.policy.max_noise_std = 1.0
        self.algorithm.entropy_coef = 0.003
        self.algorithm.teacher_recon_coef = 1.0


@configclass
class HybridV4ScanRunner(HybridV4Runner):
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = dict(self.obs_groups, critic=["critic", "privileged", "critic_scan"])


@configclass
class HybridV4ScanNoReconRunner(HybridV4ScanRunner):
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.teacher_recon_coef = 0.0
