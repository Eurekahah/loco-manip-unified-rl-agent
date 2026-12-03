# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""Runner for the fixed-vx, no-roll attitude fine-tune task."""

from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.agents.rsl_rl_ppo_cfg import (
    AS2WPiperXHistoryPPORunnerCfg,
)


@configclass
class AS2WPiperXH85D435AttitudePPORunnerCfg(AS2WPiperXHistoryPPORunnerCfg):
    """Same History-Anchor network and PPO layout, separate local experiment."""

    experiment_name = "history_anchor_as2w_piperx_headmount_h85d435"
    max_iterations = 20000
