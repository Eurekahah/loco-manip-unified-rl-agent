"""Train AS2W-PiperX with a SuperMimic-style differentiable world model."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="SuperMimic-style training for AS2W-PiperX")
parser.add_argument("--task", type=str, default="Supermimic-AS2W-PiperX-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--iterations", type=int, default=20000)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.5)
parser.add_argument("--horizon", type=int, default=16)
parser.add_argument("--history_length", type=int, default=10)
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=5)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--pi_batch", type=int, default=2048)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--warmup_steps", type=int, default=64)
parser.add_argument("--wm_only_iters", type=int, default=500)
parser.add_argument("--log_every", type=int, default=20)
parser.add_argument("--save_interval", type=int, default=500)
parser.add_argument("--grad_clip", type=float, default=1.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--log_dir", type=str, default=None)
parser.add_argument("--resume", type=str, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab_tasks.utils.hydra import hydra_task_config

import rl_training.tasks  # noqa: F401
from rl_training.supermimic.env_adapter import AS2WPiperXAdapter
from rl_training.supermimic.state import ContextLayout, StateLayout
from rl_training.supermimic.trainer import SupermimicTrainer, TrainConfig
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
)


@hydra_task_config(args_cli.task, None)
def main(env_cfg, _agent_cfg=None) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs or env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device
    env_cfg.seed = args_cli.seed

    env = gym.make(args_cli.task, cfg=env_cfg)
    reset_result = env.reset()
    obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
    robot = env.unwrapped.scene["robot"]
    action_dim = int(getattr(env.unwrapped.action_manager, "total_action_dim", 16))
    privileged = obs.get("privileged") if hasattr(obs, "get") else None
    privileged_dim = int(privileged.shape[-1]) if privileged is not None else 0

    state_layout = StateLayout(
        num_joints=len(robot.joint_names),
        num_actions=action_dim,
        num_feet=len(AS2W_PIPERX_PROFILE.body_groups.wheels),
    )
    context_layout = ContextLayout(sim_dim=privileged_dim)
    adapter = AS2WPiperXAdapter(
        env,
        state_layout,
        context_layout,
        wheel_body_regex=AS2W_PIPERX_PROFILE.foot_body_regex,
        wheel_joint_regex=AS2W_PIPERX_PROFILE.wheel_joint_regex,
        wheel_radius=AS2W_PIPERX_PROFILE.wheel_radius,
    )

    log_dir = args_cli.log_dir or os.path.join(
        "logs", "supermimic", "as2w_piperx", datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    config = TrainConfig(
        iterations=args_cli.iterations,
        buffer_steps=args_cli.buffer_steps,
        utd=args_cli.utd,
        horizon=args_cli.horizon,
        history_length=args_cli.history_length,
        wm_window=args_cli.wm_window,
        wm_batches=args_cli.wm_batches,
        wm_batch=args_cli.wm_batch,
        pi_batch=args_cli.pi_batch,
        lr=args_cli.lr,
        gamma=args_cli.gamma,
        lam=args_cli.lam,
        action_noise=args_cli.action_noise,
        critic_epochs=args_cli.critic_epochs,
        critic_minibatches=args_cli.critic_minibatches,
        warmup_steps=args_cli.warmup_steps,
        wm_only_iters=args_cli.wm_only_iters,
        log_every=args_cli.log_every,
        save_interval=args_cli.save_interval,
        grad_clip=args_cli.grad_clip,
        seed=args_cli.seed,
        device=str(env_cfg.sim.device),
        log_dir=log_dir,
        resume=args_cli.resume,
    )

    print(
        f"[supermimic] task={args_cli.task} envs={env_cfg.scene.num_envs} "
        f"state={state_layout.state_dim} obs={state_layout.policy_obs_dim} "
        f"history={state_layout.history_step_dim}x{args_cli.history_length} action={action_dim} "
        f"context={context_layout.context_dim}"
    )
    trainer = SupermimicTrainer(adapter, state_layout, context_layout, config)
    try:
        trainer.learn()
    finally:
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
