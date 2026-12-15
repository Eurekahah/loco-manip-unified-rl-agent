"""Train AS2W-PiperX with a SuperMimic-style differentiable world model."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from datetime import datetime

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="SuperMimic-style training for AS2W-PiperX")
parser.add_argument("--task", type=str, default="Supermimic-AS2W-PiperX-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--iterations", type=int, default=20000)
parser.add_argument("--zero_cmd_ratio", type=float, default=0.0)
parser.add_argument("--lin_x_cmd_ratio", type=float, default=0.0)
parser.add_argument("--lin_y_cmd_ratio", type=float, default=0.0)
parser.add_argument("--ang_z_cmd_ratio", type=float, default=0.0)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.5)
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--history_length", type=int, default=10)
parser.add_argument("--goal_length", type=int, default=10)
parser.add_argument(
    "--goal_mode",
    choices=("waypoint", "velocity", "body_velocity"),
    default="waypoint",
    help=(
        "Future goal representation. 'waypoint' integrates a local trajectory; "
        "'velocity' keeps the legacy 6-D velocity ramp; 'body_velocity' supplies "
        "one direct [vx, vy, wz] body-frame command frame."
    ),
)
parser.add_argument(
    "--goal_stride",
    type=int,
    default=5,
    help="Control steps between future waypoint frames.",
)
parser.add_argument(
    "--goal_ramp_steps",
    type=int,
    default=8,
    help="Future velocity goals ramp from measured velocity to command over this many steps.",
)
parser.add_argument(
    "--teacher_checkpoint",
    type=str,
    default=None,
    help="RSL-RL ActorCriticHistory checkpoint used to mix teacher trajectories into replay.",
)
parser.add_argument(
    "--teacher_history_encoder_type",
    choices=("tcn", "mlp", "gru"),
    default="tcn",
    help="History encoder type in the PPO teacher checkpoint.",
)
parser.add_argument(
    "--teacher_mix",
    type=float,
    default=0.3,
    help="Fraction of environments collecting teacher actions during teacher mix.",
)
parser.add_argument(
    "--teacher_mix_iters",
    type=int,
    default=800,
    help="Number of initial iterations that mix teacher actions into collection.",
)
parser.add_argument(
    "--teacher_dagger_weight",
    type=float,
    default=0.0,
    help="MSE weight on teacher actions recorded at policy-visited replay states.",
)
parser.add_argument(
    "--bc_steps",
    type=int,
    default=0,
    help=(
        "Optional teacher behavior-cloning warm start. Each step trains on all "
        "vectorized envs and executes the teacher action."
    ),
)
parser.add_argument(
    "--bc_lr",
    type=float,
    default=3e-4,
    help="Learning rate for the optional teacher behavior-cloning warm start.",
)
parser.add_argument(
    "--actor_init",
    type=str,
    default=None,
    help="Optional actor state dict or checkpoint used before SuperMimic training.",
)
parser.add_argument("--world_model_init", type=str, default=None)
parser.add_argument("--critic_init", type=str, default=None)
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=10)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument(
    "--wm_hidden",
    type=str,
    default="512,512,512",
    help="Comma-separated world-model hidden widths.",
)
parser.add_argument(
    "--wm_activation",
    choices=("silu", "gelu"),
    default="silu",
)
parser.add_argument(
    "--wm_structured",
    action="store_true",
    help="Predict velocity increments and corrections on top of semi-implicit state drift.",
)
parser.add_argument(
    "--wm_prediction_mode",
    choices=("full", "velocity22"),
    default="full",
    help=(
        "World-model prediction interface. 'full' preserves legacy 76-D "
        "residuals; 'velocity22' predicts 22 velocity deltas plus the 18-D "
        "reward auxiliary while keeping the public 76-D state."
    ),
)
parser.add_argument("--wm_core_loss_scale", type=float, default=1.0)
parser.add_argument("--wm_integrated_loss_scale", type=float, default=1.0)
parser.add_argument("--wm_aux_loss_scale", type=float, default=1.0)
parser.add_argument(
    "--wm_lr_scale",
    type=float,
    default=1.0,
    help="World-model learning-rate multiplier relative to --lr.",
)
parser.add_argument("--pi_batch", type=int, default=4096)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument(
    "--actor_lr_scale",
    type=float,
    default=1.0,
    help="Actor learning-rate multiplier relative to --lr.",
)
parser.add_argument(
    "--policy_ema",
    type=float,
    default=0.0,
    help="EMA decay for a separately saved deployment actor; 0 disables it.",
)
parser.add_argument(
    "--actor_anchor_weight",
    type=float,
    default=0.0,
    help="Behavior anchor MSE weight toward the actor loaded at run start.",
)
parser.add_argument(
    "--policy_update_interval",
    type=int,
    default=1,
    help=(
        "Fixed actor/critic update interval. Overrides "
        "--policy_update_schedule when set."
    ),
)
parser.add_argument(
    "--policy_update_schedule",
    type=str,
    default="0:1",
    help="Actor update schedule as start:interval pairs, e.g. 0:10,300:5,800:2.",
)
parser.add_argument(
    "--critic_warmup_iters",
    type=int,
    default=0,
    help=(
        "Freeze actor updates for this many initial iterations while continuing "
        "world-model and critic updates."
    ),
)
parser.add_argument(
    "--actor_ramp_iters",
    type=int,
    default=0,
    help=(
        "Linearly ramp the actor learning rate from zero to its configured value "
        "over this many iterations after critic warmup."
    ),
)
parser.add_argument(
    "--start_sampling",
    choices=("uniform", "low_return"),
    default="uniform",
    help="Replay-state distribution for imagined-policy starts.",
)
parser.add_argument("--start_priority_scale", type=float, default=4.0)
parser.add_argument("--start_failure_priority", type=float, default=8.0)
parser.add_argument(
    "--wm_replay_sampling",
    choices=("uniform", "mixed"),
    default="uniform",
    help="World-model window replay: uniform, or mixed uniform/priority/archive.",
)
parser.add_argument("--wm_uniform_fraction", type=float, default=0.5)
parser.add_argument("--wm_priority_fraction", type=float, default=0.25)
parser.add_argument("--wm_archive_fraction", type=float, default=0.25)
parser.add_argument("--wm_archive_error_quantile", type=float, default=0.9)
parser.add_argument(
    "--wm_archive_high_energy",
    action="store_true",
    help="Archive windows with high real leg power or high wheel force.",
)
parser.add_argument("--wm_energy_archive_ratio", type=float, default=1.3)
parser.add_argument("--wm_contact_archive_force", type=float, default=120.0)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument(
    "--policy_return_scale",
    type=float,
    default=1.0,
    help="Multiplier on imagined policy return; changes gradient scale, not the optimum.",
)
parser.add_argument(
    "--action_noise",
    type=float,
    default=0.1,
    help="Noise sent to simulation only; policy history stores the clean action.",
)
parser.add_argument(
    "--wheel_action_noise",
    type=float,
    default=None,
    help=(
        "Optional wheel-action noise override sent to simulation only. "
        "Policy observations and history still store the clean action."
    ),
)
parser.add_argument(
    "--action_projection",
    choices=("none", "clamp", "smooth"),
    default="none",
    help=(
        "W2 diagnostics: project leg position action targets inside joint "
        "limits. This changes strict 19-term reward equivalence."
    ),
)
parser.add_argument("--action_safety_margin", type=float, default=0.1)
parser.add_argument("--action_projection_softness", type=float, default=0.05)
parser.add_argument(
    "--action_filter_alpha",
    type=float,
    default=1.0,
    help=(
        "Causal first-order action low-pass alpha in (0, 1]. "
        "1 disables filtering."
    ),
)
parser.add_argument(
    "--wheel_action_filter_alpha",
    type=float,
    default=None,
    help="Optional wheel-only override for --action_filter_alpha.",
)
parser.add_argument(
    "--imagination_action_noise",
    type=float,
    default=0.0,
    help=(
        "Diagnostic stochastic-action noise inside each imagined WM step. "
        "The deployment actor remains deterministic."
    ),
)
parser.add_argument(
    "--imagination_proprio_noise",
    action="store_true",
    help=(
        "Apply the official SuperMimic uniform proprio noise to imagined "
        "current observations and every history frame. Actions and commands "
        "remain noise-free."
    ),
)
parser.add_argument(
    "--real_ppo_enabled",
    action="store_true",
    help=(
        "Collect real Isaac transitions and correct this HistoryActor with "
        "on-policy PPO."
    ),
)
parser.add_argument(
    "--real_ppo_only",
    action="store_true",
    help=(
        "Use real-environment PPO correction only; skip world-model and "
        "imagined-policy updates."
    ),
)
parser.add_argument("--real_ppo_rollout_steps", type=int, default=24)
parser.add_argument("--real_ppo_epochs", type=int, default=4)
parser.add_argument("--real_ppo_minibatches", type=int, default=8)
parser.add_argument("--real_ppo_clip", type=float, default=0.2)
parser.add_argument("--real_ppo_value_coef", type=float, default=0.5)
parser.add_argument("--real_ppo_target_kl", type=float, default=0.02)
parser.add_argument(
    "--real_ppo_reset_optimizers",
    action="store_true",
    help="Reset actor/critic Adam state after loading the resumed checkpoint.",
)
parser.add_argument(
    "--real_ppo_energy_scale",
    type=float,
    default=1.0,
    help=(
        "Diagnostic W6-B multiplier for the four existing PPO energy terms "
        "in the real training reward; real evaluation reward is unchanged."
    ),
)
parser.add_argument(
    "--hold_legs",
    action="store_true",
    help="Diagnostics only: hold the 12 leg actions at zero and train only wheel actions.",
)
parser.add_argument(
    "--action_limit",
    type=float,
    default=3.0,
    help="Symmetric clamp for raw actor actions in simulation, imagination, and export.",
)
parser.add_argument(
    "--ppo_reward_alignment",
    action="store_true",
    help=(
        "Use the active H85 PPO reward weights and semantics in imagined rollouts. "
        "The world model additionally predicts leg torque and contact auxiliaries."
    ),
)
parser.add_argument(
    "--exclude_body_pose_reward",
    action="store_true",
    help=(
        "Remove body height/pitch/roll tracking from the PPO-aligned reward. "
        "Used by velocity-only comparison tasks."
    ),
)
parser.add_argument("--wm_energy_torque_scale", type=float, default=1.0)
parser.add_argument("--wm_energy_power_scale", type=float, default=1.0)
parser.add_argument("--wm_energy_leg_acc_scale", type=float, default=1.0)
parser.add_argument("--wm_energy_wheel_acc_scale", type=float, default=1.0)
parser.add_argument(
    "--wm_support_contact_weight",
    type=float,
    default=0.0,
    help=(
        "Diagnostic shaping weight for missing multi-wheel support under an "
        "active command. Zero preserves the original reward objective."
    ),
)
parser.add_argument("--wm_support_contact_target", type=float, default=2.0)
parser.add_argument("--wm_support_contact_softness", type=float, default=2.0)
parser.add_argument(
    "--wm_analytic_pd_energy",
    action="store_true",
    help=(
        "Evaluate imagined leg torque/power with the analytic PD control law "
        "instead of the learned auxiliary torque head. Evaluation remains the "
        "unchanged 19-term real reward."
    ),
)
parser.add_argument("--wm_leg_pd_stiffness", type=float, default=250.0)
parser.add_argument("--wm_leg_pd_damping", type=float, default=6.0)
parser.add_argument(
    "--wm_attitude_weight",
    type=float,
    default=0.0,
    help=(
        "Diagnostic imagined-rollout pitch/roll stabilization shaping weight. "
        "Zero preserves the original training objective."
    ),
)
parser.add_argument(
    "--wm_attitude_angular_velocity_weight",
    type=float,
    default=0.02,
    help=(
        "Relative weight of roll/pitch angular velocity in the attitude "
        "stability shaping term."
    ),
)
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--warmup_steps", type=int, default=64)
parser.add_argument(
    "--wm_only_iters",
    type=int,
    default=0,
    help=(
        "Optional diagnostics-only world-model warmup. The official SuperMimic "
        "runner updates the world model and policy together once the replay "
        "buffer has enough transitions; keep this at 0 for reproduction."
    ),
)
parser.add_argument("--log_every", type=int, default=20)
parser.add_argument("--save_interval", type=int, default=500)
parser.add_argument(
    "--checkpoint_iters",
    type=str,
    default="5000,10000,20000",
    help="Comma-separated milestone iterations retained as separate checkpoints.",
)
parser.add_argument("--grad_clip", type=float, default=1.0)
parser.add_argument(
    "--actor_grad_clip_value",
    type=float,
    default=0.1,
    help="Per-element actor gradient clip after global norm clipping (official default: 0.1).",
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--lr_schedule_iterations",
    type=int,
    default=None,
    help=(
        "Cosine-schedule horizon. New runs default to --iterations; resumed runs "
        "default to the horizon stored in the checkpoint."
    ),
)
parser.add_argument(
    "--lr_schedule",
    choices=("cosine", "constant"),
    default="cosine",
    help="Learning-rate schedule. Existing runs keep cosine by default.",
)
parser.add_argument("--log_dir", type=str, default=None)
parser.add_argument(
    "--checkpoint_dir",
    type=str,
    default=None,
    help="Directory for milestone checkpoints; defaults to --log_dir.",
)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument(
    "--observation_mode",
    choices=("full", "compact_motion"),
    default="full",
    help=(
        "Policy input layout. 'compact_motion' uses 49-D current observations "
        "and history frames containing only locomotion state/action/command."
    ),
)
parser.add_argument(
    "--require_scratch",
    action="store_true",
    help=(
        "Reject teacher, actor/BC, anchor, resume, or world-model/critic "
        "initialization and record an auditable scratch manifest."
    ),
)
parser.add_argument(
    "--wm_upward_weight",
    type=float,
    default=0.08,
    help="World-model upright reward weight; set 0 to match H85 tasks.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args


def _parse_update_schedule(spec: str) -> tuple[tuple[int, int], ...]:
    stages: list[tuple[int, int]] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        start, interval = chunk.split(":", maxsplit=1)
        stages.append((int(start), max(int(interval), 1)))
    if not stages:
        raise ValueError("policy_update_schedule must contain at least one stage")
    return tuple(sorted(stages))


def _parse_hidden(spec: str) -> tuple[int, ...]:
    widths = tuple(int(value) for value in spec.split(",") if value.strip())
    if not widths or any(width <= 0 for width in widths):
        raise ValueError("--wm_hidden must contain positive comma-separated widths")
    return widths


def _parse_iterations(spec: str) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                int(value)
                for value in spec.split(",")
                if value.strip() and int(value) > 0
            }
        )
    )


app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab_tasks.utils.hydra import hydra_task_config

import rl_training.tasks  # noqa: F401
from rl_training.supermimic.env_adapter import AS2WPiperXAdapter
from rl_training.supermimic.rewards import RewardWeights
from rl_training.supermimic.state import REWARD_AUX_DIM, ContextLayout, StateLayout
from rl_training.supermimic.trainer import SupermimicTrainer, TrainConfig
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
)


@hydra_task_config(args_cli.task, None)
def main(env_cfg, _agent_cfg=None) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs or env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device
    env_cfg.seed = args_cli.seed
    command_cfg = env_cfg.commands.base_velocity
    command_cfg.rel_zero_cmd_envs = args_cli.zero_cmd_ratio
    command_cfg.rel_only_lin_x_envs = args_cli.lin_x_cmd_ratio
    command_cfg.rel_only_lin_y_envs = args_cli.lin_y_cmd_ratio
    command_cfg.rel_only_ang_z_envs = args_cli.ang_z_cmd_ratio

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
        observation_mode=args_cli.observation_mode,
        reward_aux_dim=REWARD_AUX_DIM if args_cli.ppo_reward_alignment else 0,
    )
    context_layout = ContextLayout(sim_dim=privileged_dim)
    adapter = AS2WPiperXAdapter(
        env,
        state_layout,
        context_layout,
        wheel_body_regex=AS2W_PIPERX_PROFILE.foot_body_regex,
        wheel_joint_regex=AS2W_PIPERX_PROFILE.wheel_joint_regex,
        wheel_radius=AS2W_PIPERX_PROFILE.wheel_radius,
        leg_joint_names=list(AS2W_PIPERX_PROFILE.joint_groups.legs),
        history_length=args_cli.history_length,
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
        goal_length=args_cli.goal_length,
        goal_mode=args_cli.goal_mode,
        goal_stride=args_cli.goal_stride,
        goal_ramp_steps=args_cli.goal_ramp_steps,
        teacher_checkpoint=args_cli.teacher_checkpoint,
        teacher_history_encoder_type=args_cli.teacher_history_encoder_type,
        teacher_mix=args_cli.teacher_mix,
        teacher_mix_iters=args_cli.teacher_mix_iters,
        teacher_dagger_weight=args_cli.teacher_dagger_weight,
        bc_steps=args_cli.bc_steps,
        bc_lr=args_cli.bc_lr,
        actor_init=args_cli.actor_init,
        world_model_init=args_cli.world_model_init,
        critic_init=args_cli.critic_init,
        wm_window=args_cli.wm_window,
        wm_batches=args_cli.wm_batches,
        wm_batch=args_cli.wm_batch,
        wm_hidden=_parse_hidden(args_cli.wm_hidden),
        wm_activation=args_cli.wm_activation,
        wm_structured=args_cli.wm_structured,
        wm_prediction_mode=args_cli.wm_prediction_mode,
        wm_core_loss_scale=args_cli.wm_core_loss_scale,
        wm_integrated_loss_scale=args_cli.wm_integrated_loss_scale,
        wm_aux_loss_scale=args_cli.wm_aux_loss_scale,
        wm_lr_scale=args_cli.wm_lr_scale,
        pi_batch=args_cli.pi_batch,
        lr=args_cli.lr,
        actor_lr_scale=args_cli.actor_lr_scale,
        policy_ema=args_cli.policy_ema,
        actor_anchor_weight=args_cli.actor_anchor_weight,
        policy_update_interval=args_cli.policy_update_interval,
        policy_update_schedule=_parse_update_schedule(args_cli.policy_update_schedule),
        critic_warmup_iters=args_cli.critic_warmup_iters,
        actor_ramp_iters=args_cli.actor_ramp_iters,
        start_sampling=args_cli.start_sampling,
        start_priority_scale=args_cli.start_priority_scale,
        start_failure_priority=args_cli.start_failure_priority,
        wm_replay_sampling=args_cli.wm_replay_sampling,
        wm_uniform_fraction=args_cli.wm_uniform_fraction,
        wm_priority_fraction=args_cli.wm_priority_fraction,
        wm_archive_fraction=args_cli.wm_archive_fraction,
        wm_archive_error_quantile=args_cli.wm_archive_error_quantile,
        wm_archive_high_energy=args_cli.wm_archive_high_energy,
        wm_energy_archive_ratio=args_cli.wm_energy_archive_ratio,
        wm_contact_archive_force=args_cli.wm_contact_archive_force,
        gamma=args_cli.gamma,
        lam=args_cli.lam,
        policy_return_scale=args_cli.policy_return_scale,
        action_noise=args_cli.action_noise,
        wheel_action_noise=args_cli.wheel_action_noise,
        action_projection=args_cli.action_projection,
        action_safety_margin=args_cli.action_safety_margin,
        action_projection_softness=args_cli.action_projection_softness,
        action_filter_alpha=args_cli.action_filter_alpha,
        wheel_action_filter_alpha=args_cli.wheel_action_filter_alpha,
        imagination_action_noise=args_cli.imagination_action_noise,
        imagination_proprio_noise=args_cli.imagination_proprio_noise,
        real_ppo_enabled=args_cli.real_ppo_enabled,
        real_ppo_only=args_cli.real_ppo_only,
        real_ppo_rollout_steps=args_cli.real_ppo_rollout_steps,
        real_ppo_epochs=args_cli.real_ppo_epochs,
        real_ppo_minibatches=args_cli.real_ppo_minibatches,
        real_ppo_clip=args_cli.real_ppo_clip,
        real_ppo_value_coef=args_cli.real_ppo_value_coef,
        real_ppo_target_kl=args_cli.real_ppo_target_kl,
        real_ppo_reset_optimizers=args_cli.real_ppo_reset_optimizers,
        real_ppo_energy_scale=args_cli.real_ppo_energy_scale,
        hold_legs=args_cli.hold_legs,
        action_limit=args_cli.action_limit,
        ppo_reward_alignment=args_cli.ppo_reward_alignment,
        include_body_pose_tracking=not args_cli.exclude_body_pose_reward,
        wm_energy_torque_scale=args_cli.wm_energy_torque_scale,
        wm_energy_power_scale=args_cli.wm_energy_power_scale,
        wm_energy_leg_acc_scale=args_cli.wm_energy_leg_acc_scale,
        wm_energy_wheel_acc_scale=args_cli.wm_energy_wheel_acc_scale,
        wm_support_contact_weight=args_cli.wm_support_contact_weight,
        wm_support_contact_target=args_cli.wm_support_contact_target,
        wm_support_contact_softness=args_cli.wm_support_contact_softness,
        wm_analytic_pd_energy=args_cli.wm_analytic_pd_energy,
        wm_leg_pd_stiffness=args_cli.wm_leg_pd_stiffness,
        wm_leg_pd_damping=args_cli.wm_leg_pd_damping,
        wm_attitude_weight=args_cli.wm_attitude_weight,
        wm_attitude_angular_velocity_weight=(
            args_cli.wm_attitude_angular_velocity_weight
        ),
        critic_epochs=args_cli.critic_epochs,
        critic_minibatches=args_cli.critic_minibatches,
        warmup_steps=args_cli.warmup_steps,
        wm_only_iters=args_cli.wm_only_iters,
        log_every=args_cli.log_every,
        save_interval=args_cli.save_interval,
        grad_clip=args_cli.grad_clip,
        actor_grad_clip_value=args_cli.actor_grad_clip_value,
        seed=args_cli.seed,
        lr_schedule_iterations=args_cli.lr_schedule_iterations,
        lr_schedule=args_cli.lr_schedule,
        checkpoint_iterations=_parse_iterations(args_cli.checkpoint_iters),
        checkpoint_dir=args_cli.checkpoint_dir,
        require_scratch=args_cli.require_scratch,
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
    reward_weights = replace(RewardWeights(), upward=args_cli.wm_upward_weight)
    trainer = SupermimicTrainer(
        adapter,
        state_layout,
        context_layout,
        config,
        reward_weights=reward_weights,
    )
    try:
        trainer.learn()
    finally:
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
