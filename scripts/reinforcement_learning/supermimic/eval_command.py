"""Evaluate a SuperMimic checkpoint under fixed base-velocity commands."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Fixed-command SuperMimic evaluation")
parser.add_argument("--task", type=str, default="Supermimic-AS2W-PiperX-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument(
    "--actor_key",
    type=str,
    default="actor",
    help="Checkpoint key to evaluate, e.g. actor or actor_ema.",
)
parser.add_argument(
    "--teacher_checkpoint",
    type=str,
    default=None,
    help="Optional PPO teacher checkpoint; overrides the SuperMimic actor for diagnostics.",
)
parser.add_argument(
    "--teacher_history_encoder_type",
    choices=("tcn", "mlp", "gru"),
    default="tcn",
)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--warmup_steps", type=int, default=20)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--real_time",
    action="store_true",
    help="Pace GUI playback at the environment control rate.",
)
parser.add_argument(
    "--no_force_commands",
    action="store_true",
    help="Diagnostics only: use the environment's sampled commands instead of fixed commands.",
)
parser.add_argument(
    "--action_override",
    type=str,
    default=None,
    help="Diagnostics only: comma-separated 16-D raw action repeated for every environment.",
)
parser.add_argument(
    "--commands",
    type=str,
    default="-0.5,0,0.5,1.0",
    help="Comma-separated vx commands; one environment is created per command.",
)
parser.add_argument(
    "--wz_commands",
    type=str,
    default=None,
    help="Optional comma-separated yaw-rate commands aligned with --commands.",
)
parser.add_argument(
    "--vy_commands",
    type=str,
    default=None,
    help="Optional comma-separated lateral-velocity commands aligned with --commands.",
)
parser.add_argument(
    "--video",
    type=str,
    default=None,
    help="Optional MP4 output path. Enables cameras and renders the first environment.",
)
parser.add_argument("--video_fps", type=float, default=50.0)
parser.add_argument("--video_width", type=int, default=1280)
parser.add_argument("--video_height", type=int, default=720)
parser.add_argument(
    "--reward_components_output",
    type=str,
    default=None,
    help="Optional JSON path for mean real-simulation reward terms.",
)
parser.add_argument(
    "--timeseries_output",
    type=str,
    default=None,
    help="Optional per-control-step CSV diagnostics for one environment.",
)
parser.add_argument(
    "--timeseries_env",
    type=int,
    default=0,
    help="Environment index used by --timeseries_output.",
)
parser.add_argument(
    "--disable_action_filter",
    action="store_true",
    help="Diagnostics only: force causal action filter alpha to one.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

if args_cli.video is not None:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab_tasks.utils.hydra import hydra_task_config

import rl_training.tasks  # noqa: F401
from rl_training.supermimic.env_adapter import AS2WPiperXAdapter
from rl_training.supermimic.models import (
    HistoryActor,
    action_filter_alpha_vector,
    causal_action_filter,
    joint_limit_action_bounds,
)
from rl_training.supermimic.state import (
    ContextLayout,
    StateLayout,
    goal_dim_for_mode,
    goal_trajectory,
    pitch_from_gravity,
)
from rl_training.supermimic.teacher import PPOHistoryTeacher
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
)


@hydra_task_config(args_cli.task, None)
def main(env_cfg, _agent_cfg=None) -> None:
    commands = [float(value) for value in args_cli.commands.split(",") if value.strip()]
    if not commands:
        raise ValueError("--commands must contain at least one value")
    wz_commands = (
        [float(value) for value in args_cli.wz_commands.split(",") if value.strip()]
        if args_cli.wz_commands is not None
        else [0.0] * len(commands)
    )
    vy_commands = (
        [float(value) for value in args_cli.vy_commands.split(",") if value.strip()]
        if args_cli.vy_commands is not None
        else [0.0] * len(commands)
    )
    if len(wz_commands) != len(commands):
        raise ValueError(
            f"--wz_commands must have {len(commands)} values, got {len(wz_commands)}"
        )
    if len(vy_commands) != len(commands):
        raise ValueError(
            f"--vy_commands must have {len(commands)} values, got {len(vy_commands)}"
        )

    env_cfg.scene.num_envs = len(commands)
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device
    env_cfg.seed = args_cli.seed
    render_video = args_cli.video is not None
    if render_video:
        env_cfg.viewer.resolution = (args_cli.video_width, args_cli.video_height)
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.eye = (2.4, 1.8, 1.2)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.45)
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    else:
        env = gym.make(args_cli.task, cfg=env_cfg)

    reset_result = env.reset()
    obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
    robot = env.unwrapped.scene["robot"]
    action_dim = int(getattr(env.unwrapped.action_manager, "total_action_dim", 16))
    privileged = obs.get("privileged") if hasattr(obs, "get") else None
    privileged_dim = int(privileged.shape[-1]) if privileged is not None else 0
    checkpoint = torch.load(args_cli.checkpoint, map_location="cpu", weights_only=False)
    train_config = checkpoint.get("config", {})
    actor_layout = checkpoint.get("actor_layout", {})
    state_layout_data = checkpoint.get("state_layout", {})
    observation_mode = str(state_layout_data.get("observation_mode", "full"))
    history_length = int(actor_layout.get("history_length", 10))
    goal_length = int(actor_layout.get("goal_length", train_config.get("goal_length", 0)))
    goal_mode = str(actor_layout.get("goal_mode", train_config.get("goal_mode", "velocity")))
    goal_stride = int(actor_layout.get("goal_stride", train_config.get("goal_stride", 5)))
    goal_ramp_steps = int(train_config.get("goal_ramp_steps", 8))
    goal_dim = int(actor_layout.get("goal_dim", goal_dim_for_mode(goal_mode)))
    state_layout = StateLayout(
        num_joints=len(robot.joint_names),
        num_actions=action_dim,
        num_feet=len(AS2W_PIPERX_PROFILE.body_groups.wheels),
        observation_mode=observation_mode,
        reward_aux_dim=int(state_layout_data.get("reward_aux_dim", 0)),
    )
    teacher_policy_dim = state_layout.policy_obs_dim
    if state_layout.observation_mode == "compact_motion":
        teacher_policy_dim += 3
    context_layout = ContextLayout(sim_dim=privileged_dim)
    adapter = AS2WPiperXAdapter(
        env,
        state_layout,
        context_layout,
        wheel_body_regex=AS2W_PIPERX_PROFILE.foot_body_regex,
        wheel_joint_regex=AS2W_PIPERX_PROFILE.wheel_joint_regex,
        wheel_radius=AS2W_PIPERX_PROFILE.wheel_radius,
        leg_joint_names=list(AS2W_PIPERX_PROFILE.joint_groups.legs),
        history_length=history_length,
    )

    action_mask = None
    if train_config.get("hold_legs", False):
        action_mask = torch.zeros(action_dim, device=adapter.device)
        action_mask[adapter.wheel_action_ids] = 1.0
    action_projection = str(
        actor_layout.get(
            "action_projection",
            train_config.get("action_projection", "none"),
        )
    )
    action_filter_alpha = float(
        actor_layout.get(
            "action_filter_alpha",
            train_config.get("action_filter_alpha", 1.0),
        )
    )
    wheel_action_filter_alpha_value = actor_layout.get(
        "wheel_action_filter_alpha",
        train_config.get("wheel_action_filter_alpha"),
    )
    wheel_action_filter_alpha = (
        None
        if wheel_action_filter_alpha_value is None
        else float(wheel_action_filter_alpha_value)
    )
    action_lower = action_upper = None
    if action_projection != "none":
        action_scale, _ = adapter.action_scale_offset()
        action_lower, action_upper = joint_limit_action_bounds(
            adapter.joint_limits,
            list(adapter.leg_joint_ids),
            list(adapter.leg_action_ids),
            action_dim,
            action_scale,
            float(train_config.get("action_limit", 3.0)),
            float(
                actor_layout.get(
                    "action_safety_margin",
                    train_config.get("action_safety_margin", 0.1),
                )
            ),
        )
    actor = HistoryActor(
        obs_dim=state_layout.policy_obs_dim,
        action_dim=action_dim,
        history_length=history_length,
        history_step_dim=state_layout.history_step_dim,
        action_limit=float(train_config.get("action_limit", 3.0)),
        action_mask=action_mask,
        goal_length=goal_length,
        goal_dim=goal_dim,
        action_lower=action_lower,
        action_upper=action_upper,
        action_projection=action_projection,
        action_projection_softness=float(
            actor_layout.get(
                "action_projection_softness",
                train_config.get("action_projection_softness", 0.05),
            )
        ),
    ).to(adapter.device)
    if args_cli.actor_key not in checkpoint or checkpoint[args_cli.actor_key] is None:
        raise KeyError(f"checkpoint has no actor state under {args_cli.actor_key!r}")
    actor.load_state_dict(checkpoint[args_cli.actor_key])
    actor.eval()
    teacher = None
    if args_cli.teacher_checkpoint is not None:
        teacher = PPOHistoryTeacher(
            args_cli.teacher_checkpoint,
            adapter.device,
            policy_dim=teacher_policy_dim,
            history_dim=history_length * state_layout.history_step_dim,
            privileged_dim=context_layout.sim_dim,
            critic_dim=teacher_policy_dim + 3 + context_layout.sim_dim,
            action_dim=action_dim,
            history_length=history_length,
            history_encoder_type=args_cli.teacher_history_encoder_type,
        )
    obs = adapter.reset()

    command_term = env.unwrapped.command_manager.get_term("base_velocity")
    joint_term = env.unwrapped.action_manager.get_term("joint_pos")
    wheel_action_indices: list[int] = []
    action_offset = 0
    for term_name in env.unwrapped.action_manager.active_terms:
        term = env.unwrapped.action_manager.get_term(term_name)
        if term_name == "joint_vel":
            wheel_action_indices = list(range(action_offset, action_offset + term.action_dim))
        action_offset += term.action_dim
    if len(wheel_action_indices) != len(adapter.wheel_joint_ids):
        raise RuntimeError(
            "Wheel state and wheel action dimensions differ: "
            f"state={adapter.wheel_joint_ids}, action={wheel_action_indices}"
        )
    leg_action_indices = [
        index for index in range(action_dim) if index not in set(wheel_action_indices)
    ]
    leg_joint_indices = torch.as_tensor(
        adapter.leg_joint_ids,
        device=adapter.device,
        dtype=torch.long,
    )
    print(
        f"[eval] robot_joints={robot.num_joints} joint_term_ids={joint_term._joint_ids} "
        f"action_dim={env.unwrapped.action_manager.total_action_dim} "
        f"wheel_action_indices={wheel_action_indices}",
        flush=True,
    )
    command = torch.tensor(
        [
            [vx, vy, wz]
            for vx, vy, wz in zip(commands, vy_commands, wz_commands)
        ],
        dtype=torch.float32,
        device=adapter.device,
    )
    force_commands = not args_cli.no_force_commands
    action_override = None
    if args_cli.action_override is not None:
        values = [float(value) for value in args_cli.action_override.split(",") if value.strip()]
        if len(values) != action_dim:
            raise ValueError(f"--action_override needs {action_dim} values, got {len(values)}")
        action_override = torch.tensor(values, dtype=torch.float32, device=adapter.device)
    if force_commands:
        command_term.vel_command_b.copy_(command)
        command_term.is_standing_env.copy_(command[:, :2].norm(dim=-1) < 0.1)
        command_term.is_heading_env.fill_(False)
        command_term.time_left.fill_(1.0e6)

    wheel_action_sum = torch.zeros(len(commands), len(wheel_action_indices), device=adapter.device)
    leg_action_abs_sum = torch.zeros(len(commands), device=adapter.device)
    leg_action_std_sum = torch.zeros(len(commands), device=adapter.device)
    wheel_action_abs_sum = torch.zeros(len(commands), device=adapter.device)
    wheel_action_std_sum = torch.zeros(len(commands), device=adapter.device)
    wheel_contact_count_sum = torch.zeros(len(commands), device=adapter.device)
    body_height_sum = torch.zeros(len(commands), device=adapter.device)
    velocity_sum = torch.zeros_like(command)
    velocity_abs_error_sum = torch.zeros(len(commands), device=adapter.device)
    lateral_abs_error_sum = torch.zeros(len(commands), device=adapter.device)
    yaw_rate_abs_error_sum = torch.zeros(len(commands), device=adapter.device)
    reward_sum = torch.zeros(len(commands), device=adapter.device)
    reward_term_names = list(env.unwrapped.reward_manager._term_names)
    reward_term_sum = torch.zeros(
        len(commands),
        len(reward_term_names),
        device=adapter.device,
    )
    done_count = torch.zeros(len(commands), dtype=torch.long, device=adapter.device)
    fall_count = torch.zeros(len(commands), dtype=torch.long, device=adapter.device)
    timeout_count = torch.zeros(len(commands), dtype=torch.long, device=adapter.device)
    measured_steps = 0
    if args_cli.timeseries_env < 0 or args_cli.timeseries_env >= len(commands):
        raise ValueError(
            f"--timeseries_env must be in [0, {len(commands) - 1}], "
            f"got {args_cli.timeseries_env}"
        )
    timeseries_rows: list[dict[str, float | int]] = []
    previous_action = torch.zeros(
        adapter.num_envs,
        action_dim,
        device=adapter.device,
    )
    previous_raw_action = previous_action.clone()
    video_writer = None
    if render_video:
        import cv2

        video_path = os.path.abspath(args_cli.video)
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        video_writer = cv2.VideoWriter(
            video_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            args_cli.video_fps,
            (args_cli.video_width, args_cli.video_height),
        )
        if not video_writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {video_path}")
        print(
            f"[eval] recording {video_path} at {args_cli.video_fps:g} FPS "
            f"({args_cli.video_width}x{args_cli.video_height})",
            flush=True,
        )
        # Prime the RTX camera path before writing the first presented frame.
        for _ in range(5):
            env.render()

    for step in range(args_cli.steps):
        step_started = time.perf_counter()
        if force_commands:
            command_term.vel_command_b.copy_(command)
            command_term.time_left.fill_(1.0e6)
        policy_obs = adapter.policy_obs(obs)
        history = adapter.history(obs)
        state = adapter.state()
        context = adapter.context(obs)
        goal = goal_trajectory(
            state,
            context,
            state_layout,
            context_layout,
            goal_length,
            goal_mode,
            goal_ramp_steps,
            goal_stride,
            adapter.step_dt,
        )
        if teacher is not None:
            teacher_policy_obs = policy_obs
            if state_layout.observation_mode == "compact_motion":
                teacher_policy_obs = torch.cat(
                    [
                        policy_obs,
                        context[..., context_layout.command],
                    ],
                    dim=-1,
                )
            action = teacher.act(
                teacher_policy_obs,
                adapter.teacher_history(obs),
            )
            raw_action = action
        elif action_override is None:
            with torch.no_grad():
                action, raw_action = actor.forward_with_raw(
                    policy_obs,
                    history,
                    goal.flatten(1),
                )
        else:
            action = action_override.unsqueeze(0).expand(adapter.num_envs, -1)
            raw_action = action
        filter_alpha = action_filter_alpha_vector(
            action_dim,
            action_filter_alpha,
            wheel_action_filter_alpha,
            adapter.wheel_action_ids,
            adapter.device,
        )
        if args_cli.disable_action_filter:
            filter_alpha.fill_(1.0)
        action = causal_action_filter(
            action,
            previous_action,
            filter_alpha,
        ).clamp(
            -float(train_config.get("action_limit", 3.0)),
            float(train_config.get("action_limit", 3.0)),
        )
        if step == 0:
            print(
                f"[eval] action shape={tuple(action.shape)} min={action.min().item():.6g} "
                f"max={action.max().item():.6g} finite={bool(torch.isfinite(action).all())}",
                flush=True,
            )
        next_obs, reward, done, _ = adapter.step(action, clean_action=action)

        if step >= args_cli.warmup_steps:
            data = robot.data
            velocity_sum[:, :2] += data.root_lin_vel_b[:, :2]
            velocity_sum[:, 2] += data.root_ang_vel_b[:, 2]
            velocity_abs_error_sum += (data.root_lin_vel_b[:, 0] - command[:, 0]).abs()
            lateral_abs_error_sum += (
                data.root_lin_vel_b[:, 1] - command[:, 1]
            ).abs()
            yaw_rate_abs_error_sum += (data.root_ang_vel_b[:, 2] - command[:, 2]).abs()
            wheel_action_sum += action[:, wheel_action_indices]
            leg_actions = action[:, leg_action_indices]
            wheel_actions = action[:, wheel_action_indices]
            leg_action_abs_sum += leg_actions.abs().mean(dim=-1)
            leg_action_std_sum += leg_actions.std(dim=-1)
            wheel_action_abs_sum += wheel_actions.abs().mean(dim=-1)
            wheel_action_std_sum += wheel_actions.std(dim=-1)
            measured_state = adapter.state()
            body_height_sum += measured_state[:, state_layout.body_height].squeeze(-1)
            if state_layout.reward_aux_dim > 0:
                wheel_force = measured_state[:, state_layout.wheel_contact_force]
                wheel_contact_count_sum += (wheel_force > 1.0).sum(dim=-1).float()
            env_index = args_cli.timeseries_env
            current_split = state_layout.split(state)
            measured_split = state_layout.split(measured_state)
            leg_q = current_split["joint_pos"].index_select(-1, leg_joint_indices)
            next_leg_q = measured_split["joint_pos"].index_select(
                -1, leg_joint_indices
            )
            current_leg_vel = current_split["joint_vel"].index_select(
                -1, leg_joint_indices
            )
            next_leg_vel = measured_split["joint_vel"].index_select(
                -1, leg_joint_indices
            )
            wheel_vel = measured_split["joint_vel"][
                :, wheel_action_indices
            ]
            leg_limits = adapter.joint_limits.index_select(0, leg_joint_indices)
            joint_overrun = (
                (leg_limits[:, 0].unsqueeze(0) - next_leg_q).clamp_min(0.0)
                + (next_leg_q - leg_limits[:, 1].unsqueeze(0)).clamp_min(0.0)
            )
            action_diff = (action - previous_action).abs()
            raw_action_diff = (raw_action - previous_raw_action).abs()
            projection_delta = (action - raw_action).abs()
            measured_force = measured_state[
                :, state_layout.wheel_contact_force
            ]
            measured_leg_torque = measured_split["reward_aux"][..., :12]
            measured_leg_power = measured_leg_torque * next_leg_vel
            measured_wheel_torque = data.applied_torque[
                :, adapter.wheel_joint_ids
            ]
            measured_wheel_power = measured_wheel_torque * wheel_vel
            measured_wheel_z = data.body_pos_w[
                :, adapter.wheel_body_ids, 2
            ]
            measured_base_z = data.root_pos_w[:, 2:3]
            measured_wheel_height = measured_wheel_z - measured_base_z
            measured_body_pitch = pitch_from_gravity(
                measured_split["gravity"]
            )
            timeseries_rows.append(
                {
                    "step": step,
                    "reset": int(done[env_index].item()),
                    "vx_cmd": commands[env_index],
                    "vy_cmd": vy_commands[env_index],
                    "wz_cmd": wz_commands[env_index],
                    "vx": float(data.root_lin_vel_b[env_index, 0]),
                    "vy": float(data.root_lin_vel_b[env_index, 1]),
                    "wz": float(data.root_ang_vel_b[env_index, 2]),
                    "reward": float(reward[env_index]),
                    "body_height": float(
                        measured_split["body_height"][env_index, 0]
                    ),
                    "joint_pos_abs_max": float(
                        measured_split["joint_pos"][env_index].abs().max()
                    ),
                    "leg_joint_overrun_max": float(
                        joint_overrun[env_index].max()
                    ),
                    "leg_joint_overrun_mean": float(
                        joint_overrun[env_index].mean()
                    ),
                    "leg_joint_vel_abs_mean": float(
                        next_leg_vel[env_index].abs().mean()
                    ),
                    "leg_joint_vel_abs_max": float(
                        next_leg_vel[env_index].abs().max()
                    ),
                    "wheel_vel_abs_mean": float(
                        wheel_vel[env_index].abs().mean()
                    ),
                    "leg_joint_acc_l1": float(
                        (
                            (next_leg_vel[env_index] - current_leg_vel[env_index])
                            / adapter.step_dt
                        ).abs().mean()
                    ),
                    "wheel_joint_acc_l1": float(
                        (
                            (
                                measured_split["joint_vel"][
                                    env_index, wheel_action_indices
                                ]
                                - current_split["joint_vel"][
                                    env_index, wheel_action_indices
                                ]
                            )
                            / adapter.step_dt
                        ).abs().mean()
                    ),
                    "action_abs_mean": float(
                        action[env_index].abs().mean()
                    ),
                    "raw_action_abs_mean": float(
                        raw_action[env_index].abs().mean()
                    ),
                    "projection_delta_abs_mean": float(
                        projection_delta[env_index].mean()
                    ),
                    "projection_active_fraction": float(
                        projection_delta[env_index].gt(1e-6).float().mean()
                    ),
                    "action_diff_l1": float(
                        action_diff[env_index].mean()
                    ),
                    "raw_action_diff_l1": float(
                        raw_action_diff[env_index].mean()
                    ),
                    "leg_action_diff_l1": float(
                        action_diff[env_index, leg_action_indices].mean()
                    ),
                    "wheel_action_diff_l1": float(
                        action_diff[env_index, wheel_action_indices].mean()
                    ),
                    "wheel_contact_count": float(
                        (measured_force[env_index] > 1.0).sum()
                    ),
                    "wheel_force_min": float(
                        measured_force[env_index].min()
                    ),
                    "wheel_force_mean": float(
                        measured_force[env_index].mean()
                    ),
                    "gravity_x": float(
                        measured_split["gravity"][env_index, 0]
                    ),
                    "gravity_y": float(
                        measured_split["gravity"][env_index, 1]
                    ),
                    "gravity_z": float(
                        measured_split["gravity"][env_index, 2]
                    ),
                    "body_pitch": float(
                        measured_body_pitch[env_index]
                    ),
                    "done": int(done[env_index].item()),
                    **{
                        f"action_{index}": float(
                            action[env_index, index]
                        )
                        for index in range(action_dim)
                    },
                    **{
                        f"raw_action_{index}": float(
                            raw_action[env_index, index]
                        )
                        for index in range(action_dim)
                    },
                    **{
                        f"leg_torque_{index}": float(
                            measured_leg_torque[env_index, index]
                        )
                        for index in range(12)
                    },
                    **{
                        f"leg_velocity_{index}": float(
                            next_leg_vel[env_index, index]
                        )
                        for index in range(12)
                    },
                    **{
                        f"leg_position_{index}": float(
                            next_leg_q[env_index, index]
                        )
                        for index in range(12)
                    },
                    **{
                        f"leg_power_{index}": float(
                            measured_leg_power[env_index, index]
                        )
                        for index in range(12)
                    },
                    **{
                        f"wheel_force_{index}": float(
                            measured_force[env_index, index]
                        )
                        for index in range(4)
                    },
                    **{
                        f"wheel_torque_{index}": float(
                            measured_wheel_torque[env_index, index]
                        )
                        for index in range(4)
                    },
                    **{
                        f"wheel_power_{index}": float(
                            measured_wheel_power[env_index, index]
                        )
                        for index in range(4)
                    },
                    **{
                        f"wheel_velocity_{index}": float(
                            wheel_vel[env_index, index]
                        )
                        for index in range(4)
                    },
                    **{
                        f"wheel_z_{index}": float(
                            measured_wheel_z[env_index, index]
                        )
                        for index in range(4)
                    },
                    **{
                        f"wheel_height_rel_base_{index}": float(
                            measured_wheel_height[env_index, index]
                        )
                        for index in range(4)
                    },
                }
            )
            reward_sum += reward
            reward_term_sum += env.unwrapped.reward_manager._step_reward.detach()
            done_count += done.long()
            fall_count += env.unwrapped.reset_terminated.long()
            timeout_count += env.unwrapped.reset_time_outs.long()
            measured_steps += 1

        previous_action = action.detach().clone()
        previous_raw_action = raw_action.detach().clone()
        if video_writer is not None:
            import cv2

            rgb = env.render()
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            vx_measured = float(robot.data.root_lin_vel_b[0, 0])
            wz_measured = float(robot.data.root_ang_vel_b[0, 2])
            cv2.rectangle(frame, (0, 0), (580, 156), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"Supermimic best @ {step * adapter.step_dt:5.2f}s",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"cmd vx={command[0, 0]:+.2f} m/s   actual vx={vx_measured:+.2f} m/s",
                (16, 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (210, 230, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"cmd vy={command[0, 1]:+.2f} m/s   actual vy={float(robot.data.root_lin_vel_b[0, 1]):+.2f} m/s",
                (16, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (210, 230, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"cmd wz={command[0, 2]:+.2f} rad/s  actual wz={wz_measured:+.2f} rad/s",
                (16, 132),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (210, 230, 255),
                1,
                cv2.LINE_AA,
            )
            video_writer.write(frame)

        obs = next_obs
        if args_cli.real_time:
            remaining = adapter.step_dt - (time.perf_counter() - step_started)
            if remaining > 0:
                time.sleep(remaining)

    if video_writer is not None:
        video_writer.release()
        print(f"[eval] wrote video: {os.path.abspath(args_cli.video)}", flush=True)

    if args_cli.timeseries_output is not None:
        timeseries_path = os.path.abspath(args_cli.timeseries_output)
        os.makedirs(os.path.dirname(timeseries_path), exist_ok=True)
        fieldnames = [
            "step",
            "reset",
            "vx_cmd",
            "vy_cmd",
            "wz_cmd",
            "vx",
            "vy",
            "wz",
            "reward",
            "body_height",
            "joint_pos_abs_max",
            "leg_joint_overrun_max",
            "leg_joint_overrun_mean",
            "leg_joint_vel_abs_mean",
            "leg_joint_vel_abs_max",
            "wheel_vel_abs_mean",
            "leg_joint_acc_l1",
            "wheel_joint_acc_l1",
            "action_abs_mean",
            "raw_action_abs_mean",
            "projection_delta_abs_mean",
            "projection_active_fraction",
            "action_diff_l1",
            "raw_action_diff_l1",
            "leg_action_diff_l1",
            "wheel_action_diff_l1",
            "wheel_contact_count",
            "wheel_force_min",
            "wheel_force_mean",
            "gravity_x",
            "gravity_y",
            "gravity_z",
            "body_pitch",
            "done",
            *[f"action_{index}" for index in range(action_dim)],
            *[f"raw_action_{index}" for index in range(action_dim)],
            *[f"leg_torque_{index}" for index in range(12)],
            *[f"leg_velocity_{index}" for index in range(12)],
            *[f"leg_position_{index}" for index in range(12)],
            *[f"leg_power_{index}" for index in range(12)],
            *[f"wheel_force_{index}" for index in range(4)],
            *[f"wheel_torque_{index}" for index in range(4)],
            *[f"wheel_power_{index}" for index in range(4)],
            *[f"wheel_velocity_{index}" for index in range(4)],
            *[f"wheel_z_{index}" for index in range(4)],
            *[f"wheel_height_rel_base_{index}" for index in range(4)],
        ]
        with open(timeseries_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(timeseries_rows)
        print(
            f"[eval] wrote {len(timeseries_rows)} timeseries rows: "
            f"{timeseries_path}",
            flush=True,
        )

    measured_steps = max(measured_steps, 1)
    velocity_mean = velocity_sum / measured_steps
    wheel_action_mean = wheel_action_sum / measured_steps
    leg_action_abs_mean = leg_action_abs_sum / measured_steps
    leg_action_std_mean = leg_action_std_sum / measured_steps
    wheel_action_abs_mean = wheel_action_abs_sum / measured_steps
    wheel_action_std_mean = wheel_action_std_sum / measured_steps
    wheel_contact_count_mean = wheel_contact_count_sum / measured_steps
    body_height_mean = body_height_sum / measured_steps
    abs_vx_error = velocity_abs_error_sum / measured_steps
    abs_vy_error = lateral_abs_error_sum / measured_steps
    abs_wz_error = yaw_rate_abs_error_sum / measured_steps
    reward_mean = reward_sum / measured_steps
    reward_term_mean = reward_term_sum / measured_steps
    if args_cli.reward_components_output is not None:
        component_rows = []
        for index, (vx_cmd, vy_cmd, wz_cmd) in enumerate(
            zip(commands, vy_commands, wz_commands)
        ):
            component_rows.append(
                {
                    "vx_cmd": vx_cmd,
                    "vy_cmd": vy_cmd,
                    "wz_cmd": wz_cmd,
                    "reward": float(reward_mean[index]),
                    "terms": {
                        name: float(reward_term_mean[index, term_index])
                        for term_index, name in enumerate(reward_term_names)
                    },
                }
            )
        output_path = os.path.abspath(args_cli.reward_components_output)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(
                {
                    "checkpoint": os.path.abspath(args_cli.checkpoint),
                    "actor_key": args_cli.actor_key,
                    "steps": measured_steps,
                    "commands": component_rows,
                },
                f,
                indent=2,
            )

    print(
        "vx_cmd,vy_cmd,wz_cmd,vx_mean,vy_mean,wz_mean,vx_abs_error,vy_abs_error,"
        "wz_abs_error,reward,body_height,leg_action_abs,leg_action_std,"
        "wheel_action_abs,wheel_action_std,wheel_contact_count,"
        "done_rate,fall_rate,timeout_rate,"
        + ",".join(f"wheel_{index}_action" for index in wheel_action_indices)
    )
    for index, (vx_cmd, vy_cmd, wz_cmd) in enumerate(
        zip(commands, vy_commands, wz_commands)
    ):
        wheel_values = ",".join(f"{value:.6g}" for value in wheel_action_mean[index].tolist())
        print(
            f"{vx_cmd:.6g},{vy_cmd:.6g},{wz_cmd:.6g},{velocity_mean[index, 0]:.6g},"
            f"{velocity_mean[index, 1]:.6g},{velocity_mean[index, 2]:.6g},"
            f"{abs_vx_error[index]:.6g},{abs_vy_error[index]:.6g},"
            f"{abs_wz_error[index]:.6g},{reward_mean[index]:.6g},"
            f"{body_height_mean[index]:.6g},{leg_action_abs_mean[index]:.6g},"
            f"{leg_action_std_mean[index]:.6g},{wheel_action_abs_mean[index]:.6g},"
            f"{wheel_action_std_mean[index]:.6g},"
            f"{wheel_contact_count_mean[index]:.6g},"
            f"{done_count[index].item() / measured_steps:.6g},"
            f"{fall_count[index].item() / measured_steps:.6g},"
            f"{timeout_count[index].item() / measured_steps:.6g},{wheel_values}"
        )

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
