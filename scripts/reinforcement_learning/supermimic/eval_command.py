"""Evaluate a SuperMimic checkpoint under fixed base-velocity commands."""

from __future__ import annotations

import argparse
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
from rl_training.supermimic.models import HistoryActor
from rl_training.supermimic.state import (
    ContextLayout,
    StateLayout,
    goal_dim_for_mode,
    goal_trajectory,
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
    actor = HistoryActor(
        obs_dim=state_layout.policy_obs_dim,
        action_dim=action_dim,
        history_length=history_length,
        history_step_dim=state_layout.history_step_dim,
        action_limit=float(train_config.get("action_limit", 3.0)),
        action_mask=action_mask,
        goal_length=goal_length,
        goal_dim=goal_dim,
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
            policy_dim=state_layout.policy_obs_dim,
            history_dim=history_length * state_layout.history_step_dim,
            privileged_dim=context_layout.sim_dim,
            critic_dim=state_layout.policy_obs_dim + 3 + context_layout.sim_dim,
            action_dim=action_dim,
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
            action = teacher.act(policy_obs, adapter.teacher_history(obs))
        elif action_override is None:
            with torch.no_grad():
                action = actor(policy_obs, history, goal.flatten(1))
        else:
            action = action_override.unsqueeze(0).expand(adapter.num_envs, -1)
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
            reward_sum += reward
            reward_term_sum += env.unwrapped.reward_manager._step_reward.detach()
            done_count += done.long()
            fall_count += env.unwrapped.reset_terminated.long()
            timeout_count += env.unwrapped.reset_time_outs.long()
            measured_steps += 1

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
