#!/usr/bin/env python3
"""Measure standing drift when the teleop action path receives an all-zero command.

This uses the same TeleopHistoryEnvCfg and 13-D teleop action layout as
scripts/teleoperation/teleop_m20_piper_keyboard.py, but feeds zeros directly so
the result does not depend on keyboard focus or GUI input.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Teleop zero-command standing drift probe")
parser.add_argument("--task", type=str, default="Isaac-M20-Piper-Teleop-History-v0")
parser.add_argument("--checkpoint", type=str, required=True, help="Low-level policy checkpoint")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=500, help="Control steps to record after warmup")
parser.add_argument("--warmup", type=int, default=50, help="Control steps discarded before recording")
parser.add_argument("--no_push", action="store_true", help="Disable random push events")
parser.add_argument(
    "--base-command",
    type=str,
    default="0,0,0",
    help='遥操动作的前三维底盘命令 "vx,vy,wz"；默认全零，也可用 "0,0.5,0.5" 测"仅 vx=0"',
)
parser.add_argument(
    "--low-speed-filter",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="是否启用低层轮/腿动作项的低速滤波（默认启用，便于 A/B 对比）",
)
parser.add_argument(
    "--standstill-hard-zero",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="全零命令时把动作项强制置零（默认关闭，保持与旧探针一致）",
)
parser.add_argument(
    "--standstill-hard-zero-scope",
    choices=("wheel", "leg", "both"),
    default="wheel",
    help=(
        "Hard-zero scope for --standstill-hard-zero (default wheel, matching the "
        "teleop default; use both to also zero the leg action)"
    ),
)
parser.add_argument(
    "--standstill-wheel-all-zero-deadband",
    type=float,
    default=None,
    help="全零命令时的轮子动作死区；不填则沿用任务配置（默认 0.6）",
)
# ── 固定姿态探针（可选）──────────────────────────────────────────────────
# 语义：先用 ramp_steps 把目标“推”到指定姿态（模拟推杆到某处），然后松杆保持，
# 再记录是否真的静止。所有偏移都是相对 reset 时的默认姿态。
parser.add_argument(
    "--body-height-delta",
    type=float,
    default=0.0,
    help="机身目标高度偏移（m，负值=下蹲；AS2W 默认 0.4466，范围 0.33~0.45）",
)
parser.add_argument("--body-pitch", type=float, default=0.0, help="机身目标 pitch 偏移（rad）")
parser.add_argument("--body-roll", type=float, default=0.0, help="机身目标 roll 偏移（rad）")
parser.add_argument("--ee-dx", type=float, default=0.0, help="EE 目标 x 偏移（body 系，m）")
parser.add_argument("--ee-dy", type=float, default=0.0, help="EE 目标 y 偏移（body 系，m）")
parser.add_argument("--ee-dz", type=float, default=0.0, help="EE 目标 z 偏移（body 系，m）")
parser.add_argument(
    "--ramp-steps",
    type=int,
    default=25,
    help="用多少步把姿态偏移推到目标（0 = 不推，直接零动作）",
)
parser.add_argument(
    "--settle-steps",
    type=int,
    default=100,
    help="到达姿态后、开始记录前的稳定步数",
)
parser.add_argument(
    "--friction",
    type=float,
    default=None,
    help="把机器人材质静/动摩擦固定为该值（默认 None=按任务默认/随机化）",
)
parser.add_argument(
    "--kick-vx",
    type=float,
    default=0.0,
    help="记录开始时给机身施加的 body-x 速度扰动（m/s），用于测恢复裕度",
)
parser.add_argument(
    "--kick-vy",
    type=float,
    default=0.0,
    help="记录开始时给机身施加的 body-y 速度扰动（m/s）",
)
parser.add_argument(
    "--kick-step",
    type=int,
    default=0,
    help="在第几个记录步施加扰动（默认 0=记录首步）",
)
parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

_ckpt = str(Path(args_cli.checkpoint).resolve())
# 不同遥操任务用不同的 key（M20: teleop_history；AS2W: as2w_teleop_history）。
# 两个都设，未使用的那个不会产生副作用，避免“看起来换了 checkpoint，实际仍用默认路径”。
os.environ["RL_TRAINING_LOW_LEVEL_POLICY_TELEOP_HISTORY"] = _ckpt
os.environ["RL_TRAINING_LOW_LEVEL_POLICY_AS2W_TELEOP_HISTORY"] = _ckpt

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import rl_training.tasks  # noqa: F401,E402


def _split_step_result(result):
    if len(result) == 5:
        obs, rew, terminated, truncated, extras = result
        return obs, rew, terminated | truncated, extras
    obs, rew, done, extras = result
    return obs, rew, done, extras


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.terminations.time_out = None
    material_term = getattr(env_cfg.events, "randomize_rigid_body_material", None)
    if args_cli.friction is not None and material_term is not None:
        friction = float(args_cli.friction)
        material_term.params["static_friction_range"] = (friction, friction)
        material_term.params["dynamic_friction_range"] = (friction, friction)
    if args_cli.no_push and hasattr(env_cfg.events, "randomize_push_robot"):
        env_cfg.events.randomize_push_robot = None
    base_command = tuple(float(x) for x in args_cli.base_command.split(","))
    if len(base_command) != 3:
        raise ValueError(f'--base-command must be "vx,vy,wz", got {args_cli.base_command!r}')
    low_level = env_cfg.actions.pre_trained_pick_action
    # 零命令语义：EE / body_pose 必须是“增量=0”，不能按绝对目标解释。
    low_level.absolute_commands = False
    low_speed_filter_available = False
    low_speed_filter_applied = False
    for name in ("low_level_leg_actions", "low_level_wheel_actions"):
        action_cfg = getattr(low_level, name, None)
        filt = getattr(action_cfg, "low_speed_filter", None) if action_cfg is not None else None
        if filt is not None:
            low_speed_filter_available = True
            filt.enabled = bool(args_cli.low_speed_filter)
            if args_cli.standstill_wheel_all_zero_deadband is not None:
                filt.all_zero_low_speed_threshold = float(
                    args_cli.standstill_wheel_all_zero_deadband
                )
            scope = args_cli.standstill_hard_zero_scope
            in_scope = (
                scope == "both"
                or (scope == "wheel" and name == "low_level_wheel_actions")
                or (scope == "leg" and name == "low_level_leg_actions")
            )
            filt.all_zero_hard_zero = bool(
                args_cli.low_speed_filter
                and args_cli.standstill_hard_zero
                and in_scope
            )
            low_speed_filter_applied = low_speed_filter_applied or bool(filt.enabled)

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.action_manager.get_term("pre_trained_pick_action").cfg.absolute_commands = False
    env.reset()

    robot = env.scene["robot"]
    # 遥操任务不带随机化事件时，直接改写机器人材质的摩擦（静/动），便于做地面 A/B。
    if args_cli.friction is not None and material_term is None:
        friction = float(args_cli.friction)
        materials = robot.root_physx_view.get_material_properties().clone()
        materials[..., 0] = friction
        materials[..., 1] = friction
        robot.root_physx_view.set_material_properties(
            materials, torch.arange(env.num_envs)
        )
    wheel_ids, wheel_names = robot.find_joints(".*wheel.*|.*_foot.*", preserve_order=True)
    n_envs = env.num_envs
    device = env.device
    action_dim = env.action_manager.total_action_dim
    teleop_action = torch.zeros(n_envs, action_dim, device=device)
    teleop_action[:, :3] = torch.tensor(base_command, device=device, dtype=torch.float32)

    body_delta_target = torch.tensor(
        [args_cli.body_height_delta, args_cli.body_pitch, args_cli.body_roll],
        device=device,
        dtype=torch.float32,
    )
    ee_delta_target = torch.tensor(
        [args_cli.ee_dx, args_cli.ee_dy, args_cli.ee_dz],
        device=device,
        dtype=torch.float32,
    )
    has_pose_offset = bool(torch.any(body_delta_target != 0) or torch.any(ee_delta_target != 0))

    # 1) 到达目标姿态：把总偏移平均摊到 ramp_steps 上（滚动积分语义下精确等于目标）
    if has_pose_offset and args_cli.ramp_steps > 0:
        ramp_action = teleop_action.clone()
        ramp_action[:, 3:6] = (ee_delta_target / float(args_cli.ramp_steps)).unsqueeze(0)
        ramp_action[:, 9:12] = (body_delta_target / float(args_cli.ramp_steps)).unsqueeze(0)
        for _ in range(args_cli.ramp_steps):
            _split_step_result(env.step(ramp_action))
    # 2) 松杆：回到全零动作，等姿态稳定
    for _ in range(args_cli.settle_steps):
        _split_step_result(env.step(teleop_action))

    for _ in range(args_cli.warmup):
        _split_step_result(env.step(teleop_action))

    pose_term = env.action_manager.get_term("pre_trained_pick_action")
    pose_cmd = pose_term._ll_command.detach().clone()
    ee_body_ids, _ = robot.find_bodies(pose_term.cfg.ee_body_name, preserve_order=True)
    ee_body_idx = ee_body_ids[0]
    print(
        "[pose] target body(h,p,r)="
        f"{pose_cmd[0, 10].item():+.3f},{pose_cmd[0, 11].item():+.3f},{pose_cmd[0, 12].item():+.3f} "
        "target ee_b="
        f"{pose_cmd[0, 3].item():+.3f},{pose_cmd[0, 4].item():+.3f},{pose_cmd[0, 5].item():+.3f}"
    )

    start_xy = robot.data.root_pos_w[:, :2].clone()
    xy_trace = []
    prev_xy = start_xy.clone()
    path_length = torch.zeros(n_envs, device=device)
    speeds = []
    yaw_rates = []
    heights = []
    pitches = []
    rolls = []
    wheel_vels = []
    wheel_taus = []
    resets = torch.zeros(n_envs, dtype=torch.long, device=device)
    falls = torch.zeros(n_envs, dtype=torch.long, device=device)
    body_cmd = env.command_manager.get_term("body_pose") if "body_pose" in env.command_manager.active_terms else None
    ee_err_accum = torch.zeros(n_envs, device=device)
    body_err_accum = torch.zeros(n_envs, device=device)

    term_names = list(env.termination_manager.active_terms)
    for step_i in range(args_cli.steps):
        if step_i == args_cli.kick_step and (args_cli.kick_vx or args_cli.kick_vy):
            kick_lin_b = robot.data.root_lin_vel_b.clone()
            kick_lin_b[:, 0] += args_cli.kick_vx
            kick_lin_b[:, 1] += args_cli.kick_vy
            kick_lin_w = math_utils.quat_apply(robot.data.root_quat_w, kick_lin_b)
            robot.write_root_velocity_to_sim(
                torch.cat([kick_lin_w, robot.data.root_ang_vel_w.clone()], dim=-1)
            )
        xy_before = robot.data.root_pos_w[:, :2].clone()
        lin_vel = robot.data.root_lin_vel_b[:, :2].clone()
        yaw_rate = robot.data.root_ang_vel_b[:, 2].clone()
        quat = robot.data.root_quat_w.clone()
        roll, pitch, _ = math_utils.euler_xyz_from_quat(quat)
        height = robot.data.root_pos_w[:, 2].clone()
        wheel_vel = robot.data.joint_vel[:, wheel_ids].clone()
        wheel_tau = robot.data.applied_torque[:, wheel_ids].clone()

        # 姿态保持误差（记录的是“命令 vs 实际”，不做额外复位屏蔽）
        ee_pos_w = robot.data.body_pos_w[:, ee_body_idx]
        ee_quat_w = robot.data.body_quat_w[:, ee_body_idx]
        ee_pos_b, _ = math_utils.subtract_frame_transforms(
            robot.data.root_pos_w, robot.data.root_quat_w, ee_pos_w, ee_quat_w
        )
        ee_err_accum += torch.linalg.norm(ee_pos_b - pose_cmd[:, 3:6], dim=1)
        body_err_accum += torch.linalg.norm(
            torch.stack(
                [
                    height - pose_cmd[:, 10],
                    pitch - pose_cmd[:, 11],
                    roll - pose_cmd[:, 12],
                ],
                dim=-1,
            ),
            dim=-1,
        )

        _, _, done, _ = _split_step_result(env.step(teleop_action))
        done = done.bool()
        xy_after = robot.data.root_pos_w[:, :2]
        xy_trace.append(xy_after.detach().cpu().clone())
        step_dist = torch.norm(xy_after - xy_before, dim=1)
        path_length += torch.where(done, torch.zeros_like(step_dist), step_dist)

        speeds.append(lin_vel.cpu())
        yaw_rates.append(yaw_rate.cpu())
        heights.append(height.cpu())
        pitches.append(pitch.cpu())
        rolls.append(roll.cpu())
        wheel_vels.append(wheel_vel.cpu())
        wheel_taus.append(wheel_tau.cpu())

        if done.any():
            resets += done.long()
            for name in term_names:
                if name in ("bad_orientation_2", "root_height_below_minimum"):
                    falls += env.termination_manager.get_term(name).bool().long() * done.long()
        prev_xy = xy_after.clone()

    vel_t = torch.stack(speeds)
    speed_t = torch.norm(vel_t, dim=-1)
    yaw_t = torch.stack(yaw_rates)
    height_t = torch.stack(heights)
    pitch_t = torch.stack(pitches)
    roll_t = torch.stack(rolls)
    wvel_t = torch.stack(wheel_vels)
    wtau_t = torch.stack(wheel_taus)
    wheel_common = wvel_t.mean(dim=-1)
    final_xy = robot.data.root_pos_w[:, :2].clone()
    no_reset = resets == 0
    net_disp = torch.norm(final_xy - start_xy, dim=1)
    xy_t = torch.stack(xy_trace) if xy_trace else torch.zeros(0, n_envs, 2)

    def _window_disp(window: int):
        if xy_t.numel() == 0 or xy_t.shape[0] <= window:
            return None
        return float(torch.norm(xy_t[-1] - xy_t[-1 - window], dim=1).mean())

    def _window_speed(window: int):
        if speed_t.numel() == 0:
            return None
        return float(speed_t[-window:].mean())

    payload = {
        "task": args_cli.task,
        "checkpoint": str(Path(args_cli.checkpoint).resolve()),
        "num_envs": n_envs,
        "action_dim": action_dim,
        "steps": args_cli.steps,
        "warmup": args_cli.warmup,
        "push_enabled": not args_cli.no_push,
        "friction_override": args_cli.friction,
        "kick": {
            "vx": args_cli.kick_vx,
            "vy": args_cli.kick_vy,
            "step": args_cli.kick_step,
        },
        "base_command": {"vx": base_command[0], "vy": base_command[1], "wz": base_command[2]},
        "low_speed_filter": bool(args_cli.low_speed_filter),
        "low_speed_filter_available": low_speed_filter_available,
        "low_speed_filter_applied": low_speed_filter_applied,
        "net_displacement_m_mean": float(net_disp.mean()),
        "net_displacement_m_per_env": [float(x) for x in net_disp],
        "path_length_m_mean": float(path_length.mean()),
        "mean_speed_mps": float(speed_t.mean()),
        "rms_speed_mps": float(torch.sqrt(torch.mean(torch.sum(vel_t**2, dim=-1)))),
        "max_speed_mps": float(speed_t.max()),
        "mean_vx_mps": float(vel_t[..., 0].mean()),
        "mean_vy_mps": float(vel_t[..., 1].mean()),
        "tracking_lin_error_mps": float(
            torch.linalg.norm(
                vel_t - torch.tensor(base_command[:2], device=vel_t.device), dim=-1
            ).mean()
        ),
        "tracking_yaw_error_radps": float((yaw_t - base_command[2]).abs().mean()),
        "mean_abs_yaw_rate_radps": float(yaw_t.abs().mean()),
        "max_abs_yaw_rate_radps": float(yaw_t.abs().max()),
        "mean_height_m": float(height_t.mean()),
        "height_std_m": float(height_t.std()),
        "mean_pitch_rad": float(pitch_t.mean()),
        "mean_roll_rad": float(roll_t.mean()),
        "resets_total": int(resets.sum()),
        "fall_terminations_total": int(falls.sum()),
        "termination_terms": term_names,
        "wheel_names": list(wheel_names),
        "wheel_vel_mean": [round(float(x), 5) for x in wvel_t.mean(dim=(0, 1)).tolist()],
        "wheel_common_mean": float(wheel_common.mean()),
        "wheel_common_abs_mean": float(wheel_common.abs().mean()),
        "wheel_torque_mean": [round(float(x), 5) for x in wtau_t.mean(dim=(0, 1)).tolist()],
        "wheel_torque_net": float(wtau_t.mean(dim=(0, 1)).sum()),
        "fully_stationary_envs": int(no_reset.sum()),
        "pose_request": {
            "body_height_delta": args_cli.body_height_delta,
            "body_pitch": args_cli.body_pitch,
            "body_roll": args_cli.body_roll,
            "ee_dx": args_cli.ee_dx,
            "ee_dy": args_cli.ee_dy,
            "ee_dz": args_cli.ee_dz,
            "ramp_steps": args_cli.ramp_steps,
            "settle_steps": args_cli.settle_steps,
        },
        "pose_command_body_mean": [round(float(x), 5) for x in pose_cmd[:, 10:13].mean(dim=0).tolist()],
        "pose_command_ee_b_mean": [round(float(x), 5) for x in pose_cmd[:, 3:6].mean(dim=0).tolist()],
        "ee_pose_error_mean_m": float((ee_err_accum / max(1, args_cli.steps)).mean()),
        "body_pose_error_mean": float((body_err_accum / max(1, args_cli.steps)).mean()),
        "envs_disp_lt_2cm": int((net_disp < 0.02).sum()),
        "mean_speed_last_100_mps": _window_speed(100),
        "mean_speed_last_50_mps": _window_speed(50),
        "net_disp_last_100_m_mean": _window_disp(100),
        "net_disp_last_50_m_mean": _window_disp(50),
        "body_pose_command_mean": (
            [float(x) for x in body_cmd.command.mean(dim=0).cpu()] if body_cmd is not None else None
        ),
    }

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args_cli.out:
        out_path = Path(args_cli.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[probe] wrote {out_path}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
    os._exit(0)
