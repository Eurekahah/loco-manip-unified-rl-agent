# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
#
"""固定命令 eval：把 3D 或 5D 命令钉死，测同命令下的回报、误差与终止构成。

为什么需要它
------------
`DEF-024` 的验收口径 (b) 是"固定命令 eval（固定 vx/vy/yaw）下 reward 与速度误差不劣于基线"。
不能拿训练日志里的 `Train/mean_reward` 当这个数字：那是**在随机命令课程上**的均值，
而命令范围随课程一路放宽（`0.1×range → vx ±2 → ±3 → ±4 → ±5 m/s`，见
`flat_env_wbc_cfg.py:WBCCurriculumCfg.base_velocity_lin_vel_x_s4..s7`）——
跨 run 比它等于"比当时采到哪些命令"，不是比策略。本脚本把命令钉在给定值上滚动，给出可比的：

* 每回合回报 / 回合长度 / 每秒回报（与 `Train/mean_reward[_/time]` 同口径，但命令固定）；
* 线速度 xy 误差与 yaw 角速度误差（与 `Metrics/base_velocity/error_vel_*` 同定义）；
* 可选 5D 机身高度/pitch 命令，以及 static/slow/fast 三种 IK 目标模式；
* 终止构成（倾角 / 高度 / 出界 / 超时）。

怎么保证"命令真的固定"
----------------------
* `resampling_time_range=(1e9, 1e9)` **并且**把命令项的 `_resample_command` 换成 no-op
  ⇒ 回合 reset 时也不会重采样；每个 control step 前还会重写一次 `vel_command_b`（双保险）。
* 训练用的是 `heading_command=True`（yaw 由航向控制器生成），eval 改成**直接给 yaw 角速度**
  （= 部署语义）；`rel_standing_envs` / `rel_heading_envs` 置 0，避免某些 env 被标成"站立"。
* 命令切换处把 `episode_length_buf` 顶到上限，强制所有 env 在同一回合边界重开，
  这样"上一档命令的回合"不会混进这一档的统计。

难度口径
--------
默认用 `-play-v0` 任务：它的 cfg 直接把 EE 目标 / 身体姿态区间放到**完整任务**（≈ 训练 s3），
并关掉 EE 目标课程与扰动课程，避免 eval 时课程从 s0 重新爬（否则"最难段谁更稳"根本测不出来）。
要测别的难度就换 `--task`（例如训练任务本身 = s0 难度，或 `Rough-...` 版本）。
push / reset 外力**保留**（= 任务原始强度），只在观测侧关掉噪声（确定性推理）。

用法
----
    python scripts/reinforcement_learning/rsl_rl/eval_fixed_command.py \
        --headless --num_envs 512 --steps 2000 --seed 42 \
        --checkpoint logs/rsl_rl/history_adaptation/2026-09-20_18-54-34_cap_noise_std/model_3999.pt

    # 多档命令（分号分隔）与 JSON 落盘
    ... --commands "1.0,0,0;3.0,0,0;0,0,0;0.8,0.6,0.6" --out /tmp/eval.json

    # 5D 固定命令：vx,vy,wz,height,pitch
    ... --commands "0.3,0,0,0.4466,0;0.6,0.2,0.3,0.40,-0.1" \
        --arm-mode slow --out /tmp/eval_5d.json

默认三档：巡航 1.0 m/s、高速 3.0 m/s、站立 0（都在训练末段 vx ±4 的范围内）。
每个 checkpoint 一个进程（一个 Isaac env），要比较多个 checkpoint 就并行/串行跑多次，
再 `--out` 出来的 JSON 合并成表。**注意**：同 `--seed` 只保证地形/EE 目标采样序列一致，
策略终止时机不同会让后续 reset 顺序分叉 —— 所以要靠多 env × 多回合平均，而不是逐帧对齐。

**选命令前先看这个 checkpoint"训练时见过多大命令"**（课程是按环境步推进的，
`iter = 步数 / num_steps_per_env(24)`）：

| 训练迭代 | vx 训练范围（时间课程） |
|---|---|
| < 3125 | 由奖励驱动课程从 ±0.1 逐步放宽（`command_levels_vel`） |
| ≥ 3125（75k 步） | ±2 m/s |
| ≥ 4167（100k 步） | ±3 m/s |
| ≥ 5208（125k 步） | ±4 m/s |
| ≥ 6250（150k 步） | ±5 m/s |

命令超出这张表 ⇒ 测到的是**外推能力**而不是跟踪质量（实测：4000-iter 的 checkpoint 在
3.0 m/s 下 reward 掉到 8.5、摔倒 25.6%，而 20000-iter 的同一策略在 3.0 m/s 下是 25.2 / 11.0%）。
所以：**跨 checkpoint 比较必须用同一个 --num_envs / --seed / --commands**，
且命令要落在**被比较双方都已经历过**的范围内。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

# 本地 cli_args（--checkpoint / --seed / --logger 等 rsl_rl 参数）
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cli_args  # noqa: E402

DEFAULT_COMMANDS = "1.0,0,0;3.0,0,0;0,0,0"

parser = argparse.ArgumentParser(description="固定命令 eval 探针（回报 / 速度误差 / 终止构成）")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=512, help="Number of environments to simulate.")
parser.add_argument(
    "--task",
    type=str,
    default="History-Adaptation-Deeprobotics-M20-play-v0",
    help="任务名；默认用 -play- 版本（完整难度、无课程漂移）",
)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point.")
parser.add_argument("--seed", type=int, default=42, help="Seed used for the environment")
parser.add_argument(
    "--steps",
    type=int,
    default=1100,
    help="每档命令记录的 control step 数；默认 1100 ≥ max_episode_length(1000)，保证每个 env 至少跑完 1 个回合",
)
parser.add_argument("--warmup", type=int, default=100, help="每档命令开始时丢弃的步数（重填 history / 过度瞬态）")
parser.add_argument(
    "--real_time",
    action="store_true",
    default=False,
    help="按仿真 step_dt 限制回放速度；本地 WebRTC 可视化时建议启用",
)
parser.add_argument(
    "--no_push",
    action="store_true",
    help="关闭随机 push/reset 外力；做零命令漂移/滤波 A/B 时建议打开，避免外力污染位移",
)
parser.add_argument(
    "--commands",
    type=str,
    default=DEFAULT_COMMANDS,
    help='分号分隔的固定命令，元素是 "vx,vy,wz" 或 "vx,vy,wz,height,pitch"',
)
parser.add_argument(
    "--arm-mode",
    choices=("keep", "static", "slow", "fast"),
    default="keep",
    help="机械臂 IK 目标模式：keep=沿用任务配置，static=固定锚点，slow/fast=不同速度的随机目标",
)
parser.add_argument("--label", type=str, default=None, help="表里的策略名（默认取 checkpoint 的父目录名）")
parser.add_argument("--out", type=str, default=None, help="把结果 JSON 写到这里")
parser.add_argument("--trajectory", action="store_true", help="Save per-environment stair trajectory including the final warmup.")
parser.add_argument(
    "--stair_metrics",
    action="store_true",
    help="记录楼梯验收所需的 root z 增益、四轮接触占比/接触力和负接触力穿地事件",
)
parser.add_argument(
    "--low-speed-filter",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="是否启用 M20 轮/腿动作项的静止低速滤波（默认启用，便于 A/B 对比）",
)
parser.add_argument(
    "--terrain-type",
    default=None,
    help="只评测一个生成的 sub-terrain，例如 flat、random_rough、boxes。",
)
parser.add_argument(
    "--difficulty-range",
    default=None,
    help="覆盖固定地形难度，格式 'low,high'。",
)
parser.add_argument(
    "--center-reset",
    action="store_true",
    default=False,
    help="reset 到地形中心，并清零初始姿态和速度。",
)
# append RSL-RL cli arguments / AppLauncher cli args
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# --checkpoint 由 cli_args.add_rsl_rl_args 提供（默认 None），这里只做"必填"校验
if args_cli.trajectory and (not args_cli.out or not args_cli.stair_metrics):
    parser.error("--trajectory requires --out and --stair_metrics")
if not args_cli.checkpoint:
    parser.error("必须给 --checkpoint <run 目录>/model_<iter>.pt（训练 checkpoint，不是 exported_deploy/）")
# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunnerHis  # noqa: E402

import rl_training.tasks  # noqa: F401,E402
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.profile import (  # noqa: E402
    AS2W_PIPERX_PROFILE,
)


def parse_commands(
    spec: str,
) -> list[tuple[float, float, float, float | None, float | None]]:
    """Parse 3D or 5D fixed commands.

    Accepted chunks are ``vx,vy,wz`` or ``vx,vy,wz,height,pitch``.  A 3D
    command keeps the task's body-pose command distribution unchanged.
    """
    out: list[tuple[float, float, float, float | None, float | None]] = []
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        vals = [float(x) for x in chunk.split(",")]
        if len(vals) == 3:
            out.append((vals[0], vals[1], vals[2], None, None))
        elif len(vals) == 5:
            out.append((vals[0], vals[1], vals[2], vals[3], vals[4]))
        else:
            raise ValueError(
                f"命令格式应为 'vx,vy,wz' 或 'vx,vy,wz,height,pitch'，收到 {chunk!r}"
            )
    if not out:
        raise ValueError("至少要给一档命令")
    return out


def _configure_arm_command(env_cfg, mode: str) -> None:
    """Set the IK target distribution before the environment is created."""
    if mode == "keep":
        return
    ee_cfg = env_cfg.commands.ee_pose
    if mode == "static":
        anchor = AS2W_PIPERX_PROFILE.ee_anchor
        ee_cfg.ranges.p_l = (anchor.p_l, anchor.p_l)
        ee_cfg.ranges.p_pitch = (anchor.p_pitch, anchor.p_pitch)
        ee_cfg.ranges.p_yaw = (anchor.p_yaw, anchor.p_yaw)
        ee_cfg.ranges.o_roll = (0.0, 0.0)
        ee_cfg.ranges.o_pitch = (0.0, 0.0)
        ee_cfg.ranges.o_yaw = (0.0, 0.0)
        ee_cfg.ranges.T_traj = (1.0, 1.0)
        ee_cfg.resampling_time_range = (1.0e9, 1.0e9)
        return

    ee_cfg.ranges.p_l = AS2W_PIPERX_PROFILE.ee_workspace[0]
    ee_cfg.ranges.p_pitch = AS2W_PIPERX_PROFILE.ee_workspace[1]
    ee_cfg.ranges.p_yaw = AS2W_PIPERX_PROFILE.ee_workspace[2]
    ee_cfg.ranges.o_roll = (-0.3927, 0.3927)
    ee_cfg.ranges.o_pitch = (-0.3927, 0.3927)
    ee_cfg.ranges.o_yaw = (-3.1416, 3.1416)
    if mode == "slow":
        ee_cfg.resampling_time_range = (4.0, 6.0)
        ee_cfg.ranges.T_traj = (1.5, 3.0)
    else:
        ee_cfg.resampling_time_range = (1.5, 3.0)
        ee_cfg.ranges.T_traj = (0.6, 1.5)


def _fmt(value: float | None, spec: str = ".3f") -> str:
    """None（该档命令没有回合跑完）不报错，直接打 ``n/a``。"""
    return "n/a" if value is None else format(value, spec)


def _configure_low_speed_filter(action_cfg, enabled: bool) -> bool:
    """Toggle the M20 low-speed filter when the task exposes one."""
    filt = getattr(action_cfg, "low_speed_filter", None) if action_cfg is not None else None
    if filt is None:
        return False
    filt.enabled = enabled
    return True


def _configure_eval_terrain(env_cfg, args) -> None:
    """Pin one terrain category and an optional center reset for comparable eval."""
    generator = env_cfg.scene.terrain.terrain_generator
    if args.terrain_type is not None:
        if generator is None:
            raise ValueError("--terrain-type requires a generated terrain task.")
        if args.terrain_type not in generator.sub_terrains:
            raise ValueError(
                f"terrain {args.terrain_type!r} not found; available="
                f"{list(generator.sub_terrains.keys())}"
            )
        selected = generator.sub_terrains[args.terrain_type]
        selected.proportion = 1.0
        generator.sub_terrains = {args.terrain_type: selected}
        generator.num_rows = 1
        generator.num_cols = 1
        generator.curriculum = False

    if args.difficulty_range is not None:
        if generator is None:
            raise ValueError("--difficulty-range requires a generated terrain task.")
        low, high = (float(value) for value in args.difficulty_range.split(","))
        if not 0.0 <= low <= high <= 1.0:
            raise ValueError("--difficulty-range must satisfy 0 <= low <= high <= 1.")
        generator.difficulty_range = (low, high)

    if args.center_reset:
        reset_term = getattr(env_cfg.events, "randomize_reset_base", None)
        if reset_term is None:
            raise ValueError("--center-reset requires randomize_reset_base.")
        pose_range = reset_term.params["pose_range"]
        for key in ("x", "y", "z", "roll", "pitch", "yaw"):
            pose_range[key] = (0.0, 0.0)
        velocity_range = reset_term.params.get("velocity_range")
        if velocity_range is not None:
            for key in tuple(velocity_range):
                velocity_range[key] = (0.0, 0.0)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """固定命令滚动一批 env，打印并（可选）保存统计。"""
    task_name = args_cli.task.split(":")[-1]
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.no_push and hasattr(env_cfg.events, "randomize_push_robot"):
        env_cfg.events.randomize_push_robot = None
    if args_cli.no_push and hasattr(env_cfg.events, "randomize_apply_external_force_torque"):
        env_cfg.events.randomize_apply_external_force_torque = None

    # ---- 固定命令：关重采样 + 直接给 yaw 角速度（部署语义）+ 观测去噪 ----
    cmd_cfg = env_cfg.commands.base_velocity
    cmd_cfg.resampling_time_range = (1.0e9, 1.0e9)
    cmd_cfg.heading_command = False
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.rel_heading_envs = 0.0
    cmd_cfg.debug_vis = False
    for group_name in vars(env_cfg.observations):
        if group_name.startswith("_"):
            continue
        group_cfg = getattr(env_cfg.observations, group_name)
        if hasattr(group_cfg, "enable_corruption"):
            group_cfg.enable_corruption = False
    low_speed_filter_applied = any(
        _configure_low_speed_filter(getattr(env_cfg.actions, name, None), bool(args_cli.low_speed_filter))
        for name in ("joint_pos", "joint_vel")
    )

    # ---- 地形：与 play.py 同一口径（关地形课程 + 固定 5x5 网格，同 seed 可复现）----
    env_cfg.scene.terrain.max_init_terrain_level = None
    if env_cfg.scene.terrain.terrain_generator is not None:
        env_cfg.scene.terrain.terrain_generator.num_rows = 5
        env_cfg.scene.terrain.terrain_generator.num_cols = 5
        env_cfg.scene.terrain.terrain_generator.curriculum = False
    _configure_eval_terrain(env_cfg, args_cli)
    _configure_arm_command(env_cfg, args_cli.arm_mode)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    unwrapped = env.unwrapped
    dt = unwrapped.step_dt
    n_envs = unwrapped.num_envs
    device = unwrapped.device

    ckpt = os.path.abspath(args_cli.checkpoint)
    label = args_cli.label or os.path.basename(os.path.dirname(ckpt))
    print(f"[INFO] task={task_name}  label={label}")
    print(f"[INFO] checkpoint={ckpt}")
    print(f"[INFO] num_envs={n_envs}  step_dt={dt:.4f}s  steps/cmd={args_cli.steps}  warmup={args_cli.warmup}")
    print(f"[INFO] low_speed_filter={bool(args_cli.low_speed_filter)}  applied={low_speed_filter_applied}")

    # load previously trained model（和 play.py 同一条路径：runner + 推理策略）
    runner = OnPolicyRunnerHis(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=device)

    term = unwrapped.command_manager.get_term("base_velocity")
    body_term = unwrapped.command_manager.get_term("body_pose")
    try:
        ee_term = unwrapped.command_manager.get_term("ee_pose")
    except ValueError:
        ee_term = None
    body_resample_original = body_term._resample_command
    # 回合 reset 也不重采样（每个 step 前还会重写一次命令缓冲，双保险）
    term._resample_command = lambda env_ids: None  # noqa: ARG005

    robot = unwrapped.scene["robot"]
    stair_sensor = None
    stair_foot_ids: list[int] = []
    stair_foot_names: list[str] = []
    stair_sensor_foot_ids: list[int] = []
    stair_front_ids: list[int] = []
    stair_rear_ids: list[int] = []
    if args_cli.stair_metrics:
        stair_sensor = unwrapped.scene.sensors.get("contact_forces")
        if stair_sensor is None:
            raise RuntimeError("--stair_metrics 需要场景中存在 contact_forces 接触传感器")
        stair_foot_ids, stair_foot_names = robot.find_bodies(".*_foot", preserve_order=True)
        stair_sensor_foot_ids, _ = stair_sensor.find_bodies(".*_foot", preserve_order=True)
        if len(stair_foot_ids) != 4 or len(stair_sensor_foot_ids) != 4:
            raise RuntimeError(
                "楼梯指标需要四个轮体："
                f"robot={stair_foot_names}, sensor={len(stair_sensor_foot_ids)}"
            )
        stair_front_ids = [i for i, name in enumerate(stair_foot_names) if name.startswith(("FL_", "FR_"))]
        stair_rear_ids = [i for i, name in enumerate(stair_foot_names) if name.startswith(("RL_", "RR_"))]
        if len(stair_front_ids) != 2 or len(stair_rear_ids) != 2:
            raise RuntimeError(f"无法从轮体名识别前后轮：{stair_foot_names}")
    term_names = list(unwrapped.termination_manager.active_terms)
    print(f"[INFO] 终止项：{term_names}")

    contact_sensor = unwrapped.scene["contact_forces"]
    wheel_body_ids, wheel_body_names = contact_sensor.find_bodies(
        AS2W_PIPERX_PROFILE.body_groups.wheel_regex,
        preserve_order=True,
    )
    wheel_action_indices: list[int] = []
    action_offset = 0
    for term_name in unwrapped.action_manager.active_terms:
        action_term = unwrapped.action_manager.get_term(term_name)
        if term_name == "joint_vel":
            wheel_action_indices = list(range(action_offset, action_offset + action_term.action_dim))
        action_offset += action_term.action_dim
    leg_action_indices = [
        index for index in range(env.num_actions) if index not in set(wheel_action_indices)
    ]
    if len(wheel_action_indices) != len(wheel_body_ids):
        raise RuntimeError(
            "Wheel action and contact dimensions differ: "
            f"actions={wheel_action_indices}, contacts={wheel_body_names}"
        )
    print(
        f"[INFO] wheel bodies={wheel_body_names} "
        f"leg action ids={leg_action_indices} wheel action ids={wheel_action_indices}"
    )

    commands = parse_commands(args_cli.commands)
    obs = env.get_observations()
    rows: list[dict] = []

    for cmd in commands:
        cmd_t = torch.tensor(cmd[:3], device=device, dtype=torch.float32).repeat(n_envs, 1)
        body_t = None
        if cmd[3] is not None and cmd[4] is not None:
            body_t = torch.tensor(
                [cmd[3], cmd[4], 0.0], device=device, dtype=torch.float32
            ).repeat(n_envs, 1)
            body_term._resample_command = lambda env_ids: None  # noqa: ARG005
        else:
            body_term._resample_command = body_resample_original

        def pin_and_step(actions: torch.Tensor | None):
            """写死命令 → （可选）施加动作 → 返回新 obs。"""
            term.vel_command_b[:] = cmd_t
            if body_t is not None:
                body_term.command[:] = body_t
            if actions is None:
                actions = torch.zeros(n_envs, env.num_actions, device=device)
            with torch.inference_mode():
                new_obs, _, _, _ = env.step(actions)
            return new_obs

        def force_episode_boundary(new_obs):
            """把 episode_length_buf 顶到上限 ⇒ 下一步所有 env 统一 reset（对齐回合边界）。"""
            unwrapped.episode_length_buf[:] = unwrapped.max_episode_length
            return pin_and_step(policy(new_obs))

        # 1) 清场（丢弃上一档命令留下的回合）→ 2) 预热（重填 history、让瞬态过去）→ 3) 再清场
        term.vel_command_b[:] = cmd_t
        if body_t is not None:
            body_term.command[:] = body_t
        obs = force_episode_boundary(obs)
        for _ in range(args_cli.warmup):
            obs = pin_and_step(policy(obs))
        obs = force_episode_boundary(obs)
        # 4) 边界 reset 后机器人还要落稳；再预热一次，位移统计才不含 reset 瞬态
        trajectory = []
        def record_trajectory():
            if args_cli.trajectory:
                root = robot.data.root_pos_w - unwrapped.scene.env_origins
                wheels = robot.data.body_pos_w[:, stair_foot_ids] - unwrapped.scene.env_origins[:, None, :]
                forces = stair_sensor.data.net_forces_w[:, stair_sensor_foot_ids]
                heading = robot.data.heading_w[:, None]
                trajectory.append(torch.cat((root, wheels.flatten(1), forces.flatten(1), heading), dim=1).clone().cpu())
        for _ in range(args_cli.warmup):
            record_trajectory()
            obs = pin_and_step(policy(obs))

        ret = torch.zeros(n_envs, device=device)
        ep_len = torch.zeros(n_envs, device=device)
        err_xy_sum = torch.zeros(n_envs, device=device)
        err_yaw_sum = torch.zeros(n_envs, device=device)
        height_err_sum = torch.zeros((), device=device)
        pitch_err_sum = torch.zeros((), device=device)
        ee_pos_err_sum = torch.zeros((), device=device)
        ee_orn_err_sum = torch.zeros((), device=device)
        metric_samples = 0
        ep_returns: list[float] = []
        ep_lengths: list[float] = []
        steps_vx: list[torch.Tensor] = []
        steps_vy: list[torch.Tensor] = []
        steps_wz: list[torch.Tensor] = []
        steps_xy: list[torch.Tensor] = []
        steps_yaw: list[torch.Tensor] = []
        steps_reward: list[torch.Tensor] = []
        steps_leg_abs: list[torch.Tensor] = []
        steps_leg_std: list[torch.Tensor] = []
        steps_wheel_abs: list[torch.Tensor] = []
        steps_wheel_std: list[torch.Tensor] = []
        steps_wheel_contacts: list[torch.Tensor] = []
        actual_yaw = []
        actual_command = []
        unwrapped_heading = torch.zeros(n_envs, device=device)
        previous_heading = robot.data.heading_w.clone()
        term_counts = {name: 0 for name in term_names}
        start_xy = robot.data.root_pos_w[:, :2].clone()
        start_heading = robot.data.heading_w.clone()
        stair_state = None
        if args_cli.stair_metrics:
            stair_state = {
                "start_root_z": robot.data.root_pos_w[:, 2].clone(),
                "root_z_gain_sum": torch.zeros(n_envs, device=device),
                "root_z_gain_max": torch.zeros(n_envs, device=device),
                "wheel_force_z_sum": torch.zeros(n_envs, 4, device=device),
                "wheel_contact_steps": torch.zeros(n_envs, 4, device=device),
                "wheel_min_force_z": torch.full((n_envs, 4), float("inf"), device=device),
                "wheel_center_z_sum": torch.zeros(n_envs, 4, device=device),
                "samples": 0,
            }

        for _ in range(args_cli.steps):
            step_started = time.perf_counter()
            record_trajectory()
            # 误差用"动作施加前"的状态算，避免把 done env 的 reset 状态算进来
            lin_vel = robot.data.root_lin_vel_b[:, :2].clone()
            ang_vel_z = robot.data.root_ang_vel_b[:, 2].clone()
            err_xy = torch.norm(cmd_t[:, :2] - lin_vel, dim=-1)
            err_yaw = torch.abs(cmd_t[:, 2] - ang_vel_z)
            actual_yaw.append(ang_vel_z.clone())
            actual_command.append(term.command[:, 2].clone())
            heading = robot.data.heading_w.clone()
            delta = heading - previous_heading
            unwrapped_heading += torch.atan2(torch.sin(delta), torch.cos(delta))
            previous_heading = heading
            if stair_state is not None:
                root_z_gain = robot.data.root_pos_w[:, 2] - stair_state["start_root_z"]
                stair_state["root_z_gain_sum"] += root_z_gain
                stair_state["root_z_gain_max"] = torch.maximum(
                    stair_state["root_z_gain_max"], root_z_gain
                )
                wheel_center_z = robot.data.body_pos_w[:, stair_foot_ids, 2]
                stair_state["wheel_center_z_sum"] += (
                    wheel_center_z - unwrapped.scene.env_origins[:, 2:3]
                )
                wheel_forces_z_history = stair_sensor.data.net_forces_w_history[
                    :, :, stair_sensor_foot_ids, 2
                ]
                wheel_forces_z = wheel_forces_z_history[:, -1, :]
                stair_state["wheel_force_z_sum"] += wheel_forces_z
                stair_state["wheel_contact_steps"] += (wheel_forces_z > 5.0).float()
                stair_state["wheel_min_force_z"] = torch.minimum(
                    stair_state["wheel_min_force_z"],
                    wheel_forces_z_history.amin(dim=1),
                )
                stair_state["samples"] += 1
            term.vel_command_b[:] = cmd_t
            if body_t is not None:
                body_term.command[:] = body_t
            with torch.inference_mode():
                actions = policy(obs)
                leg_actions = actions[:, leg_action_indices]
                wheel_actions = actions[:, wheel_action_indices]
                obs, rew, dones, _ = env.step(actions)
            wheel_forces = contact_sensor.data.net_forces_w_history[
                :, :, wheel_body_ids, :
            ].norm(dim=-1).max(dim=1)[0]
            body_metrics = getattr(body_term, "metrics", {})
            height_metric = body_metrics.get("height_error_mean")
            pitch_metric = body_metrics.get("pitch_error_mean")
            if isinstance(height_metric, torch.Tensor) and isinstance(pitch_metric, torch.Tensor):
                height_err_sum += height_metric.float().mean()
                pitch_err_sum += pitch_metric.float().mean()
            if ee_term is not None:
                ee_metrics = getattr(ee_term, "metrics", {})
                ee_pos_metric = ee_metrics.get("position_error")
                ee_orn_metric = ee_metrics.get("orientation_error")
                if isinstance(ee_pos_metric, torch.Tensor) and isinstance(ee_orn_metric, torch.Tensor):
                    ee_pos_err_sum += ee_pos_metric.float().mean()
                    ee_orn_err_sum += ee_orn_metric.float().mean()
            metric_samples += 1
            ret += rew
            ep_len += 1.0
            err_xy_sum += err_xy
            err_yaw_sum += err_yaw
            steps_vx.append((cmd_t[:, 0] - lin_vel[:, 0]).abs().mean())
            steps_vy.append((cmd_t[:, 1] - lin_vel[:, 1]).abs().mean())
            steps_wz.append(err_yaw.mean())
            steps_xy.append(err_xy.mean().detach())
            steps_yaw.append(err_yaw.mean().detach())
            steps_reward.append(rew.mean())
            steps_leg_abs.append(leg_actions.abs().mean(dim=-1).mean())
            steps_leg_std.append(leg_actions.std(dim=-1).mean())
            steps_wheel_abs.append(wheel_actions.abs().mean(dim=-1).mean())
            steps_wheel_std.append(wheel_actions.std(dim=-1).mean())
            steps_wheel_contacts.append((wheel_forces > 1.0).sum(dim=-1).float().mean())

            done = dones.bool()
            if done.any():
                for name in term_names:
                    term_counts[name] += int(unwrapped.termination_manager.get_term(name)[done].sum())
                for i in done.nonzero(as_tuple=True)[0].tolist():
                    ep_returns.append(float(ret[i]))
                    ep_lengths.append(float(ep_len[i]))
                ret[done] = 0.0
                ep_len[done] = 0.0
                err_xy_sum[done] = 0.0
                err_yaw_sum[done] = 0.0
            if args_cli.real_time:
                sleep_time = dt - (time.perf_counter() - step_started)
                if sleep_time > 0:
                    time.sleep(sleep_time)

        if args_cli.trajectory:
            import numpy as np
            record_trajectory()
            if not args_cli.out or not args_cli.stair_metrics:
                raise ValueError("--trajectory requires --out and --stair_metrics")
            np.save(f"{args_cli.out}.cmd{len(rows)}.npy", torch.stack(trajectory).numpy())
        n_ep = len(ep_returns)
        disp_xy = float(torch.norm(robot.data.root_pos_w[:, :2] - start_xy, dim=1).mean())
        disp_yaw = float((robot.data.heading_w - start_heading).abs().mean())
        stair_metrics = None
        if stair_state is not None:
            samples = max(int(stair_state["samples"]), 1)
            root_z_gain = robot.data.root_pos_w[:, 2] - stair_state["start_root_z"]
            wheel_contact_fraction = stair_state["wheel_contact_steps"] / samples
            wheel_mean_force_z = stair_state["wheel_force_z_sum"] / samples
            wheel_mean_center_z = stair_state["wheel_center_z_sum"] / samples
            wheel_center_z = robot.data.body_pos_w[:, stair_foot_ids, 2] - unwrapped.scene.env_origins[:, 2:3]
            stair_metrics = {
                "root_z_gain_mean_m": float(root_z_gain.mean()),
                "root_z_gain_p50_m": float(torch.quantile(root_z_gain, 0.5)),
                "root_z_gain_max_mean_m": float(stair_state["root_z_gain_max"].mean()),
                "root_z_gain_step_mean_m": float(stair_state["root_z_gain_sum"].mean() / samples),
                "wheel_contact_fraction": {
                    name: float(wheel_contact_fraction[:, i].mean())
                    for i, name in enumerate(stair_foot_names)
                },
                "wheel_mean_contact_fz_n": {
                    name: float(wheel_mean_force_z[:, i].mean())
                    for i, name in enumerate(stair_foot_names)
                },
                "wheel_min_contact_fz_n": {
                    name: float(stair_state["wheel_min_force_z"][:, i].min())
                    for i, name in enumerate(stair_foot_names)
                },
                "wheel_center_z_rel_origin_end_m": {
                    name: float(wheel_center_z[:, i].mean())
                    for i, name in enumerate(stair_foot_names)
                },
                "wheel_center_z_rel_origin_mean_m": {
                    name: float(wheel_mean_center_z[:, i].mean())
                    for i, name in enumerate(stair_foot_names)
                },
                "front_contact_fraction": float(
                    wheel_contact_fraction[:, stair_front_ids].mean()
                ),
                "rear_contact_fraction": float(
                    wheel_contact_fraction[:, stair_rear_ids].mean()
                ),
                "rear_to_front_contact_fraction": float(
                    wheel_contact_fraction[:, stair_rear_ids].mean()
                    / wheel_contact_fraction[:, stair_front_ids].mean().clamp(min=1.0e-6)
                ),
                "front_mean_contact_fz_n": float(
                    wheel_mean_force_z[:, stair_front_ids].mean()
                ),
                "rear_mean_contact_fz_n": float(
                    wheel_mean_force_z[:, stair_rear_ids].mean()
                ),
                "penetration_env_fraction": float(
                    (stair_state["wheel_min_force_z"] < -1000.0).any(dim=1).float().mean()
                ),
                "min_contact_fz_n": float(stair_state["wheel_min_force_z"].min()),
            }
        row = {
            "label": label,
            "checkpoint": ckpt,
            "task": task_name,
            "command": {
                "vx": cmd[0],
                "vy": cmd[1],
                "wz": cmd[2],
                "height": cmd[3],
                "pitch": cmd[4],
                "roll": 0.0 if cmd[3] is not None else None,
            },
            "episodes": n_ep,
            "ep_return": float(sum(ep_returns) / n_ep) if n_ep else None,
            "ep_length": float(sum(ep_lengths) / n_ep) if n_ep else None,
            "return_per_s": (
                float(sum(ep_returns) / n_ep) / (float(sum(ep_lengths) / n_ep) * dt) if n_ep else None
            ),
            "mean_step_reward": float(torch.stack(steps_reward).mean()),
            "err_vel_vx": float(torch.stack(steps_vx).mean()),
            "err_vel_vy": float(torch.stack(steps_vy).mean()),
            "err_vel_wz": float(torch.stack(steps_wz).mean()),
            "err_vel_xy": float(torch.stack(steps_xy).mean()),
            "err_vel_yaw": float(torch.stack(steps_yaw).mean()),
            "leg_action_abs": float(torch.stack(steps_leg_abs).mean()),
            "leg_action_std": float(torch.stack(steps_leg_std).mean()),
            "wheel_action_abs": float(torch.stack(steps_wheel_abs).mean()),
            "wheel_action_std": float(torch.stack(steps_wheel_std).mean()),
            "wheel_contact_count": float(torch.stack(steps_wheel_contacts).mean()),
            "actual_yaw_mean": float(torch.stack(actual_yaw).mean()),
            "actual_yaw_env_means": torch.stack(actual_yaw).mean(0).tolist(),
            "actual_command_yaw_mean": float(torch.stack(actual_command).mean()),
            "yaw_mae_env": (torch.stack(actual_yaw) - cmd_t[:, 2]).abs().mean(0).tolist(),
            "yaw_sign_hit": float((torch.stack(actual_yaw) * cmd_t[:, 2] > 0).float().mean()) if cmd[2] else None,
            "unwrapped_heading_env": unwrapped_heading.tolist(),
            "body_height_error_m": float(height_err_sum / max(metric_samples, 1)),
            "body_pitch_error_rad": float(pitch_err_sum / max(metric_samples, 1)),
            "ee_position_error_m": float(ee_pos_err_sum / max(metric_samples, 1)),
            "ee_orientation_error_rad": float(ee_orn_err_sum / max(metric_samples, 1)),
            "disp_xy": disp_xy,
            "disp_yaw": disp_yaw,
            "termination_rate": {k: (v / n_ep if n_ep else None) for k, v in term_counts.items()},
            "termination_counts": term_counts,
            "stair_metrics": stair_metrics,
        }
        rows.append(row)
        print(
            f"[RESULT] cmd=({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}"
            + (
                f",{cmd[3]:.4f},{cmd[4]:+.3f})"
                if cmd[3] is not None and cmd[4] is not None
                else ")"
            )
            + "  "
            f"episodes={n_ep}  ep_return={_fmt(row['ep_return'])}  ep_len={_fmt(row['ep_length'], '.1f')}  "
            f"reward/step={row['mean_step_reward']:.4f}  "
            f"err_vx/vy/wz={row['err_vel_vx']:.4f}/{row['err_vel_vy']:.4f}/{row['err_vel_wz']:.4f}  "
            f"action_abs leg/wheel={row['leg_action_abs']:.4f}/{row['wheel_action_abs']:.4f}  "
            f"wheel_contacts={row['wheel_contact_count']:.4f}  "
            f"err_xy={row['err_vel_xy']:.4f}  err_yaw={row['err_vel_yaw']:.4f}  "
            f"height_err={row['body_height_error_m']:.4f}m  pitch_err={row['body_pitch_error_rad']:.4f}rad  "
            f"ee_pos={row['ee_position_error_m']:.4f}m  "
            f"disp_xy={row['disp_xy']:.3f}m  disp_yaw={row['disp_yaw']:.3f}rad  "
            f"摔倒={sum(term_counts.get(k, 0) for k in ('bad_orientation_2', 'root_height_below_minimum')) / max(n_ep, 1):.4f}"
        )
        if stair_metrics is not None:
            print(
                f"[STAIR] z_gain={stair_metrics['root_z_gain_mean_m']:+.3f}m  "
                f"contact_front={stair_metrics['front_contact_fraction']:.3f}  "
                f"contact_rear={stair_metrics['rear_contact_fraction']:.3f}  "
                f"min_fz={stair_metrics['min_contact_fz_n']:+.1f}N  "
                f"penetration_envs={stair_metrics['penetration_env_fraction']:.3f}"
            )

    # ---------------- 汇总表（Markdown） ----------------
    print("\n### 固定命令 eval —— " + label)
    print()
    print("| 命令 (vx,vy,wz[,height,pitch]) | 回合数 | 每回合回报 | 回合长度 | 回报/秒 | `error_vel_xy` | `error_vel_yaw` | 摔倒率 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        c = r["command"]
        fall = sum(r["termination_counts"].get(k, 0) for k in ("bad_orientation_2", "root_height_below_minimum"))
        fall_rate = fall / r["episodes"] if r["episodes"] else float("nan")
        print(
            f"| ({c['vx']:+.2f},{c['vy']:+.2f},{c['wz']:+.2f}) | {r['episodes']} | "
            f"{_fmt(r['ep_return'])} | {_fmt(r['ep_length'], '.1f')} | {_fmt(r['return_per_s'])} | "
            f"{r['err_vel_xy']:.4f} | {r['err_vel_yaw']:.4f} | {fall_rate:.4f} |"
        )
    print()
    print("[INFO] 终止构成（次数）：")
    for r in rows:
        c = r["command"]
        print(f"  - ({c['vx']:+.2f},{c['vy']:+.2f},{c['wz']:+.2f}) {r['termination_counts']}")

    if args_cli.out:
        payload = {
            "label": label,
            "checkpoint": ckpt,
            "task": task_name,
            "num_envs": n_envs,
            "seed": args_cli.seed,
            "steps_per_command": args_cli.steps,
            "warmup": args_cli.warmup,
            "step_dt": dt,
            "low_speed_filter": bool(args_cli.low_speed_filter),
            "low_speed_filter_applied": low_speed_filter_applied,
            "stair_metrics_enabled": bool(args_cli.stair_metrics),
            "results": rows,
        }
        out_path = os.path.abspath(args_cli.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[INFO] 已写入 {out_path}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
