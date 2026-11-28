#!/usr/bin/env python3
"""零高层动作探针：测 M20 / AS2W 遥操低层策略在 ``cmd=(0,0,0)`` 下的静止质量。

直接复用遥操 env 的动作路径（13 维高层动作全零 → base_velocity / EE / body_pose
都是“默认/当前”语义），因此比在低层任务里手动钉命令更接近部署。关键设置：

* ``term.cfg.absolute_commands = False``（否则 EE/body 命令可能不是零增量）；
* ``--filter cfg|soft|off|hardzero`` 可做低速滤波 A/B；默认沿用任务配置；
* warmup 40 + 300 步（6 s @ 50 Hz），记录净位移 / 速度 / 轮速共模 / 轮力矩。

用法::

    python scripts/reinforcement_learning/rsl_rl/probe_zero_bias.py \
        --headless --task Isaac-M20-Piper-Teleop-History-v0 \
        --checkpoint logs/.../exported_deploy/policy.pt --steps 300 --out zero.json

    python scripts/reinforcement_learning/rsl_rl/probe_zero_bias.py \
        --headless --task Isaac-AS2W-PiperX-Teleop-History-v0 \
        --checkpoint logs/.../exported_deploy/policy.pt --steps 300
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description="Zero high-level action standing probe")
p.add_argument("--task", required=True)
p.add_argument("--checkpoint", required=True, help="低层导出策略（exported_deploy/policy.pt）")
p.add_argument("--num_envs", type=int, default=1)
p.add_argument("--steps", type=int, default=300, help="记录步数（默认 300 = 6 s @ 50 Hz）")
p.add_argument("--warmup", type=int, default=40)
p.add_argument("--filter", default="cfg", choices=("cfg", "soft", "off", "hardzero"))
p.add_argument("--no_push", action="store_true", help="关闭随机 push（零命令探针建议打开）")
p.add_argument("--seed", type=int, default=None, help="固定 seed（默认不设，便于观察分布）")
p.add_argument("--out", type=str, default=None, help="JSON 输出路径")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = False

# 遥操 env 通过环境变量解析低层 policy；M20 用 teleop_history，AS2W 用 as2w_teleop_history。
_ckpt = str(Path(a.checkpoint).resolve())
os.environ["RL_TRAINING_LOW_LEVEL_POLICY_TELEOP_HISTORY"] = _ckpt
os.environ["RL_TRAINING_LOW_LEVEL_POLICY_AS2W_TELEOP_HISTORY"] = _ckpt

app = AppLauncher(a).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg

import rl_training.tasks  # noqa: F401


def _step(env, action):
    result = env.step(action)
    if len(result) == 5:
        obs, rew, terminated, truncated, extras = result
        return obs, rew, terminated | truncated, extras
    obs, rew, done, extras = result
    return obs, rew, done, extras


def main() -> None:
    cfg = parse_env_cfg(a.task, device=a.device, num_envs=a.num_envs)
    if a.seed is not None:
        cfg.seed = int(a.seed)
    cfg.terminations.time_out = None
    if a.no_push and getattr(cfg, "events", None) is not None:
        for name in ("randomize_push_robot", "randomize_apply_external_force_torque"):
            if hasattr(cfg.events, name):
                setattr(cfg.events, name, None)

    term_cfg = cfg.actions.pre_trained_pick_action
    term_cfg.absolute_commands = False
    leg_term_cfg = getattr(term_cfg, "low_level_leg_actions", None)
    wheel_term_cfg = getattr(term_cfg, "low_level_wheel_actions", None)
    leg_filt = getattr(leg_term_cfg, "low_speed_filter", None)
    wheel_filt = getattr(wheel_term_cfg, "low_speed_filter", None)
    if leg_filt is not None and wheel_filt is not None:
        if a.filter == "off":
            leg_filt.enabled = False
            wheel_filt.enabled = False
        elif a.filter == "soft":
            leg_filt.enabled = True
            wheel_filt.enabled = True
            wheel_filt.all_zero_hard_zero = False
        elif a.filter == "hardzero":
            leg_filt.enabled = True
            wheel_filt.enabled = True
            wheel_filt.all_zero_hard_zero = True

    env = gym.make(a.task, cfg=cfg).unwrapped
    term = env.action_manager.get_term("pre_trained_pick_action")
    term.cfg.absolute_commands = False
    robot = env.scene["robot"]
    wheel_ids, wheel_names = robot.find_joints(".*wheel.*|.*_foot.*")
    body_ids, body_names = robot.find_bodies(".*wheel.*|.*_foot.*")

    # 12 维 TeleopLLAction + 1 维夹爪；直接用 ActionManager 的总维度最稳。
    action_dim = int(getattr(env.action_manager, "total_action_dim", term.action_dim + 1))
    zeros = torch.zeros(env.num_envs, action_dim, device=env.device)

    def filt_str(f):
        if f is None:
            return "None"
        return (
            f"enabled={f.enabled} cmd_thr={f.command_threshold} "
            f"dead={f.low_speed_threshold} cut={f.cutoff_hz} "
            f"az_dead={f.all_zero_low_speed_threshold} az_cut={f.all_zero_cutoff_hz} "
            f"az_hard={f.all_zero_hard_zero}"
        )

    print(f"[cfg] task={a.task}  filter_mode={a.filter}  action_dim={action_dim}")
    print(f"[cfg] leg_filter={filt_str(leg_filt)}")
    print(f"[cfg] wheel_filter={filt_str(wheel_filt)}")
    print(f"[cfg] wheel_joints={wheel_names}")

    env.reset()
    for _ in range(a.warmup):
        _step(env, zeros)

    start_xy = robot.data.root_pos_w[:, :2].clone()
    wvel, tau, base, ang, height, disp, done_count = [], [], [], [], [], [], 0
    for _ in range(a.steps):
        _, _, done, _ = _step(env, zeros)
        done_count += int(done.sum().item())
        wvel.append(robot.data.joint_vel[:, wheel_ids].detach().cpu())
        tau.append(robot.data.applied_torque[:, wheel_ids].detach().cpu())
        base.append(robot.data.root_lin_vel_b[:, :2].detach().cpu())
        ang.append(robot.data.root_ang_vel_b[:, 2].detach().cpu())
        height.append(robot.data.root_pos_w[:, 2].detach().cpu())
        disp.append(torch.linalg.norm(robot.data.root_pos_w[:, :2] - start_xy, dim=1).detach().cpu())

    wvel_t = torch.stack(wvel)            # (T, N, 4)
    tau_t = torch.stack(tau)              # (T, N, 4)
    base_t = torch.stack(base)            # (T, N, 2)
    yaw_t = torch.stack(ang)              # (T, N)
    disp_t = torch.stack(disp)            # (T, N)
    speed = torch.linalg.norm(base_t, dim=-1)
    common = wvel_t.mean(dim=-1)          # (T, N)

    out = {
        "task": a.task,
        "checkpoint": str(Path(a.checkpoint).resolve()),
        "num_envs": int(env.num_envs),
        "steps": int(a.steps),
        "warmup": int(a.warmup),
        "filter_mode": a.filter,
        "disp_xy_mean": float(disp_t[-1].mean()),
        "disp_xy_max": float(disp_t[-1].max()),
        "speed_xy_mean": float(speed.mean()),
        "yaw_abs_mean": float(yaw_t.abs().mean()),
        "wheel_vel_mean": [round(float(x), 5) for x in wvel_t.mean(dim=(0, 1)).tolist()],
        "wheel_common_mean": float(common.mean()),
        "wheel_common_abs_mean": float(common.abs().mean()),
        "wheel_torque_mean": [round(float(x), 5) for x in tau_t.mean(dim=(0, 1)).tolist()],
        "wheel_torque_net": float(tau_t.mean(dim=(0, 1)).sum()),
        "base_height_mean": float(torch.stack(height).mean()),
        "done_count": done_count,
        "done_rate_per_step": float(done_count / max(a.steps * env.num_envs, 1)),
    }

    print(
        f"[result] disp_xy={out['disp_xy_mean']:.4f} m (max {out['disp_xy_max']:.4f})  "
        f"|v_xy|={out['speed_xy_mean']:.4f} m/s  |yaw|={out['yaw_abs_mean']:.4f} rad/s  "
        f"done={done_count}"
    )
    print(f"[result] wheel_vel_mean={out['wheel_vel_mean']}  common={out['wheel_common_mean']:+.4f} "
          f"|common|={out['wheel_common_abs_mean']:.4f}")
    print(f"[result] wheel_torque_mean={out['wheel_torque_mean']}  net={out['wheel_torque_net']:+.4f}")
    print(f"[result] base_height_mean={out['base_height_mean']:.4f}")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[out] {a.out}")

    env.close()
    app.close()


if __name__ == "__main__":
    main()
