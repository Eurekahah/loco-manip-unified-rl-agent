#!/usr/bin/env python3
"""低层零命令 / 运动命令探针（M20 / AS2W history 策略通用）。

与 ``probe_zero_bias.py`` 的区别：那个探针走遥操 env + 13 维高层动作全零；
本探针直接跑**低层** env，加载训练 checkpoint（``model_*.pt``，含
``model_state_dict``），并显式把三类命令都钉死：

* ``base_velocity`` = (0, 0, 0)（``--mode zero``）；
* ``body_pose``     = 默认站立高度 + pitch/roll 0；
* ``ee_pose``       = ``target_blend_{pos,orn}=0``，即保持复位时的默认末端位姿。

因此它测的是"策略在没有外部运动指令时的自持能力"，不依赖遥操包装层。

``--mode tracking`` 额外测 (0.5,0,0) / (0,0.5,0) / (0,0,0.5) 三组 3 s 跟踪，
用来确认静止训练没有把运动能力练坏。

用法::

    python scripts/reinforcement_learning/rsl_rl/probe_zero_cmd_lowlevel.py \
        --headless --task History-Adaptation-AS2W-PiperX-StandstillAnchor-play-v0 \
        --checkpoint logs/.../model_19999.pt --num_envs 64 --mode both --out x.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description="Low-level zero-command / tracking probe")
p.add_argument("--task", required=True)
p.add_argument("--checkpoint", required=True, help="训练 checkpoint（model_*.pt，含 model_state_dict）")
p.add_argument("--num_envs", type=int, default=64)
p.add_argument("--steps", type=int, default=300, help="零命令记录步数（300 = 6 s @ 50 Hz）")
p.add_argument("--track_steps", type=int, default=150, help="每组运动命令记录步数（150 = 3 s）")
p.add_argument("--warmup", type=int, default=40)
p.add_argument("--mode", choices=("zero", "tracking", "both"), default="zero")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--zero_height", type=float, default=None, help="零命令目标高度；默认用 body_pose.default_height")
p.add_argument("--allow_push", action="store_true", help="保留训练期的推挤/外力事件（默认关闭）")
p.add_argument("--out", type=str, default=None, help="JSON 输出路径")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = False

app = AppLauncher(a).app

import gymnasium as gym
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from rsl_rl.runners import OnPolicyRunnerHis

import rl_training.tasks  # noqa: F401


def _pin_zero_commands(cfg) -> None:
    bv = cfg.commands.base_velocity
    bv.ranges.lin_vel_x = (0.0, 0.0)
    bv.ranges.lin_vel_y = (0.0, 0.0)
    bv.ranges.ang_vel_z = (0.0, 0.0)
    bv.resampling_time_range = (1.0e9, 1.0e9)
    for name in ("rel_zero_cmd_envs", "rel_only_lin_x_envs", "rel_only_lin_y_envs", "rel_only_ang_z_envs"):
        if hasattr(bv, name):
            setattr(bv, name, 1.0 if name == "rel_zero_cmd_envs" else 0.0)
    if hasattr(bv, "near_zero_cmd_deadband"):
        bv.near_zero_cmd_deadband = 0.0

    bp = cfg.commands.body_pose
    height = float(a.zero_height) if a.zero_height is not None else float(bp.default_height)
    bp.height_range = (height, height)
    bp.pitch_range = (0.0, 0.0)
    bp.roll_range = (0.0, 0.0)
    bp.rel_default_pose_envs = 1.0
    bp.resampling_time_range = (1.0e9, 1.0e9)

    ee = cfg.commands.ee_pose
    ee.target_blend_pos = 0.0
    ee.target_blend_orn = 0.0
    ee.resampling_time_range = (1.0e9, 1.0e9)


def _prepare_cfg(cfg) -> None:
    cfg.seed = a.seed
    cfg.terminations.time_out = None
    cfg.curriculum = None
    for group_name in vars(cfg.observations):
        group = getattr(cfg.observations, group_name)
        if hasattr(group, "enable_corruption"):
            group.enable_corruption = False
    if not a.allow_push and getattr(cfg, "events", None) is not None:
        for name in ("randomize_push_robot", "randomize_apply_external_force_torque", "push_robot"):
            if hasattr(cfg.events, name):
                setattr(cfg.events, name, None)
    _pin_zero_commands(cfg)


def _step(env, obs, policy):
    with torch.inference_mode():
        actions = policy(obs)
        obs, _, dones, extras = env.step(actions)
    return obs, dones.bool(), extras


def _set_base_cmd(env, cmd: tuple[float, float, float]) -> None:
    term = env.command_manager.get_term("base_velocity")
    term.command[:, 0] = cmd[0]
    term.command[:, 1] = cmd[1]
    term.command[:, 2] = cmd[2]
    term.time_left[:] = 1.0e9


def _wheel_ids(robot):
    ids, names = robot.find_joints(".*wheel.*|.*_foot.*", preserve_order=True)
    return ids, names


def _run_zero(env, policy, robot, wheel_ids):
    obs = env.get_observations()
    for _ in range(a.warmup):
        obs, _, _ = _step(env, obs, policy)
    start_xy = robot.data.root_pos_w[:, :2].clone()
    traj = {"wvel": [], "tau": [], "vel": [], "yaw": [], "height": []}
    done_any = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    done_count = 0
    for _ in range(a.steps):
        obs, done, _ = _step(env, obs, policy)
        done_any |= done
        done_count += int(done.sum().item())
        traj["wvel"].append(robot.data.joint_vel[:, wheel_ids].detach().cpu())
        traj["tau"].append(robot.data.applied_torque[:, wheel_ids].detach().cpu())
        traj["vel"].append(robot.data.root_lin_vel_b[:, :2].detach().cpu())
        traj["yaw"].append(robot.data.root_ang_vel_b[:, 2].detach().cpu())
        traj["height"].append(robot.data.root_pos_w[:, 2].detach().cpu())
    disp = torch.linalg.norm(robot.data.root_pos_w[:, :2] - start_xy, dim=1).detach().cpu()
    wvel = torch.stack(traj["wvel"]); tau = torch.stack(traj["tau"])
    vel = torch.stack(traj["vel"]); yaw = torch.stack(traj["yaw"])
    speed = torch.linalg.norm(vel, dim=-1)
    common = wvel.mean(dim=-1)
    valid = ~done_any.detach().cpu()
    return {
        "steps": int(a.steps),
        "warmup": int(a.warmup),
        "disp_xy_mean": float(disp[valid].mean()) if valid.any() else float("nan"),
        "disp_xy_max": float(disp[valid].max()) if valid.any() else float("nan"),
        "disp_xy_mean_all": float(disp.mean()),
        "speed_xy_mean": float(speed[:, valid].mean()) if valid.any() else float("nan"),
        "yaw_abs_mean": float(yaw[:, valid].abs().mean()) if valid.any() else float("nan"),
        "wheel_vel_mean": [round(float(x), 5) for x in wvel[:, valid].mean(dim=(0, 1)).tolist()],
        "wheel_common_mean": float(common[:, valid].mean()) if valid.any() else float("nan"),
        "wheel_common_abs_mean": float(common[:, valid].abs().mean()) if valid.any() else float("nan"),
        "wheel_torque_mean": [round(float(x), 5) for x in tau[:, valid].mean(dim=(0, 1)).tolist()],
        "wheel_torque_net": float(tau[:, valid].mean(dim=(0, 1)).sum()) if valid.any() else float("nan"),
        "base_height_mean": float(torch.stack(traj["height"])[:, valid].mean()) if valid.any() else float("nan"),
        "done_count": done_count,
        "valid_envs": int(valid.sum()),
        "done_rate_per_env": float(done_any.float().mean()),
    }


def _run_tracking(env, policy, robot, cmd):
    env.reset()
    _set_base_cmd(env, cmd)
    obs = env.get_observations()
    for _ in range(a.warmup):
        _set_base_cmd(env, cmd)
        obs, _, _ = _step(env, obs, policy)
    start_xy = robot.data.root_pos_w[:, :2].clone()
    vel, yaw = [], []
    done_any = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(a.track_steps):
        _set_base_cmd(env, cmd)
        obs, done, _ = _step(env, obs, policy)
        done_any |= done
        vel.append(robot.data.root_lin_vel_b[:, :2].detach().cpu())
        yaw.append(robot.data.root_ang_vel_b[:, 2].detach().cpu())
    vel = torch.stack(vel); yaw = torch.stack(yaw)
    disp = torch.linalg.norm(robot.data.root_pos_w[:, :2] - start_xy, dim=1).detach().cpu()
    cmd_xy = torch.tensor(cmd[:2], device=vel.device)
    err_lin = torch.linalg.norm(vel - cmd_xy, dim=-1)
    valid = ~done_any.detach().cpu()
    return {
        "cmd": list(cmd),
        "steps": int(a.track_steps),
        "mean_vx": float(vel[..., 0][:, valid].mean()) if valid.any() else float("nan"),
        "mean_vy": float(vel[..., 1][:, valid].mean()) if valid.any() else float("nan"),
        "mean_yaw": float(yaw[:, valid].mean()) if valid.any() else float("nan"),
        "err_lin_mean": float(err_lin[:, valid].mean()) if valid.any() else float("nan"),
        "err_yaw_mean": float((yaw[:, valid] - cmd[2]).abs().mean()) if valid.any() else float("nan"),
        "disp_xy_mean": float(disp[valid].mean()) if valid.any() else float("nan"),
        "done_count": int(done_any.sum().item()),
    }


def main() -> None:
    cfg = parse_env_cfg(a.task, device=a.device, num_envs=a.num_envs)
    _prepare_cfg(cfg)
    agent_cfg = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point")
    agent_cfg.algorithm.standstill_anchor_coef = 0.0  # 探针不需要参考策略
    agent_cfg.device = a.device

    env = gym.make(a.task, cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunnerHis(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(a.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    robot = env.unwrapped.scene["robot"]
    wheel_ids, wheel_names = _wheel_ids(robot)

    print(f"[cfg] task={a.task} mode={a.mode} envs={env.num_envs} wheels={wheel_names}")
    out = {
        "task": a.task,
        "checkpoint": str(Path(a.checkpoint).resolve()),
        "num_envs": int(env.num_envs),
        "seed": int(a.seed),
        "wheel_names": list(wheel_names),
    }
    if a.mode in ("zero", "both"):
        env.reset()
        out["zero"] = _run_zero(env, policy, robot, wheel_ids)
        z = out["zero"]
        print(f"[zero] disp_xy={z['disp_xy_mean']:.4f} m (max {z['disp_xy_max']:.4f})  "
              f"|v_xy|={z['speed_xy_mean']:.4f} m/s  |yaw|={z['yaw_abs_mean']:.4f} rad/s  "
              f"done_envs={z['valid_envs']}/{env.num_envs} done_steps={z['done_count']}")
        print(f"[zero] wheel_vel_mean={z['wheel_vel_mean']} common={z['wheel_common_mean']:+.4f} "
              f"|common|={z['wheel_common_abs_mean']:.4f}")
        print(f"[zero] wheel_torque_mean={z['wheel_torque_mean']} net={z['wheel_torque_net']:+.4f} "
              f"height={z['base_height_mean']:.4f}")
    if a.mode in ("tracking", "both"):
        out["tracking"] = []
        for cmd in ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)):
            r = _run_tracking(env, policy, robot, cmd)
            out["tracking"].append(r)
            print(f"[track] cmd={r['cmd']} mean_v=({r['mean_vx']:+.3f},{r['mean_vy']:+.3f}) "
                  f"yaw={r['mean_yaw']:+.3f} err_lin={r['err_lin_mean']:.3f} "
                  f"err_yaw={r['err_yaw_mean']:.3f} disp={r['disp_xy_mean']:.3f} done={r['done_count']}")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[out] {a.out}")
    env.close()
    app.close()


if __name__ == "__main__":
    main()
