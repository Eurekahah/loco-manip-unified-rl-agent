"""Probe the first seconds after RL takeover with no motion command.

The robot starts from the nominal standing state.  Base velocity, body pose and
EE pose are pinned to "no motion": zero velocity, current body height/pitch/roll
and current EE pose.  Two history initializations are tested:

* ``filled``: the current single-step observation fills the whole history window
  (the deployment-recommended behavior);
* ``zeros``: the history window is all zeros (worst-case initialization bug).

The run stops at the first termination so the reported numbers describe the
startup transient, not post-reset recovery.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cli_args  # noqa: E402


parser = argparse.ArgumentParser(description="H85 startup zero-command probe")
parser.add_argument(
    "--task",
    type=str,
    default="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-play-v0",
)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--history_mode", choices=("filled", "zeros"), default="filled")
parser.add_argument("--push", action="store_true", help="Keep training push/external force.")
parser.add_argument("--out", type=str, default=None)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if not args_cli.checkpoint:
    parser.error("--checkpoint is required")
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunnerHis  # noqa: E402

import rl_training.tasks  # noqa: F401,E402
from rl_training.tasks.manager_based.locomotion.velocity.mdp.utils import (  # noqa: E402
    compute_base_height_rel_to_feet,
)


def _mean_tensor_dict(term) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in getattr(term, "metrics", {}).items():
        if isinstance(value, torch.Tensor):
            out[key] = float(value.float().mean().item())
        else:
            out[key] = float(value)
    return out


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.observations.policy.enable_corruption = False

    # Nominal boot: no random reset pose, no domain randomization, no push.
    for name in (
        "randomize_reset_base",
        "randomize_reset_joints",
        "randomize_actuator_gains",
        "randomize_rigid_body_material",
        "randomize_rigid_body_mass",
        "randomize_rigid_body_mass_end_effector",
        "randomize_rigid_body_mass_base",
        "randomize_rigid_body_inertia",
        "randomize_com_positions",
    ):
        if hasattr(env_cfg.events, name):
            setattr(env_cfg.events, name, None)
    if not args_cli.push:
        env_cfg.events.randomize_push_robot = None
        env_cfg.events.randomize_apply_external_force_torque = None

    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    env_cfg.commands.body_pose.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.ee_pose.resampling_time_range = (1.0e9, 1.0e9)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    n_envs = unwrapped.num_envs
    device = unwrapped.device

    runner = OnPolicyRunnerHis(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(os.path.abspath(args_cli.checkpoint))
    policy = runner.get_inference_policy(device=device)

    base_term = unwrapped.command_manager.get_term("base_velocity")
    body_term = unwrapped.command_manager.get_term("body_pose")
    ee_term = unwrapped.command_manager.get_term("ee_pose")
    base_term._resample_command = lambda env_ids: None  # noqa: ARG005
    body_term._resample_command = lambda env_ids: None  # noqa: ARG005
    ee_term._resample_command = lambda env_ids: None  # noqa: ARG005

    ee_ids, _ = robot.find_bodies("gripper_base", preserve_order=True)
    ee_idx = ee_ids[0]

    def current_body_command() -> torch.Tensor:
        height = compute_base_height_rel_to_feet(
            unwrapped,
            body_term.cfg.asset_cfg,
            body_term.cfg.feet_cfg,
            wheel_radius=body_term.cfg.feet_radius,
        )
        roll, pitch, _ = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
        return torch.stack([height, pitch, roll], dim=-1)

    def current_ee_command() -> torch.Tensor:
        pos_b, quat_b = math_utils.subtract_frame_transforms(
            robot.data.root_pos_w,
            robot.data.root_quat_w,
            robot.data.body_pos_w[:, ee_idx],
            robot.data.body_quat_w[:, ee_idx],
        )
        return torch.cat([pos_b, quat_b], dim=-1)

    body_cmd = current_body_command()
    ee_cmd = current_ee_command()
    body_term._command[:] = body_cmd
    ee_term.pose_command_b[:] = ee_cmd
    ee_term.pose_start_b[:] = ee_cmd
    ee_term.pose_end_b[:] = ee_cmd
    ee_term.T_traj[:] = 1.0
    ee_term.elapsed_time[:] = 0.0
    base_term.vel_command_b[:] = 0.0

    # The first observation initializes the history buffer with the pinned
    # commands.  CircularBuffer fills the whole window on its first append.
    obs = env.get_observations()
    history_buf = unwrapped.observation_manager._group_obs_term_history_buffer["history"]["history_obs"]
    if args_cli.history_mode == "zeros":
        history_buf.reset()
        if history_buf._buffer is not None:
            history_buf._buffer.zero_()
            history_buf._num_pushes[:] = history_buf.max_length
        obs = env.get_observations()

    term_names = list(unwrapped.termination_manager.active_terms)
    root_heights: list[float] = []
    tilt_means: list[float] = []
    tilt_maxes: list[float] = []
    body_sums: dict[str, float] = {}
    ee_sums: dict[str, float] = {}
    metric_steps = 0
    first_done_step = None
    termination_counts = {name: 0 for name in term_names}

    for step in range(args_cli.steps):
        base_term.vel_command_b[:] = 0.0
        body_term._command[:] = body_cmd
        ee_term.pose_command_b[:] = ee_cmd
        ee_term.pose_start_b[:] = ee_cmd
        ee_term.pose_end_b[:] = ee_cmd

        root_heights.append(float(robot.data.root_pos_w[:, 2].mean().item()))
        tilt = torch.acos(torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0)) * 180.0 / math.pi
        tilt_means.append(float(tilt.mean().item()))
        tilt_maxes.append(float(tilt.max().item()))

        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))

        body_metrics = _mean_tensor_dict(body_term)
        ee_metrics = _mean_tensor_dict(ee_term)
        for key, value in body_metrics.items():
            body_sums[key] = body_sums.get(key, 0.0) + value
        for key, value in ee_metrics.items():
            ee_sums[key] = ee_sums.get(key, 0.0) + value
        metric_steps += 1

        done = dones.bool()
        if done.any():
            first_done_step = step
            for name in term_names:
                termination_counts[name] += int(unwrapped.termination_manager.get_term(name)[done].sum().item())
            break

    payload = {
        "task": args_cli.task,
        "checkpoint": os.path.abspath(args_cli.checkpoint),
        "num_envs": n_envs,
        "seed": args_cli.seed,
        "requested_steps": args_cli.steps,
        "completed_steps": len(root_heights),
        "step_dt_s": unwrapped.step_dt,
        "history_mode": args_cli.history_mode,
        "push": bool(args_cli.push),
        "first_done_step": first_done_step,
        "done_count": int(sum(termination_counts.values())),
        "terminations": termination_counts,
        "root_height_mean_m": sum(root_heights) / len(root_heights),
        "root_height_min_m": min(root_heights),
        "root_height_max_m": max(root_heights),
        "tilt_mean_deg": sum(tilt_means) / len(tilt_means),
        "tilt_max_deg": max(tilt_maxes),
        "body_pose": {key: value / max(metric_steps, 1) for key, value in body_sums.items()},
        "ee_pose": {key: value / max(metric_steps, 1) for key, value in ee_sums.items()},
        "per_step_root_height_m": root_heights,
        "per_step_tilt_mean_deg": tilt_means,
    }
    print("[startup-summary] " + json.dumps(payload, indent=2), flush=True)
    if args_cli.out:
        out_path = os.path.abspath(args_cli.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[INFO] wrote {out_path}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
