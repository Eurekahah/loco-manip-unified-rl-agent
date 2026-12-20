"""Verify terrain-aware command sampling for the hybrid stairs task."""

from __future__ import annotations

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--task",
    default="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-v0",
)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--resamples", type=int, default=12)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
sys.argv = [sys.argv[0]]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import rl_training.tasks  # noqa: F401,E402
from rl_training.tasks.manager_based.locomotion.velocity.mdp.commands import (  # noqa: E402
    _terrain_names_for_envs,
)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.observations.policy.enable_corruption = False
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()

    velocity = env.command_manager.get_term("base_velocity")
    body = env.command_manager.get_term("body_pose")
    stair_names = tuple(velocity.cfg.stair_terrain_names)
    if not stair_names:
        raise RuntimeError("task does not configure stair_terrain_names")

    ids = torch.arange(env.num_envs, device=env.device)
    category_names = {
        velocity.CATEGORY_ZERO: "zero",
        velocity.CATEGORY_LIN_X: "vx",
        velocity.CATEGORY_LIN_Y: "vy",
        velocity.CATEGORY_ANG_Z: "yaw",
        velocity.CATEGORY_UNIFORM: "uniform",
    }
    counts: dict[str, dict[str, int]] = {}
    stair_checks = 0
    stair_positive = {name: 0 for name in stair_names}
    stair_negative = {name: 0 for name in stair_names}
    for _ in range(args_cli.resamples):
        velocity._resample_command(ids)
        body._resample_command(ids)
        velocity._update_command()
        terrain_names = _terrain_names_for_envs(env, ids, stair_names)
        if terrain_names is None:
            raise RuntimeError("failed to resolve terrain categories")
        is_stair = torch.tensor(
            [name in stair_names for name in terrain_names],
            dtype=torch.bool,
            device=env.device,
        )
        if is_stair.any():
            stair_cmd = velocity.command[is_stair]
            stair_pose = body.command[is_stair]
            if velocity.cfg.stair_3d_commands:
                categories = velocity.command_category[is_stair]
                ranges = (velocity._full_ranges_lin_vel_x, velocity._full_ranges_lin_vel_y, velocity._full_ranges_ang_vel_z)
                for axis, (low, high) in enumerate(ranges):
                    assert torch.all((stair_cmd[:, axis] >= low) & (stair_cmd[:, axis] <= high))
                    pure = stair_cmd[categories == axis + 1]
                    assert torch.all(pure[:, axis].abs() > velocity.cfg.min_command_lin_xy)
                    assert torch.all(pure[:, [i for i in range(3) if i != axis]] == 0)
                assert not velocity.is_standing_env[is_stair].any()
                assert not velocity.is_heading_env[is_stair].any()
            elif not torch.all(stair_cmd[:, 1:].abs() <= 1e-6):
                raise RuntimeError("stairs received non-vx velocity")
            if not torch.all(stair_pose[:, 1:].abs() <= 1e-6):
                raise RuntimeError("stairs received nonzero pitch/roll")
            if not torch.allclose(
                stair_pose[:, 0],
                torch.full_like(stair_pose[:, 0], body.cfg.stair_height),
            ):
                raise RuntimeError("stairs did not receive the fixed body height")
            if velocity.cfg.stair_exclude_near_zero and not velocity.cfg.stair_3d_commands:
                low, high = velocity._full_ranges_lin_vel_x
                vx = stair_cmd[:, 0]
                assert torch.all((vx >= low) & (vx <= high))
                assert torch.all(vx.abs() > velocity.cfg.min_command_lin_xy)
                for name in stair_names:
                    mask = torch.tensor([terrain == name for terrain in terrain_names], device=env.device)
                    values = velocity.command[mask, 0]
                    stair_positive[name] += int((values > 0).sum())
                    stair_negative[name] += int((values < 0).sum())
            stair_checks += int(is_stair.sum())
        for name, env_mask in zip(
            terrain_names,
            torch.eye(env.num_envs, dtype=torch.bool, device=env.device),
            strict=True,
        ):
            category = category_names[int(velocity.command_category[env_mask][0])]
            counts.setdefault(name, {}).setdefault(category, 0)
            counts[name][category] += 1

    print("=" * 78)
    print(f"task={args_cli.task} envs={env.num_envs} resamples={args_cli.resamples}")
    print(f"stair_samples_checked={stair_checks}")
    for terrain_name, terrain_counts in sorted(counts.items()):
        total = sum(terrain_counts.values())
        distribution = ", ".join(
            f"{name}={terrain_counts.get(name, 0) / total:.3f}"
            for name in category_names.values()
        )
        print(f"{terrain_name}: {distribution}")
    if velocity.cfg.stair_exclude_near_zero and not velocity.cfg.stair_3d_commands:
        for name in stair_names:
            total = stair_positive[name] + stair_negative[name]
            if total == 0:
                raise RuntimeError(f"No samples for {name}")
            ratio = stair_positive[name] / total
            expected = (high - velocity.cfg.min_command_lin_xy) / (high - low - 2 * velocity.cfg.min_command_lin_xy)
            if abs(ratio - expected) > 0.10:
                raise RuntimeError(f"{name}: positive ratio {ratio:.3f} differs from {expected:.3f}")
            print(f"{name}: positive={ratio:.3f} negative={1-ratio:.3f}")
    if velocity.cfg.stair_3d_commands:
        for name in stair_names:
            total = sum(counts[name].values())
            for category, ratio in (("uniform", 0.5), ("vx", 0.3), ("vy", 0.1), ("yaw", 0.1)):
                assert abs(counts[name].get(category, 0) / total - ratio) < 0.08
    print("[probe] PASS")
    print("=" * 78)
    env.close()


if __name__ == "__main__":
    main()
    os._exit(0)
