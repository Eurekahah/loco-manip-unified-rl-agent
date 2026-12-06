"""Probe H85 stair spawn height and wheel penetration with a trained policy."""

from __future__ import annotations

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    default="History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-up-mid-v0",
)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--pos-iter", type=int, default=0)
parser.add_argument("--vel-iter", type=int, default=0)
parser.add_argument("--depenetration-velocity", type=float, default=0.0)
parser.add_argument("--enable-ccd", action="store_true")
parser.add_argument("--zero-actions", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunnerHis  # noqa: E402

import rl_training.tasks  # noqa: F401,E402


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.observations.policy.enable_corruption = False
    if getattr(env_cfg.events, "randomize_push_robot", None) is not None:
        env_cfg.events.randomize_push_robot = None
    if getattr(env_cfg.events, "randomize_apply_external_force_torque", None) is not None:
        env_cfg.events.randomize_apply_external_force_torque = None
    env_cfg.scene.terrain.max_init_terrain_level = None
    if env_cfg.scene.terrain.terrain_generator is not None:
        env_cfg.scene.terrain.terrain_generator.num_rows = 5
        env_cfg.scene.terrain.terrain_generator.num_cols = 5
        env_cfg.scene.terrain.terrain_generator.curriculum = False
    if args_cli.pos_iter:
        env_cfg.sim.physx.max_position_iteration_count = args_cli.pos_iter
    if args_cli.vel_iter:
        env_cfg.sim.physx.max_velocity_iteration_count = args_cli.vel_iter
    if args_cli.depenetration_velocity:
        env_cfg.scene.robot.spawn.rigid_props.max_depenetration_velocity = (
            args_cli.depenetration_velocity
        )
    if args_cli.enable_ccd:
        env_cfg.sim.physx.enable_ccd = True

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunnerHis(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(os.path.abspath(args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    sensor = unwrapped.scene.sensors["contact_forces"]
    foot_ids, foot_names = robot.find_bodies(".*_foot", preserve_order=True)
    sensor_foot_ids, _ = sensor.find_bodies(".*_foot", preserve_order=True)

    def report(tag: str) -> None:
        root_z = robot.data.root_pos_w[0, 2]
        origin_z = unwrapped.scene.env_origins[0, 2]
        foot_z = robot.data.body_pos_w[0, foot_ids, 2]
        foot_rel_origin = foot_z - origin_z
        foot_xy_rel_origin = robot.data.body_pos_w[0, foot_ids, :2] - unwrapped.scene.env_origins[0, :2]
        root_xy_rel_origin = robot.data.root_pos_w[0, :2] - unwrapped.scene.env_origins[0, :2]
        forces = sensor.data.net_forces_w[0, sensor_foot_ids, 2]
        print(
            f"[{tag}] root_z={root_z.item():+.4f} terrain_origin_z={origin_z.item():+.4f} "
            f"root_rel_origin={(root_z - origin_z).item():+.4f} "
            f"root_xy_rel=({root_xy_rel_origin[0].item():+.3f},{root_xy_rel_origin[1].item():+.3f})"
        )
        for name, rel_z, rel_xy, force_z in zip(
            foot_names,
            foot_rel_origin.tolist(),
            foot_xy_rel_origin.tolist(),
            forces.tolist(),
        ):
            print(
                f"  {name:8s} xy_rel=({rel_xy[0]:+.3f},{rel_xy[1]:+.3f}) "
                f"wheel_center_rel_origin={rel_z:+.4f} m  contact_fz={force_z:+.2f} N"
            )

    obs = env.get_observations()
    report("reset")
    for step in range(args_cli.steps):
        with torch.inference_mode():
            actions = (
                torch.zeros(env.num_actions, device=env.unwrapped.device).unsqueeze(0)
                if args_cli.zero_actions
                else policy(obs)
            )
            obs, _, dones, _ = env.step(actions)
        if step in (0, 1, 4, 9, 19, 49, args_cli.steps - 1):
            report(f"step_{step + 1}")
        if bool(dones[0]):
            print(f"[done] env reset at step {step + 1}")
            break
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
