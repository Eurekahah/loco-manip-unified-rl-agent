"""Probe the passive 6-DOF bracket compliance in the Flex task.

The script perturbs one passive revolute DOF and records its free response and
the resulting arm-base displacement under zero active actions.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="AS2W-PiperX Flex compliance probe")
parser.add_argument("--task", type=str, default="Visualize-AS2W-PiperX-HeadMount-Flex-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--offset", type=float, default=0.02)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import rl_training.tasks  # noqa: F401,E402


def log(*args) -> None:
    print(*args, flush=True)


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    robot = env.unwrapped.scene["robot"]

    joint_names = list(robot.data.joint_names)
    passive_ids = [i for i, name in enumerate(joint_names) if name.startswith("bracket_joint_")]
    roll_id = joint_names.index("bracket_joint_roll")
    arm_base_id = list(robot.data.body_names).index("arm_base_link")

    log("=" * 90)
    log("joints", len(joint_names), joint_names)
    log("passive_ids", passive_ids)
    log("k_passive", robot.data.joint_stiffness[0, passive_ids].tolist())
    log("d_passive", robot.data.joint_damping[0, passive_ids].tolist())
    arm_base_before = robot.data.body_pos_w[0, arm_base_id].clone()
    log("arm_base_before", arm_base_before.tolist())

    zeros = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    pos = robot.data.joint_pos.clone()
    vel = torch.zeros_like(pos)
    pos[:, roll_id] += args_cli.offset
    robot.write_joint_state_to_sim(pos[:, [roll_id]], vel[:, [roll_id]], joint_ids=[roll_id])

    log("step time_s roll arm_base_delta")
    with torch.inference_mode():
        for step in range(args_cli.steps):
            env.step(zeros)
            if step % 5 == 0 or step == args_cli.steps - 1:
                delta = robot.data.body_pos_w[0, arm_base_id] - arm_base_before
                log(
                    f"{step:4d} {step * env.unwrapped.step_dt:6.3f} "
                    f"{float(robot.data.joint_pos[0, roll_id]): .6f} "
                    f"{delta.tolist()}"
                )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
