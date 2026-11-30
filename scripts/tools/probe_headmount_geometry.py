"""Short Isaac Sim probe for the AS2W-PiperX head-mount variant.

Prints the standing base height and the world positions of the arm mount, head
apex, and end effector. Run with::

    conda run --no-capture-output -n env_isaac_lab cmd /c ^
      "D:\\nvidia-isaac-sim\\IsaacLab-5.1.0\\isaaclab.bat -p scripts\\tools\\probe_headmount_geometry.py --headless --steps 60"
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="AS2W-PiperX head-mount geometry probe")
parser.add_argument("--task", type=str, default="Visualize-AS2W-PiperX-HeadMount-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=60)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import rl_training.tasks  # noqa: F401,E402


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    robot = env.unwrapped.scene["robot"]

    print("=" * 90)
    print("joint_names", len(robot.data.joint_names), list(robot.data.joint_names))
    print("body_names", len(robot.data.body_names), list(robot.data.body_names))
    print("sampled_height_cfg", getattr(env.unwrapped.cfg.commands, "ee_pose", None).sampled_height if hasattr(env.unwrapped.cfg.commands, "ee_pose") else None)
    print("=" * 90)

    with torch.inference_mode():
        for _ in range(args_cli.steps):
            env.step(torch.zeros(env.action_space.shape, device=env.unwrapped.device))

    names = list(robot.data.body_names)
    pos = robot.data.body_pos_w[0].detach().cpu().numpy()
    base = pos[names.index("base_link")]
    arm_base = pos[names.index("arm_base_link")]
    ee = pos[names.index("gripper_base")]
    print("base_link_w", base)
    print("arm_base_link_w", arm_base)
    print("gripper_base_w", ee)
    print("arm_base - base", arm_base - base)
    print("head_apex_w_est", base + torch.tensor([0.20, 0.0, 0.1326]).numpy())
    print("plate_bottom_w_est", base + torch.tensor([0.20, 0.0, 0.145]).numpy())
    print("clearance_m", 0.145 - 0.1326)
    print("root_height", float(robot.data.root_pos_w[0, 2]))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
