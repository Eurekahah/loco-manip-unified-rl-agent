"""Short Isaac Sim probe for the AS2W-PiperX head-mount variant.

Prints the standing base height and the world positions of the arm mount, head
apex, and end effector. Run with::

    conda run --no-capture-output -n env_isaac_lab cmd /c ^
      "D:\\nvidia-isaac-sim\\IsaacLab-5.1.0\\isaaclab.bat -p scripts\\tools\\probe_headmount_geometry.py --headless --steps 60"
"""

from __future__ import annotations

import argparse
import json
import tempfile
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="AS2W-PiperX head-mount geometry probe")
parser.add_argument("--task", type=str, default="Visualize-AS2W-PiperX-HeadMount-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=60)
parser.add_argument(
    "--out",
    type=str,
    default=str(Path(tempfile.gettempdir()) / "probe_headmount_geometry.json"),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import rl_training.tasks  # noqa: F401,E402


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    robot = env.unwrapped.scene["robot"]

    report = {
        "task": args_cli.task,
        "joint_names": list(robot.data.joint_names),
        "body_names": list(robot.data.body_names),
        "num_joints": len(robot.data.joint_names),
        "num_bodies": len(robot.data.body_names),
        "action_shape": list(env.action_space.shape),
    }
    ee_pose_cfg = getattr(env.unwrapped.cfg.commands, "ee_pose", None)
    if ee_pose_cfg is not None:
        report["sampled_height_cfg"] = float(ee_pose_cfg.sampled_height)
        report["collision_lower_limits"] = list(ee_pose_cfg.collision_lower_limits)
        report["collision_upper_limits"] = list(ee_pose_cfg.collision_upper_limits)

    with torch.inference_mode():
        for _ in range(args_cli.steps):
            env.step(torch.zeros(env.action_space.shape, device=env.unwrapped.device))

    names = list(robot.data.body_names)
    pos = robot.data.body_pos_w[0].detach().cpu().numpy()
    base = pos[names.index("base_link")]
    report["root_height"] = float(robot.data.root_pos_w[0, 2])
    masses = robot.root_physx_view.get_masses()[0].detach().cpu().numpy()
    inertias = robot.root_physx_view.get_inertias()[0].detach().cpu().numpy()
    materials = robot.root_physx_view.get_material_properties()[0].detach().cpu().numpy()
    num_shapes_per_body = []
    for link_path in robot.root_physx_view.link_paths[0]:
        link_view = robot._physics_sim_view.create_rigid_body_view(link_path)
        num_shapes_per_body.append(int(link_view.max_shapes))
    report["body_mass_kg"] = {name: float(masses[i]) for i, name in enumerate(names)}
    report["body_inertia_9"] = {name: inertias[i].tolist() for i, name in enumerate(names)}
    report["body_materials"] = {}
    shape_offset = 0
    for body_index, name in enumerate(names):
        shape_count = num_shapes_per_body[body_index]
        body_materials = materials[shape_offset : shape_offset + shape_count]
        unique_materials = np.unique(np.round(body_materials, 6), axis=0)
        report["body_materials"][name] = {
            "num_shapes": shape_count,
            "unique_static_dynamic_restitution": unique_materials.tolist(),
        }
        shape_offset += shape_count
    root_quat = robot.data.root_quat_w[0].detach().cpu().numpy()
    report["root_quat_wxyz"] = root_quat.tolist()
    w, x, y, z = root_quat
    rotation_world_from_base = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )
    report["base_link_w"] = base.tolist()
    report["bodies"] = {
        name: {
            "world_position": pos[index].tolist(),
            "position_relative_to_base": (pos[index] - base).tolist(),
        }
        for index, name in enumerate(names)
    }
    report["arm_base_minus_base"] = (pos[names.index("arm_base_link")] - base).tolist()
    report["arm_base_in_base_frame"] = (
        rotation_world_from_base.T @ (pos[names.index("arm_base_link")] - base)
    ).tolist()
    report["gripper_base_minus_base"] = (pos[names.index("gripper_base")] - base).tolist()
    for name in ("d435_head_adapter_link", "d435_bracket_link", "d435_camera_link"):
        if name in names:
            report[f"{name}_minus_base"] = (pos[names.index(name)] - base).tolist()
            report[f"{name}_in_base_frame"] = (
                rotation_world_from_base.T @ (pos[names.index(name)] - base)
            ).tolist()
        else:
            report[f"{name}_missing"] = True

    out_path = Path(args_cli.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"report_written={out_path}", flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        error_path = Path(args_cli.out).with_suffix(".error.txt")
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        print(f"error_written={error_path}", flush=True)
        raise
    finally:
        simulation_app.close()
