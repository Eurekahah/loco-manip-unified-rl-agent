# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

# local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cli_args


# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after this many policy steps; 0 = run until closed.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--keyboard", action="store_true", default=False, help="Whether to use keyboard.")
parser.add_argument("--camera-follow", action="store_true", default=False, help="Keep the recorded viewport on env 0.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import time
import torch

from rsl_rl.runners import OnPolicyRunner, DistillationRunner, OnPolicyRunnerHis

from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config
from rl_utils import camera_follow
import rl_training.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    task_name = args_cli.task.split(":")[-1]
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 50

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # spawn the robot randomly in the grid (instead of their terrain levels)
    env_cfg.scene.terrain.max_init_terrain_level = None
    # reduce the number of terrains to save memory
    if env_cfg.scene.terrain.terrain_generator is not None:
        env_cfg.scene.terrain.terrain_generator.num_rows = 5
        env_cfg.scene.terrain.terrain_generator.num_cols = 5
        env_cfg.scene.terrain.terrain_generator.curriculum = False

    # disable randomization for play
    env_cfg.observations.policy.enable_corruption = False
    # remove random pushing
    env_cfg.events.randomize_apply_external_force_torque = None
    env_cfg.events.push_robot = None
    # ⚠️ 本仓库把推挤事件**改名**成了 `randomize_push_robot`（DEF-028 加强扰动那批），
    #    上面两行是 IsaacLab 官方的旧名字 ⇒ 光靠它们**关不掉我们的推挤**。
    #    play 的意图是"干净地看策略"，所以这里也把新名字一起关掉；
    #    要看抗扰能力请显式打开（policy_report.py 默认保留 push，等价于"抗扰模式"）。
    if hasattr(env_cfg.events, "randomize_push_robot"):
        env_cfg.events.randomize_push_robot = None
    if env_cfg.curriculum is not None:
        env_cfg.curriculum.command_levels = None

    if args_cli.keyboard:
        env_cfg.scene.num_envs = 1
        env_cfg.terminations.time_out = None
        env_cfg.commands.base_velocity.debug_vis = False
        config = Se2KeyboardCfg(
            v_x_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_x[1]/2,
            v_y_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_y[1],
            omega_z_sensitivity=env_cfg.commands.base_velocity.ranges.ang_vel_z[1],
        )
        controller = Se2Keyboard(config)
        env_cfg.observations.policy.velocity_commands = ObsTerm(
            func=lambda env: torch.tensor(controller.advance(), dtype=torch.float32).unsqueeze(0).to(env.device),
        )

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    def _disable_debug_vis(cfg_group) -> None:
        """递归关闭一个 manager config group 下所有 term 的 debug_vis。"""
        if cfg_group is None:
            return
        for name, term_cfg in vars(cfg_group).items():
            if name.startswith("_"):
                continue
            if hasattr(term_cfg, "debug_vis"):
                term_cfg.debug_vis = False

    # for group_name in ("commands", "actions", "scene"):
    #     if hasattr(env_cfg, group_name):
    #         _disable_debug_vis(getattr(env_cfg, group_name))
    #     # 有些 env_cfg 顶层自己也可能有 debug_vis（比如某些 terrain / viewer 相关配置）
    #     if hasattr(env_cfg, "debug_vis"):
    #         env_cfg.debug_vis = False
    ## 取消上述部分的注释，可以在 play 时关闭 debug_vis，方便调试和观察

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "OnPolicyRunnerHis":
        runner = OnPolicyRunnerHis(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_onnx(
        policy=policy_nn,
        normalizer=None,
        path=export_model_dir,
        filename="policy.onnx",
    )
    export_policy_as_jit(
        policy=policy_nn,
        normalizer=None,
        path=export_model_dir,
        filename="policy.pt",
    )

    dt = env.unwrapped.step_dt
    # print(dt, "dt")
    # reset environment
    
    obs = env.get_observations()
    
    timestep = 0
    root_heights: list[float] = []
    root_heights_all: list[float] = []
    tilts_deg: list[float] = []
    tilts_all_mean_deg: list[float] = []
    tilts_all_max_deg: list[float] = []
    metric_sums: dict[str, dict[str, float]] = {}
    metric_counts: dict[str, dict[str, int]] = {}
    done_count = 0
    termination_counts: dict[str, int] = {}
    done_steps: list[int] = []
    robot = env.unwrapped.scene["robot"]
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)

            # env stepping
            obs, _, dones, extras = env.step(actions)
        timestep += 1
        if args_cli.max_steps or args_cli.video:
            root_heights.append(float(robot.data.root_pos_w[0, 2].item()))
            root_heights_all.append(float(robot.data.root_pos_w[:, 2].mean().item()))
            gravity_z = torch.clamp(-robot.data.projected_gravity_b[0, 2], -1.0, 1.0)
            tilts_deg.append(float(torch.acos(gravity_z).item() * 180.0 / math.pi))
            gravity_z_all = torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0)
            tilt_all = torch.acos(gravity_z_all) * 180.0 / math.pi
            tilts_all_mean_deg.append(float(tilt_all.mean().item()))
            tilts_all_max_deg.append(float(tilt_all.max().item()))
            for term_name in ("body_pose", "ee_pose"):
                try:
                    term = env.unwrapped.command_manager.get_term(term_name)
                except Exception:
                    continue
                for key, value in getattr(term, "metrics", {}).items():
                    if isinstance(value, torch.Tensor):
                        scalar = float(value.float().mean().item())
                    else:
                        scalar = float(value)
                    metric_sums.setdefault(term_name, {})[key] = (
                        metric_sums.setdefault(term_name, {}).get(key, 0.0) + scalar
                    )
                    metric_counts.setdefault(term_name, {})[key] = (
                        metric_counts.setdefault(term_name, {}).get(key, 0) + 1
                    )
            done_count += int(dones[0].item())
            if dones[0].item():
                done_steps.append(timestep)
                for key, value in extras.get("log", {}).items():
                    if key.startswith("Episode_Termination/") and value > 0.0:
                        name = key.removeprefix("Episode_Termination/")
                        termination_counts[name] = termination_counts.get(name, 0) + 1
        if args_cli.video:
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break
        if args_cli.max_steps and timestep >= args_cli.max_steps:
            break

        if args_cli.keyboard or args_cli.camera_follow:
            camera_follow(env)

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    if root_heights:
        names = list(robot.data.body_names)
        base_position = robot.data.body_pos_w[0, names.index("base_link")].cpu().numpy()
        summary = {
            "steps": timestep,
            "done_count": done_count,
            "done_steps": done_steps,
            "terminations": termination_counts,
            "root_height_mean_m": sum(root_heights) / len(root_heights),
            "root_height_min_m": min(root_heights),
            "root_height_max_m": max(root_heights),
            "tilt_max_deg": max(tilts_deg),
            "root_height_all_mean_m": sum(root_heights_all) / len(root_heights_all),
            "root_height_all_min_m": min(root_heights_all),
            "root_height_all_max_m": max(root_heights_all),
            "tilt_all_mean_deg": sum(tilts_all_mean_deg) / len(tilts_all_mean_deg),
            "tilt_all_max_deg": max(tilts_all_max_deg),
            "base_link_position_w": base_position.tolist(),
        }
        metric_terms = {}
        for term_name, sums in metric_sums.items():
            metric_terms[term_name] = {
                key: sums[key] / max(metric_counts[term_name][key], 1) for key in sums
            }
        if metric_terms:
            summary["command_metrics_time_mean"] = metric_terms
        for name in ("arm_base_link", "d435_head_adapter_link", "d435_bracket_link", "d435_camera_link"):
            if name in names:
                summary[f"{name}_relative_to_base_w"] = (
                    robot.data.body_pos_w[0, names.index(name)].cpu().numpy() - base_position
                ).tolist()
        accessory_names = {"h85_platform_link", "d435_bracket_link", "d435_camera_link"}
        if accessory_names.intersection(names):
            masses = robot.root_physx_view.get_masses()[0].detach().cpu().numpy()
            material_props = robot.root_physx_view.get_material_properties()[0].detach().cpu().numpy()
            shape_offset = 0
            accessory_info = {}
            for body_index, name in enumerate(names):
                link_view = robot._physics_sim_view.create_rigid_body_view(
                    robot.root_physx_view.link_paths[0][body_index]
                )
                shape_count = int(link_view.max_shapes)
                if name in accessory_names:
                    accessory_info[name] = {
                        "mass_kg": float(masses[body_index]),
                        "shape_materials": material_props[shape_offset : shape_offset + shape_count].tolist(),
                    }
                shape_offset += shape_count
            summary["accessory_bodies"] = accessory_info
        print("[play-summary] " + json.dumps(summary, indent=2), flush=True)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
