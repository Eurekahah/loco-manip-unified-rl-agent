# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys

from isaaclab.app import AppLauncher

# local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cli_args

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--hybrid_scratch", action="store_true", help="Start matched Hybrid A/B runs from level zero.")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--reset_iteration",
    action="store_true",
    default=False,
    help="Reset the loaded checkpoint iteration counter to zero (new fine-tune run).",
)
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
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
import os
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner, DistillationRunner, OnPolicyRunnerHis

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import rl_training.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    def _disable_debug_vis(cfg_group) -> None:
        """递归关闭一个 manager config group 下所有 term 的 debug_vis。"""
        if cfg_group is None:
            return
        for name, term_cfg in vars(cfg_group).items():
            if name.startswith("_"):
                continue
            if hasattr(term_cfg, "debug_vis"):
                term_cfg.debug_vis = False

    if args_cli.headless:
        for group_name in ("commands", "actions", "scene"):
            if hasattr(env_cfg, group_name):
                _disable_debug_vis(getattr(env_cfg, group_name))
        # 有些 env_cfg 顶层自己也可能有 debug_vis（比如某些 terrain / viewer 相关配置）
        if hasattr(env_cfg, "debug_vis"):
            env_cfg.debug_vis = False


    if args_cli.hybrid_scratch:
        if "Hybrid-Stairs-RewardFix" not in args_cli.task or agent_cfg.resume or args_cli.checkpoint or args_cli.reset_iteration:
            raise ValueError("Hybrid scratch requires RewardFix without resume or checkpoint")
        env_cfg.initial_terrain_level = 0
        env_cfg.scene.terrain.max_init_terrain_level = 0
        env_cfg.curriculum.disturbance_levels_fall_gated.params["initial_scale"] = 0.20

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    initial_terrain_level = getattr(env_cfg, "initial_terrain_level", None)
    if initial_terrain_level is not None:
        terrain = env.unwrapped.scene.terrain
        if terrain.cfg.terrain_type != "generator":
            raise ValueError("initial_terrain_level requires a generated terrain task.")
        env_ids = torch.arange(env.unwrapped.num_envs, device=env.unwrapped.device)
        terrain.terrain_levels[env_ids] = int(initial_terrain_level)
        no_moves = torch.zeros_like(env_ids, dtype=torch.bool)
        terrain.update_env_origins(env_ids, no_moves, no_moves)
        print(
            f"[INFO]: Initialized terrain levels to {int(initial_terrain_level)} "
            f"for continuation task."
        )

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        # ``load_checkpoint`` may be an absolute checkpoint path when fine-tuning a
        # task whose new experiment directory does not exist yet.  Keep the normal
        # run-name lookup for every existing workflow.
        if (
            isinstance(agent_cfg.load_checkpoint, str)
            and os.path.isabs(agent_cfg.load_checkpoint)
            and os.path.isfile(agent_cfg.load_checkpoint)
        ):
            resume_path = agent_cfg.load_checkpoint
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    if args_cli.hybrid_scratch:
        torch.manual_seed(agent_cfg.seed)
    # create runner from rsl-rl
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "OnPolicyRunnerHis":
        runner = OnPolicyRunnerHis(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    if args_cli.hybrid_scratch:
        from ab_start import matched_scratch
        matched_scratch(runner.alg.policy, env, agent_cfg.seed)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        if args_cli.reset_iteration and "Hybrid-Stairs-RewardFix" in args_cli.task:
            from ab_start import warm_start
            warm_start(runner.alg.policy, resume_path, env.get_observations(), "CriticPriv" in args_cli.task)
        else:
            runner.load(resume_path)
        if args_cli.reset_iteration:
            runner.current_learning_iteration = 0
            print("[INFO]: Reset learning iteration counter to 0 for this fine-tune run.")

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # 训练收尾提醒（清单 P0-2）：部署 / sim2sim 要的是"部署态"策略（含 history encoder），
    # 不能用 play.py 导出的 <run>/exported/policy.pt（actor-only，缺 encoder 输入）。
    run_rel = os.path.relpath(log_dir).replace("\\", "/")
    print(
        "\n[INFO] ======== 训练结束：导出部署态策略（部署 / sim2sim 前必做）========\n"
        "[INFO] python scripts/reinforcement_learning/rsl_rl/export_deploy_policy.py "
        f"--run {run_rel} --checkpoint model_<iteration>.pt\n"
        f"[INFO] 产物：{run_rel}/exported_deploy/{{policy.pt,policy_layout.json}}"
        "（脚本会自检，误差应为 0.000e+00）\n"
        f"[INFO] 不要用 {run_rel}/exported/policy.pt —— 那是 play.py 的 actor-only 导出。\n"
        "[INFO] ====================================================================\n",
        flush=True,
    )

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
