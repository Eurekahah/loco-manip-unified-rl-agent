"""Measure open-loop 8-step world-model error on real scratch-task rollouts."""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Evaluate SuperMimic world-model rollout error")
parser.add_argument("--task", type=str, default="Supermimic-AS2W-PiperX-Scratch-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--actor_key", type=str, default="actor_ema")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=128)
parser.add_argument("--horizon", type=int, default=8)
parser.add_argument("--windows", type=int, default=2048)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--json_output", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab_tasks.utils.hydra import hydra_task_config

import rl_training.tasks  # noqa: F401
from rl_training.supermimic.env_adapter import AS2WPiperXAdapter
from rl_training.supermimic.models import HistoryActor, WorldModel
from rl_training.supermimic.state import (
    ContextLayout,
    StateLayout,
    goal_dim_for_mode,
    goal_trajectory,
    sanitize_state,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
)


@hydra_task_config(args_cli.task, None)
def main(env_cfg, _agent_cfg=None) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg)
    reset_result = env.reset()
    obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
    robot = env.unwrapped.scene["robot"]
    action_dim = int(getattr(env.unwrapped.action_manager, "total_action_dim", 16))
    privileged = obs.get("privileged") if hasattr(obs, "get") else None
    privileged_dim = int(privileged.shape[-1]) if privileged is not None else 0

    checkpoint = torch.load(args_cli.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    actor_layout = checkpoint.get("actor_layout", {})
    saved_state_layout = checkpoint.get("state_layout", {})
    state_layout = StateLayout(
        num_joints=len(robot.joint_names),
        num_actions=action_dim,
        num_feet=len(AS2W_PIPERX_PROFILE.body_groups.wheels),
        observation_mode=str(saved_state_layout.get("observation_mode", "full")),
        reward_aux_dim=int(saved_state_layout.get("reward_aux_dim", 0)),
    )
    context_layout = ContextLayout(sim_dim=privileged_dim)
    history_length = int(actor_layout.get("history_length", config.get("history_length", 10)))
    adapter = AS2WPiperXAdapter(
        env,
        state_layout,
        context_layout,
        wheel_body_regex=AS2W_PIPERX_PROFILE.foot_body_regex,
        wheel_joint_regex=AS2W_PIPERX_PROFILE.wheel_joint_regex,
        wheel_radius=AS2W_PIPERX_PROFILE.wheel_radius,
        leg_joint_names=list(AS2W_PIPERX_PROFILE.joint_groups.legs),
        history_length=history_length,
    )

    goal_mode = str(actor_layout.get("goal_mode", config.get("goal_mode", "velocity")))
    goal_length = int(actor_layout.get("goal_length", config.get("goal_length", 0)))
    goal_stride = int(actor_layout.get("goal_stride", config.get("goal_stride", 5)))
    goal_ramp_steps = int(config.get("goal_ramp_steps", 8))
    goal_dim = int(actor_layout.get("goal_dim", goal_dim_for_mode(goal_mode)))
    action_mask = None
    if config.get("hold_legs", False):
        action_mask = torch.zeros(action_dim, device=adapter.device)
        action_mask[adapter.wheel_action_ids] = 1.0
    actor = HistoryActor(
        obs_dim=state_layout.policy_obs_dim,
        action_dim=action_dim,
        history_length=history_length,
        history_step_dim=state_layout.history_step_dim,
        action_limit=float(config.get("action_limit", 3.0)),
        action_mask=action_mask,
        goal_length=goal_length,
        goal_dim=goal_dim,
    ).to(adapter.device)
    actor.load_state_dict(checkpoint[args_cli.actor_key])
    actor.eval()

    action_scale, action_offset = adapter.action_scale_offset()
    wheel_pos_mask = torch.ones(state_layout.num_joints, device=adapter.device)
    wheel_pos_mask[adapter.wheel_joint_ids] = 0.0
    world_model = WorldModel(
        state_layout.state_dim,
        state_layout.num_actions,
        context_layout.context_dim,
        hidden=tuple(config.get("wm_hidden", (512, 512, 512))),
        action_scale=action_scale,
        action_offset=action_offset,
        structured=bool(config.get("wm_structured", False)),
        step_dt=adapter.step_dt,
        joint_pos_mask=wheel_pos_mask,
        activation=str(config.get("wm_activation", "silu")),
        reward_aux_dim=state_layout.reward_aux_dim,
    ).to(adapter.device)
    world_model.load_state_dict(checkpoint["world_model"])
    world_model.eval()
    world_model.requires_grad_(False)

    states, next_states, actions, prev_actions, contexts, dones = [], [], [], [], [], []
    obs = adapter.reset()
    for _ in range(args_cli.steps):
        state = adapter.state()
        context = adapter.context(obs)
        history = adapter.history(obs)
        policy_obs = adapter.policy_obs(obs)
        goal = goal_trajectory(
            state,
            context,
            state_layout,
            context_layout,
            goal_length,
            goal_mode,
            goal_ramp_steps,
            goal_stride,
            adapter.step_dt,
        )
        with torch.no_grad():
            clean_action = actor(policy_obs, history, goal.flatten(1))
            exec_action = (
                clean_action
                + args_cli.action_noise * torch.randn_like(clean_action)
            ).clamp(-float(config.get("action_limit", 3.0)), float(config.get("action_limit", 3.0)))
            if config.get("hold_legs", False):
                exec_action[:, adapter.leg_action_ids] = 0.0
        prev_action = adapter.prev_action.clone()
        obs, _, done, _ = adapter.step(exec_action, clean_action=clean_action)
        states.append(state)
        next_states.append(adapter.state())
        actions.append(clean_action)
        prev_actions.append(prev_action)
        contexts.append(context)
        dones.append(done)

    state_t = torch.stack(states)
    next_t = torch.stack(next_states)
    action_t = torch.stack(actions)
    prev_t = torch.stack(prev_actions)
    context_t = torch.stack(contexts)
    done_t = torch.stack(dones)
    horizon = max(int(args_cli.horizon), 1)
    valid_starts = []
    for env_id in range(adapter.num_envs):
        for start in range(args_cli.steps - horizon):
            if not bool(done_t[start : start + horizon - 1, env_id].any()):
                valid_starts.append((start, env_id))
    if not valid_starts:
        raise RuntimeError("No valid contiguous rollout windows")
    selected = torch.tensor(valid_starts, device=adapter.device, dtype=torch.long)
    if selected.shape[0] > args_cli.windows:
        selected = selected[
            torch.randperm(selected.shape[0], device=adapter.device)[: args_cli.windows]
        ]
    starts, env_ids = selected[:, 0], selected[:, 1]

    predicted = state_t[starts, env_ids]
    normalized_errors, raw_errors = [], []
    scales = state_layout.state_scales(adapter.device)
    for offset in range(horizon):
        rows = starts + offset
        predicted = world_model(
            predicted,
            action_t[rows, env_ids],
            context_t[rows, env_ids],
            prev_t[rows, env_ids],
        )
        predicted = sanitize_state(predicted, state_layout, adapter.joint_limits)
        target = next_t[rows, env_ids]
        normalized_errors.append((predicted - target) / scales)
        raw_errors.append(predicted - target)

    normalized = torch.stack(normalized_errors)
    raw = torch.stack(raw_errors)

    def rmse(values: torch.Tensor) -> float:
        return float(torch.sqrt(values.square().mean()))

    def group_rmse(start: int, stop: int) -> float:
        return rmse(raw[..., start:stop])

    joint_start = state_layout.joint_pos.start
    joint_stop = state_layout.joint_vel.stop
    gravity_start = state_layout.gravity.start
    gravity_stop = state_layout.gravity.stop
    height_start = state_layout.body_height.start
    height_stop = state_layout.body_height.stop
    result = {
        "checkpoint": os.path.abspath(args_cli.checkpoint),
        "task": args_cli.task,
        "seed": args_cli.seed,
        "num_envs": adapter.num_envs,
        "steps": args_cli.steps,
        "horizon": horizon,
        "windows": int(selected.shape[0]),
        "normalized_rmse_8step": rmse(normalized),
        "normalized_rmse_by_step": [
            rmse(normalized[index]) for index in range(horizon)
        ],
        "raw_rmse_by_step": [rmse(raw[index]) for index in range(horizon)],
        "lin_vel_rmse": group_rmse(state_layout.lin_vel.start, state_layout.lin_vel.stop),
        "ang_vel_rmse": group_rmse(state_layout.ang_vel.start, state_layout.ang_vel.stop),
        "gravity_rmse": group_rmse(gravity_start, gravity_stop),
        "joint_rmse": group_rmse(joint_start, joint_stop),
        "body_height_rmse": group_rmse(height_start, height_stop),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.json_output)), exist_ok=True)
    with open(args_cli.json_output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
