"""Compare imagined returns for W3 and PPO policies on shared real states.

This is a diagnostic, not training. For each selected simulator state, the
same W3 world model rolls out the W3 policy, the PPO deployment policy, and
PPO with W3's projection/filter interface. It also measures one-step reward
and state prediction errors on the visited real transitions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="WM policy-ranking diagnosis")
parser.add_argument(
    "--task",
    default="Supermimic-AS2W-PiperX-VelocityOnly-Official-play-v0",
)
parser.add_argument(
    "--checkpoint",
    default=(
        "logs/supermimic_velocity_only/"
        "wm22_accel_projection_filter085_s42/checkpoints/"
        "checkpoint_00005000_filter_leg0p7_wheel0p5.pt"
    ),
)
parser.add_argument(
    "--ppo_checkpoint",
    default=(
        "logs/rsl_rl/ppo_as2w_piperx_velocity_only/"
        "2026-12-09_07-16-28_velocity_only_s42/model_4999.pt"
    ),
)
parser.add_argument(
    "--wm_ensemble",
    default="",
    help="Optional comma-separated additional checkpoints with compatible WMs.",
)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--warmup_steps", type=int, default=40)
parser.add_argument("--select_interval", type=int, default=25)
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument(
    "--commands",
    default="1,0,0;0.2,0,0;0,0,0.5",
    help="Semicolon-separated vx,vy,wz commands.",
)
parser.add_argument("--output", required=True)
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
from rl_training.supermimic.models import (
    HistoryActor,
    WorldModel,
    action_filter_alpha_vector,
    causal_action_filter,
    joint_limit_action_bounds,
    smooth_clamp,
)
from rl_training.supermimic.rewards import (
    RewardWeights,
    termination_prob,
    velocity_reward_components,
)
from rl_training.supermimic.state import (
    ContextLayout,
    StateLayout,
    goal_dim_for_mode,
    goal_trajectory,
    history_step_from_state,
    policy_obs_from_state,
    sanitize_state,
)
from rl_training.supermimic.teacher import PPOHistoryTeacher
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
)


def _parse_commands(spec: str) -> list[tuple[float, float, float]]:
    commands = []
    for item in spec.split(";"):
        values = [float(value) for value in item.split(",") if value.strip()]
        if len(values) != 3:
            raise ValueError(f"command must contain 3 values, got {item!r}")
        commands.append(tuple(values))
    if not commands:
        raise ValueError("at least one command is required")
    return commands


def _history_step(
    state: torch.Tensor,
    action: torch.Tensor,
    layout: StateLayout,
    wheel_ids: list[int],
    leg_ids: list[int],
    command: torch.Tensor,
) -> torch.Tensor:
    return history_step_from_state(
        state,
        action,
        layout,
        wheel_ids,
        leg_ids,
        command,
    )


@hydra_task_config(args_cli.task, None)
def main(env_cfg, _agent_cfg=None) -> None:
    rollouts = _parse_commands(args_cli.commands)
    env_cfg.scene.num_envs = len(rollouts)
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg)
    reset_result = env.reset()
    obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result

    robot = env.unwrapped.scene["robot"]
    action_dim = int(env.unwrapped.action_manager.total_action_dim)
    privileged = obs.get("privileged") if hasattr(obs, "get") else None
    privileged_dim = int(privileged.shape[-1]) if privileged is not None else 0

    checkpoint = torch.load(
        args_cli.checkpoint, map_location="cpu", weights_only=False
    )
    config = checkpoint["config"]
    state_data = checkpoint["state_layout"]
    actor_layout = checkpoint["actor_layout"]
    wm_layout = checkpoint["world_model_layout"]
    layout = StateLayout(
        num_joints=len(robot.joint_names),
        num_actions=action_dim,
        num_feet=len(AS2W_PIPERX_PROFILE.body_groups.wheels),
        observation_mode=str(state_data["observation_mode"]),
        reward_aux_dim=int(state_data["reward_aux_dim"]),
    )
    context_layout = ContextLayout(sim_dim=privileged_dim)
    adapter = AS2WPiperXAdapter(
        env,
        layout,
        context_layout,
        wheel_body_regex=AS2W_PIPERX_PROFILE.foot_body_regex,
        wheel_joint_regex=AS2W_PIPERX_PROFILE.wheel_joint_regex,
        wheel_radius=AS2W_PIPERX_PROFILE.wheel_radius,
        leg_joint_names=list(AS2W_PIPERX_PROFILE.joint_groups.legs),
        history_length=int(actor_layout["history_length"]),
    )
    device = adapter.device
    action_scale, action_offset = adapter.action_scale_offset()
    joint_limits = adapter.joint_limits.to(device)

    action_projection = str(actor_layout["action_projection"])
    action_limit = float(config["action_limit"])
    action_lower = action_upper = None
    if action_projection != "none":
        action_lower, action_upper = joint_limit_action_bounds(
            joint_limits,
            list(adapter.leg_joint_ids),
            list(adapter.leg_action_ids),
            action_dim,
            action_scale,
            action_limit,
            float(actor_layout["action_safety_margin"]),
        )
    actor = HistoryActor(
        obs_dim=layout.policy_obs_dim,
        action_dim=action_dim,
        history_length=int(actor_layout["history_length"]),
        history_step_dim=layout.history_step_dim,
        action_limit=action_limit,
        goal_length=int(actor_layout["goal_length"]),
        goal_dim=int(actor_layout["goal_dim"]),
        action_lower=action_lower,
        action_upper=action_upper,
        action_projection=action_projection,
        action_projection_softness=float(
            actor_layout["action_projection_softness"]
        ),
    ).to(device)
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()

    wheel_pos_mask = torch.ones(layout.num_joints, device=device)
    wheel_pos_mask[adapter.wheel_joint_ids] = 0.0
    world_model = WorldModel(
        layout.state_dim,
        layout.num_actions,
        context_layout.context_dim,
        hidden=tuple(config["wm_hidden"]),
        action_scale=action_scale,
        action_offset=action_offset,
        structured=bool(config["wm_structured"]),
        step_dt=adapter.step_dt,
        joint_pos_mask=wheel_pos_mask,
        activation=str(config["wm_activation"]),
        reward_aux_dim=layout.reward_aux_dim,
        prediction_mode=str(config["wm_prediction_mode"]),
        leg_joint_ids=list(adapter.leg_joint_ids),
        wheel_joint_ids=list(adapter.wheel_joint_ids),
    ).to(device)
    world_model.load_state_dict(checkpoint["world_model"])
    world_model.eval()
    ensemble_models = [("w3", world_model)]
    for index, path in enumerate(
        value.strip()
        for value in args_cli.wm_ensemble.split(",")
        if value.strip()
    ):
        ensemble_checkpoint = torch.load(
            path, map_location=device, weights_only=False
        )
        member = WorldModel(
            layout.state_dim,
            layout.num_actions,
            context_layout.context_dim,
            hidden=tuple(config["wm_hidden"]),
            action_scale=action_scale,
            action_offset=action_offset,
            structured=bool(config["wm_structured"]),
            step_dt=adapter.step_dt,
            joint_pos_mask=wheel_pos_mask,
            activation=str(config["wm_activation"]),
            reward_aux_dim=layout.reward_aux_dim,
            prediction_mode=str(config["wm_prediction_mode"]),
            leg_joint_ids=list(adapter.leg_joint_ids),
            wheel_joint_ids=list(adapter.wheel_joint_ids),
        ).to(device)
        member.load_state_dict(ensemble_checkpoint["world_model"])
        member.eval()
        ensemble_models.append((f"member_{index + 1}", member))

    teacher = PPOHistoryTeacher(
        args_cli.ppo_checkpoint,
        device,
        policy_dim=layout.policy_obs_dim + 3,
        history_dim=int(actor_layout["history_length"])
        * layout.history_step_dim,
        privileged_dim=context_layout.sim_dim,
        critic_dim=layout.policy_obs_dim + 3 + 3 + context_layout.sim_dim,
        action_dim=action_dim,
        history_length=int(actor_layout["history_length"]),
        history_encoder_type="mlp",
    )
    reward_weights = RewardWeights()
    filter_alpha = action_filter_alpha_vector(
        action_dim,
        float(actor_layout["action_filter_alpha"]),
        actor_layout["wheel_action_filter_alpha"],
        adapter.wheel_action_ids,
        device,
    )
    goal_mode = str(actor_layout["goal_mode"])
    goal_length = int(actor_layout["goal_length"])
    goal_stride = int(actor_layout["goal_stride"])
    goal_ramp_steps = int(config["goal_ramp_steps"])
    gamma = float(config["gamma"])
    command_tensor = torch.tensor(rollouts, dtype=torch.float32, device=device)
    command_term = env.unwrapped.command_manager.get_term("base_velocity")

    def force_commands() -> None:
        command_term.vel_command_b.copy_(command_tensor)
        command_term.is_standing_env.copy_(
            command_tensor[:, :2].norm(dim=-1) < 0.1
        )
        command_term.is_heading_env.fill_(False)
        command_term.time_left.fill_(1.0e6)

    def policy_action(
        policy_name: str,
        policy_obs: torch.Tensor,
        history: torch.Tensor,
        state: torch.Tensor,
        context: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        same_interface: bool = False,
    ) -> torch.Tensor:
        if policy_name == "w3":
            goal = goal_trajectory(
                state,
                context,
                layout,
                context_layout,
                goal_length,
                goal_mode,
                goal_ramp_steps,
                goal_stride,
                adapter.step_dt,
            )
            action = actor(
                policy_obs, history.flatten(1), goal.flatten(1)
            )
            return causal_action_filter(
                action, prev_action, filter_alpha
            ).clamp(-action_limit, action_limit)

        teacher_policy_obs = torch.cat(
            [policy_obs, context[..., context_layout.command]], dim=-1
        )
        action = teacher.act(teacher_policy_obs, history.flatten(1))
        action = action.clamp(-action_limit, action_limit)
        if same_interface and action_lower is not None:
            action = smooth_clamp(
                action,
                action_lower,
                action_upper,
                float(actor_layout["action_projection_softness"]),
            )
        if same_interface:
            action = causal_action_filter(
                action, prev_action, filter_alpha
            )
        return action.clamp(-action_limit, action_limit)

    def collect_real(policy_name: str) -> dict:
        nonlocal obs
        obs = adapter.reset()
        force_commands()
        selected_indices = []
        selected = {
            name: []
            for name in (
                "state",
                "next_state",
                "context",
                "prev_action",
                "action",
                "clean_history",
                "teacher_history",
                "command",
                "real_reward",
                "one_step_imag_reward",
            )
        }
        rewards = []
        dones = []
        for step in range(args_cli.steps):
            force_commands()
            state = adapter.state()
            context = adapter.context(obs)
            policy_obs = adapter.policy_obs(obs)
            clean_history = adapter.history(obs)
            teacher_history = adapter.teacher_history(obs)
            prev_action = adapter.prev_action.clone()
            with torch.no_grad():
                action = policy_action(
                    policy_name,
                    policy_obs,
                    clean_history.reshape(
                        env.unwrapped.num_envs,
                        int(actor_layout["history_length"]),
                        layout.history_step_dim,
                    ),
                    state,
                    context,
                    prev_action,
                )
            next_obs, reward, done, _ = adapter.step(
                action, clean_action=action
            )
            next_state = adapter.state()
            rewards.append(reward.detach())
            dones.append(done.detach())
            if (
                step >= args_cli.warmup_steps
                and (step - args_cli.warmup_steps)
                % args_cli.select_interval
                == 0
            ):
                with torch.no_grad():
                    one_step_next = world_model(
                        state, action, context, prev_action
                    )
                    components = velocity_reward_components(
                        state,
                        one_step_next,
                        action,
                        prev_action,
                        context,
                        layout,
                        context_layout,
                        reward_weights,
                        adapter.step_dt,
                        adapter.wheel_joint_ids,
                        ppo_aligned=True,
                        leg_ids=adapter.leg_joint_ids,
                        joint_limits=joint_limits,
                        include_body_pose_tracking=False,
                    )
                    one_step_imag_reward = sum(components.values())
                for name, value in (
                    ("state", state),
                    ("next_state", next_state),
                    ("context", context),
                    ("prev_action", prev_action),
                    ("action", action),
                    ("clean_history", clean_history),
                    ("teacher_history", teacher_history),
                    ("command", context[..., context_layout.command]),
                    ("real_reward", reward),
                    ("one_step_imag_reward", one_step_imag_reward),
                ):
                    selected[name].append(value.detach().clone())
                selected_indices.append(step)
            obs = next_obs

        reward_seq = torch.stack(rewards)
        done_seq = torch.stack(dones)
        valid_indices = []
        future_returns = []
        for step in selected_indices:
            stop = step + args_cli.horizon
            if stop > args_cli.steps or bool(done_seq[step:stop].any()):
                continue
            discounts = torch.tensor(
                [gamma**index for index in range(args_cli.horizon)],
                device=device,
            )
            valid_indices.append(step)
            future_returns.append(
                (reward_seq[step:stop] * discounts[:, None]).sum(dim=0)
            )

        # selections are stored env-major because every vectorized step adds
        # one row. Keep only starts with a complete, no-reset future window.
        selected_flags = [
            step in set(valid_indices) for step in selected_indices
        ]
        mask = torch.tensor(selected_flags, device=device)
        output = {}
        for name, values in selected.items():
            selected_values = torch.stack(values)[mask]
            output[name] = selected_values.reshape(
                -1, *selected_values.shape[2:]
            )
        output["future_return"] = torch.stack(future_returns).reshape(-1)
        print(
            f"[ranking] collected {len(valid_indices)} valid {policy_name} states",
            flush=True,
        )
        return output

    def imagined_rollout(
        dataset: dict,
        policy_name: str,
        *,
        same_interface: bool = False,
        wm_model: WorldModel | None = None,
    ) -> dict:
        active_wm = world_model if wm_model is None else wm_model
        state = dataset["state"].clone()
        next_state_real = dataset["next_state"].clone()
        context = dataset["context"].clone()
        prev_action = dataset["prev_action"].clone()
        history = (
            dataset["clean_history"]
            if policy_name == "w3"
            else dataset["teacher_history"]
        ).reshape(-1, int(actor_layout["history_length"]), layout.history_step_dim)
        history = history.clone()
        total_return = torch.zeros(state.shape[0], device=device)
        survival = torch.ones(state.shape[0], device=device)
        checkpoint_returns = {}
        action_l1 = torch.zeros(state.shape[0], device=device)
        energy_total = torch.zeros(state.shape[0], device=device)
        component_sums: dict[str, torch.Tensor] = {}
        final_state = state
        with torch.no_grad():
            for step in range(args_cli.horizon):
                policy_obs = policy_obs_from_state(
                    state,
                    context,
                    prev_action,
                    layout,
                    context_layout,
                    wheel_ids=adapter.wheel_joint_ids,
                    leg_ids=adapter.leg_joint_ids,
                )
                action = policy_action(
                    policy_name,
                    policy_obs,
                    history,
                    state,
                    context,
                    prev_action,
                    same_interface=same_interface,
                )
                raw_next_state = active_wm(
                    state, action, context, prev_action
                )
                components = velocity_reward_components(
                    state,
                    raw_next_state,
                    action,
                    prev_action,
                    context,
                    layout,
                    context_layout,
                    reward_weights,
                    adapter.step_dt,
                    adapter.wheel_joint_ids,
                    ppo_aligned=True,
                    leg_ids=adapter.leg_joint_ids,
                    joint_limits=joint_limits,
                    include_body_pose_tracking=False,
                )
                energy = sum(
                    components[name]
                    for name in (
                        "joint_torques_l2",
                        "joint_power",
                        "joint_acc_l2",
                        "joint_acc_wheel_l2",
                    )
                )
                reward = sum(components.values())
                term = termination_prob(raw_next_state, layout)
                discounted = (gamma**step) * survival * reward
                total_return += discounted
                energy_total += (gamma**step) * survival * energy
                action_l1 += (gamma**step) * survival * (
                    (action - prev_action).abs().mean(dim=-1)
                )
                for name, value in components.items():
                    component_sums.setdefault(
                        name, torch.zeros(state.shape[0], device=device)
                    )
                    component_sums[name] += (gamma**step) * survival * value
                survival *= 1.0 - term
                next_state = sanitize_state(
                    raw_next_state, layout, joint_limits
                )
                next_history = _history_step(
                    next_state,
                    action,
                    layout,
                    adapter.wheel_joint_ids,
                    adapter.leg_joint_ids,
                    context[..., context_layout.command],
                )
                history = torch.cat(
                    [history[:, 1:], next_history.unsqueeze(1)], dim=1
                )
                state, prev_action = next_state, action
                final_state = state
                if step + 1 in (8, 16, 32):
                    checkpoint_returns[f"return_{step + 1}"] = (
                        total_return.detach().clone()
                    )

        one_step_prediction = active_wm(
            dataset["state"],
            dataset["action"],
            context,
            dataset["prev_action"],
        )
        velocity_rmse = (
            (
                one_step_prediction[..., layout.lin_vel]
                - next_state_real[..., layout.lin_vel]
            )
            .square()
            .mean()
            .sqrt()
        )
        joint_velocity_rmse = (
            (
                one_step_prediction[..., layout.joint_vel]
                - next_state_real[..., layout.joint_vel]
            )
            .square()
            .mean()
            .sqrt()
        )
        torque_rmse = (
            (
                one_step_prediction[..., layout.leg_torque]
                - next_state_real[..., layout.leg_torque]
            )
            .square()
            .mean()
            .sqrt()
        )
        contact_rmse = (
            (
                one_step_prediction[..., layout.wheel_contact_force]
                - next_state_real[..., layout.wheel_contact_force]
            )
            .square()
            .mean()
            .sqrt()
        )
        return {
            "name": policy_name
            + ("_same_interface" if same_interface else ""),
            "return": total_return,
            **checkpoint_returns,
            "survival": survival,
            "energy": energy_total,
            "action_diff": action_l1,
            "components": component_sums,
            "final_state": final_state,
            "one_step_velocity_rmse": float(velocity_rmse),
            "one_step_joint_velocity_rmse": float(joint_velocity_rmse),
            "one_step_torque_rmse": float(torque_rmse),
            "one_step_contact_rmse": float(contact_rmse),
        }

    datasets = {"w3_states": collect_real("w3"), "ppo_states": collect_real("ppo")}
    results = {"config": vars(args_cli), "state_sets": {}, "ranking": []}
    for set_name, dataset in datasets.items():
        policies = {
            "w3": imagined_rollout(dataset, "w3"),
            "ppo": imagined_rollout(dataset, "ppo"),
            "ppo_same_interface": imagined_rollout(
                dataset, "ppo", same_interface=True
            ),
        }
        if len(ensemble_models) > 1:
            for policy_name, same_interface in (
                ("w3", False),
                ("ppo", False),
                ("ppo", True),
            ):
                label = (
                    "ppo_same_interface" if same_interface else policy_name
                )
                member_results = [
                    imagined_rollout(
                        dataset,
                        policy_name,
                        same_interface=same_interface,
                        wm_model=member,
                    )
                    for _member_name, member in ensemble_models
                ]
                member_returns = torch.stack(
                    [result["return"] for result in member_results], dim=0
                )
                policies[label]["ensemble_member_returns"] = {
                    name: float(result["return"].mean())
                    for (name, _model), result in zip(
                        ensemble_models, member_results, strict=True
                    )
                }
                policies[label]["ensemble_return_mean"] = float(
                    member_returns.mean()
                )
                policies[label]["ensemble_disagreement"] = float(
                    member_returns.std(dim=0, unbiased=False).mean()
                )
        set_summary = {
            "num_states": int(dataset["state"].shape[0]),
            "real_future_return": float(dataset["future_return"].mean()),
            "real_reward": float(dataset["real_reward"].mean()),
            "one_step_imag_reward": float(
                dataset["one_step_imag_reward"].mean()
            ),
            "one_step_reward_bias": float(
                (
                    dataset["one_step_imag_reward"]
                    - dataset["real_reward"]
                ).mean()
            ),
            "one_step_reward_rmse": float(
                (
                    dataset["one_step_imag_reward"]
                    - dataset["real_reward"]
                )
                .square()
                .mean()
                .sqrt()
            ),
            "policies": {},
            "ranking": [],
        }
        for name, result in policies.items():
            set_summary["policies"][name] = {
                "imagined_return": float(result["return"].mean()),
                "imagined_return_8": float(
                    result.get("return_8", result["return"]).mean()
                ),
                "imagined_return_16": float(
                    result.get("return_16", result["return"]).mean()
                ),
                "imagined_return_32": float(
                    result.get("return_32", result["return"]).mean()
                ),
                "imagined_energy": float(result["energy"].mean()),
                "imagined_action_diff": float(result["action_diff"].mean()),
                "survival": float(result["survival"].mean()),
                "one_step_velocity_rmse": result[
                    "one_step_velocity_rmse"
                ],
                "one_step_joint_velocity_rmse": result[
                    "one_step_joint_velocity_rmse"
                ],
                "one_step_torque_rmse": result["one_step_torque_rmse"],
                "one_step_contact_rmse": result["one_step_contact_rmse"],
                "components": {
                    component: float(values.mean())
                    for component, values in result["components"].items()
                },
                **{
                    name: result[name]
                    for name in (
                        "ensemble_member_returns",
                        "ensemble_return_mean",
                        "ensemble_disagreement",
                    )
                    if name in result
                },
            }
        w3_return = policies["w3"]["return"]
        for comparator in ("ppo", "ppo_same_interface"):
            difference = w3_return - policies[comparator]["return"]
            set_summary["ranking"].append(
                {
                    "state_set": set_name,
                    "comparison": f"w3_vs_{comparator}",
                    "w3_preferred_fraction": float(
                        (difference > 0.0).float().mean()
                    ),
                    "ppo_preferred_fraction": float(
                        (difference < 0.0).float().mean()
                    ),
                    "mean_w3_minus_comparator": float(difference.mean()),
                    "median_w3_minus_comparator": float(
                        difference.median()
                    ),
                }
            )
        results["state_sets"][set_name] = set_summary

    output_path = Path(args_cli.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
