"""Compare the differentiable PPO-aligned reward with Isaac Lab reward terms."""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--steps", type=int, default=20)
parser.add_argument(
    "--task",
    default="Supermimic-AS2W-PiperX-Scratch-3D-PPOReward-v0",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import rl_training.tasks  # noqa: F401, E402
from rl_training.supermimic.env_adapter import AS2WPiperXAdapter  # noqa: E402
from rl_training.supermimic.rewards import (  # noqa: E402
    RewardWeights,
    velocity_reward_components,
)
from rl_training.supermimic.state import (  # noqa: E402
    REWARD_AUX_DIM,
    ContextLayout,
    StateLayout,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (  # noqa: E402
    AS2W_PIPERX_PROFILE,
)


@hydra_task_config(args_cli.task, None)
def main(env_cfg, _agent_cfg=None) -> None:
    env_cfg.scene.num_envs = 1
    env = gym.make(args_cli.task, cfg=env_cfg)
    obs, _ = env.reset()
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    action_dim = int(unwrapped.action_manager.total_action_dim)
    state_layout = StateLayout(
        num_joints=len(robot.joint_names),
        num_actions=action_dim,
        num_feet=len(AS2W_PIPERX_PROFILE.body_groups.wheels),
        observation_mode="compact_motion",
        reward_aux_dim=REWARD_AUX_DIM,
    )
    privileged = obs["privileged"]
    context_layout = ContextLayout(sim_dim=privileged.shape[-1])
    adapter = AS2WPiperXAdapter(
        env,
        state_layout,
        context_layout,
        wheel_body_regex=AS2W_PIPERX_PROFILE.foot_body_regex,
        wheel_joint_regex=AS2W_PIPERX_PROFILE.wheel_joint_regex,
        wheel_radius=AS2W_PIPERX_PROFILE.wheel_radius,
        leg_joint_names=list(AS2W_PIPERX_PROFILE.joint_groups.legs),
        history_length=5,
    )
    obs = adapter.reset()

    term_names = list(unwrapped.reward_manager._term_names)
    diffs: dict[str, list[float]] = {}
    samples: list[tuple[float, float, float, float, float, float, float, float]] = []
    for _ in range(args_cli.steps):
        state = adapter.state()
        context = adapter.context(obs)
        prev_action = adapter.prev_action.clone()
        action = torch.zeros(1, action_dim, device=adapter.device)
        obs, _, _, _ = adapter.step(action, clean_action=action)
        next_state = adapter.state()
        ours = velocity_reward_components(
            state,
            next_state,
            action,
            prev_action,
            context,
            state_layout,
            context_layout,
            RewardWeights(),
            step_dt=adapter.step_dt,
            wheel_ids=adapter.wheel_joint_ids,
            ppo_aligned=True,
            leg_ids=adapter.leg_joint_ids,
            joint_limits=adapter.joint_limits,
        )
        # RewardManager stores per-second rates; our components already include dt.
        real = unwrapped.reward_manager._step_reward[0].detach() * adapter.step_dt
        for name, value in zip(term_names, real, strict=True):
            expected = float(ours.get(name, torch.zeros((), device=adapter.device)))
            diffs.setdefault(name, []).append(float(value) - expected)
            if name == "track_lin_vel_xy_exp" and len(samples) < 5:
                cmd = context[0, context_layout.command]
                vel = next_state[0, state_layout.lin_vel]
                samples.append(
                    (
                        float(cmd[0]),
                        float(cmd[1]),
                        float(vel[0]),
                        float(vel[1]),
                        float(value),
                        expected,
                        float(real.sum()),
                        float(sum(ours.values())),
                    )
                )

    for name in term_names:
        errors = torch.tensor(diffs.get(name, [0.0]))
        print(
            f"{name:36s} mae={errors.abs().mean().item():.6g} "
            f"bias={errors.mean().item():+.6g}"
        )
    print("track_lin samples:")
    for sample in samples:
        print(sample)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
