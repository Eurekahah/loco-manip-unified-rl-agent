"""Isaac Lab adapter for the AS2W-PiperX velocity environment.

This is the only module in the package that touches Isaac Lab.  Keeping the
adapter narrow makes the world-model code independent of simulator internals
and easy to test on CPU.
"""

from __future__ import annotations

import re
from typing import Any

import torch

from .state import ContextLayout, StateLayout, history_step_from_state, policy_obs_from_state


def _obs_get(obs: Any, key: str) -> torch.Tensor | None:
    if isinstance(obs, tuple):
        obs = obs[0]
    try:
        return obs[key]
    except (KeyError, TypeError, IndexError):
        return None


class AS2WPiperXAdapter:
    """Read compact state and commands from an Isaac Lab manager-based env."""

    def __init__(
        self,
        env: Any,
        state_layout: StateLayout,
        context_layout: ContextLayout,
        wheel_body_regex: str = ".*_foot",
        wheel_joint_regex: str = ".*_foot",
        wheel_radius: float = 0.0774,
        joint_names: list[str] | None = None,
    ):
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        self.state_layout = state_layout
        self.context_layout = context_layout
        self.robot = self.env.scene["robot"]
        self.device = self.robot.device
        self.num_envs = int(self.env.num_envs)
        self.step_dt = float(getattr(self.env, "step_dt", 0.02))
        self.max_episode_length = int(getattr(self.env, "max_episode_length", 1000))
        self.wheel_radius = float(wheel_radius)

        if joint_names is None:
            self.joint_names = list(self.robot.joint_names)
            self.joint_ids = torch.arange(len(self.joint_names), device=self.device)
        else:
            ids, names = self.robot.find_joints(joint_names, preserve_order=True)
            self.joint_ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
            self.joint_names = list(names)

        self.wheel_joint_ids = [i for i, name in enumerate(self.joint_names) if re.fullmatch(wheel_joint_regex, name)]
        body_ids, _ = self.robot.find_bodies([wheel_body_regex], preserve_order=True)
        self.wheel_body_ids = torch.as_tensor(body_ids, device=self.device, dtype=torch.long)
        self.prev_action = torch.zeros(self.num_envs, state_layout.num_actions, device=self.device)
        self._fallback_history: torch.Tensor | None = None

    def reset(self) -> Any:
        result = self.env.reset()
        obs = result[0] if isinstance(result, tuple) else result
        self.prev_action.zero_()
        self._fallback_history = None
        return obs

    def step(self, action: torch.Tensor) -> tuple[Any, torch.Tensor, torch.Tensor, dict]:
        result = self.env.step(action)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = torch.logical_or(terminated, truncated)
        elif len(result) == 4:
            obs, reward, done, info = result
        else:
            raise RuntimeError(f"Unsupported env.step return arity: {len(result)}")

        self.prev_action = action.detach().clone()
        self.prev_action[done.bool()] = 0.0
        return obs, reward, done.bool(), info

    def state(self) -> torch.Tensor:
        data = self.robot.data
        joint_pos = data.joint_pos[:, self.joint_ids] - data.default_joint_pos[:, self.joint_ids]
        joint_vel = data.joint_vel[:, self.joint_ids]
        if self.wheel_body_ids.numel() > 0:
            wheel_z = data.body_pos_w[:, self.wheel_body_ids, 2].mean(dim=1)
            body_height = data.root_pos_w[:, 2] - wheel_z + self.wheel_radius
        else:
            body_height = data.root_pos_w[:, 2]
        return self.state_layout.pack(
            data.root_lin_vel_b,
            data.root_ang_vel_b,
            data.projected_gravity_b,
            joint_pos,
            joint_vel,
            body_height.unsqueeze(-1),
        )

    def context(self, obs: Any) -> torch.Tensor:
        command = self._command("base_velocity", 3)
        body_pose = self._command("body_pose", 3)
        ee_goal = self._command("ee_pose", 7)
        privileged = _obs_get(obs, "privileged")
        if privileged is None:
            privileged = torch.zeros(self.num_envs, self.context_layout.sim_dim, device=self.device)
        return torch.cat([command, body_pose, ee_goal, privileged], dim=-1)

    def policy_obs(self, obs: Any) -> torch.Tensor:
        policy = _obs_get(obs, "policy")
        if policy is not None:
            return policy
        return policy_obs_from_state(
            self.state(),
            self.context(obs),
            self.prev_action,
            self.state_layout,
            self.context_layout,
            wheel_ids=self.wheel_joint_ids,
        )

    def history(self, obs: Any) -> torch.Tensor:
        history = _obs_get(obs, "history")
        if history is not None:
            return history
        step = history_step_from_state(self.state(), self.prev_action, self.state_layout)
        if self._fallback_history is None:
            self._fallback_history = step.unsqueeze(1).expand(-1, 10, -1).clone()
        else:
            self._fallback_history = torch.cat([self._fallback_history[:, 1:], step.unsqueeze(1)], dim=1)
        return self._fallback_history.flatten(1)

    def _command(self, name: str, dim: int) -> torch.Tensor:
        try:
            return self.env.command_manager.get_command(name)
        except (KeyError, AttributeError):
            return torch.zeros(self.num_envs, dim, device=self.device)

    @property
    def episode_step(self) -> torch.Tensor:
        return self.env.episode_length_buf.long()

    @property
    def joint_limits(self) -> torch.Tensor:
        """Joint limits expressed relative to the default pose (matches ``state``)."""
        limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
        default = self.robot.data.default_joint_pos[:, self.joint_ids]
        if limits.ndim == 3:
            limits = limits[0]
            default = default[0]
        return limits - default.unsqueeze(-1)


__all__ = ["AS2WPiperXAdapter"]
