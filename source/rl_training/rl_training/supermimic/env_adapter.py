"""Isaac Lab adapter for the AS2W-PiperX velocity environment.

This is the only module in the package that touches Isaac Lab.  Keeping the
adapter narrow makes the world-model code independent of simulator internals
and easy to test on CPU.
"""

from __future__ import annotations

import re
from typing import Any

import torch

from .gencoord import quat_apply_inverse
from .state import (
    ContextLayout,
    StateLayout,
    add_official_proprio_noise,
    history_step_from_state,
    policy_obs_from_state,
)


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
        leg_joint_names: list[str] | None = None,
        history_length: int = 10,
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
        self.wheel_action_ids = self._find_wheel_action_ids()
        self.leg_action_ids = [
            index for index in range(state_layout.num_actions) if index not in self.wheel_action_ids
        ]
        body_ids, _ = self.robot.find_bodies([wheel_body_regex], preserve_order=True)
        self.wheel_body_ids = torch.as_tensor(body_ids, device=self.device, dtype=torch.long)
        self._contact_sensor = self.env.scene.sensors.get("contact_forces")
        self._wheel_contact_ids: list[int] | None = None
        self._nonwheel_contact_ids: list[int] | None = None
        self._base_contact_ids: list[int] | None = None
        if self._contact_sensor is not None:
            contact_names = list(self._contact_sensor.body_names)
            wheel_names = [
                self.robot.body_names[int(body_id)] for body_id in self.wheel_body_ids
            ]
            wheel_name_set = set(wheel_names)
            self._wheel_contact_ids = [contact_names.index(name) for name in wheel_names]
            self._nonwheel_contact_ids = [
                index for index, name in enumerate(contact_names) if name not in wheel_name_set
            ]
            base_name = "base_link"
            self._base_contact_ids = (
                [contact_names.index(base_name)] if base_name in contact_names else []
            )
        if leg_joint_names is None:
            self.leg_joint_ids = [
                index
                for index, name in enumerate(self.joint_names)
                if index not in self.wheel_joint_ids
            ]
        else:
            self.leg_joint_ids = [
                self.joint_names.index(name)
                for name in leg_joint_names
                if name in self.joint_names
            ]
            if len(self.leg_joint_ids) != len(leg_joint_names):
                missing = [name for name in leg_joint_names if name not in self.joint_names]
                raise RuntimeError(f"Could not resolve leg joints: {missing}")
        self.history_length = int(history_length)
        self.prev_action = torch.zeros(self.num_envs, state_layout.num_actions, device=self.device)
        self._fallback_history: torch.Tensor | None = None
        self._clean_history: torch.Tensor | None = None
        self._official_history: torch.Tensor | None = None
        self._official_proprio_noise = False

    def set_proprio_noise(self, enabled: bool) -> None:
        """Enable official uniform proprio noise for training rollouts."""
        self._official_proprio_noise = bool(enabled)

    def reset(self) -> Any:
        result = self.env.reset()
        obs = result[0] if isinstance(result, tuple) else result
        self.prev_action.zero_()
        self._fallback_history = None
        self._clean_history = None
        self._official_history = None
        if self.state_layout.is_official_gencoord:
            sensor = history_step_from_state(
                self.state(),
                self.prev_action,
                self.state_layout,
                self.wheel_joint_ids,
                self.leg_joint_ids,
            )
            if self._official_proprio_noise:
                sensor = add_official_proprio_noise(
                    sensor,
                    self.state_layout.num_joints,
                    self.state_layout.num_actions,
                )
            self._official_history = sensor.unsqueeze(1).expand(
                -1, self.history_length, -1
            ).clone()
        return obs

    def step(
        self, action: torch.Tensor, clean_action: torch.Tensor | None = None
    ) -> tuple[Any, torch.Tensor, torch.Tensor, dict]:
        if clean_action is None:
            clean_action = action
        result = self.env.step(action)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = torch.logical_or(terminated, truncated)
        elif len(result) == 4:
            obs, reward, done, info = result
        else:
            raise RuntimeError(f"Unsupported env.step return arity: {len(result)}")

        self.prev_action = clean_action.detach().clone()
        self.prev_action[done.bool()] = 0.0
        if self.state_layout.is_official_gencoord:
            self._advance_official_history(done.bool())
        self._advance_clean_history(obs, clean_action, done.bool())
        return obs, reward, done.bool(), info

    def state(self) -> torch.Tensor:
        if self.state_layout.is_official_gencoord:
            return self._official_gencoord_state()
        data = self.robot.data
        joint_pos = data.joint_pos[:, self.joint_ids] - data.default_joint_pos[:, self.joint_ids]
        joint_pos = joint_pos.clone()
        joint_pos[:, self.wheel_joint_ids] = 0.0
        joint_vel = data.joint_vel[:, self.joint_ids]
        if self.wheel_body_ids.numel() > 0:
            wheel_z = data.body_pos_w[:, self.wheel_body_ids, 2].mean(dim=1)
            body_height = data.root_pos_w[:, 2] - wheel_z + self.wheel_radius
        else:
            body_height = data.root_pos_w[:, 2]
        reward_aux = (
            self.real_reward_aux()
            if self.state_layout.reward_aux_dim > 0
            else None
        )
        return self.state_layout.pack(
            data.root_lin_vel_b,
            data.root_ang_vel_b,
            data.projected_gravity_b,
            joint_pos,
            joint_vel,
            body_height.unsqueeze(-1),
            reward_aux=reward_aux,
        )

    def _official_gencoord_state(self) -> torch.Tensor:
        """Return official GenCoord state stored as ``aux(7) + rep(58)``."""
        data = self.robot.data
        joint_ids = torch.as_tensor(
            self.joint_ids, device=self.device, dtype=torch.long
        )
        joint_pos = (
            data.joint_pos[:, joint_ids]
            - data.default_joint_pos[:, joint_ids]
        )
        joint_pos[:, self.wheel_joint_ids] = 0.0
        joint_vel = data.joint_vel[:, joint_ids]
        env_origins = getattr(self.env.scene, "env_origins", None)
        root_pos = data.root_pos_w
        if env_origins is not None:
            root_pos = root_pos - env_origins
        root_quat = data.root_quat_w
        root_lin_vel_w = data.root_lin_vel_w
        root_ang_vel_w = data.root_ang_vel_w
        world_down = torch.zeros_like(root_lin_vel_w)
        world_down[..., 2] = -1.0
        gravity_b = quat_apply_inverse(root_quat, world_down)
        lin_vel_b = quat_apply_inverse(root_quat, root_lin_vel_w)
        ang_vel_b = quat_apply_inverse(root_quat, root_ang_vel_w)
        z = root_pos[..., 2:3]
        rep_state = torch.cat(
            [
                z,
                gravity_b,
                lin_vel_b,
                ang_vel_b,
                joint_pos,
                joint_vel,
            ],
            dim=-1,
        )
        return torch.cat([root_pos, root_quat, rep_state], dim=-1)

    def real_reward_aux(self) -> torch.Tensor:
        """Read the 18 real torque/contact diagnostics independent of WM state."""
        if self._contact_sensor is None or self._wheel_contact_ids is None:
            raise RuntimeError(
                "Reward auxiliary diagnostics require the 'contact_forces' sensor"
            )
        data = self.robot.data
        leg_torque = data.applied_torque[:, self.leg_joint_ids]
        forces = self._contact_sensor.data.net_forces_w.norm(dim=-1)
        wheel_force = forces[:, self._wheel_contact_ids]
        nonwheel_count = (
            (forces[:, self._nonwheel_contact_ids] > 1.0)
            .sum(dim=-1, keepdim=True)
            if self._nonwheel_contact_ids
            else torch.zeros(self.num_envs, 1, device=self.device)
        )
        base_count = (
            (forces[:, self._base_contact_ids] > 1.0)
            .sum(dim=-1, keepdim=True)
            if self._base_contact_ids
            else torch.zeros(self.num_envs, 1, device=self.device)
        )
        return torch.cat(
            [leg_torque, wheel_force, nonwheel_count, base_count],
            dim=-1,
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
        if self.state_layout.is_official_gencoord:
            history = self.history(obs)
            return history.reshape(
                self.num_envs,
                self.history_length,
                self.state_layout.history_step_dim,
            )[:, -1]
        if self.state_layout.observation_mode == "compact_motion":
            return policy_obs_from_state(
                self.state(),
                self.context(obs),
                self.prev_action,
                self.state_layout,
                self.context_layout,
                wheel_ids=self.wheel_joint_ids,
                leg_ids=self.leg_joint_ids,
            )
        policy = _obs_get(obs, "policy")
        if policy is not None:
            policy = policy.clone()
            action_start = 6 + 3 + 2 * self.state_layout.num_joints
            policy[..., action_start : action_start + self.state_layout.num_actions] = self.prev_action
            return policy
        return policy_obs_from_state(
            self.state(),
            self.context(obs),
            self.prev_action,
            self.state_layout,
            self.context_layout,
            wheel_ids=self.wheel_joint_ids,
            leg_ids=self.leg_joint_ids,
        )

    def history(self, obs: Any) -> torch.Tensor:
        if self.state_layout.is_official_gencoord:
            if self._official_history is None:
                sensor = history_step_from_state(
                    self.state(),
                    self.prev_action,
                    self.state_layout,
                    self.wheel_joint_ids,
                    self.leg_joint_ids,
                )
                if self._official_proprio_noise:
                    sensor = add_official_proprio_noise(
                        sensor,
                        self.state_layout.num_joints,
                        self.state_layout.num_actions,
                    )
                self._official_history = sensor.unsqueeze(1).expand(
                    -1, self.history_length, -1
                ).clone()
            return self._official_history.flatten(1)
        if self.state_layout.observation_mode == "compact_motion":
            context = self.context(obs)
            step = history_step_from_state(
                self.state(),
                self.prev_action,
                self.state_layout,
                self.wheel_joint_ids,
                self.leg_joint_ids,
                context[..., self.context_layout.command],
            )
            if self._fallback_history is None:
                self._fallback_history = step.unsqueeze(1).expand(
                    -1, self.history_length, -1
                ).clone()
            else:
                self._fallback_history = torch.cat(
                    [self._fallback_history[:, 1:], step.unsqueeze(1)], dim=1
                )
            return self._fallback_history.flatten(1)
        history = _obs_get(obs, "history")
        if history is not None:
            if self._clean_history is None:
                clean = history.reshape(self.num_envs, 10, -1).clone()
                clean[..., [6 + index for index in self.wheel_joint_ids]] = 0.0
                clean[..., -self.state_layout.num_actions :] = self.prev_action.unsqueeze(1)
                self._clean_history = clean
            return self._clean_history.flatten(1)
        step = history_step_from_state(
            self.state(),
            self.prev_action,
            self.state_layout,
            self.wheel_joint_ids,
            self.leg_joint_ids,
        )
        if self._fallback_history is None:
            self._fallback_history = step.unsqueeze(1).expand(
                -1, self.history_length, -1
            ).clone()
        else:
            self._fallback_history = torch.cat([self._fallback_history[:, 1:], step.unsqueeze(1)], dim=1)
        return self._fallback_history.flatten(1)

    def teacher_history(self, obs: Any) -> torch.Tensor:
        """Return the unmodified environment history expected by the PPO teacher."""
        history = _obs_get(obs, "history")
        if history is None:
            raise RuntimeError("The PPO teacher requires the environment 'history' observation group")
        return history

    def _advance_clean_history(
        self, obs: Any, clean_action: torch.Tensor, done: torch.Tensor
    ) -> None:
        if self.state_layout.is_official_gencoord:
            return
        if self.state_layout.observation_mode == "compact_motion":
            return
        history = _obs_get(obs, "history")
        if history is None:
            return
        clean = history.reshape(self.num_envs, 10, -1)
        latest = clean[:, -1].clone()
        latest[..., [6 + index for index in self.wheel_joint_ids]] = 0.0
        hist_action = clean_action.clone()
        hist_action[done] = 0.0
        latest[..., -self.state_layout.num_actions :] = hist_action
        if self._clean_history is None:
            self._clean_history = clean.clone()
            self._clean_history[..., -self.state_layout.num_actions :] = self.prev_action.unsqueeze(1)
        shifted = torch.cat([self._clean_history[:, 1:], latest.unsqueeze(1)], dim=1)
        reset_hist = latest.unsqueeze(1).expand(-1, 10, -1)
        self._clean_history = torch.where(done[:, None, None], reset_hist, shifted)

    def _advance_official_history(self, done: torch.Tensor) -> None:
        sensor = history_step_from_state(
            self.state(),
            self.prev_action,
            self.state_layout,
            self.wheel_joint_ids,
            self.leg_joint_ids,
        )
        if self._official_proprio_noise:
            sensor = add_official_proprio_noise(
                sensor,
                self.state_layout.num_joints,
                self.state_layout.num_actions,
            )
        if self._official_history is None:
            self._official_history = sensor.unsqueeze(1).expand(
                -1, self.history_length, -1
            ).clone()
            return
        shifted = torch.cat(
            [self._official_history[:, 1:], sensor.unsqueeze(1)],
            dim=1,
        )
        reset_hist = sensor.unsqueeze(1).expand(
            -1, self.history_length, -1
        )
        self._official_history = torch.where(
            done[:, None, None], reset_hist, shifted
        )

    def _command(self, name: str, dim: int) -> torch.Tensor:
        try:
            return self.env.command_manager.get_command(name)
        except (KeyError, AttributeError):
            return torch.zeros(self.num_envs, dim, device=self.device)

    def _find_wheel_action_ids(self) -> list[int]:
        """Map wheel joints to positions in the concatenated policy action."""
        wheel_joints = set(self.wheel_joint_ids)
        wheel_action_ids: list[int] = []
        action_offset = 0
        for term_name in self.env.action_manager.active_terms:
            term = self.env.action_manager.get_term(term_name)
            if term.action_dim == 0:
                continue
            term_joint_names = getattr(term, "joint_names", [])
            term_joint_ids = [self.joint_names.index(name) for name in term_joint_names if name in self.joint_names]
            if not term_joint_ids:
                term_joint_ids = list(getattr(term, "_joint_ids", []))
            if term_joint_ids and all(index in wheel_joints for index in term_joint_ids):
                wheel_action_ids.extend(range(action_offset, action_offset + term.action_dim))
            action_offset += term.action_dim
        if len(wheel_action_ids) != len(self.wheel_joint_ids):
            raise RuntimeError(
                "Could not map wheel joints to policy-action dimensions: "
                f"wheel_joints={self.wheel_joint_ids}, wheel_actions={wheel_action_ids}"
            )
        return wheel_action_ids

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

    def action_scale_offset(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the environment's raw-action to actuator-target transform."""
        scales: list[torch.Tensor] = []
        offsets: list[torch.Tensor] = []
        for name in self.env.action_manager.active_terms:
            term = self.env.action_manager.get_term(name)
            if term.action_dim == 0:
                continue
            scale = getattr(term, "_scale", None)
            offset = getattr(term, "_offset", None)
            if scale is None or offset is None:
                raise RuntimeError(f"Action term {name!r} does not expose scale/offset")
            scale = torch.as_tensor(scale, dtype=torch.float32, device=self.device)
            offset = torch.as_tensor(offset, dtype=torch.float32, device=self.device)
            if scale.ndim > 1:
                scale = scale[0]
            if offset.ndim > 1:
                offset = offset[0]
            if scale.numel() == 1:
                scale = scale.expand(term.action_dim)
            if offset.numel() == 1:
                offset = offset.expand(term.action_dim)
            if scale.numel() != term.action_dim or offset.numel() != term.action_dim:
                raise RuntimeError(
                    f"Action term {name!r} has dim={term.action_dim}, "
                    f"scale={scale.numel()}, offset={offset.numel()}"
                )
            scales.append(scale.reshape(-1))
            offsets.append(offset.reshape(-1))
        if not scales:
            return (
                torch.ones(self.state_layout.num_actions, device=self.device),
                torch.zeros(self.state_layout.num_actions, device=self.device),
            )
        return torch.cat(scales), torch.cat(offsets)


__all__ = ["AS2WPiperXAdapter"]
