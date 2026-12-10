"""Differentiable world model, history actor, and critic.

The architecture follows the SuperMimic reproduction pattern used by the
wheelbipe port, but keeps the AS2W-PiperX deployment observation layout:

* actor: ``history (H x 70) -> TCN latent`` plus the current 83-D observation;
* world model: residual dynamics on the compact physical state;
* critic: state + context + previous action, used only for bootstrapping.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def mlp(inp: int, hidden: tuple[int, ...], out: int, act: type[nn.Module] = nn.ELU) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = inp
    for width in hidden:
        layers.extend([nn.Linear(dim, width), act()])
        dim = width
    layers.append(nn.Linear(dim, out))
    return nn.Sequential(*layers)


def normed_mlp(
    inp: int, hidden: tuple[int, ...], out: int, act: type[nn.Module] = nn.SiLU
) -> nn.Sequential:
    """MLP with per-layer normalization, matching the official dynamics block."""
    layers: list[nn.Module] = []
    dim = inp
    for width in hidden:
        layers.extend([nn.Linear(dim, width), nn.LayerNorm(width), act()])
        dim = width
    layers.append(nn.Linear(dim, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer with non-gradient updates."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        n = x.shape[0]
        if n == 0:
            return
        mean = x.mean(0)
        var = x.var(0, unbiased=False)
        total = self.count + n
        delta = mean - self.mean
        self.mean.add_(delta * n / total)
        self.var.copy_((self.var * self.count + var * n + delta.square() * self.count * n / total) / total)
        self.count.add_(n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std()

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)


class WorldModel(nn.Module):
    """Differentiable dynamics with optional semi-implicit position integration.

    The unstructured model predicts the full residual ``s_{t+1} - s_t``.
    The structured mode predicts velocity increments and corrections on top of
    the position gravity/joint/height drift implied by those velocities. This
    follows the acceleration-level world-model variants that are more stable
    over long imagined rollouts.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        context_dim: int,
        hidden: tuple[int, ...] = (512, 512, 512),
        action_scale: torch.Tensor | None = None,
        action_offset: torch.Tensor | None = None,
        structured: bool = False,
        step_dt: float = 0.02,
        joint_pos_mask: torch.Tensor | None = None,
        activation: str = "silu",
        reward_aux_dim: int = 0,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.context_dim = context_dim
        self.structured = bool(structured)
        self.step_dt = float(step_dt)
        self.reward_aux_dim = int(reward_aux_dim)
        self.state_norm = RunningNorm(state_dim)
        self.action_norm = RunningNorm(action_dim)
        self.context_norm = RunningNorm(context_dim)
        self.target_norm = RunningNorm(state_dim, eps=1e-4)
        self.register_buffer(
            "action_scale",
            torch.ones(action_dim) if action_scale is None else action_scale.clone(),
        )
        self.register_buffer(
            "action_offset",
            torch.zeros(action_dim) if action_offset is None else action_offset.clone(),
        )
        if joint_pos_mask is None:
            joint_pos_mask = torch.ones(max(state_dim - 10, 0) // 2)
        self.register_buffer(
            "joint_pos_mask",
            joint_pos_mask.float().reshape(-1).clone(),
            persistent=False,
        )
        act = nn.GELU if activation.lower() == "gelu" else nn.SiLU
        self.net = normed_mlp(
            state_dim + 2 * action_dim + context_dim,
            hidden,
            state_dim,
            act=act,
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _split_state(self, state: torch.Tensor) -> tuple[torch.Tensor, ...]:
        num_joints = self.joint_pos_mask.numel()
        lin_vel = state[..., 0:3]
        ang_vel = state[..., 3:6]
        gravity = state[..., 6:9]
        joint_pos = state[..., 9 : 9 + num_joints]
        joint_vel = state[..., 9 + num_joints : 9 + 2 * num_joints]
        body_height = state[..., 9 + 2 * num_joints : 10 + 2 * num_joints]
        reward_aux = state[..., 10 + 2 * num_joints :]
        return lin_vel, ang_vel, gravity, joint_pos, joint_vel, body_height, reward_aux

    def _semi_implicit_drift(
        self,
        state: torch.Tensor,
        next_lin_vel: torch.Tensor,
        next_ang_vel: torch.Tensor,
        next_joint_vel: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-correction state implied by trapezoidal position integration."""
        lin_vel, ang_vel, gravity, joint_pos, joint_vel, body_height, reward_aux = self._split_state(state)
        dt = self.step_dt
        old_weight = 0.375
        new_weight = 0.625

        blended_ang_vel = old_weight * ang_vel + new_weight * next_ang_vel
        gravity_delta = -torch.cross(
            blended_ang_vel,
            gravity,
            dim=-1,
        ) * dt
        next_gravity = gravity + gravity_delta
        next_gravity = next_gravity / next_gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        next_joint_pos = joint_pos + dt * (
            old_weight * joint_vel + new_weight * next_joint_vel
        )
        next_joint_pos = next_joint_pos * self.joint_pos_mask

        next_height = body_height + dt * (
            old_weight * lin_vel[..., 2:3] + new_weight * next_lin_vel[..., 2:3]
        )
        parts = [
            lin_vel,
            ang_vel,
            next_gravity,
            next_joint_pos,
            joint_vel,
            next_height,
        ]
        if self.reward_aux_dim > 0:
            parts.append(reward_aux)
        return torch.cat(parts, dim=-1)

    def _target_delta(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        if not self.structured:
            return next_state - state
        next_lin_vel, next_ang_vel, _, _, next_joint_vel, _, _ = self._split_state(next_state)
        drift = self._semi_implicit_drift(
            state,
            next_lin_vel,
            next_ang_vel,
            next_joint_vel,
        )
        return next_state - drift

    def predict_delta(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat(
            [
                self.state_norm(state),
                self.action_norm(self.proc(action)),
                self.context_norm(context),
                self.action_norm(self.proc(prev_action)),
            ],
            dim=-1,
        )
        delta = self.net(x) * self.target_norm.std() + self.target_norm.mean
        return delta

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        delta = self.predict_delta(state, action, context, prev_action)
        if not self.structured:
            return state + delta
        lin_vel, ang_vel, _, _, joint_vel, _, _ = self._split_state(state)
        next_lin_vel = lin_vel + delta[..., 0:3]
        next_ang_vel = ang_vel + delta[..., 3:6]
        joint_vel_start = 9 + self.joint_pos_mask.numel()
        joint_vel_stop = joint_vel_start + self.joint_pos_mask.numel()
        next_joint_vel = joint_vel + delta[..., joint_vel_start:joint_vel_stop]
        drift = self._semi_implicit_drift(
            state,
            next_lin_vel,
            next_ang_vel,
            next_joint_vel,
        )
        next_state = drift + delta
        joint_start = 9
        joint_stop = joint_start + self.joint_pos_mask.numel()
        next_state = torch.cat(
            [
                next_state[..., :joint_start],
                next_state[..., joint_start:joint_stop] * self.joint_pos_mask,
                next_state[..., joint_stop:],
            ],
            dim=-1,
        )
        return next_state

    def proc(self, action: torch.Tensor) -> torch.Tensor:
        """Map raw policy actions to actuator targets before normalization."""
        return action * self.action_scale + self.action_offset

    @torch.no_grad()
    def update_normalizers(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        prev_action: torch.Tensor,
        next_state: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> None:
        if mask is not None:
            valid = mask.bool().reshape(-1)
            if not bool(valid.any()):
                return
            state = state.reshape(-1, state.shape[-1])[valid]
            action = action.reshape(-1, action.shape[-1])[valid]
            context = context.reshape(-1, context.shape[-1])[valid]
            prev_action = prev_action.reshape(-1, prev_action.shape[-1])[valid]
            next_state = next_state.reshape(-1, next_state.shape[-1])[valid]
        self.state_norm.update(state)
        self.action_norm.update(self.proc(action))
        self.context_norm.update(context)
        self.target_norm.update(self._target_delta(state, next_state))


class HistoryActor(nn.Module):
    """Deterministic actor consuming current proprioception plus flattened history.

    This follows the official SuperMimic actor layout: the full m-frame
    proprioceptive history is normalized and flattened into the MLP. There is
    no recurrent/convolutional history encoder or reconstruction objective.
    """

    def __init__(
        self,
        obs_dim: int = 83,
        action_dim: int = 16,
        history_length: int = 10,
        history_step_dim: int = 70,
        hidden: tuple[int, ...] = (512, 256, 128),
        action_limit: float = 3.0,
        action_mask: torch.Tensor | None = None,
        goal_length: int = 0,
        goal_dim: int = 6,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.history_length = history_length
        self.history_step_dim = history_step_dim
        self.goal_length = int(goal_length)
        self.goal_dim = int(goal_dim)
        self.action_limit = float(action_limit)
        if action_mask is None:
            self.action_mask = None
        else:
            self.register_buffer("action_mask", action_mask.float().clone(), persistent=False)
        self.obs_norm = RunningNorm(obs_dim)
        self.history_norm = RunningNorm(history_step_dim)
        self.goal_norm = RunningNorm(goal_dim) if self.goal_length > 0 else None
        self.actor = normed_mlp(
            obs_dim + history_length * history_step_dim + self.goal_length * self.goal_dim,
            hidden,
            action_dim,
            act=nn.GELU,
        )
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def forward(
        self,
        policy_obs: torch.Tensor,
        history: torch.Tensor,
        goal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hist = history.reshape(-1, self.history_length, self.history_step_dim)
        hist = self.history_norm(hist).flatten(1)
        inputs = [self.obs_norm(policy_obs), hist]
        if self.goal_length > 0:
            if goal is None:
                raise ValueError("goal trajectory is required when goal_length > 0")
            goal = goal.reshape(-1, self.goal_length, self.goal_dim)
            inputs.append(self.goal_norm(goal).flatten(1))
        action = self.actor(torch.cat(inputs, dim=-1))
        if self.action_mask is not None:
            action = action * self.action_mask
        return action.clamp(-self.action_limit, self.action_limit)

    @torch.no_grad()
    def update_normalizers(
        self,
        policy_obs: torch.Tensor,
        history: torch.Tensor,
        goal: torch.Tensor | None = None,
    ) -> None:
        self.obs_norm.update(policy_obs)
        self.history_norm.update(history.reshape(-1, self.history_step_dim))
        if self.goal_length > 0:
            if goal is None:
                raise ValueError("goal trajectory is required when goal_length > 0")
            self.goal_norm.update(goal.reshape(-1, self.goal_length, self.goal_dim))


class Critic(nn.Module):
    """Value function over compact state, context, and previous action."""

    def __init__(self, input_dim: int, hidden: tuple[int, ...] = (512, 256, 128)):
        super().__init__()
        self.norm = RunningNorm(input_dim)
        self.net = mlp(input_dim, hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x)).squeeze(-1)


__all__ = ["Critic", "HistoryActor", "RunningNorm", "WorldModel", "mlp"]
