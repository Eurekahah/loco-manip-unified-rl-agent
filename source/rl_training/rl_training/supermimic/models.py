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
    """Residual dynamics ``s_{t+1} = s_t + f(s_t, a_t, c_t, a_{t-1})``."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        context_dim: int,
        hidden: tuple[int, ...] = (512, 512, 512),
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.context_dim = context_dim
        self.state_norm = RunningNorm(state_dim)
        self.action_norm = RunningNorm(action_dim)
        self.context_norm = RunningNorm(context_dim)
        self.target_norm = RunningNorm(state_dim, eps=1e-4)
        self.net = mlp(state_dim + 2 * action_dim + context_dim, hidden, state_dim, act=nn.SiLU)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def predict_delta(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat(
            [self.state_norm(state), self.action_norm(action), self.context_norm(context), self.action_norm(prev_action)],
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
        return state + self.predict_delta(state, action, context, prev_action)

    @torch.no_grad()
    def update_normalizers(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        prev_action: torch.Tensor,
        next_state: torch.Tensor,
    ) -> None:
        self.state_norm.update(state)
        self.action_norm.update(action)
        self.context_norm.update(context)
        self.target_norm.update(next_state - state)


class HistoryActor(nn.Module):
    """Deterministic actor with the same 83 + 700 deployment inputs."""

    def __init__(
        self,
        obs_dim: int = 83,
        action_dim: int = 16,
        history_length: int = 10,
        history_step_dim: int = 70,
        latent_dim: int = 64,
        hidden: tuple[int, ...] = (512, 256, 128),
        encoder_channels: tuple[int, ...] = (64, 64, 64),
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.history_length = history_length
        self.history_step_dim = history_step_dim
        self.obs_norm = RunningNorm(obs_dim)
        self.history_norm = RunningNorm(history_step_dim)

        encoder: list[nn.Module] = []
        in_ch = history_step_dim
        for i, out_ch in enumerate(encoder_channels):
            kernel = 4 if i == 0 else 3
            stride = 2 if i == 0 else 1
            encoder.extend([nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=1), nn.ELU()])
            in_ch = out_ch
        self.history_encoder = nn.Sequential(*encoder)
        self.latent_dim = latent_dim
        self.latent_proj = nn.Linear(encoder_channels[-1], latent_dim)
        self.actor = mlp(obs_dim + latent_dim, hidden, action_dim)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def forward(self, policy_obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        hist = history.reshape(-1, self.history_length, self.history_step_dim)
        hist = self.history_norm(hist).transpose(1, 2)
        latent = self.latent_proj(self.history_encoder(hist).mean(dim=-1))
        return self.actor(torch.cat([self.obs_norm(policy_obs), latent], dim=-1))

    @torch.no_grad()
    def update_normalizers(self, policy_obs: torch.Tensor, history: torch.Tensor) -> None:
        self.obs_norm.update(policy_obs)
        self.history_norm.update(history.reshape(-1, self.history_step_dim))


class Critic(nn.Module):
    """Value function over compact state, context, and previous action."""

    def __init__(self, input_dim: int, hidden: tuple[int, ...] = (512, 256, 128)):
        super().__init__()
        self.norm = RunningNorm(input_dim)
        self.net = mlp(input_dim, hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x)).squeeze(-1)


__all__ = ["Critic", "HistoryActor", "RunningNorm", "WorldModel", "mlp"]
