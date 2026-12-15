"""Adapter for loading an rsl_rl history actor as a SuperMimic teacher."""

from __future__ import annotations

from pathlib import Path

import torch
from tensordict import TensorDict

from rsl_rl.modules import ActorCriticHistory


class PPOHistoryTeacher:
    """Deployment-time deterministic actor from an ``ActorCriticHistory`` checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device,
        policy_dim: int = 83,
        history_dim: int = 700,
        privileged_dim: int = 54,
        critic_dim: int = 140,
        action_dim: int = 16,
        history_length: int = 10,
        history_encoder_type: str = "tcn",
        history_encoder_mlp_hidden_dims: tuple[int, ...] = (256, 128),
    ):
        self.device = torch.device(device)
        self.policy_dim = int(policy_dim)
        self.history_dim = int(history_dim)
        self.privileged_dim = int(privileged_dim)
        self.critic_dim = int(critic_dim)
        self.action_dim = int(action_dim)
        self.history_length = int(history_length)

        obs = TensorDict(
            {
                "policy": torch.zeros(1, self.policy_dim, device=self.device),
                "history": torch.zeros(1, self.history_dim, device=self.device),
                "privileged": torch.zeros(1, self.privileged_dim, device=self.device),
                "critic": torch.zeros(1, self.critic_dim, device=self.device),
            },
            batch_size=[1],
            device=self.device,
        )
        self.model = ActorCriticHistory(
            obs,
            obs_groups={
                "policy": ["policy"],
                "history": ["history"],
                "privileged": ["privileged"],
                "critic": ["critic"],
            },
            num_actions=self.action_dim,
            latent_dim=32,
            history_length=self.history_length,
            history_encoder_hidden_channels=(32, 32, 32),
            history_encoder_kernel_sizes=(4, 3, 2),
            history_encoder_strides=(2, 1, 1),
            history_encoder_type=history_encoder_type,
            history_encoder_mlp_hidden_dims=history_encoder_mlp_hidden_dims,
            privileged_encoder_hidden_dims=(128, 64),
            teacher_recon_hidden_dims=(128, 128),
            actor_hidden_dims=(512, 256, 128),
            critic_hidden_dims=(512, 256, 128),
            activation="elu",
            init_noise_std=1.0,
            noise_std_type="log",
            max_noise_std=1.2,
        ).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def act(self, policy_obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        batch = policy_obs.shape[0]
        obs = TensorDict(
            {
                "policy": policy_obs,
                "history": history,
                "privileged": torch.zeros(
                    batch, self.privileged_dim, device=self.device, dtype=policy_obs.dtype
                ),
                "critic": torch.zeros(
                    batch, self.critic_dim, device=self.device, dtype=policy_obs.dtype
                ),
            },
            batch_size=[batch],
            device=self.device,
        )
        return self.model.act_inference(obs)


__all__ = ["PPOHistoryTeacher"]
