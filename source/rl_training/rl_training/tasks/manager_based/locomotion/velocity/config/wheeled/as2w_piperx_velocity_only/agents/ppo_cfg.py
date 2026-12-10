"""Current PPORoA implementation with SuperMimic-compatible input width."""

from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.agents.rsl_rl_ppo_cfg import (
    AS2WPiperXHistoryPPORunnerCfg,
)


@configclass
class AS2WPiperXVelocityOnlyPPORunnerCfg(AS2WPiperXHistoryPPORunnerCfg):
    """History-MLP PPO with no body/EE/arm inputs or body-pose tracking."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "ppo_as2w_piperx_velocity_only"
        self.max_iterations = 5000
        self.save_interval = 500
        self.obs_groups = {
            "policy": ["policy_compact", "velocity_goal"],
            "critic": ["critic_compact", "velocity_goal", "privileged"],
            "history": ["history"],
            "privileged": ["privileged"],
        }
        self.policy.history_length = 5
        self.policy.history_encoder_type = "mlp"
        self.policy.history_encoder_mlp_hidden_dims = (256, 128)
        self.policy.latent_dim = 32
        self.policy.actor_hidden_dims = [512, 256, 128]
        self.policy.critic_hidden_dims = [512, 256, 128]
        self.policy.teacher_recon_hidden_dims = (128, 128)
        self.algorithm.teacher_recon_coef = 1.0
        self.clip_actions = 100.0


__all__ = ["AS2WPiperXVelocityOnlyPPORunnerCfg"]
