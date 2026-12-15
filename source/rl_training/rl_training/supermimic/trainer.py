"""SuperMimic training loop for AS2W-PiperX.

One iteration is:

1. collect simulator transitions with the current actor;
2. fit the differentiable world model on short replay windows;
3. imagine a horizon with the actor, backpropagate the differentiable reward;
4. fit the critic on the imagined rollout and repeat.
"""

from __future__ import annotations

import csv
import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .buffer import ReplayBuffer
from .models import (
    Critic,
    HistoryActor,
    WorldModel,
    action_filter_alpha_vector,
    causal_action_filter,
    joint_limit_action_bounds,
)
from .real_ppo import (
    RealPPORollout,
    compute_gae,
    gaussian_log_prob,
)
from .rewards import (
    RewardWeights,
    analytic_leg_pd_torque,
    attitude_stability_penalty,
    joint_limit_overruns,
    support_contact_penalty,
    termination_prob,
    velocity_reward_components,
)
from .state import (
    add_compact_current_proprio_noise,
    add_compact_history_proprio_noise,
    ContextLayout,
    StateLayout,
    goal_dim_for_mode,
    goal_trajectory,
    history_step_from_state,
    history_window_from_states,
    policy_obs_from_state,
    sanitize_state,
)
from .teacher import PPOHistoryTeacher

_REWARD_COMPONENT_NAMES = (
    "is_terminated",
    "track_lin_vel_xy_exp",
    "track_ang_vel_z_exp",
    "upward",
    "feet_contact_without_cmd",
    "body_height_tracking",
    "body_pitch_tracking",
    "body_roll_tracking",
    "stand_still_vel",
    "stand_still_wheel_vel",
    "hip_joint_pos_penalty",
    "thigh_joint_pos_penalty",
    "calf_joint_pos_penalty",
    "joint_mirror",
    "joint_pos",
    "action_rate_l2",
    "joint_torques_l2",
    "joint_acc_l2",
    "joint_acc_wheel_l2",
    "joint_power",
    "joint_pos_limits",
    "undesired_contacts",
    "undesired_base_link_contacts",
    "contact_forces",
    "support_contact",
    "attitude_stability",
)


@dataclass
class TrainConfig:
    iterations: int = 20000
    buffer_steps: int = 1000
    utd: float = 0.5
    horizon: int = 32
    history_length: int = 10
    goal_length: int = 10
    goal_mode: str = "waypoint"
    goal_stride: int = 5
    goal_ramp_steps: int = 8
    teacher_checkpoint: str | None = None
    teacher_history_encoder_type: str = "tcn"
    teacher_mix: float = 0.3
    teacher_mix_iters: int = 800
    teacher_dagger_weight: float = 0.0
    bc_steps: int = 0
    bc_lr: float = 3e-4
    actor_init: str | None = None
    world_model_init: str | None = None
    critic_init: str | None = None
    wm_window: int = 8
    wm_batches: int = 10
    wm_batch: int = 2048
    wm_hidden: tuple[int, ...] = (512, 512, 512)
    wm_activation: str = "silu"
    wm_structured: bool = False
    wm_prediction_mode: str = "full"
    wm_core_loss_scale: float = 1.0
    wm_integrated_loss_scale: float = 1.0
    wm_aux_loss_scale: float = 1.0
    wm_lr_scale: float = 1.0
    pi_batch: int = 4096
    lr: float = 2e-4
    actor_lr_scale: float = 1.0
    policy_ema: float = 0.0
    actor_anchor_weight: float = 0.0
    policy_update_interval: int | None = 1
    policy_update_schedule: tuple[tuple[int, int], ...] = ((0, 1),)
    critic_warmup_iters: int = 0
    actor_ramp_iters: int = 0
    start_sampling: str = "uniform"
    start_priority_scale: float = 4.0
    start_failure_priority: float = 8.0
    wm_replay_sampling: str = "uniform"
    wm_uniform_fraction: float = 0.5
    wm_priority_fraction: float = 0.25
    wm_archive_fraction: float = 0.25
    wm_archive_error_quantile: float = 0.9
    wm_archive_high_energy: bool = False
    wm_energy_archive_ratio: float = 1.3
    wm_contact_archive_force: float = 120.0
    gamma: float = 0.99
    lam: float = 0.95
    policy_return_scale: float = 1.0
    action_noise: float = 0.1
    wheel_action_noise: float | None = None
    action_projection: str = "none"
    action_safety_margin: float = 0.1
    action_projection_softness: float = 0.05
    action_filter_alpha: float = 1.0
    wheel_action_filter_alpha: float | None = None
    imagination_action_noise: float = 0.0
    imagination_proprio_noise: bool = False
    real_ppo_enabled: bool = False
    real_ppo_only: bool = False
    real_ppo_rollout_steps: int = 24
    real_ppo_epochs: int = 4
    real_ppo_minibatches: int = 8
    real_ppo_clip: float = 0.2
    real_ppo_value_coef: float = 0.5
    real_ppo_target_kl: float = 0.02
    real_ppo_reset_optimizers: bool = False
    real_ppo_energy_scale: float = 1.0
    hold_legs: bool = False
    action_limit: float = 3.0
    ppo_reward_alignment: bool = False
    include_body_pose_tracking: bool = True
    wm_energy_torque_scale: float = 1.0
    wm_energy_power_scale: float = 1.0
    wm_energy_leg_acc_scale: float = 1.0
    wm_energy_wheel_acc_scale: float = 1.0
    wm_support_contact_weight: float = 0.0
    wm_support_contact_target: float = 2.0
    wm_support_contact_softness: float = 2.0
    wm_analytic_pd_energy: bool = False
    wm_leg_pd_stiffness: float = 250.0
    wm_leg_pd_damping: float = 6.0
    wm_attitude_weight: float = 0.0
    wm_attitude_angular_velocity_weight: float = 0.02
    critic_epochs: int = 5
    critic_minibatches: int = 4
    warmup_steps: int = 64
    wm_only_iters: int = 0
    log_every: int = 20
    save_interval: int = 500
    grad_clip: float = 1.0
    actor_grad_clip_value: float = 0.1
    seed: int = 0
    lr_schedule_iterations: int | None = None
    lr_schedule: str = "cosine"
    checkpoint_iterations: tuple[int, ...] = (5000, 10000, 20000)
    checkpoint_dir: str | None = None
    require_scratch: bool = False
    device: str = "cuda:0"
    log_dir: str = "logs/supermimic/as2w_piperx"
    resume: str | None = None


_EXTERNAL_INITIALIZATION_FIELDS = (
    "teacher_checkpoint",
    "actor_init",
    "world_model_init",
    "critic_init",
    "resume",
)


def scratch_contract_errors(config: TrainConfig) -> list[str]:
    """Return every condition that invalidates a no-external-actor run."""
    errors = [
        f"{field}={value!r}"
        for field in _EXTERNAL_INITIALIZATION_FIELDS
        if (value := getattr(config, field)) is not None
    ]
    if config.teacher_mix != 0.0:
        errors.append(f"teacher_mix={config.teacher_mix!r}")
    if config.teacher_mix_iters != 0:
        errors.append(f"teacher_mix_iters={config.teacher_mix_iters!r}")
    if config.teacher_dagger_weight != 0.0:
        errors.append(f"teacher_dagger_weight={config.teacher_dagger_weight!r}")
    if config.bc_steps != 0:
        errors.append(f"bc_steps={config.bc_steps!r}")
    if config.actor_anchor_weight != 0.0:
        errors.append(f"actor_anchor_weight={config.actor_anchor_weight!r}")
    return errors


def initialization_manifest(config: TrainConfig) -> dict[str, Any]:
    """Serializable provenance recorded in every scratch checkpoint."""
    external = {
        field: getattr(config, field) for field in _EXTERNAL_INITIALIZATION_FIELDS
    }
    errors = scratch_contract_errors(config) if config.require_scratch else []
    return {
        "require_scratch": bool(config.require_scratch),
        "scratch_verified": bool(config.require_scratch and not errors),
        "contract_errors": errors,
        "external_paths": external,
        "teacher_loaded": config.teacher_checkpoint is not None,
        "behavior_cloning": config.bc_steps > 0,
        "teacher_mix": config.teacher_mix,
        "teacher_dagger_weight": config.teacher_dagger_weight,
        "actor_anchor_weight": config.actor_anchor_weight,
        "models": {
            "actor": "random" if config.actor_init is None and config.resume is None else "loaded",
            "world_model": (
                "random"
                if config.world_model_init is None and config.resume is None
                else "loaded"
            ),
            "critic": (
                "random"
                if config.critic_init is None and config.resume is None
                else "loaded"
            ),
        },
        "seed": config.seed,
    }


def actor_update_fraction(
    iteration: int,
    critic_warmup_iters: int,
    actor_ramp_iters: int,
) -> float:
    """Return the actor LR/update fraction for the current iteration."""
    warmup = max(int(critic_warmup_iters), 0)
    if iteration < warmup:
        return 0.0
    ramp = max(int(actor_ramp_iters), 0)
    if ramp == 0:
        return 1.0
    return min(max((iteration - warmup) / ramp, 0.0), 1.0)


_WM_ERROR_GROUP_NAMES = (
    "base_lin_vel_rmse",
    "base_ang_vel_rmse",
    "gravity_rmse",
    "joint_pos_rmse",
    "joint_vel_rmse",
    "body_height_rmse",
    "leg_torque_rmse",
    "wheel_contact_force_rmse",
    "contact_count_error",
)

_WM_LOSS_NAMES = (
    "wm_core_delta_loss",
    "wm_integrated_consistency_loss",
    "wm_aux_loss",
    "wm_total_loss",
)

_LIMIT_DIAGNOSTIC_NAMES = (
    "imag_leg_q_lower_overrun_mean",
    "imag_leg_q_upper_overrun_mean",
    "imag_leg_q_overrun_fraction",
    "imag_joint_pos_limits",
    "real_joint_pos_limits",
    "imag_minus_real_joint_pos_limits",
    "real_leg_q_overrun_mean",
    "real_leg_q_overrun_fraction",
)


def _masked_group_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    scales: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    normalized_error = (prediction - target) / scales
    per_element = normalized_error.square().mean(dim=-1)
    return (per_element * mask).sum() / mask.sum().clamp_min(1.0)


def world_model_loss_components(
    core_prediction: torch.Tensor,
    core_target: torch.Tensor,
    integrated_prediction: torch.Tensor,
    integrated_target: torch.Tensor,
    auxiliary_prediction: torch.Tensor,
    auxiliary_target: torch.Tensor,
    core_scales: torch.Tensor,
    integrated_scales: torch.Tensor,
    auxiliary_scales: torch.Tensor,
    mask: torch.Tensor,
    core_loss_scale: float = 1.0,
    integrated_loss_scale: float = 1.0,
    auxiliary_loss_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Split velocity-level WM supervision into core, integrated, and aux terms."""
    core_loss = _masked_group_mse(
        core_prediction, core_target, core_scales, mask
    )
    integrated_loss = _masked_group_mse(
        integrated_prediction, integrated_target, integrated_scales, mask
    )
    auxiliary_loss = _masked_group_mse(
        auxiliary_prediction, auxiliary_target, auxiliary_scales, mask
    )
    dimensions = (
        core_prediction.shape[-1]
        + integrated_prediction.shape[-1]
        + auxiliary_prediction.shape[-1]
    )
    total_loss = (
        core_loss_scale * core_loss * core_prediction.shape[-1]
        + integrated_loss_scale
        * integrated_loss
        * integrated_prediction.shape[-1]
        + auxiliary_loss_scale
        * auxiliary_loss
        * auxiliary_prediction.shape[-1]
    ) / dimensions
    return {
        "wm_core_delta_loss": core_loss,
        "wm_integrated_consistency_loss": integrated_loss,
        "wm_aux_loss": auxiliary_loss,
        "wm_total_loss": total_loss,
    }


def world_model_group_errors(
    prediction: torch.Tensor,
    target: torch.Tensor,
    layout: StateLayout,
    leg_ids: list[int] | None = None,
) -> dict[str, float]:
    """Compute raw grouped errors for one WM rollout timestep."""
    raw = prediction - target

    def rmse(values: torch.Tensor) -> float:
        return float(torch.sqrt(values.square().mean()))

    joint_pos_slice = layout.joint_pos
    if leg_ids is not None:
        joint_index = torch.as_tensor(
            leg_ids, device=raw.device, dtype=torch.long
        )
        leg_errors = raw[..., layout.joint_pos].index_select(-1, joint_index)
        joint_pos_slice = None
    result = {
        "base_lin_vel_rmse": rmse(raw[..., layout.lin_vel]),
        "base_ang_vel_rmse": rmse(raw[..., layout.ang_vel]),
        "gravity_rmse": rmse(raw[..., layout.gravity]),
        "joint_pos_rmse": (
            rmse(raw[..., joint_pos_slice])
            if joint_pos_slice is not None
            else rmse(leg_errors)
        ),
        "joint_vel_rmse": rmse(raw[..., layout.joint_vel]),
        "body_height_rmse": rmse(raw[..., layout.body_height]),
        "leg_torque_rmse": float("nan"),
        "wheel_contact_force_rmse": float("nan"),
        "contact_count_error": float("nan"),
    }
    if layout.reward_aux_dim > 0:
        result["leg_torque_rmse"] = rmse(raw[..., layout.leg_torque])
        result["wheel_contact_force_rmse"] = rmse(
            raw[..., layout.wheel_contact_force]
        )
        result["contact_count_error"] = float(
            raw[..., layout.reward_aux][..., 16:18].abs().mean()
        )
    return result


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


class SupermimicTrainer:
    def __init__(
        self,
        adapter: Any,
        state_layout: StateLayout,
        context_layout: ContextLayout,
        config: TrainConfig,
        reward_weights: RewardWeights | None = None,
    ):
        self.adapter = adapter
        self.state_layout = state_layout
        self.context_layout = context_layout
        self.cfg = config
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        if config.real_ppo_only and not config.real_ppo_enabled:
            raise ValueError("real_ppo_only requires real_ppo_enabled")
        self.initialization = initialization_manifest(config)
        if config.require_scratch and self.initialization["contract_errors"]:
            raise ValueError(
                "scratch protocol violation: "
                + ", ".join(self.initialization["contract_errors"])
            )
        self.reward_weights = reward_weights or RewardWeights()
        self.device = torch.device(config.device)
        self.step_dt = float(adapter.step_dt)
        self.wheel_ids = list(adapter.wheel_joint_ids)
        self.leg_joint_ids = list(adapter.leg_joint_ids)
        self.wheel_action_ids = list(adapter.wheel_action_ids)
        self.leg_action_ids = list(adapter.leg_action_ids)
        self.joint_limits = adapter.joint_limits.to(self.device)
        self.action_filter_alpha = action_filter_alpha_vector(
            state_layout.num_actions,
            config.action_filter_alpha,
            config.wheel_action_filter_alpha,
            self.wheel_action_ids,
            self.device,
        )
        self.real_ppo_rollout: RealPPORollout | None = None
        if config.real_ppo_enabled:
            if config.action_noise <= 0.0:
                raise ValueError("real PPO requires action_noise > 0")
            self.real_ppo_rollout = RealPPORollout(
                config.real_ppo_rollout_steps,
                adapter.num_envs,
                self.device,
                state_layout.policy_obs_dim,
                config.history_length * state_layout.history_step_dim,
                config.goal_length * goal_dim_for_mode(config.goal_mode),
                state_layout.state_dim,
                context_layout.context_dim,
                state_layout.num_actions,
            )
        action_scale, action_offset = adapter.action_scale_offset()
        leg_action_scale = action_scale.index_select(
            0,
            torch.as_tensor(self.leg_action_ids, device=action_scale.device),
        )
        self.leg_action_scale = leg_action_scale.to(self.device)
        action_lower = action_upper = None
        if config.action_projection != "none":
            action_lower, action_upper = joint_limit_action_bounds(
                self.joint_limits,
                list(adapter.leg_joint_ids),
                self.leg_action_ids,
                state_layout.num_actions,
                action_scale,
                config.action_limit,
                config.action_safety_margin,
            )

        action_mask = None
        if config.hold_legs:
            action_mask = torch.zeros(state_layout.num_actions, device=self.device)
            action_mask[self.wheel_action_ids] = 1.0
        self.actor = HistoryActor(
            obs_dim=state_layout.policy_obs_dim,
            action_dim=state_layout.num_actions,
            history_length=config.history_length,
            history_step_dim=state_layout.history_step_dim,
            action_limit=config.action_limit,
            action_mask=action_mask,
            goal_length=config.goal_length,
            goal_dim=goal_dim_for_mode(config.goal_mode),
            action_lower=action_lower,
            action_upper=action_upper,
            action_projection=config.action_projection,
            action_projection_softness=config.action_projection_softness,
        ).to(self.device)
        self.actor_ema: HistoryActor | None = None
        self.actor_anchor: HistoryActor | None = None
        wheel_pos_mask = torch.ones(state_layout.num_joints, device=self.device)
        wheel_pos_mask[self.wheel_ids] = 0.0
        self.world_model = WorldModel(
            state_layout.state_dim,
            state_layout.num_actions,
            context_layout.context_dim,
            hidden=config.wm_hidden,
            action_scale=action_scale,
            action_offset=action_offset,
            structured=config.wm_structured,
            step_dt=self.step_dt,
            joint_pos_mask=wheel_pos_mask,
            activation=config.wm_activation,
            reward_aux_dim=state_layout.reward_aux_dim,
            prediction_mode=config.wm_prediction_mode,
            leg_joint_ids=list(adapter.leg_joint_ids),
            wheel_joint_ids=self.wheel_ids,
        ).to(self.device)
        self.critic = Critic(state_layout.state_dim + context_layout.context_dim + state_layout.num_actions).to(
            self.device
        )

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=config.lr, betas=(0.9, 0.95))
        self.opt_wm = torch.optim.Adam(self.world_model.parameters(), lr=config.lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=config.lr)
        self.buffer = ReplayBuffer(
            config.buffer_steps,
            adapter.num_envs,
            self.device,
            state_layout.state_dim,
            state_layout.num_actions,
            context_layout.context_dim,
        )
        self.teacher = None
        if config.teacher_checkpoint:
            teacher_policy_dim = state_layout.policy_obs_dim
            if state_layout.observation_mode == "compact_motion":
                teacher_policy_dim += 3
            self.teacher = PPOHistoryTeacher(
                config.teacher_checkpoint,
                self.device,
                policy_dim=teacher_policy_dim,
                history_dim=config.history_length * state_layout.history_step_dim,
                privileged_dim=context_layout.sim_dim,
                critic_dim=teacher_policy_dim + 3 + context_layout.sim_dim,
                action_dim=state_layout.num_actions,
                history_length=config.history_length,
                history_encoder_type=config.teacher_history_encoder_type,
            )
        self.state_scales = state_layout.state_scales(self.device)
        self.obs: Any = None
        self.iteration = 0
        self.policy_updates = 0
        self.sim_steps = 0
        self.step_accumulator = 0.0
        self.lr_schedule_iterations = int(config.lr_schedule_iterations or config.iterations)
        self._last_reward_components: dict[str, float] = {}
        self._last_actor_grad_norm = float("nan")
        self._last_action_grad_norms: dict[str, float] = {}
        self._last_real_ppo_metrics: dict[str, float] = {}
        self._sim_reward_sum = torch.zeros((), device=self.device)
        self._sim_reward_count = 0
        self._actor_reward_sum = torch.zeros((), device=self.device)
        self._teacher_reward_sum = torch.zeros((), device=self.device)
        self._actor_reward_count = 0
        self._teacher_reward_count = 0
        self._teacher_frac_sum = 0.0
        self._actor_action_abs_sum = torch.zeros((), device=self.device)
        self._teacher_action_abs_sum = torch.zeros((), device=self.device)
        self._actor_action_count = 0
        self._teacher_action_count = 0
        self._train_vx_error_sum = torch.zeros((), device=self.device)
        self._train_vy_error_sum = torch.zeros((), device=self.device)
        self._train_wz_error_sum = torch.zeros((), device=self.device)
        self._train_vx_sum = torch.zeros((), device=self.device)
        self._train_wz_sum = torch.zeros((), device=self.device)
        self._train_done_sum = torch.zeros((), device=self.device)
        self._train_metric_count = 0
        self._real_joint_pos_limits_sum = torch.zeros((), device=self.device)
        self._real_overrun_sum = torch.zeros((), device=self.device)
        self._real_overrun_fraction_sum = torch.zeros((), device=self.device)
        self._priority_reward_ema: torch.Tensor | None = None
        self._real_leg_power_ema: torch.Tensor | None = None
        self._last_imag_limit_diagnostics = {
            "imag_leg_q_lower_overrun_mean": float("nan"),
            "imag_leg_q_upper_overrun_mean": float("nan"),
            "imag_leg_q_overrun_fraction": float("nan"),
            "imag_joint_pos_limits": float("nan"),
            "real_joint_pos_limits": float("nan"),
            "imag_minus_real_joint_pos_limits": float("nan"),
            "real_leg_q_overrun_mean": float("nan"),
            "real_leg_q_overrun_fraction": float("nan"),
        }
        self.log_path = os.path.join(config.log_dir, "train_log.csv")
        self.reward_log_path = os.path.join(config.log_dir, "reward_components.csv")
        self.real_ppo_log_path = os.path.join(
            config.log_dir, "real_ppo_log.csv"
        )
        os.makedirs(config.log_dir, exist_ok=True)
        with open(os.path.join(config.log_dir, "initialization.json"), "w") as f:
            json.dump(self.initialization, f, indent=2)

    def learn(self) -> None:
        torch.manual_seed(self.cfg.seed)
        self.obs = self.adapter.reset()
        if self.cfg.resume:
            self.load(self.cfg.resume)
        else:
            if self.cfg.actor_init:
                self.load_actor(self.cfg.actor_init)
            if self.cfg.world_model_init:
                self.load_world_model(self.cfg.world_model_init)
            if self.cfg.critic_init:
                self.load_critic(self.cfg.critic_init)
            if self.cfg.bc_steps > 0:
                self.behavior_clone(self.cfg.bc_steps)
                self.obs = self.adapter.reset()

        if self.cfg.real_ppo_enabled and self.cfg.real_ppo_reset_optimizers:
            self.opt_actor = torch.optim.Adam(
                self.actor.parameters(), lr=self.cfg.lr, betas=(0.9, 0.95)
            )
            self.opt_critic = torch.optim.Adam(
                self.critic.parameters(), lr=self.cfg.lr
            )
            print(
                "[supermimic] reset actor/critic optimizers for real PPO",
                flush=True,
            )

        if self.cfg.warmup_steps > 0:
            self.collect(self.cfg.warmup_steps)

        self._init_actor_ema()
        self._init_actor_anchor()
        self._init_log()
        start = time.time()
        last_log = time.time()
        last_policy_metrics = (float("nan"),) * 4
        for it in range(self.iteration, self.cfg.iterations):
            lr = self._lr_at(it)
            actor_fraction = actor_update_fraction(
                it,
                self.cfg.critic_warmup_iters,
                self.cfg.actor_ramp_iters,
            )
            _set_lr(
                self.opt_actor,
                lr * self.cfg.actor_lr_scale * actor_fraction,
            )
            _set_lr(self.opt_wm, lr * self.cfg.wm_lr_scale)
            _set_lr(self.opt_critic, lr)

            self.step_accumulator += 1.0 / max(self.cfg.utd, 1e-6)
            steps = int(self.step_accumulator)
            self.step_accumulator -= steps
            self.collect(steps)

            if self.cfg.real_ppo_only:
                wm_losses = {
                    name: float("nan") for name in _WM_LOSS_NAMES
                }
                wm_err = float("nan")
                wm_groups = {
                    name: float("nan") for name in _WM_ERROR_GROUP_NAMES
                }
            else:
                wm_losses, wm_err, wm_groups = self.update_world_model()
            pi_loss, value_loss, imag_reward, survival = last_policy_metrics
            policy_interval = self._policy_interval_at(it)
            policy_due = (
                not self.cfg.real_ppo_only
                and it >= self.cfg.wm_only_iters
                and it % policy_interval == 0
            )
            if policy_due:
                last_policy_metrics = self.update_policy(
                    update_actor=actor_fraction > 0.0
                )
                pi_loss, value_loss, imag_reward, survival = last_policy_metrics

            if (
                self.cfg.real_ppo_enabled
                and self.real_ppo_rollout is not None
                and self.real_ppo_rollout.full
            ):
                self._last_real_ppo_metrics = self.update_real_ppo(
                    self.real_ppo_rollout
                )
                self.real_ppo_rollout.reset()

            if (it + 1) % self.cfg.log_every == 0:
                now = time.time()
                fps = self.cfg.log_every / max(now - last_log, 1e-6)
                last_log = now
                self._log_row(
                    it + 1,
                    time.time() - start,
                    wm_losses,
                    wm_err,
                    wm_groups,
                    pi_loss,
                    value_loss,
                    imag_reward,
                    survival,
                    lr,
                    fps,
                )
            self.iteration = it + 1
            if (it + 1) % self.cfg.save_interval == 0 or it + 1 == self.cfg.iterations:
                self.save(os.path.join(self.cfg.log_dir, "last.pt"))
            if it + 1 in self.cfg.checkpoint_iterations:
                self.save(
                    os.path.join(
                        self.cfg.checkpoint_dir or self.cfg.log_dir,
                        f"checkpoint_{it + 1:08d}.pt",
                    )
                )

        self.save(os.path.join(self.cfg.log_dir, "last.pt"))
        try:
            self.export_actor(os.path.join(self.cfg.log_dir, "actor_jit.pt"))
        except Exception as exc:  # noqa: BLE001
            print(f"[supermimic] actor export skipped: {exc}")

    def collect(self, steps: int) -> None:
        if steps <= 0:
            return
        if self.obs is None:
            self.obs = self.adapter.reset()
        for _ in range(steps):
            state = self.adapter.state()
            ep_step = self.adapter.episode_step
            context = self.adapter.context(self.obs)
            policy_obs = self.adapter.policy_obs(self.obs)
            history = self.adapter.history(self.obs)
            goal = self._goal_trajectory(state, context)
            prev_action = self.adapter.prev_action.clone()
            with torch.no_grad():
                actor_action = self.actor(policy_obs, history, goal.flatten(1))
                clean_action = actor_action
                teacher_action = None
                use_teacher = torch.zeros(
                    self.adapter.num_envs, dtype=torch.bool, device=self.device
                )
                if self.teacher is not None and (
                    self.iteration < self.cfg.teacher_mix_iters
                    or self.cfg.teacher_dagger_weight > 0.0
                ):
                    teacher_action = self.teacher.act(
                        self._teacher_policy_obs(policy_obs, context),
                        self.adapter.teacher_history(self.obs),
                    )
                    teacher_action = teacher_action.clamp(
                        -self.cfg.action_limit, self.cfg.action_limit
                    )
                    if self.iteration < self.cfg.teacher_mix_iters:
                        use_teacher = (
                            torch.rand(self.adapter.num_envs, device=self.device)
                            < self.cfg.teacher_mix
                        )
                        clean_action = torch.where(
                            use_teacher[:, None], teacher_action, actor_action
                        )
                        clean_action = clean_action.clamp(
                            -self.cfg.action_limit, self.cfg.action_limit
                        )
                clean_action = causal_action_filter(
                    clean_action,
                    prev_action,
                    self.action_filter_alpha,
                ).clamp(-self.cfg.action_limit, self.cfg.action_limit)
                if self.cfg.hold_legs:
                    clean_action[:, self.leg_action_ids] = 0.0
                noise_std = torch.full_like(clean_action, self.cfg.action_noise)
                if self.cfg.wheel_action_noise is not None:
                    noise_std[:, self.wheel_action_ids] = self.cfg.wheel_action_noise
                if self.cfg.hold_legs:
                    noise_std[:, self.leg_action_ids] = 0.0
                policy_action = clean_action + noise_std * torch.randn_like(
                    clean_action
                )
                exec_action = policy_action.clamp(
                    -self.cfg.action_limit, self.cfg.action_limit
                )
                old_log_prob = gaussian_log_prob(
                    policy_action, clean_action, noise_std
                )
            next_obs, reward, done, _ = self.adapter.step(
                exec_action, clean_action=clean_action
            )
            next_state = self.adapter.state()
            if (
                self.real_ppo_rollout is not None
                and not self.real_ppo_rollout.full
            ):
                next_context = self.adapter.context(next_obs)
                next_prev_action = self.adapter.prev_action.clone()
                self.real_ppo_rollout.add(
                    policy_obs=policy_obs,
                    history=history,
                    goal=goal.flatten(1),
                    state=state,
                    next_state=next_state,
                    context=context,
                    next_context=next_context,
                    prev_action=prev_action,
                    next_prev_action=next_prev_action,
                    action=policy_action,
                    exec_action=exec_action,
                    log_prob=old_log_prob,
                    reward=reward,
                    done=done,
                )
            real_overruns = joint_limit_overruns(
                next_state,
                self.state_layout,
                self.adapter.leg_joint_ids,
                self.joint_limits,
            )
            self._real_overrun_sum += (
                real_overruns["overrun"].sum(dim=-1).mean().detach()
            )
            self._real_overrun_fraction_sum += (
                real_overruns["overrun_fraction"].mean().detach()
            )
            self._real_joint_pos_limits_sum += (
                self.reward_weights.joint_pos_limits
                * real_overruns["overrun"].sum(dim=-1)
                * self.step_dt
            ).mean().detach()
            command = context[..., self.context_layout.command]
            next_split = self.state_layout.split(next_state)
            measured_vx = next_split["lin_vel"][..., 0]
            measured_wz = next_split["ang_vel"][..., 2]
            self._train_vx_error_sum += (measured_vx - command[..., 0]).abs().sum()
            self._train_vy_error_sum += (
                next_split["lin_vel"][..., 1] - command[..., 1]
            ).abs().sum()
            self._train_wz_error_sum += (measured_wz - command[..., 2]).abs().sum()
            self._train_vx_sum += measured_vx.sum()
            self._train_wz_sum += measured_wz.sum()
            self._train_done_sum += done.float().sum()
            self._train_metric_count += self.adapter.num_envs
            self._sim_reward_sum += reward.mean().detach()
            self._sim_reward_count += 1
            actor_mask = ~use_teacher
            self._actor_reward_sum += reward[actor_mask].sum()
            self._actor_reward_count += int(actor_mask.sum())
            self._teacher_reward_sum += reward[use_teacher].sum()
            self._teacher_reward_count += int(use_teacher.sum())
            self._teacher_frac_sum += float(use_teacher.float().mean())
            self._actor_action_abs_sum += actor_action.abs().sum()
            self._actor_action_count += actor_action.numel()
            if teacher_action is not None:
                self._teacher_action_abs_sum += teacher_action.abs().sum()
                self._teacher_action_count += teacher_action.numel()
            if self._priority_reward_ema is None:
                self._priority_reward_ema = reward.mean().detach()
            real_leg_power_abs = torch.zeros_like(reward)
            real_contact_force_max = torch.zeros_like(reward)
            if self.state_layout.reward_aux_dim > 0:
                leg_index = torch.as_tensor(
                    self.leg_joint_ids,
                    device=self.device,
                    dtype=torch.long,
                )
                real_leg_torque = next_split["reward_aux"][..., :12]
                real_leg_vel = next_split["joint_vel"].index_select(
                    -1, leg_index
                )
                real_leg_power_abs = (
                    real_leg_torque * real_leg_vel
                ).abs().sum(dim=-1)
                real_contact_force_max = next_split["reward_aux"][
                    ..., 12:16
                ].max(dim=-1).values
                if self._real_leg_power_ema is None:
                    self._real_leg_power_ema = real_leg_power_abs.mean().detach()
            low_reward = (self._priority_reward_ema - reward).clamp_min(0.0) / (
                self._priority_reward_ema.abs().clamp_min(1e-3)
            )
            priority = (
                1.0
                + self.cfg.start_priority_scale * low_reward
                + self.cfg.start_failure_priority * done.float()
            )
            archive = None
            if self.cfg.wm_replay_sampling == "mixed":
                archive = (reward < self._priority_reward_ema) | done
                if (
                    self.cfg.wm_archive_high_energy
                    and self._real_leg_power_ema is not None
                ):
                    archive = (
                        archive
                        | (
                            real_leg_power_abs
                            > self.cfg.wm_energy_archive_ratio
                            * self._real_leg_power_ema
                        )
                        | (
                            real_contact_force_max
                            > self.cfg.wm_contact_archive_force
                        )
                    )
            self._priority_reward_ema.mul_(0.99).add_(reward.mean().detach(), alpha=0.01)
            if self._real_leg_power_ema is not None:
                self._real_leg_power_ema.mul_(0.99).add_(
                    real_leg_power_abs.mean().detach(),
                    alpha=0.01,
                )
            self.buffer.add(
                state,
                next_state,
                exec_action,
                prev_action,
                context,
                reward,
                done,
                ep_step,
                priority=priority,
                teacher_action=teacher_action,
                archive=archive,
            )

            if not self.cfg.real_ppo_enabled:
                self.actor.update_normalizers(policy_obs, history, goal)
            # A done transition stores the post-reset next_state. It is valid as
            # a state sample but must not enter the residual-dynamics target
            # normalizer as an artificial teleport.
            if not self.cfg.real_ppo_only:
                self.world_model.update_normalizers(
                    state,
                    exec_action,
                    context,
                    prev_action,
                    next_state,
                    mask=~done,
                )
            self.critic.norm.update(self._critic_input(state, context, prev_action))
            self.sim_steps += self.adapter.num_envs
            self.obs = next_obs

    def behavior_clone(self, steps: int) -> dict[str, float]:
        """Warm-start the actor from teacher actions on teacher-induced rollouts."""
        if self.teacher is None:
            raise RuntimeError("bc_steps > 0 requires teacher_checkpoint")
        steps = max(int(steps), 1)
        optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.bc_lr)
        self.actor.train()
        losses: list[float] = []
        abs_errors: list[float] = []
        started = time.time()
        for step in range(steps):
            context = self.adapter.context(self.obs)
            policy_obs = self.adapter.policy_obs(self.obs)
            history = self.adapter.history(self.obs)
            state = self.adapter.state()
            goal = self._goal_trajectory(state, context)
            with torch.no_grad():
                target = self.teacher.act(
                    self._teacher_policy_obs(policy_obs, context),
                    self.adapter.teacher_history(self.obs),
                )
                target = target.clamp(-self.cfg.action_limit, self.cfg.action_limit)

            self.actor.update_normalizers(policy_obs, history, goal)
            prediction = self.actor(policy_obs, history, goal.flatten(1))
            loss = F.mse_loss(prediction, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), self.cfg.grad_clip
            )
            optimizer.step()

            losses.append(float(loss.detach()))
            abs_errors.append(float((prediction.detach() - target).abs().mean()))
            next_obs, _, _, _ = self.adapter.step(target, clean_action=target)
            self.obs = next_obs
            if (step + 1) % 8 == 0 or step + 1 == steps:
                print(
                    f"[supermimic][bc] {step + 1}/{steps} "
                    f"loss {loss.item():.6f} mae {abs_errors[-1]:.6f} "
                    f"grad {float(grad_norm):.4f}",
                    flush=True,
                )

        metrics = {
            "steps": float(steps),
            "samples": float(steps * self.adapter.num_envs),
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "loss_mean_last_8": float(torch.tensor(losses[-8:]).mean()),
            "mae_last": abs_errors[-1],
            "wall_s": time.time() - started,
        }
        with open(os.path.join(self.cfg.log_dir, "bc_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "actor_layout": {
                    "policy_obs_dim": self.state_layout.policy_obs_dim,
                    "history_length": self.cfg.history_length,
                    "history_step_dim": self.state_layout.history_step_dim,
                    "goal_length": self.cfg.goal_length,
                    "goal_mode": self.cfg.goal_mode,
                    "goal_stride": self.cfg.goal_stride,
                    "goal_dim": self.actor.goal_dim,
                    "action_dim": self.state_layout.num_actions,
                    "action_projection": self.cfg.action_projection,
                    "action_safety_margin": self.cfg.action_safety_margin,
                    "action_projection_softness": (
                        self.cfg.action_projection_softness
                    ),
                    "action_filter_alpha": self.cfg.action_filter_alpha,
                    "wheel_action_filter_alpha": (
                        self.cfg.wheel_action_filter_alpha
                    ),
                },
            },
            os.path.join(self.cfg.log_dir, "bc_actor.pt"),
        )
        return metrics

    def load_actor(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        state = checkpoint.get("actor", checkpoint)
        self.actor.load_state_dict(state)
        self.actor.eval()
        print(f"[supermimic] actor initialized from {path}", flush=True)

    def load_world_model(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.world_model.load_state_dict(checkpoint["world_model"])
        print(f"[supermimic] world model initialized from {path}", flush=True)

    def load_critic(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.critic.load_state_dict(checkpoint["critic"])
        print(f"[supermimic] critic initialized from {path}", flush=True)

    def update_world_model(
        self,
    ) -> tuple[dict[str, float], float, dict[str, float]]:
        if self.buffer.size < 2:
            return (
                {name: float("nan") for name in _WM_LOSS_NAMES},
                float("nan"),
                {name: float("nan") for name in _WM_ERROR_GROUP_NAMES},
            )
        self.world_model.train()
        losses, last_errors = [], []
        loss_components: dict[str, list[torch.Tensor]] = {
            name: [] for name in _WM_LOSS_NAMES
        }
        grouped_errors: dict[str, list[float]] = {
            name: [] for name in _WM_ERROR_GROUP_NAMES
        }
        for _ in range(self.cfg.wm_batches):
            batch = self.buffer.sample_windows(
                self.cfg.wm_batch,
                self.cfg.wm_window,
                sampling=self.cfg.wm_replay_sampling,
                uniform_fraction=self.cfg.wm_uniform_fraction,
                priority_fraction=self.cfg.wm_priority_fraction,
                archive_fraction=self.cfg.wm_archive_fraction,
            )
            state = batch["state"][:, 0]
            preds = []
            core_preds = []
            core_targets = []
            for t in range(batch["action"].shape[1]):
                current_state = state
                state, prediction = self.world_model(
                    state,
                    batch["action"][:, t],
                    batch["context"][:, t],
                    batch["prev_action"][:, t],
                    return_prediction=True,
                )
                preds.append(state)
                if self.cfg.wm_prediction_mode == "velocity22":
                    core_preds.append(
                        prediction[..., : self.world_model.core_prediction_dim]
                    )
                    core_targets.append(
                        self.world_model.target_core_delta(
                            current_state, batch["next_state"][:, t]
                        )
                    )
            pred = torch.stack(preds, dim=1)
            mask = batch["mask"]
            if self.cfg.wm_prediction_mode == "velocity22":
                leg_index = torch.as_tensor(
                    self.adapter.leg_joint_ids,
                    device=self.device,
                    dtype=torch.long,
                )
                wheel_index = torch.as_tensor(
                    self.wheel_ids,
                    device=self.device,
                    dtype=torch.long,
                )
                integrated_prediction = torch.cat(
                    [
                        pred[..., self.state_layout.joint_pos].index_select(
                            -1, leg_index
                        ),
                        pred[..., self.state_layout.gravity],
                        pred[..., self.state_layout.body_height],
                    ],
                    dim=-1,
                )
                integrated_target = torch.cat(
                    [
                        batch["next_state"][
                            ..., self.state_layout.joint_pos
                        ].index_select(-1, leg_index),
                        batch["next_state"][..., self.state_layout.gravity],
                        batch["next_state"][..., self.state_layout.body_height],
                    ],
                    dim=-1,
                )
                auxiliary_prediction = pred[..., self.state_layout.reward_aux]
                auxiliary_target = batch["next_state"][
                    ..., self.state_layout.reward_aux
                ]
                core_scales = torch.cat(
                    [
                        self.state_scales[self.state_layout.lin_vel],
                        self.state_scales[self.state_layout.ang_vel],
                        self.state_scales[self.state_layout.joint_vel].index_select(
                            0, leg_index
                        ),
                        self.state_scales[self.state_layout.joint_vel].index_select(
                            0, wheel_index
                        ),
                    ]
                )
                integrated_scales = torch.cat(
                    [
                        self.state_scales[self.state_layout.joint_pos].index_select(
                            0, leg_index
                        ),
                        self.state_scales[self.state_layout.gravity],
                        self.state_scales[self.state_layout.body_height],
                    ]
                )
                auxiliary_scales = self.state_scales[
                    self.state_layout.reward_aux
                ]
                terms = world_model_loss_components(
                    torch.stack(core_preds, dim=1),
                    torch.stack(core_targets, dim=1),
                    integrated_prediction,
                    integrated_target,
                    auxiliary_prediction,
                    auxiliary_target,
                    core_scales,
                    integrated_scales,
                    auxiliary_scales,
                    mask,
                    self.cfg.wm_core_loss_scale,
                    self.cfg.wm_integrated_loss_scale,
                    self.cfg.wm_aux_loss_scale,
                )
                loss = terms["wm_total_loss"]
                scored_error = torch.cat(
                    [
                        (torch.stack(core_preds, dim=1) - torch.stack(core_targets, dim=1))
                        / core_scales,
                        (integrated_prediction - integrated_target)
                        / integrated_scales,
                        (auxiliary_prediction - auxiliary_target)
                        / auxiliary_scales,
                    ],
                    dim=-1,
                )
            else:
                error = (pred - batch["next_state"]) / self.state_scales
                loss = (error.square().sum(dim=-1) * mask).sum() / mask.sum().clamp_min(1.0)
                scored_error = error
                terms = {
                    "wm_core_delta_loss": loss,
                    "wm_integrated_consistency_loss": loss.new_tensor(float("nan")),
                    "wm_aux_loss": loss.new_tensor(float("nan")),
                    "wm_total_loss": loss,
                }
            self.opt_wm.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), self.cfg.grad_clip)
            self.opt_wm.step()
            losses.append(loss.detach())
            last_errors.append(
                torch.sqrt(scored_error[:, -1].detach().square().mean())
            )
            for name, value in terms.items():
                loss_components[name].append(value.detach())
            groups = world_model_group_errors(
                pred[:, -1].detach(),
                batch["next_state"][:, -1],
                self.state_layout,
                leg_ids=list(self.adapter.leg_joint_ids),
            )
            for name, value in groups.items():
                grouped_errors[name].append(value)
            if self.cfg.wm_replay_sampling == "mixed":
                transition_error = torch.sqrt(
                    scored_error.detach().square().mean(dim=-1)
                )
                self.buffer.mark_wm_errors(
                    batch["window_age"],
                    batch["env"],
                    transition_error,
                    quantile=self.cfg.wm_archive_error_quantile,
                )
        return (
            {
                name: float(torch.stack(values).mean())
                for name, values in loss_components.items()
            },
            float(torch.stack(last_errors).mean()),
            {
                name: float(torch.tensor(values).mean())
                for name, values in grouped_errors.items()
            },
        )

    def update_policy(
        self, *, update_actor: bool = True
    ) -> tuple[float, float, float, float]:
        batch = self._policy_batch()
        if batch is None:
            return float("nan"), float("nan"), float("nan"), float("nan")

        state = batch["state"]
        context = batch["context"]
        prev_action = batch["prev_action"]
        history = history_window_from_states(
            batch["hist_state"],
            batch["hist_prev_action"],
            self.state_layout,
            self.wheel_ids,
            self.adapter.leg_joint_ids,
            batch["hist_context"],
            self.context_layout,
        )
        policy_obs = policy_obs_from_state(
            state,
            context,
            prev_action,
            self.state_layout,
            self.context_layout,
            wheel_ids=self.wheel_ids,
            leg_ids=self.adapter.leg_joint_ids,
        )
        goal = self._goal_trajectory(state, context)
        if self.cfg.imagination_proprio_noise:
            if self.state_layout.observation_mode != "compact_motion":
                raise ValueError(
                    "imagination_proprio_noise requires compact_motion observations"
                )
            policy_obs = add_compact_current_proprio_noise(
                policy_obs, self.state_layout.num_actions
            )
            history = add_compact_history_proprio_noise(
                history, self.state_layout.num_actions
            )

        self.world_model.requires_grad_(False)
        self.critic.requires_grad_(False)
        self.world_model.eval()
        self.critic.eval()
        self.actor.train(update_actor)

        returns = torch.zeros(state.shape[0], device=self.device)
        survival = torch.ones(state.shape[0], device=self.device)
        states, rewards, terms, prev_actions = [], [], [], []
        actions = []
        anchor_loss = torch.zeros((), device=self.device)
        anchor_steps = 0
        reward_components: dict[str, list[torch.Tensor]] = {}
        imag_lower_overruns: list[torch.Tensor] = []
        imag_upper_overruns: list[torch.Tensor] = []
        imag_overrun_fractions: list[torch.Tensor] = []
        grad_context = torch.enable_grad() if update_actor else torch.no_grad()
        with grad_context:
            for t in range(self.cfg.horizon):
                action = self.actor(policy_obs, history.flatten(1), goal.flatten(1)).clamp(
                    -self.cfg.action_limit, self.cfg.action_limit
                )
                action = causal_action_filter(
                    action,
                    prev_action,
                    self.action_filter_alpha,
                ).clamp(-self.cfg.action_limit, self.cfg.action_limit)
                if self.cfg.imagination_action_noise > 0.0:
                    action = (
                        action
                        + self.cfg.imagination_action_noise
                        * torch.randn_like(action)
                    ).clamp(-self.cfg.action_limit, self.cfg.action_limit)
                if self.actor_anchor is not None:
                    with torch.no_grad():
                        anchor_action = self.actor_anchor(
                            policy_obs,
                            history.flatten(1),
                            goal.flatten(1),
                        ).clamp(-self.cfg.action_limit, self.cfg.action_limit)
                    anchor_loss = anchor_loss + F.mse_loss(action, anchor_action)
                    anchor_steps += 1
                if update_actor:
                    action.retain_grad()
                actions.append(action)
                raw_next_state = self.world_model(
                    state, action, context, prev_action
                )
                leg_torque_override = None
                if self.cfg.wm_analytic_pd_energy:
                    leg_torque_override = analytic_leg_pd_torque(
                        action,
                        raw_next_state,
                        self.state_layout,
                        self.leg_action_ids,
                        self.leg_joint_ids,
                        self.leg_action_scale,
                        stiffness=self.cfg.wm_leg_pd_stiffness,
                        damping=self.cfg.wm_leg_pd_damping,
                    )
                raw_overruns = joint_limit_overruns(
                    raw_next_state,
                    self.state_layout,
                    self.adapter.leg_joint_ids,
                    self.joint_limits,
                )
                components = velocity_reward_components(
                    state,
                    raw_next_state,
                    action,
                    prev_action,
                    context,
                    self.state_layout,
                    self.context_layout,
                    self.reward_weights,
                    self.step_dt,
                    self.wheel_ids,
                    ppo_aligned=self.cfg.ppo_reward_alignment,
                    leg_ids=self.adapter.leg_joint_ids,
                    joint_limits=self.joint_limits,
                    include_body_pose_tracking=self.cfg.include_body_pose_tracking,
                    leg_torque_override=leg_torque_override,
                )
                energy_scales = {
                    "joint_torques_l2": self.cfg.wm_energy_torque_scale,
                    "joint_power": self.cfg.wm_energy_power_scale,
                    "joint_acc_l2": self.cfg.wm_energy_leg_acc_scale,
                    "joint_acc_wheel_l2": self.cfg.wm_energy_wheel_acc_scale,
                }
                for name, scale in energy_scales.items():
                    if name in components:
                        components[name] = components[name] * float(scale)
                if self.cfg.wm_support_contact_weight != 0.0:
                    components["support_contact"] = (
                        -self.cfg.wm_support_contact_weight
                        * support_contact_penalty(
                            raw_next_state,
                            self.state_layout,
                            context[..., self.context_layout.command],
                            target_contacts=self.cfg.wm_support_contact_target,
                            softness=self.cfg.wm_support_contact_softness,
                        )
                    )
                if self.cfg.wm_attitude_weight != 0.0:
                    components["attitude_stability"] = (
                        -self.cfg.wm_attitude_weight
                        * attitude_stability_penalty(
                            raw_next_state,
                            self.state_layout,
                            angular_velocity_weight=(
                                self.cfg.wm_attitude_angular_velocity_weight
                            ),
                        )
                        * self.step_dt
                    )
                reward = sum(components.values())
                # Reward consumes the raw prediction. Clamp only the state
                # that is fed back into the next imagined step.
                next_state = sanitize_state(
                    raw_next_state, self.state_layout, self.joint_limits
                )
                for name, value in components.items():
                    reward_components.setdefault(name, []).append(value.detach())
                term = termination_prob(next_state, self.state_layout)
                imag_lower_overruns.append(raw_overruns["lower"].mean().detach())
                imag_upper_overruns.append(raw_overruns["upper"].mean().detach())
                imag_overrun_fractions.append(
                    raw_overruns["overrun_fraction"].mean().detach()
                )
                returns = returns + (self.cfg.gamma**t) * survival * reward
                survival = survival * (1.0 - term)
                states.append(next_state.detach())
                rewards.append(reward.detach())
                terms.append(term.detach())
                prev_actions.append(prev_action.detach())

                next_step = history_step_from_state(
                    next_state,
                    action,
                    self.state_layout,
                    self.wheel_ids,
                    self.adapter.leg_joint_ids,
                    context[..., self.context_layout.command],
                )
                if self.cfg.imagination_proprio_noise:
                    next_step = add_compact_history_proprio_noise(
                        next_step.unsqueeze(1),
                        self.state_layout.num_actions,
                    ).squeeze(1)
                history = torch.cat([history[:, 1:], next_step.unsqueeze(1)], dim=1)
                policy_obs = policy_obs_from_state(
                    next_state,
                    context,
                    action,
                    self.state_layout,
                    self.context_layout,
                    wheel_ids=self.wheel_ids,
                    leg_ids=self.adapter.leg_joint_ids,
                )
                if self.cfg.imagination_proprio_noise:
                    policy_obs = add_compact_current_proprio_noise(
                        policy_obs, self.state_layout.num_actions
                    )
                goal = self._goal_trajectory(next_state, context)
                state, prev_action = next_state, action

        self._last_reward_components = {
            name: float(torch.stack(values).mean())
            for name, values in reward_components.items()
        }
        imag_joint_pos_limits = self._last_reward_components.get(
            "joint_pos_limits", float("nan")
        )
        real_joint_pos_limits = (
            float(
                self._real_joint_pos_limits_sum
                / max(self._sim_reward_count, 1)
            )
            if self._sim_reward_count > 0
            else float("nan")
        )
        self._last_imag_limit_diagnostics = {
            "imag_leg_q_lower_overrun_mean": float(
                torch.stack(imag_lower_overruns).mean()
            ),
            "imag_leg_q_upper_overrun_mean": float(
                torch.stack(imag_upper_overruns).mean()
            ),
            "imag_leg_q_overrun_fraction": float(
                torch.stack(imag_overrun_fractions).mean()
            ),
            "imag_joint_pos_limits": imag_joint_pos_limits,
            "real_joint_pos_limits": real_joint_pos_limits,
            "imag_minus_real_joint_pos_limits": (
                imag_joint_pos_limits - real_joint_pos_limits
            ),
            "real_leg_q_overrun_mean": (
                float(self._real_overrun_sum / self._sim_reward_count)
                if self._sim_reward_count > 0
                else float("nan")
            ),
            "real_leg_q_overrun_fraction": (
                float(
                    self._real_overrun_fraction_sum / self._sim_reward_count
                )
                if self._sim_reward_count > 0
                else float("nan")
            ),
        }

        # Match the official actor-critic learner: the critic parameters are
        # frozen, but its differentiable input still contributes a terminal
        # bootstrap gradient to the imagined policy objective.
        bootstrap = self.critic(self._critic_input(state, context, prev_action)).clamp(
            max=self.reward_weights.max_step_reward(self.step_dt) / max(1.0 - self.cfg.gamma, 1e-6)
        )
        returns = returns + (self.cfg.gamma**self.cfg.horizon) * survival * bootstrap
        actor_loss = -(returns.mean() * self.cfg.policy_return_scale)
        if anchor_steps:
            actor_loss = actor_loss + self.cfg.actor_anchor_weight * anchor_loss / anchor_steps
        if self.cfg.teacher_dagger_weight > 0.0:
            valid = batch["teacher_valid"].bool()
            if bool(valid.any()):
                teacher_mse = F.mse_loss(
                    actions[0][valid],
                    batch["teacher_action"][valid],
                    reduction="none",
                ).mean(dim=-1)
                actor_loss = actor_loss + self.cfg.teacher_dagger_weight * teacher_mse.mean()
        if update_actor:
            self.opt_actor.zero_grad(set_to_none=True)
            actor_loss.backward()
            self._last_actor_grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
            )
            self._last_action_grad_norms = self._sample_action_grad_norms(actions)
            if self.cfg.actor_grad_clip_value > 0.0:
                torch.nn.utils.clip_grad_value_(
                    self.actor.parameters(), self.cfg.actor_grad_clip_value
                )
            self.opt_actor.step()
            self.policy_updates += 1
            self._update_actor_ema()
        else:
            self.opt_actor.zero_grad(set_to_none=True)
            self._last_actor_grad_norm = 0.0
            self._last_action_grad_norms = {}

        self.world_model.requires_grad_(True)
        self.critic.requires_grad_(True)
        value_loss = self._fit_critic(
            batch["state"],
            batch["prev_action"],
            states,
            rewards,
            terms,
            prev_actions,
            context,
            state,
            prev_action,
        )
        return (
            float(actor_loss.detach()),
            value_loss,
            float(torch.stack(rewards).mean()),
            float(survival.mean().detach()),
        )

    def _real_ppo_energy_penalty(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
    ) -> torch.Tensor:
        """Current PPO energy terms evaluated on real transitions only."""
        if self.state_layout.reward_aux_dim == 0:
            return torch.zeros(state.shape[:-1], device=self.device)
        current = self.state_layout.split(state)
        nxt = self.state_layout.split(next_state)
        leg_index = torch.as_tensor(
            self.adapter.leg_joint_ids, device=self.device, dtype=torch.long
        )
        wheel_index = torch.as_tensor(
            self.wheel_ids, device=self.device, dtype=torch.long
        )
        leg_velocity = nxt["joint_vel"].index_select(-1, leg_index)
        previous_leg_velocity = current["joint_vel"].index_select(
            -1, leg_index
        )
        wheel_velocity = nxt["joint_vel"].index_select(-1, wheel_index)
        previous_wheel_velocity = current["joint_vel"].index_select(
            -1, wheel_index
        )
        torque = nxt["reward_aux"][..., :12]
        torque_l2 = (
            self.reward_weights.leg_torque
            * torque.square().sum(dim=-1)
            * self.step_dt
        )
        power = (
            self.reward_weights.leg_power
            * (torque * leg_velocity).abs().sum(dim=-1)
            * self.step_dt
        )
        leg_acceleration = (
            self.reward_weights.leg_acc
            * (
                (leg_velocity - previous_leg_velocity) / self.step_dt
            ).square().sum(dim=-1)
            * self.step_dt
        )
        wheel_acceleration = (
            self.reward_weights.wheel_acc
            * (
                (wheel_velocity - previous_wheel_velocity) / self.step_dt
            ).square().sum(dim=-1)
            * self.step_dt
        )
        return torque_l2 + power + leg_acceleration + wheel_acceleration

    def update_real_ppo(
        self, rollout: RealPPORollout
    ) -> dict[str, float]:
        """Correct the actor with PPO on transitions from the real simulator."""
        batch = rollout.batch()
        sequence = batch.sequence
        flat = batch.flat
        training_reward = sequence["reward"]
        energy_penalty = torch.zeros_like(training_reward)
        if self.cfg.real_ppo_energy_scale != 1.0:
            energy_penalty = self._real_ppo_energy_penalty(
                sequence["state"], sequence["next_state"]
            )
            training_reward = training_reward + (
                self.cfg.real_ppo_energy_scale - 1.0
            ) * energy_penalty * (1.0 - sequence["done"].to(training_reward.dtype))
        with torch.no_grad():
            values = self.critic(
                self._critic_input(
                    sequence["state"],
                    sequence["context"],
                    sequence["prev_action"],
                )
            )
            next_values = self.critic(
                self._critic_input(
                    sequence["next_state"],
                    sequence["next_context"],
                    sequence["next_prev_action"],
                )
            )
            advantages, returns = compute_gae(
                training_reward,
                sequence["done"],
                values,
                next_values,
                self.cfg.gamma,
                self.cfg.lam,
            )
            returns_flat = returns.flatten()
            values_flat = values.flatten()
            advantages_flat = advantages.flatten()
            advantages_flat = (
                advantages_flat - advantages_flat.mean()
            ) / advantages_flat.std().clamp_min(1e-6)
            return_variance = returns_flat.var(unbiased=False)
            explained_variance = (
                1.0
                - (returns_flat - values_flat).square().mean()
                / return_variance.clamp_min(1e-8)
            )

        self.actor.train()
        self.critic.train()
        n = int(flat["action"].shape[0])
        minibatches = max(int(self.cfg.real_ppo_minibatches), 1)
        minibatch_size = max(n // minibatches, 1)
        actor_losses: list[float] = []
        value_losses: list[float] = []
        clip_fractions: list[float] = []
        approx_kls: list[float] = []
        actor_grad_norms: list[float] = []
        optimizer_steps = 0
        stop_early = False

        for _ in range(max(int(self.cfg.real_ppo_epochs), 1)):
            permutation = torch.randperm(n, device=self.device)
            epoch_kls: list[torch.Tensor] = []
            for start in range(0, n, minibatch_size):
                index = permutation[start : start + minibatch_size]
                if index.numel() == 0:
                    continue
                mean = self.actor(
                    flat["policy_obs"][index],
                    flat["history"][index],
                    flat["goal"][index],
                ).clamp(-self.cfg.action_limit, self.cfg.action_limit)
                mean = causal_action_filter(
                    mean,
                    flat["prev_action"][index],
                    self.action_filter_alpha,
                ).clamp(-self.cfg.action_limit, self.cfg.action_limit)
                noise_std = torch.full_like(mean, self.cfg.action_noise)
                if self.cfg.wheel_action_noise is not None:
                    noise_std[:, self.wheel_action_ids] = (
                        self.cfg.wheel_action_noise
                    )
                if self.cfg.hold_legs:
                    noise_std[:, self.leg_action_ids] = 0.0
                log_prob = gaussian_log_prob(
                    flat["action"][index], mean, noise_std
                )
                log_ratio = log_prob - flat["log_prob"][index]
                ratio = log_ratio.exp()
                unclipped = ratio * advantages_flat[index]
                clipped = ratio.clamp(
                    1.0 - self.cfg.real_ppo_clip,
                    1.0 + self.cfg.real_ppo_clip,
                ) * advantages_flat[index]
                actor_loss = -torch.minimum(unclipped, clipped).mean()

                self.opt_actor.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.cfg.grad_clip
                )
                if self.cfg.actor_grad_clip_value > 0.0:
                    torch.nn.utils.clip_grad_value_(
                        self.actor.parameters(),
                        self.cfg.actor_grad_clip_value,
                    )
                self.opt_actor.step()

                predicted_values = self.critic(
                    self._critic_input(
                        flat["state"][index],
                        flat["context"][index],
                        flat["prev_action"][index],
                    )
                )
                value_loss = self.cfg.real_ppo_value_coef * F.mse_loss(
                    predicted_values, returns_flat[index]
                )
                self.opt_critic.zero_grad(set_to_none=True)
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.cfg.grad_clip
                )
                self.opt_critic.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = (
                        (ratio - 1.0).abs() > self.cfg.real_ppo_clip
                    ).float().mean()
                actor_losses.append(float(actor_loss.detach()))
                value_losses.append(float(value_loss.detach()))
                clip_fractions.append(float(clip_fraction))
                approx_kls.append(float(approx_kl))
                actor_grad_norms.append(float(actor_grad_norm))
                epoch_kls.append(approx_kl)
                optimizer_steps += 1
            if (
                epoch_kls
                and float(torch.stack(epoch_kls).mean())
                > 2.0 * self.cfg.real_ppo_target_kl
            ):
                stop_early = True
                break

        self.policy_updates += 1
        metrics = {
            "iteration": float(self.iteration + 1),
            "transitions": float(n),
            "optimizer_steps": float(optimizer_steps),
            "actor_loss": float(torch.tensor(actor_losses).mean()),
            "value_loss": float(torch.tensor(value_losses).mean()),
            "approx_kl": float(torch.tensor(approx_kls).mean()),
            "clip_fraction": float(torch.tensor(clip_fractions).mean()),
            "actor_grad_norm": float(torch.tensor(actor_grad_norms).mean()),
            "explained_variance": float(explained_variance),
            "real_reward": float(sequence["reward"].mean()),
            "training_reward": float(training_reward.mean()),
            "energy_penalty": float(energy_penalty.mean()),
            "real_done_rate": float(sequence["done"].float().mean()),
            "early_stop": float(stop_early),
        }
        self._append_real_ppo_log(metrics)
        print(
            "[supermimic][real-ppo] "
            f"it {self.iteration + 1} n {n} "
            f"pi {metrics['actor_loss']:.5f} v {metrics['value_loss']:.5f} "
            f"kl {metrics['approx_kl']:.5f} clip {metrics['clip_fraction']:.3f} "
            f"r {metrics['real_reward']:.5f} "
            f"rtrain {metrics['training_reward']:.5f} "
            f"ev {metrics['explained_variance']:.3f}",
            flush=True,
        )
        return metrics

    def _append_real_ppo_log(self, metrics: dict[str, float]) -> None:
        names = (
            "iteration",
            "transitions",
            "optimizer_steps",
            "actor_loss",
            "value_loss",
            "approx_kl",
            "clip_fraction",
            "actor_grad_norm",
            "explained_variance",
            "real_reward",
            "training_reward",
            "energy_penalty",
            "real_done_rate",
            "early_stop",
        )
        exists = os.path.exists(self.real_ppo_log_path)
        with open(self.real_ppo_log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(names)
            writer.writerow(
                [
                    int(metrics["iteration"]),
                    int(metrics["transitions"]),
                    int(metrics["optimizer_steps"]),
                    *[
                        f"{metrics[name]:.8g}"
                        for name in names[3:]
                    ],
                ]
            )

    def _init_actor_ema(self) -> None:
        if self.cfg.policy_ema <= 0.0:
            self.actor_ema = None
            return
        if self.actor_ema is None:
            self.actor_ema = copy.deepcopy(self.actor)
            self.actor_ema.requires_grad_(False)
            self.actor_ema.eval()

    @torch.no_grad()
    def _update_actor_ema(self) -> None:
        if self.actor_ema is None:
            return
        decay = self.cfg.policy_ema
        for ema_parameter, parameter in zip(
            self.actor_ema.parameters(), self.actor.parameters(), strict=True
        ):
            ema_parameter.mul_(decay).add_(parameter, alpha=1.0 - decay)
        for ema_buffer, buffer in zip(
            self.actor_ema.buffers(), self.actor.buffers(), strict=True
        ):
            ema_buffer.copy_(buffer)

    def _init_actor_anchor(self) -> None:
        if self.cfg.actor_anchor_weight <= 0.0:
            self.actor_anchor = None
            return
        if self.actor_anchor is None:
            self.actor_anchor = copy.deepcopy(self.actor)
            self.actor_anchor.requires_grad_(False)
            self.actor_anchor.eval()

    def _fit_critic(
        self,
        start_state: torch.Tensor,
        start_prev_action: torch.Tensor,
        states: list[torch.Tensor],
        rewards: list[torch.Tensor],
        terms: list[torch.Tensor],
        prev_actions: list[torch.Tensor],
        context: torch.Tensor,
        last_state: torch.Tensor,
        last_prev_action: torch.Tensor,
    ) -> float:
        self.critic.train()
        state_seq = torch.stack(states)  # s_1 .. s_H
        reward_seq = torch.stack(rewards)  # r_0 .. r_{H-1}
        term_seq = torch.stack(terms)
        prev_seq = torch.stack(prev_actions)  # a_{-1} .. a_{H-2}
        context_seq = context.unsqueeze(0).expand(state_seq.shape[0], -1, -1)

        # Critic input for V(s_t) pairs the state with the action that led into it:
        # V(s_0 | a_{-1}), V(s_1 | a_0), ..., V(s_{H-1} | a_{H-2}).
        train_states = torch.cat([start_state.unsqueeze(0), state_seq[:-1]], dim=0)
        train_prev = torch.cat([start_prev_action.unsqueeze(0), prev_seq[1:]], dim=0)
        features = torch.cat([train_states, context_seq, train_prev], dim=-1)
        self.critic.norm.update(features.reshape(-1, features.shape[-1]))

        # GAE over the imagined rollout, bootstrapping from V(s_H | a_{H-1}).
        boot_states = torch.cat([train_states, last_state.unsqueeze(0)], dim=0)
        boot_context = torch.cat([context_seq, context.unsqueeze(0)], dim=0)
        boot_prev = torch.cat([train_prev, last_prev_action.unsqueeze(0)], dim=0)
        with torch.no_grad():
            values = self.critic(self._critic_input(boot_states, boot_context, boot_prev)).clamp(
                max=self.reward_weights.max_step_reward(self.step_dt)
                / max(1.0 - self.cfg.gamma, 1e-6)
            )
            gae = torch.zeros(state_seq.shape[1], device=self.device)
            targets = []
            for t in reversed(range(self.cfg.horizon)):
                delta = reward_seq[t] + self.cfg.gamma * (1.0 - term_seq[t]) * values[t + 1] - values[t]
                gae = delta + self.cfg.gamma * self.cfg.lam * (1.0 - term_seq[t]) * gae
                targets.append(values[t] + gae)
            targets = torch.stack(targets[::-1])
            targets = targets.clamp(
                max=self.reward_weights.max_step_reward(self.step_dt)
                / max(1.0 - self.cfg.gamma, 1e-6)
            )

        x = features.reshape(-1, features.shape[-1])
        y = targets.reshape(-1)
        n = x.shape[0]
        minibatch = max(n // max(self.cfg.critic_minibatches, 1), 1)
        losses = []
        for _ in range(self.cfg.critic_epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(self.cfg.critic_minibatches):
                idx = perm[i * minibatch : (i + 1) * minibatch]
                if idx.numel() == 0:
                    continue
                loss = F.mse_loss(self.critic(x[idx]), y[idx])
                self.opt_critic.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip)
                self.opt_critic.step()
                losses.append(loss.detach())
        return float(torch.stack(losses).mean()) if losses else 0.0

    def _policy_batch(self) -> dict[str, torch.Tensor] | None:
        if self.buffer.size < 2:
            return None
        batch = self.buffer.sample_starts(
            self.cfg.pi_batch * 2,
            self.cfg.history_length,
            prioritized=self.cfg.start_sampling == "low_return",
        )
        valid = batch["ep_step"] + self.cfg.horizon <= self.adapter.max_episode_length
        if not bool(valid.any()):
            return None
        idx = valid.nonzero(as_tuple=False).squeeze(-1)[: self.cfg.pi_batch]
        return {key: value[idx] for key, value in batch.items()}

    def _critic_input(self, state: torch.Tensor, context: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        return torch.cat([state, context, prev_action], dim=-1)

    def _teacher_policy_obs(
        self,
        policy_obs: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        if self.state_layout.observation_mode != "compact_motion":
            return policy_obs
        return torch.cat(
            [policy_obs, context[..., self.context_layout.command]],
            dim=-1,
        )

    def _goal_trajectory(self, state: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return goal_trajectory(
            state,
            context,
            self.state_layout,
            self.context_layout,
            self.cfg.goal_length,
            self.cfg.goal_mode,
            self.cfg.goal_ramp_steps,
            self.cfg.goal_stride,
            self.step_dt,
        )

    def _sample_action_grad_norms(self, actions: list[torch.Tensor]) -> dict[str, float]:
        if not actions:
            return {}
        last = len(actions) - 1
        sampled = {
            "0": 0,
            "25": round(last * 0.25),
            "50": round(last * 0.5),
            "75": round(last * 0.75),
            "100": last,
        }
        out: dict[str, float] = {}
        for label, index in sampled.items():
            grad = actions[index].grad
            out[label] = float(grad.norm()) if grad is not None else float("nan")
        return out

    def _lr_at(self, it: int) -> float:
        if self.cfg.lr_schedule == "constant":
            return self.cfg.lr
        if self.cfg.lr_schedule != "cosine":
            raise ValueError(
                f"unknown lr_schedule={self.cfg.lr_schedule!r}; "
                "expected 'cosine' or 'constant'"
            )
        decay = max(self.lr_schedule_iterations, 1)
        return self.cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(it / decay, 1.0))))

    def _policy_interval_at(self, it: int) -> int:
        if self.cfg.policy_update_interval is not None:
            return max(int(self.cfg.policy_update_interval), 1)
        interval = 1
        for start, stage_interval in self.cfg.policy_update_schedule:
            if it >= start:
                interval = max(int(stage_interval), 1)
        return interval

    def _init_log(self) -> None:
        if os.path.exists(self.log_path) and os.path.getsize(self.log_path) > 0:
            pass
        else:
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "iteration",
                        "actor_updates",
                        "wall_s",
                        "sim_steps",
                        "wm_loss",
                        "wm_err8",
                        *_WM_LOSS_NAMES,
                        "pi_loss",
                        "v_loss",
                        "imag_reward",
                        "imag_survival",
                        "sim_reward",
                        "real_reward_per_step",
                        "imag_reward_per_step",
                        "imag_minus_real_reward",
                        "actor_sim_reward",
                        "teacher_sim_reward",
                        "teacher_env_frac",
                        "actor_action_abs",
                        "real_control_steps_total",
                        "teacher_action_abs",
                        "train_vx_abs_error",
                        "train_vy_abs_error",
                        "train_wz_abs_error",
                        "train_vx_mean",
                        "train_wz_mean",
                        "train_done_rate",
                        "pi_gradnorm",
                        "action_gn0",
                        "action_gn25",
                        "action_gn50",
                        "action_gn75",
                        "action_gn100",
                        "lr",
                        "fps",
                        "wm_replay_sampling",
                        *_WM_ERROR_GROUP_NAMES,
                        *_LIMIT_DIAGNOSTIC_NAMES,
                    ]
                )
        if not os.path.exists(self.reward_log_path):
            with open(self.reward_log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["iteration", *_REWARD_COMPONENT_NAMES])

    def _log_row(
        self,
        iteration: int,
        wall_s: float,
        wm_losses: dict[str, float],
        wm_err: float,
        wm_groups: dict[str, float],
        pi_loss: float,
        value_loss: float,
        imag_reward: float,
        survival: float,
        lr: float,
        fps: float,
    ) -> None:
        sim_reward = (
            float(self._sim_reward_sum / self._sim_reward_count)
            if self._sim_reward_count > 0
            else float("nan")
        )
        actor_sim_reward = (
            float(self._actor_reward_sum / self._actor_reward_count)
            if self._actor_reward_count > 0
            else float("nan")
        )
        teacher_sim_reward = (
            float(self._teacher_reward_sum / self._teacher_reward_count)
            if self._teacher_reward_count > 0
            else float("nan")
        )
        teacher_env_frac = (
            self._teacher_frac_sum / self._sim_reward_count
            if self._sim_reward_count > 0
            else float("nan")
        )
        actor_action_abs = (
            float(self._actor_action_abs_sum / self._actor_action_count)
            if self._actor_action_count > 0
            else float("nan")
        )
        teacher_action_abs = (
            float(self._teacher_action_abs_sum / self._teacher_action_count)
            if self._teacher_action_count > 0
            else float("nan")
        )
        train_metric_count = max(self._train_metric_count, 1)
        train_vx_error = float(self._train_vx_error_sum / train_metric_count)
        train_vy_error = float(self._train_vy_error_sum / train_metric_count)
        train_wz_error = float(self._train_wz_error_sum / train_metric_count)
        train_vx_mean = float(self._train_vx_sum / train_metric_count)
        train_wz_mean = float(self._train_wz_sum / train_metric_count)
        train_done_rate = float(self._train_done_sum / train_metric_count)
        wm_loss = wm_losses.get("wm_total_loss", float("nan"))
        with open(self.log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    iteration,
                    self.policy_updates,
                    f"{wall_s:.3f}",
                    self.sim_steps,
                    f"{wm_loss:.6g}",
                    f"{wm_err:.6g}",
                    *[
                        f"{wm_losses.get(name, float('nan')):.6g}"
                        for name in _WM_LOSS_NAMES
                    ],
                    f"{pi_loss:.6g}",
                    f"{value_loss:.6g}",
                    f"{imag_reward:.6g}",
                    f"{survival:.6g}",
                    f"{sim_reward:.6g}",
                    f"{sim_reward:.6g}",
                    f"{imag_reward:.6g}",
                    f"{imag_reward - sim_reward:.6g}",
                    f"{actor_sim_reward:.6g}",
                    f"{teacher_sim_reward:.6g}",
                    f"{teacher_env_frac:.6g}",
                    f"{actor_action_abs:.6g}",
                    self.sim_steps // max(self.adapter.num_envs, 1),
                    f"{teacher_action_abs:.6g}",
                    f"{train_vx_error:.6g}",
                    f"{train_vy_error:.6g}",
                    f"{train_wz_error:.6g}",
                    f"{train_vx_mean:.6g}",
                    f"{train_wz_mean:.6g}",
                    f"{train_done_rate:.6g}",
                    f"{self._last_actor_grad_norm:.6g}",
                    f"{self._last_action_grad_norms.get('0', float('nan')):.6g}",
                    f"{self._last_action_grad_norms.get('25', float('nan')):.6g}",
                    f"{self._last_action_grad_norms.get('50', float('nan')):.6g}",
                    f"{self._last_action_grad_norms.get('75', float('nan')):.6g}",
                    f"{self._last_action_grad_norms.get('100', float('nan')):.6g}",
                    f"{lr:.6g}",
                    f"{fps:.2f}",
                    self.cfg.wm_replay_sampling,
                    *[f"{wm_groups.get(name, float('nan')):.6g}" for name in _WM_ERROR_GROUP_NAMES],
                    *[
                        f"{self._last_imag_limit_diagnostics.get(name, float('nan')):.6g}"
                        for name in _LIMIT_DIAGNOSTIC_NAMES
                    ],
                ]
            )
        self._sim_reward_sum.zero_()
        self._sim_reward_count = 0
        self._actor_reward_sum.zero_()
        self._teacher_reward_sum.zero_()
        self._actor_reward_count = 0
        self._teacher_reward_count = 0
        self._teacher_frac_sum = 0.0
        self._actor_action_abs_sum.zero_()
        self._teacher_action_abs_sum.zero_()
        self._actor_action_count = 0
        self._teacher_action_count = 0
        self._train_vx_error_sum.zero_()
        self._train_vy_error_sum.zero_()
        self._train_wz_error_sum.zero_()
        self._train_vx_sum.zero_()
        self._train_wz_sum.zero_()
        self._train_done_sum.zero_()
        self._train_metric_count = 0
        self._real_joint_pos_limits_sum.zero_()
        self._real_overrun_sum.zero_()
        self._real_overrun_fraction_sum.zero_()
        if self._last_reward_components:
            with open(self.reward_log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        iteration,
                        *[
                            f"{self._last_reward_components.get(name, float('nan')):.8g}"
                            for name in _REWARD_COMPONENT_NAMES
                        ],
                    ]
                )
        print(
            f"[supermimic] it {iteration} | wm {wm_loss:.4f} "
            f"core {wm_losses.get('wm_core_delta_loss', float('nan')):.4f} "
            f"int {wm_losses.get('wm_integrated_consistency_loss', float('nan')):.4f} "
            f"aux {wm_losses.get('wm_aux_loss', float('nan')):.4f} e8 {wm_err:.4f} | "
            f"pi {pi_loss:.3f} v {value_loss:.4f} imag_r {imag_reward:.3f} surv {survival:.3f} | "
            f"sim_r {sim_reward:.4f} actor_r {actor_sim_reward:.4f} "
            f"teacher_r {teacher_sim_reward:.4f} | "
            f"action_abs {actor_action_abs:.4f}/{teacher_action_abs:.4f} "
            f"train_err vx/vy/wz {train_vx_error:.4f}/{train_vy_error:.4f}/{train_wz_error:.4f} "
            f"done {train_done_rate:.4f} | "
            f"actor_gn {self._last_actor_grad_norm:.4g} | "
            f"limit imag/real "
            f"{self._last_imag_limit_diagnostics['imag_joint_pos_limits']:.5f}/"
            f"{self._last_imag_limit_diagnostics['real_joint_pos_limits']:.5f} "
            f"raw_over {self._last_imag_limit_diagnostics['imag_leg_q_lower_overrun_mean']:.5f} | "
            f"{fps:.2f} it/s | "
            + " ".join(f"{name}={value:.5f}" for name, value in self._last_reward_components.items()),
            flush=True,
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        checkpoint = {
            "actor": self.actor.state_dict(),
            "actor_ema": self.actor_ema.state_dict() if self.actor_ema is not None else None,
            "world_model": self.world_model.state_dict(),
            "critic": self.critic.state_dict(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_wm": self.opt_wm.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "iteration": self.iteration,
            "policy_updates": self.policy_updates,
            "sim_steps": self.sim_steps,
            "lr_schedule_iterations": self.lr_schedule_iterations,
            "config": asdict(self.cfg),
            "state_layout": asdict(self.state_layout),
            "context_layout": asdict(self.context_layout),
            "initialization": self.initialization,
            "actor_layout": {
                "policy_obs_dim": self.state_layout.policy_obs_dim,
                "history_length": self.cfg.history_length,
                "history_step_dim": self.state_layout.history_step_dim,
                "goal_length": self.cfg.goal_length,
                "goal_mode": self.cfg.goal_mode,
                "goal_stride": self.cfg.goal_stride,
                "goal_dim": self.actor.goal_dim,
                "action_dim": self.state_layout.num_actions,
                "action_projection": self.cfg.action_projection,
                "action_safety_margin": self.cfg.action_safety_margin,
                "action_projection_softness": (
                    self.cfg.action_projection_softness
                ),
                "action_filter_alpha": self.cfg.action_filter_alpha,
                "wheel_action_filter_alpha": self.cfg.wheel_action_filter_alpha,
            },
            "world_model_layout": {
                "prediction_mode": self.world_model.prediction_mode,
                "core_prediction_dim": self.world_model.core_prediction_dim,
                "auxiliary_prediction_dim": self.world_model.aux_prediction_dim,
                "leg_joint_ids": list(self.adapter.leg_joint_ids),
                "wheel_joint_ids": list(self.wheel_ids),
            },
        }
        tmp = path + ".tmp"
        torch.save(checkpoint, tmp)
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        current_initialization = self.initialization
        self.actor.load_state_dict(checkpoint["actor"])
        if self.cfg.policy_ema > 0.0:
            self.actor_ema = copy.deepcopy(self.actor)
            self.actor_ema.requires_grad_(False)
            self.actor_ema.eval()
            saved_ema = checkpoint.get("actor_ema")
            if saved_ema is not None:
                self.actor_ema.load_state_dict(saved_ema)
        self.world_model.load_state_dict(checkpoint["world_model"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.opt_actor.load_state_dict(checkpoint["opt_actor"])
        self.opt_wm.load_state_dict(checkpoint["opt_wm"])
        self.opt_critic.load_state_dict(checkpoint["opt_critic"])
        self.iteration = int(checkpoint.get("iteration", 0))
        self.policy_updates = int(checkpoint.get("policy_updates", 0))
        self.sim_steps = int(checkpoint.get("sim_steps", 0))
        source_initialization = checkpoint.get("initialization")
        if source_initialization is None:
            self.initialization = current_initialization
        else:
            self.initialization = {
                **copy.deepcopy(source_initialization),
                "source_initialization": copy.deepcopy(source_initialization),
                "current_run_initialization": current_initialization,
                "external_paths": current_initialization["external_paths"],
                "models": current_initialization["models"],
                "scratch_verified": current_initialization["scratch_verified"],
                "contract_errors": current_initialization["contract_errors"],
            }
        if self.cfg.lr_schedule_iterations is None:
            self.lr_schedule_iterations = int(
                checkpoint.get(
                    "lr_schedule_iterations",
                    checkpoint.get("config", {}).get("iterations", self.lr_schedule_iterations),
                )
            )
        print(f"[supermimic] resumed from {path} @ iteration {self.iteration}")

    def export_actor(self, path: str) -> None:
        self.actor.eval()
        example_obs = torch.zeros(1, self.state_layout.policy_obs_dim, device=self.device)
        example_history = torch.zeros(
            1, self.cfg.history_length * self.state_layout.history_step_dim, device=self.device
        )
        example_goal = torch.zeros(
            1, self.cfg.goal_length * self.actor.goal_dim, device=self.device
        )
        traced = torch.jit.trace(self.actor, (example_obs, example_history, example_goal))
        traced.save(path)
        layout = {
            "policy_obs_dim": self.state_layout.policy_obs_dim,
            "history_length": self.cfg.history_length,
            "history_step_dim": self.state_layout.history_step_dim,
            "goal_length": self.cfg.goal_length,
            "goal_mode": self.cfg.goal_mode,
            "goal_stride": self.cfg.goal_stride,
            "goal_dim": self.actor.goal_dim,
            "action_dim": self.state_layout.num_actions,
            "action_projection": self.cfg.action_projection,
            "action_safety_margin": self.cfg.action_safety_margin,
            "action_projection_softness": self.cfg.action_projection_softness,
            "action_filter_alpha": self.cfg.action_filter_alpha,
            "wheel_action_filter_alpha": self.cfg.wheel_action_filter_alpha,
        }
        with open(os.path.join(os.path.dirname(path), "actor_layout.json"), "w") as f:
            json.dump(layout, f, indent=2)


__all__ = [
    "SupermimicTrainer",
    "TrainConfig",
    "actor_update_fraction",
    "world_model_group_errors",
    "world_model_loss_components",
]
