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
from .models import Critic, HistoryActor, WorldModel
from .rewards import RewardWeights, termination_prob, velocity_reward_components
from .state import (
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
    wm_lr_scale: float = 1.0
    pi_batch: int = 4096
    lr: float = 2e-4
    actor_lr_scale: float = 1.0
    policy_ema: float = 0.0
    actor_anchor_weight: float = 0.0
    policy_update_interval: int | None = 1
    policy_update_schedule: tuple[tuple[int, int], ...] = ((0, 1),)
    start_sampling: str = "uniform"
    start_priority_scale: float = 4.0
    start_failure_priority: float = 8.0
    gamma: float = 0.99
    lam: float = 0.95
    policy_return_scale: float = 1.0
    action_noise: float = 0.1
    wheel_action_noise: float | None = None
    hold_legs: bool = False
    action_limit: float = 3.0
    ppo_reward_alignment: bool = False
    include_body_pose_tracking: bool = True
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
        self.wheel_action_ids = list(adapter.wheel_action_ids)
        self.leg_action_ids = list(adapter.leg_action_ids)
        self.joint_limits = adapter.joint_limits.to(self.device)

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
        ).to(self.device)
        self.actor_ema: HistoryActor | None = None
        self.actor_anchor: HistoryActor | None = None
        action_scale, action_offset = adapter.action_scale_offset()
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
            self.teacher = PPOHistoryTeacher(
                config.teacher_checkpoint,
                self.device,
                policy_dim=state_layout.policy_obs_dim,
                history_dim=config.history_length * state_layout.history_step_dim,
                privileged_dim=context_layout.sim_dim,
                critic_dim=state_layout.policy_obs_dim + 3 + context_layout.sim_dim,
                action_dim=state_layout.num_actions,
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
        self._priority_reward_ema: torch.Tensor | None = None
        self.log_path = os.path.join(config.log_dir, "train_log.csv")
        self.reward_log_path = os.path.join(config.log_dir, "reward_components.csv")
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
            _set_lr(self.opt_actor, lr * self.cfg.actor_lr_scale)
            _set_lr(self.opt_wm, lr * self.cfg.wm_lr_scale)
            _set_lr(self.opt_critic, lr)

            self.step_accumulator += 1.0 / max(self.cfg.utd, 1e-6)
            steps = int(self.step_accumulator)
            self.step_accumulator -= steps
            self.collect(steps)

            wm_loss, wm_err = self.update_world_model()
            pi_loss, value_loss, imag_reward, survival = last_policy_metrics
            policy_interval = self._policy_interval_at(it)
            policy_due = it >= self.cfg.wm_only_iters and it % policy_interval == 0
            if policy_due:
                last_policy_metrics = self.update_policy()
                pi_loss, value_loss, imag_reward, survival = last_policy_metrics

            if (it + 1) % self.cfg.log_every == 0:
                now = time.time()
                fps = self.cfg.log_every / max(now - last_log, 1e-6)
                last_log = now
                self._log_row(it + 1, time.time() - start, wm_loss, wm_err, pi_loss, value_loss, imag_reward, survival, lr, fps)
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
                        policy_obs, self.adapter.teacher_history(self.obs)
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
                if self.cfg.hold_legs:
                    clean_action[:, self.leg_action_ids] = 0.0
                noise_std = torch.full_like(clean_action, self.cfg.action_noise)
                if self.cfg.wheel_action_noise is not None:
                    noise_std[:, self.wheel_action_ids] = self.cfg.wheel_action_noise
                if self.cfg.hold_legs:
                    noise_std[:, self.leg_action_ids] = 0.0
                exec_action = (clean_action + noise_std * torch.randn_like(clean_action)).clamp(
                    -self.cfg.action_limit, self.cfg.action_limit
                )
            next_obs, reward, done, _ = self.adapter.step(
                exec_action, clean_action=clean_action
            )
            next_state = self.adapter.state()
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
            low_reward = (self._priority_reward_ema - reward).clamp_min(0.0) / (
                self._priority_reward_ema.abs().clamp_min(1e-3)
            )
            priority = (
                1.0
                + self.cfg.start_priority_scale * low_reward
                + self.cfg.start_failure_priority * done.float()
            )
            self._priority_reward_ema.mul_(0.99).add_(reward.mean().detach(), alpha=0.01)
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
            )

            self.actor.update_normalizers(policy_obs, history, goal)
            # A done transition stores the post-reset next_state. It is valid as
            # a state sample but must not enter the residual-dynamics target
            # normalizer as an artificial teleport.
            self.world_model.update_normalizers(
                state, exec_action, context, prev_action, next_state, mask=~done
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
                target = self.teacher.act(policy_obs, self.adapter.teacher_history(self.obs))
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

    def update_world_model(self) -> tuple[float, float]:
        if self.buffer.size < 2:
            return float("nan"), float("nan")
        self.world_model.train()
        losses, last_errors = [], []
        for _ in range(self.cfg.wm_batches):
            batch = self.buffer.sample_windows(self.cfg.wm_batch, self.cfg.wm_window)
            state = batch["state"][:, 0]
            preds = []
            for t in range(batch["action"].shape[1]):
                state = self.world_model(state, batch["action"][:, t], batch["context"][:, t], batch["prev_action"][:, t])
                state = sanitize_state(state, self.state_layout, self.joint_limits)
                preds.append(state)
            pred = torch.stack(preds, dim=1)
            error = (pred - batch["next_state"]) / self.state_scales
            mask = batch["mask"]
            loss = (error.square().sum(dim=-1) * mask).sum() / mask.sum().clamp_min(1.0)
            self.opt_wm.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), self.cfg.grad_clip)
            self.opt_wm.step()
            losses.append(loss.detach())
            last_errors.append(
                torch.sqrt(error[:, -1].detach().square().mean())
            )
        return float(torch.stack(losses).mean()), float(torch.stack(last_errors).mean())

    def update_policy(self) -> tuple[float, float, float, float]:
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

        self.world_model.requires_grad_(False)
        self.critic.requires_grad_(False)
        self.world_model.eval()
        self.critic.eval()
        self.actor.train()

        returns = torch.zeros(state.shape[0], device=self.device)
        survival = torch.ones(state.shape[0], device=self.device)
        states, rewards, terms, prev_actions = [], [], [], []
        actions = []
        anchor_loss = torch.zeros((), device=self.device)
        anchor_steps = 0
        reward_components: dict[str, list[torch.Tensor]] = {}
        for t in range(self.cfg.horizon):
            action = self.actor(policy_obs, history.flatten(1), goal.flatten(1)).clamp(
                -self.cfg.action_limit, self.cfg.action_limit
            )
            if self.actor_anchor is not None:
                with torch.no_grad():
                    anchor_action = self.actor_anchor(
                        policy_obs,
                        history.flatten(1),
                        goal.flatten(1),
                    ).clamp(-self.cfg.action_limit, self.cfg.action_limit)
                anchor_loss = anchor_loss + F.mse_loss(action, anchor_action)
                anchor_steps += 1
            action.retain_grad()
            actions.append(action)
            next_state = self.world_model(state, action, context, prev_action)
            next_state = sanitize_state(next_state, self.state_layout, self.joint_limits)
            components = velocity_reward_components(
                state,
                next_state,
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
            )
            reward = sum(components.values())
            for name, value in components.items():
                reward_components.setdefault(name, []).append(value.detach())
            term = termination_prob(next_state, self.state_layout)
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
            goal = self._goal_trajectory(next_state, context)
            state, prev_action = next_state, action

        self._last_reward_components = {
            name: float(torch.stack(values).mean())
            for name, values in reward_components.items()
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
                        "pi_loss",
                        "v_loss",
                        "imag_reward",
                        "imag_survival",
                        "sim_reward",
                        "actor_sim_reward",
                        "teacher_sim_reward",
                        "teacher_env_frac",
                        "actor_action_abs",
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
        wm_loss: float,
        wm_err: float,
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
                    f"{pi_loss:.6g}",
                    f"{value_loss:.6g}",
                    f"{imag_reward:.6g}",
                    f"{survival:.6g}",
                    f"{sim_reward:.6g}",
                    f"{actor_sim_reward:.6g}",
                    f"{teacher_sim_reward:.6g}",
                    f"{teacher_env_frac:.6g}",
                    f"{actor_action_abs:.6g}",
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
            f"[supermimic] it {iteration} | wm {wm_loss:.4f} e8 {wm_err:.4f} | "
            f"pi {pi_loss:.3f} v {value_loss:.4f} imag_r {imag_reward:.3f} surv {survival:.3f} | "
            f"sim_r {sim_reward:.4f} actor_r {actor_sim_reward:.4f} "
            f"teacher_r {teacher_sim_reward:.4f} | "
            f"action_abs {actor_action_abs:.4f}/{teacher_action_abs:.4f} "
            f"train_err vx/vy/wz {train_vx_error:.4f}/{train_vy_error:.4f}/{train_wz_error:.4f} "
            f"done {train_done_rate:.4f} | "
            f"actor_gn {self._last_actor_grad_norm:.4g} | "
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
            },
        }
        tmp = path + ".tmp"
        torch.save(checkpoint, tmp)
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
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
        self.initialization = checkpoint.get("initialization", self.initialization)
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
        }
        with open(os.path.join(os.path.dirname(path), "actor_layout.json"), "w") as f:
            json.dump(layout, f, indent=2)


__all__ = ["SupermimicTrainer", "TrainConfig"]
