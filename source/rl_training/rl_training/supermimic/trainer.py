"""SuperMimic training loop for AS2W-PiperX.

One iteration is:

1. collect simulator transitions with the current actor;
2. fit the differentiable world model on short replay windows;
3. imagine a horizon with the actor, backpropagate the differentiable reward;
4. fit the critic on the imagined rollout and repeat.
"""

from __future__ import annotations

import csv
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
from .rewards import RewardWeights, termination_prob, velocity_reward
from .state import (
    ContextLayout,
    StateLayout,
    history_step_from_state,
    history_window_from_states,
    policy_obs_from_state,
    sanitize_state,
)


@dataclass
class TrainConfig:
    iterations: int = 20000
    buffer_steps: int = 1000
    utd: float = 0.5
    horizon: int = 16
    history_length: int = 10
    wm_window: int = 8
    wm_batches: int = 5
    wm_batch: int = 2048
    pi_batch: int = 2048
    lr: float = 2e-4
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    warmup_steps: int = 64
    wm_only_iters: int = 500
    log_every: int = 20
    save_interval: int = 500
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "cuda:0"
    log_dir: str = "logs/supermimic/as2w_piperx"
    resume: str | None = None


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
        self.reward_weights = reward_weights or RewardWeights()
        self.device = torch.device(config.device)
        self.step_dt = float(adapter.step_dt)
        self.wheel_ids = list(adapter.wheel_joint_ids)
        self.joint_limits = adapter.joint_limits.to(self.device)

        self.actor = HistoryActor(
            obs_dim=state_layout.policy_obs_dim,
            action_dim=state_layout.num_actions,
            history_length=config.history_length,
            history_step_dim=state_layout.history_step_dim,
        ).to(self.device)
        self.world_model = WorldModel(
            state_layout.state_dim,
            state_layout.num_actions,
            context_layout.context_dim,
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
        self.state_scales = state_layout.state_scales(self.device)
        self.obs: Any = None
        self.iteration = 0
        self.sim_steps = 0
        self.step_accumulator = 0.0
        self.log_path = os.path.join(config.log_dir, "train_log.csv")
        os.makedirs(config.log_dir, exist_ok=True)

    def learn(self) -> None:
        torch.manual_seed(self.cfg.seed)
        self.obs = self.adapter.reset()
        if self.cfg.resume:
            self.load(self.cfg.resume)

        if self.cfg.warmup_steps > 0:
            self.collect(self.cfg.warmup_steps)

        self._init_log()
        start = time.time()
        last_log = time.time()
        for it in range(self.iteration, self.cfg.iterations):
            lr = self._lr_at(it)
            for opt in (self.opt_actor, self.opt_wm, self.opt_critic):
                _set_lr(opt, lr)

            self.step_accumulator += 1.0 / max(self.cfg.utd, 1e-6)
            steps = int(self.step_accumulator)
            self.step_accumulator -= steps
            self.collect(steps)

            wm_loss, wm_err = self.update_world_model()
            pi_loss = value_loss = imag_reward = survival = float("nan")
            if it >= self.cfg.wm_only_iters:
                pi_loss, value_loss, imag_reward, survival = self.update_policy()

            if (it + 1) % self.cfg.log_every == 0:
                now = time.time()
                fps = self.cfg.log_every / max(now - last_log, 1e-6)
                last_log = now
                self._log_row(it + 1, time.time() - start, wm_loss, wm_err, pi_loss, value_loss, imag_reward, survival, lr, fps)
            if (it + 1) % self.cfg.save_interval == 0 or it + 1 == self.cfg.iterations:
                self.save(os.path.join(self.cfg.log_dir, "last.pt"))
            self.iteration = it + 1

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
            prev_action = self.adapter.prev_action.clone()
            with torch.no_grad():
                action = self.actor(policy_obs, history)
                action = (action + self.cfg.action_noise * torch.randn_like(action)).clamp(-100.0, 100.0)
            next_obs, reward, done, _ = self.adapter.step(action)
            next_state = self.adapter.state()
            self.buffer.add(state, next_state, action, prev_action, context, reward, done, ep_step)

            self.actor.update_normalizers(policy_obs, history)
            self.world_model.update_normalizers(state, action, context, prev_action, next_state)
            self.critic.norm.update(self._critic_input(state, context, prev_action))
            self.sim_steps += self.adapter.num_envs
            self.obs = next_obs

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
            last_errors.append(error[:, -1].detach().mean())
        return float(torch.stack(losses).mean()), float(torch.stack(last_errors).mean())

    def update_policy(self) -> tuple[float, float, float, float]:
        batch = self._policy_batch()
        if batch is None:
            return float("nan"), float("nan"), float("nan"), float("nan")

        state = batch["state"]
        context = batch["context"]
        prev_action = batch["prev_action"]
        history = history_window_from_states(batch["hist_state"], batch["hist_prev_action"], self.state_layout)
        policy_obs = policy_obs_from_state(
            state,
            context,
            prev_action,
            self.state_layout,
            self.context_layout,
            wheel_ids=self.wheel_ids,
        )

        self.world_model.requires_grad_(False)
        self.critic.requires_grad_(False)
        self.world_model.eval()
        self.critic.eval()
        self.actor.train()

        returns = torch.zeros(state.shape[0], device=self.device)
        survival = torch.ones(state.shape[0], device=self.device)
        states, rewards, terms, prev_actions = [], [], [], []
        for t in range(self.cfg.horizon):
            action = self.actor(policy_obs, history.flatten(1)).clamp(-100.0, 100.0)
            next_state = self.world_model(state, action, context, prev_action)
            next_state = sanitize_state(next_state, self.state_layout, self.joint_limits)
            reward = velocity_reward(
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
            )
            term = termination_prob(next_state, self.state_layout)
            returns = returns + (self.cfg.gamma**t) * survival * reward
            survival = survival * (1.0 - term)
            states.append(next_state.detach())
            rewards.append(reward.detach())
            terms.append(term.detach())
            prev_actions.append(prev_action.detach())

            next_step = history_step_from_state(next_state, action, self.state_layout)
            history = torch.cat([history[:, 1:], next_step.unsqueeze(1)], dim=1)
            policy_obs = policy_obs_from_state(
                next_state,
                context,
                action,
                self.state_layout,
                self.context_layout,
                wheel_ids=self.wheel_ids,
            )
            state, prev_action = next_state, action

        with torch.no_grad():
            bootstrap = self.critic(self._critic_input(state, context, prev_action))
        returns = returns + (self.cfg.gamma**self.cfg.horizon) * survival * bootstrap
        actor_loss = -returns.mean()
        self.opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
        self.opt_actor.step()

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
            values = self.critic(self._critic_input(boot_states, boot_context, boot_prev))
            gae = torch.zeros(state_seq.shape[1], device=self.device)
            targets = []
            for t in reversed(range(self.cfg.horizon)):
                delta = reward_seq[t] + self.cfg.gamma * (1.0 - term_seq[t]) * values[t + 1] - values[t]
                gae = delta + self.cfg.gamma * self.cfg.lam * (1.0 - term_seq[t]) * gae
                targets.append(values[t] + gae)
            targets = torch.stack(targets[::-1])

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
        batch = self.buffer.sample_starts(self.cfg.pi_batch * 2, self.cfg.history_length)
        valid = batch["ep_step"] + self.cfg.horizon <= self.adapter.max_episode_length
        if not bool(valid.any()):
            return None
        idx = valid.nonzero(as_tuple=False).squeeze(-1)[: self.cfg.pi_batch]
        return {key: value[idx] for key, value in batch.items()}

    def _critic_input(self, state: torch.Tensor, context: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        return torch.cat([state, context, prev_action], dim=-1)

    def _lr_at(self, it: int) -> float:
        decay = max(self.cfg.iterations, 1)
        return self.cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(it / decay, 1.0))))

    def _init_log(self) -> None:
        if os.path.exists(self.log_path) and os.path.getsize(self.log_path) > 0:
            return
        with open(self.log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "iteration",
                    "wall_s",
                    "sim_steps",
                    "wm_loss",
                    "wm_err8",
                    "pi_loss",
                    "v_loss",
                    "imag_reward",
                    "imag_survival",
                    "lr",
                    "fps",
                ]
            )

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
        with open(self.log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    iteration,
                    f"{wall_s:.3f}",
                    self.sim_steps,
                    f"{wm_loss:.6g}",
                    f"{wm_err:.6g}",
                    f"{pi_loss:.6g}",
                    f"{value_loss:.6g}",
                    f"{imag_reward:.6g}",
                    f"{survival:.6g}",
                    f"{lr:.6g}",
                    f"{fps:.2f}",
                ]
            )
        print(
            f"[supermimic] it {iteration} | wm {wm_loss:.4f} e8 {wm_err:.4f} | "
            f"pi {pi_loss:.3f} v {value_loss:.4f} imag_r {imag_reward:.3f} surv {survival:.3f} | "
            f"{fps:.2f} it/s",
            flush=True,
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        checkpoint = {
            "actor": self.actor.state_dict(),
            "world_model": self.world_model.state_dict(),
            "critic": self.critic.state_dict(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_wm": self.opt_wm.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "iteration": self.iteration,
            "sim_steps": self.sim_steps,
            "config": asdict(self.cfg),
            "state_layout": asdict(self.state_layout),
            "context_layout": asdict(self.context_layout),
        }
        tmp = path + ".tmp"
        torch.save(checkpoint, tmp)
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.world_model.load_state_dict(checkpoint["world_model"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.opt_actor.load_state_dict(checkpoint["opt_actor"])
        self.opt_wm.load_state_dict(checkpoint["opt_wm"])
        self.opt_critic.load_state_dict(checkpoint["opt_critic"])
        self.iteration = int(checkpoint.get("iteration", 0))
        self.sim_steps = int(checkpoint.get("sim_steps", 0))
        print(f"[supermimic] resumed from {path} @ iteration {self.iteration}")

    def export_actor(self, path: str) -> None:
        self.actor.eval()
        example_obs = torch.zeros(1, self.state_layout.policy_obs_dim, device=self.device)
        example_history = torch.zeros(
            1, self.cfg.history_length * self.state_layout.history_step_dim, device=self.device
        )
        traced = torch.jit.trace(self.actor, (example_obs, example_history))
        traced.save(path)
        layout = {
            "policy_obs_dim": self.state_layout.policy_obs_dim,
            "history_length": self.cfg.history_length,
            "history_step_dim": self.state_layout.history_step_dim,
            "action_dim": self.state_layout.num_actions,
        }
        with open(os.path.join(os.path.dirname(path), "actor_layout.json"), "w") as f:
            json.dump(layout, f, indent=2)


__all__ = ["SupermimicTrainer", "TrainConfig"]
