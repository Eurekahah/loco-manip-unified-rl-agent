"""GPU replay buffer for SuperMimic-style transitions.

History windows are reconstructed from stored states and previous actions
instead of storing 10 x 70 floats per transition.  This keeps the buffer small
enough for 4096 environments while preserving the exact deployment history.
"""

from __future__ import annotations

import torch


class ReplayBuffer:
    """Fixed-size ring buffer laid out as ``(time, env)``."""

    def __init__(
        self,
        capacity: int,
        num_envs: int,
        device: str | torch.device,
        state_dim: int,
        action_dim: int,
        context_dim: int,
    ):
        self.capacity = int(capacity)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.ptr = 0
        self.size = 0
        shape = (self.capacity, self.num_envs)
        self.state = torch.zeros(shape + (state_dim,), device=self.device)
        self.next_state = torch.zeros(shape + (state_dim,), device=self.device)
        self.action = torch.zeros(shape + (action_dim,), device=self.device)
        self.teacher_action = torch.zeros(shape + (action_dim,), device=self.device)
        self.teacher_valid = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.prev_action = torch.zeros(shape + (action_dim,), device=self.device)
        self.context = torch.zeros(shape + (context_dim,), device=self.device)
        self.reward = torch.zeros(shape, device=self.device)
        self.done = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.ep_step = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.priority = torch.ones(shape, device=self.device)
        self.archive = torch.zeros(shape, dtype=torch.bool, device=self.device)

    def add(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        context: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        ep_step: torch.Tensor,
        priority: torch.Tensor | None = None,
        teacher_action: torch.Tensor | None = None,
        teacher_valid: torch.Tensor | None = None,
        archive: torch.Tensor | None = None,
    ) -> None:
        self.state[self.ptr] = state
        self.next_state[self.ptr] = next_state
        self.action[self.ptr] = action
        if teacher_action is None:
            self.teacher_action[self.ptr] = 0.0
            self.teacher_valid[self.ptr] = False
        else:
            self.teacher_action[self.ptr] = teacher_action
            self.teacher_valid[self.ptr] = (
                torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                if teacher_valid is None
                else teacher_valid
            )
        self.prev_action[self.ptr] = prev_action
        self.context[self.ptr] = context
        self.reward[self.ptr] = reward
        self.done[self.ptr] = done
        self.ep_step[self.ptr] = ep_step
        if priority is None:
            self.priority[self.ptr] = 1.0
        else:
            self.priority[self.ptr] = priority.clamp_min(0.0)
        if archive is None:
            self.archive[self.ptr] = False
        else:
            self.archive[self.ptr] = archive.bool()
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _rows(self, ages: torch.Tensor) -> torch.Tensor:
        return (self.ptr - self.size + ages) % self.capacity

    @torch.no_grad()
    def mark_wm_errors(
        self,
        ages: torch.Tensor,
        envs: torch.Tensor,
        transition_errors: torch.Tensor,
        quantile: float = 0.9,
    ) -> None:
        """Archive transitions in the high-error tail of a WM batch."""
        ages = ages.reshape(-1).long()
        envs = envs.reshape(-1).long()
        errors = transition_errors.reshape(-1).float()
        if ages.numel() == 0:
            return
        quantile = min(max(float(quantile), 0.0), 1.0)
        threshold = torch.quantile(errors, quantile)
        selected = errors >= threshold
        rows = self._rows(ages[selected])
        self.archive[rows, envs[selected]] = True

    def _sample_window_locations(
        self,
        batch_size: int,
        valid_starts: int,
        source: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if source == "uniform":
            start = torch.randint(
                0, valid_starts, (batch_size,), device=self.device
            )
            env = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
            return start, env

        if source == "priority":
            weights = self.priority[:valid_starts].reshape(-1)
        elif source == "archive":
            weights = self.archive[:valid_starts].reshape(-1).float()
        else:
            raise ValueError(f"unknown replay sampling source={source!r}")
        if weights.numel() == 0 or float(weights.sum()) <= 0.0:
            if source == "archive":
                return self._sample_window_locations(batch_size, valid_starts, "priority")
            return self._sample_window_locations(batch_size, valid_starts, "uniform")
        flat = torch.multinomial(weights, batch_size, replacement=True)
        start = torch.div(flat, self.num_envs, rounding_mode="floor")
        env = flat % self.num_envs
        return start, env

    def sample_windows(
        self,
        batch_size: int,
        window: int,
        sampling: str = "uniform",
        uniform_fraction: float = 0.5,
        priority_fraction: float = 0.25,
        archive_fraction: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        """Sample ``(B, window)`` transitions and a validity mask.

        ``sampling="mixed"`` reserves the configured fraction of batches for
        uniform, low-return/failure-prioritized, and archived high-WM-error
        windows. Unavailable priority/archive sources fall back safely.
        """
        if self.size < 2:
            raise RuntimeError("ReplayBuffer needs at least two transitions")
        window = max(1, min(int(window), self.size - 1))
        valid_starts = self.size - window
        if sampling == "uniform":
            start, env = self._sample_window_locations(
                batch_size, valid_starts, "uniform"
            )
        elif sampling == "mixed":
            fractions = torch.tensor(
                [uniform_fraction, priority_fraction, archive_fraction],
                dtype=torch.float32,
            ).clamp_min(0.0)
            if float(fractions.sum()) <= 0.0:
                raise ValueError("mixed replay sampling fractions must sum to > 0")
            fractions = fractions / fractions.sum()
            counts = torch.floor(fractions * batch_size).long().tolist()
            counts[0] += batch_size - sum(counts)
            parts = [
                self._sample_window_locations(count, valid_starts, source)
                for source, count in zip(
                    ("uniform", "priority", "archive"), counts, strict=True
                )
                if count > 0
            ]
            start = torch.cat([part[0] for part in parts], dim=0)
            env = torch.cat([part[1] for part in parts], dim=0)
        else:
            raise ValueError(f"unknown replay sampling mode={sampling!r}")
        ages = start[:, None] + torch.arange(window, device=self.device)
        rows = self._rows(ages)
        envs = env[:, None].expand_as(rows)
        out = {
            "state": self.state[rows, envs],
            "next_state": self.next_state[rows, envs],
            "action": self.action[rows, envs],
            "prev_action": self.prev_action[rows, envs],
            "context": self.context[rows, envs],
            "reward": self.reward[rows, envs],
            "done": self.done[rows, envs],
            "window_age": ages,
            "env": envs,
        }
        # A transition that ends the episode stores the post-reset next state, so it
        # cannot be learned. Mask it and every later step of the unrolled window.
        done = out["done"].float()
        out["mask"] = torch.cumprod(1.0 - done, dim=1)
        return out

    def sample_starts(
        self,
        batch_size: int,
        history_length: int,
        prioritized: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Sample imagination starts and their deployment-history windows."""
        if self.size < 1:
            raise RuntimeError("ReplayBuffer is empty")
        if prioritized:
            weights = self.priority[: self.size].reshape(-1)
            flat = torch.multinomial(weights, batch_size, replacement=True)
            age = torch.div(flat, self.num_envs, rounding_mode="floor")
            env = flat % self.num_envs
        else:
            age = torch.randint(0, self.size, (batch_size,), device=self.device)
            env = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        row = self._rows(age)
        ep_step = self.ep_step[row, env].long()

        back = torch.arange(history_length - 1, -1, -1, device=self.device)
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, age.unsqueeze(-1))
        hist_rows = self._rows(age.unsqueeze(-1) - back)
        hist_envs = env.unsqueeze(-1).expand_as(hist_rows)

        return {
            "state": self.state[row, env],
            "prev_action": self.prev_action[row, env],
            "context": self.context[row, env],
            "teacher_action": self.teacher_action[row, env],
            "teacher_valid": self.teacher_valid[row, env],
            "ep_step": ep_step,
            "hist_state": self.state[hist_rows, hist_envs],
            "hist_prev_action": self.prev_action[hist_rows, hist_envs],
            "hist_context": self.context[hist_rows, hist_envs],
        }


__all__ = ["ReplayBuffer"]
