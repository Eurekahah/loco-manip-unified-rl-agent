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

from .gencoord import apply_gencoord_prediction


def joint_limit_action_bounds(
    joint_limits: torch.Tensor,
    leg_joint_ids: list[int],
    leg_action_ids: list[int],
    num_actions: int,
    action_scale: torch.Tensor,
    action_limit: float,
    safety_margin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw-action bounds that keep leg position targets inside safe limits.

    ``joint_limits`` and the action offset are both expressed relative to the
    default pose, so the raw action bound is simply the safe relative joint
    angle divided by the action scale.
    """
    if len(leg_joint_ids) != len(leg_action_ids):
        raise ValueError("leg joint/action id lists must have equal length")
    lower = torch.full(
        (num_actions,),
        -float(action_limit),
        dtype=action_scale.dtype,
        device=action_scale.device,
    )
    upper = -lower
    margin = float(safety_margin)
    if margin < 0.0:
        raise ValueError("safety_margin must be non-negative")
    for joint_id, action_id in zip(
        leg_joint_ids, leg_action_ids, strict=True
    ):
        scale = action_scale[action_id]
        if not bool(torch.isfinite(scale)) or float(scale) <= 0.0:
            raise ValueError(f"action scale must be positive, got {scale}")
        safe_lower = joint_limits[joint_id, 0] + margin
        safe_upper = joint_limits[joint_id, 1] - margin
        if safe_upper < safe_lower:
            raise ValueError(
                "safety margin exceeds joint range for joint "
                f"{joint_id}: {joint_limits[joint_id].tolist()}"
            )
        lower[action_id] = (
            safe_lower / scale
        ).clamp(-float(action_limit), float(action_limit))
        upper[action_id] = (
            safe_upper / scale
        ).clamp(-float(action_limit), float(action_limit))
    return lower, upper


def smooth_clamp(
    action: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    softness: float,
) -> torch.Tensor:
    """Differentiable approximation of ``clamp(action, lower, upper)``.

    Outside the interval the softplus tails approach a hard clamp; at the
    boundary the derivative is approximately one half. ``softness`` is in raw
    action units.
    """
    if softness <= 0.0:
        return torch.maximum(torch.minimum(action, upper), lower)
    clamped_upper = action - torch.nn.functional.softplus(
        (action - upper) / softness
    ) * softness
    return lower + torch.nn.functional.softplus(
        (clamped_upper - lower) / softness
    ) * softness


def causal_action_filter(
    action: torch.Tensor,
    previous_action: torch.Tensor,
    alpha: float | torch.Tensor,
) -> torch.Tensor:
    """First-order causal low-pass filter over executed actions.

    ``alpha=1`` is identity; smaller values blend more of the previously
    executed action.
    """
    if isinstance(alpha, torch.Tensor):
        if not bool(((alpha > 0.0) & (alpha <= 1.0)).all()):
            raise ValueError("action filter alpha tensor values must be in (0, 1]")
    else:
        alpha = float(alpha)
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"action filter alpha must be in (0, 1], got {alpha}")
    if not isinstance(alpha, torch.Tensor) and alpha == 1.0:
        return action
    return alpha * action + (1.0 - alpha) * previous_action


def action_filter_alpha_vector(
    num_actions: int,
    leg_alpha: float,
    wheel_alpha: float | None,
    wheel_action_ids: list[int],
    device: torch.device | str,
) -> torch.Tensor:
    """Per-action filter alpha with an optional wheel override."""
    alpha = torch.full(
        (num_actions,),
        float(leg_alpha),
        dtype=torch.float32,
        device=device,
    )
    if wheel_alpha is not None:
        alpha[list(wheel_action_ids)] = float(wheel_alpha)
    if not bool(((alpha > 0.0) & (alpha <= 1.0)).all()):
        raise ValueError("action filter alpha values must be in (0, 1]")
    return alpha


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


class OfficialEmpiricalNorm(nn.Module):
    """Empirical normalizer matching official rsl_rl semantics.

    Official SuperMimic uses ``(x - mean) / (std + eps)`` and updates a
    population variance with a running count.  The legacy ``RunningNorm`` is
    retained unchanged for compatibility with W1-W13 checkpoints.
    """

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.eps = float(eps)
        self.register_buffer("_mean", torch.zeros(1, dim))
        self.register_buffer("_var", torch.ones(1, dim))
        self.register_buffer("_std", torch.ones(1, dim))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        count_x = x.shape[0]
        if count_x == 0:
            return
        count_total = self.count + count_x
        rate = count_x / count_total
        var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
        mean_x = torch.mean(x, dim=0, keepdim=True)
        delta_mean = mean_x - self._mean
        self._mean.add_(rate * delta_mean)
        self._var.add_(
            rate
            * (
                var_x
                - self._var
                + delta_mean * (mean_x - self._mean)
            )
        )
        self._std.copy_(torch.sqrt(self._var.clamp_min(0.0)))
        self.count.add_(count_x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + self.eps)


class WorldModel(nn.Module):
    """Differentiable dynamics with optional semi-implicit position integration.

    The unstructured model predicts the full residual ``s_{t+1} - s_t``.
    Legacy structured mode predicts full-state velocity increments and
    corrections. The velocity22 mode predicts only 22 velocity deltas plus an
    independent 18-D reward auxiliary, then integrates the remaining
    kinematically derived channels.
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
        prediction_mode: str = "full",
        leg_joint_ids: list[int] | None = None,
        wheel_joint_ids: list[int] | None = None,
        input_mode: str = "legacy_context_67",
        representation_mode: str = "compact_velocity22",
        substep_coeff: float = 0.625,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.context_dim = context_dim
        self.representation_mode = str(representation_mode)
        if self.representation_mode not in {
            "compact_velocity22",
            "official_gencoord",
        }:
            raise ValueError(
                f"unknown WM representation_mode={self.representation_mode!r}"
            )
        self.official_gencoord = (
            self.representation_mode == "official_gencoord"
        )
        self.input_mode = str(input_mode)
        if self.input_mode not in {
            "legacy_context_67",
            "official_dynamics_54",
        }:
            raise ValueError(
                f"unknown WM input_mode={self.input_mode!r}; expected "
                "'legacy_context_67' or 'official_dynamics_54'"
            )
        if self.official_gencoord and self.input_mode != "official_dynamics_54":
            raise ValueError(
                "official_gencoord requires official_dynamics_54 input"
            )
        self.uses_prev_action = self.input_mode == "legacy_context_67"
        self.structured = bool(structured)
        self.prediction_mode = str(prediction_mode)
        self.step_dt = float(step_dt)
        self.substep_coeff = float(substep_coeff)
        self.reward_aux_dim = int(reward_aux_dim)
        if self.official_gencoord:
            if self.prediction_mode != "gencoord":
                raise ValueError(
                    "official_gencoord requires prediction_mode='gencoord'"
                )
            if self.reward_aux_dim != 0:
                raise ValueError(
                    "official_gencoord requires reward_aux_dim=0"
                )
        elif self.prediction_mode == "gencoord":
            raise ValueError(
                "gencoord prediction requires representation_mode="
                "'official_gencoord'"
            )
        if self.prediction_mode not in {
            "full",
            "velocity22",
            "core22_noaux",
            "gencoord",
        }:
            raise ValueError(
                f"unknown WM prediction_mode={self.prediction_mode!r}; "
                "expected 'full', 'velocity22', 'core22_noaux', or 'gencoord'"
            )
        velocity_mode = self.prediction_mode in {
            "velocity22",
            "core22_noaux",
        }
        if velocity_mode and not self.structured:
            raise ValueError(
                f"{self.prediction_mode} prediction requires structured=True"
            )
        if self.prediction_mode == "core22_noaux" and self.reward_aux_dim != 0:
            raise ValueError("core22_noaux requires reward_aux_dim=0")
        if self.input_mode == "official_dynamics_54" and self.reward_aux_dim != 0:
            raise ValueError(
                "official_dynamics_54 requires physical-only state "
                "(reward_aux_dim=0)"
            )
        self.register_buffer(
            "action_scale",
            torch.ones(action_dim) if action_scale is None else action_scale.clone(),
        )
        self.register_buffer(
            "action_offset",
            torch.zeros(action_dim) if action_offset is None else action_offset.clone(),
        )
        if joint_pos_mask is None:
            if self.official_gencoord:
                joint_pos_mask = torch.ones(max(state_dim - 17, 0) // 2)
            else:
                joint_pos_mask = torch.ones(max(state_dim - 10, 0) // 2)
        self.register_buffer(
            "joint_pos_mask",
            joint_pos_mask.float().reshape(-1).clone(),
            persistent=False,
        )
        self.num_joints = int(self.joint_pos_mask.numel())
        if self.official_gencoord:
            self.rep_state_dim = 10 + 2 * self.num_joints
            self.core_prediction_dim = 6 + self.num_joints
            self.aux_prediction_dim = 0
            self.register_buffer(
                "leg_joint_ids",
                torch.as_tensor(
                    leg_joint_ids or [],
                    dtype=torch.long,
                ),
                persistent=False,
            )
            self.register_buffer(
                "wheel_joint_ids",
                torch.as_tensor(
                    wheel_joint_ids or [],
                    dtype=torch.long,
                ),
                persistent=False,
            )
            self.state_norm = OfficialEmpiricalNorm(self.rep_state_dim)
            self.action_norm = OfficialEmpiricalNorm(action_dim)
            self.context_norm = None
            self.target_norm = None
            self.wm_input_dim = (
                self.rep_state_dim + action_dim + context_dim
            )
        elif velocity_mode:
            if reward_aux_dim not in {0, 18}:
                raise ValueError(
                    "velocity22 prediction requires reward_aux_dim=0 or 18, "
                    f"got {reward_aux_dim}"
                )
            if leg_joint_ids is None or len(leg_joint_ids) != 12:
                raise ValueError("velocity22 prediction requires exactly 12 leg_joint_ids")
            if wheel_joint_ids is None or len(wheel_joint_ids) != 4:
                raise ValueError("velocity22 prediction requires exactly 4 wheel_joint_ids")
            self.register_buffer(
                "leg_joint_ids",
                torch.as_tensor(leg_joint_ids, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "wheel_joint_ids",
                torch.as_tensor(wheel_joint_ids, dtype=torch.long),
                persistent=False,
            )
            self.core_prediction_dim = 22
            self.aux_prediction_dim = reward_aux_dim
            self.state_norm = RunningNorm(state_dim)
            self.action_norm = RunningNorm(action_dim)
            self.context_norm = RunningNorm(context_dim)
            self.target_norm = RunningNorm(22 + reward_aux_dim, eps=1e-4)
        else:
            self.state_norm = RunningNorm(state_dim)
            self.action_norm = RunningNorm(action_dim)
            self.context_norm = RunningNorm(context_dim)
            self.register_buffer(
                "leg_joint_ids",
                torch.arange(self.num_joints, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "wheel_joint_ids",
                torch.empty(0, dtype=torch.long),
                persistent=False,
            )
            self.core_prediction_dim = state_dim
            self.aux_prediction_dim = 0
            self.target_norm = RunningNorm(state_dim, eps=1e-4)
        self.prediction_dim = (
            self.core_prediction_dim + self.aux_prediction_dim
        )
        act = nn.GELU if activation.lower() == "gelu" else nn.SiLU
        if not self.official_gencoord:
            self.wm_input_dim = (
                state_dim
                + (2 * action_dim if self.uses_prev_action else action_dim)
                + context_dim
            )
        self.net = normed_mlp(
            self.wm_input_dim,
            hidden,
            self.prediction_dim,
            act=act,
        )
        if not self.official_gencoord:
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
        """Target in the model's prediction space.

        In velocity22 mode this is ``[Δv, Δω, Δleg_v, Δwheel_v, aux]``.
        In the legacy full mode it is the full structured residual.
        """
        if self.prediction_mode in {"velocity22", "core22_noaux"}:
            return self.target_prediction(state, next_state)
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

    def target_core_delta(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
    ) -> torch.Tensor:
        """Return the velocity-level target used by the 22-D core head."""
        current = self._split_state(state)
        nxt = self._split_state(next_state)
        return torch.cat(
            [
                nxt[0] - current[0],
                nxt[1] - current[1],
                nxt[4].index_select(-1, self.leg_joint_ids)
                - current[4].index_select(-1, self.leg_joint_ids),
                nxt[4].index_select(-1, self.wheel_joint_ids)
                - current[4].index_select(-1, self.wheel_joint_ids),
            ],
            dim=-1,
        )

    def target_prediction(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
    ) -> torch.Tensor:
        """Return the direct network target for the configured WM mode."""
        if self.prediction_mode == "full":
            return self._target_delta(state, next_state)
        if self.reward_aux_dim == 0:
            return self.target_core_delta(state, next_state)
        aux = next_state[
            ...,
            10 + 2 * self.num_joints : 10 + 2 * self.num_joints
            + self.reward_aux_dim,
        ]
        return torch.cat(
            [self.target_core_delta(state, next_state), aux],
            dim=-1,
        )

    def split_prediction(self, prediction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split the network output into core dynamics and auxiliary slices."""
        if self.prediction_mode == "full" or self.official_gencoord:
            return prediction, prediction.new_empty((*prediction.shape[:-1], 0))
        return (
            prediction[..., : self.core_prediction_dim],
            prediction[..., self.core_prediction_dim :],
        )

    def _gencoord_model_state(self, state: torch.Tensor) -> torch.Tensor:
        rep_state = state[..., 7 : 7 + self.rep_state_dim]
        joint_end = 10 + self.num_joints
        return torch.cat(
            [
                rep_state[..., :10],
                rep_state[..., 10:joint_end] * self.joint_pos_mask,
                rep_state[..., joint_end:],
            ],
            dim=-1,
        )

    def predict_delta(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        prev_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if context.shape[-1] != self.context_dim:
            raise ValueError(
                f"WM context width mismatch: got {context.shape[-1]}, "
                f"expected {self.context_dim}"
            )
        if self.official_gencoord:
            if state.shape[-1] != self.state_dim:
                raise ValueError(
                    f"GenCoord state width mismatch: got {state.shape[-1]}, "
                    f"expected {self.state_dim}"
                )
            rep_state = self._gencoord_model_state(state)
            x = torch.cat(
                [
                    self.state_norm(rep_state),
                    self.action_norm(self.proc(action)),
                    context,
                ],
                dim=-1,
            )
            if x.shape[-1] != self.wm_input_dim:
                raise ValueError(
                    f"WM input width mismatch: got {x.shape[-1]}, "
                    f"expected {self.wm_input_dim}"
                )
            # Official Dynamics has no target normalizer: the network directly
            # predicts [dv_b, dw_b, dvj].
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=x.is_cuda,
            ):
                return self.net(x).float()
        inputs = [
            self.state_norm(state),
            self.action_norm(self.proc(action)),
            self.context_norm(context),
        ]
        if self.uses_prev_action:
            if prev_action is None:
                raise ValueError(
                    "legacy_context_67 world model requires prev_action"
                )
            inputs.append(self.action_norm(self.proc(prev_action)))
        x = torch.cat(inputs, dim=-1)
        if x.shape[-1] != self.wm_input_dim:
            raise ValueError(
                f"WM input width mismatch: got {x.shape[-1]}, "
                f"expected {self.wm_input_dim}"
            )
        delta = self.net(x) * self.target_norm.std() + self.target_norm.mean
        return delta

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        prev_action: torch.Tensor | None = None,
        *,
        return_prediction: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        delta = self.predict_delta(state, action, context, prev_action)
        if self.official_gencoord:
            next_state = apply_gencoord_prediction(
                state,
                delta,
                self.num_joints,
                self.step_dt,
                self.substep_coeff,
                self.joint_pos_mask,
            )
            if return_prediction:
                return next_state, delta
            return next_state
        if not self.structured:
            next_state = state + delta
            if return_prediction:
                return next_state, delta
            return next_state
        if self.prediction_mode in {"velocity22", "core22_noaux"}:
            next_state = self._apply_velocity_prediction(state, delta)
            if return_prediction:
                return next_state, delta
            return next_state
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
        if return_prediction:
            return next_state, delta
        return next_state

    def _apply_velocity_prediction(
        self,
        state: torch.Tensor,
        prediction: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate the 22-D core prediction while preserving the 76-D state.

        Leg positions integrate from leg velocities. Projected gravity and body
        height integrate from angular/linear velocity. Arm, gripper, and wheel
        positions are not predicted. The 18-D auxiliary slice is emitted
        directly from its independent output slice.
        """
        core, aux_prediction = self.split_prediction(prediction)
        lin_vel, ang_vel, gravity, joint_pos, joint_vel, body_height, _ = (
            self._split_state(state)
        )
        dt = self.step_dt
        old_weight = 0.375
        new_weight = 0.625

        next_lin_vel = lin_vel + core[..., 0:3]
        next_ang_vel = ang_vel + core[..., 3:6]
        next_leg_vel = (
            joint_vel.index_select(-1, self.leg_joint_ids)
            + core[..., 6:18]
        )
        next_wheel_vel = (
            joint_vel.index_select(-1, self.wheel_joint_ids)
            + core[..., 18:22]
        )
        next_joint_vel = joint_vel.clone()
        next_joint_vel[..., self.leg_joint_ids] = next_leg_vel
        next_joint_vel[..., self.wheel_joint_ids] = next_wheel_vel

        next_joint_pos = joint_pos.clone()
        next_joint_pos[..., self.leg_joint_ids] = (
            joint_pos.index_select(-1, self.leg_joint_ids)
            + dt
            * (
                old_weight * joint_vel.index_select(-1, self.leg_joint_ids)
                + new_weight * next_leg_vel
            )
        )
        next_joint_pos[..., self.wheel_joint_ids] = 0.0

        blended_ang_vel = old_weight * ang_vel + new_weight * next_ang_vel
        next_gravity = (
            gravity
            - torch.cross(blended_ang_vel, gravity, dim=-1) * dt
        )
        next_gravity = next_gravity / next_gravity.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        next_height = body_height + dt * (
            old_weight * lin_vel[..., 2:3]
            + new_weight * next_lin_vel[..., 2:3]
        )
        return torch.cat(
            [
                next_lin_vel,
                next_ang_vel,
                next_gravity,
                next_joint_pos,
                next_joint_vel,
                next_height,
                aux_prediction,
            ],
            dim=-1,
        )

    def proc(self, action: torch.Tensor) -> torch.Tensor:
        """Map raw policy actions to actuator targets before normalization."""
        return action * self.action_scale + self.action_offset

    @torch.no_grad()
    def update_normalizers(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        prev_action: torch.Tensor | None,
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
            if prev_action is not None:
                prev_action = prev_action.reshape(
                    -1, prev_action.shape[-1]
                )[valid]
            next_state = next_state.reshape(-1, next_state.shape[-1])[valid]
        if self.official_gencoord:
            # Official Dynamics normalizes only the representation state and
            # processed action. SimContext is already normalized by its known
            # DR ranges, and there is no target normalizer.
            rep_state = self._gencoord_model_state(state)
            self.state_norm.update(rep_state)
            self.action_norm.update(self.proc(action))
            return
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
        action_lower: torch.Tensor | None = None,
        action_upper: torch.Tensor | None = None,
        action_projection: str = "none",
        action_projection_softness: float = 0.05,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.history_length = history_length
        self.history_step_dim = history_step_dim
        self.goal_length = int(goal_length)
        self.goal_dim = int(goal_dim)
        self.action_limit = float(action_limit)
        self.action_projection = str(action_projection)
        self.action_projection_softness = float(action_projection_softness)
        if self.action_projection not in {"none", "clamp", "smooth"}:
            raise ValueError(
                f"unknown action_projection={self.action_projection!r}"
            )
        if (action_lower is None) != (action_upper is None):
            raise ValueError("action_lower and action_upper must be provided together")
        if self.action_projection != "none" and action_lower is None:
            raise ValueError(
                "action projection requires action_lower and action_upper"
            )
        if action_lower is not None:
            if action_lower.numel() != action_dim or action_upper.numel() != action_dim:
                raise ValueError("action projection bounds must match action_dim")
            self.register_buffer(
                "action_lower",
                action_lower.float().clone(),
                persistent=False,
            )
            self.register_buffer(
                "action_upper",
                action_upper.float().clone(),
                persistent=False,
            )
        else:
            self.action_lower = None
            self.action_upper = None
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
        bounded, _ = self.forward_with_raw(policy_obs, history, goal)
        return bounded

    def forward_with_raw(
        self,
        policy_obs: torch.Tensor,
        history: torch.Tensor,
        goal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the projected action and the action before projection."""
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
        action = action.clamp(-self.action_limit, self.action_limit)
        raw_action = action
        if self.action_projection == "none" or self.action_lower is None:
            return action, raw_action
        if self.action_projection == "smooth":
            projected = smooth_clamp(
                action,
                self.action_lower,
                self.action_upper,
                self.action_projection_softness,
            )
        else:
            projected = torch.maximum(
                torch.minimum(action, self.action_upper), self.action_lower
            )
        return projected, raw_action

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


__all__ = [
    "Critic",
    "HistoryActor",
    "OfficialEmpiricalNorm",
    "RunningNorm",
    "WorldModel",
    "action_filter_alpha_vector",
    "causal_action_filter",
    "joint_limit_action_bounds",
    "mlp",
    "smooth_clamp",
]
