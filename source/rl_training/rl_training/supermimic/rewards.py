"""Differentiable rewards for the AS2W-PiperX SuperMimic experiments.

The PPO-aligned mode mirrors the active H85D435 reward terms with the same
weights.  Terms that require physics-only quantities use reward auxiliaries
collected with every state (leg torques and wheel/non-wheel contacts), so the
world model learns them instead of adding replacement gait-shaping rewards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .state import ContextLayout, StateLayout, pitch_from_gravity, roll_from_gravity


@dataclass(frozen=True)
class RewardWeights:
    track_lin_vel: float = 2.0
    track_ang_vel: float = 1.0
    upward: float = 0.08
    feet_contact_without_cmd: float = 0.1
    body_height: float = 0.001
    body_pitch: float = 0.001
    body_roll: float = 0.001
    stand_still_vel: float = -0.2
    stand_still_wheel_vel: float = -5e-5
    hip_joint_pos: float = -0.4
    thigh_joint_pos: float = -0.1
    calf_joint_pos: float = -0.1
    joint_mirror: float = -0.03
    action_rate: float = -0.01
    leg_torque: float = -2.5e-5
    leg_acc: float = -2e-7
    wheel_acc: float = -1e-7
    leg_power: float = -2e-5
    joint_pos_limits: float = -5.0
    undesired_contacts: float = -1.0
    base_contacts: float = -3.0
    wheel_contact_forces: float = -1.5e-4
    terminated: float = -5.0

    # Legacy aliases retained for the previous nine-term reward.
    joint_pos: float = -0.1
    joint_acc: float = -2e-7

    def max_step_reward(self, step_dt: float) -> float:
        """A conservative per-step return ceiling for critic bootstrapping."""
        return step_dt * (
            self.track_lin_vel
            + self.track_ang_vel
            + self.upward
            + max(self.body_height + self.body_pitch + self.body_roll, 0.0)
            + 4.0 * max(self.feet_contact_without_cmd, 0.0)
        )


def _track_lin_vel(command: torch.Tensor, lin_vel: torch.Tensor) -> torch.Tensor:
    error = (command[..., :2] - lin_vel[..., :2]).square().sum(dim=-1)
    return 0.5 * torch.exp(-error / 2.0) + 0.5 * torch.exp(-error / 0.1)


def _track_lin_vel_ppo(command: torch.Tensor, lin_vel: torch.Tensor) -> torch.Tensor:
    """AS2W PPO uses the same double-exponential kernel as the real task."""
    error = (command[..., :2] - lin_vel[..., :2]).square().sum(dim=-1)
    return 0.5 * torch.exp(-error / 2.0) + 0.5 * torch.exp(-error / 0.1)


def _track_ang_vel(command: torch.Tensor, ang_vel: torch.Tensor) -> torch.Tensor:
    error = (command[..., 2] - ang_vel[..., 2]).square()
    return torch.exp(-error / 0.2)


def joint_limit_overruns(
    next_state: torch.Tensor,
    layout: StateLayout,
    leg_ids: Sequence[int],
    joint_limits: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Raw leg joint-limit overruns before any rollout-state clamp."""
    leg_index = torch.as_tensor(
        list(leg_ids), device=next_state.device, dtype=torch.long
    )
    raw_leg_q = layout.split(next_state)["joint_pos"].index_select(-1, leg_index)
    limits = joint_limits.to(device=next_state.device).index_select(0, leg_index)
    lower = (limits[:, 0].unsqueeze(0) - raw_leg_q).clamp_min(0.0)
    upper = (raw_leg_q - limits[:, 1].unsqueeze(0)).clamp_min(0.0)
    overrun = lower + upper
    return {
        "raw_leg_q": raw_leg_q,
        "lower": lower,
        "upper": upper,
        "overrun": overrun,
        "overrun_fraction": overrun.gt(0.0).any(dim=-1).float(),
    }


def support_contact_penalty(
    next_state: torch.Tensor,
    layout: StateLayout,
    command: torch.Tensor,
    target_contacts: float = 2.0,
    softness: float = 2.0,
    active_command_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize missing multi-wheel support when a nonzero command is active.

    Uses the differentiable wheel-force auxiliary slice. Returns a non-negative
    per-sample quantity; the caller applies the negative reward weight.
    """
    if layout.reward_aux_dim == 0:
        raise ValueError("support-contact penalty requires reward auxiliaries")
    forces = layout.split(next_state)["reward_aux"][..., 12:16]
    soft_count = torch.sigmoid((forces - 1.0) / max(float(softness), 1e-6)).sum(
        dim=-1
    )
    active = (
        command.abs().amax(dim=-1) > float(active_command_threshold)
    ).to(forces.dtype)
    missing = (float(target_contacts) - soft_count).clamp_min(0.0)
    return missing.square() * active


def analytic_leg_pd_torque(
    action: torch.Tensor,
    next_state: torch.Tensor,
    layout: StateLayout,
    leg_action_ids: Sequence[int],
    leg_joint_ids: Sequence[int],
    leg_action_scale: torch.Tensor,
    stiffness: float = 250.0,
    damping: float = 6.0,
) -> torch.Tensor:
    """Analytic leg PD torque from policy actions and the predicted state.

    The leg actions are joint-position offsets around the default pose. Since
    ``layout.joint_pos`` is also relative to that default pose, the default
    cancels in ``target - q``. This supplies an accurate differentiable energy
    signal instead of asking the world-model auxiliary head to supply one.
    """
    if len(leg_action_ids) != len(leg_joint_ids):
        raise ValueError("leg action and joint id lists must have equal length")
    action_ids = torch.as_tensor(
        list(leg_action_ids), device=action.device, dtype=torch.long
    )
    joint_ids = torch.as_tensor(
        list(leg_joint_ids), device=next_state.device, dtype=torch.long
    )
    if leg_action_scale.numel() != len(leg_action_ids):
        raise ValueError(
            "leg_action_scale must contain one value per leg action: "
            f"{leg_action_scale.numel()} != {len(leg_action_ids)}"
        )
    scale = leg_action_scale.to(device=action.device, dtype=action.dtype)
    target_delta = action.index_select(-1, action_ids) * scale
    joint_pos = next_state[..., layout.joint_pos].index_select(-1, joint_ids)
    joint_vel = next_state[..., layout.joint_vel].index_select(-1, joint_ids)
    return stiffness * (target_delta - joint_pos) - damping * joint_vel


def attitude_stability_penalty(
    next_state: torch.Tensor,
    layout: StateLayout,
    angular_velocity_weight: float = 0.02,
) -> torch.Tensor:
    """Differentiable pitch/roll and roll-pitch-rate cost for imagined states."""
    s = layout.split(next_state)
    pitch = pitch_from_gravity(s["gravity"])
    roll = roll_from_gravity(s["gravity"])
    angular_velocity = s["ang_vel"][..., :2].square().sum(dim=-1)
    return (
        pitch.square()
        + roll.square()
        + float(angular_velocity_weight) * angular_velocity
    )


def termination_prob(
    state: torch.Tensor,
    layout: StateLayout,
    tilt_limit: float = 0.8,
    min_height: float = 0.28,
    softness: float = 0.05,
) -> torch.Tensor:
    """Soft termination probability for imagined rollouts."""
    s = layout.split(state)
    gravity = s["gravity"]
    tilt = torch.atan2(
        torch.linalg.vector_norm(gravity[..., :2], dim=-1),
        -gravity[..., 2],
    )
    p_tilt = torch.sigmoid((tilt - tilt_limit) / softness)
    p_height = torch.sigmoid((min_height - s["body_height"].squeeze(-1)) / softness)
    return (p_tilt + p_height).clamp(0.0, 1.0)


def _pose_gate(
    command: torch.Tensor,
    body_pose: torch.Tensor,
    lin_vel: torch.Tensor,
    default_height: float = 0.4466,
    pose_threshold: float = 0.05,
    command_threshold: float = 0.1,
    velocity_threshold: float = 0.5,
) -> torch.Tensor:
    default_pose = command.new_tensor([default_height, 0.0, 0.0])
    pose_is_default = (body_pose - default_pose).norm(dim=-1) < pose_threshold
    truly_still = (
        (command.norm(dim=-1) < command_threshold)
        & (lin_vel[..., :2].norm(dim=-1) < velocity_threshold)
        & pose_is_default
    )
    return torch.where(
        truly_still,
        torch.full_like(truly_still, 5.0, dtype=command.dtype),
        torch.ones_like(truly_still, dtype=command.dtype),
    )


def _ppo_reward_components(
    state: torch.Tensor,
    next_state: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    context: torch.Tensor,
    layout: StateLayout,
    context_layout: ContextLayout,
    weights: RewardWeights,
    step_dt: float,
    wheel_ids: Sequence[int] | None,
    leg_ids: Sequence[int] | None,
    joint_limits: torch.Tensor | None,
    include_body_pose_tracking: bool = True,
    leg_torque_override: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if layout.reward_aux_dim == 0:
        raise ValueError("PPO-aligned reward requires reward auxiliary state")
    if leg_ids is None or len(leg_ids) != 12:
        raise ValueError("PPO-aligned reward requires exactly 12 leg joint ids")

    current = layout.split(state)
    nxt = layout.split(next_state)
    command = context[..., context_layout.command]
    body_pose = context[..., context_layout.body_pose]
    low_cmd = (command.norm(dim=-1) < 0.5).float()
    default_pose_gate = _pose_gate(
        command,
        body_pose,
        nxt["lin_vel"],
    )

    track_lin = _track_lin_vel_ppo(command, nxt["lin_vel"])
    track_ang = _track_ang_vel(command, nxt["ang_vel"])
    height = torch.exp(
        -(nxt["body_height"].squeeze(-1) - body_pose[..., 0]).square()
        / (2.0 * 0.04**2)
    )
    pitch = torch.exp(
        -(pitch_from_gravity(nxt["gravity"]) - body_pose[..., 1]).square()
        / (2.0 * 0.05**2)
    )
    roll = torch.exp(
        -(roll_from_gravity(nxt["gravity"]) - body_pose[..., 2]).square()
        / (2.0 * 0.04**2)
    )

    stand_lin = (command[..., :2].norm(dim=-1) < 0.1).float()
    stand_yaw = (command[..., 2].abs() < 0.1).float()
    stand_vel = (
        nxt["lin_vel"][..., :2].square().sum(dim=-1) * stand_lin
        + nxt["ang_vel"][..., 2].square() * stand_yaw
    )
    wheel_slice = list(wheel_ids or [])
    stand_wheel = (
        nxt["joint_vel"][..., wheel_slice].square().sum(dim=-1) * stand_lin
        if wheel_slice
        else torch.zeros_like(stand_vel)
    )

    leg_index = torch.as_tensor(list(leg_ids), device=state.device, dtype=torch.long)
    leg_pos = nxt["joint_pos"].index_select(-1, leg_index)
    leg_vel = nxt["joint_vel"].index_select(-1, leg_index)
    hip = leg_pos[:, [0, 3, 6, 9]]
    thigh = leg_pos[:, [1, 4, 7, 10]]
    calf = leg_pos[:, [2, 5, 8, 11]]
    hip_pen = hip.norm(dim=-1) * default_pose_gate
    thigh_pen = thigh.norm(dim=-1) * default_pose_gate
    calf_pen = calf.norm(dim=-1) * default_pose_gate

    # PPO mirror pairs are FL<->FR and RL<->RR; hip has the opposite sign.
    left = leg_pos[:, [0, 1, 2]]
    right = leg_pos[:, [3, 4, 5]]
    rear_left = leg_pos[:, [6, 7, 8]]
    rear_right = leg_pos[:, [9, 10, 11]]
    signs = leg_pos.new_tensor([-1.0, 1.0, 1.0])
    mirror = (
        (left - signs * right).square().sum(dim=-1)
        + (rear_left - signs * rear_right).square().sum(dim=-1)
    ) / 2.0
    mirror = (
        mirror
        * torch.clamp(-nxt["gravity"][..., 2], 0.0, 0.7)
        / 0.7
    )

    leg_acc = ((leg_vel - current["joint_vel"].index_select(-1, leg_index)) / step_dt).square().sum(dim=-1)
    wheel_acc = (
        (
            nxt["joint_vel"][..., wheel_slice]
            - current["joint_vel"][..., wheel_slice]
        )
        / step_dt
    ).square().sum(dim=-1)

    aux = nxt["reward_aux"]
    torque = aux[..., :12]
    if leg_torque_override is not None:
        if leg_torque_override.shape != torque.shape:
            raise ValueError(
                "leg_torque_override must match the 12-D leg torque slice: "
                f"{tuple(leg_torque_override.shape)} != {tuple(torque.shape)}"
            )
        torque = leg_torque_override
    wheel_force = aux[..., 12:16]
    undesired = aux[..., 16]
    base_contact = aux[..., 17]
    leg_power = (torque * leg_vel).abs().sum(dim=-1)

    prev_aux = current["reward_aux"]
    prev_contact = torch.sigmoid((prev_aux[..., 12:16] - 1.0) / 2.0)
    next_contact = torch.sigmoid((wheel_force - 1.0) / 2.0)
    first_contact = (next_contact * (1.0 - prev_contact)).sum(dim=-1)

    limits_penalty = torch.zeros_like(track_lin)
    if joint_limits is not None:
        overruns = joint_limit_overruns(
            next_state,
            layout,
            leg_ids,
            joint_limits,
        )
        limits_penalty = overruns["overrun"].sum(dim=-1)

    terminate = termination_prob(next_state, layout)
    action_rate = (action - prev_action).square().sum(dim=-1)
    components = {
        "is_terminated": weights.terminated * terminate * step_dt,
        "track_lin_vel_xy_exp": weights.track_lin_vel * track_lin * step_dt,
        "track_ang_vel_z_exp": weights.track_ang_vel * track_ang * step_dt,
        "feet_contact_without_cmd": (
            weights.feet_contact_without_cmd * first_contact * low_cmd * step_dt
        ),
        "body_height_tracking": weights.body_height * height * step_dt,
        "body_pitch_tracking": weights.body_pitch * pitch * step_dt,
        "body_roll_tracking": weights.body_roll * roll * step_dt,
        "stand_still_vel": weights.stand_still_vel * stand_vel * step_dt,
        "stand_still_wheel_vel": (
            weights.stand_still_wheel_vel * stand_wheel * step_dt
        ),
        "hip_joint_pos_penalty": weights.hip_joint_pos * hip_pen * step_dt,
        "thigh_joint_pos_penalty": weights.thigh_joint_pos * thigh_pen * step_dt,
        "calf_joint_pos_penalty": weights.calf_joint_pos * calf_pen * step_dt,
        "joint_mirror": weights.joint_mirror * mirror * step_dt,
        "action_rate_l2": weights.action_rate * action_rate * step_dt,
        "joint_torques_l2": weights.leg_torque * torque.square().sum(dim=-1) * step_dt,
        "joint_acc_l2": weights.leg_acc * leg_acc * step_dt,
        "joint_acc_wheel_l2": weights.wheel_acc * wheel_acc * step_dt,
        "joint_power": weights.leg_power * leg_power * step_dt,
        "joint_pos_limits": weights.joint_pos_limits * limits_penalty * step_dt,
        "undesired_contacts": weights.undesired_contacts * undesired * step_dt,
        "undesired_base_link_contacts": weights.base_contacts * base_contact * step_dt,
        "contact_forces": (
            weights.wheel_contact_forces
            * (wheel_force - 120.0).clamp_min(0.0).sum(dim=-1)
            * step_dt
        ),
    }
    if not include_body_pose_tracking:
        for name in (
            "body_height_tracking",
            "body_pitch_tracking",
            "body_roll_tracking",
        ):
            components.pop(name, None)
    return components


def velocity_reward(
    state: torch.Tensor,
    next_state: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    context: torch.Tensor,
    layout: StateLayout,
    context_layout: ContextLayout,
    weights: RewardWeights,
    step_dt: float = 0.02,
    wheel_ids: Sequence[int] | None = None,
    *,
    ppo_aligned: bool = False,
    leg_ids: Sequence[int] | None = None,
    joint_limits: torch.Tensor | None = None,
    include_body_pose_tracking: bool = True,
    leg_torque_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-step reward used by imagined rollouts."""
    return sum(
        velocity_reward_components(
            state,
            next_state,
            action,
            prev_action,
            context,
            layout,
            context_layout,
            weights,
            step_dt,
            wheel_ids,
            ppo_aligned=ppo_aligned,
            leg_ids=leg_ids,
            joint_limits=joint_limits,
            include_body_pose_tracking=include_body_pose_tracking,
            leg_torque_override=leg_torque_override,
        ).values()
    )


def velocity_reward_components(
    state: torch.Tensor,
    next_state: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    context: torch.Tensor,
    layout: StateLayout,
    context_layout: ContextLayout,
    weights: RewardWeights,
    step_dt: float = 0.02,
    wheel_ids: Sequence[int] | None = None,
    *,
    ppo_aligned: bool = False,
    leg_ids: Sequence[int] | None = None,
    joint_limits: torch.Tensor | None = None,
    include_body_pose_tracking: bool = True,
    leg_torque_override: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return weighted reward terms for diagnostics and logging."""
    if ppo_aligned:
        return _ppo_reward_components(
            state,
            next_state,
            action,
            prev_action,
            context,
            layout,
            context_layout,
            weights,
            step_dt,
            wheel_ids,
            leg_ids,
            joint_limits,
            include_body_pose_tracking,
            leg_torque_override,
        )
    if leg_torque_override is not None:
        raise ValueError("leg_torque_override requires ppo_aligned=True")

    current = layout.split(state)
    nxt = layout.split(next_state)
    command = context[..., context_layout.command]
    body_pose = context[..., context_layout.body_pose]

    track_lin = _track_lin_vel(command, nxt["lin_vel"])
    track_ang = _track_ang_vel(command, nxt["ang_vel"])
    upright = (1.0 - nxt["gravity"][..., 2]).square()
    height = torch.exp(
        -(nxt["body_height"].squeeze(-1) - body_pose[..., 0]).square()
        / (2.0 * 0.04**2)
    )
    stand_lin = (command[..., :2].norm(dim=-1) < 0.1).float()
    stand_yaw = (command[..., 2].abs() < 0.1).float()
    stand_vel = (
        nxt["lin_vel"][..., :2].square().sum(dim=-1) * stand_lin
        + nxt["ang_vel"][..., 2].square() * stand_yaw
    )
    if wheel_ids:
        wheel_vel = nxt["joint_vel"][..., list(wheel_ids)]
        stand_wheel = wheel_vel.square().sum(dim=-1) * stand_lin
    else:
        stand_wheel = torch.zeros_like(stand_vel)
    action_rate = (action - prev_action).square().sum(dim=-1)
    joint_acc = (
        (nxt["joint_vel"] - current["joint_vel"]) / step_dt
    ).square().sum(dim=-1)
    joint_pos = nxt["joint_pos"].square().sum(dim=-1) * stand_lin
    return {
        "track_lin_vel_xy_exp": weights.track_lin_vel * track_lin * step_dt,
        "track_ang_vel_z_exp": weights.track_ang_vel * track_ang * step_dt,
        "upward": weights.upward * upright * step_dt,
        "body_height_tracking": weights.body_height * height * step_dt,
        "stand_still_vel": weights.stand_still_vel * stand_vel * step_dt,
        "stand_still_wheel_vel": weights.stand_still_wheel_vel * stand_wheel * step_dt,
        "joint_pos": weights.joint_pos * joint_pos * step_dt,
        "action_rate_l2": weights.action_rate * action_rate * step_dt,
        "joint_acc_l2": weights.joint_acc * joint_acc * step_dt,
    }


__all__ = [
    "RewardWeights",
    "joint_limit_overruns",
    "support_contact_penalty",
    "termination_prob",
    "velocity_reward",
    "velocity_reward_components",
]
