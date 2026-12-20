"""State and observation layouts shared by collection and imagination.

The AS2W-PiperX deployment policy consumes ``policy_obs`` (83) plus a flattened
history window (10 x 70).  SuperMimic needs the same observations to be
reconstructible from a compact physical state, because the world model cannot
call Isaac Lab's observation manager during imagination.

Compact state (58 for the 24-DoF AS2W-PiperX):

    [base_lin_vel(3), base_ang_vel(3), projected_gravity(3),
     joint_pos_rel(24), joint_vel_rel(24), body_height(1)]

Command/context (67 by default):

    [base_velocity(3), body_pose(3), ee_goal(7), privileged(54)]

The policy observation and history are then pure functions of
``(state, context, previous_action)``.  This is what makes the imagined
rollout differentiable and keeps the deployment interface unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


GOAL_MODE_DIMS = {
    "velocity": 6,
    "waypoint": 9,
    "body_velocity": 3,
}

REWARD_AUX_DIM = 18
"""Leg torques (12), wheel contact forces (4), and contact counts (2)."""

OFFICIAL_PROPRIO_NOISE_HALF_WIDTHS = (0.05, 0.20, 0.01, 0.50, 0.0)
"""Official uniform-noise half-widths in
``[gravity(3), ang_vel(3), joint_pos(N), joint_vel(N), actions(A)]`` order.
"""

WM_REPRESENTATION_MODES = (
    "compact_velocity22",
    "official_gencoord",
)


def goal_dim_for_mode(mode: str) -> int:
    """Number of values stored for each future goal frame."""
    try:
        return GOAL_MODE_DIMS[mode]
    except KeyError as exc:
        raise ValueError(
            f"unknown goal mode {mode!r}; expected one of {sorted(GOAL_MODE_DIMS)}"
        ) from exc


@dataclass(frozen=True)
class StateLayout:
    """Slice layout for the compact physical state."""

    num_joints: int
    num_actions: int
    num_feet: int = 4
    observation_mode: str = "full"
    reward_aux_dim: int = 0
    wm_representation_mode: str = "compact_velocity22"

    def __post_init__(self) -> None:
        if self.wm_representation_mode not in WM_REPRESENTATION_MODES:
            raise ValueError(
                "unknown wm_representation_mode="
                f"{self.wm_representation_mode!r}; expected "
                f"{WM_REPRESENTATION_MODES}"
            )
        if (
            self.wm_representation_mode == "official_gencoord"
            and self.reward_aux_dim != 0
        ):
            raise ValueError(
                "official_gencoord state layout requires reward_aux_dim=0"
            )

    @property
    def is_official_gencoord(self) -> bool:
        return self.wm_representation_mode == "official_gencoord"

    @property
    def aux_state(self) -> slice:
        if not self.is_official_gencoord:
            raise AttributeError("aux_state is only defined for official_gencoord")
        return slice(0, 7)

    @property
    def rep_state(self) -> slice:
        if not self.is_official_gencoord:
            raise AttributeError("rep_state is only defined for official_gencoord")
        return slice(7, self.state_dim)

    @property
    def rep_state_dim(self) -> int:
        if not self.is_official_gencoord:
            raise AttributeError(
                "rep_state_dim is only defined for official_gencoord"
            )
        return 10 + 2 * self.num_joints

    @property
    def root_pos(self) -> slice:
        if not self.is_official_gencoord:
            raise AttributeError("root_pos is only defined for official_gencoord")
        return slice(0, 3)

    @property
    def root_quat(self) -> slice:
        if not self.is_official_gencoord:
            raise AttributeError("root_quat is only defined for official_gencoord")
        return slice(3, 7)

    @property
    def lin_vel(self) -> slice:
        if self.is_official_gencoord:
            # [root_pos(3), root_quat(4), z(1), gravity(3), v_b(3), ...]
            return slice(11, 14)
        return slice(0, 3)

    @property
    def ang_vel(self) -> slice:
        if self.is_official_gencoord:
            return slice(14, 17)
        return slice(3, 6)

    @property
    def gravity(self) -> slice:
        if self.is_official_gencoord:
            return slice(8, 11)
        return slice(6, 9)

    @property
    def joint_pos(self) -> slice:
        if self.is_official_gencoord:
            return slice(17, 17 + self.num_joints)
        return slice(9, 9 + self.num_joints)

    @property
    def joint_vel(self) -> slice:
        if self.is_official_gencoord:
            start = 17 + self.num_joints
            return slice(start, start + self.num_joints)
        return slice(9 + self.num_joints, 9 + 2 * self.num_joints)

    @property
    def body_height(self) -> slice:
        if self.is_official_gencoord:
            # GenCoord z channel (identical to root_pos z after integration).
            return slice(7, 8)
        return slice(9 + 2 * self.num_joints, 10 + 2 * self.num_joints)

    @property
    def state_dim(self) -> int:
        if self.is_official_gencoord:
            return 17 + 2 * self.num_joints
        return self.physical_dim + self.reward_aux_dim

    @property
    def physical_dim(self) -> int:
        if self.is_official_gencoord:
            return 17 + 2 * self.num_joints
        return 10 + 2 * self.num_joints

    @property
    def reward_aux(self) -> slice:
        if self.is_official_gencoord:
            return slice(self.state_dim, self.state_dim)
        return slice(self.physical_dim, self.state_dim)

    @property
    def leg_torque(self) -> slice:
        start = self.physical_dim
        return slice(start, start + 12)

    @property
    def wheel_contact_force(self) -> slice:
        start = self.physical_dim + 12
        return slice(start, start + self.num_feet)

    @property
    def nonwheel_contact_count(self) -> slice:
        start = self.physical_dim + 12 + self.num_feet
        return slice(start, start + 1)

    @property
    def base_contact_count(self) -> slice:
        start = self.physical_dim + 13 + self.num_feet
        return slice(start, start + 1)

    @property
    def history_step_dim(self) -> int:
        if self.is_official_gencoord:
            # Official proprio: gravity(3) + ang_vel(3) + q(N) + v(N) + action(A)
            return 6 + 2 * self.num_joints + self.num_actions
        if self.observation_mode == "compact_motion":
            return 6 + 3 + 2 * 12 + self.num_actions
        if self.observation_mode != "full":
            raise ValueError(f"unknown observation mode {self.observation_mode!r}")
        return 6 + 2 * self.num_joints + self.num_actions

    @property
    def policy_obs_dim(self) -> int:
        if self.is_official_gencoord:
            return 6 + 2 * self.num_joints + self.num_actions
        if self.observation_mode == "compact_motion":
            # ang_vel + gravity + command + 12 leg positions + 12 leg velocities
            # + previous action. Fixed arm/EE/body-pose terms are omitted.
            return 6 + 3 + 2 * 12 + self.num_actions
        if self.observation_mode != "full":
            raise ValueError(f"unknown observation mode {self.observation_mode!r}")
        return 6 + 3 + 2 * self.num_joints + self.num_actions + 7 + 3

    def split(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        """Split ``(..., state_dim)`` into named tensors."""
        return {
            "lin_vel": state[..., self.lin_vel],
            "ang_vel": state[..., self.ang_vel],
            "gravity": state[..., self.gravity],
            "joint_pos": state[..., self.joint_pos],
            "joint_vel": state[..., self.joint_vel],
            "body_height": state[..., self.body_height],
            "reward_aux": state[..., self.reward_aux],
        }

    def pack(
        self,
        lin_vel: torch.Tensor,
        ang_vel: torch.Tensor,
        gravity: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        body_height: torch.Tensor,
        reward_aux: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.is_official_gencoord:
            raise ValueError(
                "official_gencoord states are assembled from aux_state + rep_state"
            )
        parts = [lin_vel, ang_vel, gravity, joint_pos, joint_vel, body_height]
        if self.reward_aux_dim > 0:
            if reward_aux is None:
                raise ValueError("reward_aux is required when reward_aux_dim > 0")
            parts.append(reward_aux)
        elif reward_aux is not None:
            raise ValueError("reward_aux must be omitted when reward_aux_dim == 0")
        return torch.cat(parts, dim=-1)

    def state_scales(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """Bryson-style scales used to balance the world-model loss."""
        if self.is_official_gencoord:
            parts = [
                torch.full((3,), 0.01, device=device),  # root pos
                torch.full((4,), 0.02, device=device),  # root quat
                torch.full((1,), 0.01, device=device),  # z
                torch.full((3,), 0.05, device=device),  # gravity
                torch.full((3,), 0.20, device=device),  # body lin vel
                torch.full((3,), 0.50, device=device),  # body ang vel
                torch.full((self.num_joints,), 0.10, device=device),
                torch.full((self.num_joints,), 1.00, device=device),
            ]
            return torch.cat(parts).to(device)
        parts = [
            torch.full((3,), 0.20),  # lin vel [m/s]
            torch.full((3,), 0.50),  # ang vel [rad/s]
            torch.full((3,), 0.05),  # projected gravity
            torch.full((self.num_joints,), 0.10),  # joint pos [rad]
            torch.full((self.num_joints,), 1.00),  # joint vel [rad/s]
            torch.full((1,), 0.02),  # body height [m]
        ]
        if self.reward_aux_dim > 0:
            if self.reward_aux_dim != REWARD_AUX_DIM:
                raise ValueError(
                    f"reward_aux_dim must be 0 or {REWARD_AUX_DIM}, got {self.reward_aux_dim}"
                )
            parts.extend(
                [
                    torch.full((12,), 20.0),  # applied leg torque [N m]
                    torch.full((self.num_feet,), 100.0),  # wheel contact force [N]
                    torch.ones(2),  # contact counts
                ]
            )
        scales = torch.cat(parts)
        return scales.to(device)


@dataclass(frozen=True)
class ContextLayout:
    """Slice layout for command and environment context."""

    sim_dim: int = 54

    @property
    def command(self) -> slice:
        return slice(0, 3)

    @property
    def body_pose(self) -> slice:
        return slice(3, 6)

    @property
    def ee_goal(self) -> slice:
        return slice(6, 13)

    @property
    def sim(self) -> slice:
        return slice(13, 13 + self.sim_dim)

    @property
    def context_dim(self) -> int:
        return 13 + self.sim_dim


def _zero_wheels(joint_pos: torch.Tensor, wheel_ids: Sequence[int] | None) -> torch.Tensor:
    if not wheel_ids:
        return joint_pos
    out = joint_pos.clone()
    out[..., list(wheel_ids)] = 0.0
    return out


def pitch_from_gravity(gravity: torch.Tensor) -> torch.Tensor:
    """Return pitch using the same sign convention as XYZ Euler angles."""
    gravity = gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.asin((-gravity[..., 0]).clamp(-1.0, 1.0))


def roll_from_gravity(gravity: torch.Tensor) -> torch.Tensor:
    """Return roll using the same sign convention as XYZ Euler angles."""
    gravity = gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.atan2(-gravity[..., 1], -gravity[..., 2])


def policy_obs_from_state(
    state: torch.Tensor,
    context: torch.Tensor,
    prev_action: torch.Tensor,
    layout: StateLayout,
    context_layout: ContextLayout,
    wheel_ids: Sequence[int] | None = None,
    leg_ids: Sequence[int] | None = None,
) -> torch.Tensor:
    """Reconstruct the 83-D policy observation without the observation manager."""
    s = layout.split(state)
    if layout.is_official_gencoord:
        # Official proprio layout, in official order:
        # [projected_gravity, base_ang_vel, joint_pos_rel, joint_vel, last_action]
        return torch.cat(
            [
                s["gravity"],
                s["ang_vel"],
                s["joint_pos"],
                s["joint_vel"],
                prev_action,
            ],
            dim=-1,
        )
    cmd = context[..., context_layout.command]
    if layout.observation_mode == "compact_motion":
        if leg_ids is None or len(leg_ids) != 12:
            raise ValueError("compact_motion observations require exactly 12 leg_ids")
        index = torch.as_tensor(list(leg_ids), device=state.device, dtype=torch.long)
        joint_pos = s["joint_pos"].index_select(-1, index)
        joint_vel = s["joint_vel"].index_select(-1, index)
        return torch.cat(
            [
                s["ang_vel"] * 0.25,
                s["gravity"],
                cmd,
                joint_pos,
                joint_vel * 0.05,
                prev_action,
            ],
            dim=-1,
        )
    if layout.observation_mode != "full":
        raise ValueError(f"unknown observation mode {layout.observation_mode!r}")
    body_pose = context[..., context_layout.body_pose]
    ee_goal = context[..., context_layout.ee_goal]
    joint_pos = _zero_wheels(s["joint_pos"], wheel_ids)
    return torch.cat(
        [
            s["ang_vel"] * 0.25,
            s["gravity"],
            cmd,
            joint_pos,
            s["joint_vel"] * 0.05,
            prev_action,
            ee_goal,
            body_pose,
        ],
        dim=-1,
    )


def compact_current_noise_bounds(
    num_actions: int = 16,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Official proprio-noise half-widths in compact 49-D observation units."""
    return torch.cat(
        [
            torch.full((3,), 0.20 * 0.25, device=device),
            torch.full((3,), 0.05, device=device),
            torch.zeros(3, device=device),
            torch.full((12,), 0.01, device=device),
            torch.full((12,), 0.50 * 0.05, device=device),
            torch.zeros(num_actions, device=device),
        ]
    )


def compact_history_noise_bounds(
    num_actions: int = 16,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Official proprio-noise half-widths in compact 49-D history units."""
    return torch.cat(
        [
            torch.full((3,), 0.20, device=device),
            torch.full((3,), 0.05, device=device),
            torch.full((12,), 0.01, device=device),
            torch.full((12,), 0.50, device=device),
            torch.zeros(num_actions, device=device),
            torch.zeros(3, device=device),
        ]
    )


def official_proprio_noise_bounds(
    num_joints: int,
    num_actions: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Official uniform proprio-noise bounds in raw sensor units."""
    return torch.cat(
        [
            torch.full(
                (3,),
                OFFICIAL_PROPRIO_NOISE_HALF_WIDTHS[0],
                device=device,
            ),
            torch.full(
                (3,),
                OFFICIAL_PROPRIO_NOISE_HALF_WIDTHS[1],
                device=device,
            ),
            torch.full(
                (num_joints,),
                OFFICIAL_PROPRIO_NOISE_HALF_WIDTHS[2],
                device=device,
            ),
            torch.full(
                (num_joints,),
                OFFICIAL_PROPRIO_NOISE_HALF_WIDTHS[3],
                device=device,
            ),
            torch.full(
                (num_actions,),
                OFFICIAL_PROPRIO_NOISE_HALF_WIDTHS[4],
                device=device,
            ),
        ]
    )


def add_official_proprio_noise(
    obs: torch.Tensor,
    num_joints: int,
    num_actions: int,
) -> torch.Tensor:
    bounds = official_proprio_noise_bounds(
        num_joints, num_actions, obs.device
    )
    if obs.shape[-1] != bounds.numel():
        raise ValueError(
            f"expected official proprio width {bounds.numel()}, "
            f"got {obs.shape[-1]}"
        )
    noise = (torch.rand_like(obs) * 2.0 - 1.0) * bounds
    return obs + noise.detach()


def add_compact_current_proprio_noise(
    policy_obs: torch.Tensor,
    num_actions: int = 16,
) -> torch.Tensor:
    """Apply official uniform proprio jitter to compact policy observations."""
    bounds = compact_current_noise_bounds(num_actions, policy_obs.device)
    if policy_obs.shape[-1] != bounds.numel():
        raise ValueError(
            f"expected compact observation width {bounds.numel()}, "
            f"got {policy_obs.shape[-1]}"
        )
    noise = (torch.rand_like(policy_obs) * 2.0 - 1.0) * bounds
    return policy_obs + noise.detach()


def add_compact_history_proprio_noise(
    history: torch.Tensor,
    num_actions: int = 16,
) -> torch.Tensor:
    """Apply official uniform proprio jitter to compact history frames."""
    bounds = compact_history_noise_bounds(num_actions, history.device)
    if history.shape[-1] != bounds.numel():
        raise ValueError(
            f"expected compact history width {bounds.numel()}, "
            f"got {history.shape[-1]}"
        )
    noise = (torch.rand_like(history) * 2.0 - 1.0) * bounds
    return history + noise.detach()


def command_goal_trajectory(
    state: torch.Tensor,
    context: torch.Tensor,
    layout: StateLayout,
    context_layout: ContextLayout,
    goal_length: int,
    ramp_steps: int = 8,
) -> torch.Tensor:
    """Legacy velocity-ramp goal in the current body frame.

    Velocity ramps from the measured state toward the command over
    ``ramp_steps``. Posture terms hold the commanded values. The returned
    ``(..., goal_length, 6)`` tensor uses
    ``[vx, vy, wz, height, pitch, roll]`` ordering.
    """
    if goal_length <= 0:
        return torch.empty(*state.shape[:-1], 0, 6, device=state.device, dtype=state.dtype)

    s = layout.split(state)
    command = context[..., context_layout.command]
    body_pose = context[..., context_layout.body_pose]
    alpha = (
        torch.arange(1, goal_length + 1, device=state.device, dtype=state.dtype)
        / max(int(ramp_steps), 1)
    ).clamp_max(1.0)
    alpha = alpha.view(*([1] * (state.ndim - 1)), goal_length, 1)

    lin_start = s["lin_vel"][..., :2].unsqueeze(-2)
    lin_target = command[..., :2].unsqueeze(-2)
    lin_goal = lin_start + alpha * (lin_target - lin_start)

    ang_start = s["ang_vel"][..., 2:3].unsqueeze(-2)
    ang_target = command[..., 2:3].unsqueeze(-2)
    ang_goal = ang_start + alpha * (ang_target - ang_start)

    pose_goal = body_pose.unsqueeze(-2).expand(*body_pose.shape[:-1], goal_length, 3)
    return torch.cat([lin_goal, ang_goal, pose_goal], dim=-1)


def waypoint_goal_trajectory(
    state: torch.Tensor,
    context: torch.Tensor,
    layout: StateLayout,
    context_layout: ContextLayout,
    goal_length: int,
    goal_stride: int = 5,
    ramp_steps: int = 8,
    step_dt: float = 0.02,
) -> torch.Tensor:
    """Roll a smooth local trajectory from the state toward a command waypoint.

    The command gives the terminal waypoint velocity ``[vx, vy, wz]`` and body
    pose ``[height, pitch, roll]``. A smoothstep velocity ramp is integrated in
    the current heading frame to produce ``goal_length`` future frames. Each
    frame is::

        [vx, vy, wz, x, y, yaw, height, pitch, roll]

    ``goal_stride`` is measured in control steps, so the default ``10 x 5``
    window covers about 1 s at 50 Hz. Positions start at zero in the robot's
    current frame; the final frame is the planned local waypoint.
    """
    dim = goal_dim_for_mode("waypoint")
    if goal_length <= 0:
        return torch.empty(*state.shape[:-1], 0, dim, device=state.device, dtype=state.dtype)

    stride = max(int(goal_stride), 1)
    total_steps = goal_length * stride
    s = layout.split(state)
    command = context[..., context_layout.command]
    body_pose = context[..., context_layout.body_pose]

    def smooth_ramp(start: torch.Tensor, target: torch.Tensor, width: int) -> torch.Tensor:
        steps = torch.arange(1, total_steps + 1, device=state.device, dtype=state.dtype)
        alpha = (steps / max(width, 1)).clamp(0.0, 1.0)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        alpha = alpha.view(*([1] * (start.ndim - 1)), total_steps)
        return start.unsqueeze(-1) + alpha * (target - start).unsqueeze(-1)

    vx = smooth_ramp(s["lin_vel"][..., 0], command[..., 0], ramp_steps)
    vy = smooth_ramp(s["lin_vel"][..., 1], command[..., 1], ramp_steps)
    wz = smooth_ramp(s["ang_vel"][..., 2], command[..., 2], ramp_steps)

    gravity = s["gravity"]
    gravity = gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    current_pitch = pitch_from_gravity(gravity)
    current_roll = roll_from_gravity(gravity)
    height = smooth_ramp(s["body_height"][..., 0], body_pose[..., 0], ramp_steps)
    pitch = smooth_ramp(current_pitch, body_pose[..., 1], ramp_steps)
    roll = smooth_ramp(current_roll, body_pose[..., 2], ramp_steps)

    wz_prev = torch.cat([s["ang_vel"][..., 2:3], wz[..., :-1]], dim=-1)
    yaw_all = torch.cumsum(0.5 * (wz + wz_prev) * float(step_dt), dim=-1)

    # Integrate position in the frame of the current robot heading. This
    # preserves the curvature of turning commands while keeping the reference
    # independent of global world coordinates.
    vx_world = torch.cos(yaw_all) * vx - torch.sin(yaw_all) * vy
    vy_world = torch.sin(yaw_all) * vx + torch.cos(yaw_all) * vy
    vx_prev = torch.cat([s["lin_vel"][..., 0:1], vx_world[..., :-1]], dim=-1)
    vy_prev = torch.cat([s["lin_vel"][..., 1:2], vy_world[..., :-1]], dim=-1)
    x = torch.cumsum(0.5 * (vx_world + vx_prev) * float(step_dt), dim=-1)
    y = torch.cumsum(0.5 * (vy_world + vy_prev) * float(step_dt), dim=-1)

    # Sample the future window at the same strided cadence as the official
    # motion goal (10 frames, five control steps apart by default).
    indices = (torch.arange(goal_length, device=state.device) + 1) * stride - 1
    return torch.stack(
        [
            vx[..., indices],
            vy[..., indices],
            wz[..., indices],
            x[..., indices],
            y[..., indices],
            yaw_all[..., indices],
            height[..., indices],
            pitch[..., indices],
            roll[..., indices],
        ],
        dim=-1,
    )


def goal_trajectory(
    state: torch.Tensor,
    context: torch.Tensor,
    layout: StateLayout,
    context_layout: ContextLayout,
    goal_length: int,
    mode: str = "waypoint",
    ramp_steps: int = 8,
    goal_stride: int = 5,
    step_dt: float = 0.02,
) -> torch.Tensor:
    """Build the configured future-goal representation."""
    if mode == "body_velocity":
        if goal_length != 1:
            raise ValueError("body_velocity goals require goal_length=1")
        # A direct one-frame body-frame velocity command. It deliberately has
        # no integrated waypoint, posture, or global-position component.
        return context[..., context_layout.command].unsqueeze(-2)
    if mode == "velocity":
        return command_goal_trajectory(
            state,
            context,
            layout,
            context_layout,
            goal_length,
            ramp_steps,
        )
    if mode == "waypoint":
        return waypoint_goal_trajectory(
            state,
            context,
            layout,
            context_layout,
            goal_length,
            goal_stride,
            ramp_steps,
            step_dt,
        )
    raise ValueError(f"unknown goal mode {mode!r}")


def history_step_from_state(
    state: torch.Tensor,
    prev_action: torch.Tensor,
    layout: StateLayout,
    wheel_ids: Sequence[int] | None = None,
    leg_ids: Sequence[int] | None = None,
    command: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct one 70-D adaptation-history frame."""
    s = layout.split(state)
    if layout.is_official_gencoord:
        return torch.cat(
            [
                s["gravity"],
                s["ang_vel"],
                s["joint_pos"],
                s["joint_vel"],
                prev_action,
            ],
            dim=-1,
        )
    if layout.observation_mode == "compact_motion":
        if leg_ids is None or len(leg_ids) != 12:
            raise ValueError("compact_motion history requires exactly 12 leg_ids")
        if command is None or command.shape[-1] != 3:
            raise ValueError("compact_motion history requires a 3-D command")
        index = torch.as_tensor(list(leg_ids), device=state.device, dtype=torch.long)
        return torch.cat(
            [
                s["ang_vel"],
                s["gravity"],
                s["joint_pos"].index_select(-1, index),
                s["joint_vel"].index_select(-1, index),
                prev_action,
                command,
            ],
            dim=-1,
        )
    if layout.observation_mode != "full":
        raise ValueError(f"unknown observation mode {layout.observation_mode!r}")
    joint_pos = _zero_wheels(s["joint_pos"], wheel_ids)
    return torch.cat([s["ang_vel"], s["gravity"], joint_pos, s["joint_vel"], prev_action], dim=-1)


def history_window_from_states(
    states: torch.Tensor,
    prev_actions: torch.Tensor,
    layout: StateLayout,
    wheel_ids: Sequence[int] | None = None,
    leg_ids: Sequence[int] | None = None,
    contexts: torch.Tensor | None = None,
    context_layout: ContextLayout | None = None,
) -> torch.Tensor:
    """Build ``(B, H, history_step_dim)`` from a state/action window."""
    if layout.observation_mode == "compact_motion" and contexts is None:
        raise ValueError("compact_motion history requires per-step contexts")
    if contexts is not None and context_layout is None:
        raise ValueError("contexts require context_layout")
    steps = [
        history_step_from_state(
            states[:, i],
            prev_actions[:, i],
            layout,
            wheel_ids,
            leg_ids,
            None if contexts is None else contexts[:, i, context_layout.command],
        )
        for i in range(states.shape[1])
    ]
    return torch.stack(steps, dim=1)


def sanitize_state(
    state: torch.Tensor,
    layout: StateLayout,
    joint_limits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Keep imagined states finite and inside broad physical bounds."""
    s = layout.split(state)
    if layout.is_official_gencoord:
        root_pos = torch.nan_to_num(
            state[..., layout.root_pos],
            nan=0.0,
            posinf=1.0e4,
            neginf=-1.0e4,
        ).clamp(-1.0e4, 1.0e4)
        root_quat = torch.nan_to_num(
            state[..., layout.root_quat], nan=0.0
        )
        quat_norm = root_quat.norm(dim=-1, keepdim=True)
        fallback_quat = torch.zeros_like(root_quat)
        fallback_quat[..., 0] = 1.0
        root_quat = torch.where(
            quat_norm > 1e-3,
            root_quat / quat_norm.clamp_min(1e-6),
            fallback_quat,
        )
        gravity = torch.nan_to_num(s["gravity"], nan=0.0)
        gravity_norm = gravity.norm(dim=-1, keepdim=True)
        fallback_gravity = torch.zeros_like(gravity)
        fallback_gravity[..., 2] = -1.0
        gravity = torch.where(
            gravity_norm > 1e-3,
            gravity / gravity_norm.clamp_min(1e-6),
            fallback_gravity,
        )
        lin_vel = torch.nan_to_num(
            s["lin_vel"], nan=0.0, posinf=20.0, neginf=-20.0
        ).clamp(-20.0, 20.0)
        ang_vel = torch.nan_to_num(
            s["ang_vel"], nan=0.0, posinf=20.0, neginf=-20.0
        ).clamp(-20.0, 20.0)
        joint_pos = torch.nan_to_num(s["joint_pos"], nan=0.0).clamp(
            -10.0, 10.0
        )
        if joint_limits is not None:
            lo = joint_limits[..., 0]
            hi = joint_limits[..., 1]
            joint_pos = torch.maximum(torch.minimum(joint_pos, hi), lo)
        joint_vel = torch.nan_to_num(
            s["joint_vel"], nan=0.0, posinf=100.0, neginf=-100.0
        ).clamp(-100.0, 100.0)
        # Preserve the duplicated z consistency between root_pos and rep_state.
        z = root_pos[..., 2:3]
        rep = torch.cat(
            [z, gravity, lin_vel, ang_vel, joint_pos, joint_vel],
            dim=-1,
        )
        return torch.cat([root_pos, root_quat, rep], dim=-1)
    lin_vel = torch.nan_to_num(s["lin_vel"], nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
    ang_vel = torch.nan_to_num(s["ang_vel"], nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
    gravity = torch.nan_to_num(s["gravity"], nan=0.0)
    norm = gravity.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(gravity)
    fallback[..., 2] = -1.0
    gravity = torch.where(norm > 1e-3, gravity / norm.clamp_min(1e-6), fallback)
    joint_pos = torch.nan_to_num(s["joint_pos"], nan=0.0).clamp(-10.0, 10.0)
    if joint_limits is not None:
        lo = joint_limits[..., 0]
        hi = joint_limits[..., 1]
        joint_pos = torch.maximum(torch.minimum(joint_pos, hi), lo)
    joint_vel = torch.nan_to_num(s["joint_vel"], nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
    body_height = torch.nan_to_num(s["body_height"], nan=0.0).clamp(0.0, 1.5)
    reward_aux = None
    if layout.reward_aux_dim > 0:
        aux = torch.nan_to_num(s["reward_aux"], nan=0.0, posinf=100.0, neginf=-100.0)
        torque = aux[..., :12].clamp(-100.0, 100.0)
        forces = aux[..., 12:16].clamp(0.0, 1000.0)
        counts = aux[..., 16:18].clamp(0.0, 32.0)
        reward_aux = torch.cat([torque, forces, counts], dim=-1)
    return layout.pack(
        lin_vel,
        ang_vel,
        gravity,
        joint_pos,
        joint_vel,
        body_height,
        reward_aux=reward_aux,
    )


__all__ = [
    "add_compact_current_proprio_noise",
    "add_compact_history_proprio_noise",
    "add_official_proprio_noise",
    "ContextLayout",
    "OFFICIAL_PROPRIO_NOISE_HALF_WIDTHS",
    "StateLayout",
    "WM_REPRESENTATION_MODES",
    "command_goal_trajectory",
    "goal_dim_for_mode",
    "goal_trajectory",
    "history_step_from_state",
    "history_window_from_states",
    "policy_obs_from_state",
    "pitch_from_gravity",
    "roll_from_gravity",
    "sanitize_state",
    "compact_current_noise_bounds",
    "compact_history_noise_bounds",
    "official_proprio_noise_bounds",
    "waypoint_goal_trajectory",
]
