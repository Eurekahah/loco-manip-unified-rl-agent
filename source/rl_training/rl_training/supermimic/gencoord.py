"""Official-style generalized-coordinate representation and integration.

The formulas mirror ``supermimic-official``'s ``GenCoordRepresentation`` and
quaternion helpers. A stored state is::

    state(65) = [root_pos(3), root_quat(4), rep_state(58)]
    rep_state = [z(1), g_b(3), v_b(3), w_b(3), qj(N), vj(N)]

with ``N=24`` for AS2W-PiperX. Keeping the already-represented state in the
replay buffer is algebraically equivalent to official SuperMimic storing the
full maximal state and applying ``represent()`` to each sampled batch.
"""

from __future__ import annotations

import math

import torch


def quat_normalize(quat: torch.Tensor) -> torch.Tensor:
    return quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def quat_mul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    lw, lx, ly, lz = left.unbind(-1)
    rw, rx, ry, rz = right.unbind(-1)
    return torch.stack(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dim=-1,
    )


def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate ``vec`` by a wxyz quaternion."""
    quat = quat_normalize(quat)
    w = quat[..., :1]
    u = quat[..., 1:]
    t = 2.0 * torch.cross(u, vec, dim=-1)
    return vec + w * t + torch.cross(u, t, dim=-1)


def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate ``vec`` by the inverse of a wxyz quaternion."""
    w = quat[..., :1]
    inv = torch.cat([w, -quat[..., 1:]], dim=-1)
    return quat_apply(inv, vec)


def quat_integrate(
    quat: torch.Tensor,
    ang_vel: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Official axis-angle quaternion integration over ``dt``."""
    omega = ang_vel * float(dt)
    norm_sq = (omega * omega).sum(dim=-1, keepdim=True)
    norm_safe = torch.sqrt(norm_sq + 1e-8)
    half_angle = norm_safe / 2.0
    axis = omega / norm_safe
    delta_q = torch.cat(
        [torch.cos(half_angle), torch.sin(half_angle) * axis],
        dim=-1,
    )
    return quat_normalize(quat_mul(delta_q, quat))


def matrix_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """Rotation matrix from a wxyz quaternion."""
    q = quat_normalize(quat)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        [
            torch.stack(
                [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
                dim=-1,
            ),
            torch.stack(
                [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
                dim=-1,
            ),
            torch.stack(
                [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
                dim=-1,
            ),
        ],
        dim=-2,
    )


def rotation_error_magnitude(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
) -> torch.Tensor:
    """Angular distance in radians, using official SuperMimic's clamp."""
    trace = torch.sum(mat1 * mat2, dim=(-2, -1))
    cos_angle = torch.clamp(
        (trace - 1.0) / 2.0,
        -1.0 + 1e-7,
        1.0 - 1e-7,
    )
    return torch.acos(cos_angle)


def decompose_rep_state(
    rep_state: torch.Tensor,
    num_joints: int,
) -> tuple[torch.Tensor, ...]:
    """Split ``[z, g_b, v_b, w_b, qj, vj]``."""
    z = rep_state[..., 0:1]
    gravity = rep_state[..., 1:4]
    lin_vel = rep_state[..., 4:7]
    ang_vel = rep_state[..., 7:10]
    joint_pos = rep_state[..., 10 : 10 + num_joints]
    joint_vel = rep_state[..., 10 + num_joints : 10 + 2 * num_joints]
    return z, gravity, lin_vel, ang_vel, joint_pos, joint_vel


def apply_gencoord_prediction(
    state: torch.Tensor,
    prediction: torch.Tensor,
    num_joints: int,
    dt: float,
    substep_coeff: float = 0.625,
    joint_position_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Official semi-implicit GenCoord prediction.

    ``prediction`` is ``[Δv_b(3), Δw_b(3), Δvj(N)]`` in the current root
    frame. Poses integrate with ``substep_coeff`` while velocities advance by
    the full delta; gravity is derived from the integrated root quaternion.
    """
    aux_state = state[..., :7]
    rep_state = state[..., 7:]
    if prediction.shape[-1] != 6 + num_joints:
        raise ValueError(
            f"expected GenCoord prediction width {6 + num_joints}, "
            f"got {prediction.shape[-1]}"
        )
    _, _, lin_vel, ang_vel, joint_pos, joint_vel = decompose_rep_state(
        rep_state, num_joints
    )
    dv_b = prediction[..., 0:3]
    dw_b = prediction[..., 3:6]
    dvj = prediction[..., 6 : 6 + num_joints]

    next_v_cur = lin_vel + dv_b
    next_w_cur = ang_vel + dw_b
    next_joint_vel = joint_vel + dvj
    next_joint_pos = joint_pos + (
        joint_vel + float(substep_coeff) * dvj
    ) * float(dt)

    if joint_position_mask is not None:
        next_joint_pos = next_joint_pos * joint_position_mask

    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    v_global = quat_apply(root_quat, next_v_cur)
    w_global = quat_apply(root_quat, next_w_cur)
    v_pose = quat_apply(root_quat, lin_vel + float(substep_coeff) * dv_b)
    w_pose = quat_apply(root_quat, ang_vel + float(substep_coeff) * dw_b)
    next_root_pos = root_pos + v_pose * float(dt)
    next_root_quat = quat_integrate(root_quat, w_pose, float(dt))

    next_v_b = quat_apply_inverse(next_root_quat, v_global)
    next_w_b = quat_apply_inverse(next_root_quat, w_global)
    world_down = torch.zeros_like(v_global)
    world_down[..., 2] = -1.0
    next_gravity = quat_apply_inverse(next_root_quat, world_down)
    next_rep = torch.cat(
        [
            next_root_pos[..., 2:3],
            next_gravity,
            next_v_b,
            next_w_b,
            next_joint_pos,
            next_joint_vel,
        ],
        dim=-1,
    )
    return torch.cat([next_root_pos, next_root_quat, next_rep], dim=-1)


def gencoord_loss_blocks(
    state: torch.Tensor,
    num_joints: int,
    joint_position_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Official GenCoord supervised-loss blocks from a state65 tensor."""
    aux_state = state[..., :7]
    rep_state = state[..., 7:]
    root_pos = aux_state[..., :3]
    root_ori = (
        matrix_from_quat(aux_state[..., 3:7]).flatten(-2, -1)
        * math.sqrt(0.5)
    )
    _, _, _, _, joint_pos, joint_vel = decompose_rep_state(
        rep_state, num_joints
    )
    if joint_position_mask is not None:
        joint_pos = joint_pos * joint_position_mask
    return {
        "root_pos": root_pos,
        "root_ori": root_ori,
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
    }


def official_gencoord_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    num_joints: int,
    mask: torch.Tensor | None = None,
    *,
    nominal_root_pos: float = 0.01,
    nominal_root_ori: float = 0.02,
    nominal_joint_pos: float = 0.1,
    nominal_joint_vel: float = 3.14,
    joint_position_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Official Bryson-weighted GenCoord loss over a predicted rollout.

    ``prediction`` and ``target`` have shape ``(B, T, 65)``. ``mask`` is a
    valid-transition mask of shape ``(B, T)``.
    """
    pred_blocks = gencoord_loss_blocks(prediction, num_joints, joint_position_mask)
    target_blocks = gencoord_loss_blocks(target, num_joints, joint_position_mask)
    weight_by_name = {
        "root_pos": 1.0 / nominal_root_pos**2,
        "root_ori": 1.0 / nominal_root_ori**2,
        "joint_pos": 1.0 / nominal_joint_pos**2,
        "joint_vel": 1.0 / nominal_joint_vel**2,
    }
    valid = (
        torch.ones(prediction.shape[:2], device=prediction.device)
        if mask is None
        else mask.to(prediction.dtype)
    )
    group_mse: dict[str, torch.Tensor] = {}
    numerator = prediction.new_zeros(())
    denominator = prediction.new_zeros(())
    for name in weight_by_name:
        squared = (pred_blocks[name] - target_blocks[name]).square()
        width = squared.shape[-1]
        weights = valid[..., None]
        group_mse[name] = (
            (squared * weights).sum()
            / (weights.sum().clamp_min(1.0) * width)
        )
        group_weight = weight_by_name[name] * width
        numerator = numerator + group_mse[name] * group_weight
        denominator = denominator + group_weight
    return numerator / denominator.clamp_min(1.0), group_mse


__all__ = [
    "apply_gencoord_prediction",
    "decompose_rep_state",
    "gencoord_loss_blocks",
    "matrix_from_quat",
    "official_gencoord_loss",
    "quat_apply",
    "quat_apply_inverse",
    "quat_integrate",
    "quat_mul",
    "quat_normalize",
    "rotation_error_magnitude",
]
