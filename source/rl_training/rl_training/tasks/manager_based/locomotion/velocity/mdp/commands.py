# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause
# 
# # Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import torch
import math
from typing import TYPE_CHECKING, Sequence
from dataclasses import MISSING

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
import isaaclab.utils.math as math_utils

from isaaclab.managers import SceneEntityCfg
import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG, BLUE_ARROW_X_MARKER_CFG
from .utils import compute_base_height_rel_to_feet
from .command_utils import apply_near_zero_command_deadband


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


_TERRAIN_COLUMN_NAMES_CACHE: dict[int, list[str] | None] = {}


def _terrain_names_for_envs(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    selected_names: tuple[str, ...],
) -> list[str] | None:
    """Return the generated terrain category name for each requested env."""
    if not selected_names:
        return None
    terrain = getattr(env.scene, "terrain", None)
    if terrain is None or terrain.cfg.terrain_type != "generator":
        return None
    generator = terrain.cfg.terrain_generator
    if generator is None or not generator.curriculum:
        return None

    key = id(generator)
    column_names = _TERRAIN_COLUMN_NAMES_CACHE.get(key)
    if key not in _TERRAIN_COLUMN_NAMES_CACHE:
        try:
            names = list(generator.sub_terrains.keys())
            proportions = torch.tensor(
                [float(generator.sub_terrains[name].proportion) for name in names],
                dtype=torch.float64,
            )
            cumulative = torch.cumsum(proportions / proportions.sum(), dim=0)
            column_names = []
            for column in range(generator.num_cols):
                normalized = (column + 0.001) / generator.num_cols
                index = int(torch.nonzero(normalized < cumulative, as_tuple=False)[0])
                column_names.append(names[index])
        except Exception:
            column_names = None
        _TERRAIN_COLUMN_NAMES_CACHE[key] = column_names

    if column_names is None:
        return None
    terrain_types = terrain.terrain_types[env_ids].detach().cpu().tolist()
    return [column_names[int(column)] for column in terrain_types]


class UniformThresholdVelocityCommand(mdp.UniformVelocityCommand):
    """Command generator that generates a velocity command in SE(2) from uniform distribution with threshold.

    In addition to the normal uniform samples, this command supports fixed-proportion
    special samples for teleoperation-style commands:

    * zero velocity,
    * pure ``vx``,
    * pure ``vy``,
    * pure yaw rate,
    * normal per-axis uniform samples.

    The sampled category is exposed through :attr:`command_category` for diagnostics.
    """

    cfg: mdp.UniformThresholdVelocityCommandCfg
    """The configuration of the command generator."""

    CATEGORY_ZERO = 0
    CATEGORY_LIN_X = 1
    CATEGORY_LIN_Y = 2
    CATEGORY_ANG_Z = 3
    CATEGORY_UNIFORM = 4

    def __init__(self, cfg: UniformThresholdVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        ratios = {
            "rel_zero_cmd_envs": cfg.rel_zero_cmd_envs,
            "rel_only_lin_x_envs": cfg.rel_only_lin_x_envs,
            "rel_only_lin_y_envs": cfg.rel_only_lin_y_envs,
            "rel_only_ang_z_envs": cfg.rel_only_ang_z_envs,
        }
        for name, value in ratios.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"`{name}` must be in [0, 1], got {value}.")
        special_ratio = sum(ratios.values())
        if special_ratio > 1.0 + 1e-9:
            raise ValueError(f"Special command ratios must sum to <= 1.0, got {special_ratio}.")
        # Keep the initial ranges so special samples are not narrowed by curriculum.
        self._full_ranges_lin_vel_x = tuple(cfg.ranges.lin_vel_x)
        self._full_ranges_lin_vel_y = tuple(cfg.ranges.lin_vel_y)
        self._full_ranges_ang_vel_z = tuple(cfg.ranges.ang_vel_z)

        # A degenerate axis range (e.g. all-zero PLAY commands) cannot produce a
        # special-axis sample. Disable that category instead of raising, so a
        # fixed-command debug config still runs.
        min_abs = float(cfg.min_command_lin_xy) + 1e-3
        self._rel_zero_cmd_envs = cfg.rel_zero_cmd_envs
        self._rel_only_lin_x_envs = (
            cfg.rel_only_lin_x_envs
            if max(abs(self._full_ranges_lin_vel_x[0]), abs(self._full_ranges_lin_vel_x[1])) > min_abs
            else 0.0
        )
        self._rel_only_lin_y_envs = (
            cfg.rel_only_lin_y_envs
            if max(abs(self._full_ranges_lin_vel_y[0]), abs(self._full_ranges_lin_vel_y[1])) > min_abs
            else 0.0
        )
        self._rel_only_ang_z_envs = (
            cfg.rel_only_ang_z_envs
            if max(abs(self._full_ranges_ang_vel_z[0]), abs(self._full_ranges_ang_vel_z[1])) > min_abs
            else 0.0
        )
        special_ratio = sum(
            [
                self._rel_zero_cmd_envs,
                self._rel_only_lin_x_envs,
                self._rel_only_lin_y_envs,
                self._rel_only_ang_z_envs,
            ]
        )
        self.special_command_sampling_enabled = special_ratio > 0.0
        if cfg.stair_3d_commands:
            self.metrics["expected_translation_m"] = torch.zeros(self.num_envs, device=self.device)
        self.command_category = torch.full(
            (self.num_envs,), self.CATEGORY_UNIFORM, dtype=torch.long, device=self.device
        )

    def _as_env_ids(self, env_ids: Sequence[int] | slice) -> torch.Tensor:
        """Convert manager-provided env ids (including ``slice(None)``) to a tensor."""
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)[env_ids]
        return torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

    def _sample_special_axis(self, count: int, bounds: tuple[float, float]) -> torch.Tensor:
        """Sample one command axis while keeping clear of the small-command dead zone."""
        if count == 0:
            return torch.empty(0, device=self.device)

        low, high = float(bounds[0]), float(bounds[1])
        min_abs = float(self.cfg.min_command_lin_xy) + 1e-3
        max_abs = max(abs(low), abs(high))
        if max_abs <= min_abs:
            raise ValueError(
                f"Special command range {bounds} cannot produce |command| > "
                f"{self.cfg.min_command_lin_xy}."
            )

        samples = torch.empty(count, device=self.device).uniform_(low, high)
        # Rejection sampling is simple and correct for both symmetric and one-sided ranges.
        for _ in range(8):
            too_small = samples.abs() < min_abs
            if not too_small.any():
                break
            samples[too_small] = torch.empty(
                int(too_small.sum()), device=self.device
            ).uniform_(low, high)

        too_small = samples.abs() < min_abs
        if too_small.any():
            sign = torch.where(samples[too_small] < 0.0, -1.0, 1.0)
            samples[too_small] = torch.clamp(sign * min_abs, min=low, max=high)
        return samples

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids = self._as_env_ids(env_ids)
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return

        all_env_ids = env_ids
        terrain_names = _terrain_names_for_envs(
            self._env,
            env_ids,
            tuple(getattr(self.cfg, "stair_terrain_names", ())),
        )
        if terrain_names is not None:
            stair_mask = torch.tensor(
                [name in self.cfg.stair_terrain_names for name in terrain_names],
                dtype=torch.bool,
                device=self.device,
            )
            stair_ids = env_ids[stair_mask]
            env_ids = env_ids[~stair_mask]
            if stair_ids.numel() > 0 and self.cfg.stair_3d_commands:
                self._sample_stair_3d(stair_ids)
            elif stair_ids.numel() > 0:
                bounds = self.cfg.stair_lin_vel_x_range or self._full_ranges_lin_vel_x
                if self.cfg.stair_exclude_near_zero:
                    self.vel_command_b[stair_ids, 0] = self._sample_special_axis(stair_ids.numel(), bounds)
                else:
                    self.vel_command_b[stair_ids, 0] = torch.empty(
                        stair_ids.numel(), device=self.device
                    ).uniform_(float(bounds[0]), float(bounds[1]))
                self.vel_command_b[stair_ids, 1:] = 0.0
                self.is_standing_env[stair_ids] = False
                self.is_heading_env[stair_ids] = False
                self.command_category[stair_ids] = self.CATEGORY_LIN_X
            if env_ids.numel() == 0:
                return

        if not self.special_command_sampling_enabled:
            # Backward-compatible behavior for tasks that do not opt into special sampling.
            small_xy = torch.norm(self.vel_command_b[env_ids, :2], dim=1) <= self.cfg.min_command_lin_xy
            self.vel_command_b[env_ids[small_xy], :2] = 0.0
            self.command_category[env_ids] = self.CATEGORY_UNIFORM
            return

        n = env_ids.numel()
        slot = torch.rand(n, device=self.device)

        cum = 0.0
        mask_zero = slot < cum + self._rel_zero_cmd_envs
        cum += self._rel_zero_cmd_envs
        mask_x = (slot >= cum) & (slot < cum + self._rel_only_lin_x_envs)
        cum += self._rel_only_lin_x_envs
        mask_y = (slot >= cum) & (slot < cum + self._rel_only_lin_y_envs)
        cum += self._rel_only_lin_y_envs
        mask_ang = (slot >= cum) & (slot < cum + self._rel_only_ang_z_envs)
        mask_uniform = ~(mask_zero | mask_x | mask_y | mask_ang)

        ids_zero = env_ids[mask_zero]
        ids_x = env_ids[mask_x]
        ids_y = env_ids[mask_y]
        ids_ang = env_ids[mask_ang]
        ids_uniform = env_ids[mask_uniform]

        if ids_zero.numel() > 0:
            self.vel_command_b[ids_zero, :] = 0.0
            self.is_standing_env[ids_zero] = True
            self.is_heading_env[ids_zero] = False
            self.command_category[ids_zero] = self.CATEGORY_ZERO

        if ids_x.numel() > 0:
            self.vel_command_b[ids_x, 0] = self._sample_special_axis(
                ids_x.numel(), self._full_ranges_lin_vel_x
            )
            self.vel_command_b[ids_x, 1:] = 0.0
            self.is_standing_env[ids_x] = False
            self.is_heading_env[ids_x] = False
            self.command_category[ids_x] = self.CATEGORY_LIN_X

        if ids_y.numel() > 0:
            self.vel_command_b[ids_y, 0] = 0.0
            self.vel_command_b[ids_y, 1] = self._sample_special_axis(
                ids_y.numel(), self._full_ranges_lin_vel_y
            )
            self.vel_command_b[ids_y, 2] = 0.0
            self.is_standing_env[ids_y] = False
            self.is_heading_env[ids_y] = False
            self.command_category[ids_y] = self.CATEGORY_LIN_Y

        if ids_ang.numel() > 0:
            self.vel_command_b[ids_ang, :2] = 0.0
            self.vel_command_b[ids_ang, 2] = self._sample_special_axis(
                ids_ang.numel(), self._full_ranges_ang_vel_z
            )
            self.is_standing_env[ids_ang] = False
            self.is_heading_env[ids_ang] = False
            self.command_category[ids_ang] = self.CATEGORY_ANG_Z

        if ids_uniform.numel() > 0:
            self.command_category[ids_uniform] = self.CATEGORY_UNIFORM

        small_xy = torch.norm(self.vel_command_b[env_ids, :2], dim=1) <= self.cfg.min_command_lin_xy
        self.vel_command_b[env_ids[small_xy], :2] = 0.0

        # 近零命令死区：xy 与 yaw 同时低于阈值时整条命令置零，并标成 standing。
        # 默认 0.0 = 完全保持旧行为；只有显式打开的任务（M20 Standstill）才生效。
        apply_near_zero_command_deadband(
            vel_command_b=self.vel_command_b,
            is_standing_env=self.is_standing_env,
            is_heading_env=self.is_heading_env,
            command_category=self.command_category,
            category_zero=self.CATEGORY_ZERO,
            env_ids=all_env_ids,
            deadband=float(getattr(self.cfg, "near_zero_cmd_deadband", 0.0)),
        )
    
    def _sample_stair_3d(self, ids: torch.Tensor):
        """Sample 50% mixed, 30% vx, 10% vy and 10% yaw commands."""
        slot = torch.rand(ids.numel(), device=self.device)
        bounds = (self._full_ranges_lin_vel_x, self._full_ranges_lin_vel_y, self._full_ranges_ang_vel_z)
        self.vel_command_b[ids] = 0.0
        self.is_standing_env[ids] = False
        self.is_heading_env[ids] = False
        mixed = ids[slot >= 0.5]
        self.command_category[mixed] = self.CATEGORY_UNIFORM
        for axis, (low, high) in enumerate(bounds):
            self.vel_command_b[mixed, axis] = torch.empty(mixed.numel(), device=self.device).uniform_(low, high)
        small = self.vel_command_b[mixed, :2].norm(dim=1) <= self.cfg.min_command_lin_xy
        self.vel_command_b[mixed[small], :2] = 0.0
        for axis, (lower, upper, category) in enumerate((
            (0.0, 0.3, self.CATEGORY_LIN_X),
            (0.3, 0.4, self.CATEGORY_LIN_Y),
            (0.4, 0.5, self.CATEGORY_ANG_Z),
        )):
            selected = ids[(slot >= lower) & (slot < upper)]
            self.vel_command_b[selected, axis] = self._sample_special_axis(selected.numel(), bounds[axis])
            self.command_category[selected] = category

    def _update_metrics(self):
        super()._update_metrics()
        if self.cfg.stair_3d_commands:
            self.metrics["expected_translation_m"] += self.vel_command_b[:, :2].norm(dim=1) * self._env.step_dt
        self.metrics["end_error_lin_vel"] = torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1)
        self.metrics["end_error_ang_vel"] = torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 2])

@configclass
class UniformThresholdVelocityCommandCfg(mdp.UniformVelocityCommandCfg):
    """Configuration for the uniform threshold velocity command generator."""

    class_type: type = UniformThresholdVelocityCommand

    rel_zero_cmd_envs: float = 0.0
    """Fraction of envs that receive an absolute zero velocity command."""

    rel_only_lin_x_envs: float = 0.0
    """Fraction of envs that receive only a forward/backward velocity command."""

    rel_only_lin_y_envs: float = 0.0
    """Fraction of envs that receive only a lateral velocity command."""

    rel_only_ang_z_envs: float = 0.0
    """Fraction of envs that receive only a yaw-rate command."""

    min_command_lin_xy: float = 0.1
    """Norm threshold below which a sampled planar velocity is treated as zero."""

    near_zero_cmd_deadband: float = 0.0
    """``||cmd_xy||`` 与 ``|cmd_z|`` 同时低于该值时，把整条命令置零（0 = 关闭）。"""

    stair_terrain_names: tuple[str, ...] = ()
    """Terrain categories that always use a simplified pure-vx command."""

    stair_3d_commands: bool = False
    """Enable the independent three-axis stair sampling distribution."""

    stair_exclude_near_zero: bool = False
    """Use the pure-axis dead-zone exclusion on stair commands."""

    stair_lin_vel_x_range: tuple[float, float] | None = None
    """Forward-speed range used on stair terrain categories."""

def cart2sphere(xyz: torch.Tensor) -> torch.Tensor:
    """
    笛卡尔坐标 -> 球坐标

    Args:
        xyz: shape (num_envs, 3)，每行为 [x, y, z]

    Returns:
        lpy: shape (num_envs, 3)，每行为 [l, pitch, yaw]
            l     - 径向距离 r，范围 [0, +∞)
            pitch - 仰角（elevation），从 XY 平面向上为正，范围 [-π/2, π/2]
            yaw   - 方位角（azimuth），从 X 轴沿 Y 轴方向，范围 (-π, π]
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    l = torch.norm(xyz, dim=-1)                  # 径向距离
    pitch = torch.asin(torch.clamp(z / (l + 1e-8), -1.0, 1.0))  # 仰角
    yaw = torch.atan2(y, x)                      # 方位角

    return torch.stack([l, pitch, yaw], dim=-1)


def sphere2cart(lpy: torch.Tensor) -> torch.Tensor:
    """
    球坐标 -> 笛卡尔坐标

    Args:
        lpy: shape (num_envs, 3)，每行为 [l, pitch, yaw]
            l     - 径向距离
            pitch - 仰角，范围 [-π/2, π/2]
            yaw   - 方位角，范围 (-π, π]

    Returns:
        xyz: shape (num_envs, 3)，每行为 [x, y, z]
    """
    l, pitch, yaw = lpy[:, 0], lpy[:, 1], lpy[:, 2]

    cos_pitch = torch.cos(pitch)
    x = l * cos_pitch * torch.cos(yaw)
    y = l * cos_pitch * torch.sin(yaw)
    z = l * torch.sin(pitch)

    return torch.stack([x, y, z], dim=-1)


def _safe_normalize(v: torch.Tensor) -> torch.Tensor:
    """按最后一维归一化；零向量返回零向量（不产生 NaN）。"""
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def quat_slerp_batch(q0: torch.Tensor, q1: torch.Tensor, tau: torch.Tensor | float) -> torch.Tensor:
    """批量最短路径球面插值（wxyz），``q0``/``q1`` 形状 ``(N, 4)``，``tau`` 可广播到 ``(N, 1)``。

    为什么不直接用 ``isaaclab.utils.math.quat_slerp``
    ------------------------------------------------
    官方那个实现是**给单个四元数**写的，用在命令项里有两个致命问题：

    1. 它用 ``torch.dot`` + ``if tau == 0.0`` / ``if abs(angle) < eps`` 判断，
       只接受 1-D 输入，**不支持 batch 维**（命令项是 ``(num_envs, 4)``）；
    2. 它内部有 ``q2 *= -1.0`` 和 ``q1 = q1 * ...`` 这类**就地/重新赋值**，直接传
       ``self.pose_end_b`` 会被就地改符号 —— 污染命令项自己的状态。

    所以这里重写一个等价但批量化、无副作用的版本：

    * 先做**最短路径**处理（``dot < 0`` 时翻转 ``q1``）；
    * 夹角极小（``sin(angle) -> 0``）时退化成线性插值再归一化，避免数值爆炸；
    * 输出始终归一化。

    实测与官方单样本 ``quat_slerp`` 逐样本对比：最大误差 ~1e-7（见
    ``scripts/reinforcement_learning/rsl_rl/probe_ee_curriculum.py``）。
    """
    q0 = _safe_normalize(q0)
    q1 = _safe_normalize(q1)
    if not isinstance(tau, torch.Tensor):
        tau = torch.full((q0.shape[0], 1), float(tau), device=q0.device, dtype=q0.dtype)
    elif tau.dim() == 1:
        tau = tau.unsqueeze(-1)

    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1 = torch.where(dot < 0.0, -q1, q1)      # 最短路径
    dot = dot.abs().clamp(0.0, 1.0)
    angle = torch.acos(dot)
    sin_angle = torch.sin(angle)

    # 夹角极小（含退化情形）时用 lerp，避免 sin(angle) 除法放大误差
    use_lerp = sin_angle < 1e-6
    w0 = torch.where(use_lerp, 1.0 - tau, torch.sin((1.0 - tau) * angle) / sin_angle.clamp_min(1e-9))
    w1 = torch.where(use_lerp, tau, torch.sin(tau * angle) / sin_angle.clamp_min(1e-9))
    return _safe_normalize(w0 * q0 + w1 * q1)

from dataclasses import dataclass, field

def build_reachable_grid(
    urdf_path: str,
    ee_link_name: str,
    root_link_name: str,
    joint_lower: torch.Tensor,
    joint_upper: torch.Tensor,
    num_samples: int,
    res: float,
    dilate: bool,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """用 **FK 采样**建一张"末端位置可达占用栅格"（B2-①，DEF-049/DEF-054）。

    做法与 ``FKReachableEECommand`` 同源：在关节限位内均匀采样关节角 → 正向运动学
    → 末端在 ``root_link_name`` 系下的位置 → 量化成体素占用表。只要关节角在限位内，
    对应的末端位置就是**运动学可达**的。

    Args:
        joint_lower/joint_upper: (J,) 关节限位，顺序与 URDF 链的关节顺序一致。
        num_samples: 采样次数（一次性，20 万次在一秒量级）。
        res: 体素边长（m）。``dilate=True`` 时占用会膨胀一格，给 URDF↔USD 的
            几何差异留余量。

    Returns:
        ``(grid, origin, res)``：``grid`` 是 (nx, ny, nz) 的 bool 张量，``origin`` 是
        栅格第 0 号体素的原点（在 root link 系下），``res`` 是体素边长标量张量。
    """
    import pytorch_kinematics as pk

    with open(urdf_path, "rb") as f:
        urdf_str = f.read()
    if isinstance(urdf_str, str):  # 兼容占位写法
        urdf_str = urdf_str.encode("utf-8")
    chain = pk.build_serial_chain_from_urdf(
        urdf_str, ee_link_name, root_link_name=root_link_name
    ).to(dtype=torch.float32, device=device)
    chain_joint_names = chain.get_joint_parameter_names()
    if len(chain_joint_names) != joint_lower.numel():
        raise ValueError(
            f"URDF 链关节数({len(chain_joint_names)}) 与给定的限位数({joint_lower.numel()}) 不一致"
        )

    n_batch = 20_000
    mins = torch.full((3,), float("inf"), device=device)
    maxs = torch.full((3,), -float("inf"), device=device)
    pts_chunks: list[torch.Tensor] = []
    done = 0
    while done < num_samples:
        n = min(n_batch, num_samples - done)
        u = torch.rand(n, joint_lower.numel(), device=device)
        q = joint_lower + u * (joint_upper - joint_lower)
        poses = chain.forward_kinematics(q)
        p = poses.get_matrix()[:, :3, 3]
        pts_chunks.append(p.detach())
        mins = torch.minimum(mins, p.min(dim=0).values.detach())
        maxs = torch.maximum(maxs, p.max(dim=0).values.detach())
        done += n
    pts = torch.cat(pts_chunks, dim=0)

    pad = 2.0 * res
    origin = mins - pad
    res_t = torch.tensor(float(res), device=device)
    shape = torch.clamp(torch.floor((maxs + pad - origin) / res_t).long() + 1, min=1)
    idx = torch.floor((pts - origin) / res_t).long()
    idx = torch.clamp(idx, min=torch.zeros(3, dtype=torch.long, device=device),
                      max=(shape - 1))
    flat = idx[:, 0] * shape[1] * shape[2] + idx[:, 1] * shape[2] + idx[:, 2]
    grid = torch.zeros(int(shape.prod()), dtype=torch.bool, device=device)
    grid[flat.unique()] = True
    grid = grid.reshape(int(shape[0]), int(shape[1]), int(shape[2]))
    if dilate:
        # 3×3×3 膨胀（等价于"允许 1 个体素的误差"）
        g = torch.nn.functional.max_pool3d(
            grid.float()[None, None], kernel_size=3, stride=1, padding=1
        )[0, 0]
        grid = g > 0.5
    return grid.contiguous(), origin.contiguous(), res_t


class HeightInvariantEECommand(mdp.UniformPoseCommand):
    
    cfg: HeightInvariantEECommandCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        num_envs = env.num_envs
        device = env.device

        self.pose_end_cart = torch.zeros(num_envs, 7, device=device)

        self.ee_start_pos_sphere = torch.zeros(self.num_envs, 3, device=self.device)
        self.ee_end_pos_sphere = torch.zeros(self.num_envs, 3, device=self.device)
        self.ee_end_pos_cart = torch.zeros(self.num_envs, 3, device=self.device)
        self.ee_end_orn_quat = torch.zeros(self.num_envs, 4, device=self.device)

        # 碰撞盒 limits 转为 tensor，移到对应设备
        self.collision_lower_limits = torch.tensor(
            cfg.collision_lower_limits, dtype=torch.float32, device=self.device
        )  # (3,) 或 (K, 3)
        self.collision_upper_limits = torch.tensor(
            cfg.collision_upper_limits, dtype=torch.float32, device=self.device
        )

        self.underground_limit = cfg.underground_limit

        # 路径插值采样点 t ∈ [0, 1]，shape: (T,)
        self.collision_check_t = torch.linspace(
            0.0, 1.0, cfg.num_collision_check_samples, device=self.device
        )

        self.num_collision_check_samples = cfg.num_collision_check_samples
        self.max_resample_attempts = cfg.max_resample_attempts
        self.arm_base_link_idx = env.scene["robot"].data.body_names.index(self.cfg.arm_base_link_name)

        # ---- B2-①：可达性栅格（给了 urdf_path 才建；建不出来就直接报错，不静默降级）----
        self.reach_grid: torch.Tensor | None = None
        self.reach_origin: torch.Tensor | None = None
        self.reach_res: torch.Tensor | None = None
        self._reach_stats = {"checked": 0, "rejected": 0, "attempts": 0}
        # 碰撞检查的统计（DEF-066：改坐标系后要看"到底拒了多少"）
        self._col_stats = {"checked": 0, "rejected": 0}
        if getattr(self.cfg, "urdf_path", None):
            self._build_reach_grid()

        # ---- 轨迹插值相关 ----
        self.T_traj = torch.ones(num_envs, device=device)   # 每个 env 的移动跟踪时长（秒）
        self.elapsed_time = torch.zeros(num_envs, device=device)  # 距离上一次重采样经过的时间（秒）
 
        self.pose_start_b = torch.zeros(num_envs, 7, device=device)  # 插值起点（重采样瞬间EE位姿）
        self.pose_end_b = torch.zeros(num_envs, 7, device=device)    # 插值终点（本次重采样得到的目标位姿）
        self.ee_body_idx = self.robot.find_bodies("gripper_base")[0][0]


    def _resample_command(self, env_ids):
        # 0. 记录插值起点：重采样这一刻实际正在输出的命令，保证轨迹连续不跳变
        # self.pose_start_b[env_ids] =  self.pose_command_b[env_ids].clone()
        ee_pos_w = self.robot.data.body_pos_w[env_ids, self.ee_body_idx]
        ee_quat_w = self.robot.data.body_quat_w[env_ids, self.ee_body_idx]

        root_pos_w = self.robot.data.root_pos_w[env_ids]
        root_quat_w = self.robot.data.root_quat_w[env_ids]

        ee_pos_b, ee_quat_b = math_utils.subtract_frame_transforms(
            root_pos_w,
            root_quat_w,
            ee_pos_w,
            ee_quat_w,
        )

        self.pose_start_b[env_ids] = torch.cat(
            [ee_pos_b, ee_quat_b], dim=-1
        )
        # 1. 获取当前 height-invariant 坐标系
        origin_pos, quat_yaw = self.get_height_invariant_base_frame(self._env, env_ids)
 
        # 2. 球坐标采样新目标
        self._resample_ee_goal(env_ids)
 
        # 3. 转换到当前 root 坐标系
        pos_local = self.pose_end_cart[env_ids, :3]
        quat_local = self.pose_end_cart[env_ids, 3:]
 
        pos_world = math_utils.quat_apply(quat_yaw, pos_local) + origin_pos
        quat_world = math_utils.quat_mul(quat_yaw, quat_local)
 
        root_pos_w = self.robot.data.root_pos_w[env_ids]
        root_quat_w = self.robot.data.root_quat_w[env_ids]
        target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
            root_pos_w, root_quat_w, pos_world, quat_world,
        )
        # 本次重采样的目标位姿作为插值终点，而不是直接写入 pose_command_b
        self.pose_end_b[env_ids] = torch.cat([target_pos_b, target_quat_b], dim=-1)

        # ── 3.5 目标「混合比例」课程（EE 目标课程 s0→s3）──────────────────
        # pose_start_b 是**重采样这一刻真实 EE 位姿**（root 系），因此
        #   blend_pos = 0 / blend_orn = 0 ⇒ 目标 = 当前位姿（reset 后即默认位姿），臂不需要动；
        #   blend_* = 1                  ⇒ 完全采用采样的目标（= 原来的行为）。
        # 中间值 = 把采样目标沿直线 / slerp 拉回当前位姿，臂的移动幅度随之增长。
        # 用"混合比例"而不是"默认位姿常数"的理由：默认位姿逐环境不同（reset 随机会让
        # 仰角 std≈7.6°、方位 std≈42°，见 probe_ee_default_pose.py），常数区间只能近似，
        # 而混合逐环境精确；同时 s3 严格等于原有采样分布，不会引入新的分布偏移。
        n = len(env_ids)
        blend_pos = torch.full(
            (n, 1),
            float(getattr(self.cfg, "target_blend_pos", 1.0)),
            device=self.device,
        )
        blend_orn = torch.full(
            (n, 1),
            float(getattr(self.cfg, "target_blend_orn", 1.0)),
            device=self.device,
        )
        terrain_names = _terrain_names_for_envs(
            self._env,
            env_ids,
            tuple(getattr(self.cfg, "stair_terrain_names", ())),
        )
        if terrain_names is not None:
            stair_mask = torch.tensor(
                [name in self.cfg.stair_terrain_names for name in terrain_names],
                dtype=torch.bool,
                device=self.device,
            )
            blend_pos[stair_mask] = 0.0
            blend_orn[stair_mask] = 0.0
        if torch.any(blend_pos < 1.0) or torch.any(blend_orn < 1.0):
            start = self.pose_start_b[env_ids]
            end = self.pose_end_b[env_ids]
            blended = end.clone()
            if torch.any(blend_pos < 1.0):
                blended[:, :3] = start[:, :3] + blend_pos * (
                    end[:, :3] - start[:, :3]
                )
            if torch.any(blend_orn < 1.0):
                blended[:, 3:] = quat_slerp_batch(start[:, 3:], end[:, 3:], blend_orn)
            self.pose_end_b[env_ids] = blended

        # self.pose_end_b[:,:] = torch.tensor([0.6, 0, 0.1, 0.5,0.5,0.5,0.5],device=self.device)
 
        # 4. 采样本段轨迹的跟踪时长 T_traj，余下时间保持不动 ，并重置计时器
        self.T_traj[env_ids] = torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.T_traj)
        self.elapsed_time[env_ids] = 0.0
        # self.pose_command_b[env_ids]= torch.cat([torch.tensor([[0.8, 0.0, 0.3]], device=self.device), torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=self.device)], dim=-1)
        # print(f"HeightInvariantEECommand: env_ids={env_ids}, target_pos_b={target_pos_b}, target_quat_b={target_quat_b}")

    def reset(self, env_ids: Sequence[int] | None = None):
        """复位时**立刻**把命令锚到"复位那一刻的真实 EE 位姿"（known_issues ⑫，2026-09-30）。

        为什么需要重写
        --------------
        IsaacLab 的 ``CommandTerm.reset()`` 只做 ``_resample_command(env_ids)``；而本命令项
        的 ``_resample_command`` 只写 ``pose_start_b / pose_end_b``，``pose_command_b`` 要到
        ``compute()`` 里的 ``_update_command()`` 才被赋值。于是**复位之后的那一步**，
        观测（``ee_goal``）与奖励看到的仍是父类初值 ``(0, 0, 0, 1, 0, 0, 0)``
        —— 也就是"目标 = 底盘原点 + 单位姿态"。

        实测（``scripts/reinforcement_learning/rsl_rl/probe_ee_command_init.py``，
        ``Flat-Deeprobotics-M20-Piper-WBC-v0``）：

        * ``gym.make`` 之后（第一次 reset 之前）命令 = 初值，与真实 EE 位姿差 **0.30 m**；
        * ``env.reset()`` 之后命令**仍是初值**，差 **0.43 m**（训练循环正是拿这一刻的观测
          作为 episode 的第一步）；
        * 跑起来之后（step≥1）命令与真实 EE 位姿只差 2~6 cm（正常的插值追赶）。

        修法：``super().reset()`` 之后再补一次"命令 ← 插值起点"。``pose_start_b`` 就是
        ``_resample_command`` 刚记录下的**真实 EE 位姿（root 系）**，所以复位首帧的目标等于
        当前位姿 ⇒ 机械臂不必动，也不会把底盘拽一下。
        """
        extras = super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.pose_command_b[ids] = self.pose_start_b[ids]
        return extras
        
    
    def _update_command(self):
        """按 ``T_traj`` 把命令从 ``pose_start_b`` 推到 ``pose_end_b``：
        **位置线性插值 + 姿态 slerp**（最短路径球面插值）。

        起点是每次重采样瞬间的真实 EE 位姿，终点是本次重采样得到的目标；
        ``elapsed_time`` 超过 ``T_traj`` 后 ``alpha`` 被 clamp 到 1，即到位后保持不动。

        历史
        ----
        旧实现里姿态**不插值**，直接取终点四元数::

            self.pose_command_b[:, 3:] = self.pose_end_b[:, 3:]

        于是每 5 s 重采样时机械臂的姿态参考会**瞬时跳变**到新目标
        （``o_yaw`` 范围是 ±π，跳变可以接近 180°），关节速度/力矩尖峰直接打到
        底盘上。改成 slerp 后，单步姿态变化被限制在 ``angle / T_traj * dt`` 的量级
        （A/B 实测见 ``scripts/reinforcement_learning/rsl_rl/probe_ee_curriculum.py``）。
        """
        dt = self._env.step_dt
        self.elapsed_time += dt
 
        alpha = (self.elapsed_time / self.T_traj).clamp(0.0, 1.0).unsqueeze(-1)  # (N, 1)

        # 只对位置线性插值
        self.pose_command_b[:, :3] = (
            self.pose_start_b[:, :3] + alpha * (self.pose_end_b[:, :3] - self.pose_start_b[:, :3])
        )
        # 姿态做 slerp（最短路径）；alpha=1 时严格等于 pose_end_b
        self.pose_command_b[:, 3:] = quat_slerp_batch(
            self.pose_start_b[:, 3:], self.pose_end_b[:, 3:], alpha
        )
        # self.pose_command_b[:, :] = self.pose_end_b[:, :]  # debug: 直接使用终点姿态，绕过插值
        

    def collision_check(self, env_ids: torch.Tensor) -> torch.Tensor:
        """
        检查 ee_start_pos_sphere → ee_end_pos_sphere 路径是否与 AABB 碰撞盒或地面相交。
        返回: collision_mask (len(env_ids),)  True = 碰撞，需要重采样
        """
        origin_pos, quat_yaw = self.get_height_invariant_base_frame(self._env, env_ids)

        # 球坐标插值（在球坐标空间做 lerp）
        # ee_start_pos_sphere / ee_end_pos_sphere shape: (N, 3)，假设为 (r, θ, φ)
        t = self.collision_check_t  # (T,)
        
        # 球坐标空间线性插值: (1, N, 3) + (T, 1, 1) * delta → (T, N, 3)
        sphere_start = self.ee_start_pos_sphere[env_ids]  # (N, 3)
        sphere_end   = self.ee_end_pos_sphere[env_ids]    # (N, 3)
        
        path_sphere = sphere_start.unsqueeze(0) + t[:, None, None] * (
            sphere_end - sphere_start
        ).unsqueeze(0)  # (T, N, 3)

        # 转换到笛卡尔坐标: 先 reshape 成 (T*N, 3)，转换后再 reshape 回 (T, N, 3)
        T, N, _ = path_sphere.shape
        path_cart_local = sphere2cart(path_sphere.reshape(T * N, 3)).reshape(T, N, 3)  # (T, N, 3)

        # local_to_world 期望输入 (N, 3)，这里批量处理 (T*N, 3)
        origin_pos_rep = origin_pos.unsqueeze(0).expand(T, N, 3).reshape(T * N, 3)
        quat_yaw_rep   = quat_yaw.unsqueeze(0).expand(T, N, 4).reshape(T * N, 4)
        
        path_pts = (
            math_utils.quat_apply(quat_yaw_rep, path_cart_local.reshape(T * N, 3))
            + origin_pos_rep
        ).reshape(T, N, 3)  # (T, N, 3)

        # ── AABB 碰撞检测 ──────────────────────────────────────────
        # ⚠️ 2026-10-08（known_issues ⑭ / DEF-066）：这里以前比的是 **世界坐标** `path_pts`，
        # 而 `collision_*_limits` 描述的是"机体周围的盒子" ⇒ 只有 env 0（正好在原点）
        # 碰巧有效，其它 env 的路径点永远在盒子外 = **碰撞检查静默失效**。
        # 现在比 **高度不变系的局部坐标** `path_local`（盒子随机器人走）。
        # 注意 z 的语义：局部系原点在世界 z = `sampled_height`（0.6 m），机体在它下面
        # ⇒ 默认盒子的 z 区间是负的（见 `HeightInvariantEECommandCfg`）。
        path_local = path_cart_local.reshape(T, N, 3)
        upper = self.collision_upper_limits
        lower = self.collision_lower_limits

        if upper.dim() == 1:
            in_box = torch.logical_and(
                torch.all(path_local < upper, dim=-1),
                torch.all(path_local > lower, dim=-1),
            )  # (T, N)
            collision_mask = torch.any(in_box, dim=0)  # (N,)
        else:
            pts = path_local.unsqueeze(2)  # (T, N, 1, 3)
            in_box = torch.logical_and(
                torch.all(pts < upper, dim=-1),
                torch.all(pts > lower, dim=-1),
            )  # (T, N, K)
            collision_mask = torch.any(
                in_box.reshape(T, N, -1), dim=(0, 2)
            )  # (N,)

        # ── 地下检测 ──────────────────────────────────────────────
        underground_mask = torch.any(
            path_pts[..., 2] < self.underground_limit, dim=0
        )  # (N,)

        bad = collision_mask | underground_mask
        self._col_stats["checked"] += int(N)
        self._col_stats["rejected"] += int(bad.sum())
        if (bool(os.environ.get("RL_TRAINING_COL_DEBUG"))
                and self._col_stats["checked"] % 200 < N):
            st = self._col_stats
            print(f"[EE col] 已检查 {st['checked']} 个候选，碰撞/穿地 "
                  f"{st['rejected']}（{100.0 * st['rejected'] / max(st['checked'], 1):.1f}%）"
                  f"，其中 AABB {int(collision_mask.sum())} / 地下 {int(underground_mask.sum())}")
        return bad

    
    def get_height_invariant_base_frame(self, env: ManagerBasedEnv, env_ids):
        """
        构造 height-roll-pitch-invariant 坐标系：
        - 原点：base 在世界坐标系中的 XY 位置，Z 固定为某个参考平面（如地面 + 固定偏移）
        - 朝向：只保留 yaw，去除 roll 和 pitch
        """
        # 获取机械臂arm_base的位置 
        arm_base_link_pos_w = env.scene["robot"].data.body_pos_w[env_ids, self.arm_base_link_idx]
        # 获取基座的姿态
        base_quat_w = env.scene["robot"].data.root_quat_w[env_ids]  # (N, 4) wxyz

        # 提取 yaw 角（去除 roll/pitch）
        _, _, yaw = math_utils.euler_xyz_from_quat(base_quat_w)  # (N,)
        
        # 重新构造只含 yaw 的四元数
        zeros = torch.zeros_like(yaw)
        quat_yaw_only = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)  # (N, 4)

        # 原点：base 的 XY，Z 固定（arm base 的固定高度偏移）
        # 论文中是 arm base 沿 Z 轴的固定平面
        origin_pos = arm_base_link_pos_w.clone()
        origin_pos[..., 2] = self.cfg.sampled_height  # FIXED_ARM_BASE_HEIGHT  # 固定参考高度
        return origin_pos, quat_yaw_only
    
    def _resample_ee_goal_orn(self, env_ids):
        """
        在锥形范围内采样 EE 目标姿态：
        - 锥轴对齐到目标位置向量方向（sphere2cart(ee_end_pos_sphere)）；
        - 锥张角（pitch/yaw 范围）随径向距离 p_l 增大而收窄；
        - roll（绕锥轴自转）不受距离影响，仍在 o_roll 范围内均匀采样。
        """
        n = len(env_ids)

        # ---- 1. 根据径向距离 p_l 计算锥角收缩系数 ----
        p_l = self.ee_end_pos_sphere[env_ids, 0]  # (N,) 径向距离，此时位置应已采样完毕
        l_min, l_max = self.cfg.ranges.p_l
        frac = ((p_l - l_min) / max(l_max - l_min, 1e-6)).clamp(0.0, 1.0)  # 距离越远 frac 越大

        # 近处 scale=1（用满 o_pitch/o_yaw 范围），远处收缩到 min_scale
        min_scale = getattr(self.cfg.ranges, "orn_cone_min_scale", 0.1)
        scale = 1.0 - frac * (1.0 - min_scale)  # (N,)

        def _sample_scaled(rng, scale):
            lo, hi = rng  # 假设范围以 0 为中心（如 (-a, a)），直接按 scale 缩放上下界
            lo_s, hi_s = lo * scale, hi * scale
            u = torch.rand(n, device=self.device)
            return lo_s + u * (hi_s - lo_s)

        r_roll  = _sample_scaled(self.cfg.ranges.o_roll, scale)
        r_pitch = _sample_scaled(self.cfg.ranges.o_pitch, scale)
        # yaw（绕最终 z 轴自转）不影响 z 轴指向，不缩放
        r_yaw   = torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.o_yaw)


        quat_local = math_utils.quat_from_euler_xyz(r_roll, r_pitch, r_yaw)  # (N,4) 锥内局部偏转

        # ---- 2. 计算锥轴对齐旋转：把默认参考方向对齐到位置向量方向 ----
        pos_dir = math_utils.normalize(sphere2cart(self.ee_end_pos_sphere[env_ids]))  # (N,3)
        ref_axis = torch.zeros_like(pos_dir)
        ref_axis[:, 2] = 1.0  # 与原实现里 roll=pitch=yaw=0 时的默认朝向保持一致（局部 z 轴）

        q_align = self._quat_from_two_vectors(ref_axis, pos_dir)  # (N,4) wxyz

        # ---- 3. 组合：先做锥内局部偏转，再整体对齐到位置方向 ----
        self.ee_end_orn_quat[env_ids] = math_utils.quat_mul(q_align, quat_local)

    def _quat_from_two_vectors(self, v_from: torch.Tensor, v_to: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """计算把 v_from 旋转到 v_to 的最短路径四元数 (wxyz)，v_from/v_to 形状为 (N,3)。"""
        v_from = math_utils.normalize(v_from)
        v_to = math_utils.normalize(v_to)
        dot = (v_from * v_to).sum(-1, keepdim=True)          # (N,1)
        cross = torch.cross(v_from, v_to, dim=-1)             # (N,3)

        quat = torch.cat([1.0 + dot, cross], dim=-1)          # (N,4) 未归一化

        # 处理 v_from 与 v_to 几乎完全反向的退化情况（叉积接近零）
        parallel_neg = dot.squeeze(-1) < (-1.0 + eps)
        if parallel_neg.any():
            idx = parallel_neg.nonzero(as_tuple=True)[0]
            v = v_from[idx]
            aux = torch.zeros_like(v)
            aux[:, 0] = 1.0
            collinear = v[:, 0].abs() > 0.9
            aux[collinear] = torch.tensor([0.0, 1.0, 0.0], device=v.device)
            ortho = math_utils.normalize(torch.cross(v, aux, dim=-1))
            quat[idx] = torch.cat([torch.zeros(len(idx), 1, device=v.device), ortho], dim=-1)

        return math_utils.normalize(quat)

    def _resample_ee_goal_sphere(self, env_ids):
        """
        在球坐标系中均匀采样末端执行器目标
        """
        # ---------- 位置（球坐标系） ----------
        n = len(env_ids)
        self.ee_end_pos_sphere[env_ids] = torch.stack([
            torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.p_l),
            torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.p_pitch),
            torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.p_yaw),
        ], dim=-1)  # (N, 3)
    
    def _resample_ee_goal(self, env_ids):
        init_env_ids = env_ids.clone()
        # 起点优先使用上一轮的终点球坐标，保证插值命令连续且起点远离当前 EE。
        # 仅当上一轮终点为零向量时（首次 reset）才回退到真实 EE 位置。
        prev_end_valid = self.ee_end_pos_sphere[env_ids].norm(dim=-1) > 0  # (N,)
        if prev_end_valid.all():
            self.ee_start_pos_sphere[env_ids] = self.ee_end_pos_sphere[env_ids].clone()
        else:
            # 部分环境是首次 reset，分别处理
            ids_valid   = env_ids[prev_end_valid]
            ids_invalid = env_ids[~prev_end_valid]

            if len(ids_valid) > 0:
                self.ee_start_pos_sphere[ids_valid] = self.ee_end_pos_sphere[ids_valid].clone()

            if len(ids_invalid) > 0:
                ee_pos_w = self.robot.data.body_pos_w[ids_invalid, self.body_idx]
                origin_pos, quat_yaw = self.get_height_invariant_base_frame(self._env, ids_invalid)
                quat_yaw_inv = math_utils.quat_conjugate(quat_yaw)
                ee_pos_local = math_utils.quat_apply(quat_yaw_inv, ee_pos_w - origin_pos)
                self.ee_start_pos_sphere[ids_invalid] = cart2sphere(ee_pos_local)

        for i in range(self.cfg.max_resample_attempts):
            self._resample_ee_goal_sphere(env_ids)
            # B2-①：碰撞（AABB/地面）+ **可达性** 一起判，任一不合格就重采
            bad_mask = self.collision_check(env_ids) | self.reachability_check(env_ids)
            self._reach_stats["attempts"] += 1
            env_ids = env_ids[bad_mask]
            if len(env_ids) == 0:
                break
        self._resample_ee_goal_orn(init_env_ids)
        self.ee_end_pos_cart[init_env_ids,:] = sphere2cart(self.ee_end_pos_sphere[init_env_ids,:])
        self.pose_end_cart[init_env_ids] = torch.cat(
            [self.ee_end_pos_cart[init_env_ids], self.ee_end_orn_quat[init_env_ids]], dim=-1
        )  # (N, 7)

    def _build_reach_grid(self) -> None:
        """用 FK 采样建"末端位置可达占用栅格"（B2-①）。"""
        names = list(self.robot.data.joint_names)
        with open(self.cfg.urdf_path, "rb") as f:
            urdf_str = f.read()
        chain = pk.build_serial_chain_from_urdf(
            urdf_str, self.cfg.ee_link_name, root_link_name=self.cfg.arm_base_link_name
        )
        chain_joints = list(chain.get_joint_parameter_names())
        missing = [n for n in chain_joints if n not in names]
        if missing:
            raise ValueError(
                f"URDF 链里的关节 {missing} 不在机器人 articulation 里（{names[:8]}...）"
                "⇒ 可达性过滤无法建立，请检查 urdf_path / ee_link_name / arm_base_link_name"
            )
        ids = [names.index(n) for n in chain_joints]
        lim = self.robot.data.joint_pos_limits[0, ids]  # (J, 2)
        lo, hi = lim[:, 0].contiguous(), lim[:, 1].contiguous()
        if not bool(torch.isfinite(lo).all() and torch.isfinite(hi).all()):
            raise ValueError("关节限位里有非有限值 ⇒ 可达性过滤无法建立")
        # 关节余量：只用中间 (1-2m) 的范围建栅格 ⇒ "贴限位才够得到"不算舒服可达
        m = float(getattr(self.cfg, "reach_joint_margin", 0.0))
        m = min(max(m, 0.0), 0.45)
        if m > 0.0:
            rng = (hi - lo)
            lo, hi = lo + m * rng, hi - m * rng
        grid, origin, res = build_reachable_grid(
            urdf_path=self.cfg.urdf_path,
            ee_link_name=self.cfg.ee_link_name,
            root_link_name=self.cfg.arm_base_link_name,
            joint_lower=lo, joint_upper=hi,
            num_samples=int(self.cfg.reach_samples),
            res=float(self.cfg.reach_grid_res),
            dilate=bool(self.cfg.reach_grid_dilate),
            device=self.device,
        )
        self.reach_grid, self.reach_origin, self.reach_res = grid, origin, res
        print(f"[EE reach] 可达栅格：{tuple(grid.shape)} 体素 × {float(res):.3f} m"
              f"（{int(self.cfg.reach_samples)} 次 FK 采样，膨胀={bool(self.cfg.reach_grid_dilate)}）")

    def reachability_check(self, env_ids: torch.Tensor) -> torch.Tensor:
        """判断采样的末端目标位置是否落在**可达栅格**内；返回 True = 不可达，需要重采。

        坐标换算：`ee_end_pos_sphere` 所在坐标系的原点是
        `(arm_base_xy, sampled_height)`（见 `get_height_invariant_base_frame`，Z 是世界系
        固定值），而栅格建在 **arm_base_link 系**下 ⇒ 先加回 origin 的世界位置、再减
        arm_base_link 的世界位置（含逐环境的 Z 差）。
        """
        n = len(env_ids)
        if self.reach_grid is None:
            return torch.zeros(n, dtype=torch.bool, device=self.device)
        origin_pos, _ = self.get_height_invariant_base_frame(self._env, env_ids)
        pos_hi = sphere2cart(self.ee_end_pos_sphere[env_ids])          # 相对 height-invariant 原点
        pos_w = pos_hi + origin_pos                                    # 世界系
        pos_ab = pos_w - self.robot.data.body_pos_w[env_ids, self.arm_base_link_idx]  # arm_base 系
        idx = torch.floor((pos_ab - self.reach_origin) / self.reach_res).long()
        shape = torch.tensor(self.reach_grid.shape, device=self.device)
        inside = ((idx >= 0) & (idx < shape)).all(dim=-1)
        idx_c = torch.clamp(idx, min=torch.zeros(3, dtype=torch.long, device=self.device),
                            max=shape - 1)
        occ = self.reach_grid[idx_c[:, 0], idx_c[:, 1], idx_c[:, 2]]
        bad = (~inside) | (~occ)
        self._reach_stats["checked"] += int(n)
        self._reach_stats["rejected"] += int(bad.sum())
        if (bool(os.environ.get("RL_TRAINING_EE_REACH_DEBUG"))
                and self._reach_stats["checked"] % 20000 < n):
            st = self._reach_stats
            frac = 100.0 * st["rejected"] / max(st["checked"], 1)
            print(f"[EE reach] 已检查 {st['checked']} 个候选目标，其中不可达 "
                  f"{st['rejected']}（{frac:.1f}%）；重采样轮次 {st['attempts']}")
        return bad
    
    @property
    def command(self) -> torch.Tensor:
        """返回当前命令（实现抽象属性方法）"""
        return self.pose_command_b
    
    @property
    def command_local(self) -> torch.Tensor:
        """height-invariant local 坐标，给 obs 用"""
        return self.pose_command_b
    
    def _set_debug_vis_impl(self, debug_vis: bool):
        super()._set_debug_vis_impl(debug_vis)
        if debug_vis:
            if not hasattr(self, "sample_frame_visualizer"):
                # -- goal pose
                self.sample_frame_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
                
            # set their visibility to true
            self.sample_frame_visualizer.set_visibility(True)
        else:
            if hasattr(self, "sample_frame_visualizer"):
                self.sample_frame_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        super()._debug_vis_callback(event)
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        origin_pos, quat_yaw = self.get_height_invariant_base_frame(self._env, torch.arange(self._env.num_envs))
        self.sample_frame_visualizer.visualize(origin_pos,quat_yaw)
        
    
    

@configclass
class HeightInvariantEECommandCfg(mdp.UniformPoseCommandCfg):

    class_type: type = HeightInvariantEECommand

    sampled_height: float = MISSING

    arm_base_link_name: str = MISSING

    @configclass
    class Ranges:
        # 球坐标采样位置范围
        p_l: tuple[float, float] = MISSING       # position_半径 l

        p_pitch: tuple[float, float] = MISSING   # position_pitch p

        p_yaw: tuple[float, float] = MISSING     # position_yaw y

        # 姿态rpy采样范围
        o_roll: tuple[float,float] = MISSING     # orientation_roll

        o_pitch: tuple[float,float] = MISSING    # orientation_pitch

        o_yaw: tuple[float,float] = MISSING      # orientation_yaw

        T_traj: tuple[float, float] = MISSING    # 插值间隔采样范围

        orn_cone_min_scale: float = MISSING      # 锥桶最小收缩范围

    ranges: Ranges = MISSING

    # ⚠️ 2026-10-08（DEF-066）：这两个盒子现在是**高度不变系的局部坐标**（以前被当成世界坐标用，
    # 只有 env 0 有效）。原点在世界 z = `sampled_height`（默认 0.6 m），机体在它**下面**
    # ⇒ z 区间取 [-0.6, -0.05]（地面 0 m ~ 机体顶部 0.55 m）。
    # 想做"正上方禁区"（例如限制抬手高度）就把 z 区间改成正的。
    collision_lower_limits: list = field(default_factory=lambda: [-0.3, -0.3, -0.60])
    collision_upper_limits: list = field(default_factory=lambda: [ 0.3,  0.3, -0.05])
    underground_limit: float = 0.05          # EE z 低于此值视为穿地
    num_collision_check_samples: int = 10    # 路径插值采样点数
    max_resample_attempts: int = 10          # 最大重采样次数

    # ── EE 目标「混合比例」课程（默认 1.0 = 完全采用采样目标 = 原行为）──────────
    # 每次重采样都会把**采样出来的目标**与**这一刻真实的 EE 位姿**（root 系）做混合：
    #     blend = 0   → 目标 = 当前位姿（reset 后即默认位姿）⇒ 机械臂不需要移动
    #     blend = 1   → 目标 = 采样目标（完整任务）
    # 位置用线性混合、姿态用 slerp（`quat_slerp_batch`）。
    #
    # 为什么用"混合"而不是"把 p_l/p_pitch/p_yaw 区间收成一个常数点"来实现 s0：
    # 实测（`probe_ee_default_pose.py`，Flat-WBC，8 envs）默认位姿在 height-invariant
    # 坐标系下是 r0=0.4035±0.0328、仰角 +72.3°±7.6°、方位 +10.0°±42.0°。方位的
    # 逐环境差异主要来自复位时 root 的 roll/pitch 随机化（这个坐标系只保留 yaw），
    # 所以**任何固定常数区间都不能表达"每个环境各自的默认位姿"**；而且
    # `o_*=(0,0)` 对应的姿态是把局部 +z 对齐到位置方向的 `q_align`，与默认姿态
    # 实测差 68.5°±0.6°，即"只锁位置、姿态区间收 0"并不是"姿态也锁默认"。
    # 混合比例方案逐环境精确，且 s3（1.0）严格等于原有采样分布。
    target_blend_pos: float = 1.0
    """位置混合比例 ∈ [0, 1]；1.0 = 原行为。"""

    target_blend_orn: float = 1.0
    """姿态混合比例 ∈ [0, 1]；1.0 = 原行为。"""

    stair_terrain_names: tuple[str, ...] = ()
    """Terrain categories that keep the EE target at the current pose."""

    # ── B2-①：EE 目标的**可达性过滤**（DEF-049 / DEF-054 的遗留主犯）──────────
    # 只查"笛卡尔碰撞盒 + 地面高度"会采到关节超程的目标 ⇒ IK 到不了 ⇒ PD 一直顶
    # （实测 joint4 饱和 46%、超速 84%）。这里用**正向运动学采样**（关节空间均匀采样
    # → FK）建一张"末端位置可达占用栅格"，采样时把栅格外面的目标重采样掉。
    # 只要 `urdf_path` 给了就启用；建不出来会**直接报错**（不做静默降级 —— DEF-048 的教训）。
    urdf_path: str | None = None
    """机械臂 URDF（FK 链用）；None = 不做可达性过滤。"""

    ee_link_name: str | None = None
    """URDF 里末端 link 名（如 "gripper_base"），与 `body_name` 对齐。"""

    reach_samples: int = 200_000
    """关节空间采样次数（建栅格用；一次性的初始化开销）。"""

    reach_grid_res: float = 0.015
    """可达栅格分辨率（m）。1.5 cm ≈ 关节角 1° 在 0.5 m 处的位置误差。"""

    reach_grid_dilate: bool = True
    """是否把占用栅格膨胀一格（给 URDF↔USD 的几何/命名误差留 1 个 cell 的余量）。"""

    reach_joint_margin: float = 0.0
    """建栅格时关节采样范围的内缩比例 ∈ [0, 0.5)。

    0 = 用满关节限位（"贴限位才算够得到"的位置也会被判可达 ⇒ 目标会长期把关节压在限位上，
    实测 joint2 顶限位会到 **94%**）；>0 = 每条关节只用中间 (1-2m) 的范围。

    ⚠️ 实测 **0.1 没有改善**（同一份臂测试：joint2 顶限位 94.2%→93.2%，joint4/5 反而略差）
    ⇒ 默认保持 0。joint2 长期贴限位是**目标分布本身**偏向折叠姿态所致，不是可达性判据的问题，
    要动得改 `p_*` 采样区间（属于任务设计）。"""

import pytorch_kinematics as pk


class FKReachableEECommand(mdp.UniformPoseCommand):
    """通过正向运动学(FK)在关节空间采样，保证末端执行器目标位姿运动学可达。

    与 HeightInvariantEECommand 的区别：
    - HeightInvariantEECommand 在任务空间（球坐标）直接采样EE目标点，
      只做碰撞/地下检测，不保证目标在机械臂的可达工作空间内，姿态也是
      靠"锥形收缩"硬凑出来的近似可达范围。
    - 本类改为在关节空间按各关节限位均匀采样关节角，再用FK计算EE位姿。
      只要关节角在限位内，结果天然运动学可达；姿态也不再需要单独采样，
      直接是FK给出的结果。

    暂不做轨迹插值：目标在 _resample_command 里直接写入 pose_command_b，
    _update_command 是空操作。
    """

    cfg: "FKReachableEECommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        num_envs = env.num_envs
        device = env.device

        # ---- 构建正向运动学链 ----
        with open(cfg.urdf_path, "rb") as f:
            urdf_str = f.read()
        if isinstance(urdf_str, str):
            urdf_str = urdf_str.encode('utf-8')
        self.fk_chain = pk.build_serial_chain_from_urdf(
            urdf_str, cfg.ee_link_name, root_link_name=cfg.arm_base_link_name
        ).to(dtype=torch.float32, device=device)

        self.joint_names = self.fk_chain.get_joint_parameter_names()
        self.num_joints = len(self.joint_names)

        # ---- 关节限位：优先从仿真中的 articulation 读取，保证和实际一致 ----
        robot_joint_names = list(env.scene["robot"].data.joint_names)
        try:
            joint_ids = [robot_joint_names.index(n) for n in self.joint_names]
        except ValueError as e:
            raise ValueError(
                f"FK 链中的关节名称与机器人 articulation 的关节名称不匹配: {e}。"
                "请确认 URDF 关节命名与仿真机器人资产一致，"
                "或在 cfg.joint_limits_override 中手动指定限位。"
            ) from e
        joint_limits = env.scene["robot"].data.joint_pos_limits[0, joint_ids].clone()  # (num_joints, 2)

        if cfg.joint_limits_override is not None:
            for i, name in enumerate(self.joint_names):
                if name in cfg.joint_limits_override:
                    lo, hi = cfg.joint_limits_override[name]
                    joint_limits[i, 0] = lo
                    joint_limits[i, 1] = hi

        self.joint_lower = joint_limits[:, 0].contiguous()
        self.joint_upper = joint_limits[:, 1].contiguous()

        # ---- 状态缓存 ----
        self.sampled_joint_pos = torch.zeros(num_envs, self.num_joints, device=device)
        self.ee_end_pos_cart = torch.zeros(num_envs, 3, device=device)   # 相对 arm_base_link
        self.ee_end_orn_quat = torch.zeros(num_envs, 4, device=device)
        self.pose_end_cart = torch.zeros(num_envs, 7, device=device)

        # ---- 碰撞盒（沿用原来的定义，只检测终点，不做路径检测） ----
        self.collision_lower_limits = torch.tensor(cfg.collision_lower_limits, dtype=torch.float32, device=device)
        self.collision_upper_limits = torch.tensor(cfg.collision_upper_limits, dtype=torch.float32, device=device)
        self.underground_limit = cfg.underground_limit
        self.max_resample_attempts = cfg.max_resample_attempts

        self.arm_base_link_idx = env.scene["robot"].data.body_names.index(cfg.arm_base_link_name)

    # ------------------------------------------------------------------
    def _resample_command(self, env_ids: torch.Tensor):
        n_total = len(env_ids)
        
        # 获取 arm_base_link 在世界坐标系中的位姿
        arm_base_pos_w = self.robot.data.body_pos_w[env_ids, self.arm_base_link_idx]
        arm_base_quat_w = self.robot.data.body_quat_w[env_ids, self.arm_base_link_idx]

        final_joint_pos = torch.zeros(n_total, self.num_joints, device=self.device)
        final_pos_arm_base = torch.zeros(n_total, 3, device=self.device)  # 相对 arm_base_link
        final_quat_arm_base = torch.zeros(n_total, 4, device=self.device)

        remaining_idx = torch.arange(n_total, device=self.device)  # env_ids 内部的局部下标

        for _ in range(self.max_resample_attempts):
            if len(remaining_idx) == 0:
                break

            n = len(remaining_idx)
            u = torch.rand(n, self.num_joints, device=self.device)
            joint_pos = self.joint_lower + u * (self.joint_upper - self.joint_lower)

            # FK 计算末端相对 arm_base_link 的位姿
            pos_arm_base, quat_arm_base = self._forward_kinematics(joint_pos)

            final_joint_pos[remaining_idx] = joint_pos
            final_pos_arm_base[remaining_idx] = pos_arm_base
            final_quat_arm_base[remaining_idx] = quat_arm_base

            if not self.cfg.check_collision:
                break

            # 转换到世界坐标进行碰撞检测
            pos_world = math_utils.quat_apply(
                arm_base_quat_w[remaining_idx], pos_arm_base
            ) + arm_base_pos_w[remaining_idx]
            
            collision_mask = self._check_point_collision(pos_world)
            remaining_idx = remaining_idx[collision_mask]
            # 注意：若 max_resample_attempts 次都没采到无碰撞的解，
            # 剩余 env 会保留最后一次（有碰撞）的采样结果，这点和原实现的行为一致。

        # 保存相对 arm_base_link 的位姿
        self.sampled_joint_pos[env_ids] = final_joint_pos
        self.ee_end_pos_cart[env_ids] = final_pos_arm_base
        self.ee_end_orn_quat[env_ids] = final_quat_arm_base
        self.pose_end_cart[env_ids] = torch.cat([final_pos_arm_base, final_quat_arm_base], dim=-1)

        # ---- 转换为相对 root 坐标系的目标命令 ----
        # 1. 计算末端在世界坐标系中的位姿
        pos_world = math_utils.quat_apply(arm_base_quat_w, final_pos_arm_base) + arm_base_pos_w
        quat_world = math_utils.quat_mul(arm_base_quat_w, final_quat_arm_base)

        # 2. 获取 root 在世界坐标系中的位姿
        root_pos_w = self.robot.data.root_pos_w[env_ids]
        root_quat_w = self.robot.data.root_quat_w[env_ids]

        # 3. 计算末端相对 root 的位姿（这才是最终的控制命令）
        target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
            root_pos_w, root_quat_w, pos_world, quat_world,
        )
        self.pose_command_b[env_ids] = torch.cat([target_pos_b, target_quat_b], dim=-1)

    def _update_command(self):
        """暂不做插值，目标已在 _resample_command 中直接写入 pose_command_b。"""
        pass

    # ------------------------------------------------------------------
    def _forward_kinematics(self, joint_pos: torch.Tensor):
        """批量FK：joint_pos (N, num_joints) -> (pos (N,3), quat_wxyz (N,4))，相对 arm_base_link。"""
        fk_result = self.fk_chain.forward_kinematics(joint_pos)
        mat = fk_result.get_matrix()  # (N, 4, 4)
        pos = mat[:, :3, 3]
        quat = self._matrix_to_quat_wxyz(mat[:, :3, :3])
        return pos, quat

    @staticmethod
    def _matrix_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
        """旋转矩阵 (N,3,3) -> 四元数 (N,4)，wxyz 顺序（数值稳定实现，四种分支）。"""
        n = R.shape[0]
        m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
        m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
        m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]

        trace = m00 + m11 + m22
        quat = torch.zeros(n, 4, device=R.device, dtype=R.dtype)

        cond1 = trace > 0
        cond2 = (~cond1) & (m00 > m11) & (m00 > m22)
        cond3 = (~cond1) & (~cond2) & (m11 > m22)
        cond4 = (~cond1) & (~cond2) & (~cond3)

        if cond1.any():
            s = torch.sqrt(trace[cond1] + 1.0) * 2
            quat[cond1, 0] = 0.25 * s
            quat[cond1, 1] = (m21[cond1] - m12[cond1]) / s
            quat[cond1, 2] = (m02[cond1] - m20[cond1]) / s
            quat[cond1, 3] = (m10[cond1] - m01[cond1]) / s
        if cond2.any():
            s = torch.sqrt(1.0 + m00[cond2] - m11[cond2] - m22[cond2]) * 2
            quat[cond2, 0] = (m21[cond2] - m12[cond2]) / s
            quat[cond2, 1] = 0.25 * s
            quat[cond2, 2] = (m01[cond2] + m10[cond2]) / s
            quat[cond2, 3] = (m02[cond2] + m20[cond2]) / s
        if cond3.any():
            s = torch.sqrt(1.0 + m11[cond3] - m00[cond3] - m22[cond3]) * 2
            quat[cond3, 0] = (m02[cond3] - m20[cond3]) / s
            quat[cond3, 1] = (m01[cond3] + m10[cond3]) / s
            quat[cond3, 2] = 0.25 * s
            quat[cond3, 3] = (m12[cond3] + m21[cond3]) / s
        if cond4.any():
            s = torch.sqrt(1.0 + m22[cond4] - m00[cond4] - m11[cond4]) * 2
            quat[cond4, 0] = (m10[cond4] - m01[cond4]) / s
            quat[cond4, 1] = (m02[cond4] + m20[cond4]) / s
            quat[cond4, 2] = (m12[cond4] + m21[cond4]) / s
            quat[cond4, 3] = 0.25 * s

        return math_utils.normalize(quat)

    def _check_point_collision(self, points_world: torch.Tensor) -> torch.Tensor:
        """单点碰撞盒/地下检测（无路径插值，只查终点）。返回 True = 碰撞，需要重采样。"""
        upper = self.collision_upper_limits
        lower = self.collision_lower_limits

        if upper.dim() == 1:
            in_box = torch.logical_and(
                torch.all(points_world < upper, dim=-1),
                torch.all(points_world > lower, dim=-1),
            )
        else:
            pts = points_world.unsqueeze(1)  # (N, 1, 3)
            in_box = torch.logical_and(
                torch.all(pts < upper, dim=-1),
                torch.all(pts > lower, dim=-1),
            )
            in_box = torch.any(in_box, dim=-1)

        underground = points_world[..., 2] < self.underground_limit
        return in_box | underground

    # ------------------------------------------------------------------
    @property
    def command(self) -> torch.Tensor:
        return self.pose_command_b

    @property
    def command_local(self) -> torch.Tensor:
        return self.pose_command_b


@configclass
class FKReachableEECommandCfg(mdp.UniformPoseCommandCfg):

    class_type: type = FKReachableEECommand

    urdf_path: str = MISSING
    """机械臂 URDF 文件路径，用于构建FK链。"""

    ee_link_name: str = MISSING
    """URDF 中末端执行器 link 名称（FK 链末端）。"""

    arm_base_link_name: str = MISSING
    """URDF 中机械臂基座 link 名称（FK 链根节点，也用于 height-invariant 坐标系原点）。"""

    joint_limits_override: dict | None = None
    """可选：手动覆盖某些关节的采样限位，例如缩小某关节范围避免奇异位形。
    格式: {"joint_name": (lo, hi), ...}"""

    collision_lower_limits: list = field(default_factory=lambda: [-0.3, -0.3, 0.0])
    collision_upper_limits: list = field(default_factory=lambda: [ 0.3,  0.3, 0.5])
    underground_limit: float = 0.05
    max_resample_attempts: int = 10
    check_collision: bool = True

class DiscreteCommandController(CommandTerm):
    """
    Command generator that assigns discrete commands to environments.

    Commands are stored as a list of predefined integers.
    The controller maps these commands by their indices (e.g., index 0 -> 10, index 1 -> 20).
    """

    cfg: DiscreteCommandControllerCfg
    """Configuration for the command controller."""

    def __init__(self, cfg: DiscreteCommandControllerCfg, env: ManagerBasedEnv):
        """
        Initialize the command controller.

        Args:
            cfg: The configuration of the command controller.
            env: The environment object.
        """
        # Initialize the base class
        super().__init__(cfg, env)

        # Validate that available_commands is non-empty
        if not self.cfg.available_commands:
            raise ValueError("The available_commands list cannot be empty.")

        # Ensure all elements are integers
        if not all(isinstance(cmd, int) for cmd in self.cfg.available_commands):
            raise ValueError("All elements in available_commands must be integers.")

        # Store the available commands
        self.available_commands = self.cfg.available_commands

        # Create buffers to store the command
        # -- command buffer: stores discrete action indices for each environment
        self.command_buffer = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

        # -- current_commands: stores a snapshot of the current commands (as integers)
        self.current_commands = [self.available_commands[0]] * self.num_envs  # Default to the first command

    def __str__(self) -> str:
        """Return a string representation of the command controller."""
        return (
            "DiscreteCommandController:\n"
            f"\tNumber of environments: {self.num_envs}\n"
            f"\tAvailable commands: {self.available_commands}\n"
        )

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """Return the current command buffer. Shape is (num_envs, 1)."""
        return self.command_buffer

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        """Update metrics for the command controller."""
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        """Resample commands for the given environments."""
        sampled_indices = torch.randint(
            len(self.available_commands), (len(env_ids),), dtype=torch.int32, device=self.device
        )
        sampled_commands = torch.tensor(
            [self.available_commands[idx.item()] for idx in sampled_indices], dtype=torch.int32, device=self.device
        )
        self.command_buffer[env_ids] = sampled_commands

    def _update_command(self):
        """Update and store the current commands."""
        self.current_commands = self.command_buffer.tolist()


@configclass
class DiscreteCommandControllerCfg(CommandTermCfg):
    """Configuration for the discrete command controller."""

    class_type: type = DiscreteCommandController

    available_commands: list[int] = []
    """
    List of available discrete commands, where each element is an integer.
    Example: [10, 20, 30, 40, 50]
    """


class ArmWeightCommand(CommandTerm):
    cfg: ArmWeightCommandCfg

    def __init__(self, cfg: ArmWeightCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._weight = torch.ones(env.num_envs, 1, device=env.device)
        self._max_weight: float = cfg.init_max_weight
        self._min_weight: float = 0.0

    # ------------------------------------------------------------------
    # 课程接口
    # ------------------------------------------------------------------
    def set_max_weight(self, value: float):
        self._max_weight = float(torch.tensor(value).clamp(0.0, 1.0))
        # min 不能超过 max
        self._min_weight = min(self._min_weight, self._max_weight)

    def set_min_weight(self, value: float):
        self._min_weight = float(torch.tensor(value).clamp(0.0, self._max_weight))

    def get_max_weight(self) -> float:
        return self._max_weight

    def get_min_weight(self) -> float:
        return self._min_weight

    # ------------------------------------------------------------------
    # CommandTerm 接口
    # ------------------------------------------------------------------
    @property
    def command(self) -> torch.Tensor:
        return self._weight

    def _update_command(self):
        pass

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: torch.Tensor):
        low  = self._min_weight
        high = max(self._max_weight, low + 1e-6)
        # 先生成新值，再写回
        new_vals = torch.empty(len(env_ids), device=self._weight.device).uniform_(low, high)
        self._weight[env_ids, 0] = new_vals


@configclass
class ArmWeightCommandCfg(CommandTermCfg):
    class_type: type = ArmWeightCommand

    resampling_time_range: tuple[float, float] = (10.0, 10.0)

    init_max_weight: float = 0.0
    """训练开始时 max_weight 的初始值。"""



class BodyPoseCommand(CommandTerm):
    """生成机身目标 height / pitch / roll 命令。

    默认姿态与随机姿态按 ``rel_default_pose_envs`` 的比例独立采样。随机姿态在
    ``height_range`` / ``pitch_range`` / ``roll_range`` 内逐维均匀采样；默认姿态
    使用 ``default_height`` / ``default_pitch`` / ``default_roll``。
    """

    cfg: BodyPoseCommandCfg

    def __init__(self, cfg: BodyPoseCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        # command buffer: [height, pitch, roll]
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        self.default_pose_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.cfg.asset_cfg.resolve(self._env.scene)
        self.cfg.feet_cfg.resolve(self._env.scene)

    @property
    def _low(self) -> torch.Tensor:
        return torch.tensor(
            [self.cfg.height_range[0], self.cfg.pitch_range[0], self.cfg.roll_range[0]],
            device=self.device,
        )

    @property
    def _high(self) -> torch.Tensor:
        return torch.tensor(
            [self.cfg.height_range[1], self.cfg.pitch_range[1], self.cfg.roll_range[1]],
            device=self.device,
        )
    # ------------------------------------------------------------------
    # 必须实现的抽象方法
    # ------------------------------------------------------------------

    def __str__(self) -> str:
        return (
            f"BodyPoseCommand | envs={self.num_envs} | "
            f"default={self.cfg.rel_default_pose_envs:.2f} "
            f"height~U({self.cfg.height_range[0]},{self.cfg.height_range[1]}) "
            f"pitch~U({self.cfg.pitch_range[0]},{self.cfg.pitch_range[1]}) "
            f"roll~U({self.cfg.roll_range[0]},{self.cfg.roll_range[1]})"
        )

    @property
    def command(self) -> torch.Tensor:
        """shape: (num_envs, 3)  — [height, pitch, roll]"""
        return self._command

    @command.setter
    def command(self, value: torch.Tensor):
        self._command = value

    def _as_env_ids(self, env_ids: Sequence[int] | slice) -> torch.Tensor:
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)[env_ids]
        return torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor):
        """对指定 env 重新采样默认姿态或随机姿态。"""
        env_ids = self._as_env_ids(env_ids)
        n = env_ids.numel()
        if n == 0:
            return

        samples = (
            torch.rand(n, 3, device=self.device) * (self._high - self._low) + self._low
        )
        default_pose_env = torch.rand(n, device=self.device) < self.cfg.rel_default_pose_envs
        if default_pose_env.any():
            samples[default_pose_env] = torch.tensor(
                [self.cfg.default_height, self.cfg.default_pitch, self.cfg.default_roll],
                device=self.device,
            )
        terrain_names = _terrain_names_for_envs(
            self._env,
            env_ids,
            tuple(getattr(self.cfg, "stair_terrain_names", ())),
        )
        if terrain_names is not None:
            stair_mask = torch.tensor(
                [name in self.cfg.stair_terrain_names for name in terrain_names],
                dtype=torch.bool,
                device=self.device,
            )
            if stair_mask.any():
                samples[stair_mask] = torch.tensor(
                    [self.cfg.stair_height, self.cfg.stair_pitch, self.cfg.stair_roll],
                    device=self.device,
                )
                default_pose_env[stair_mask] = True
        self.default_pose_env[env_ids] = default_pose_env
        self._command[env_ids] = samples

    def _update_command(self):
        """每步调用：此处不需要额外逻辑（命令在 resample 时更新）。"""
        pass

    def _update_metrics(self):
        """可选：记录命令统计量用于 tensorboard。"""
        # ------------------------------------------------------------------ #
        # 读取实际 body pose
        # ------------------------------------------------------------------ #
        # 实际高度：root 在世界系下的 z 坐标
        actual_height = compute_base_height_rel_to_feet(
            self._env, self.cfg.asset_cfg, self.cfg.feet_cfg, wheel_radius=self.cfg.feet_radius
        )  # (num_envs,)

        # 实际 pitch / roll：从四元数转欧拉角
        # euler_xyz_from_quat 返回顺序为 (roll, pitch, yaw)，单位 rad
        actual_quat = self._env.scene["robot"].data.root_quat_w                       # (num_envs, 4) — w,x,y,z
        actual_roll, actual_pitch, _ = math_utils.euler_xyz_from_quat(actual_quat)  # (num_envs,) each

        # ------------------------------------------------------------------ #
        # 误差 = 命令 - 实际
        # ------------------------------------------------------------------ #
        height_error = self._command[:, 0] - actual_height
        pitch_error  = self._command[:, 1] - actual_pitch
        roll_error   = self._command[:, 2] - actual_roll

        # MAE：反映平均跟踪精度
        self.metrics["height_error_mean"] = height_error.abs()
        self.metrics["pitch_error_mean"]  = pitch_error.abs()
        self.metrics["roll_error_mean"]   = roll_error.abs()

        # 带符号误差均值：反映系统性偏高 / 偏低趋势
        self.metrics["height_error_bias"] = height_error
        self.metrics["pitch_error_bias"]  = pitch_error
        self.metrics["roll_error_bias"]   = roll_error

        # ── 稳态口径（known_issues #20）：把误差裁剪到 ±clip 再平均 ──────────────
        # 实测：`height_error_bias` 的均值会被"塌陷瞬间"（单次误差 ~0.35 m）拉高，
        # 让人误以为"机器人系统性蹲得比命令低 10~20 cm"，而稳态其实只有 2~3 cm。
        # 这个裁剪版用来单独看"没摔的时候跟得怎么样"；塌陷本身看
        # Episode_Termination/root_height_below_minimum。
        clip = getattr(self.cfg, "steady_error_clip", None)
        if clip is not None:
            self.metrics["height_error_bias_steady"] = height_error.clamp(-clip, clip)

    def _set_debug_vis_impl(self, debug_vis: bool):
        """创建 / 销毁可视化 marker。"""
        if debug_vis:
            # ① 倾斜圆片（绿色）：编码目标 pitch / roll
            if not hasattr(self, "_tilted_disc_visualizer"):
                tilted_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
                    prim_path="/Visuals/BodyPoseCommand/body_pose_disc_tilted",
                )
                self._tilted_disc_visualizer = VisualizationMarkers(tilted_cfg)
            self._tilted_disc_visualizer.set_visibility(True)

            # ② 水平参考圆片（蓝色）：始终水平，仅表示高度
            if not hasattr(self, "_ref_disc_visualizer"):
                ref_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
                    prim_path="/Visuals/BodyPoseCommand/body_pose_disc_ref",
                )
                self._ref_disc_visualizer = VisualizationMarkers(ref_cfg)
            self._ref_disc_visualizer.set_visibility(True)
        else:
            if hasattr(self, "_tilted_disc_visualizer"):
                self._tilted_disc_visualizer.set_visibility(False)
            if hasattr(self, "_ref_disc_visualizer"):
                self._ref_disc_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        """每帧更新 marker 位置和姿态。"""
        if not self.cfg.debug_vis:
            return

        # 获取机器人基座在世界坐标系下的 XY 位置
        root_state = self._env.scene["robot"].data.root_state_w  # (N, 13)
        base_xy = root_state[:, :2]  # (N, 2)
        base_quat = root_state[:, 3:7]       # (N, 4) w, x, y, z

        target_h = self._command[:, 0]  # (N,)
        target_p = self._command[:, 1]  # (N,)  pitch
        target_r = self._command[:, 2]  # (N,)  roll

        zeros = torch.zeros(self.num_envs, device=self.device)

        ref_ground_h = self._env.scene["robot"].data.root_pos_w[:, 2] - compute_base_height_rel_to_feet(
            self._env, self.cfg.asset_cfg, self.cfg.feet_cfg, wheel_radius=self.cfg.feet_radius
        )


        # ---------- 公共：圆片位置（两个圆片同位置）----------
        disc_pos = torch.zeros(self.num_envs, 3, device=self.device)
        disc_pos[:, :2] = base_xy
        disc_pos[:, 2] = target_h + ref_ground_h

        # ---------- 公共：基础旋转（法线朝上，圆片水平）----------
        half_pi = torch.full((self.num_envs,), -torch.pi / 2, device=self.device)
        q_base = math_utils.quat_from_euler_xyz(zeros, half_pi, zeros)  # (N, 4)

        # ---------- 公共：圆片尺寸 ----------
        disc_scale = torch.ones(self.num_envs, 3, device=self.device)
        disc_scale[:, 0] = 0.01   # 法线方向极薄
        disc_scale[:, 1] = 10.0   # 直径 Y
        disc_scale[:, 2] = 1.0    # 直径 Z

        # ---------- ① 倾斜圆片（绿色）：叠加机器人完整姿态 + 本体命令 ----------
        # 1. 从基座四元数提取欧拉角，得到每个机器人的偏航角 yaw
        roll, pitch, yaw = math_utils.euler_xyz_from_quat(base_quat)  # 每个 (N,)
        # 注意：返回的 roll/pitch 是机器人当前的实际倾斜，但我们不需要它们，只需要 yaw

        # 2. 机器人偏航的旋转四元数 (绕世界 Z 轴旋转，将本体命令转到世界)
        q_yaw = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)   # (N, 4)

        # 3. 本体命令的四元数 (roll, pitch, yaw=0)
        q_body_cmd = math_utils.quat_from_euler_xyz(target_r, target_p, zeros)  # (N, 4)

        # 4. 组合：先本体命令，再旋转到世界坐标系 -> q_world = q_yaw * q_body_cmd
        q_target_world = math_utils.quat_mul(q_yaw, q_body_cmd)      # (N, 4)

        # 5. 最终圆片旋转：先变成水平 (q_base)，再转到目标世界姿态
        tilted_quat = math_utils.quat_mul(q_target_world, q_base)    # (N, 4)

        self._tilted_disc_visualizer.visualize(disc_pos, tilted_quat, disc_scale)

        # ---------- ② 水平参考圆片（蓝色）：始终保持水平，仅反映高度 ----------
        self._ref_disc_visualizer.visualize(disc_pos, q_base, disc_scale)


@configclass
class BodyPoseCommandCfg(CommandTermCfg):
    """BodyPoseCommand 的配置。"""

    class_type: type = BodyPoseCommand

    # ---- 默认姿态（直立）----
    default_height: float = 0.513
    default_pitch: float = 0.0
    default_roll: float = 0.0

    # 默认姿态占比；其余 env 在下面的范围内随机采样。
    rel_default_pose_envs: float = 0.0

    # ---- height（机身高度，单位 m）----
    # 正常站立高度约 0.513 m，蹲下约 0.35 m
    height_range: tuple = (0.33, 0.65) # 截断区间 [最低蹲伏, 最高]

    # ---- pitch（前后俯仰，单位 rad）----
    # 正值 = 机头抬起，负值 = 俯身
    pitch_range: tuple = (-0.35, 0.35) # ±20°

    # ---- roll（左右侧倾，单位 rad）----
    roll_range:  tuple = (-0.25, 0.25) # ±14°

    # ---- 继承自 CommandTermCfg ----
    resampling_time_range: tuple = (10.0, 10.0)  # 每 10~10 s 重采样一次
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*wheel")
    # 足端轮的半径（m）：传给 `compute_base_height_rel_to_feet` 把“base 相对轮心”换算成
    # “base 相对地面”。默认 0.09 保持 M20 行为；AS2W-PiperX 实测 0.0774。
    feet_radius: float = 0.09
    debug_vis: bool = False

    # 稳态高度误差的裁剪阈值（m）：非 None 时额外记录
    # `Metrics/body_pose/height_error_bias_steady` = 把误差裁剪到 ±clip 后的均值。
    # 用途：`height_error_bias` 的均值会被塌陷瞬间（±0.3 m 级）拉偏，见 known_issues #20。
    steady_error_clip: float | None = None

    stair_terrain_names: tuple[str, ...] = ()
    """Terrain categories that force a fixed, simplified body pose."""

    stair_height: float = 0.513
    stair_pitch: float = 0.0
    stair_roll: float = 0.0
