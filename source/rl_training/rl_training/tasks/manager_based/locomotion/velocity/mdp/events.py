# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause
# 
# # Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def align_joint_velocity_limits(
    env: ManagerBasedEnv,
    # 框架要求：事件函数前两个位置参数必须是 (env, env_ids)，且 env_ids **不能有默认值**
    # （否则 `manager_base._prepare_term` 的参数集合校验会失败，报 "... but received ..."）
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scale: float = 1.0,
    joint_names: list[str] | None = None,
) -> None:
    """把**引擎级**的关节速度上限对齐到 actuator cfg 的 `velocity_limit`（DEF-065 / B2-⑤ 遗留）。

    为什么需要：本资产 USD 里 `maxJointVelocity` 对臂关节是 **5 rad/s**（joint6 是 3），
    而 actuator cfg 写的是 3.0 —— 但 `DelayedPDActuator` **不拿这个值限速**
    （只用于力矩裁剪），所以实测臂关节 `|qd|` p99 恒为 **5.0**（贴 USD 上限）、
    超速时间占比 33%，改 PD 参数也治不了（DEF-064 §4）。
    这里用 `Articulation.write_joint_velocity_limit_to_sim` 把 PhysX 的 DOF max velocity
    改成 actuator 的值 —— PhysX 在超速时**会主动制动**关节，于是仿真至少在"速度上限"
    这一条上与真机一致（真机 Piper 的关节速度限幅就是 3 rad/s 量级）。

    Args:
        scale: 对齐系数；`<= 0` 表示跳过（复现旧行为）；>1 可放宽（调试/消融用）。
        joint_names: 只对齐这些关节（正则全匹配，如 `["arm_joint.*"]`）；
            `None` = 全部关节。**默认只用于臂关节** —— 腿/轮不动，避免扰动已训好的运动策略。
    """
    import re

    if scale is None or float(scale) <= 0.0:
        return
    robot = env.scene[asset_cfg.name]
    n_set = 0
    for act in robot.actuators.values():
        all_jn = list(getattr(act, "joint_names", []) or [])
        if not all_jn:
            continue
        buf = getattr(act, "velocity_limit", None)
        if buf is None:
            continue
        v = torch.as_tensor(buf, dtype=torch.float32)
        if v.dim() >= 2:          # actuator 实例上是 (num_envs, num_joints)
            v = v[0]
        v = v.flatten()
        if v.numel() < len(all_jn):
            v = v.expand(len(all_jn))
        table = {n: float(v[i]) for i, n in enumerate(all_jn)}
        jn = all_jn
        if joint_names is not None:
            pats = [re.compile(p) for p in joint_names]
            jn = [n for n in all_jn if any(p.fullmatch(n) for p in pats)]
        if not jn:
            continue
        v_sel = torch.tensor([table[n] for n in jn], dtype=torch.float32)
        ids, _ = robot.find_joints(jn)
        robot.write_joint_velocity_limit_to_sim(
            (v_sel * float(scale)).to(robot.device), joint_ids=ids
        )
        n_set += len(jn)
    print(f"[limits] 已把 {n_set} 个关节的**引擎**速度上限对齐到 actuator cfg（scale={scale}）")


def randomize_rigid_body_inertia(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    inertia_distribution_params: tuple[float, float],
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """Randomize the inertia tensors of the bodies by adding, scaling, or setting random values.

    This function allows randomizing only the diagonal inertia tensor components (xx, yy, zz) of the bodies.
    The function samples random values from the given distribution parameters and adds, scales, or sets the values
    into the physics simulation based on the operation.

    .. tip::
        This function uses CPU tensors to assign the body inertias. It is recommended to use this function
        only during the initialization of the environment.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    # resolve body indices
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # get the current inertia tensors of the bodies (num_assets, num_bodies, 9 for articulations or 9 for rigid objects)
    inertias = asset.root_physx_view.get_inertias()

    # apply randomization on default values
    inertias[env_ids[:, None], body_ids, :] = asset.data.default_inertia[env_ids[:, None], body_ids, :].clone()

    # randomize each diagonal element (xx, yy, zz -> indices 0, 4, 8)
    for idx in [0, 4, 8]:
        # Extract and randomize the specific diagonal element
        randomized_inertias = _randomize_prop_by_op(
            inertias[:, :, idx],
            inertia_distribution_params,
            env_ids,
            body_ids,
            operation,
            distribution,
        )
        # Assign the randomized values back to the inertia tensor
        inertias[env_ids[:, None], body_ids, idx] = randomized_inertias[env_ids[:, None], body_ids]

    # set the inertia tensors into the physics simulation
    asset.root_physx_view.set_inertias(inertias, env_ids)


def randomize_com_positions(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    com_distribution_params: tuple[float, float],
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """Randomize the center of mass (COM) positions for the rigid bodies.

    This function allows randomizing the COM positions of the bodies in the physics simulation. The positions can be
    randomized by adding, scaling, or setting random values sampled from the specified distribution.

    .. tip::
        This function is intended for initialization or offline adjustments, as it modifies physics properties directly.

    Args:
        env (ManagerBasedEnv): The simulation environment.
        env_ids (torch.Tensor | None): Specific environment indices to apply randomization, or None for all environments.
        asset_cfg (SceneEntityCfg): The configuration for the target asset whose COM will be randomized.
        com_distribution_params (tuple[float, float]): Parameters of the distribution (e.g., min and max for uniform).
        operation (Literal["add", "scale", "abs"]): The operation to apply for randomization.
        distribution (Literal["uniform", "log_uniform", "gaussian"]): The distribution to sample random values from.
    """
    # Extract the asset (Articulation or RigidObject)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    # Resolve environment indices
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    # Resolve body indices
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # Get the current COM offsets (num_assets, num_bodies, 3)
    com_offsets = asset.root_physx_view.get_coms()

    for dim_idx in range(3):  # Randomize x, y, z independently
        randomized_offset = _randomize_prop_by_op(
            com_offsets[:, :, dim_idx],
            com_distribution_params,
            env_ids,
            body_ids,
            operation,
            distribution,
        )
        com_offsets[env_ids[:, None], body_ids, dim_idx] = randomized_offset[env_ids[:, None], body_ids]

    # Set the randomized COM offsets into the simulation
    asset.root_physx_view.set_coms(com_offsets, env_ids)


"""
Internal helper functions.
"""


def _randomize_prop_by_op(
    data: torch.Tensor,
    distribution_parameters: tuple[float | torch.Tensor, float | torch.Tensor],
    dim_0_ids: torch.Tensor | None,
    dim_1_ids: torch.Tensor | slice,
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"],
) -> torch.Tensor:
    """Perform data randomization based on the given operation and distribution.

    Args:
        data: The data tensor to be randomized. Shape is (dim_0, dim_1).
        distribution_parameters: The parameters for the distribution to sample values from.
        dim_0_ids: The indices of the first dimension to randomize.
        dim_1_ids: The indices of the second dimension to randomize.
        operation: The operation to perform on the data. Options: 'add', 'scale', 'abs'.
        distribution: The distribution to sample the random values from. Options: 'uniform', 'log_uniform'.

    Returns:
        The data tensor after randomization. Shape is (dim_0, dim_1).

    Raises:
        NotImplementedError: If the operation or distribution is not supported.
    """
    # resolve shape
    # -- dim 0
    if dim_0_ids is None:
        n_dim_0 = data.shape[0]
        dim_0_ids = slice(None) # type: ignore
    else:
        n_dim_0 = len(dim_0_ids)
        if not isinstance(dim_1_ids, slice):
            dim_0_ids = dim_0_ids[:, None]
    # -- dim 1
    if isinstance(dim_1_ids, slice):
        n_dim_1 = data.shape[1]
    else:
        n_dim_1 = len(dim_1_ids)

    # resolve the distribution
    if distribution == "uniform":
        dist_fn = math_utils.sample_uniform
    elif distribution == "log_uniform":
        dist_fn = math_utils.sample_log_uniform
    elif distribution == "gaussian":
        dist_fn = math_utils.sample_gaussian
    else:
        raise NotImplementedError(
            f"Unknown distribution: '{distribution}' for joint properties randomization."
            " Please use 'uniform', 'log_uniform', 'gaussian'."
        )
    # perform the operation
    if operation == "add":
        data[dim_0_ids, dim_1_ids] += dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    elif operation == "scale":
        data[dim_0_ids, dim_1_ids] *= dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    elif operation == "abs":
        data[dim_0_ids, dim_1_ids] = dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    else:
        raise NotImplementedError(
            f"Unknown operation: '{operation}' for property randomization. Please use 'add', 'scale', or 'abs'."
        )
    return data


def bad_orientation_2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # type: ignore
    limit_angle: float = 0.8,
) -> torch.Tensor:
    """机体相对竖直方向的**总倾角**超过 ``limit_angle``（弧度）时终止。

    倾角由投影重力与机体 z 轴的夹角给出：
    ``tilt = acos(clamp(-projected_gravity_b[:, 2], -1, 1))``
    （直立时 0，侧躺 90°，翻过来 180°），因此是**旋转不变**的。

    历史与修正
    ----------
    旧实现是

        (projected_gravity_b[:, 2] > 0) | (projected_gravity_b[:, :2].abs() > 0.5).any(-1)

    因为 ``|g| = 1``，``|g_x| > 0.5`` 等价于「绕单轴倾斜约 30°」
    （``arcsin(0.5) = 30°``）。这条边界在 g_xy 平面里是个**方形**而不是圆：
    沿 x/y 倾斜 30° 就终止，沿 xy 对角要 45° 才终止 —— 方向不同、宽容度不同。

    30° 对本任务的命令空间来说太紧：``body_pose`` 的 pitch 命令范围是 ±0.35 rad(20°)、
    roll ±0.25 rad(14°)，两者叠加的名义倾角已达 0.427 rad(24.5°)，距离 30° 只剩
    ~5.5°；而实测跟踪误差（``Metrics/body_pose/*_error_mean``）本身就有
    0.13~0.38 rad(7.5~21.6°)，**比这个余量还大** —— 于是正常的跟踪误差会被判成"摔倒"。
    实测（history_adaptation/2026-09-18_19-33-47）：``bad_orientation_2`` 占终止的
    62.7%（早期 96.6%），是时长的实际瓶颈。

    现在默认 ``limit_angle = 0.8 rad (45.8°)``：与仓库里另一处
    ``bad_orientation(limit_angle=0.8)`` 保持一致，比旧的 30° 明显放宽、
    但仍能拦住真摔（侧躺 90°、翻倒 180°），并且是旋转不变的。

    Args:
        limit_angle: 允许的最大总倾角（弧度）。0.8≈45.8°，1.0≈57.3°（更宽松）。
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    tilt = torch.acos(torch.clamp(-asset.data.projected_gravity_b[:, 2], -1.0, 1.0))
    return tilt > limit_angle
