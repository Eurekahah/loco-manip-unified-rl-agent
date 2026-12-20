# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import re

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from .utils import compute_base_height_rel_to_feet

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    # compute the error
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - asset.data.root_lin_vel_b[:, :2]),
        dim=1,
    )
    reward = torch.exp(-lin_vel_error / std**2) / 2 + torch.exp(-lin_vel_error / 0.1) / 2
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def track_lin_vel_xy_single_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Track planar body-frame velocity with one exponential kernel."""
    asset = env.scene[asset_cfg.name]
    error = env.command_manager.get_command(command_name)[:, :2] - asset.data.root_lin_vel_b[:, :2]
    return torch.exp(-error.square().sum(dim=1) / std**2)


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    # compute the error
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_b[:, 2])
    reward = torch.exp(-ang_vel_error / std**2)
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def opposite_base_velocity(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize base motion opposite to the commanded forward direction.

    The stair tasks use a non-negative ``vx`` command.  A blind policy can
    otherwise learn to lean into a riser and command a negative body velocity
    while the wheel is still trying to drive forward.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, 0]
    velocity = asset.data.root_lin_vel_b[:, 0]
    active = command.abs() > command_threshold
    return torch.clamp(-torch.sign(command) * velocity, min=0.0) * active.float()


def opposite_wheel_velocity(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize wheel velocity opposite to the commanded forward direction."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, 0]
    wheel_velocity = asset.data.joint_vel[:, asset_cfg.joint_ids]
    active = command.abs() > command_threshold
    violation = torch.clamp(-torch.sign(command).unsqueeze(-1) * wheel_velocity, min=0.0)
    return violation.sum(dim=1) * active.float()


def wheel_spin_excess(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*wheel"),
    wheel_radius: float = 0.0774,
    speed_margin: float = 0.1,
    slip_ratio: float = 0.8,
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize wheel spin that is not explained by foot translation.

    This suppresses the common stair exploit where the policy keeps the wheel
    spinning against a riser while the body is nearly stationary.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, 0]
    wheel_surface_speed = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids]) * wheel_radius
    foot_speed = torch.linalg.norm(asset.data.body_lin_vel_w[:, feet_cfg.body_ids, :2], dim=-1)
    excess = torch.clamp(slip_ratio * wheel_surface_speed - foot_speed - speed_margin, min=0.0)
    active = command.abs() > command_threshold
    return excess.sum(dim=1) * active.float()


def track_lin_vel_xy_yaw_frame_exp(
    env, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) in the gravity aligned robot frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]), dim=1
    )
    reward = torch.exp(-lin_vel_error / std**2)
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def track_ang_vel_z_world_exp(
    env, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) in world frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w[:, 2])
    reward = torch.exp(-ang_vel_error / std**2)
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward

def body_height_tracking(
    env: ManagerBasedRLEnv,
    command_name: str = "body_pose",
    std: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*wheel"),
    feet_radius: float = 0.09,
) -> torch.Tensor:
    """机身高度跟踪奖励（高斯核，误差越小奖励越高）。"""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 3)
    target_h = cmd[:, 0]

    actual_h = compute_base_height_rel_to_feet(env, asset_cfg, feet_cfg, wheel_radius=feet_radius)  # z 高度
    error = (actual_h - target_h).pow(2)
    return torch.exp(-error / (2 * std ** 2))


def body_pitch_tracking(
    env: ManagerBasedRLEnv,
    command_name: str = "body_pose",
    std: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """机身 pitch 跟踪奖励。"""

    from isaaclab.utils.math import euler_xyz_from_quat
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 3)
    target_p = cmd[:, 1]

    quat = asset.data.root_quat_w  # (N, 4) w,x,y,z
    _, actual_p, _ = euler_xyz_from_quat(quat)  # roll, pitch, yaw

    error = (actual_p - target_p).pow(2)
    return torch.exp(-error / (2 * std ** 2))


def body_roll_tracking(
    env: ManagerBasedRLEnv,
    command_name: str = "body_pose",
    std: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """机身 roll 跟踪奖励。"""
    from isaaclab.utils.math import euler_xyz_from_quat
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 3)
    target_r = cmd[:, 2]

    quat = asset.data.root_quat_w  # (N, 4) w,x,y,z
    actual_r, _, _ = euler_xyz_from_quat(quat)  # roll, pitch, yaw

    error = (actual_r - target_r).pow(2)
    return torch.exp(-error / (2 * std ** 2))

def joint_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward joint_power"""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # compute the reward
    reward = torch.sum(
        torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids] * asset.data.applied_torque[:, asset_cfg.joint_ids]),
        dim=1,
    )
    return reward


def stand_still_without_cmd(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint positions that deviate from the default one when no command."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # compute out of limits constraints
    diff_angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    reward = torch.sum(torch.abs(diff_angle), dim=1)
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) < command_threshold
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward

def joint_pos_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    running_reward = torch.linalg.norm(
        (asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]), dim=1
    )
    reward = torch.where(
        torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
        running_reward,
        stand_still_scale * running_reward,
    )
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward

def joint_pos_penalty_wbc(
    env: ManagerBasedRLEnv,
    command_name: str,
    pose_command_name: str,           # 新增
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
    pose_command_threshold: float = 0.05,
    default_height: float = 0.513,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]

    vel_cmd  = env.command_manager.get_command(command_name)
    pose_cmd = env.command_manager.get_command(pose_command_name)

    cmd_norm  = torch.linalg.norm(vel_cmd, dim=1)
    body_vel  = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)

    default_pose = vel_cmd.new_tensor([default_height, 0.0, 0.0])
    pose_is_default = torch.linalg.norm(pose_cmd - default_pose, dim=1) < pose_command_threshold

    running_reward = torch.linalg.norm(
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        dim=1,
    )

    # 只有速度小 且 姿态也是默认值，才用大scale
    is_truly_still = (
        (cmd_norm < command_threshold)
        & (body_vel < velocity_threshold)
        & pose_is_default
    )

    reward = torch.where(is_truly_still, stand_still_scale * running_reward, running_reward)
    return reward

def wheel_vel_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    velocity_threshold: float,
    command_threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    joint_vel = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_air = contact_sensor.compute_first_air(env.step_dt)[:, sensor_cfg.body_ids]
    running_reward = torch.sum(in_air * joint_vel, dim=1)
    standing_reward = torch.sum(joint_vel, dim=1)
    reward = torch.where(
        torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
        running_reward,
        standing_reward,
    )
    return reward


class GaitReward(ManagerTermBase):
    """Gait enforcing reward term for quadrupeds.

    This reward penalizes contact timing differences between selected foot pairs defined in :attr:`synced_feet_pair_names`
    to bias the policy towards a desired gait, i.e trotting, bounding, or pacing. Note that this reward is only for
    quadrupedal gaits with two pairs of synchronized feet.
    """

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        """Initialize the term.

        Args:
            cfg: The configuration of the reward.
            env: The RL environment instance.
        """
        super().__init__(cfg, env)
        self.std: float = cfg.params["std"]
        self.command_name: str = cfg.params["command_name"]
        self.max_err: float = cfg.params["max_err"]
        self.velocity_threshold: float = cfg.params["velocity_threshold"]
        self.command_threshold: float = cfg.params["command_threshold"]
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        # match foot body names with corresponding foot body ids
        synced_feet_pair_names = cfg.params["synced_feet_pair_names"]
        if (
            len(synced_feet_pair_names) != 2
            or len(synced_feet_pair_names[0]) != 2
            or len(synced_feet_pair_names[1]) != 2
        ):
            raise ValueError("This reward only supports gaits with two pairs of synchronized feet, like trotting.")
        synced_feet_pair_0 = self.contact_sensor.find_bodies(synced_feet_pair_names[0])[0]
        synced_feet_pair_1 = self.contact_sensor.find_bodies(synced_feet_pair_names[1])[0]
        self.synced_feet_pairs = [synced_feet_pair_0, synced_feet_pair_1]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std: float,
        command_name: str,
        max_err: float,
        velocity_threshold: float,
        command_threshold: float,
        synced_feet_pair_names,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        """Compute the reward.

        This reward is defined as a multiplication between six terms where two of them enforce pair feet
        being in sync and the other four rewards if all the other remaining pairs are out of sync

        Args:
            env: The RL environment instance.
        Returns:
            The reward value.
        """
        # for synchronous feet, the contact (air) times of two feet should match
        sync_reward_0 = self._sync_reward_func(self.synced_feet_pairs[0][0], self.synced_feet_pairs[0][1])
        sync_reward_1 = self._sync_reward_func(self.synced_feet_pairs[1][0], self.synced_feet_pairs[1][1])
        sync_reward = sync_reward_0 * sync_reward_1
        # for asynchronous feet, the contact time of one foot should match the air time of the other one
        async_reward_0 = self._async_reward_func(self.synced_feet_pairs[0][0], self.synced_feet_pairs[1][0])
        async_reward_1 = self._async_reward_func(self.synced_feet_pairs[0][1], self.synced_feet_pairs[1][1])
        async_reward_2 = self._async_reward_func(self.synced_feet_pairs[0][0], self.synced_feet_pairs[1][1])
        async_reward_3 = self._async_reward_func(self.synced_feet_pairs[1][0], self.synced_feet_pairs[0][1])
        async_reward = async_reward_0 * async_reward_1 * async_reward_2 * async_reward_3
        # only enforce gait if cmd > 0
        cmd = torch.linalg.norm(env.command_manager.get_command(self.command_name), dim=1)
        body_vel = torch.linalg.norm(self.asset.data.root_com_lin_vel_b[:, :2], dim=1)
        reward = torch.where(
            torch.logical_or(cmd > self.command_threshold, body_vel > self.velocity_threshold),
            sync_reward * async_reward,
            0.0,
        )
        # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
        return reward

    """
    Helper functions.
    """

    def _sync_reward_func(self, foot_0: int, foot_1: int) -> torch.Tensor:
        """Reward synchronization of two feet."""
        air_time = self.contact_sensor.data.current_air_time
        contact_time = self.contact_sensor.data.current_contact_time
        # penalize the difference between the most recent air time and contact time of synced feet pairs.
        se_air = torch.clip(torch.square(air_time[:, foot_0] - air_time[:, foot_1]), max=self.max_err**2)
        se_contact = torch.clip(torch.square(contact_time[:, foot_0] - contact_time[:, foot_1]), max=self.max_err**2)
        return torch.exp(-(se_air + se_contact) / self.std)

    def _async_reward_func(self, foot_0: int, foot_1: int) -> torch.Tensor:
        """Reward anti-synchronization of two feet."""
        air_time = self.contact_sensor.data.current_air_time
        contact_time = self.contact_sensor.data.current_contact_time
        # penalize the difference between opposing contact modes air time of feet 1 to contact time of feet 2
        # and contact time of feet 1 to air time of feet 2) of feet pairs that are not in sync with each other.
        se_act_0 = torch.clip(torch.square(air_time[:, foot_0] - contact_time[:, foot_1]), max=self.max_err**2)
        se_act_1 = torch.clip(torch.square(contact_time[:, foot_0] - air_time[:, foot_1]), max=self.max_err**2)
        return torch.exp(-(se_act_0 + se_act_1) / self.std)


def joint_mirror(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        # Cache joint positions for all pairs
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair] for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    # Iterate over all joint pairs
    for joint_pair in env.joint_mirror_joints_cache:
        # Calculate the difference for each pair and add to the total reward
        diff = torch.sum(
            torch.square(asset.data.joint_pos[:, joint_pair[0][0]] - asset.data.joint_pos[:, joint_pair[1][0]]),
            dim=-1,
        )
        reward += diff
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


# ---------------------------------------------------------------------------
# `action_mirror` / `action_sync` **2026-09-30 删除**（known_issues ⑧，
# docs/review/DEFECT_LOG_zh.md DEF-034）。原因：
#   1. 两者拿 `asset.find_joints(...)`（**articulation 关节 id**）去索引
#      `env.action_manager.action`，但动作向量是按**动作项自己的列序**排的
#      （本机型 = 12 腿(fl,fr,hl,hr) + 4 轮），两套下标不一致 ⇒ 打开 weight 就会算错；
#   2. 配置里的关节名（`FR_hip_joint` / `RL_thigh_joint` …）是 Go1 风格，本机型不存在
#      （M20 用 `fl_hipx_joint` …）⇒ 一打开就抛"找不到关节"。
#   3. 动作层的左右对称意义不大：同样的目的已由**状态层**的 `joint_mirror_signed`
#      （带符号约定、4 对镜像，见 DEF-027）实现。
# ---------------------------------------------------------------------------


# def feet_air_time(
#     env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
# ) -> torch.Tensor:
#     """Reward long steps taken by the feet using L2-kernel.

#     This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
#     that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
#     the time for which the feet are in the air.

#     If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
#     """
#     # extract the used quantities (to enable type-hinting)
#     contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
#     # compute the reward
#     first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
#     last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
#     reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
#     # no reward for zero command
#     reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
#     # print(torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1), "command norm")
#     reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    # return reward

# def feet_air_time(
#     env: ManagerBasedRLEnv,
#     asset_cfg: SceneEntityCfg,
#     sensor_cfg: SceneEntityCfg,
#     mode_time: float,
#     velocity_threshold: float,
# ) -> torch.Tensor:
#     """Reward longer feet air and contact time."""
#     # extract the used quantities (to enable type-hinting)
#     contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
#     asset: Articulation = env.scene[asset_cfg.name]
#     if contact_sensor.cfg.track_air_time is False:
#         raise RuntimeError("Activate ContactSensor's track_air_time!")
#     # compute the reward
#     current_air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
#     current_contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]

#     t_max = torch.max(current_air_time, current_contact_time)
#     t_min = torch.clip(t_max, max=mode_time)
#     stance_cmd_reward = torch.clip(current_contact_time - current_air_time, -mode_time, mode_time)
#     cmd = torch.norm(env.command_manager.get_command("base_velocity"), dim=1).unsqueeze(dim=1).expand(-1, 4)
#     body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1).unsqueeze(dim=1).expand(-1, 4)
#     reward = torch.where(
#         torch.logical_or(cmd > 0.0, body_vel > velocity_threshold),
#         torch.where(t_max < mode_time, t_min, 0),
#         stance_cmd_reward,
#     )
#     return torch.sum(reward, dim=1)


def feet_air_time_positive_biped(env, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_air_time_variance_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize variance in the amount of time each foot spends in the air/on the ground relative to each other"""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    reward = torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(
        torch.clip(last_contact_time, max=0.5), dim=1)
    # print(last_air_time, "last air time")
    # print(last_contact_time, "last contact time")
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward




def feet_contact(
    env: ManagerBasedRLEnv, command_name: str, expect_contact_num: int, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward feet contact"""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    contact_num = torch.sum(contact, dim=1)
    reward = (contact_num != expect_contact_num).float()
    # no reward for zero command
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.5
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_contact_without_cmd(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward feet contact"""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    # print(contact, "contact")
    reward = torch.sum(contact, dim=-1).float()
    # print(reward, "reward after sum")
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) < 0.5
    # print(env.command_manager.get_command(command_name), "env.command_manager.get_command(command_name)")
    # print(reward, "reward after multiply")
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    # Penalize feet hitting vertical surfaces
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_clearance(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    nominal_foot_height: float = -0.3692,
    min_clearance: float = 0.02,
    max_clearance: float = 0.12,
) -> torch.Tensor:
    """Reward swing feet that lift above the nominal stance height.

    The foot height is measured in the body frame relative to ``nominal_foot_height``
    (wheel center height minus base height for AS2W). Only feet that are **not** in
    contact contribute, and the contribution saturates at ``max_clearance`` so the
    term cannot be gamed by jumping. On flat ground the nominal rolling height gives
    exactly zero reward (and no penalty), which keeps this shaping local to stairs.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    in_contact = contact_forces.norm(dim=-1).amax(dim=1) > 1.0

    foot_offset_w = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_pos_w[:, None, :]
    root_quat = asset.data.root_quat_w[:, None, :].expand(-1, len(asset_cfg.body_ids), -1)
    foot_pos_b = math_utils.quat_apply_inverse(root_quat, foot_offset_w)
    clearance = foot_pos_b[:, :, 2] - nominal_foot_height
    clearance = torch.clamp(clearance - min_clearance, min=0.0, max=max_clearance)
    reward = torch.sum(clearance * (~in_contact).float(), dim=1)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    return reward


def feet_air_time_capped(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    max_bonus: float = 0.1,
    signed: bool = False,
) -> torch.Tensor:
    """Reward swing time above a threshold, capped to prevent unnaturally slow steps."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    bonus = torch.clamp(last_air_time - threshold, min=None if signed else 0.0, max=max_bonus)
    reward = torch.sum(bonus * first_contact, dim=1)
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    return reward


def feet_clearance_above_stance(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_clearance: float = 0.02,
    max_clearance: float = 0.10,
    speed_scale: float = 0.2,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Reward swing wheels that clear the lowest loaded wheel.

    Heights are measured along world vertical in a yaw-aligned body frame. Using
    the lowest loaded wheel instead of a fixed nominal height avoids rewarding a
    constant body-frame offset on stairs and remains meaningful when climbing.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    foot_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    n_env, n_feet = foot_pos_w.shape[:2]
    rel_w = foot_pos_w - asset.data.root_pos_w[:, None, :]
    quat = math_utils.yaw_quat(asset.data.root_quat_w)[:, None, :].expand(-1, n_feet, -1).reshape(-1, 4)
    foot_z_b = math_utils.quat_apply_inverse(quat, rel_w.reshape(-1, 3)).reshape(n_env, n_feet, 3)[..., 2]

    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    in_contact = forces.norm(dim=-1).amax(dim=1) > contact_threshold
    stance_z = torch.where(in_contact, foot_z_b, torch.full_like(foot_z_b, float("inf"))).min(dim=1).values
    stance_z = torch.where(torch.isfinite(stance_z), stance_z, foot_z_b.min(dim=1).values)

    clearance = foot_z_b - stance_z[:, None]
    clearance = torch.clamp(clearance - min_clearance, min=0.0, max=max_clearance)
    foot_speed_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
    swing_weight = torch.tanh(foot_speed_xy / speed_scale) * (~in_contact).float()
    reward = torch.sum(clearance * swing_weight, dim=1)
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    return reward


def velocity_stall(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    fraction: float = 0.5,
    min_command: float = 0.1,
) -> torch.Tensor:
    """Penalize forward-speed shortfall so parking against a riser cannot be safe."""
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, :2]
    command_speed = torch.norm(command, dim=1)
    velocity = asset.data.root_lin_vel_b[:, :2]
    speed_along_command = torch.sum(velocity * command, dim=1) / command_speed.clamp(min=1.0e-6)
    shortfall = torch.clamp(fraction * command_speed - speed_along_command, min=0.0)
    return shortfall * (command_speed > min_command).float()


def excessive_negative_foot_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1000.0,
) -> torch.Tensor:
    """Terminate deep wheel penetration detected as a large negative contact force."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, 2]
    return torch.amin(forces_z, dim=(1, 2)) < -threshold


def feet_distance_y_exp(
    env: ManagerBasedRLEnv, stance_width: float, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    cur_footsteps_translated = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_link_pos_w[
        :, :
    ].unsqueeze(1)
    n_feet = len(asset_cfg.body_ids)
    footsteps_in_body_frame = torch.zeros(env.num_envs, n_feet, 3, device=env.device)
    for i in range(n_feet):
        footsteps_in_body_frame[:, i, :] = math_utils.quat_apply(
            math_utils.quat_conjugate(asset.data.root_link_quat_w), cur_footsteps_translated[:, i, :]
        )
    side_sign = torch.tensor(
        [1.0 if i % 2 == 0 else -1.0 for i in range(n_feet)],
        device=env.device,
    )
    stance_width_tensor = stance_width * torch.ones([env.num_envs, 1], device=env.device)
    desired_ys = stance_width_tensor / 2 * side_sign.unsqueeze(0)
    stance_diff = torch.square(desired_ys - footsteps_in_body_frame[:, :, 1])
    reward = torch.exp(-torch.sum(stance_diff, dim=1) / (std**2))
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_distance_xy_exp(
    env: ManagerBasedRLEnv,
    stance_width: float,
    stance_length: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]

    # Compute the current footstep positions relative to the root
    cur_footsteps_translated = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_link_pos_w[
        :, :
    ].unsqueeze(1)

    footsteps_in_body_frame = torch.zeros(env.num_envs, 4, 3, device=env.device)
    for i in range(4):
        footsteps_in_body_frame[:, i, :] = math_utils.quat_apply(
            math_utils.quat_conjugate(asset.data.root_link_quat_w), cur_footsteps_translated[:, i, :]
        )

    # Desired x and y positions for each foot
    stance_width_tensor = stance_width * torch.ones([env.num_envs, 1], device=env.device)
    stance_length_tensor = stance_length * torch.ones([env.num_envs, 1], device=env.device)

    desired_xs = torch.cat(
        [stance_length_tensor / 2, stance_length_tensor / 2, -stance_length_tensor / 2, -stance_length_tensor / 2],
        dim=1,
    )
    desired_ys = torch.cat(
        [stance_width_tensor / 2, -stance_width_tensor / 2, stance_width_tensor / 2, -stance_width_tensor / 2], dim=1
    )

    # Compute differences in x and y
    stance_diff_x = torch.square(desired_xs - footsteps_in_body_frame[:, :, 0])
    stance_diff_y = torch.square(desired_ys - footsteps_in_body_frame[:, :, 1])

    # Combine x and y differences and compute the exponential penalty
    stance_diff = stance_diff_x + stance_diff_y
    reward = torch.exp(-torch.sum(stance_diff, dim=1) / std**2)
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_height(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height)
    # foot_velocity_tanh = torch.tanh(
    #     tanh_mult * torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2)
    # )
    # reward = torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1)
    reward = torch.sum(foot_z_target_error, dim=1)
    # print(foot_z_target_error, "foot_z_target_error")
    # no reward for zero command
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.2
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_height_body(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    cur_footpos_translated = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_pos_w[:, :].unsqueeze(1)
    footpos_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    cur_footvel_translated = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w[
        :, :
    ].unsqueeze(1)
    footvel_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    for i in range(len(asset_cfg.body_ids)):
        footpos_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footpos_translated[:, i, :]
        )
        footvel_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footvel_translated[:, i, :]
        )
    foot_z_target_error = torch.square(footpos_in_body_frame[:, :, 2] - target_height).view(env.num_envs, -1)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(footvel_in_body_frame[:, :, :2], dim=2))
    reward = torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1)
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def feet_slide(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize feet sliding.

    This function penalizes the agent for sliding its feet on the ground. The reward is computed as the
    norm of the linear velocity of the feet multiplied by a binary contact sensor. This ensures that the
    agent is penalized only when the feet are in contact with the ground.
    """
    # Penalize feet sliding
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset: RigidObject = env.scene[asset_cfg.name]

    # feet_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    # reward = torch.sum(feet_vel.norm(dim=-1) * contacts, dim=1)

    cur_footvel_translated = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w[
        :, :
    ].unsqueeze(1)
    footvel_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    for i in range(len(asset_cfg.body_ids)):
        footvel_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footvel_translated[:, i, :]
        )
    foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(
        env.num_envs, -1
    )
    reward = torch.sum(foot_leteral_vel * contacts, dim=1)
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward

# def stand_still_joint_deviation_l1(
#     env, command_name: str, command_threshold: float = 0.06, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
# ) -> torch.Tensor:
#     """Penalize offsets from the default joint positions when the command is very small."""
    # command = env.command_manager.get_command(command_name)
#     # Penalize motion when command is nearly zero.
#     return joint_deviation_l1(env, asset_cfg) * (torch.norm(command[:, :], dim=1) < command_threshold)

# def joint_deviation_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
#     """Penalize joint positions that deviate from the default one."""
#     # extract the used quantities (to enable type-hinting)
#     asset: Articulation = env.scene[asset_cfg.name]
#     # compute out of limits constraints
#     angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
#     return torch.sum(torch.abs(angle), dim=1)


# def smoothness_1(env: ManagerBasedRLEnv) -> torch.Tensor:
#     # Penalize changes in actions
#     diff = torch.square(env.action_manager.action - env.action_manager.prev_action)
#     diff = diff * (env.action_manager.prev_action[:, :] != 0)  # ignore first step
#     return torch.sum(diff, dim=1)


# def joint_acc_l2_new(env: ManagerBasedRLEnv) -> torch.Tensor:

# def smoothness_2(env: ManagerBasedRLEnv) -> torch.Tensor:
#     # Penalize changes in actions
#     diff = torch.square(env.action_manager.action - 2 * env.action_manager.prev_action + env.action_manager.prev_prev_action)
#     diff = diff * (env.action_manager.prev_action[:, :] != 0)  # ignore first step
#     diff = diff * (env.action_manager.prev_prev_action[:, :] != 0)  # ignore second step
#     # print(torch.sum(diff, dim=1), "smoothness l2")
#     return torch.sum(diff, dim=1)


def upward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """机身朝上奖励."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.square(1 - asset.data.projected_gravity_b[:, 2])
    return reward





def base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalize asset height from its target using L2 squared kernel.

    Note:
        For flat terrain, target height is in the world frame. For rough terrain,
        sensor readings can adjust the target height to account for the terrain.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    if sensor_cfg is not None:
        sensor: RayCaster = env.scene[sensor_cfg.name]
        # Adjust the target height using the sensor data
        ray_hits = sensor.data.ray_hits_w[..., 2]
        if torch.isnan(ray_hits).any() or torch.isinf(ray_hits).any() or torch.max(torch.abs(ray_hits)) > 1e6:
            adjusted_target_height = asset.data.root_link_pos_w[:, 2]
        else:
            adjusted_target_height = target_height + torch.mean(ray_hits, dim=1)
    else:
        # Use the provided target height directly for flat terrain
        adjusted_target_height = target_height
    # Compute the L2 squared penalty
    reward = torch.square(asset.data.root_pos_w[:, 2] - adjusted_target_height)
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def lin_vel_z_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize z-axis base linear velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.square(asset.data.root_lin_vel_b[:, 2])
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def ang_vel_xy_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize xy-axis base angular velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def undesired_contacts(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize undesired contacts as the number of violations that are above a threshold."""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # check if contact force is above threshold
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    # sum over contacts for each environment
    reward = torch.sum(is_contact, dim=1).float()
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def flat_orientation_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize non-flat base orientation using L2 squared kernel.

    This is computed by penalizing the xy-components of the projected gravity vector.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward

def feet_air_time_including_ang_z(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward long steps taken by the feet using L2-kernel.

    This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
    that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
    the time for which the feet are in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    # reward *= torch.norm(env.command_manager.get_command(command_name)[:, :3], dim=1) > 0.1
    return reward

def lin_vel_xy_l2_with_ang_z_command(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    """Penalize xy-axis base linear velocity using L2 squared kernel if command is ang_vel_z."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    # reward = torch.square(asset.data.root_lin_vel_b[:, 2])
    reward = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1)
    command = env.command_manager.get_command(command_name)
    reward *= (torch.sum(torch.square(command[:, 2:]), dim=1) > command_threshold) & \
            (torch.sum(torch.square(command[:, :2]), dim=1) < command_threshold)
    # reward *= torch.sum(torch.square(env.command_manager.get_command(command_name)[:, 2:]), dim=1) > command_threshold
    # reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


# ============================================================================
# 静止伫立（零速命令）专项
# ----------------------------------------------------------------------------
# 背景：用 scripts/reinforcement_learning/rsl_rl/eval_fixed_command.py 把命令钉在
# (0,0,0) 上滚动某 checkpoint，实测 `err_vel_xy = 0.148 m/s`
# （历史基线 run `history_adaptation/2026-09-20_00-50-31` 的 model_19999.pt）——
# 命令为零时底盘仍以约 0.15 m/s 前向漂移。原因不是标定问题，而是**没有任何一项
# 奖励在"命令≈0"时惩罚底盘残余速度**（详见 docs/review/DEFECT_LOG_zh.md DEF-026）。
# ============================================================================


def stand_still_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.1,
    yaw_weight: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    slope_gate_rad: float = 0.0,
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*wheel"),
) -> torch.Tensor:
    """零速命令下惩罚底盘残余线速度（xy 平面）与残余 yaw 角速度。

    与 ``track_lin_vel_xy_exp`` 的关系
    ---------------------------------
    那个项在命令为 0 时当然也有梯度，但它是双高斯核，在 ``|v| ≈ 0.15`` 处已经饱和：
    ``exp(-0.0225/2)/2 + exp(-0.0225/0.1)/2 ≈ 0.49``，把 0.15 压到 0 只多拿 ~0.01 奖励，
    信噪比太低；这里直接用二次型，梯度在 0 附近也是最大的。

    为什么门控只看**命令**、不看实测速度
    -----------------------------------
    ``joint_pos_penalty_wbc`` 里的 ``is_truly_still`` 要求 ``body_vel < 0.5``，
    也就是说"正在漂移"这个事实恰好会把"站立姿态"惩罚关掉 —— 鸡生蛋：
    越漂越没有惩罚，越没惩罚越漂。所以本项只按命令门控。

    Args:
        command_name: 速度命令项名（通常是 ``base_velocity``）。
        command_threshold: 命令分量（线速度范数 / yaw 绝对值）低于该值视为"要求静止"。
        yaw_weight: yaw 角速度项的权重（1.0 = 与线速度同权）。
        asset_cfg: 资产（取 root 的 body 系速度，与 joint 选择无关）。

    Returns:
        ``|v_xy|² · 1[|cmd_xy| < threshold] + yaw_weight · ω_z² · 1[|cmd_z| < threshold]``
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    stand_lin = (torch.linalg.norm(cmd[:, :2], dim=1) < command_threshold).float()
    stand_yaw = (torch.abs(cmd[:, 2]) < command_threshold).float()
    lin_vel_sq = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1)
    yaw_rate_sq = torch.square(asset.data.root_ang_vel_b[:, 2])
    gate = slope_gate(env, asset, slope_gate_rad, feet_cfg)
    return (lin_vel_sq * stand_lin + yaw_weight * yaw_rate_sq * stand_yaw) * gate


def _ground_slope_pitch(
    env: ManagerBasedRLEnv, asset: Articulation, feet_cfg: SceneEntityCfg
) -> torch.Tensor:
    """用**四个轮心的 body 系高度差**估计"脚下地面"的俯仰角（rad，正 = 前高后低 = 上坡）。

    为什么不用 `projected_gravity`：本任务的机身姿态是**被控平的**（`body_pose` 命令
    pitch/roll ≈ 0），在坡上重力投影仍接近 `[0,0,-1]` ⇒ 看不出坡。而轮心在 body 系的
    z 差正好反映"前轮所在地面比后轮高多少"：上坡时 `z_front > z_rear`。
    """
    ids = feet_cfg.body_ids
    if len(ids) < 2:
        return torch.zeros(asset.num_instances, device=asset.device)
    pos_w = asset.data.body_pos_w[:, ids, :]
    root_pos = asset.data.root_pos_w
    root_quat = asset.data.root_quat_w
    pos_b = math_utils.quat_apply(
        math_utils.quat_conjugate(root_quat).unsqueeze(1).expand(-1, pos_w.shape[1], -1),
        pos_w - root_pos.unsqueeze(1),
    )  # (N, 4, 3) body 系
    xb, zb = pos_b[..., 0], pos_b[..., 2]
    order = torch.argsort(xb, dim=1)              # 按 body-x 排序：前两个 = 前轮
    rear, front = order[:, :2], order[:, -2:]
    dz = zb.gather(1, front).mean(1) - zb.gather(1, rear).mean(1)
    dx = (xb.gather(1, front).mean(1) - xb.gather(1, rear).mean(1)).clamp_min(1e-3)
    return torch.atan2(dz, dx)


def slope_gate(
    env: ManagerBasedRLEnv,
    asset: Articulation,
    slope_gate_rad: float,
    feet_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """`1.0`（平地/微坡，惩罚照常）或 `0.0`（坡面上关掉"静止伫立"惩罚）。

    为什么要这个门控（B3 / DEF-061）：上坡时"把轮子停住"= 往下滑；策略只能在
    "滑—补—滑"之间振荡（实测上坡 `(0,0,0)` 高度 std 是平地的 **24×**、终止 0.094）。
    坡面上允许轮子动（去做牵引/刹车）之后，这个惩罚在该工况下才是合理的。
    `slope_gate_rad <= 0` ⇒ 不门控（完全保持原行为）。
    """
    if slope_gate_rad is None or float(slope_gate_rad) <= 0.0:
        return torch.ones(asset.num_instances, device=asset.device)
    pitch = _ground_slope_pitch(env, asset, feet_cfg)
    gate = (pitch.abs() < float(slope_gate_rad)).float()
    if os.environ.get("RL_TRAINING_SLOPE_DEBUG"):
        _s = getattr(env, "_slope_dbg", {"n": 0, "on": 0.0, "abs_sum": 0.0})
        _s["n"] += 1
        _s["on"] += float(gate.mean())
        _s["abs_sum"] += float(pitch.abs().mean())
        env._slope_dbg = _s
        if _s["n"] % 200 == 0:
            print(f"[slope gate] 调用 {_s['n']} 次：门控开启比例均值 {_s['on'] / _s['n']:.3f}，"
                  f"|坡度| 均值 {_s['abs_sum'] / _s['n'] * 57.3:.2f}°")
    return gate


def stand_still_wheel_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
    slope_gate_rad: float = 0.0,
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*wheel"),
) -> torch.Tensor:
    """零速命令下惩罚轮关节转速（"轮足原地站着不该一直转"）。

    与 ``stand_still_vel_l2`` 的分工：那个管**底盘真的走了**（净位移），
    这个管**轮子空转**（打滑 / 靠轮子抖动维持平衡）。两者都要，因为
    "命令为 0 但轮子匀速转、机体被摩擦力顶住"这种情况前者测不到。

    注意：轮式倒立摆靠轮子微动平衡，"压太狠会摔"。所以本项权重应该比
    ``stand_still_vel_l2`` 小一到两个数量级（cfg 里默认 -0.02 对 -2.0）。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_standing = (torch.linalg.norm(cmd[:, :2], dim=1) < command_threshold).float()
    wheel_vel_sq = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    gate = slope_gate(env, asset, slope_gate_rad, feet_cfg)
    return wheel_vel_sq * is_standing * gate


def _standstill_mask(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float,
    yaw_command_threshold: float | None,
) -> torch.Tensor:
    """零命令门控：``|cmd_xy| < command_threshold``（可选再加 ``|wz| < yaw_threshold``）。

    统一用 ``float`` 掩码，方便直接乘到奖励上；所有静止项共用这一套判据，
    避免同一批奖励对“零命令”的定义不一致。
    """
    cmd = env.command_manager.get_command(command_name)
    mask = torch.linalg.norm(cmd[:, :2], dim=1) < float(command_threshold)
    if yaw_command_threshold is not None:
        mask = mask & (torch.abs(cmd[:, 2]) < float(yaw_command_threshold))
    return mask.float()


def stand_still_wheel_common_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.1,
    yaw_command_threshold: float | None = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
    slope_gate_rad: float = 0.0,
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*wheel"),
) -> torch.Tensor:
    """零速命令下只惩罚**四轮共模转速**（同向滚动），不惩罚前后轮反向对锁。

    为什么不用 ``stand_still_wheel_vel_l2`` 代替
    ------------------------------------------
    后者惩罚 ``Σω²``：AS2W 的对锁静止恰恰靠“前后轮反向持续出力”，四轮 ω 的
    平方和并不小（实测前 +、后 −），加大权重会把这种**必要的差动**一起压掉。
    本项只取 ``common = mean(ω_wheel)``，对 ``[+a, +a, -a, -a]`` 这种对锁
    恒为 0；对 M20 当前 ``common ≈ -0.6 rad/s`` 的匀速前滚则直接给压力。

    Returns:
        ``mean(ω_wheel)² · 1[零命令] · slope_gate``
    """
    asset: Articulation = env.scene[asset_cfg.name]
    wheel_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    common = wheel_vel.mean(dim=1)
    is_standing = _standstill_mask(env, command_name, command_threshold, yaw_command_threshold)
    gate = slope_gate(env, asset, slope_gate_rad, feet_cfg)
    return torch.square(common) * is_standing * gate


def stand_still_vel_l1_deadband(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.1,
    yaw_command_threshold: float | None = 0.1,
    deadband: float = 0.01,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    slope_gate_rad: float = 0.0,
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*wheel"),
    lpf_tau: float = 0.0,
    filter_key: str | None = None,
) -> torch.Tensor:
    """零速命令下用 **L1 + 死区** 惩罚底盘残余线速度。

    为什么需要它
    ------------
    ``stand_still_vel_l2`` 在 0.05 m/s 处的奖励差只有 ``-2·0.05² ≈ -0.005/s``，
    相对总回报（~1.9/s）不到 0.5%，PPO 几乎感觉不到。L1 在整段区间给出恒定
    斜率：``max(|v_xy| - deadband, 0)`` 在 0.05 m/s 处仍有 0.04 的原始值，
    乘以 -0.5 后约 -0.02/s，比二次型大 4 倍且不会被“抹平”。

    Args:
        deadband: 认为“已经足够静止”的速度阈值（m/s），默认 0.01。
        lpf_tau: >0 时对 ``v_xy`` 做一阶低通（时间常数，秒），专门抓“慢而持续”
            的滚动；默认 0 = 不做低通（与 A/B 的 B2 一致）。
        filter_key: 同一 env 内挂多个本项时用于区分低通状态。默认由命令名生成。

    Returns:
        ``max(|v_xy| - deadband, 0) · 1[零命令] · slope_gate``
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    vel_xy = asset.data.root_lin_vel_b[:, :2]
    if lpf_tau is not None and float(lpf_tau) > 0.0:
        dt = float(getattr(env, "step_dt", 0.02))
        alpha = float(torch.exp(torch.tensor(-dt / float(lpf_tau))))
        key = filter_key or f"stand_still_vel_l1_deadband::{command_name}"
        state = getattr(env, "_stand_still_vel_lpf", None)
        if state is None:
            state = {}
            env._stand_still_vel_lpf = state
        prev = state.get(key)
        if prev is None or prev.shape != vel_xy.shape:
            prev = torch.zeros_like(vel_xy)
        vel_filt = alpha * prev + (1.0 - alpha) * vel_xy
        reset_mask = getattr(env, "episode_length_buf", None)
        if reset_mask is not None:
            reset_mask = reset_mask <= 1
            vel_filt[reset_mask] = vel_xy[reset_mask]
        state[key] = vel_filt.detach()
        vel_xy = vel_filt

    speed_err = torch.clamp(torch.linalg.norm(vel_xy, dim=1) - float(deadband), min=0.0)
    is_standing = _standstill_mask(env, command_name, command_threshold, yaw_command_threshold)
    gate = slope_gate(env, asset, slope_gate_rad, feet_cfg)
    return speed_err * is_standing * gate


def stand_still_displacement_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.1,
    yaw_command_threshold: float | None = 0.1,
    deadband: float = 0.005,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    state_key: str | None = None,
) -> torch.Tensor:
    """零速命令下直接惩罚相对“进入零命令时位置”的净位移（L1）。

    锚点只在**命令进入全零的那一步**写入；命令离开零区间后不更新，直到下一次
    重新进入零区间才重锚。这样同一个持续零命令段内的缓慢漂移会被累计，而不是
    像逐步速度惩罚那样被“来回振荡”抵消。

    注意：它可能被“来回振荡但净位移小”骗过，所以建议与
    ``stand_still_vel_l1_deadband``（可开低通）一起用。

    Returns:
        ``max(|p_xy - anchor_xy| - deadband, 0) · 1[零命令]``
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    pos_xy = asset.data.root_pos_w[:, :2]
    standing = _standstill_mask(env, command_name, command_threshold, yaw_command_threshold).bool()

    key = state_key or f"stand_still_displacement_l1::{command_name}"
    state = getattr(env, "_stand_still_displacement_state", None)
    if state is None:
        state = {}
        env._stand_still_displacement_state = state
    entry = state.get(key)
    if entry is None or entry["anchor"].shape != pos_xy.shape:
        entry = {
            "anchor": pos_xy.clone(),
            "prev_standing": torch.zeros_like(standing),
        }
        state[key] = entry

    reset_mask = getattr(env, "episode_length_buf", None)
    if reset_mask is not None:
        reset_mask = reset_mask <= 1
    else:
        reset_mask = torch.zeros_like(standing)
    entered_zero = standing & ((~entry["prev_standing"]) | reset_mask)
    entry["anchor"][entered_zero] = pos_xy[entered_zero]
    entry["prev_standing"] = standing.clone()

    disp = torch.linalg.norm(pos_xy - entry["anchor"], dim=1)
    err = torch.clamp(disp - float(deadband), min=0.0)
    return err * standing.float()


def stand_still_wheel_diff_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.1,
    yaw_command_threshold: float | None = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
    slope_gate_rad: float = 0.0,
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*wheel"),
) -> torch.Tensor:
    """可选的**差动轮速**惩罚（默认关闭）。

    与 common-mode 项互补：这一项惩罚 ``Σ(ω_i - mean(ω))²``。只在“对锁导致轮子
    抖动/打滑过大”时 A/B 开启；**不要**默认加到 AS2W 上，它会压掉对锁所需的
    前后轮反向差动。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    wheel_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    diff = wheel_vel - wheel_vel.mean(dim=1, keepdim=True)
    is_standing = _standstill_mask(env, command_name, command_threshold, yaw_command_threshold)
    gate = slope_gate(env, asset, slope_gate_rad, feet_cfg)
    return torch.sum(torch.square(diff), dim=1) * is_standing * gate


def stand_still_wheel_torque_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.1,
    yaw_command_threshold: float | None = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
    slope_gate_rad: float = 0.0,
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*wheel"),
) -> torch.Tensor:
    """可选的**轮力矩**惩罚（默认关闭）。

    对锁静止靠的就是前后轮持续反向力矩，所以**不要**默认开启；仅在实机轮电机
    过热/力矩超限时做 A/B。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    torque = asset.data.applied_torque[:, asset_cfg.joint_ids]
    is_standing = _standstill_mask(env, command_name, command_threshold, yaw_command_threshold)
    gate = slope_gate(env, asset, slope_gate_rad, feet_cfg)
    return torch.sum(torch.square(torque), dim=1) * is_standing * gate


# ============================================================================
# 关节镜像惩罚（带符号约定）
# ============================================================================

_MIRROR_JOINT_TYPE_RE = re.compile(r"_(hipx|hipy|knee)_joint$")


def joint_mirror_signed(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    mirror_joints: list[list[str]],
    mirror_signs: list[dict[str, float]],
    joint_kind_patterns: dict[str, str] | None = None,
    gate_by_gravity: bool = True,
) -> torch.Tensor:
    """带**关节符号约定**的镜像惩罚：``Σ_pairs Σ_j (θ_a,j − s_j · θ_b,j)² / n_pairs``

    为什么必须带符号（原 ``joint_mirror`` 的 bug）
    -------------------------------------------
    原 ``joint_mirror`` 直接算 ``(θ_a − θ_b)²``，隐含假设"镜像姿态里两侧关节角**相等**"。
    对本机型的腿关节这个假设**不成立**。三份独立证据：

    1. **MJCF 关节轴**（``deep_robotics_model/M20_Piper_own/mjcf/M20_Piper_own.xml``）：
       四条腿的 hipx 轴都是 ``(-1,0,0)``、hipy/knee 轴都是 ``(0,-1,0)`` ——
       左右腿不是"旋转副本"而是"镜像副本"，所以同一个正角度在左右腿上是**反向**的。
    2. **关节限位**：``fl_hipx ∈ (-0.436, 0.611)`` 而 ``hr_hipx ∈ (-0.611, 0.436)``
       （恰好取负）；``fl_hipy ∈ (-2.583, 2.286)`` 而 ``hl_hipy ∈ (-2.286, 2.583)``。
       只有"绕 z 轴 180° 对称"能同时解释这两条。
    3. **默认姿态**（``deeprobotics.py`` 的 ``init_state.joint_pos``）：
       ``fl_hipy = -0.6`` vs ``hl_hipy = +0.6``、``fl_knee = +1.0`` vs ``hl_knee = -1.0`` ——
       默认站姿本身就是"对角取负"的对称姿态。

    结论（本机型的三条镜像关系）：

    ==================  ========  ========  =======
    镜像对               hipx      hipy      knee
    ==================  ========  ========  =======
    左/右 (fl↔fr, hl↔hr)  −1        +1        +1
    前/后 (fl↔hl, fr↔hr)  +1        −1        −1
    对角 (fl↔hr, fr↔hl)   −1        −1        −1
    ==================  ========  ========  =======

    而 cfg 里 ``mirror_joints`` 用的正是**对角对** —— 原实现在对角对上要求
    ``θ_fl = θ_hr``，即把"正确的镜像姿态"当误差、把"两条腿往同侧掰"当最优，
    直接产生"右后腿往右前方撇"这种反向撇腿（见 DEFECT_LOG_zh.md DEF-027）。

    Args:
        mirror_joints: ``[[regex_a, regex_b], ...]``，与 ``joint_mirror`` 同格式。
        mirror_signs: 与 ``mirror_joints`` **一一对应**的符号字典，键是关节类型
            （``hipx`` / ``hipy`` / ``knee``），值是 ``+1.0`` / ``-1.0``。
            用关节名后缀判定，**不依赖** ``find_joints`` 的返回顺序。
        joint_kind_patterns: 关节类型名 → 正则。``None`` = 现有 M20 行为
            （``_(hipx|hipy|knee)_joint$``）；AS2W 传
            ``{"hip": r"_hip$", "thigh": r"_thigh$", "calf": r"_calf$"}``。
            匹配不到任何模式会**直接报错**，不静默跳过。
        gate_by_gravity: 与原 ``joint_mirror`` 一致，用 ``-g_z`` 做"直立才计分"的门控。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if len(mirror_joints) != len(mirror_signs):
        raise RuntimeError(
            f"joint_mirror_signed: mirror_joints({len(mirror_joints)}) 与 "
            f"mirror_signs({len(mirror_signs)}) 数量不一致"
        )
    # 关节类型判定器：默认 M20 正则；传入 patterns 时按给定正则逐个 search。
    if joint_kind_patterns is None:
        compiled_kind_patterns = None

        def _joint_kind(name: str) -> str | None:
            m = _MIRROR_JOINT_TYPE_RE.search(name)
            return None if m is None else m.group(1)

    else:
        compiled_kind_patterns = {k: re.compile(p) for k, p in joint_kind_patterns.items()}

        def _joint_kind(name: str) -> str | None:
            for kind, rx in compiled_kind_patterns.items():
                if rx.search(name):
                    return kind
            return None

    # 缓存 key 必须带上 patterns：同进程里换机器人时，只有 mirror_joints 相同会命中错误缓存。
    cache_key = (
        tuple(map(tuple, mirror_joints)),
        tuple(sorted((joint_kind_patterns or {}).items())),
    )
    cache = getattr(env, "joint_mirror_signed_cache", None)
    if cache is None or env.joint_mirror_signed_cache_key != cache_key:
        cache = []
        for (pat_a, pat_b), sign_map in zip(mirror_joints, mirror_signs):
            ids_a, names_a = asset.find_joints(pat_a)
            ids_b, names_b = asset.find_joints(pat_b)
            if len(ids_a) != len(ids_b) or len(ids_a) == 0:
                raise RuntimeError(
                    f"joint_mirror_signed: 镜像对 {pat_a!r} / {pat_b!r} 匹配到的关节数不同"
                    f"（{len(ids_a)} vs {len(ids_b)}）—— 检查正则与关节命名。"
                )
            signs = []
            for name in names_a:
                kind = _joint_kind(name)
                if kind is None or kind not in sign_map:
                    raise RuntimeError(
                        f"joint_mirror_signed: 无法从关节名 {name!r} 推出镜像符号；"
                        f"mirror_signs 必须给 {sorted(sign_map)}，joint_kind_patterns={joint_kind_patterns}。"
                    )
                signs.append(float(sign_map[kind]))
            cache.append((ids_a, ids_b, signs))
        env.joint_mirror_signed_cache = cache
        env.joint_mirror_signed_cache_key = cache_key

    reward = torch.zeros(env.num_envs, device=env.device)
    for ids_a, ids_b, signs in cache:
        sign_t = torch.tensor(signs, device=env.device, dtype=asset.data.joint_pos.dtype)
        diff = asset.data.joint_pos[:, ids_a] - sign_t.unsqueeze(0) * asset.data.joint_pos[:, ids_b]
        reward += torch.sum(torch.square(diff), dim=-1)
    reward = reward / len(cache)
    if gate_by_gravity:
        reward = reward * torch.clamp(-asset.data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward
