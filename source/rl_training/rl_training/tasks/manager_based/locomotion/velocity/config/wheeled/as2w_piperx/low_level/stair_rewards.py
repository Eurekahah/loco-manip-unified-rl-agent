# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""AS2W-PiperX 楼梯专用奖励组（只被楼梯环境使用）。

在平地 ``RewardsCfg`` 上只做楼梯任务需要的覆盖，平地 / 锚定等任务不受影响：

1. **收紧线速度跟踪**：``std`` 1.414 → 0.4。原来的指数核太宽松，“站着不动”
   也能拿到约 0.9 的跟踪奖励，是原地伫立的主要来源之一；
2. **削弱偏航跟踪**：``wz`` 命令恒为 0，原权重会白送 1.0；降到 0.25 只作为
   直线行走的偏航阻尼；
3. **削弱直立奖励**：``upward`` 0.08 → 0.03，减少“站着不动”的常数收益；
4. **加入离地 / 绊倒塑形**：``feet_air_time`` 鼓励轮子真正抬起并迈步，
   ``feet_stumble`` 惩罚轮子撞上台阶立面，``feet_clearance`` 在摆动相奖励
   抬轮高度（饱和、且平地零收益，避免奖励跳跃）。
"""

import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.rewards import (
    RewardsCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
    wheel_body_cfg,
)


_PROFILE = AS2W_PIPERX_PROFILE
# 轮心相对机体的标称高度（base 0.4466 m - 轮半径 0.0774 m）。
_NOMINAL_FOOT_HEIGHT = _PROFILE.wheel_radius - _PROFILE.default_base_height


def _foot_sensor_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("contact_forces", body_names=_PROFILE.foot_body_regex)


@configclass
class StairRewardsCfg(RewardsCfg):
    """楼梯任务奖励：在平地奖励上覆盖速度核 + 追加离地塑形。"""

    # -- 1) 收紧线速度跟踪，破除“站着也能拿高分” --
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.4},
    )

    # -- 2) wz 命令恒为 0：降权，保留一点偏航阻尼而不是白送 1.0 --
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.25,
        params={"command_name": "base_velocity", "std": math.sqrt(0.2)},
    )

    # -- 3) 削弱直立常数收益 --
    upward = RewTerm(func=mdp.upward, weight=0.03)

    # -- 4) 楼梯接触塑形 --
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_including_ang_z,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": _foot_sensor_cfg(),
            "threshold": 0.1,
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-0.05,
        params={"sensor_cfg": _foot_sensor_cfg()},
    )
    feet_clearance = RewTerm(
        func=mdp.feet_clearance,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": _foot_sensor_cfg(),
            "asset_cfg": wheel_body_cfg(),
            "nominal_foot_height": _NOMINAL_FOOT_HEIGHT,
            "min_clearance": 0.02,
            "max_clearance": 0.08,
        },
    )
