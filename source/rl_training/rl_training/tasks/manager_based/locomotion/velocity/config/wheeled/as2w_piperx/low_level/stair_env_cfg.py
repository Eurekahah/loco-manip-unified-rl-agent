# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""AS2W-PiperX 楼梯低层 RL 环境（训练 / PLAY）。

在平地任务 ``AS2WPiperXFlatEnvCfg`` 上做**单层继承**（交接单 D-11），只改楼梯任务
真正需要变化的部分，观测 / 动作 / 网络宽度与平地逐位一致（可复用平地 checkpoint）：

1. 前进速度固定为 ``vx ∈ (0, 0.9)``，取消速度课程；
2. ``vy`` / ``wz`` 置零，但保留 3 维 ``base_velocity`` 命令，命令自由度不变；
3. 机身姿态固定为默认（height=默认站高、pitch=roll=0），保留 3 维命令，
   去掉三项姿态跟踪奖励；机械臂末端同样冻结在低位置锚点（保留 7 维命令），
   让策略专注“慢速前进 + 上下楼梯”；
4. **上楼 / 下楼在同一个任务中联合训练**：地形含 30% 平地 + 35% 下楼 + 35% 上楼；
   两种方向各自使用独立的 ``step_height_range``（上楼 ≤0.40 m、下楼 ≤0.30 m），
   且 ``terrain_levels`` 逐 env 更新，因此两条课程曲线分开推进，但策略共享同一套网络与奖励；
5. 楼梯地形课程：台阶高度上限 0.40 m，由 ``mdp.terrain_levels_vel`` 按行走距离升降难度；
6. 命令重采样周期取 10~12 s：一条命令足以爬完一段楼梯，又不会让低速命令覆盖整回合。

注意：楼梯地形在世界系有高于 / 低于 0 的区域，``root_height_below_minimum``
这种世界系高度终止不适用，因此关闭（与 M20 rough 环境一致）。
"""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.curriculum import (
    CurriculumCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.env_cfg import (
    AS2WPiperXFlatEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.low_level.stair_rewards import (
    StairRewardsCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.profile import (
    AS2W_PIPERX_PROFILE,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.stair_scene_cfg import (
    AS2WPiperXStairSceneCfg,
)


_PROFILE = AS2W_PIPERX_PROFILE


@configclass
class StairCurriculumCfg(CurriculumCfg):
    """楼梯任务课程：只保留地形等级爬升与扰动放大。

    速度 / 视野 / 机身姿态 / EE / 静止比例等课程在纯前进任务里不再需要，统一关闭，
    避免它们悄悄改回被固定住的命令范围或去 ramp 已删除的奖励项。
    """

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)

    def __post_init__(self):
        # 命令固定：取消 vx 课程。
        self.base_velocity_lin_vel_x_s4 = None
        self.base_velocity_lin_vel_x_s5 = None
        self.base_velocity_lin_vel_x_s6 = None
        self.base_velocity_lin_vel_x_s7 = None
        # 机身姿态固定：取消姿态区间课程与姿态跟踪奖励 ramp。
        self.body_pose_pitch_range_s3 = None
        self.body_pose_roll_range_s3 = None
        self.body_height_rew_s2 = None
        self.body_pitch_rew_s3 = None
        self.body_roll_rew_s3 = None
        # 末端固定在低位置锚点：取消 EE 目标课程。
        self.ee_goal_stages = None
        # 纯前进任务没有零速命令：取消静止占比与静止惩罚课程。
        self.standing_env_ratio_ramp = None
        self.stand_still_vel_ramp = None
        self.stand_still_wheel_vel_ramp = None


@configclass
class _StairEnvCfg(AS2WPiperXFlatEnvCfg):
    """楼梯任务共享基类：固定慢速前进 + 冻结姿态/EE + 楼梯奖励与课程。

    只作为 ``Up`` / ``Down`` / ``Mixed`` 三个叶子的公共实现；具体地形由子类通过
    ``scene`` 指定，因此这里不锁死 ``AS2WPiperXStairSceneCfg``。
    """

    curriculum: StairCurriculumCfg = StairCurriculumCfg()
    rewards: StairRewardsCfg = StairRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        # ---- 1) 前进速度 (0, 0.9)，取消速度课程（课程项在 StairCurriculumCfg 关闭）----
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.9)

        # ---- 2) vy / wz 置零，命令仍是 3 维（只固定取值范围）----
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        # 命令恒为正前进 ⇒ 不再采样“静止”环境。
        self.commands.base_velocity.rel_standing_envs = 0.0

        # ---- 3) 机身姿态固定为默认，保留 3 维命令；去掉姿态跟踪奖励 ----
        default_height = _PROFILE.default_base_height
        self.commands.body_pose.height_range = (default_height, default_height)
        self.commands.body_pose.pitch_range = (0.0, 0.0)
        self.commands.body_pose.roll_range = (0.0, 0.0)
        self.commands.body_pose.rel_default_pose_envs = 0.0
        self.rewards.body_height_tracking = None
        self.rewards.body_pitch_tracking = None
        self.rewards.body_roll_tracking = None
        # 末端冻结在 HeightInvariantEECommandCfg 的默认锚点：ee_goal_stages 课程已在 StairCurriculumCfg 关闭。

        # 零速命令相关奖励在纯前进任务中永不触发，直接移除，奖励集只保留运动项。
        self.rewards.stand_still_vel = None
        self.rewards.stand_still_wheel_vel = None
        self.rewards.feet_contact_without_cmd = None

        # ---- 4) 楼梯地形在世界系有正/负高度，世界系最低高度终止不适用 ----
        self.terminations.root_height_below_minimum = None

        # ---- 5) 命令重采样：10~12 s，足够爬完一段楼梯且避免低速命令覆盖整回合 ----
        self.commands.base_velocity.resampling_time_range = (10.0, 12.0)


@configclass
class AS2WPiperXStairEnvCfg(_StairEnvCfg):
    """混合楼梯：30% 平地 + 35% 下楼 + 35% 上楼。"""

    scene: AS2WPiperXStairSceneCfg = AS2WPiperXStairSceneCfg(num_envs=4096, env_spacing=2.5)


def _apply_play_overrides(env_cfg) -> None:
    """PLAY 公共覆盖：关闭课程，把地形锁到满难度。"""
    env_cfg.curriculum.terrain_levels = None
    env_cfg.curriculum.disturbance_ramp = None
    env_cfg.scene.terrain.terrain_generator.curriculum = False
    env_cfg.scene.terrain.terrain_generator.difficulty_range = (1.0, 1.0)
    env_cfg.scene.terrain.max_init_terrain_level = None


@configclass
class AS2WPiperXStairEnvCfg_PLAY(AS2WPiperXStairEnvCfg):
    """PLAY（联合）：关闭课程，直接在最高难度楼梯（上楼 0.40 m / 下楼 0.30 m）上评测。"""

    def __post_init__(self):
        super().__post_init__()
        _apply_play_overrides(self)


@configclass
class AS2WPiperXStairEnvCfg_PLAY_MID(AS2WPiperXStairEnvCfg_PLAY):
    """PLAY（训练档）：台阶锁在训练收敛档 ``terrain_level ≈ 4``（≈0.19~0.225 m）。

    ``play.py`` 会把地形压成 5×5 且 ``curriculum=False``；该模式按
    ``difficulty_range`` 在每块地形上均匀采样难度。以课程第 4 行为例，
    ``difficulty ∈ [0.4, 0.5)``：上楼台阶约 0.19~0.225 m、下楼约 0.15~0.175 m。
    想换档位只改这一行即可（例如 ``(0.2, 0.3)`` ≈ level 2）。
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (0.7, 0.9)
        self.scene.terrain.terrain_generator.difficulty_range = (0.1, 0.3)
