# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""AS2W-PiperX 楼梯场景：平地 + 上/下楼梯 + 机器人 + 灯光 + 接触传感器。

**上楼与下楼在同一个任务中联合训练**，只是作为两种独立地形类型（难度也分开配置）：

* ``pyramid_stairs``：出生在金字塔顶部平台，任意前进方向都是 **下楼**；
* ``pyramid_stairs_inv``：出生在倒金字塔底部平台，任意前进方向都是 **上楼**；
* ``flat``：30% 平地，保留平地行走能力并提供稳定过渡。

``num_cols=20`` 时按比例落到整数列：平地 6 列、下楼 7 列、上楼 7 列。
每个 env 出生后 column 固定，``TerrainImporter.terrain_levels`` 逐 env 独立更新，
因此上楼 env 与下楼 env 的课程进度天然分开推进，不需要拆成两个 Gym 任务。

课程模式（``curriculum=True``）下，难度沿行递增：``difficulty = (row + U[0,1)) / num_rows``，
台阶高度 = ``step_height_range[0] + difficulty × (step_height_range[1] - step_height_range[0])``。
上楼 / 下楼各自使用独立的 ``step_height_range``：上楼更难，拉满到 **0.40 m**；
下楼相对容易，上限先收到 **0.30 m**。两条曲线的参数互不影响，改对应常量即可调整。

逻辑继承平地场景 ``AS2WPiperXSceneCfg``，只替换 ``terrain``；机器人 / 接触传感器 /
灯光全部复用，避免重复配置。
"""

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx.scene_cfg import (
    AS2WPiperXSceneCfg,
)


# --------------------------------------------------------------------------- #
# 共用参数
# --------------------------------------------------------------------------- #
_NUM_ROWS = 10
_NUM_COLS = 20
_FLAT_PROPORTION = 0.30
_STAIR_PROPORTION = (1.0 - _FLAT_PROPORTION) / 2.0

# 上楼 / 下楼各自的台阶难度区间：同一个任务内联合训练，但难度参数独立。
# 上楼是主难点，末行可达 0.40 m；下楼对轮足更容易，先封顶 0.30 m。
_UP_STEP_HEIGHT_RANGE = (0.05, 0.40)
_DOWN_STEP_HEIGHT_RANGE = (0.05, 0.30)

_STAIR_STEP_WIDTH = 0.30
_STAIR_PLATFORM_WIDTH = 3.0
_STAIR_BORDER_WIDTH = 1.0


def _pyramid_stairs(proportion: float, step_height_range: tuple[float, float], *, inverted: bool):
    """构造正/倒金字塔楼梯子地形。"""
    cfg_cls = (
        terrain_gen.MeshInvertedPyramidStairsTerrainCfg
        if inverted
        else terrain_gen.MeshPyramidStairsTerrainCfg
    )
    return cfg_cls(
        proportion=proportion,
        step_height_range=step_height_range,
        step_width=_STAIR_STEP_WIDTH,
        platform_width=_STAIR_PLATFORM_WIDTH,
        border_width=_STAIR_BORDER_WIDTH,
        holes=False,
    )


def _stair_terrain_generator(sub_terrains: dict) -> TerrainGeneratorCfg:
    """构造沿行递增难度的课程地形生成器。"""
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=_NUM_ROWS,
        num_cols=_NUM_COLS,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        curriculum=True,
        sub_terrains=sub_terrains,
    )


def _stair_terrain_importer(generator: TerrainGeneratorCfg) -> TerrainImporterCfg:
    """用给定生成器构造楼梯 TerrainImporter（材质 / 可见性统一）。"""
    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=generator,
        # 从最容易的两档起步（≈0.05~0.13 m），随后由 ``terrain_levels_vel`` 逐步升难度。
        max_init_terrain_level=1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        # 生成地形默认是纯黑材质，给一个中性灰以便观察台阶。
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.35, 0.35, 0.35),
            roughness=0.8,
        ),
        debug_vis=False,
    )


# --------------------------------------------------------------------------- #
# 地形生成器（单个任务：平地 + 下楼 + 上楼）
# --------------------------------------------------------------------------- #
AS2W_STAIRS_TERRAIN_CFG = _stair_terrain_generator(
    {
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=_FLAT_PROPORTION),
        "pyramid_stairs": _pyramid_stairs(
            _STAIR_PROPORTION, _DOWN_STEP_HEIGHT_RANGE, inverted=False
        ),
        "pyramid_stairs_inv": _pyramid_stairs(
            _STAIR_PROPORTION, _UP_STEP_HEIGHT_RANGE, inverted=True
        ),
    }
)
"""联合课程地形：30% 平地 + 35% 下楼（≤0.30 m）+ 35% 上楼（≤0.40 m）。"""


@configclass
class AS2WPiperXStairSceneCfg(AS2WPiperXSceneCfg):
    """楼梯场景（平地 + 下楼 + 上楼，训练时一起采样）。"""

    terrain = _stair_terrain_importer(AS2W_STAIRS_TERRAIN_CFG)
