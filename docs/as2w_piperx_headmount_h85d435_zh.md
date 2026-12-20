# AS2-W X + Piper X HeadMount 全平台 AS2_H85_D435 集成

**资产**：`deep_robotics_model/AS2W_PiperX_HeadMount_H85D435/`

**输入 CAD**：`deep_robotics_model/前置D435低位版/AS2_H85_D435.step`（仅本机保留，不入库）

本次安装的是完整低位平台，不是之前只做 D435 背板的
`AS2W_PiperX_HeadMount_D435`。原有 `AS2W_PiperX` 和
`AS2W_PiperX_HeadMount` 资产没有覆盖。

## 1. 交付内容

| 文件 | 用途 |
|---|---|
| `deep_robotics_model/AS2W_PiperX_HeadMount_H85D435/urdf/AS2W_PiperX_HeadMount_H85D435.urdf` | 整机 URDF，31 links / 30 joints |
| `deep_robotics_model/AS2W_PiperX_HeadMount_H85D435/h85_mass_properties.json` | STEP 质量、CoM、惯量、装配和接触间隙 |
| `deep_robotics_model/AS2W_PiperX_HeadMount_H85D435/urdf/as2_h85_d435_platform.urdf` | 独立平台 + D435 URDF |
| `scripts/tools/build_as2w_piperx_headmount_h85.py` | 从 STEP 重建资产 |
| `deep_robotics_model/AS2W_PiperX_HeadMount_H85D435/usd/` | Isaac Sim 首次加载自动生成，不入库 |

STEP 共有 48 个实体。本资产纳入结构平台实体
`[0,1,2,3,4,5,7..21]`、D435 背板 `38` 和 D435 简化包络 `39`。Piper X 臂座实体、
电池/Orin/DC-DC/立柱等设备占位和散装螺钉没有计入，避免与现有模型重复计算。

## 2. 装配与对齐

平台以 CAD 原点为坐标系，主甲板下表面为 `z = 0`。机械臂基座没有让用户手工微调，
而是直接落到 CAD 的臂座上：

| 固定关节 | 平移（m） |
|---|---|
| `base_link -> h85_platform_link` | `(0.055, 0, 0.0903)` |
| `h85_platform_link -> arm_base_link` | `(0.148, 0, 0.089)` |
| `h85_platform_link -> d435_bracket_link` | `(0.187, 0, 0.089)` |
| `d435_bracket_link -> d435_camera_link` | `(0.0225, 0, 0.019)` |

折算到 `base_link`：

| 基准 | 位置（m） |
|---|---|
| Piper X 臂基座 | `(0.2030, 0, 0.1793)` |
| D435 背板基准 | `(0.2420, 0, 0.1793)` |
| D435 相机原点 | `(0.2645, 0, 0.1983)` |

因此背板基准比臂基座正好前移 **39.0 mm**，与 CAD 关系一致。原 HeadMount 的臂座是
`(0.20, 0, 0.145)`，全平台版相对前移 3 mm、升高 34.3 mm；这是平台 CAD 座面决定的，
不是人工试出来的偏移。

![全平台四视图](imgs/as2w_piperx_headmount_h85d435_views.png)

![全平台侧视细节](imgs/as2w_piperx_headmount_h85d435_side_detail.png)

![基座与 D435 对齐剖面](imgs/as2w_piperx_headmount_h85d435_profile.png)

## 3. 质量、惯量与摩擦

结构铝件按 6061-T6、`2700 kg/m^3` 计算；D435 用产品标称 72 g，而不是把简化包络
按实心铝计算。

| Link | 质量 | 说明 |
|---|---:|---|
| `h85_platform_link` | `1.678405575 kg` | STEP 体积、CoM、完整惯量 |
| `d435_bracket_link` | `0.021938772 kg` | 2.5 mm 铝背板 |
| `d435_camera_link` | `0.072 kg` | D435 简化包络 |
| 新增合计 | `1.772344347 kg` | 不含螺钉和线束 |

平台 CoM 在平台坐标系中为：

```text
(-0.004607947, 0.000002859, 0.063080488) m
```

完整惯量张量（包括 `ixz = -0.001367747 kg m^2`）写在
`h85_mass_properties.json`。新任务保留这三个 link 的原始质量/惯量，不参与
HeadMount 原有的 mass/inertia/CoM 随机化。摩擦固定为：

| Link | 静摩擦 / 动摩擦 |
|---|---|
| 平台 | `0.60 / 0.45` |
| D435 背板 | `0.60 / 0.45` |
| D435 相机 | `0.50 / 0.40` |

## 4. 铝铣加工必须处理的间隙

用实际 `base_link.STL` 表面对平台 10 个支撑点做垂向检查，得到：

| 支撑组 | 间隙 |
|---|---:|
| 后部 6 个座 | `4.14..4.20 mm` |
| 前部 4 个头部凸台 | `0.27..2.22 mm` |
| 全局最小 | `0.267 mm` |

因此不能把 CAD 原始座面直接硬压到机身上。后座需要约 4.2 mm 的加工垫片/局部垫台，
前凸台需要 0.3..2.2 mm 的局部配磨或垫片。最小 0.267 mm 已经小于普通机加工公差，
必须做试装和实测配磨。

该结果是离散垂向射线对 `base_link.STL` 的几何检查；STL 不是水密体，不能当作经过
认证的碰撞或公差分析。

## 5. Isaac Sim 任务

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-play-v0
Visualize-AS2W-PiperX-HeadMount-H85D435-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-v0
```

任务仍为 24 个主动关节、16 维动作，policy/critic/history/privileged 维度保持
`83/86/700/54`，所以 HeadMount checkpoint 可以直接加载。EE 命令几何已按新臂座更新：

```text
sampled_height = 0.6274
collision_lower = [-0.523, -0.28, -0.6395]
collision_upper = [ 0.137,  0.28, -0.0495]
```

静态验证读数：31 bodies、24 active joints、臂座
`(0.203000, 0, 0.179300) m`、背板基准 `(0.242000, 0, 0.179300) m`、相机
`(0.2645, 0, 0.1983) m`。

### 5.1 除 roll 的平地全姿态微调

新增任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-v0
```

配置位于：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/attitude_env_cfg.py
```

训练口径：

| 项目 | 值 |
|---|---|
| 地形 | 平地 |
| `base_velocity.lin_vel_x` | 固定 `[-1, 1] m/s` |
| 机身 height | 初始固定 `0.4466 m`；25k 步后放开到 `[0.33, 0.45] m` |
| 机身 pitch | 初始固定 `0`；50k 步后放开到 `[-0.35, 0.35] rad` |
| 机身 roll | 全程固定 `0` |
| 末端 `o_roll` / `o_pitch` / `o_yaw` | 原三阶段 EE 课程保持不变 |
| `upward` 奖励 | 已移除 |
| vx / body roll 放大课程 | 已移除 |
| body height / body pitch 课程 | 保留原有节奏 |

从 HeadMount 的 `model_19999.pt` 热启动，迭代计数重置为 0，网络和
`83/86/700/54` 观测布局不变。本机启动命令：

```powershell
C:\Users\autolab\miniconda3\python.exe scripts\tools\run_local_training_queue.py `
  --tasks h85d435_attitude --num-envs 4096 --iterations 20000 --seed 42
```

训练目录：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/
  2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/
```

状态文件：`logs/queue/status.json`。

20k 迭代已完成，最终评测（随机全姿态、固定速度、带 push 抗扰、与原 HeadMount
checkpoint 的同条件对比）见
[`as2w_piperx_headmount_h85d435_training_eval_zh.md`](as2w_piperx_headmount_h85d435_training_eval_zh.md)。
零命令接管启动测试见
[`as2w_piperx_headmount_h85d435_startup_test_zh.md`](as2w_piperx_headmount_h85d435_startup_test_zh.md)。

## 6. HeadMount checkpoint 回放测试

使用同一个 `model_19999.pt`、同一 seed 42、1 个环境、无头模式运行 600 步：

| 指标 | 原 HeadMount | 全平台 H85D435 |
|---|---:|---:|
| 终止 | 无 | 1 次，第 304 步（重复测试 313 步） |
| 终止项 | - | `root_height_below_minimum` |
| 根高最小值 | `0.3299 m` | `0.2802 m` |
| 最大倾角 | `21.48 deg` | `29.65 deg` |

结论：全平台模型能正常加载、站立和行走，但原来的 HeadMount 策略并不是为这多出来的
`1.772 kg` 头部质量训练的。全平台版在 600 步内触发了一次继承自 HeadMount 的
`0.28 m` 根高终止，身体下沉和倾角都明显大于基线。该结果用于结构/仿真联调，不能
表述为“原策略在全平台上性能不变”。正式使用前应针对全平台微调或重训低层策略，
并复核 EE 跟踪和轮足接触。

## 7. 模型边界与加工风险

- 平台、臂座和 D435 都是固定关节；没有螺栓预紧、背板柔性、振动或疲劳。
- D435 是 25 x 90 x 25 mm 简化包络，光学器件、USB 线和散热细节未逐一建模。
- 设备占位没有纳入机器人质量，实际整机质量需要把电池、Orin、DC-DC、线束等另算。
- 源 CAD 明确说明：头部厂家不建议承力，背部六孔的额定力矩仍待厂家确认。静态装配
  通过不能证明支架强度、振动寿命或带臂行走安全。
- 本资产用于样机试装、Isaac Sim 联调和设计评审，不是已认证的加工图。

重建命令：

```powershell
C:\Users\autolab\miniconda3\python.exe scripts\tools\build_as2w_piperx_headmount_h85.py --force
```
