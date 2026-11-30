# SuperMimic 复现与四足/轮足多地形速度控制代码整理

> 调研时间：2026-11-27。优先收录作者官方仓库、可运行的社区复现，以及能直接落地到四足/四轮足的低层速度控制代码。仓库星数、分支和许可证会变化，使用前以仓库 README / LICENSE 为准。

## 0. 先给结论

1. **SuperMimic 官方是 Unitree G1 人形全身动作跟踪**，不是四足速度控制器。官方代码采用 Apache-2.0，基于 mjlab / MuJoCo Warp，公开任务只有 `SuperMimic-GenCoord-G1` 和 `SuperMimic-MaxCoord-G1`。
2. 官方代码里确实有 **velocity goal 的实现**（body-frame `[vx, vy, wz]`），但默认 `slot_mix={"motion": 1.0, "velocity": 0.0}`，且所有任务共享 motion-tracking reward。它不是开箱即用的四足速度控制。
3. 如果目标是“**四轮足/四足 + 多地形 + 速度指令**”的低层控制，优先看：
   - `ShengqianChen/DreamWaQ_Go2W`：Go2W，Isaac Gym，`vx/vy/wz` 速度指令，rough terrain，sim2real。
   - `zhaozijie2022/LocoLeggedWheel`：Go2W，Isaac Lab，rough terrain，动作低通滤波，sim2real。
   - `DeepRoboticsLab/rl_training`：M20 四轮足 + Lite3，Isaac Lab，rough terrain，速度指令，ONNX 导出；本仓库就是它的扩展。
4. 如果目标是“**SuperMimic 四足移植**”，按需求选：
   - 要“摇杆速度 → 参考动作 → 跟踪器”：`Houserz/supermimic-quadruped`（12-DoF Rover X1/Go1，平地，仿真）。
   - 要“Go2 + 地形 + 世界模型”：`Zhengtianjin/go2-supermimic`（Go2，平地/障碍/地形，但任务是追逐/闪避，不是速度指令）。
   - 要“轮腿 + 直接速度指令 + 世界模型”：`RadiantForever/supermimic_wheelbipe`（2 轮 2 腿，4D 指令，6D 动作，平地）。
   - 要“四足 + 多地形 + 世界模型”：`leggedrobotics/terrain-grounded-imagination`（ANYmal-D，3D 地形，但任务是 goal-reaching，不是速度指令）。
5. **推荐架构**：直接速度策略作为低层执行层；SuperMimic 用作训练加速器（世界模型 + imagined rollout）或技能/步态跟踪层。不要把 motion-tracking 策略直接替换成导航速度控制器。

### 一句话选型

| 目标 | 首选代码 | 关键限制 |
|---|---|---|
| 本仓库 M20 四轮足，多地形速度接口 | `DeepRoboticsLab/rl_training` + 本仓库 checkpoint | 现成 baseline；上坡低速仍需补强 |
| Go2W 四轮足，多地形速度 + sim2real | `DreamWaQ_Go2W` / `LocoLeggedWheel` | 分别对应 Isaac Gym / Isaac Lab |
| SuperMimic 四足，摇杆速度入口 | `Houserz/supermimic-quadruped` | 速度→规划器→跟踪器；平地、仅仿真 |
| SuperMimic 轮腿，直接速度指令 | `RadiantForever/supermimic_wheelbipe` | 最接近目标范式；平地、无 URDF |
| SuperMimic 四足 + 地形 + 世界模型 | `go2-supermimic` / `terrain-grounded-imagination` | 任务分别是追逐/闪避、goal-reaching，不是速度跟踪 |
| 官方方法 / 人形复现 | `HybridRobotics/supermimic` / `CuboiLeo` | G1 人形，不是四足速度控制器 |

---

## 1. SuperMimic 官方代码

| 项目 | 内容 |
|---|---|
| 论文 | [SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model](https://arxiv.org/abs/2610.28480) |
| 项目页 | <https://supermimic.github.io> |
| 官方代码 | <https://github.com/HybridRobotics/supermimic> |
| 依赖仓库 | <https://github.com/HybridRobotics/mjlab_research> |
| 许可 | Apache-2.0 |
| 机器人 | Unitree G1（人形，公开任务） |
| 仿真 | mjlab / MuJoCo Warp |
| 核心结果 | 单张 H100 约 3 小时，归一化回报超过 SONIC 的 0.90；论文报告 129,514 条 benchmark motion 中仅 25 条失败 |

### 1.1 方法要点

SuperMimic 的核心不是 PPO，而是：

1. 用标准刚体仿真器采 `(state, action, next_state, sim_ctx)` 转移；
2. 在回放 buffer 上拟合一个多步可微世界模型；
3. 在世界模型里做短时 imagined rollout；
4. 对 rollout 的 return 做 BPTT，把梯度传回策略；
5. 世界模型和策略在同一个循环里交替更新。

官方默认配置：

- 世界模型拟合窗口：8 步；
- 策略想象时域：32 步；
- 策略学习：直接 BPTT + critic bootstrap；
- 训练数据来自 mjlab 仿真，不依赖真实机器人。

### 1.2 官方代码结构

| 文件 | 作用 |
|---|---|
| `src/supermimic/models.py` | world model、actor、critic 网络 |
| `src/supermimic/learners/wm_learner.py` | 世界模型拟合（默认 8 步窗口） |
| `src/supermimic/learners/policy_learner.py` | imagined rollout + BPTT（默认 32 步） |
| `src/supermimic/envs/world_model_env.py` | 可微环境、reward、soft termination |
| `src/supermimic/tasks/task_spec.py` | motion task 与 velocity task 的 goal 定义 |
| `src/supermimic/tasks/env_cfgs.py` | G1 GenCoord / MaxCoord 环境配置 |
| `src/supermimic/runners/supermimic_runner.py` | 采数据、拟合世界模型、更新策略的主循环 |
| `src/supermimic/scripts/train.py` | 训练入口 |
| `src/supermimic/scripts/play.py` | 回放 / 交互入口 |
| `src/supermimic/runners/exporter.py` | 策略导出 |

### 1.3 安装与运行

```bash
# 官方要求 Linux + CUDA + uv
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic

CUDA_VISIBLE_DEVICES=0 uv run src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-G1 --runner.run_name demo

uv run src/supermimic/scripts/play.py \
  SuperMimic-GenCoord-G1 --wandb-path <RUN_PATH>
```

可用任务：

- `SuperMimic-GenCoord-G1`：广义坐标表示；
- `SuperMimic-MaxCoord-G1`：最大坐标表示。

### 1.4 官方代码里的 velocity task（容易误解）

`src/supermimic/tasks/task_spec.py` 已经实现了 body-frame 速度目标：

- `[vx_b, vy_b, wz_b]`；
- 默认范围约 `vx ∈ [-1.5, 1.5]`、`vy ∈ [-0.5, 0.5]`、`wz ∈ [-3.14, 3.14]`；
- 训练时从参考 motion 的 root 速度投影到 body frame，并加均匀噪声；
- 推理时可从 UI 滑条直接给速度。

但要注意：

- `supermimic_runner.py` 的默认 `slot_mix` 是 `{"motion": 1.0, "velocity": 0.0}`；
- 代码注释明确说 **所有任务共享 motion-tracking reward**；
- `play.py` 的 `initial_task` 可以在 `"motion"` / `"velocity"` 之间切，但这只是目标编码切换，不等于训练了一个速度跟踪策略。

因此，**官方 velocity task 是“速度目标编码 + 推理入口”，不是完整的四足速度控制任务**。要做真正的速度控制，需要：

1. 把 `slot_mix` 中 velocity 的比例调大；
2. 把 reward 换成速度跟踪（`track_lin_vel_xy_exp` / `track_ang_vel_z_exp`）；
3. 换成四足的 robot spec、动作维度和运动数据；
4. 加地形高度扫描 / 地形课程。

---

## 2. 官方复现与社区实现

| 项目 | 机器人 | 框架 | 内容 | 许可 | 适合用途 |
|---|---|---|---|---|---|
| [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) | G1 | mjlab / MuJoCo Warp | 作者官方实现 | Apache-2.0 | 首选，读论文后直接跑 |
| [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) | G1 | mjlab / MuJoCo Warp | 从论文独立复现，含 BONES-SEED 全量结果、实验日志、checkpoint | MIT | 想理解每个模块怎么从零实现 |
| [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) | G1 | mjlab | 快速复现，LAFAN1；被 wheelbipe 参考 | 见仓库 | 想快速跑通 LAFAN1 |
| [Motphys/Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic) | G1 | UniLab | 多后端 G1 全身跟踪 | 见仓库 | 想跨 mjwarp / MuJoCo / Motrix |
| [fuyichen0725/blinkmimic](https://github.com/fuyichen0725/blinkmimic) | G1 | mjlab | 单卡 4090 约 3 分钟跑 LAFAN1 40 条 | 见仓库 | 想快速验证训练配方 |
| [Huy-Quang-Dao/instantTrack](https://github.com/Huy-Quang-Dao/instantTrack) | G1 | mjlab | 更快的 SuperMimic 变体 | 见仓库 | 训练加速/调参参考 |
| [miao-org/awesome-supermimic](https://github.com/miao-org/awesome-supermimic) | 多 | 多 | 46 个 SuperMimic 实现、扩展、部署、数据资源 | CC0（清单本身） | 继续挖项目的第一入口 |

### 2.1 CuboiLeo 复现的关键数字

- BONES-SEED 全量 129,491 条：归一化回报 **0.930**，失败 **145** 条；
- 4×RTX 5090 训练 7.1 小时（约 28 GPU·h）；
- LAFAN1 40 条：0.56–0.59（论文观测）；加 anchor-relative 观测后 0.904；
- 世界模型 8 步开环误差 0.0065–0.0099。

它的 README 还记录了一个很重要的工程结论：**纯本体感知观测在长片段上会漂移**，整段 100–300 秒 LAFAN1 的 yaw 误差约 9 秒就超过 15°；加 anchor-relative pose 后才恢复到 0.904。这对四足长距离速度控制同样有参考价值：要么加绝对/相对锚点，要么用外部状态估计。

---

## 3. 四足 / 轮足 SuperMimic 移植

### 3.1 Houserz/supermimic-quadruped（12-DoF 四足 + 摇杆速度规划器）

- 仓库：<https://github.com/Houserz/supermimic-quadruped>
- 机器人：越疆 Rover X1（12-DoF 四足）；附 Unitree Go1 的 YAML；结构上支持 Go1/Go2/A1 这类“外展 + 两个俯仰”的 12-DoF 四足
- 仿真：mjlab / MuJoCo Warp
- 训练：基于 CuboiLeo 的 G1 复现改造；单张 H200、20,480 并行环境、5 万次迭代约 4.6 小时
- 数据：665 段动作（307 train + 270 hard + 88 holdout）
- 许可：代码 MIT；发布的跟踪器/规划器权重因 AI4Animation 数据为 **非商业研究** 许可

它做了两层：

1. **动作跟踪器**：一个策略跟踪重定向后的狗动捕；
2. **摇杆行走规划器**：SONIC 风格的运动学规划器，把摇杆输入变成接下来 1 秒的参考动作，每 0.1 秒重规划一次，由同一个跟踪器执行。

速度接口：

- 摇杆值就是目标速度；
- 最高前进 1.5 m/s、后退 0.8 m/s、横移 0.5 m/s、转向 0.9 rad/s；
- 125 台机器人 × 60 秒随机摇杆测试：0 摔倒，实际速度/摇杆比 `vx/vy/wz = 0.97/0.99/0.98`。

注意：

- 这是 **“速度 → 参考动作 → 跟踪器”** 的两级结构，不是单策略直接吃 `[vx, vy, wz]`；
- 公开评测是平地，没有地形课程；
- 仅仿真，没有真机结果；
- 移植到新四足需要 MJCF + `configs/robots/<name>.yaml` + 训练 spec；Go1 只完成了数据管线，没有训练 spec。

适合：想保留 SuperMimic 的“学出来的世界模型 + 动作跟踪”，同时需要摇杆速度入口的四足项目。

### 3.2 Zhengtianjin/go2-supermimic（Go2 + 障碍/地形，但任务是追逐/闪避）

- 仓库：<https://github.com/Zhengtianjin/go2-supermimic>
- 机器人：Unitree Go2
- 仿真：mjlab / MuJoCo Warp
- 任务：追一个逃跑的球，同时躲避扔来的球/杆；平地、障碍、地形三套任务
- 动作：12 个关节位置目标，PD 控制，50 Hz
- 观测：5 帧历史；平地 350 维、障碍 430 维、地形 735 维
- 地形：11×7 高度扫描，台阶 2–10 cm，箱体边缘 2–8 cm
- 许可：MIT

它不是速度控制器：

- 没有 base linear velocity 观测；
- 目标观测是 28 维的 `CHASE` / `DODGE` 两个 slot（位置、速度、可见性、年龄、是否杆、半长、是否激活）；
- 奖励是追逐/闪避/生存，不是 `track_lin_vel_xy`。

但它很有参考价值：

- 证明了 SuperMimic 的世界模型 + imagined rollout 可以训练四足；
- 给出了四足 height scan、障碍 LiDAR、地形课程的实现；
- 提供了三个 actor checkpoint 和评测/录制脚本。

适合：想做“感知地形 + 敏捷行为”的四足，而不是纯速度跟踪。

### 3.3 RadiantForever/supermimic_wheelbipe（轮腿 + 直接速度指令）

- 仓库：<https://github.com/RadiantForever/supermimic_wheelbipe>
- 机器人：wheelbipe V14_2（2 腿 + 2 轮，4 个主动腿关节 + 2 个轮关节）
- 仿真：Isaac Sim 5.1 + Isaac Lab 2.3.2 + PhysX
- 训练：完全不走 PPO；仿真采指令序列 → 拟合世界模型 → imagined rollout BPTT
- 指令：`[vx, vy, wz, height]`，4 维
- 动作：6 维（4 个腿位置目标 + 2 个轮速目标）
- 结果：前进 1.40 m/s（极限 1.50）、原地偏航 10.21 rad/s、腿高 0.20–0.28 m；16 条指令 0 摔倒、归一化回报 0.983
- 硬件：单张 RTX 4090、4096 并行环境、累计约 3.72 小时
- 许可：代码 MIT；机器人只有 USD 资产，没有 URDF

这是目前最接近“**轮腿 + 速度接口 + SuperMimic 训练范式**”的公开代码：

- 策略直接吃速度指令，不需要“先规划参考动作”；
- 轮子用速度伺服，腿用位置伺服；
- 世界模型只预测轮速，不建模轮子相位；
- 公开配置是平地，没有地形课程；
- 没有 URDF 就没有 IK，reset 姿态只能靠零动作静置；
- 老师 PPO 策略只在世界模型前 800 轮混入 buffer，不能声称完全不用老师。

适合：想把 SuperMimic 移植到四轮足速度控制的第一模板。扩展到四轮足时，需要把 `RobotSpec` 从 4 腿 + 2 轮扩展到 12 腿 + 4 轮，动作维度从 6 变 16，并重新标定世界模型状态/动作尺度。

### 3.4 leggedrobotics/terrain-grounded-imagination（ANYmal-D 多地形世界模型）

- 仓库：<https://github.com/leggedrobotics/terrain-grounded-imagination>
- 机器人：ANYmal-D（12 DoF 四足）；另有 Unitree G1 2D 版本
- 仿真：Isaac Lab 3.0 / Newton
- 地形：楼梯、缺口、坑、踏脚石、爬升/下降/跳跃障碍；3D 地形距离查询 + 接触力预测
- 训练：30k 迭代、4096 环境、RTX PRO 6000 约 5.6 小时
- 许可：MIT；README 报告有真机验证（以仓库说明和视频为准）

关键区别：

- G1 2D 版本是 **velocity command** 的稀疏地形行走；
- ANYmal-D 3D 版本是 **goal-reaching**（目标 `x, y, heading, remaining time`），不是 `[vx, vy, wz]` 速度指令；
- 它把地形从仿真器以可微查表方式接入世界模型，想象时仍能读到真实地形高度/距离；
- 接触力预测 + impact penalty 是四足多地形非常值得借鉴的部分。

适合：想做“四足 + 多地形 + 世界模型”的话，用它做地形/接触/课程参考；把 goal-reaching reward 换成速度跟踪 reward，就能接近你要的速度接口。

### 3.5 nico-bohlinger/xsoma（G1 速度跟踪 + 崎岖地形，方法参考）

- 仓库：<https://github.com/nico-bohlinger/xsoma>
- 机器人：Unitree G1（人形）
- 任务：Holosoma 的 G1 速度跟踪（前进/侧移/转向）+ 随机崎岖地形
- 方法：SuperMimic / XMimic 的世界模型 + imagined rollout；JAX + MuJoCo Warp
- 结果：4×H100 0.77 分钟达到 Holosoma FastSAC 的门槛；单 H100 2.50 分钟
- 许可：MIT

它不是四足，但它是“**速度指令 + 崎岖地形 + 世界模型**”最直接的方法对照。四足版可以把它的 task/reward 替换成 Go2W/M20 的速度任务。

### 3.6 其他可参考的四足/地形扩展

| 项目 | 内容 | 与本题关系 |
|---|---|---|
| [SuperMimic-perceptive](https://github.com/mode1223345/SuperMimic-perceptive) | G1 深度感知 + 平地/台阶控制对照 | 地形感知参考；控制对照仍在进行 |
| [yhx1203/supermimic_parkour](https://github.com/yhx1203/supermimic_parkour) | G1 五项技能 parkour | 多技能/跑酷参考 |
| [panhainan2020/SuperMimic-MuJoCo](https://github.com/panhainan2020/SuperMimic-MuJoCo) | MuJoCo 评测、LAFAN/100STYLE | 评测/可视化参考 |
| [tianshuwu/supermimic-retargeted](https://github.com/tianshuwu/supermimic-retargeted) | G1/A3/X2 Ultra 重定向 | 多本体数据管线参考 |

---

## 4. 直接“多地形 + 速度接口”的低层控制代码

这一节是“现在就能用于导航/多地形速度控制”的代码，不是 SuperMimic 方法本身。

| 项目 | 机器人 | 框架 | 速度指令 | 地形 | 动作 | 部署 | 许可/备注 |
|---|---|---|---|---|---|---|---|
| [DeepRoboticsLab/rl_training](https://github.com/DeepRoboticsLab/rl_training) | M20（四轮足）、Lite3（四足） | Isaac Lab 2.3 | `vx/vy/wz` | ROUGH_TERRAINS + 课程 | M20：12 腿位置 + 4 轮速度 = 16 | ONNX / sdk_deploy | BSD-3；本仓库的基础 |
| [ShengqianChen/DreamWaQ_Go2W](https://github.com/ShengqianChen/DreamWaQ_Go2W) | Go2W（四轮足） | Isaac Gym | `vx ±1.0, vy ±0.6, yaw ±1.0` | trimesh rough，10×20 地形，height scan | 16 | sim2real（unitree_sdk2） | 未声明许可证；商用前确认 |
| [zhaozijie2022/LocoLeggedWheel](https://github.com/zhaozijie2022/LocoLeggedWheel) | Go2W（四轮足） | Isaac Lab 2.2.1 | 同上 | 复杂地形 | 16 | sim2real | 动作低通滤波；适合对比 Isaac Lab 版 |
| [Albusgive/wheel_legged_genesis](https://github.com/Albusgive/wheel_legged_genesis) | 双轮腿（2 轮） | Genesis | `lin_vel` / `ang_vel` | rough road / 连续坡 / 自定义地形 | 轮 + 腿 | MuJoCo sim2sim | 不是四轮足，但轮腿接口和地形课程可参考 |
| [zyicome/Wheel-Legged-Lab](https://github.com/zyicome/Wheel-Legged-Lab) | 双轮腿（2 轮） | Isaac Lab | 速度/高度/跳跃 | 平地 + 7 cm 障碍 | VMC + 轮速 | 仅仿真 | 平衡/跳跃/越障参考，不是多地形速度控制器 |
| [haozhang04/LeggedSkillDeploy](https://github.com/haozhang04/LeggedSkillDeploy) | Go2W、M20、Go2、G1 等 | 部署框架 | 状态机 + 多策略 | 取决于策略 | 取决于策略 | MuJoCo/Gazebo/真机 | 部署/FSM 参考，不是训练代码 |
| [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | Go2/A1 等 | Isaac Gym | `vx/vy/wz` | rough terrain | 12 | sim2real | BSD-3；Unitree 官方基线 |
| [fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab) | 多种四足/轮足 | Isaac Lab | `vx/vy/wz` | rough terrain | 因机器人 | 导出 | Apache-2.0；Isaac Lab 扩展库 |
| [chengxuxin/extreme-parkour](https://github.com/chengxuxin/extreme-parkour) | Go1/Go2 | Isaac Gym | 速度 + 目标 | parkour 多地形 | 12 | teacher-student | 许可需确认；多地形课程参考 |
| [leggedrobotics/legged_gym](https://github.com/leggedrobotics/legged_gym) | ANYmal/Go1 等 | Isaac Gym | `vx/vy/wz` | rough terrain | 12 | 导出 | 经典基线；许可需确认 |
| [Improbable-AI/walk-these-ways](https://github.com/Improbable-AI/walk-these-ways) | Go1 | Isaac Gym | `vx/vy/wz` | 平地/轻地形 | 12 | sim2real | 许可需确认；Go1 速度控制经典工作 |

### 4.1 选型建议

- **四轮足 + 多地形 + 真机部署**：优先 `DeepRoboticsLab/rl_training`（M20）或 `DreamWaQ_Go2W` / `LocoLeggedWheel`（Go2W）。
- **四足 + 多地形 + 速度**：`unitree_rl_gym` 或 `robot_lab`；想加 parkour 就看 `extreme-parkour`。
- **只做部署/多策略切换**：`LeggedSkillDeploy` + DeepRobotics `sdk_deploy`。
- **轮腿平衡/跳跃**：`Wheel-Legged-Lab`、`wheel_legged_genesis`。

---

## 5. 本仓库已有的 M20 四轮足低层速度控制

本仓库 `D:\nvidia-isaac-sim\loco-manip-unified-rl-agent` 已经包含一套可用的 M20 四轮足低层策略，建议先把它作为 baseline，而不是从零重写。

### 5.1 接口

| 量 | 值 |
|---|---|
| 机器人 | M20：12 个腿关节 + 4 个轮关节 |
| 策略频率 | 50 Hz（`sim.dt=0.005 × decimation=4`） |
| 策略输入 | `policy_obs (83)` + `history_flat (10×70=700)` |
| 策略输出 | `action (16)`：12 腿位置 + 4 轮速度 |
| 腿目标 | `q_des = q_default + gain * a`；hipx 0.125，hipy/knee 0.25 |
| 轮目标 | `ω_des = 5.0 * a`；轮子速度伺服 |
| 高度/姿态 | 由高层 `body_pose` / `ee_pose` 命令驱动；机械臂 IK 不占动作维度 |

### 5.2 关键文件

| 文件 | 作用 |
|---|---|
| `source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py` | 地形、height scanner、命令、观测、奖励、课程 |
| `source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/rough_env_cfg.py` | M20 动作、命令、关节名、观测 scale |
| `source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/flat_env_wbc_cfg.py` | `vx/vy/wz ±1.0`、body pose、EE 课程 |
| `source/rl_training/rl_training/tasks/manager_based/locomotion/highlevel/mdp/low_level_policy_action.py` | 高层调用低层策略、命令路由、history |
| `scripts/reinforcement_learning/rsl_rl/export_deploy_policy.py` | TorchScript + ONNX + layout 导出 |
| `docs/deploy_sim2sim_sim2real_zh.md` | 50 Hz / 83+700 / 16 维接口、关节序、部署坑 |
| `docs/model_zoo_zh.md` | 平地 / 多地形 checkpoint 索引、指标、播放命令 |

### 5.3 多地形与命令范围

- `velocity_env_cfg.py` 默认使用 `ROUGH_TERRAINS_CFG`，并带 terrain curriculum；
- M20 rough env 的默认命令是 `lin_vel_x=(0.0, 0.9)`、`lin_vel_y=(0.0, 0.0)`、`ang_vel_z=(-1.0, 1.0)`；
- WBC flat 任务里是 `lin_vel_x=(-1.0, 1.0)`、`lin_vel_y=(-1.0, 1.0)`、`ang_vel_z=(-1.0, 1.0)`；
- 多地形推荐 checkpoint：`logs/rsl_rl/history_adaptation/2026-10-02_00-44-42_cloud_slowvx20k/model_19999.pt`；
- 多地形策略在 `(0,0,0)` / `(0.5,0,0)` / `(1.0,0,0)` 三档固定命令下评测，具体指标见 `docs/model_zoo_zh.md`。

### 5.4 常用命令

```bash
# 列出环境
python scripts/tools/list_envs.py

# 训练 M20 rough
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=Rough-Deeprobotics-M20-v0 --headless

# 播放多地形策略（示例）
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task=Rough-Slopes-SlowVx-History-Adaptation-Deeprobotics-M20-play-v0 \
  --checkpoint=logs/rsl_rl/history_adaptation/2026-10-02_00-44-42_cloud_slowvx20k/model_19999.pt \
  --num_envs=4

# 导出部署态
python scripts/reinforcement_learning/rsl_rl/export_deploy_policy.py \
  --run logs/rsl_rl/history_adaptation/2026-10-02_00-44-42_cloud_slowvx20k \
  --checkpoint model_19999.pt

# 打印权威接口 layout
python scripts/reinforcement_learning/rsl_rl/probe_deploy_layout.py \
  --task History-Adaptation-Deeprobotics-M20-v0 --headless --num_envs 2
```

### 5.5 已知短板

- rough env 的 policy 观测里关掉了 `base_lin_vel` 和 `height_scan`，属于盲走 + history adaptation；critic 才有特权信息；
- 多地形策略的训练分布大约到 terrain level 4.7/9；
- 上坡 + 低/零速是已知短板：`(0,0,0)` 在上坡的速度误差约为平地的 4.4 倍；
- 真机部署要把训练终止阈值（倾角 > 0.8 rad、root 高度 < 0.30 m）当保护阈值，不要当“还能跑”的边界。

---

## 6. 四条落地路线

### 路线 A：直接速度控制（推荐用于导航/多地形）

适用：高层导航给 `[vx, vy, wz]`，低层要稳定、低延迟、可部署。

做法：

1. 用本仓库 M20 或 `DreamWaQ_Go2W` / `LocoLeggedWheel` 作为低层；
2. 保持 body-frame 速度指令 + terrain curriculum；
3. 用固定命令、地形网格、push 测试做评测；
4. 用 ONNX / TorchScript 导出，按 `docs/deploy_sim2sim_sim2real_zh.md` 对齐 50 Hz、history、关节序、轮符号。

优点：成熟、可解释、延迟低、和导航接口直接对齐。

缺点：步态风格由奖励塑形决定，不会自动学会丰富的动作技能。

### 路线 B：SuperMimic 作为训练加速器

适用：已有速度任务，想用世界模型减少仿真步数/GPU 时间。

做法：

1. 保持 M20/Go2W 的速度任务、奖励、地形、动作空间不变；
2. 从仿真采 `(state, action, next_state, sim_ctx)`；
3. 拟合世界模型（8 步窗口）；
4. 在模型里 imagined rollout 16–32 步，BPTT 更新策略 + critic；
5. 定期用仿真刷新 buffer，保留 PPO baseline 做对照；
6. 多地形时把地形高度/接触力做成可微查表（参考 TGI）。

关键点：

- 动作维度 16（12 腿 + 4 轮），状态里要有轮速，不一定要轮子相位；
- 世界模型只预测机器人自身动力学，地形/接触从仿真器读；
- 终止条件用 soft termination，避免 imagined rollout 在摔倒后继续；
- 先用 4096 环境、batch 2048–8192、horizon 16–32 做 smoke test，再放大。

优点：保留速度接口，训练效率可能大幅提升。

缺点：工程量大；世界模型误差、BPTT 稳定性、reset 采样都要调。

### 路线 C：速度 → 规划器 → 跟踪器

适用：想要自然的步态/动作风格，速度精度要求不那么高。

做法：

1. 用 `Houserz/supermimic-quadruped` 的摇杆规划器，把 `[vx, vy, wz]` 变成未来 1 秒的参考动作；
2. 用同一个跟踪策略执行；
3. 在规划器前加一层速度限幅/平滑；
4. 需要地形时，给规划器和跟踪器加 height scan / 地形代价。

优点：动作自然、可复用动捕数据、能扩展到坐下/握手/跳舞等技能。

缺点：不是严格的闭环速度控制器；平地验证；规划器需要针对新机器人重训；延迟比直接速度策略高。

### 路线 D：混合（推荐长期方案）

- 低层默认走路线 A 的直接速度策略；
- 技能层用路线 C 的跟踪器（坐下、握手、跳舞、倒地起身）；
- 高层 FSM / 选择器根据任务切换；
- 训练侧用路线 B 的世界模型加速低层或技能层。

本仓库已经有高层/低层分层（`highlevel/mdp/low_level_policy_action.py`），适合把技能跟踪器作为额外的低层 policy 挂进去。

---

## 7. 移植/复现检查清单

### 7.1 机器人 spec

- [ ] 关节顺序：Isaac 原生序 / MuJoCo 序 / 动作序三者一致；
- [ ] 轮关节识别：`*_wheel_joint` 或等价命名；
- [ ] 动作缩放：腿位置 scale、轮速 scale；
- [ ] PD 增益、力矩上限、速度上限；
- [ ] 默认站姿、初始高度、终止高度/倾角；
- [ ] 左右腿镜像符号（hipx/hipy/knee 的符号最容易错）。

### 7.2 观测与命令

- [ ] `base_ang_vel`、`projected_gravity`、`joint_pos`、`joint_vel`、`last_action`；
- [ ] 速度命令 `[vx, vy, wz]` 在 body frame；
- [ ] 命令范围、噪声、重采样时间、站立比例；
- [ ] history 长度与顺序（最旧→最新）；
- [ ] 是否要 height scan / LiDAR / 地形图；
- [ ] 真机上是否能量 `base_lin_vel`（多数机器人不能，需估计器或盲走）。

### 7.3 奖励

- [ ] `track_lin_vel_xy_exp`；
- [ ] `track_ang_vel_z_exp`；
- [ ] 高度/姿态跟踪；
- [ ] action rate、joint velocity、wheel power；
- [ ] 接触/腾空时间、足滑、地形惩罚；
- [ ] 终止惩罚、soft termination。

### 7.4 世界模型

- [ ] 状态/动作维度与归一化；
- [ ] 8 步拟合窗口；
- [ ] 16–32 步 imagined rollout；
- [ ] critic bootstrap；
- [ ] reset 采样（正常/失败样本都要）；
- [ ] 地形/接触可微查表（多地形时）；
- [ ] 世界模型误差 `wm_err8`、想象存活率 `imag_survival` 监控。

### 7.5 部署

- [ ] 50 Hz 策略频率；
- [ ] ONNX / TorchScript 输入名、顺序、维度；
- [ ] 观测 scale / clip 顺序；
- [ ] history 推窗节奏（20 ms，不是每个物理步）；
- [ ] 轮速符号、腿关节映射；
- [ ] 软启动、力矩/速度限幅、通信超时、急停；
- [ ] 训练终止阈值作为接管阈值。

---

## 8. 最小复现命令汇总

### 8.1 官方 SuperMimic

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic

CUDA_VISIBLE_DEVICES=0 uv run src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-G1 --runner.run_name demo
```

### 8.2 Houserz 四足

```bash
git clone https://github.com/Houserz/supermimic-quadruped.git
cd supermimic-quadruped

# 按 README 下载数据/权重后：
uv run sm-train --run-name rover --robot rover \
  --data.npz-dir data/npz/rover --data.manifest data/npz/rover/manifest.csv \
  --data.group train,hard

uv run python scripts/eval_benchmark.py \
  --ckpt logs/rover/ckpt_latest.pt \
  --npz-dir data/npz/rover --manifest data/npz/rover/manifest.csv --group holdout
```

### 8.3 wheelbipe 轮腿

```bash
git clone https://github.com/RadiantForever/supermimic_wheelbipe.git
cd supermimic_wheelbipe

export WHEELBIPE_ASSET_ROOT=/path/to/wheeled-legged_RL/source/agent_world/agent_world/assets/usd_files

python tools/selftest_cpu.py
python tools/calibrate.py --headless
python supermimic_wheelbipe/train.py --headless \
  --num_envs 4096 --iterations 24000 \
  --lin_vel_x -1.5 1.5 --ang_vel_z -10.21 10.21 --height_range 0.20 0.28 \
  --log_dir logs/wb_final
```

### 8.4 TGI ANYmal-D

```bash
git clone https://github.com/leggedrobotics/terrain-grounded-imagination.git
cd terrain-grounded-imagination

# 先按 README 安装 Isaac Lab 3.0 + Newton
cd tgi_anymal
python scripts/train.py --log_dir logs/<run_name>
```

### 8.5 Go2W 速度控制

```bash
# DreamWaQ_Go2W（Isaac Gym）
git clone https://github.com/ShengqianChen/DreamWaQ_Go2W.git
cd DreamWaQ_Go2W
python legged_gym/scripts/train.py --task=go2w

# LocoLeggedWheel（Isaac Lab）
git clone https://github.com/zhaozijie2022/LocoLeggedWheel.git
cd LocoLeggedWheel
python locowheeledlegged/scripts/train.py \
  --task Isaac-LocomotionGo2W-v1 --num_envs=4096 --headless
```

---

## 9. 风险与注意事项

### 9.1 许可证

- SuperMimic 官方：Apache-2.0；
- CuboiLeo：MIT；
- Houserz：代码 MIT，但发布的跟踪器/规划器权重受 AI4Animation 非商业条款影响；
- Go2-SuperMimic：MIT，仅仿真；
- wheelbipe：代码 MIT，但机器人只有 USD，没有 URDF；
- TGI：MIT，但依赖 Isaac Lab 3 / Newton；
- DreamWaQ_Go2W / LocoLeggedWheel：仓库未明确许可证，商用前必须确认；
- legged_gym / extreme-parkour / walk-these-ways：GitHub 识别为 NOASSERTION，使用前确认。

### 9.2 技术坑

- 坐标系：body frame vs world frame，`vx/vy/wz` 的符号和旋转顺序；
- 关节序：Isaac 原生序、MuJoCo 序、动作序经常不同；
- 轮符号：左/右轮反向安装时，速度目标要取负；
- 动作 scale：腿位置和轮速分开标定；
- history：顺序、长度、推窗节奏；
- ONNX：输入名/顺序、动态 batch、scale/clip；
- 地形：训练分布外的坡/台阶不要指望；
- 低速上坡：M20 已知短板，需要专门课程或奖励修正；
- 真机：base linear velocity 多数不可直接测，需估计器或盲走；
- 安全：终止阈值、力矩/速度限幅、通信超时、急停。

### 9.3 方法坑

- SuperMimic 默认不是速度控制器；velocity task 只是 goal 编码，reward 仍是 motion tracking；
- 世界模型误差会在长 rollout 累积，必须监控 8 步误差和想象存活率；
- imagined rollout 里的终止要用 soft termination，否则摔倒后还在“刷奖励”；
- 失败样本也要进 buffer，否则世界模型只见过成功轨迹；
- 多地形时，地形/接触不要硬学，优先用仿真器可微查表；
- 不要把 motion-tracking 策略直接接到导航速度接口上，接口语义不一致。

---

## 10. 参考链接

### SuperMimic 官方/复现

- <https://arxiv.org/abs/2610.28480>
- <https://supermimic.github.io>
- <https://github.com/HybridRobotics/supermimic>
- <https://github.com/HybridRobotics/mjlab_research>
- <https://github.com/CuboiLeo/SuperMimic-Reproduced>
- <https://github.com/zita-ch/supermimic_vibed>
- <https://github.com/Motphys/Uni-SuperMimic>
- <https://github.com/fuyichen0725/blinkmimic>
- <https://github.com/Huy-Quang-Dao/instantTrack>
- <https://github.com/miao-org/awesome-supermimic>

### 四足/轮足 SuperMimic 移植

- <https://github.com/Houserz/supermimic-quadruped>
- <https://github.com/Zhengtianjin/go2-supermimic>
- <https://github.com/RadiantForever/supermimic_wheelbipe>
- <https://github.com/leggedrobotics/terrain-grounded-imagination>
- <https://github.com/nico-bohlinger/xsoma>
- <https://github.com/mode1223345/SuperMimic-perceptive>
- <https://github.com/yhx1203/supermimic_parkour>
- <https://github.com/panhainan2020/SuperMimic-MuJoCo>
- <https://github.com/tianshuwu/supermimic-retargeted>

### 多地形速度控制

- <https://github.com/DeepRoboticsLab/rl_training>
- <https://github.com/DeepRoboticsLab/sdk_deploy>
- <https://github.com/DeepRoboticsLab/Lite3_rl_deploy>
- <https://github.com/ShengqianChen/DreamWaQ_Go2W>
- <https://github.com/zhaozijie2022/LocoLeggedWheel>
- <https://github.com/Albusgive/wheel_legged_genesis>
- <https://github.com/zyicome/Wheel-Legged-Lab>
- <https://github.com/haozhang04/LeggedSkillDeploy>
- <https://github.com/unitreerobotics/unitree_rl_gym>
- <https://github.com/fan-ziqi/robot_lab>
- <https://github.com/chengxuxin/extreme-parkour>
- <https://github.com/leggedrobotics/legged_gym>
- <https://github.com/Improbable-AI/walk-these-ways>

### 本仓库内相关文档

- `docs/deploy_sim2sim_sim2real_zh.md`
- `docs/model_zoo_zh.md`
- `docs/train_history_flat_zh.md`
- `source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py`
- `source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/rough_env_cfg.py`
- `source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/flat_env_wbc_cfg.py`
- `source/rl_training/rl_training/tasks/manager_based/locomotion/highlevel/mdp/low_level_policy_action.py`
