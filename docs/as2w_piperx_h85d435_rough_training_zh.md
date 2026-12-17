# AS2W-PiperX H85D435 多地形无楼梯训练记录

## 目标

在已完成楼梯训练的基础上，训练一个 no-stairs 多地形鲁棒行走模型：

- 地形：平地、随机粗糙、上坡、下坡；Hard 阶段额外加入低矮 boxes。
- 命令：有效 5D 命令 `[vx, vy, wz, height, pitch]`，`roll` 固定为 0。
- 机械臂：继续由 `ee_pose` 命令驱动 IK，目标在工作空间内随机变化，形成底盘反作用扰动。
- 奖励：不增加 `ee_position_tracking` 和 `ee_orientation_tracking`。
- 策略布局：policy 83 / history 700 / action 16，与楼梯模型完全兼容。

## 任务

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Easy-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-play-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-play-v0
```

配置入口：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/
  as2w_piperx_headmount_h85d435/low_level/rough_env_cfg.py
```

## 地形

Easy：

```text
flat            15%
random_rough    45%   噪声 0.01~0.035
up_slope        20%   坡度上限 0.25
down_slope      20%   坡度上限 0.25
```

Main：

```text
flat            10%
random_rough    40%   噪声 0.01~0.05
up_slope        25%   坡度上限 0.40
down_slope      25%   坡度上限 0.40
```

Hard：

```text
flat            15%
random_rough    35%   噪声 0.02~0.08
up_slope        20%   坡度上限 0.40
down_slope      20%   坡度上限 0.40
boxes           10%   高度 0.03~0.10 m
```

Easy/Main 保留 terrain fall-gated curriculum；Hard 同样保留地形等级课程，
但命令和 IK 扰动直接使用最终范围。

## 5D 命令课程

Easy/Main 初始命令：

```text
vx      0.0 ~ 0.5
vy     -0.15 ~ 0.15
wz     -0.25 ~ 0.25
height  0.400 ~ 0.445
pitch  -0.10 ~ 0.10
roll    0
```

第 1000 迭代后：

```text
vx     -0.3 ~ 0.8
vy     -0.35 ~ 0.35
wz     -0.55 ~ 0.55
height  0.35 ~ 0.45
pitch  -0.22 ~ 0.22
```

第 4000 迭代后：

```text
vx     -0.6 ~ 1.0
vy     -0.45 ~ 0.45
wz     -0.75 ~ 0.75
height  0.33 ~ 0.45
pitch  -0.30 ~ 0.30
```

## IK 扰动

机械臂不进入 policy action，仍由 `CommandDrivenIKAction` 读取 `ee_pose` 命令。

```text
Easy:  p_l 0.40~0.47, p_pitch -0.30~0.02, p_yaw ±0.35, T_traj 1.5~3.0 s
Main:  p_l 0.34~0.50, p_pitch -0.55~0.15, p_yaw ±0.85, T_traj 1.0~2.0 s
Hard:  完整 ee_workspace, T_traj 0.6~1.5 s
```

## 纯轴速度微调

### 为什么原 rough 训练没有启用纯轴采样

这不是针对 H85D435 rough 的消融结论，也没有文档记录“纯轴采样会导致训练变差”。
原因是配置迁移时刻意保持了来源训练任务的命令分布：

1. `3dae6ae` 新增 HeadMount 低层任务时，声明控制、观测、奖励和课程与
   `AS2W-PiperX` 保持一致。对应
   `as2w_piperx_headmount/low_level/commands.py` 明确写了：
   `base_velocity` 不启用分层采样，`rel_zero_cmd_envs` 等保持默认 0。
2. `docs/as2w_piperx_low_level_rl_handoff_zh.md` 的 §9.4 和风险项 9
   进一步说明：Anchor 使用的 `FlatEnvWBCConfigV4` 没有启用 M20 的
   `0.20/0.15/0.15/0.15` 分层采样，因此新配置不要照抄。
3. M20 的纯轴采样是在 `1e3727b` 中加入的，比例为
   `20% zero + 15% vx + 15% vy + 15% yaw + 35% uniform`。
   H85D435 rough 后来直接继承了 AS2W 的无分层采样默认值，所以纯轴样本一直是 0。

结论：此前是“保持旧 checkpoint 的训练分布和迁移一致性”，不是验证后否决。
现有 rough 配置中唯一的零速覆盖仍是 `rel_standing_envs=0.05 -> 0.10`。

### 新增任务

新增两个不改动原 rough 基线的微调任务：

| 任务 | 地形 | 用途 |
|---|---|---|
| `History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Axis-v0` | Main rough/slope | 从 Main `model_9999.pt` 热启动，专训纯轴命令 |
| `History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-Axis-v0` | Hard rough/slope/boxes | 从 Main Axis 结果继续硬化 |

配置位置：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/rough_env_cfg.py
```

命令采样比例：

```text
zero      20%
pure vx   15%
pure vy   15%
pure yaw  15%
uniform   35%
```

速度范围在环境创建前固定为课程终值：

```text
vx [-0.6, 1.0] m/s
vy [-0.45, 0.45] m/s
wz [-0.75, 0.75] rad/s
```

这一点很重要：命令生成器会在初始化时缓存专项采样使用的完整范围。如果保留速度
课程，纯轴样本会从 Stage 1 的 `vy ±0.15 / wz ±0.25` 采样，达不到终值覆盖。
因此 Axis 任务从第一步起就使用 Stage 3 范围，并关闭速度、body pose 和 EE 课程。

### 训练命令

Main Axis 微调：

```powershell
conda run --no-capture-output -n env_isaac_lab python scripts\reinforcement_learning\rsl_rl\train.py `
  --task History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Axis-v0 `
  --num_envs 4096 --max_iterations 3000 --seed 42 --headless `
  --resume --reset_iteration `
  --checkpoint "logs\rsl_rl\history_anchor_as2w_piperx_headmount_h85d435_rough\2026-12-11_20-28-38_local_h85d435_rough_main_resume3_10000\model_9999.pt" `
  --run_name local_h85d435_rough_axis_3000
```

Hard Axis 硬化：

```powershell
conda run --no-capture-output -n env_isaac_lab python scripts\reinforcement_learning\rsl_rl\train.py `
  --task History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-Axis-v0 `
  --num_envs 4096 --max_iterations 2000 --seed 42 --headless `
  --resume --reset_iteration `
  --checkpoint "logs\rsl_rl\history_anchor_as2w_piperx_headmount_h85d435_rough\<axis_run>\model_2999.pt" `
  --run_name local_h85d435_rough_hard_axis_2000
```

也可以使用训练队列：

```powershell
python scripts\tools\run_local_training_queue.py `
  --tasks h85d435_rough_axis,h85d435_rough_hard_axis `
  --num-envs 4096 --seed 42 --milestone 500
```

### 训练前检查

先用 64 env 检查实际采样分布：

```powershell
conda run --no-capture-output -n env_isaac_lab python scripts\reinforcement_learning\rsl_rl\probe_command_sampling.py `
  --task History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Axis-v0 `
  --num_envs 64 --headless
```

通过标准：

- `zero/vx/vy/yaw/uniform` 比例约为 `0.20/0.15/0.15/0.15/0.35`；
- pure `vx` 的 `vy=wz=0`；
- pure `vy` 的 `vx=wz=0`；
- pure `wz` 的 `vx=vy=0`；
- 专项样本速度绝对值不低于 `min_command_lin_xy=0.1`。

## 训练队列

```powershell
python scripts\tools\run_local_training_queue.py `
  --tasks h85d435_rough_rehab,h85d435_rough_main,h85d435_rough_hard `
  --num-envs 4096 --seed 42 --milestone 1000
```

Rehab 从以下楼梯 checkpoint 热启动：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
2026-12-08_23-47-30_local_h85d435_stairs_long_mix_10500/model_3000.pt
```

## 评测

固定 5D 命令示例：

```powershell
python scripts\reinforcement_learning\rsl_rl\eval_fixed_command.py `
  --headless --num_envs 32 --steps 600 --seed 42 --no_push `
  --task History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-play-v0 `
  --checkpoint <run>\model_<iter>.pt `
  --commands "0.3,0,0,0.4466,0;0.6,0,0,0.40,0;0.6,0.2,0.3,0.44,-0.15" `
  --arm-mode slow `
  --out logs\eval\h85d435_rough_<iter>.json
```

评测必须按 `flat / random_rough / hf_pyramid_slope / hf_pyramid_slope_inv / boxes`
分别统计，不能只看全局训练 reward。至少保留：

- 摔倒率与终止构成；
- 速度跟踪误差；
- 机身高度、pitch、roll 跟踪；
- 四轮接触占比、最小 Fz、penetration；
- IK 位置/姿态误差、关节限位和力矩饱和率；
- static / slow / fast 三种 IK 扰动模式。

## 训练结果（2026-12-12）

Main 最终模型：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-11_20-28-38_local_h85d435_rough_main_resume3_10000/model_9999.pt
```

Hard 最终模型：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-12_04-45-00_local_h85d435_rough_hard_resume2_4000/model_3999.pt
```

固定 5D 命令评测使用 `16 envs / 200 steps / seed 42 / --no_push`。
命令为：

```text
(0.3, 0.0, 0.0, 0.4466, 0.0)
(0.6, 0.0, 0.0, 0.40, 0.0)
(0.6, 0.2, 0.3, 0.44, -0.15)
```

Main `model_9999` 在 Rough-play 的 static/slow IK 下均为零摔倒，
`error_vel_xy` 为 `0.062~0.077 m/s`（static）和 `0.066~0.089 m/s`（slow）。

Hard `model_3999` 在 Rough-Hard-play 的 static/slow IK 下均为零摔倒，
`error_vel_xy` 为 `0.098~0.139 m/s`（static）和 `0.096~0.146 m/s`（slow）。

Hard 最终训练日志中的滚动摔倒率：

```text
flat                 0.39%
random_rough         0.39%
hf_pyramid_slope     2.84%
hf_pyramid_slope_inv 1.17%
boxes                3.52%
```

最终建议：

- 默认部署模型使用 Main `model_9999.pt`，整体速度和姿态跟踪更好。
- Hard `model_3999.pt` 作为高难地形候选，Hard 场景零摔倒且 EE 位置误差更低。

两个模型均已导出：

```text
<run>/exported_deploy/policy.pt
<run>/exported_deploy/policy.onnx
<run>/exported_deploy/policy_layout.json
```

## 纯轴训练结果（2026-12-14）

训练完成：

```text
Rough Axis:
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-13_21-46-26_local_h85d435_rough_axis_3000/model_2999.pt

Rough Hard Axis:
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-14_04-37-02_local_h85d435_rough_hard_axis_2000/model_1999.pt
```

评测口径：16 env、300 steps/档、warmup 100、seed 42、`--no_push`、
`--arm-mode static`、`--stair_metrics`。表中每格为
`error_vel_xy / error_vel_yaw`。

Main 对比：

| 命令 | Main `model_9999` | Axis `model_2999` | 结果 |
|---|---|---|---|
| zero | `0.0104 / 0.0108` | `0.0050 / 0.0057` | 零命令漂移明显下降 |
| pure vx `+0.3` | `0.0607 / 0.1549` | `0.0744 / 0.1608` | 略退化 |
| pure vy `+0.3` | `0.1294 / 0.3306` | `0.0973 / 0.4092` | 线速度改善，但 yaw 误差升高，并出现 1 次倾角终止 |
| pure wz `+0.4` | `0.0143 / 0.4016` | `0.0083 / 0.4032` | 横向漂移下降，但 yaw 跟踪没有改善 |
| mixed 5D | `0.0751 / 0.2701` | `0.0894 / 0.3019` | 两项均略退化 |

Hard 对比：

| 命令 | Hard `model_3999` | Hard Axis `model_1999` | 结果 |
|---|---|---|---|
| zero | `0.0491 / 0.0220` | `0.0158 / 0.0161` | 明显改善 |
| pure vx `+0.3` | `0.0962 / 0.2215` | `0.1109 / 0.2060` | xy 略退化，yaw 略改善 |
| pure vy `+0.3` | `0.1703 / 0.4243` | `0.1540 / 0.4573` | xy 改善，yaw 退化 |
| pure wz `+0.4` | `0.0572 / 0.4082` | `0.0208 / 0.4034` | 横向漂移明显下降，yaw 基本不变 |
| mixed 5D | `0.1582 / 0.4732` | `0.1623 / 0.4515` | xy 基本持平，yaw 略改善 |

结论：

1. 纯轴采样确实改善了零命令静止、pure vy 的横向速度跟踪，以及 pure wz 下的横向漂移。
2. 纯 `wz` 的角速度跟踪没有实质改善，两个 Axis 模型的 yaw 误差仍约 `0.40 rad/s`。
3. 主要原因是训练中 `track_lin_vel_xy_exp` 权重为 `2.0`，而
   `track_ang_vel_z_exp` 只有 `0.15`。即使纯 yaw 样本占 15%，角速度奖励仍显著弱于线速度奖励。
4. Main Axis 在 pure vy 下出现 1 次倾角终止，不建议替代原 Main 作为通用默认模型。
5. 当前建议：通用混合命令继续使用原 Main `model_9999`；需要零命令和纯横向稳定性的 Hard
   场景可评估 Hard Axis `model_1999`。pure yaw 需要下一轮提高 yaw 奖励权重后再训练。

## Rough 全姿态重训（2026-12-14 启动）

任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Easy-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Hard-v0
```

与旧 rough 链路的关键差异：

- 从平地全姿态 checkpoint 热启动，不使用楼梯、Axis 或 Hard Axis checkpoint；
- 从第一步使用完整 5D 命令范围，阶段间只热启动权重，不恢复旧课程状态；
- Easy 保持 standing 10%，不启用纯轴采样；
- Main/Hard 使用 `zero/vx/vy/yaw/uniform = 10/10/10/10/60%`；
- `track_ang_vel_z_exp` 从 `0.15` 提高到 `0.5`；
- 扰动由滚动终止率自适应：200 episode / 4000 step 窗口、1%-3% 目标带、
  1500 step 冷却、快速下降和缓慢上升，最低 `0.10x`。

训练队列：

```powershell
python scripts\tools\run_local_training_queue.py `
  --tasks h85d435_rough_retrain_easy,h85d435_rough_retrain_main,h85d435_rough_retrain_hard `
  --num-envs 4096 --seed 42 --milestone 100
```

启动状态：

```text
2026-12-14 14:20:13 Asia/Shanghai
queue log: logs/queue/formal_rough_retrain_20261214_142013.out.log
status:    logs/queue/status.json
```

启动后首批 iteration 实测约 `7.67 s/iteration`，预计三阶段共 16000
iterations 在 `2026-12-15 00:25-00:35` 完成。训练完成后按固定
`zero / ±vx / ±vy / ±wz / mixed 5D` 命令评测，并补充 Main/Hard
候选与现有基线的分地形对比。

### Main 异常退出与 Continuation

Easy 于 `2026-12-14 18:38` 完成：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-14_14-20-41_local_h85d435_rough_retrain_easy_2000/model_1999.pt
```

Main 在 `2026-12-15 01:51`、iteration `3006/10000` 时因 Isaac PhysX
后端异常退出：

```text
Exception: Failed to set DOF stiffnesses in backend
```

退出前没有 NaN、显存超限或策略异常，最后有效 checkpoint 为：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-14_18-39-01_local_h85d435_rough_retrain_main_10000/model_3000.pt
```

为遵守课程连续性，没有直接 resume 原 run，而是新增：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-
Rough-Retrain-Main-Continuation-v0
```

该任务显式恢复：

- 完整 5D 命令范围；
- 所有 env 初始 terrain level 6；
- 扰动 scale `1.00x`；
- 从 Main `model_3000.pt` 热启动；
- 训练 7000 iterations，对应原计划剩余部分。

Continuation 于 `2026-12-15 18:48` 启动，4096 env、seed 42，首批实测约
`8.6 s/iteration`，预计 `2026-12-16 11:30` 左右完成。一次性评测触发器设在
`2026-12-16 12:30`，届时优先评测 Easy/Main，达标后录制五类地形 MP4，再从
Main continuation 最终 checkpoint 新建 Hard run。

### Easy 与楼梯模型地形录像（2026-12-15）

录像使用 `play.py` 的固定地形模式：

- 每次只保留一个 sub-terrain，关闭地形课程；
- reset 位置固定在地形中心，`x/y/z/roll/pitch/yaw = 0`；
- 关闭随机 push 和 reset 速度；
- Easy 固定命令 `vx=0.4 m/s, vy=0, wz=0, height=0.40 m, pitch=0`；
- 楼梯模型固定命令 `vx=0.3 m/s, vy=0, wz=0`；
- seed 42、1 env、1280x720、Easy 300 steps、楼梯 350 steps。

Easy checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-14_14-20-41_local_h85d435_rough_retrain_easy_2000/model_1999.pt
```

楼梯 checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
2026-12-08_23-47-30_local_h85d435_stairs_long_mix_10500/model_3000.pt
```

输出：

```text
logs/eval/rough_retrain/videos/easy_flat.mp4
logs/eval/rough_retrain/videos/easy_random_rough.mp4
logs/eval/rough_retrain/videos/easy_up_slope.mp4
logs/eval/rough_retrain/videos/easy_down_slope.mp4
logs/eval/rough_retrain/videos/stairs_up.mp4
logs/eval/rough_retrain/videos/stairs_down.mp4
```

抽帧核验：Easy 四类地形均正确显示；上坡 root height 约 `0.68-0.92 m`，
下坡约 `-0.07-0.05 m`；Easy 和楼梯录像均无终止。楼梯 up/down 片段可见机器人
逐级爬升和下降。

### 远程训练迁移（2026-12-15）

本地训练已迁移到两台 RTX 3090 24GB 远程主机：

```text
10.60.144.11:381  Main continuation
10.60.144.11:635  预留评测与 Hard
```

两台主机使用独立 worktree，避免修改原有脏工作区：

```text
/root/autodl-tmp/loco-manip-h85d435-retrain-v2
```

同步方式：

- 本地相关训练改动提交为 `8d37314 feat(as2w): add fall-gated rough retrain pipeline`；
- 远程 GitHub TLS 不稳定，改用本地 `git diff --binary 2349bf9 HEAD` patch；
- 在远程共同提交 `2349bf9` 上新建 worktree 并应用 patch；
- H85D435 资产目录约 174 MB，单独打包同步到远程 worktree；
- conda 环境为 `/root/miniconda3/envs/env_isaaclab`；
- 运行时设置 `PYTHONPATH=source/rl_training:rsl_rl`。

远程 smoke：

- 两台主机均成功加载本地 `model_1300.pt`；
- terrain level 初始化为 6，扰动 scale 初始化为 1.00x；
- 16 env、2 iteration 无 NaN。

正式 Main continuation：

```text
host: 381
pid: 3709
checkpoint: transfer_main1300/model_1300.pt
iterations: 5700
num_envs: 4096
seed: 42
log: logs/remote/main_cont_381.log
```

实测约 `4.1 s/iteration`，相比本地约 `8.4 s/iteration` 快约一倍；预计
`2026-12-16 04:40` 左右完成。本地重复训练已停止，下一次检查触发器设在
`2026-12-16 05:30`，届时在 635 评测 Easy/Main、录制地形 MP4，并从 Main
最终 checkpoint 启动 Hard。

### 远程 Hard（2026-12-15）

Hard 已在 635 启动，基线为 381 当前保存的 Main continuation
`model_100.pt`。启动前将 Hard 配置修正为：

- initial terrain level `6`；
- disturbance scale `1.00x`；
- 完整 5D 命令采样 `10/10/10/10/60%`；
- yaw reward `0.5`。

正式训练：

```text
host: 635
pid: 4622
task: History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Hard-v0
checkpoint: transfer_main100/model_100.pt
iterations: 4000
num_envs: 4096
seed: 42
log: logs/remote/hard_635.log
```

首批 iteration 实测约 `4.2 s/iteration`，预计 `2026-12-16 03:00` 左右完成。
Main 预计 `04:40` 完成，两台训练完成后统一做 Easy/Main/Hard 固定命令评测和
地形录像。

### 远程训练与评测结果（2026-12-16）

远程训练已完成：

```text
Main final:
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-15_22-12-04_remote_main_cont_from1300_5700/model_5699.pt

Hard final:
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-15_22-23-14_remote_hard_from_main100_4000/model_3999.pt
```

训练日志最终状态：

- Main：所有地形 rolling fall rate 为 `0`，mean reward 约 `56.3`；
- Hard：boxes rolling fall rate `0.78%`，其余地形 `0`，mean reward 约 `47.0`；
- Hard terrain levels：flat `5.90`、random rough `5.88`、up slope `5.72`、
  down slope `6.25`、boxes `6.46`。

固定 mixed 5D 对比：

| 地形 | New Main | Old Main | New Hard | Old Hard |
|---|---:|---:|---:|---:|
| Flat | `0.0444 / 0.0895` | `0.0457 / 0.1721` | `0.0521 / 0.1020` | `0.0558 / 0.2946` |
| Random rough | `0.0848 / 0.1250` | `0.0674 / 0.2381` | `0.0841 / 0.1445` | `0.0794 / 0.3159` |
| Up slope | `0.0716 / 0.0984` | `0.0645 / 0.2048` | `0.1003 / 0.1058` | `0.0799 / 0.3512` |
| Down slope | `0.0589 / 0.1214` | `0.0689 / 0.2944` | `0.0843 / 0.1371` | `0.0868 / 0.3258` |
| Boxes | `0.2461 / 0.1915` | `0.1465 / 0.3398` | `0.2742 / 0.2044` | `0.1920 / 0.4538` |

结论：

- 新 Main/Hard 的 yaw 跟踪改善明显；
- 新 Main 的 body height/pitch 误差小于旧 Main；
- 但 new Main 在 rough/boxes、new Hard 在 up slope/boxes 上的 mixed xy 误差更高；
- 因此暂不替换默认部署模型，新模型作为 yaw/body-pose 和高难地形稳定性候选。

### Hybrid Stairs 统一多地形训练（2026-12-16）

任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-v0
```

起点：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-16_remote_hard_final/model_3999.pt
```

地形组成：

```text
flat 10%
random rough 20%
up slope 10%
down slope 10%
boxes 10%
up stairs 20%   riser 0.03-0.08 m
down stairs 20% riser 0.03-0.07 m
```

地形感知命令：

- `pyramid_stairs` / `pyramid_stairs_inv`：纯 `vx 0.2-0.6 m/s`，
  `vy=wz=0`；
- 楼梯上的 body height/pitch/roll 固定为默认值；
- 其他地形保持 `zero/vx/vy/yaw/uniform = 10/10/10/10/60%` 的 5D 采样。

采样探针结果：

```text
pyramid_stairs:     vx=1.000, zero/vy/yaw/uniform=0
pyramid_stairs_inv: vx=1.000, zero/vy/yaw/uniform=0
其他地形:          5D 特殊采样约 10/10/10/10/60
```

远程训练：

```text
host: 635
pid: 33911
num_envs: 4096
iterations: 4000
seed: 42
initial terrain level: 6
initial disturbance: 1.00x
log: logs/remote/hybrid_stairs_635.log
```

首批实测约 `3.8 s/iteration`，预计 `2026-12-16 17:25` 左右完成。

第一轮 Hybrid 完成后发现：

- 平地、rough、上下坡、boxes 的 5D 跟踪正常；
- 下楼梯可前进约 `3.1 m`；
- 上楼梯只前进约 `0.35 m`，未真正爬上台阶。

修正措施：

- 楼梯上的 EE 目标也固定为当前位姿，避免机械臂随机运动干扰爬楼；
- 楼梯 `vx` 范围从 `0.2-0.6` 收窄到 `0.2-0.4 m/s`；
- 从第一轮 Hybrid `model_3999.pt` 继续补训 2000 iterations。

修正训练：

```text
host: 635
pid: 44378
log: logs/remote/hybrid_stairs_fix_635.log
```

修正训练与评测结论（2026-12-16）：

- 最终 checkpoint：`remote_hybrid_stairs_fix_2000/model_1999.pt`；
- 非楼梯五类地形 5D 命令均无终止；
- 下楼梯可前进 `3.161 m`、root z 下降 `0.503 m`；
- 上楼梯仅前进 `0.133 m`、root z 上升 `0.010 m`，未恢复爬楼能力；
- 因此该 Hybrid Fix 不作为统一多地形+楼梯候选，不继续盲训。

详细评测与诊断：

```text
docs/review/h85d435_hybrid_stairs_eval_zh.md
```

### Hybrid Reset-Fix 训练（2026-12-16 晚）

修正项：

- 所有混合地形 reset 到 tile 中心，x/y=0、roll/pitch ±0.05；
- 初始地形从 0-4 档随机开始，不再固定 level 6；
- 移除 boxes；保留 40% 楼梯和 60% 多地形；
- 从 Old Hard `model_3999.pt` 重新启动，不使用专用楼梯 checkpoint。

训练：

```text
host: 635
pid: 53089
iterations: 6000
run_name: remote_hybrid_stairs_resetfix_noboxes_6000
log: logs/remote/hybrid_stairs_resetfix_noboxes_635.log
```

Reset-Fix 最终结果（2026-12-17）：

- 最终模型：`2026-12-16_21-38-41_remote_hybrid_stairs_resetfix_noboxes_6000/model_5999.pt`；
- 非楼梯四类地形 5D 跟踪无终止，yaw 跟踪优于 Old Hard；
- 标准 up-mid 仅前进 `0.076 m`、z `-0.016 m`；
- Hybrid 自身较缓楼梯几何上，上楼梯前进 `1.312 m`、z `+0.142 m`，无终止；
- 相比失败版 `0.133 m / +0.010 m` 有实质进步，但仍未达到统一候选门槛
  `>2.5 m / >0.4 m`；
- 不作为统一多地形+楼梯候选，下一步优先去掉/屏蔽楼梯上的 body tracking 奖励约束。

完整结果与诊断：

```text
docs/review/h85d435_hybrid_stairs_eval_zh.md
```
