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
