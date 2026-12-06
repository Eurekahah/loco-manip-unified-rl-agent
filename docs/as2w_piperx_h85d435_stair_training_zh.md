# AS2W-PiperX H85D435 盲爬楼梯训练记录

日期：2026-12-07

分支：`codex/blind-wheeled-stair-research`

机器人：`AS2W_PiperX_HeadMount_H85D435`

## 0. 可复现 Recipe（2026-12-07 reset 修正后已验证）

本次已按此 recipe 完成从零训练和固定地形验收。关键修正是楼梯 reset 必须从中心平台出生：

```text
x = (0.0, 0.0)
y = (0.0, 0.0)
```

原因是倒金字塔中心平台只有 `1.5 x 1.5 m`，继承的 `+-1.0 m` reset 会把机器人放到
平台边缘甚至平台外。修正后零动作静置时四轮轮心都在平台上方约 `0.077 m`，
接触力正常。

### 已验证产物与结论

本次从 reset 修正后重新训练，不使用旧楼梯 checkpoint 作为最终交付。队列正常完成，
Easy 和 Main 均 `ok`：

```text
Easy run:
  logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
    2026-12-06_22-53-35_local_h85d435_stairs_easy_800/model_799.pt
Main run:
  logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
    2026-12-07_00-37-08_local_h85d435_stairs_main_1200/model_1199.pt
最终选择:
  .../2026-12-07_00-37-08_local_h85d435_stairs_main_1200/model_1199.pt
部署导出:
  .../exported_deploy/policy.pt
  .../exported_deploy/policy.onnx
  .../exported_deploy/policy_layout.json
```

实际时间：

```text
queue start       = 2026-12-06 22:53:03
Easy 800 done     = 2026-12-07 00:36:36，01:43:32，平均 7.55 s/iter
Main 1200 done    = 2026-12-07 03:28:34，02:51:58，平均 8.45 s/iter
queue total       = 04:35:31
前 20 iter 平均    = 7.752 s/iter
首次预计完成       = 03:13 左右
实际完成偏差       = 约晚 15 分钟
```

Easy 最终训练指标：

```text
mean reward = 28.65
mean episode length = 998.99
mean terrain level = 5.97
rolling_fall_rate = 0.46%
level_flat = 6.01
level_pyramid_stairs (down) = 6.19
level_pyramid_stairs_inv (up) = 5.89
bad_orientation_2 = 0.13%
foot_penetration = 0
```

Main 最终训练指标：

```text
mean reward = 27.11
mean episode length = 994.54
mean terrain level = 6.03
rolling_fall_rate = 1.79%
level_flat = 6.13
level_pyramid_stairs (down) = 6.16
level_pyramid_stairs_inv (up) = 5.91
bad_orientation_2 = 1.99%
foot_penetration = 0
```

固定地形评测使用 `eval_fixed_command.py --stair_metrics`、`vx=0.3 m/s`、
32 envs、600 steps、seed 42、`--no_push`。原始 JSON 与日志位于：

```text
logs/eval/h85d435_resetfix_20261207/
```

摔倒列同时给出 `摔倒 env/32` 和 `摔倒终止 episode/全部终止 episode`。前者表示
600 步内有多少环境摔倒，后者表示已经结束的 episode 中有多少由摔倒造成。

| 地形 | checkpoint | 摔倒 env/32 | 摔倒终止 episode | 位移 | root z 增益 | 前轮接触 | 后轮接触 | 最小 Fz | 穿地 env | `error_vel_xy` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| up-mid | model_799 | 0/32 (0.0%) | 0/0 (-) | 2.078 | +0.327 | 0.498 | 0.644 | -76.1 N | 0.000 | 0.1271 |
| up-mid | model_900 | 0/32 (0.0%) | 0/0 (-) | 2.985 | +0.499 | 0.529 | 0.711 | -28.3 N | 0.000 | 0.1122 |
| up-mid | model_1000 | 0/32 (0.0%) | 0/0 (-) | 3.355 | +0.548 | 0.554 | 0.703 | -22.4 N | 0.000 | 0.1106 |
| up-mid | model_1100 | 0/32 (0.0%) | 0/0 (-) | 3.306 | +0.551 | 0.548 | 0.702 | -35.8 N | 0.000 | 0.1200 |
| up-mid | model_1199 | 0/32 (0.0%) | 0/0 (-) | 3.333 | +0.543 | 0.541 | 0.718 | -11.4 N | 0.000 | 0.1099 |
| up-hard | model_799 | 17/32 (53.1%) | 17/17 (100%) | 1.055 | +0.190 | 0.427 | 0.573 | -159.6 N | 0.000 | 0.2384 |
| up-hard | model_900 | 1/32 (3.1%) | 1/1 (100%) | 2.242 | +0.583 | 0.478 | 0.644 | -77.5 N | 0.000 | 0.1721 |
| up-hard | model_1000 | 0/32 (0.0%) | 0/0 (-) | 2.657 | +0.698 | 0.520 | 0.690 | -48.4 N | 0.000 | 0.1672 |
| up-hard | model_1100 | 2/32 (6.2%) | 2/2 (100%) | 2.815 | +0.712 | 0.515 | 0.660 | -84.3 N | 0.000 | 0.1695 |
| up-hard | model_1199 | 0/32 (0.0%) | 0/0 (-) | 2.866 | +0.724 | 0.502 | 0.673 | -89.2 N | 0.000 | 0.1642 |
| down-mid | model_799 | 0/32 (0.0%) | 0/0 (-) | 3.317 | -0.521 | 0.761 | 0.720 | ~0 N | 0.000 | 0.1067 |
| down-mid | model_900 | 0/32 (0.0%) | 0/0 (-) | 3.732 | -0.523 | 0.678 | 0.702 | ~0 N | 0.000 | 0.0926 |
| down-mid | model_1000 | 0/32 (0.0%) | 0/0 (-) | 3.880 | -0.531 | 0.666 | 0.688 | ~0 N | 0.000 | 0.0947 |
| down-mid | model_1100 | 0/32 (0.0%) | 0/0 (-) | 3.685 | -0.531 | 0.693 | 0.703 | ~0 N | 0.000 | 0.0865 |
| down-mid | model_1199 | 0/32 (0.0%) | 0/0 (-) | 3.523 | -0.531 | 0.697 | 0.713 | ~0 N | 0.000 | 0.0872 |
| down-hard | model_799 | 20/32 (62.5%) | 20/20 (100%) | 2.149 | -0.440 | 0.771 | 0.607 | ~0 N | 0.000 | 0.1745 |
| down-hard | model_900 | 9/32 (28.1%) | 9/9 (100%) | 3.225 | -0.693 | 0.695 | 0.634 | -13.3 N | 0.000 | 0.1317 |
| down-hard | model_1000 | 14/32 (43.8%) | 14/14 (100%) | 3.161 | -0.643 | 0.669 | 0.610 | -1.9 N | 0.000 | 0.1341 |
| down-hard | model_1100 | 9/32 (28.1%) | 9/9 (100%) | 3.000 | -0.670 | 0.717 | 0.622 | -7.1 N | 0.000 | 0.1395 |
| down-hard | model_1199 | 11/32 (34.4%) | 11/11 (100%) | 2.735 | -0.617 | 0.714 | 0.638 | ~0 N | 0.000 | 0.1418 |

选择 `model_1199` 的原因：

- up-hard 净升高 `0.724 m`，位移 `2.866 m`，600 步内 `0/32` 摔倒；
- `model_1100` 高度接近但已有 `2/32` 摔倒，`model_1000` 高度和位移略低；
- down-mid 仍为 `0/32` 摔倒，四轮接触正常；
- down-hard 为 `11/32` 环境摔倒，优于 `model_1000` 的 `14/32` 和
  `model_799` 的 `20/32`，与 `model_900/1100` 的 `9/32` 接近；
- up-hard 是最终目标的主验收项，因此没有默认选择最后模型，而是按固定地形结果选择。

平地回归使用正确的 H85D435 平地任务
`History-Adaptation-AS2W-PiperX-HeadMount-H85D435-play-v0`：

```text
vx=0.3 m/s, 32 envs, 600 steps, seed 42, --no_push
终止 / 摔倒         = 0 / 0
位移               = 1.707 m
root z 增益        = -0.013 m
前轮 / 后轮接触     = 0.753 / 0.831
穿地 env 比例       = 0
error_vel_xy       = 0.2023
```

单环境 `probe_h85_stair_spawn.py` 验证：

```text
zero actions, up-mid, 100 steps:
  root_xy_rel_origin = (0.000, 0.001) m
  FL/FR/RL/RR 轮心    = 0.0773 / 0.0772 / 0.0775 / 0.0778 m
  四轮接触力          = 83.49 / 84.90 / 67.55 / 64.67 N

model_1199 policy, up-hard, 600 steps:
  root_rel_origin    = 0.4500 -> 0.9164 m
  net root z gain    = +0.466 m
  final wheel contact = FL 0 N / FR 109.37 N / RL 170.62 N / RR 21.83 N
  无 foot_penetration 终止
```

最终结论：修正 reset 后，`model_1199` 能真正盲爬 0.04-0.12 m 楼梯；
up-hard 32 环境 600 步无摔倒，且不是靠前轮单独支撑。下楼中档可用，最高档仍不稳。

导出校验：

```text
policy_obs = 83
history = 10 x 70
action = 16
TorchScript vs eager max error = 0
TorchScript vs rsl_rl act_inference max error = 0
ONNX vs TorchScript max abs error = 1.431e-06
ONNX max relative error = 4.116e-07
dynamic batch 1 and 5 checked
```

### 训练阶段

1. Easy warm-up：`800` iteration

```text
task = History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-Easy-v0
terrain = 40% flat + 50% up + 10% down
up step height = 0.03-0.08 m
down step height = 0.03-0.06 m
init_noise_std = 0.3
max_noise_std = 0.5
learning_rate = 3e-4
```

2. Main：从 Easy `model_799.pt` 续训 `1200` iteration

```text
task = History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-v0
terrain = 30% flat + 50% up + 20% down
up step height = 0.04-0.12 m
down step height = 0.04-0.10 m
init_noise_std = 0.5
max_noise_std = 0.8
learning_rate = 5e-4
```

3. 可选 Up-focus：如果 Main 后上楼子地形等级明显低于平地/下楼，再从最佳
   Main checkpoint 续训 `800` iteration

```text
task = History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-UpFocus-v0
terrain = 20% flat + 80% up + 0% down
up step height = 0.04-0.10 m
init_noise_std = 0.3
max_noise_std = 0.5
learning_rate = 3e-4
```

### 本机命令

```powershell
C:\Users\autolab\miniconda3\envs\env_isaac_lab\python.exe `
  scripts\tools\run_local_training_queue.py `
  --tasks h85d435_stairs_easy,h85d435_stairs `
  --num-envs 4096 --seed 42 --milestone 500
```

Up-focus 任务已注册，但本轮没有启动。Main 最终 up level 已达 `5.91`，固定
up-hard 评测为 `0/32` 摔倒、净升高 `0.724 m`，因此没有必要再用 Up-focus
覆盖已完成的 Main 结果。

### 评测

固定命令 `vx=0.3 m/s`，分别测试：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-up-mid-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-up-hard-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-down-mid-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-down-hard-v0
```

重点看：

- 四个轮心是否始终在局部地面以上；
- 四个轮子接触力是否正常；
- 上楼净高度增益；
- 固定地形摔倒率；
- 是否只靠前轮支撑或后腿拖地。

### 训练耗时（实际）

本机 `4096 envs` 的 reset 修正后实测：

```text
Easy 800  = 01:43:32，平均 7.55 s/iter
Main 1200 = 02:51:58，平均 8.45 s/iter
合计      = 04:35:31
```

启动后按前 20 iteration 实际平均 `7.752 s/iter` 预计约 `03:13` 完成；
实际在 `03:28:34` 完成，比首次估算晚约 15 分钟，仍在 4h20m-4h40m 的
预期区间内。

> 第 7-9 节保留的是 reset 修正前/中间实验，只用于问题分析，不能作为
> 最终上楼验收。最终结果以本节和第 0 节为准。

## 1. 为什么重做

上一轮楼梯任务实际加载的是旧 `AS2W_PIPERX_CFG`，不是完整
H85D435 平台。旧楼梯任务还存在三个结构性问题：

1. 微调升级距离 `1.5 m` 等于 `3.0 m` 平台半宽，机器人可能尚未接触
   第一级台阶就被判定升级；
2. 课程只看前进距离，不看摔倒率；
3. 上楼最高 `0.40 m`、微调最高 `0.20 m`，远高于同平台和同类盲爬
   开源实现的可学习范围。

## 2. 新任务

注册任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-Easy-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-v0
```

实现位置：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/stair_env_cfg.py
```

策略、历史编码器、critic 和特权观测布局保持：

```text
policy 83 / critic 86 / history 10 x 70 / privileged 54 / action 16
```

## 3. 地形与课程

地形块 `8 x 8 m`，平台 `1.5 x 1.5 m`，踏面 `0.35 m`，固定 7 级。
台阶数量不随难度变化，只改变高度。这样课程判定不会被总爬升距离和
台阶数量同时改变。

| 阶段 | 平地 | 上楼 | 下楼 | 上楼高度 | 下楼高度 |
|---|---:|---:|---:|---:|---:|
| Easy | 40% | 50% | 10% | 0.03-0.08 m | 0.03-0.06 m |
| Main | 30% | 50% | 20% | 0.04-0.12 m | 0.04-0.10 m |

课程函数：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx/low_level/stair_curriculum.py
```

规则：

- 最近 256 个 episode 的摔倒率 `< 2%` 才允许升级；
- 摔倒 env 强制降级；
- 前进距离低于命令距离的 25% 时降级；
- 为避免高速命令造成不公平降级，降级距离上限为 Easy `0.8 m`、
  Main `1.0 m`；
- 首次 reset 不改变地形等级。

## 4. 奖励

最终启用 13 项，比上一版 23 项明显减少。没有机械臂跟踪奖励，机械臂
保持固定 IK 目标。

| 项 | 权重 | 计算/作用 |
|---|---:|---|
| `is_terminated` | -5.0 | 非超时终止 |
| `track_lin_vel_xy_exp` | 2.0 | `exp(-||v_xy-cmd_xy||^2/std^2)`，`std=0.35` |
| `track_ang_vel_z_exp` | 0.15 | `exp(-(wz-cmd)^2/std^2)`，`std=0.3` |
| `action_rate_l2` | -0.01 | 动作变化平方 |
| `joint_torques_l2` | -2e-4 | 腿部力矩平方 |
| `joint_acc_l2` | -2.5e-7 | 腿关节加速度平方 |
| `joint_pos_limits` | -2.0 | 关节接近软限位 |
| `undesired_contacts` | -2.0 | 非轮、非 base 刚体接触 |
| `feet_air_time` | 1.0 | 首次着地奖励摆动时间，阈值 `0.15 s`，上限 `0.10 s` |
| `feet_stumble` | -0.05 | 轮撞台阶立面 |
| `feet_clearance` | 1.0 | 相对最低承重轮抬升，`0.02-0.10 m` |
| `velocity_stall` | -2.0 | 低于命令速度一半时的线性缺口 |
| `wheel_spin_excess` | -1.0 | 轮速无法由轮心平动解释时的空转 |

`vx` 范围为 `0-1 m/s`。命令生成器的 `min_command_lin_xy=0.1` 会把
`0-0.1 m/s` 采样置零，因此约 10% 环境获得零速度命令，不需要额外设置。

## 5. 开源对比

| 实现 | 地形 | 台阶高度 | 课程 | 关键点 |
|---|---|---:|---|---|
| Isaac Lab / legged_gym | 固定台阶数金字塔 | 默认最高 0.23 m | 距离升降 | 摔倒在 `feet_air_time` 中直接罚短摆 |
| Go2 blind stairs | 纯金字塔 | 0.05-0.12 m | 距离课程 | 抬轮阈值 0.25 s、强力矩正则、非有限状态保护 |
| Polydog | 混合粗地形 | 0.015-0.08 m | 距离 + 摔倒降级 | 地形相对姿态、速度停滞惩罚、离地净空 |
| AS2W 同平台开源 | 低台阶混合 | 0.015-0.06 m | 位移升降 | 低噪声从零 warm-up、摆动事件/覆盖、轮滑和软限位 |

本项目采纳：

- 固定台阶数；
- 0.12 m 主课上限；
- 摔倒门槛和摔倒降级；
- 低噪声从零 warm-up；
- 抬轮事件、离地净空和速度停滞惩罚；
- 保留一个轮空转约束，不叠加多个重叠反向速度项。

未采纳：

- 让台阶数随难度增加，当前会混淆课程变量；
- 完整 Polydog 二十余项奖励，第一轮先验证主任务信号；
- 需要额外 height scanner 的复杂地形相对姿态奖励，后续可在保留盲策略
  观测不变的前提下作为奖励/特权信息加入。

## 6. 训练队列

```powershell
C:\Users\autolab\miniconda3\envs\env_isaac_lab\python.exe `
  scripts\tools\run_local_training_queue.py `
  --tasks h85d435_stairs_easy,h85d435_stairs `
  --num-envs 4096 --seed 42 --milestone 500
```

Easy warm-up：

```text
init_noise_std = 0.3
max_noise_std = 0.5
learning_rate = 3e-4
iterations = 800
```

Main：

```text
init_noise_std = 0.5
max_noise_std = 0.8
learning_rate = 5e-4
iterations = 1200
```

实验目录：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs
```

## 7. 历史实验（reset 修正前/中间结果，勿作为最终 recipe）

以下结果用于解释早期训练为什么没有稳定学会上楼；最终交付只看第 0 节。

高噪声 `init_noise_std=1.0`、`lr=1e-3` 的首次从零运行在 30 iteration
内摔倒率接近 100%，终止几乎全部是 `bad_orientation_2`。改为低噪声
warm-up 后：

```text
iteration 39
mean episode length = 923.26
rolling_fall_rate = 0.98%
terrain mean level = 0.0756
```

说明策略先获得站立/行走能力，课程才开始缓慢升级。

### Easy 800 iteration 结果

Easy run 完成：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
  2026-12-05_21-04-06_local_h85d435_stairs_easy_800/model_799.pt
```

最终训练指标：

```text
mean reward = 22.16
mean episode length = 971.09
terrain mean level = 4.71
rolling_fall_rate = 3.61%
level_flat = 5.75
level_pyramid_stairs = 5.65
level_pyramid_stairs_inv = 3.68
```

固定命令评测使用 `difficulty_range=(0.4, 0.5)`，即 Easy 后段台阶高度：

| 命令 | 回合长度 | 位移 | 摔倒率 |
|---|---:|---:|---:|
| `vx=0.3 m/s` | 831.6 | 1.293 m | 8.57% |
| `vx=0.5 m/s` | 854.1 | 1.869 m | 5.88% |

机器人已经能从中心平台继续前进并越过约 2-3 级台阶，但固定地形摔倒率仍未
达到 `<2%`。最大难度 `0.12 m` 评测摔倒率为 53-62%，说明 Easy checkpoint
不能直接作为最终交付。

### Main 续训

从 `model_799.pt` 续训 1200 iteration：

```text
task = History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-v0
init_noise_std = 0.5
max_noise_std = 0.8
learning_rate = 5e-4
```

2026-12-06 01:50 启动，4096 envs。前 14 iteration 中 episode length
从 13 步恢复到 320 步，滚动摔倒率约 1.3-2.9%，地形等级开始上升。

另修复了训练队列在 Windows 上并发读取 `status.json` 时
`Path.replace` 报 `PermissionError` 的问题，状态写入失败不再终止整个训练
父进程。

### Main 1200 iteration 结果

Main run 完成：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
  2026-12-06_01-51-22_local_h85d435_stairs_main_1200/model_1199.pt
```

最终训练指标：

```text
mean reward = 27.58
mean episode length = 971.91
terrain mean level = 2.44
rolling_fall_rate = 1.95%
level_flat = 4.49
level_pyramid_stairs (down) = 4.35
level_pyramid_stairs_inv (up) = 0.45
```

关键发现：平地和下楼课程能升到约 4.4，上楼只有 0.45。混合任务里
上楼难度显著落后，不能被总体 mean level 掩盖。

### 单方向固定地形评测

使用 `vx=0.3 m/s`、32 envs、600 steps，`model_900`：

| 地形 | 终止 episode | 平均位移 | 摔倒率 | 结果 |
|---|---:|---:|---:|---|
| Up-mid，difficulty 0.4-0.5 | 0 | 1.66 m | 0% | 稳定越过约 3 级 |
| Up-hard，0.12 m | 15 | 0.61 m | 100% | 未学会最高台阶 |
| Down-mid，difficulty 0.4-0.5 | 1 | 2.87 m | 3.1% | 基本可用 |
| Down-hard，0.10 m | 30 | 2.28 m | 100% | 高速下楼不稳 |

单环境 600-step 回放中：

```text
model_900 up-mid root z gain = 0.236 m
model_900 up-hard root z gain = 0.094 m
```

因此 `model_900` 是目前最好的上楼 checkpoint，但能力边界约为
`0.07-0.08 m` 台阶，尚未达到 `0.12 m`。

### Up-focus 续训

从 `model_900.pt` 启动 800 iteration 上楼专项续训：

```text
task = History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-UpFocus-v0
terrain = 20% flat + 80% up + 0% down
up step height = 0.04-0.10 m
noise = 0.3 / max 0.5
learning_rate = 3e-4
```

2026-12-06 05:05 启动，4096 envs。前 15 iteration episode length
从 41 步恢复到 329 步，滚动摔倒率从约 25% 降到约 3.8%。

Up-focus 完成 800 iteration：

```text
mean reward = 24.56
mean episode length = 920.36
mean terrain level = 0.52
rolling_fall_rate = 4.15%
level_flat = 1.88
level_pyramid_stairs_inv = 0.19
```

在 up-mid、16 envs、600 steps 下：

| checkpoint | 终止 episode | 平均位移 |
|---|---:|---:|
| model_400 | 2 | 1.36 m |
| model_600 | 0 | 1.42 m |
| model_799 | 3 | 1.39 m |

`model_600` 单环境高度上升约 0.226 m，最高台阶高度上升约 0.080 m。
与主训练 `model_900` 的 0.236 m / 0.094 m 相比没有提升，且平均位移更低。
因此最终仍选择 Main `model_900.pt`，Up-focus 没有产出更优 checkpoint。

### 历史 checkpoint（reset 修正前，不是最终交付）

以下 checkpoint 早于最终 reset 修正训练，只保留作对照；最终交付是第 0 节的
`2026-12-07_00-37-08_local_h85d435_stairs_main_1200/model_1199.pt`。

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
  2026-12-06_01-51-22_local_h85d435_stairs_main_1200/model_900.pt
```

部署态导出：

```text
.../model_900 run/exported_deploy/policy.pt
.../exported_deploy/policy.onnx
.../exported_deploy/policy_layout.json
```

导出校验：

```text
policy_obs = 83
history = 10 x 70
action = 16
TorchScript vs eager max error = 0
ONNX vs TorchScript max error = 9.537e-07
dynamic batch 1 and 5 checked
```

### 结论

从零训练配置已经能学会盲爬中等高度楼梯：

- `0.07-0.08 m` 台阶可以稳定通过；
- `0.10-0.12 m` 最高台阶尚未学会，固定地形摔倒率仍为 100%；
- 下楼梯中档基本可用，但最高档不稳；
- 混合任务的总 mean level 会掩盖上楼落后，必须按子地形分别看；
- 继续增加同等混合训练时间没有自动解决上楼，需要更细的奖励或课程设计。

## 9. 楼梯 reset 出生位置错误（2026-12-06 修正）

可视化中后轮穿入平台，不是轮子碰撞体失效，也不是奖励直接造成的。根因是
楼梯任务继承了 HeadMount 的平面 reset 范围：

```text
x = (-1.0, 1.0) m
y = (-1.0, 1.0) m
```

但倒金字塔中心平台只有 `1.5 x 1.5 m`，半宽 `0.75 m`。机器人可以被 reset
到平台边缘甚至平台外。第一次探针的 reset 位置为：

```text
root_xy_rel_origin = (-0.730, +0.665) m
RR_foot_xy_rel_origin = (-1.029, +0.702) m
```

此时机器人已经跨在平台边缘和台阶上，后轮不在中心平台内，后续动作会造成
后轮下沉和穿透。

修复为楼梯任务固定从平台中心出生：

```text
x = (0.0, 0.0)
y = (0.0, 0.0)
```

验证结果：

- 零动作静置 100 步：四个轮心均在平台上方约 `0.077 m`，四轮接触力正常；
- 同一个 `model_900` 从中心出生后：后轮不再穿地，机器人能向前并开始爬楼；
- 原来的 H85D435 attitude 平地 checkpoint 也确认四个轮子正常着地。

因此：

- H85D435 轮子碰撞体和平地训练结果有效；
- 楼梯 Easy/Main/Up-focus 使用了错误的 reset 范围，结果需要重新评测或重训；
- 奖励和地形难度不是穿地的直接原因，reset 位置才是主因；
- `foot_penetration` 终止项保留为训练保护，但不是资产修复。

## 8. 已知限制

- 当前仍是盲策略，不观测前方台阶；
- 没有地形相对姿态 height scanner，正常爬楼俯仰由策略自行学习；
- up-mid 和 up-hard 已能稳定通过，但 down-hard 仍有 `11/32` 环境摔倒，
  所有结束的 down-hard episode 都是摔倒终止；
- `model_1199` 的 down-mid 位移为 `3.523 m`，低于 `model_1000` 的
  `3.880 m`，这是为了上楼能力做出的 checkpoint 取舍；
- up-hard 的最小轮接触 Fz 为 `-89.2 N`，高于 `-1000 N` 的
  `foot_penetration` 终止阈值；32 环境评测和单环境探针均未出现穿地终止；
- 平地只按 `vx=0.3 m/s` 做了回归，未做完整平地命令扫频；
- H85D435 USD 在加载时会报告 `arm_link6` 视觉引用警告，但物理场景和
  策略可正常运行；
- 仿真结果不能替代实机楼梯验收。

## 10. 后续优化交接 Prompt

本轮的从零训练和上楼验收已经完成。下面这段用于下一 session 继续优化下楼，
不要重新从头训练或覆盖 `model_1199`：

```text
请继续 D:\nvidia-isaac-sim\loco-manip-unified-rl-agent 的 AS2W-PiperX
H85D435 盲楼梯任务。当前最佳模型是
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
2026-12-07_00-37-08_local_h85d435_stairs_main_1200/model_1199.pt。

保持楼梯 reset 固定为 x=(0.0,0.0), y=(0.0,0.0)，不要修改 H85D435
碰撞体资产。当前 up-mid/up-hard 已经通过，主要缺口是 down-hard：
model_1199 在 32 环境 600 步固定评测中有 11/32 环境摔倒。

下一轮应优先从 model_1199 做下楼专项续训或调整课程/奖励，并继续使用
eval_fixed_command.py --stair_metrics、32 envs、600 steps、seed 42、
vx=0.3、--no_push 对比 up-mid、up-hard、down-mid、down-hard 和平地
H85D435-play-v0。不得只看训练奖励；必须保留 root z、四轮接触、最小 Fz
和 penetration_env_fraction。按固定评测选最佳 checkpoint，再导出
policy.pt、policy.onnx、policy_layout.json，并更新本文档。
```
