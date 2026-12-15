# AS2W-PiperX H85D435 训练模型登记

更新日期：2026-12-13

本文统一记录当前分支已经完成的三类低层策略：

- 平地姿态模型
- 盲楼梯模型
- no-stairs rough 多地形模型

所有路径均相对仓库根目录。三类模型共用同一套低层布局：

```text
policy obs     83
critic obs     86
history obs    700
privileged     54
action         16 = 12 腿 + 4 轮；机械臂 IK 动作维度 0
```

## 1. 平地姿态模型

任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-play-v0
```

配置：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/attitude_env_cfg.py
```

训练口径：

| 项目 | 值 |
|---|---|
| 地形 | 平地 |
| `vx` | `[-1, 1] m/s` |
| 机身 height | 初始 `0.4466 m`，25k 步后放开到 `[0.33, 0.45] m` |
| 机身 pitch | 初始 `0`，50k 步后放开到 `[-0.35, 0.35] rad` |
| 机身 roll | 全程 `0` |
| EE 目标 | 原三阶段 EE 课程 |
| `upward` 奖励 | 移除 |
| 训练迭代 | `20000` |

最佳 checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/
  2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt
```

基本性能，64 env、600 步随机全姿态、无 push：

| 指标 | 结果 |
|---|---:|
| 终止次数 | `0` |
| 根高均值 | `0.3867 m` |
| 平均倾角 | `9.73 deg` |
| 最大倾角 | `21.46 deg` |
| height 误差 | `9.93 mm` |
| pitch 误差 | `0.0122 rad` |
| roll 误差 | `0.0059 rad` |
| EE 位置误差 | `15.63 mm` |
| EE 姿态误差 | `0.2524 rad` |

固定速度命令，64 env、1100 步/档、无 push：

| 命令 | `error_vel_xy` | `error_vel_yaw` | 摔倒率 |
|---|---:|---:|---:|
| `(0,0,0)` | `0.0144` | `0.0176` | `0` |
| `(+1,0,0)` | `0.0697` | `0.0979` | `0` |
| `(-1,0,0)` | `0.0680` | `0.0800` | `0` |

详细记录：

```text
docs/as2w_piperx_headmount_h85d435_training_eval_zh.md
```

## 2. 盲楼梯模型

任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-Long-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-up-mid-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-up-hard-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-down-mid-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-down-hard-v0
```

配置：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/stair_env_cfg.py
```

训练口径：

| 项目 | 值 |
|---|---|
| 地形 | `30% flat + 50% up + 20% down` |
| 上楼 riser | `0.04-0.12 m` |
| 下楼 riser | `0.04-0.10 m` |
| 初始地形等级 | random `0-4` |
| 命令 | `vx 0-1.0 m/s`, `vy=0`, `wz=0` |
| 环境数 | `4096` |
| 迭代 | `10500` |
| seed | `42` |
| `init_noise_std` | `0.35` |
| `max_noise_std` | `0.55` |
| learning rate | `2e-4` |
| constraint schedule | `0.05 -> 0.10` |

最佳平衡 checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
  2026-12-08_23-47-30_local_h85d435_stairs_long_mix_10500/model_3000.pt
```

固定地形评测，32 env、600 步、`vx=0.3 m/s`、`--no_push`：

| 地形 | 摔倒 | root z 变化 |
|---|---:|---:|
| up-mid | `0/32` | `+0.506 m` |
| up-hard | `0/32` | `+0.740 m` |
| down-mid | `0/32` | `-0.504 m` |
| down-hard | `1/32` | `-0.720 m` |
| flat | `0/32` | - |

说明：

- `model_7000` 上楼高度更高，但 flat 为 `2/32` 摔倒，因此只作为纯楼梯候选。
- 默认交付使用 `model_3000`，因为它同时满足上楼、下楼和平地回归。

部署态导出：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
  2026-12-08_23-47-30_local_h85d435_stairs_long_mix_10500/
    exported_deploy/policy.pt
    exported_deploy/policy.onnx
    exported_deploy/policy_layout.json
```

详细记录：

```text
docs/as2w_piperx_h85d435_stair_training_zh.md
```

## 3. Rough 多地形模型

任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Easy-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-play-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-play-v0
```

配置：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/rough_env_cfg.py
```

训练地形：

| 阶段 | 地形组成 |
|---|---|
| Easy | flat `15%`, rough `45%` (`0.01-0.035`), up/down slope `20%/20%` (`<=0.25`) |
| Main | flat `10%`, rough `40%` (`0.01-0.05`), up/down slope `25%/25%` (`<=0.40`) |
| Hard | flat `15%`, rough `35%` (`0.02-0.08`), up/down slope `20%/20%` (`<=0.40`), boxes `10%` (`0.03-0.10 m`) |

命令与扰动：

```text
5D command = [vx, vy, wz, height, pitch], roll = 0
最终范围   = vx [-0.6, 1.0], vy +/-0.45, wz +/-0.75,
             height [0.33, 0.45], pitch +/-0.30
机械臂     = ee_pose 命令驱动 IK，无额外 EE 跟踪奖励
```

训练链路：

```text
Rehab 1000 iter -> Main 10000 iter -> Hard 4000 iter
Rehab 从楼梯 model_3000.pt 热启动
```

默认 Rough checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
  2026-12-11_20-28-38_local_h85d435_rough_main_resume3_10000/model_9999.pt
```

Hard 候选 checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
  2026-12-12_04-45-00_local_h85d435_rough_hard_resume2_4000/model_3999.pt
```

固定 5D 命令评测，16 env、200 步/档、seed 42、`--no_push`：

| 模型与地形 | IK 模式 | 平均 `error_vel_xy` | 平均 `error_vel_yaw` | 观察摔倒 |
|---|---|---:|---:|---:|
| Main / Rough-play | static | `0.071 m/s` | `0.224 rad/s` | `0` |
| Main / Rough-play | slow | `0.077 m/s` | `0.266 rad/s` | `0` |
| Hard / Rough-Hard-play | static | `0.122 m/s` | `0.341 rad/s` | `0` |
| Hard / Rough-Hard-play | slow | `0.122 m/s` | `0.354 rad/s` | `0` |

训练日志最终滚动摔倒率：

| 地形 | Main | Hard |
|---|---:|---:|
| flat | `0.00%` | `0.39%` |
| random_rough | `0.00%` | `0.39%` |
| up slope | `3.15%` | `2.84%` |
| down slope | `1.26%` | `1.17%` |
| boxes | - | `3.52%` |
| 整体 | `0.52%` | `0.47%` |

说明：

- Main `model_9999` 的速度跟踪更好，作为默认部署模型。
- Hard `model_3999` 的 EE 位置误差更低，作为高难地形候选。
- 固定评测没有跑完整 episode，因此“观察摔倒 0”不能替代长时摔倒率统计。

部署态导出：

```text
<Main run>/exported_deploy/policy.pt
<Main run>/exported_deploy/policy.onnx
<Main run>/exported_deploy/policy_layout.json

<Hard run>/exported_deploy/policy.pt
<Hard run>/exported_deploy/policy.onnx
<Hard run>/exported_deploy/policy_layout.json
```

详细记录：

```text
docs/as2w_piperx_h85d435_rough_training_zh.md
```

## 3.1 Rough Retrain 候选（2026-12-16）

Main continuation 最终模型：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
  2026-12-15_22-12-04_remote_main_cont_from1300_5700/model_5699.pt
```

Hard 最终模型：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
  2026-12-15_22-23-14_remote_hard_from_main100_4000/model_3999.pt
```

固定 mixed 5D 评测显示：

- yaw 跟踪误差比旧 Main/Hard 降低约 `44%-70%`；
- Main height/pitch 跟踪优于旧 Main；
- 但 rough/boxes 的 mixed xy 跟踪仍弱于旧模型；
- Hard boxes rolling fall rate 为 `0.78%`，满足稳定性目标；
- 当前不作为默认部署模型，保留为 yaw/body-pose 与高难地形候选。

详细评测：

```text
docs/review/h85d435_rough_retrain_eval_2026-12-16_zh.md
```

## 4. 选模原则

不能直接使用最后一个 checkpoint。每个任务都应按固定地形、固定命令、固定 seed 和固定回合长度评测：

1. 先保证硬地形不摔倒。
2. 比较速度、机身姿态和 EE/IK 跟踪误差。
3. 检查四轮接触、最小 Fz 和 penetration。
4. 比较带 push 的恢复能力。
5. 最后再考虑训练 reward 和 checkpoint 迭代号。

## 5. 遥操入口

四类模型共用同一套遥操代码，不需要复制 VR/键盘主脚本。统一入口：

```text
scripts/teleoperation/teleop_as2w_h85d435.py
```

启动器只切换以下三项：

| 模型 | `--model` | 地形 | 命令限幅 |
|---|---|---|---|
| 平地姿态 | `attitude` | 平地 | `vx/vy/wz ±1`，height `0.33-0.45 m`，pitch `±0.35 rad`，roll `0` |
| 盲楼梯 | `stairs` | 最高难度混合平地/上楼/下楼 | `vx 0-1 m/s`，`vy/wz=0`，机身 height/pitch/roll 固定 |
| Rough 默认 | `rough` | rough/slope，难度 `0.4-0.6` | 5D：`vx [-0.6,1.0]`、`vy ±0.45`、`wz ±0.75`、height/pitch 课程末值，roll `0` |
| Rough Hard | `rough-hard` | rough/slope/boxes，最高难度 | 同 Rough 默认 |

任务 ID 与默认部署策略：

| 模型 | 任务 ID | 默认 `exported_deploy/policy.pt` |
|---|---|---|
| `attitude` | `AS2W-PiperX-HeadMount-H85D435-Attitude-Teleop-History-v0` | 平地姿态 run `2026-12-01_14-19-30_...` |
| `stairs` | `AS2W-PiperX-HeadMount-H85D435-Stairs-Teleop-History-v0` | 楼梯 run `2026-12-08_23-47-30_...` |
| `rough` | `AS2W-PiperX-HeadMount-H85D435-Rough-Teleop-History-v0` | Rough Main run `2026-12-11_20-28-38_...` |
| `rough-hard` | `AS2W-PiperX-HeadMount-H85D435-Rough-Hard-Teleop-History-v0` | Rough Hard run `2026-12-12_04-45-00_...` |

原有 `AS2W-PiperX-HeadMount-H85D435-Teleop-History-v0` 保留为平地姿态兼容入口。
四个模型仍共用 `policy_obs 83 + history 10×70 -> action 16` 布局。

查看模型与默认策略是否存在：

```powershell
python scripts\teleoperation\teleop_as2w_h85d435.py --list-models
```

启动 VR 遥操：

```powershell
python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model attitude --interface vr --num_envs 1

python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model stairs --interface vr --num_envs 1

python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model rough --interface vr --num_envs 1

python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model rough-hard --interface vr --num_envs 1
```

键盘遥操只需把 `--interface vr` 改成 `--interface keyboard`。其他
`teleop_m20_piper_*.py` 参数会原样透传，例如：

```powershell
python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model rough --interface vr --num_envs 1 `
  --camera-view free --fisheye-rig four --render-interval 4
```

临时换 checkpoint 时，`--policy` 必须指向含 `policy_layout.json` 的部署态导出：

```powershell
python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model rough --interface vr `
  --policy logs\rsl_rl\...\exported_deploy\policy.pt
```

启动器会校验 `kind=history`、`policy_obs_dim=83`、`history_length=10`、
`history_single_step_dim=70` 和 `action_dim=16`，避免把训练态 `model_*.pt`
或布局不匹配的策略误用于遥操。只查看最终子进程命令可加 `--print-command`。
