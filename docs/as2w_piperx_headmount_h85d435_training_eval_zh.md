# AS2W-PiperX H85D435 姿态微调模型评测

被测 checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/
  2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt
```

训练已完成 20k 迭代。评测使用最终课程难度的 play 任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-play-v0
```

## 1. 评测口径

- 平地、64 环境、seed 42、600 控制步（12 s）。
- 机身 roll 命令固定 0；height/pitch/EE 在最终课程范围内随机。
- 名义评测关闭 push 和 reset 外力；另做一轮保留训练 push 的抗扰评测。
- 姿态/EE 数字为逐步平均，不是末帧快照。
- 基线为原 HeadMount `model_19999.pt` 在同一 H85D435 play 任务上的结果。

## 2. 随机全姿态结果

| 指标 | 新 H85D435 模型 | 原 HeadMount 基线 | 变化 |
|---|---:|---:|---:|
| 终止次数 | **0** | 4（全部根高） | 消除 |
| 根高均值 | **0.3867 m** | 0.3538 m | +32.9 mm |
| 平均倾角 | **9.73°** | 13.77° | -29.3% |
| 最大倾角 | **21.46°** | 31.50° | -10.04° |
| height 误差 | **9.93 mm** | 60.17 mm | -83.5% |
| pitch 误差 | **0.0122 rad (0.70°)** | 0.1578 rad (9.04°) | -92.3% |
| roll 误差 | **0.0059 rad (0.34°)** | 0.0868 rad (4.98°) | -93.3% |
| EE 位置误差 | 15.63 mm | 14.01 mm | +1.63 mm |
| EE 姿态误差 | 0.2524 rad (14.46°) | 0.1336 rad (7.66°) | +6.80° |

结论：新模型的主要提升在**存活和机身姿态跟踪**。原 HeadMount 策略在 H85 平台负载下会下沉并触发根高终止；新模型 600 步无终止，height/pitch/roll 误差显著下降。代价是 EE 姿态跟踪变差，EE 位置误差也略增，说明这轮训练把稳定性优先级提高了。

## 3. 固定速度命令

无 push、64 环境、1100 步/档（覆盖一个完整 20 s 回合）：

| 命令 (vx,vy,wz) | 回合数 | 每回合回报 | 回合长度 | error_vel_xy | error_vel_yaw | 摔倒率 |
|---|---:|---:|---:|---:|---:|---:|
| (0,0,0) | 64 | 52.667 | 950 | 0.0144 | 0.0176 | **0** |
| (+1.0,0,0) | 64 | 48.497 | 950 | 0.0697 | 0.0979 | **0** |
| (-1.0,0,0) | 64 | 49.500 | 950 | 0.0680 | 0.0800 | **0** |

短程补充（400 步/档）：

| 命令 | error_vel_xy | error_vel_yaw | 摔倒 |
|---|---:|---:|---:|
| +0.5 m/s | 0.0458 | 0.0792 | 0 |
| +1.0 m/s | 0.0491 | 0.0929 | 0 |
| -1.0 m/s | 0.0551 | 0.0747 | 0 |
| 0.5 rad/s | 0.0533 | 0.0966 | 0 |

## 4. 带 push 抗扰

保留训练时的 push（5–10 s 间隔）和 reset 外力，64 环境、600 步/档：

| 命令 | error_vel_xy | error_vel_yaw | 摔倒 |
|---|---:|---:|---:|
| 0 | 0.0368 | 0.0277 | 0 |
| +1.0 m/s | 0.0817 | 0.1064 | 0 |
| -1.0 m/s | 0.0902 | 0.0902 | 0 |

600 步内没有摔倒，速度误差相对无扰动约增加 0.02–0.03 m/s。该轮没有覆盖完整 20 s 回合，抗扰长期稳定性仍需更长测试。

## 5. 复现

```powershell
$bat = Join-Path $env:TEMP 'run_isaaclab.bat'
$ckpt = (Resolve-Path 'logs\rsl_rl\history_anchor_as2w_piperx_headmount_h85d435\2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k\model_19999.pt').Path

conda run --no-capture-output -n env_isaac_lab cmd /c `
  "`"$bat`" -p scripts\reinforcement_learning\rsl_rl\play.py `
   --task History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-play-v0 `
   --num_envs 64 --headless --max_steps 600 --checkpoint `"$ckpt`""
```

原始数据：

- `logs/eval/h85d435_attitude_20k/fixed_command.json`
- `logs/eval/h85d435_attitude_20k/fixed_command_long.json`
- `logs/eval/h85d435_attitude_20k/fixed_command_push.json`
- `logs/eval/h85d435_attitude_20k/attitude_play_summary.json`

## 6. 限制

- 仿真结果，未包含真实螺栓预紧、支架柔性、振动和线束。
- 名义评测关闭了 push/外力；带 push 评测只跑 600 步。
- EE 姿态误差高于旧策略，若机械臂末端姿态是主任务，需要针对 EE 姿态再调权重或继续微调。
- 本次没有做真实样机测试，也没有验证支架承载和疲劳寿命。

启动接管专项测试见
[`as2w_piperx_headmount_h85d435_startup_test_zh.md`](as2w_piperx_headmount_h85d435_startup_test_zh.md)。
