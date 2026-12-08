# H85D435 策略接管启动测试

**问题**：机器人刚启动、RL agent 接管后，还没有下发运动命令时，会不会倾倒？

**结论**：在 Isaac Sim 的名义启动条件下，**没有观察到倾倒**。正确填满 history、
history 全零、以及带训练 push 三种情况各 64 环境、300 步（6 s）均无终止。

## 1. 测试条件

- 任务：`History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-play-v0`
- checkpoint：`model_19999.pt`
- 64 环境、seed 42、300 控制步 = 6 s、20 ms/步
- 名义启动：关闭 reset 随机姿态、质量/摩擦/惯量/增益随机化；默认站立
- 零命令语义：
  - `base_velocity = (0, 0, 0)`
  - `body_pose =` 接管瞬间实测 height/pitch/roll
  - `ee_pose =` 接管瞬间实测 EE 位姿
- 三种初始化：
  1. history 用当前帧整窗填满（部署推荐）；
  2. history 全零（最坏初始化错误）；
  3. history 整窗填满，同时保留训练 push / reset 外力。

## 2. 结果

| 场景 | 终止 | 根高均值 | 根高最小 | 倾角均值 | 倾角最大 |
|---|---:|---:|---:|---:|---:|
| history 填满，无 push | **0** | 0.4486 m | 0.4446 m | 0.51° | 0.99° |
| history 全零，无 push | **0** | 0.4493 m | 0.4457 m | 0.49° | 1.18° |
| history 填满，带 push | **0** | 0.4487 m | 0.4443 m | 0.55° | 4.78° |

根高轨迹在启动前 10 步有一次约 2.5 cm 的短暂下沉/回弹，随后稳定在
`0.447–0.451 m`；没有接近 `0.28 m` 的终止阈值。

## 3. 需要注意的数字

`body_pose.height_error_mean` 约 `56 mm`。这是探针在第一次物理步之前读取
机身高度造成的：轮子尚未完全落地时，`base 相对轮底 + 轮半径` 的初始值偏高，
所以策略收到的是一个略高的站高命令。这个条件比正常部署更苛刻，但机器人仍然站住。
pitch/roll 误差分别约 `0.18° / 0.59°`，EE 位置误差约 `1.75 mm`。

## 4. 部署建议

仿真结果说明该策略在“零命令接管”下有余量，但不能替代实机安全措施：

1. 接管前先让机器人处于稳定站立，并确认轮子已着地。
2. 用同一帧当前观测填满 history，不要送全零 history。
3. `body_pose` 和 `ee_pose` 必须锚到当前值，不能送绝对零目标。
4. 低层接管时做 kp/kd 或动作渐变，并保留倾角/根高看门狗和急停。
5. 实机还要验证通信延迟、编码器符号、轮 q wrap 和地面摩擦差异。

## 5. 复现

```powershell
$bat = Join-Path $env:TEMP 'run_isaaclab.bat'
$ckpt = (Resolve-Path 'logs\rsl_rl\history_anchor_as2w_piperx_headmount_h85d435\2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k\model_19999.pt').Path

conda run --no-capture-output -n env_isaac_lab cmd /c `
  "`"$bat`" -p scripts\reinforcement_learning\rsl_rl\probe_startup_zero.py `
   --task History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-play-v0 `
   --checkpoint `"$ckpt`" --num_envs 64 --steps 300 --history_mode filled --headless"
```

原始数据：

- `logs/eval/h85d435_attitude_20k/startup_zero_filled.json`
- `logs/eval/h85d435_attitude_20k/startup_zero_zeros.json`
- `logs/eval/h85d435_attitude_20k/startup_zero_filled_push.json`
- `logs/eval/h85d435_attitude_20k/startup_zero_summary.json`

## 6. 限制

- 名义启动关闭了域随机化；实机的质量、摩擦、增益和地面差异可能更大。
- 只测了 6 s 接管瞬态，没有覆盖实机通信中断、急停切换和长时间零命令站立。
- 未包含真实支架柔性、螺栓预紧和振动。
