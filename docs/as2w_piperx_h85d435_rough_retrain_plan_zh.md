# AS2W-PiperX H85D435 Rough 重训实验计划

更新日期：2026-12-14

## 1. 背景与结论

现有 rough 训练链为：

```text
Stairs model_3000
-> Rough Easy / Rehab 1000 iter
-> Rough Main 10000 iter
-> Rough Hard 4000 iter
```

楼梯模型只训练：

```text
vx 0-1 m/s
vy = 0
wz = 0
body height/pitch/roll 固定
机械臂固定 IK anchor，无 EE 跟踪奖励
```

它能提供高差通过能力，但命令语义严重偏向“纯前进”。后续 rough 要恢复
`vy/wz/body pose/EE` 能力时，会同时发生地形适配和命令分布重学，容易互相干扰。

2026-12-13 的纯轴微调从 Main `model_9999.pt` 开始，但直接跳到最终 5D 范围并施加
`20% zero + 15% vx + 15% vy + 15% yaw + 35% uniform`。固定命令评测显示：

- 零命令和 pure vy 的横向漂移有改善；
- pure yaw 的角速度跟踪没有改善，仍约 `0.40 rad/s`；
- Main Axis mixed 5D 略退化，并在 pure vy 出现 1 次倾角终止。

因此不再从 Axis / Hard Axis 继续续训，也不再把楼梯 checkpoint 作为 rough 起点。

## 2. 新实验假设

下一轮以平地全姿态 checkpoint 为起点：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/
2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt
```

理由：

1. 它已经覆盖 `vx/vy/wz`、height、pitch 和 EE 命令；
2. history encoder、actor 和 critic 已经适应完整 5D 遥操分布；
3. rough 只需要新增地形与抗扰能力，不需要同时恢复全向控制；
4. 不再继承楼梯模型的纯前进偏置。

不建议完全随机初始化。完全随机会同时丢失历史编码器、全向步态、机身姿态和 EE
能力，训练成本高且当前 reward 对 yaw/EE 的约束不够强。

## 3. 课程设计

### 3.1 地形课程

继续使用 fall-gated terrain curriculum，但训练必须完整跑完各阶段，不允许因为
中途续训而让 env curriculum step 重置。

建议阶段：

| 阶段 | 地形 | 建议 iterations |
|---|---|---:|
| Rough Easy / Rehab | easy rough + 小坡 | 1500-2000 |
| Rough Main | rough + slope | 8000-10000 |
| Rough Hard | rough + slope + boxes | 3000-4000 |

### 3.2 扰动课程

删除当前“96k 步线性升到 1.0x”的扰动 ramp，改为按滚动摔倒率反馈：

```text
scale 初始值：0.20
scale 最小值：0.10
scale 最大值：1.00
滚动窗口：最近 200 个 episode 或 4000 个控制步
目标摔倒率：1%-3%
调整冷却：1000-2000 控制步
```

规则：

```text
fall_rate > 3%:
    scale *= 0.85 或 scale -= 0.10

fall_rate < 1% 且平均行进距离足够:
    scale += 0.02

1% <= fall_rate <= 3%:
    保持不变
```

要求：

- 上升慢、下降快，带滞回，避免 scale 振荡；
- scale 不低于 0.10，避免策略重新失去抗扰能力；
- 上升条件必须同时检查平均速度或平均距离，防止机器人靠“站着不动”获得低摔倒率；
- 记录 `disturbance_scale`、`rolling_fall_rate`、`mean_distance` 和每次调整原因；
- 第一版用全局 scale，稳定后再考虑按 flat/rough/slope/boxes 分组。

### 3.3 命令课程

不再从楼梯 checkpoint 开始，因此不需要先恢复全向能力。建议：

Rough Easy：

```text
完整 5D 语义
不使用纯轴特殊采样
standing 比例保持 10%
roll = 0
```

Rough Main：

```text
zero      10%
pure vx   10%
pure vy   10%
pure yaw  10%
uniform   60%
```

Rough Hard：

```text
保持 Main 采样比例
提高 pure yaw 的训练强度或 yaw reward 后再决定是否增加 pure yaw 比例
```

不能再次出现“环境课程从 0 开始，但策略直接从最终阶段分布开始”的跳变。

### 3.4 Yaw 奖励

当前 rough reward：

```text
track_lin_vel_xy_exp = 2.0
track_ang_vel_z_exp  = 0.15
```

纯 yaw 训练不足。下一轮先做最小必要修正：

```text
track_ang_vel_z_exp: 0.15 -> 0.5
```

如果 0.5 仍不能改善 pure yaw，再做 `1.0` 的 A/B，不要一次同时改采样比例、学习率和
奖励权重。

## 4. Checkpoint 与续训规则

当前 runner checkpoint 不保存：

- terrain level；
- command curriculum stage；
- disturbance scale；
- history buffer；
- env common step counter。

因此：

1. 每个训练阶段必须新建 run；
2. 阶段间从上一阶段最终 checkpoint 热启动；
3. 同一阶段内不要中途 `--resume` 后继续用连续 iteration 解释课程；
4. 如必须中途续训，先实现并验证 curriculum state 保存/恢复，否则禁止；
5. `--reset_iteration` 只重置 iteration，不代表课程已经恢复。

## 5. 新任务与代码改动

建议新增任务，不修改现有 rough 基线：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Easy-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Hard-v0
```

需要实现：

1. `disturbance_levels_fall_gated` curriculum；
2. 新任务的 scene/command/reward 配置；
3. runner 配置：从平地姿态模型热启动，低学习率；
4. 训练队列条目；
5. 命令采样、扰动 scale 和 curriculum step 的探针；
6. 文档与 smoke 记录。

## 6. 评测口径

基线：

```text
Flat Attitude model_19999
Current Rough Main model_9999
Current Rough Hard model_3999
```

候选：

```text
Rough Retrain Main
Rough Retrain Hard
```

固定命令至少包含：

```text
zero
pure +vx / -vx
pure +vy / -vy
pure +wz / -wz
mixed 5D
```

必须记录：

- `error_vel_xy`、`error_vel_yaw`；
- 摔倒和终止构成；
- 四轮接触、最小 Fz、penetration；
- height/pitch 跟踪；
- EE 位置/姿态误差；
- flat / rough / slope / boxes 分组结果；
- static / slow IK 两种扰动。

## 7. 预计耗时

按 4096 env、约 `8.2 s/iteration`：

```text
Easy 2000  = 4.6 h
Main 10000 = 22.8 h
Hard 4000  = 9.1 h
合计       ≈ 36.5 h
```

加上启动、保存和评测，预计 `37-40 h`。

## 8. 决策

- 停止从 Axis / Hard Axis 继续训练；
- 不再从楼梯 checkpoint 开始 rough；
- 从平地全姿态 `model_19999.pt` 开始；
- 扰动改为摔倒率反馈课程；
- 不允许无 curriculum state 的中途续训；
- 先修正 yaw reward，再重新评估 pure yaw。

## 9. 实施与启动状态（2026-12-14）

已完成：

- `disturbance_levels_fall_gated` 全局扰动课程及 7 项纯逻辑单测；
- Easy / Main / Hard 三个 Retrain 任务、runner 和训练队列条目；
- 从训练第一步启用完整 5D 命令范围，避免阶段间命令课程重置；
- Main/Hard 命令采样 `zero/vx/vy/yaw/uniform = 10/10/10/10/60%`；
- Easy 保持完整 5D 语义、standing 10%，不启用纯轴特殊采样；
- Retrain 奖励中仅将 `track_ang_vel_z_exp` 从 `0.15` 提高到 `0.5`；
- 扰动课程参数：`0.20x` 初始、`0.10x` 下限、`1.00x` 上限、200 episode /
  4000 step 滚动窗口、1500 step 冷却、高摔倒率 `0.85x` 快速下降、
  低摔倒率且有效运动距离足够时 `+0.02`。

验证：

- 静态编译通过；
- 三个任务均通过 `probe_task_cfg.py`；
- 课程单测 `13 passed`；
- Main 命令采样探针通过，实测
  `zero/vx/vy/yaw/uniform = 0.100/0.107/0.092/0.106/0.594`；
- Easy/Main/Hard 均通过 16 env、2 iteration smoke，成功加载平地
  `model_19999.pt`，扰动课程从 `0.20x` 初始化，无 NaN。

正式训练：

```text
queue log:
logs/queue/formal_rough_retrain_20261214_142013.out.log

status:
logs/queue/status.json

started:
2026-12-14 14:20:13 Asia/Shanghai
```

首批 4096-env 实测约 `7.67 s/iteration`，预计三阶段共 16000 iterations
在 `2026-12-15 00:25-00:35` 完成。一次性检查触发器设在
`2026-12-15 01:00`，用于确认完成状态并启动固定命令评测。

正式结果、基线对比和是否替换 Main/Hard 部署模型的结论待训练结束后补充。
