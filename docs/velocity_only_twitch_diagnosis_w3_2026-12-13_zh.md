# 纯速度策略抽搐诊断与 W3 因果低通实验

日期：2026-12-13  
状态：抽搐高频指标显著下降；tracking/reward/fall/joint-limit 通过，contact 仍未过门槛

逐关节能量、力矩平方和 PPO 对照见：
`velocity_only_energy_gait_diagnosis_2026-12-13_zh.md`

## 1. 问题

用户反馈 W2 投影策略在视频中抽搐更严重。仅看平均 reward 和平均动作幅值无法区分：

- actor 原始动作逐帧跳变；
- safety projection 在边界切换；
- 轮速动作高频变化；
- 接触/足端状态导致 policy 反馈振荡；
- WM 想象误差。

因此新增 `eval_command.py --timeseries_output`，逐控制步记录：

- raw/projected 16-D action；
- action diff、leg/wheel action diff；
- projection delta 和触发比例；
- leg/wheel joint acceleration；
- joint velocity 与 overrun；
- wheel contact count/force；
- body height、gravity、vx/vy/wz、reward 和 reset。

## 2. 根因结论

在 `vx=+1.0`、seed42、1000 控制步下：

| policy | action diff | leg diff | wheel diff | leg acc | wheel acc | contact | reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| V4 20k | 0.2152 | 0.1608 | 0.3785 | 37.87 | 94.16 | 1.736 | 0.02759 |
| W1 5k | 0.5176 | 0.3640 | 0.9784 | 84.04 | 162.48 | 0.828 | 0.01200 |
| W2 3k | 0.3175 | 0.2653 | 0.4740 | 70.53 | 148.58 | 1.229 | 0.03604 |
| W3 5k，leg/wheel alpha 0.85 | 0.2780 | 0.2346 | 0.4081 | 68.02 | 122.41 | 1.379 | 0.04089 |
| **W3 final，leg 0.7 / wheel 0.5** | **0.2089** | **0.1943** | **0.2526** | **63.36** | **118.50** | **1.392** | **0.04226** |

关键发现：

1. projected action diff 与 raw action diff 的相关系数为 `0.979`。
2. projected action diff 与 projection 触发比例的相关系数仅 `0.0355`。
3. 因此主要是 raw actor 高频输出，而不是 projection 边界开关本身。
4. projection 只显著降低 calf action diff；hip/thigh/wheel 基本不受影响。
5. 高频动作与 wheel contact 的相关系数为 `0.516`，与 leg acceleration 为 `0.762`。

W3 final 在 `vx=1.0` 下：

- 总 action diff 已略低于 V4；
- wheel action diff 比 V4 低 33%；
- leg action diff 仍比 V4 高约 21%；
- leg acceleration 仍比 V4 高约 67%；
- wheel acceleration 比 V4 高约 26%。

所以“抽搐”中的轮控制高频已明显缓解，剩余主要是 leg dynamics 和接触反馈。

## 3. 因果动作低通

新增：

- `action_filter_alpha`：leg/base 动作低通 alpha；
- `wheel_action_filter_alpha`：wheel 专用覆盖 alpha；
- `causal_action_filter`：`a_exec = alpha * a_candidate + (1-alpha) * a_prev`；
- 训练 collect、policy BPTT、evaluator 使用同一滤波路径。

alpha=1 完全保持旧行为。滤波不增加 learned head，但改变动作语义。

### 3.1 W2 3k 零训练 alpha 消融

seed42：

| filter | 三轴和 | reward | action rate penalty | contact |
|---|---:|---:|---:|---:|
| no filter | 0.257725 | 0.037738 | -0.036929 | 1.435 |
| all alpha 0.85 | 0.253019 | 0.040376 | -0.024885 | 1.443 |
| leg 0.85 / wheel 0.5 | 0.252406 | 0.040682 | -0.019817 | 1.454 |

all alpha0.85 三 seed 三轴和 `0.244223`，已非常接近门槛。

### 3.2 W3 闭环训练

从 W2 3k resume 到 5k，训练时启用 all alpha0.85：

```text
W3 5k:
  MAE sum = 0.233940
  reward  = 0.040126
  fall    = 0
  contact = 1.542
```

训练通过 tracking/reward/fall/limit，但 actor 会补偿低通：

- raw action diff 从零训练的 `0.3626` 升到 `0.3964`；
- filtered action diff 基本未降；
- wheel acceleration 从 `138.1` 降到 `122.4`；
- contact 从 `1.29` 升到 `1.38`；
- body height 波动下降。

因此将低通纳入训练可改善闭环稳定性，但不能仅靠 all alpha0.85 消除高频。

## 4. W3 final：leg 0.7 / wheel 0.5

在同一 W3 5k 权重上，零训练改为：

```text
leg leg-position action alpha = 0.7
wheel velocity action alpha = 0.5
```

三 seed、18 commands、1000 steps：

| seed | vx MAE | vy MAE | wz MAE | 三轴和 | reward | contact | fall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.086634 | 0.060045 | 0.088735 | 0.235413 | 0.041645 | 1.571202 | 0 |
| 43 | 0.080764 | 0.071027 | 0.086044 | 0.237835 | 0.041270 | 1.579083 | 0 |
| 44 | 0.076444 | 0.059942 | 0.084010 | 0.220396 | 0.042010 | 1.558220 | 0 |
| mean | 0.081281 | 0.063671 | 0.086263 | **0.231215** | **0.041642** | **1.569502** | **0** |

其他指标：

```text
leg action abs   = 1.208286
wheel action abs = 2.787175
joint-limit      = -0.00205238
action rate      = -0.01726189
leg acceleration = -0.09330152
wheel acceleration = -0.15130837
```

与 W3 all-alpha0.85：

- action rate penalty 下降约 47%；
- leg acceleration penalty 下降约 14%；
- wheel acceleration penalty 下降约 14%；
- tracking 仍稳定低于 0.243；
- reward 提升。

## 5. 门槛判定

| 条件 | 门槛 | W3 final | 判定 |
|---|---:|---:|---|
| fall | 0 | 0 | 通过 |
| 三轴和 | ≤ 0.243 | 0.231215 | 通过 |
| reward | ≥ 0.030 | 0.041642 | 通过 |
| joint-limit 改善 | ≥ 50% | 99.7% | 通过 |
| contact | ≥ 2.0 | 1.569502 | 未通过 |
| 视频无异常 | 是 | 已明显减少抖动，但仍单轮枢轴 | 未完全通过 |

W3 final 是目前最接近完整门槛的候选，也是动作高频最低、tracking 已通过的候选。

## 6. 产物

最佳 checkpoint：

```text
logs/supermimic_velocity_only/wm22_accel_projection_filter085_s42/
  checkpoints/checkpoint_00005000_filter_leg0p7_wheel0p5.pt
```

三 seed 评测：

```text
logs/supermimic_velocity_only/wm22_accel_projection_filter085_s42/
  eval_leg0p7_wheel0p5/
```

步级诊断：

```text
logs/supermimic_velocity_only/dynamics_analysis/
  w3_5k_filter_leg0p7_wheel0p5_vx1p0_actions.csv
```

视频：

```text
logs/supermimic_velocity_only/wm22_accel_projection_filter085_s42/
  videos_leg0p7_wheel0p5/
```

## 7. 下一步实验设计

继续增加低通强度已不是首选：

- leg alpha0.6 + wheel0.5 的 seed42 三轴和已升到 `0.2451`；
- 单纯提高平滑会跨越 tracking 门槛；
- W3 final 的 action diff 已不高于 V4。

下一轮应针对 contact，而不是继续滤波。建议 W4：

1. 从 W3 final 权重 resume，固定 leg/wheel alpha `0.7/0.5`；
2. 先做 500-1000 iteration 的 contact 对齐诊断；
3. 仅使用现有 4 wheel force + 2 contact count auxiliary，不增加 torque/head；
4. 诊断 WM contact force/count error 与真实接触的时序相关性；
5. 如仍需要额外训练信号，再作为单独 W4 reward 分支加入 contact-preservation term，
   并明确不再声称严格 19 项等价；
6. 固定命令 target：
   - contact ≥ 2.0；
   - 三轴和 ≤ 0.243；
   - reward ≥ 0.030；
   - fall = 0；
   - action rate 不高于当前 W3 final；
   - 视频不再出现单轮枢轴。
