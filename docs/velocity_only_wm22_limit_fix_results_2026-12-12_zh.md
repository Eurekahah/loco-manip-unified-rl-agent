# 纯速度 WM22 与关节限位修复结果

日期：2026-12-12  
状态：W1 5k 未通过晋级门槛，停止 10k/20k；后续 W2 结果见
`velocity_only_wm22_w2_overall_summary_2026-12-12_zh.md`

## 1. 结论

本轮完成了两个代码层面的目标：

1. 新增 `velocity22` world model：核心网络只预测 22 维速度增量，reward auxiliary
   使用独立 18 维输出 slice；外部状态仍为 58 physical + 18 auxiliary。
2. 修复 imagined reward 在 joint-limit clamp 之后计算的问题。现在 reward 直接使用
   raw predicted leg q，sanitize 只在 reward 之后用于 rollout state。

限位修复机制有效：imagined `joint_pos_limits` 和 raw overrun 不再恒为零，越界 q 对
actor 有非零梯度。但该修复没有在真实 fixed-command 中充分迁移：

- V4 20k real `joint_pos_limits`：`-0.802336`
- 限位修复诊断 21k：`-0.795807`，绝对值仅下降约 0.8%
- W1 5k：`-0.589273`，绝对值下降约 26.6%，未达到要求的 50%

W1 5k 同时出现明显的速度跟踪、reward、轮接触和 WM 闭环退化，因此未晋级到
10k/20k。W1 不是比 V4 更好的 scratch recipe。

## 2. 代码实现

主要修改：

- `source/rl_training/rl_training/supermimic/models.py`
  - 新增 `prediction_mode="velocity22"`，保留 `full` 模式用于 V4 checkpoint 兼容。
  - 网络输出为 `22 core + 18 aux = 40`。
  - core 为三轴 base linear velocity delta、三轴 base angular velocity delta、
    12 leg joint velocity delta、4 wheel joint velocity delta。
  - leg q 使用 leg qdot 梯形积分；gravity 和 body height 由速度积分。
  - arm/gripper q/qdot 冻结；wheel q 保持零且不监督。
  - auxiliary slice 直接预测并单独监督。
- `source/rl_training/rl_training/supermimic/trainer.py`
  - 新增 core delta、integrated consistency、auxiliary 和 total WM loss。
  - 新增 raw lower/upper leg-q overrun、overrun fraction、imag/real joint-limit
    诊断。
  - imagined reward 改为 `raw_next_state -> reward -> sanitize -> rollout`。
- `source/rl_training/rl_training/supermimic/rewards.py`
  - 新增 raw leg-q overrun 工具；`joint_pos_limits` 直接消费未裁剪 q。
- `scripts/reinforcement_learning/supermimic/train.py`
  - 新增 WM prediction mode、三组 loss scale 和相关 CLI。
- 新训练入口：
  - `train_velocity_only_limit_fix_resume20k.sh`
  - `train_velocity_only_wm22_w1.sh`

验证：

- `44 passed`，全部 SuperMimic CPU 单元测试通过。
- Python syntax、shell syntax、`git diff --check` 通过。
- W1 checkpoint `scratch_verified=true`，无 teacher/BC/anchor/resume。
- checkpoint WM metadata：`prediction_mode=velocity22`、core `22`、aux `18`。

## 3. V4、限位诊断与 W1 固定命令结果

共同验收口径：18 commands × seeds 42/43/44 × 1000 control steps，共 54,000
control steps/checkpoint。表中数值为 54 个 command-seed 组合的平均。

| run/checkpoint | vx MAE | vy MAE | wz MAE | 三轴和 | reward | fall | leg action abs | wheel action abs | wheel contact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V4 20k | 0.041254 | 0.048291 | 0.084842 | **0.174387** | **0.032158** | 0 | 1.102661 | 1.350051 | 1.962283 |
| limit-fix resume 21k | 0.040654 | 0.048099 | 0.117325 | 0.206077 | 0.031720 | 0 | 1.092560 | 1.365464 | 2.136942 |
| W1 2k | 0.185451 | 0.105932 | 0.184812 | 0.476195 | 0.023108 | 0 | 0.864049 | 0.729248 | 0.785771 |
| W1 5k | 0.209655 | 0.102328 | 0.188574 | 0.500558 | 0.012729 | 0 | 1.316900 | 2.856433 | 0.805329 |

W1 2k/5k 各有 54,000 control steps；两次 evaluator wall-clock 分别约 3 min 54 s。
W1 5k 的 timeout rate 为 `0.001020`，但 fall 为 0。

### 3.1 限位修复诊断判定

| 条件 | 结果 | 判定 |
|---|---:|---|
| fall 仍为 0 | 0 | 通过 |
| 三轴 MAE 退化不超过 5% | 退化约 18.2% | 未通过 |
| reward 不低于 V4 | 0.031720 < 0.032158 | 未通过 |
| joint-limit 绝对值下降至少 50% | 仅下降约 0.8% | 未通过 |
| imagined penalty 非零 | `-0.000112` | 通过 |

诊断 resume 证明原判断中的“reward-before-clamp bug”正确，但 1000 iteration 不足以
让该信号改变真实持续命令下的关节限位行为。

### 3.2 W1 5k 晋级判定

| 条件 | 门槛 | W1 5k | 判定 |
|---|---:|---:|---|
| fall | 0 | 0 | 通过 |
| 三轴 MAE 和 | ≤ 0.243 | 0.500558 | 未通过 |
| real reward | ≥ 0.030 | 0.012729 | 未通过 |
| real joint-limit 改善 | ≥ 50% | 26.6% | 未通过 |
| imagined limit penalty | 非零 | `-0.000210` | 通过 |
| wheel contact | ≥ 2.0 | 0.805329 | 未通过 |
| 视频无明显限位/顶死/轮腿分裂 | 无明显问题 | 有明显极端腿姿和抬轮 | 未通过 |

因此没有继续 W1 10k/20k。

## 4. W1 5k 的 19 项 real reward

下表为 fixed-command evaluator 的每控制步平均，三 seed、18 commands 汇总。

| term | mean |
|---|---:|
| `is_terminated` | 0.000000 |
| `track_lin_vel_xy_exp` | 1.555369 |
| `track_ang_vel_z_exp` | 0.801651 |
| `feet_contact_without_cmd` | 0.000000 |
| `stand_still_vel` | -0.009498 |
| `stand_still_wheel_vel` | -0.008163 |
| `hip_joint_pos_penalty` | -0.255110 |
| `thigh_joint_pos_penalty` | -0.050628 |
| `calf_joint_pos_penalty` | -0.012372 |
| `joint_mirror` | -0.001454 |
| `action_rate_l2` | -0.096936 |
| `joint_torques_l2` | -0.168453 |
| `joint_acc_l2` | -0.172013 |
| `joint_acc_wheel_l2` | -0.300670 |
| `joint_power` | -0.009133 |
| `joint_pos_limits` | -0.589273 |
| `undesired_contacts` | 0.000000 |
| `undesired_base_link_contacts` | 0.000000 |
| `contact_forces` | -0.046879 |

高幅腿/轮动作惩罚、加速度惩罚和 joint-limit 惩罚共同抵消了速度项收益，和视频中的
极端腿部姿态一致。

## 5. WM loss 与分组误差

| iteration | core delta | integrated q/g/height | aux | total | 8-step err |
|---:|---:|---:|---:|---:|---:|
| W1 2k | 0.831627 | 0.089793 | 0.152160 | 0.401274 | 0.673354 |
| W1 5k | 1.764130 | 0.140141 | 0.152073 | 0.781973 | 0.960595 |

W1 5k WM 分组误差：

| group | RMSE |
|---|---:|
| base linear velocity | 0.096866 |
| base angular velocity | 0.268976 |
| projected gravity | 0.021903 |
| leg joint position | 0.036314 |
| joint velocity | 1.352300 |
| body height | 0.027647 |
| leg torque | 5.743600 |
| wheel contact force | 78.031800 |
| contact count error | 0.038565 |

aux 输出维度正确、loss 独立，但 wheel contact force 和 joint velocity 仍是最大的闭环
误差来源。22-D 核心预测在这个 scratch recipe 中没有表现出优于 V4 的最终稳定性。

## 6. Imagined-real 物理量差距

W1 训练终点的 imagined reward 为 `0.035428`，fixed-command real reward 为
`0.012729`，固定命令口径的 imag-real gap 为 `0.022700`。

由 reward 权重和 `dt=0.02` 可反推每环境的 raw 惩罚量：

| quantity | imagined training | real fixed-command |
|---|---:|---:|
| leg joint acceleration squared sum | 129,932 | 43,003,289 |
| wheel acceleration squared sum | 159,529 | 150,334,762 |
| contact-force excess sum | 119.664 N | 15,626.174 N |
| leg joint-limit overrun sum | 0.002100 rad | 5.892734 rad |

这说明 imagined rollout 对接触、加速度和限位的惩罚强度远低于真实持续命令。仅修复
reward order 让梯度非零，但 WM 对真实高负载状态的预测仍严重偏低。

## 7. 视频

- `logs/supermimic_velocity_only/wm22_accel_s42/videos/forward_vx1p0.mp4`
- `logs/supermimic_velocity_only/wm22_accel_s42/videos/low_speed_vx0p2.mp4`
- `logs/supermimic_velocity_only/wm22_accel_s42/videos/turn_wz0p5.mp4`

每段 20 秒。抽帧拼图位于同目录 `sheets/`。视频显示明显的腿姿极端、抬轮和身体摆动；
低速与转向也没有稳定四轮/多轮接触。

## 8. 训练资源

| run | env steps | actor updates | wall-clock |
|---|---:|---:|---:|
| limit-fix resume 20k→21k | 10,502,144 new | 1,000 | 20 min 46 s |
| W1 scratch 5k | 51,462,144 | 4,499 | 1 h 53 min 36 s |

W1 包含 5,000 次 scheduled WM optimizer updates；actor 前 500 iteration 冻结，随后
更新 4,499 次。训练和 evaluator 均严格串行使用 4096-env Isaac 进程。

## 9. 下一步

W1 已触发原计划中“exact hinge 仍失败”的 W2 条件，但不建议直接混入 W1 后声称仍是
严格 19 项 reward。若继续，W2 必须是独立实验，并先选择一种明确方案：

1. 对 actor actuator target 做可微安全投影；
2. 使用接近限位即生效的 soft barrier；
3. 增加诊断-only margin，但不改 reward 等价性。

在进入 W2 前，更优先的问题是缩小 WM 对高加速度、接触力和限位状态的预测偏差。
当前 ragged gait 不是单纯由 missing hinge gradient 解释。
