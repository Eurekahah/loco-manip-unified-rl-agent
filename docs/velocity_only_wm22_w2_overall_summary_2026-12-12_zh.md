# 纯速度 WM22、关节限位修复与 W2 安全投影整体总结

日期：2026-12-12  
仓库：`/home/zyp/loco-manip-unified-rl-agent`  
最终状态：W2 大幅改善限位与 reward，但固定命令仍有 2 项未达到原 W1 门槛

2026-12-13 后续抽搐诊断与 W3 因果低通结果见：
`velocity_only_twitch_diagnosis_w3_2026-12-13_zh.md`

## 1. 执行结果概览

本 session 已逐项完成：

1. 复查 V4 20k 与 joint-limit 恒为零的问题。
2. 实现 `22 core + 18 auxiliary` velocity-level world model。
3. 修复 imagined reward-before-clamp 顺序。
4. 增加 raw overrun、imag/real joint-limit、WM 分组 loss/error 诊断。
5. 增加并通过全部 SuperMimic 单元测试。
6. 从 V4 20k 做 1000 iteration 限位修复诊断 resume。
7. 串行训练并验收 W1 scratch 5k。
8. 因 W1 未过门槛，停止 10k/20k。
9. 启动独立 W2 safety projection 分支，训练并验收 3k/4k/5k。
10. 选择 W2 最佳 3k，完成 margin/mode 消融、3-seed 验收和视频。

主要结论：

- 原来的限位问题判断正确：reward 在 clamp 之后计算导致 imagined hinge 恒为零。
- 修复后，raw predicted leg q 越界会产生负 reward 和非零 actor 梯度。
- WM22 本身没有让 W1 scratch 表现优于 V4；W1 5k 在后段明显退化。
- W2 可微 action-target projection 是强正向改动：
  - real joint-limit 绝对值从 V4 `0.802336` 降至 `0.002086`，改善约 99.7%；
  - fixed-command reward 从 V4 `0.032158` 提升到 `0.038018`；
  - fall 为 0；
  - 但三轴 MAE 和 `0.250036` 仍高于门槛 `0.243`；
  - wheel contact `1.429` 仍低于门槛 `2.0`；
  - 视频仍有一个轮枢轴/三轮支撑和明显身体摆动。

因此：

- W2 是当前 joint-limit 最安全的策略；
- V4 20k 仍是当前综合速度跟踪最佳策略；
- 尚无一个 checkpoint 同时满足所有 W1 推广门槛；
- W2 改变了严格 19 项 reward 等价性，必须单独命名，不能声称是原 W1 的直接延伸。

## 2. 代码实现

### 2.1 WM22

主要文件：

- `source/rl_training/rl_training/supermimic/models.py`
- `source/rl_training/rl_training/supermimic/trainer.py`

新增 `prediction_mode="velocity22"`，网络输出：

```text
core:
  Δbase_lin_vel 3
  Δbase_ang_vel 3
  Δ12 leg joint vel 12
  Δ4 wheel joint vel 4
  = 22

auxiliary:
  12 leg torques
  4 wheel contact forces
  2 contact counts
  = 18

network output = 40
```

外部 WM state 仍为：

```text
58 physical + 18 reward auxiliary = 76
```

imagined state 处理：

- leg q 由 leg qdot 梯形积分；
- projected gravity 由 base angular velocity 积分并归一化；
- body height 由 base linear velocity z 积分；
- arm/gripper q/qdot 冻结；
- wheel q 置零且不计 loss；
- auxiliary 使用独立输出 slice 并单独监督。

WM loss 分组：

- core delta loss；
- integrated leg-q/gravity/height consistency loss；
- auxiliary loss；
- total loss。

### 2.2 Reward-before-clamp

修复后的 imagined 顺序：

```text
raw_next_state = world_model(...)
reward = 19-term reward(raw_next_state, joint_limits)
rollout_next_state = sanitize_state(raw_next_state)
```

不再在 reward 前把 leg q clamp 到 joint limit。

### 2.3 W2 action-target projection

W2 对 actor 的 12 个腿位置动作增加可微 smooth projection：

```text
min(x, upper) = x - softplus((x - upper) / softness) * softness
max(y, lower) = lower + softplus((y - lower) / softness) * softness
```

配置：

```text
action_projection = smooth
action_safety_margin = 0.1 rad
action_projection_softness = 0.05 raw-action units
```

raw action bounds 由 actuator scale 和 joint limits 自动计算。实际常用动作中，
hip/thigh 通常不受限，主要约束 calf 上侧目标。

运行中曾发现第一版 smooth-clamp 的符号错误，使区间内动作被错误推向边界。该 smoke run
已停止并保留为 `wm22_accel_projection_s42/INVALID_SOFT_CLAMP_BUG.md`。修正后增加
“区间内 identity” 和“边界梯度非零”测试，再重新启动干净目录。

### 2.4 新运行入口

- `scripts/reinforcement_learning/supermimic/train_velocity_only_limit_fix_resume20k.sh`
- `scripts/reinforcement_learning/supermimic/train_velocity_only_wm22_w1.sh`
- `scripts/reinforcement_learning/supermimic/train_velocity_only_wm22_w2_projection.sh`

## 3. 验证

- SuperMimic 单元测试：`46 passed`
- Python syntax：通过
- shell syntax：通过
- `git diff --check`：通过
- W1 checkpoint：`scratch_verified=true`
- W1/W2 checkpoint WM metadata：`velocity22`、core `22`、aux `18`
- W2有效 provenance sidecar：
  `logs/supermimic_velocity_only/wm22_accel_projection_fixed_s42/provenance.json`

## 4. 固定命令总表

验收口径：

```text
18 commands × seeds 42/43/44 × 1000 control steps
= 54,000 control steps/checkpoint
```

下表为 54 个 command-seed 组合的平均。

| run | vx MAE | vy MAE | wz MAE | 三轴和 | reward | fall | leg abs | wheel abs | contact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V4 20k | 0.041254 | 0.048291 | 0.084842 | **0.174387** | 0.032158 | 0 | 1.102661 | 1.350051 | 1.962283 |
| limit-fix resume 21k | 0.040654 | 0.048099 | 0.117325 | 0.206077 | 0.031720 | 0 | 1.092560 | 1.365464 | 2.136942 |
| W1 2k | 0.185451 | 0.105932 | 0.184812 | 0.476195 | 0.023108 | 0 | 0.864049 | 0.729248 | 0.785771 |
| W1 5k | 0.209655 | 0.102328 | 0.188574 | 0.500558 | 0.012729 | 0 | 1.316900 | 2.856433 | 0.805329 |
| W2 projected 2k weights | 0.371738 | 0.246026 | 0.338566 | 0.956329 | 0.027453 | 0.0000189 | 0.706771 | 0.610831 | 3.607143 |
| W2 3k | 0.089205 | 0.058428 | 0.102403 | **0.250036** | **0.038018** | 0 | 1.269624 | 1.914171 | 1.429364 |
| W2 4k | 0.124181 | 0.079041 | 0.110518 | 0.313740 | 0.034024 | 0.0000945 | 1.251263 | 2.428103 | 1.224887 |
| W2 5k | 0.129948 | 0.069987 | 0.097415 | 0.297351 | 0.036422 | 0 | 1.214984 | 2.852402 | 1.116591 |

### 4.1 W2 3k 三 seed

| seed | vx MAE | vy MAE | wz MAE | 三轴和 | reward | contact | fall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.095038 | 0.060736 | 0.101951 | 0.257725 | 0.037738 | 1.435317 | 0 |
| 43 | 0.088936 | 0.055083 | 0.104489 | 0.248508 | 0.037699 | 1.435826 | 0 |
| 44 | 0.083640 | 0.059464 | 0.100769 | 0.243874 | 0.038615 | 1.416950 | 0 |

Seed44 的单 seed 三轴和刚好低于 0.243，但三 seed 总体未达到门槛。

### 4.2 W2 3k margin/mode 消融

同一 3k actor weights，仅改变 projection，seed42 固定命令：

| projection | 三轴和 | reward | contact | fall | joint-limit |
|---|---:|---:|---:|---:|---:|
| smooth margin 0.05 | 0.280182 | 0.035232 | 1.357483 | 0.000113 | -0.044012 |
| smooth margin 0.10 | **0.257725** | **0.037738** | 1.435317 | 0 | -0.002304 |
| smooth margin 0.15 | 0.292691 | 0.037763 | **1.497562** | 0 | 0 |
| hard clamp margin 0.10 | 0.257681 | 0.037609 | 1.435034 | 0 | -0.002305 |

margin 调整不能同时解决 tracking 和 contact，当前 smooth `0.10` 仍是最合理折中。

## 5. 门槛判定

### 5.1 W1 5k

| 条件 | 门槛 | W1 5k | 判定 |
|---|---:|---:|---|
| fall | 0 | 0 | 通过 |
| 三轴和 | ≤ 0.243 | 0.500558 | 未通过 |
| real reward | ≥ 0.030 | 0.012729 | 未通过 |
| joint-limit 改善 | ≥ 50% | 26.6% | 未通过 |
| imagined limit 非零 | 是 | 是 | 通过 |
| contact | ≥ 2.0 | 0.805329 | 未通过 |
| 视频无异常 | 是 | 明显极端腿姿/抬轮 | 未通过 |

结论：停止 W1 10k/20k。

### 5.2 W2 3k

| 条件 | 门槛 | W2 3k | 判定 |
|---|---:|---:|---|
| fall | 0 | 0 | 通过 |
| 三轴和 | ≤ 0.243 | 0.250036 | 未通过，差 2.9% |
| real reward | ≥ 0.030 | 0.038018 | 通过 |
| joint-limit 改善 | ≥ 50% | 99.7% | 通过 |
| imagined limit 非零 | 是 | `-3.54e-8` | 技术通过，但已几乎退化到零因为无越界 |
| contact | ≥ 2.0 | 1.429364 | 未通过 |
| 视频无异常 | 是 | 仍有单轮枢轴、身体摆动 | 未通过 |

结论：W2 是当前最佳安全策略，但尚未完整通过原 W1 推广门槛。

## 6. W2 3k 的 19 项 real reward

| term | mean |
|---|---:|
| `is_terminated` | 0.000000 |
| `track_lin_vel_xy_exp` | 1.840376 |
| `track_ang_vel_z_exp` | 0.926265 |
| `feet_contact_without_cmd` | 0.000000 |
| `stand_still_vel` | -0.001945 |
| `stand_still_wheel_vel` | -0.003740 |
| `hip_joint_pos_penalty` | -0.319450 |
| `thigh_joint_pos_penalty` | -0.019098 |
| `calf_joint_pos_penalty` | -0.022633 |
| `joint_mirror` | -0.001018 |
| `action_rate_l2` | -0.036929 |
| `joint_torques_l2` | -0.077346 |
| `joint_acc_l2` | -0.142342 |
| `joint_acc_wheel_l2` | -0.197675 |
| `joint_power` | -0.004849 |
| `joint_pos_limits` | -0.002086 |
| `undesired_contacts` | 0.000000 |
| `undesired_base_link_contacts` | 0.000000 |
| `contact_forces` | -0.036648 |

相较 W1 5k，W2 3k 的速度项、关节力矩、关节加速度、轮加速度和限位项都明显改善。

## 7. WM loss 与分组误差

### 7.1 W2 里程碑

| iteration | core delta | integrated | aux | total | 8-step err |
|---:|---:|---:|---:|---:|---:|
| W2 3k | 1.091470 | 0.056906 | 0.095570 | 0.475770 | 0.733598 |
| W2 4k | 1.374980 | 0.107205 | 0.122592 | 0.610205 | 0.826454 |
| W2 5k | 1.157100 | 0.107082 | 0.124820 | 0.525291 | 0.788231 |

### 7.2 W2 3k 分组误差

| group | RMSE |
|---|---:|
| base linear velocity | 0.050553 |
| base angular velocity | 0.186417 |
| projected gravity | 0.008498 |
| leg joint position | 0.027137 |
| joint velocity | 1.056540 |
| body height | 0.004111 |
| leg torque | 5.038870 |
| wheel contact force | 59.446000 |
| contact count error | 0.026895 |

W2 3k 的 base velocity、gravity、height 和 leg q 积分误差优于 W1 5k，但 joint velocity、
contact force 仍明显偏高。WM 闭环误差没有因 projection 自动解决。

## 8. Imagined-real 差距

W2 3k：

```text
imagined reward = 0.043926
fixed-command real reward = 0.038018
reward gap = 0.005908
```

比 W1 5k 的 fixed-command gap `0.022700` 降低约 74%。

由 reward 权重和 `dt=0.02` 反推的 raw 量：

| quantity | W2 3k imagined | W2 3k real |
|---|---:|---:|
| leg acceleration squared sum | 122,946 | 35,585,413 |
| wheel acceleration squared sum | 176,830 | 98,837,654 |
| contact-force excess sum | 126.494 N | 12,215.957 N |
| leg joint-limit overrun sum | 0.000000354 rad | 0.020862 rad |

projection 把真实限位越界压到接近零，但加速度和接触力仍有数量级差距。

## 9. 训练资源

| run | new env steps | actor updates | wall-clock |
|---|---:|---:|---:|
| limit-fix resume 20k→21k | 10,502,144 | 1,000 | 20 min 46 s |
| W1 scratch 5k | 51,462,144 | 4,499 | 1 h 53 min 36 s |
| W2 resume 2k→5k | 30,982,144 | 3,000 | 1 h 10 min 46 s |

W2 3k/4k/5k 的 54,000-step evaluator wall-clock 分别约：

```text
3k: 3 min 52 s
4k: 3 min 56 s
5k: 3 min 52 s
```

全部 Isaac 训练和 evaluator 均串行执行，任一时刻没有并行 4096-env 进程。

## 10. 视频

W1 5k：

- `logs/supermimic_velocity_only/wm22_accel_s42/videos/forward_vx1p0.mp4`
- `logs/supermimic_velocity_only/wm22_accel_s42/videos/low_speed_vx0p2.mp4`
- `logs/supermimic_velocity_only/wm22_accel_s42/videos/turn_wz0p5.mp4`

W2 3k：

- `logs/supermimic_velocity_only/wm22_accel_projection_fixed_s42/videos/forward_vx1p0.mp4`
- `logs/supermimic_velocity_only/wm22_accel_projection_fixed_s42/videos/low_speed_vx0p2.mp4`
- `logs/supermimic_velocity_only/wm22_accel_projection_fixed_s42/videos/turn_wz0p5.mp4`

每段均为 20 秒。W2 视频中腿不再长期折叠顶死，但仍有一个轮枢轴、三轮支撑和较大
身体摆动，因此视觉门槛仍未完全通过。

## 11. 产物索引

V4/诊断：

- `logs/supermimic_velocity_only/limit_reward_fix_resume20k_s42/`
- `logs/supermimic_velocity_only/limit_reward_fix_resume20k_s42/eval_21k/`

W1：

- `logs/supermimic_velocity_only/wm22_accel_s42/`
- `checkpoints/checkpoint_00002000.pt`
- `checkpoints/checkpoint_00005000.pt`
- `eval_2k/`
- `eval_5k/`

W2：

- `logs/supermimic_velocity_only/wm22_accel_projection_fixed_s42/`
- `checkpoints/checkpoint_00002000_projected.pt`
- `checkpoints/checkpoint_00003000.pt`（最佳）
- `checkpoints/checkpoint_00004000.pt`
- `checkpoints/checkpoint_00005000.pt`
- `checkpoints/checkpoint_00003000_smooth_m005.pt`
- `checkpoints/checkpoint_00003000_smooth_m015.pt`
- `checkpoints/checkpoint_00003000_clamp_m010.pt`
- `eval_projected_2k/`
- `eval_3k/`
- `eval_4k/`
- `eval_5k/`
- `variant_smooth_m005/`
- `variant_smooth_m015/`
- `variant_clamp_m010/`

运行前误实现 smoke：

- `logs/supermimic_velocity_only/wm22_accel_projection_s42/`
- 该目录已明确标记为 invalid，不得作为结果引用。

## 12. 最终判断与下一步

当前最佳选择取决于目标：

- 综合速度跟踪：V4 20k；
- joint-limit 安全性与 reward：W2 3k；
- W1 scratch 分支：无合格 checkpoint；
- W2 已证明 action projection 能几乎消除真实限位越界，但会改变动作分布与接触行为。

不建议：

1. 将 W1 续训到 10k/20k；
2. 默认使用 W2 5k 而不比较 3k；
3. 继续只调 safety margin 期待同时解决 contact 和 tracking；
4. 把 W2 描述成保持严格 19 项 reward 完全等价。

下一步最有价值的是：

1. 保留 `W2 3k` 作为安全候选和部署前 baseline；
2. 针对 WM 的 joint-velocity/contact-force 误差做独立改进；
3. 在 projection 分支上单独改善足端/轮接触，而不是继续增加迭代；
4. 若需要严格 19 项对齐的主结果，继续使用 V4 系列作为对照，W2 只作为安全投影分支报告。
