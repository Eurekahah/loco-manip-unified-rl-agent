# SuperMimic PPO Reward 对齐实验（2026-12-09）

## 1. 目标

将 imagined rollout 中原来的 9 项近似 reward 替换为 AS2W H85D435 PPO 任务实际启用的
22 项 reward，并保持三维速度控制任务不变：

- `[vx, vy, wz]`；
- 4096 environments；
- strict scratch，无 teacher/BC/resume；
- 不增加“四轮同时接触”等新的人工步态 shaping。

## 2. 实现

新增开关：

```text
--ppo_reward_alignment
```

任务：

```text
Supermimic-AS2W-PiperX-Scratch-3D-PPOReward-v0
```

训练入口：

```text
scripts/reinforcement_learning/supermimic/train_scratch_s3d_ppo_reward.sh
```

### 2.1 PPO reward 对齐项

对齐的权重：

```text
is_terminated                 -5.0
track_lin_vel_xy_exp           2.0
track_ang_vel_z_exp            1.0
feet_contact_without_cmd       0.1
body_height_tracking           0.001
body_pitch_tracking            0.001
body_roll_tracking             0.001
stand_still_vel               -0.2
stand_still_wheel_vel         -5e-5
hip_joint_pos_penalty         -0.4
thigh_joint_pos_penalty       -0.1
calf_joint_pos_penalty        -0.1
joint_mirror                  -0.03
action_rate_l2                -0.01
joint_torques_l2              -2.5e-5
joint_acc_l2                  -2e-7
joint_acc_wheel_l2            -1e-7
joint_power                   -2e-5
joint_pos_limits              -5.0
undesired_contacts            -1.0
undesired_base_link_contacts  -3.0
contact_forces                -1.5e-4
```

### 2.2 Reward auxiliary state

仅凭原来的 58 维物理 state 无法计算 PPO 中依赖力矩和接触的项。因此新增 18 维
reward auxiliary：

```text
12 leg applied torques
+ 4 wheel contact force norms
+ non-wheel contact count
+ base-link contact count
= 18
```

World-model state 从 58 维扩展到 76 维。Actor 的 compact observation 仍为 49 维，
history 仍为 `5 x 49`；辅助量只进入 WM/奖励，不改变 actor 输入接口。

### 2.3 奖励逐项对照

新增：

```text
scripts/reinforcement_learning/supermimic/compare_ppo_reward.py
```

在真实 Isaac Lab 环境中执行 20 步零动作，将对齐 reward 与
`RewardManager._step_reward * step_dt` 比较。

结果：

- 速度、姿态、分组关节、镜像、动作率、力矩、功率、接触项均基本逐项一致；
- `track_lin_vel_xy_exp` 平均绝对差约 `5e-11`；
- 关节加速度使用相邻 `joint_vel` 差分，`joint_acc_l2` 差异约 `1e-6`；
- `is_terminated` 是预期差异：想象训练使用 soft termination probability，
  真实环境使用离散 terminated flag。

## 3. 训练配置

```text
num_envs = 4096
iterations = 10000
history_length = 5
goal_mode = body_velocity
goal_length = 1
horizon = 32
utd = 2
wm_window = 8
wm_batches = 8
wm_batch = 2048
wm_hidden = 1024,1024,1024
wm_only_iters = 1000
actor_lr_scale = 0.5
policy_ema = 0.995
action_noise = 0.3
ppo_reward_alignment = true
```

训练结果：

| iteration | env steps | actor updates | wall time | WM loss | real reward |
|---:|---:|---:|---:|---:|---:|
| 2k | 4,358,144 | 1,000 | 23 min 40 s | 11.61 | 0.0195 |
| 5k | 10,502,144 | 4,000 | 1 h 15 min 27 s | 18.67 | 0.0256 |
| 10k | 20,742,144 | 9,000 | 2 h 39 min 36 s | 17.92 | 0.0255 |

最终训练内平均绝对误差：

```text
iteration 5000:
vx / vy / wz = 0.0962 / 0.0968 / 0.2415

iteration 10000:
vx / vy / wz = 0.0944 / 0.0925 / 0.2562
```

5k checkpoint：

```text
logs/supermimic_scratch/s3d_ppo_reward/checkpoint_00005000.pt
sha256 6d7979fa4cd65892e151b7f7088fb72a6b40fc903826387b1245a3ef5b363f7d
```

10k checkpoint：

```text
logs/supermimic_scratch/s3d_ppo_reward/checkpoint_00010000.pt
sha256 b97f990058460bab1fcfa262a6165a93e782d3d4db23d25f2026598441334e9e
```

## 4. 固定三维命令验收

### 4.1 5k 与 10k

seed 42、18 条固定命令、每条 20 秒：

| checkpoint | vx error | vy error | wz error | reward | fall rate |
|---|---:|---:|---:|---:|---:|
| 5k | **0.0499** | **0.0371** | **0.0852** | **0.03546** | 0 |
| 10k | 0.0634 | 0.0692 | 0.1023 | 0.03346 | 0 |

5k 在三个速度轴和真实 reward 上都优于 10k。

5k 三 seed 的共同 16 命令平均：

| metric | mean |
|---|---:|
| vx abs error | **0.0490 m/s** |
| vy abs error | **0.0373 m/s** |
| wz abs error | **0.0862 rad/s** |
| reward | 0.03559 |
| body height | 0.47725 m |
| leg action abs | 0.9654 |
| leg action std | 1.4783 |
| wheel action abs | 0.8881 |
| wheel contact count | 2.175 / 4 |
| fall rate | 0 |

共同命令集包含：

- vx `-1/-0.5/+0.5/+1`；
- vy `-1/-0.5/+0.5/+1`；
- wz `-0.5/+0.5`；
- 6 条三维组合命令。

### 4.2 H85 复杂 reset/push

直接使用 5k checkpoint，在启用 reset 扰动和 push 的 H85 任务中运行 16 条命令、
每条 10 秒：

| metric | result |
|---|---:|
| vx abs error | **0.0565 m/s** |
| vy abs error | **0.0397 m/s** |
| wz abs error | **0.0862 rad/s** |
| reward | 0.03544 |
| body height | 0.47716 m |
| leg action abs | 0.9619 |
| wheel action abs | 0.8920 |
| wheel contact count | 2.165 / 4 |
| fall rate | 0 |

复杂 reset/push 下误差只小幅增加，说明模型没有依赖简单 reset。

## 5. PPO teacher 本机测试

checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/
2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt
```

固定命令、8 environments、每条 10 秒、关闭 push：

| command | PPO err xy | PPO err yaw |
|---|---:|---:|
| vx -1.0 | 0.0455 | 0.0759 |
| vx -0.5 | 0.0362 | 0.0511 |
| vx +0.5 | 0.0538 | 0.0811 |
| vx +1.0 | 0.0641 | 0.0959 |
| vy -1.0 | 0.0681 | 0.0930 |
| vy +1.0 | 0.0678 | 0.0970 |
| wz ±0.5 | 0.0553 / 0.0682 | 0.1245 / 0.1068 |
| combined `0.5,0.5,0.5` | 0.0589 | 0.0853 |
| zero | 0.0137 | 0.0160 |

所有命令零摔倒。

### 5.1 动作风格

PPO 与 SuperMimic 5k 的 raw action 统计：

| policy | command | leg action abs | leg std | wheel action abs | wheel std |
|---|---|---:|---:|---:|---:|
| PPO | vx +1.0 | 0.901 | 1.091 | **2.482** | 0.991 |
| SuperMimic 5k | vx +1.0 | 0.990 | 1.478 | 1.922 | 1.505 |
| PPO | vy +1.0 | 0.887 | 1.058 | **0.953** | 1.234 |
| SuperMimic 5k | vy +1.0 | 0.914 | 1.379 | 0.582 | 0.734 |
| PPO | wz +0.5 | 0.861 | 0.989 | 0.780 | 0.981 |
| SuperMimic 5k | wz +0.5 | 1.000 | 1.544 | 0.644 | 0.854 |
| PPO | zero | 0.880 | 1.028 | 0.543 | 0.700 |

PPO 的前进确实明显更偏轮主导：

```text
PPO vx+1.0:
wheel action 2.48, leg action 0.90

SuperMimic vx+1.0:
wheel action 1.92, leg action 0.99
```

但 PPO 并不是“腿完全不动”：各命令的 leg action absolute mean 仍约为
`0.86-0.90`。更准确的说法是：

- PPO 在前进时把更多控制预算分给轮子；
- PPO 在 vy/wz 时降低轮动作，用腿协助；
- SuperMimic 5k 在所有轴上仍保持较高腿动作。

## 6. 结论

1. 将 reward 对齐到 PPO 是正向改动。5k 固定命令误差显著优于旧 S2：
   - 旧 S2：`0.0919 / 0.0670 / 0.1346`；
   - 新 5k：`0.0499 / 0.0371 / 0.0852`。
2. 5k 优于 10k，因此应选择 5k，而不是最后 checkpoint。
3. H85 reset/push 下仍全部零摔倒，误差只小幅退化。
4. Reward 对齐没有完全复制 PPO 的动作风格。5k 的 leg action 仍高于 PPO，
   前进时 wheel action 仍低于 PPO。
5. 因此，“PPO 用什么 reward，SuperMimic 用同一 reward”还不足以让 actor
   自动收敛到相同步态。剩余差异主要应在：
   - actor 训练信号：真实环境 PPO 与 WM BPTT；
   - WM 对接触和力矩辅助量的预测误差；
   - scratch 与 PPO 热启动/课程分布；
   - actor 架构和优化路径。

本实验未添加四轮同触、轮速一致性或额外腿动作 shaping，满足 original request。

## 7. 产物

训练：

```text
logs/supermimic/2026-12-09_scratch_s3d_ppo_reward/
logs/supermimic_scratch/s3d_ppo_reward/
```

5k 验收：

```text
logs/supermimic/2026-12-09_scratch_s3d_ppo_reward/eval_5k/
logs/supermimic/2026-12-09_scratch_s3d_ppo_reward/eval_5k_seed43.log
logs/supermimic/2026-12-09_scratch_s3d_ppo_reward/eval_5k_seed44.log
```

10k 验收：

```text
logs/supermimic/2026-12-09_scratch_s3d_ppo_reward/eval_10k/
```

H85 扰动验收：

```text
logs/supermimic/2026-12-09_scratch_s3d_ppo_reward/eval_h85_5k.log
```

PPO 对照：

```text
logs/eval/h85d435_attitude_20k/supermimic_3d_compare.json
logs/eval/h85d435_attitude_20k/gait_3d_compare.json
```
