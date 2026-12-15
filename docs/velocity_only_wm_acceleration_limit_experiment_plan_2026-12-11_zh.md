# 纯速度 WM：速度级预测与关节限位修复实验方案

日期：2026-12-11  
状态：待下一 session 执行  
目标仓库：`/home/zyp/loco-manip-unified-rl-agent`

## 1. 背景与结论

当前 V4 20k 已经证明了 SuperMimic-style WM + actor BPTT 可以在
AS2W-PiperX 上从 scratch 学到三维速度控制，但不是一个成功的官方
SuperMimic velocity chain 复现。当前最值得继续的不是补更多官方工程细节，而是修正
两个明确问题：

1. WM 核心预测过分完整。网络输出 76 维完整残差，实际只需要预测无法由运动学积分
   得到的速度增量。
2. imagined joint-limit penalty 当前恒为零。`sanitize_state` 在 reward 计算前把预测
   关节位置裁剪到关节限位内，reward 再用裁剪后的位置计算 hinge，结果永远没有越界量，
   也没有引导 actor 离开限位的梯度。

当前证据：

| 项目 | Imagined | Real fixed-command |
|---|---:|---:|
| `joint_pos_limits`，每控制步 | 0 | 约 `-0.01605` |
| 总 reward，每控制步 | 0.049596 | 0.032158 |
| imag-real reward gap |  | 约 0.01817 |

仅关节限位项就解释约 88% 的 imag-real reward gap。actor 当前不是学会了避免限位，
而是 WM reward 路径没有看到限位越界。

## 2. 官方 WM 预测内容

参考代码：

- `/home/zyp/supermimic-references/supermimic-official/src/supermimic/representations.py`
- `/home/zyp/supermimic-references/supermimic-official/src/supermimic/models.py`

### 2.1 GenCoord

网络只预测：

```text
Δv_body(3) + Δω_body(3) + Δqdot_joint(N) = 6 + N
```

以下量由解析积分或运动学计算：

- root position / orientation
- joint position
- projected gravity
- body height
- world-frame body pose/velocity
- reward 相关量

### 2.2 MaxCoord

网络只预测每个 tracked body 的线速度和角速度增量：

```text
Δv_body(3B) + Δω_body(3B) = 6B
```

位置和旋转由积分得到。

官方两条链路都不是直接预测完整下一时刻 state，也不预测 torque/contact force。

## 3. 本仓库新的核心预测接口

外部 WM 状态接口保持不变：

```text
58 physical + 18 reward auxiliary = 76
```

但核心动力学网络不再输出 76 维 state residual。

### 3.1 网络预测

核心动力学预测 22 维：

```text
base linear velocity delta       3
base angular velocity delta      3
12 leg joint velocity deltas    12
4 wheel joint velocity deltas    4
= 22
```

reward auxiliary 使用独立输出 slice，仍为 18 维：

```text
12 leg applied torques
4 wheel contact force norms
2 contact counts
```

辅助项是受监督的物理辅助状态，不是 learned reward scalar head。

### 3.2 不预测、由积分得到

| 状态 | 处理方式 |
|---|---|
| 12 个腿关节位置 | 由预测的腿关节速度梯形积分 |
| projected gravity | 由预测的 base angular velocity 积分并归一化 |
| body height | 由 base linear velocity z 分量梯形积分 |
| root/local pose 的派生量 | 仅从积分状态重构 |

### 3.3 不预测、不进入 WM loss

| 状态 | 处理方式 |
|---|---|
| 6 个 arm joint positions/velocities | 当前机械臂不受 actor 控制，imagined rollout 中冻结为 start state |
| 2 个 gripper joint positions/velocities | 冻结为 start state |
| 4 个 wheel joint positions | adapter 已将其置零；保持为零，不预测、不计 loss |

机械臂和 gripper 的冻结值仍保留在 76 维 checkpoint state 中，以维持接口和部署
observation 兼容。

### 3.4 Loss 分组

必须新增两组独立日志和配置：

```text
core delta loss
integrated consistency loss
auxiliary loss
total WM loss
```

建议第一版：

```text
core predicted-delta loss: 原有 Bryson scale
integrated leg q/gravity/height loss: 原有 scale
auxiliary loss scale: 1.0
```

网络预测维度变为 `22 + 18 = 40`，但核心动力学只有 22 维。不能把 reward auxiliary
再当作可覆盖整个物理状态的 residual。

## 4. 关节限位修复

### 4.1 当前错误路径

当前顺序：

```text
world_model -> sanitize_state(clamp to joint_limits)
            -> velocity_reward_components(joint_pos_limits)
```

因此 hinge 永远为零。

### 4.2 新顺序

```text
raw_next_state = world_model(...)
reward = velocity_reward_components(raw_next_state, joint limits)
rollout_next_state = sanitize_for_rollout(raw_next_state)
```

要求：

- reward 必须使用未按 joint limit 裁剪的 leg joint position。
- sanitize 可以处理 NaN/Inf 和宽物理边界，但不能在 reward 前覆盖真实越界量。
- 如需限制下一步 rollout state，可在 reward 后做 projection，但必须保留
  `raw_leg_q` 供日志和 reward 使用。
- 不改变 19 项 reward 权重；第一版仍使用原始 hinge，不加安全 margin。

### 4.3 必须新增的诊断

```text
imag_leg_q_lower_overrun_mean
imag_leg_q_upper_overrun_mean
imag_leg_q_overrun_fraction
imag_joint_pos_limits
real_joint_pos_limits
imag_minus_real_joint_pos_limits
```

目标不是让 imagined 和 real 误差完全相等，而是确认：

1. imagined limit penalty 不再恒为零；
2. imagined limit penalty 与原始越界量有单调关系；
3. actor 对越界预测存在非零梯度；
4. real fixed-command limit penalty 随训练下降。

## 5. 可选第二阶段：安全 margin

只有第一版 exact PPO-aligned hinge 仍无法抑制真实越界时，才进入该阶段。

可选方式：

- 在 reward 仍然对齐原 hinge 的前提下增加诊断-only margin；
- 或对 actor 输出的 actuator target 做可微安全投影；
- 或增加接近限位即生效的 soft barrier。

soft barrier、target projection 会改变与原始 19 项 reward 的严格等价性，必须作为独立
W2 实验，不能和 W1 混跑后仍声称保持原始 19 项 reward 完全对齐。

## 6. 实验阶段

### 阶段 0：环境与状态检查

```bash
git status --short
git log -3 --oneline
ps -eo pid,etime,cmd | rg 'supermimic/train.py|eval_command.py'
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
```

要求：

- 不覆盖现有未提交修改；
- 不删除旧日志和 checkpoint；
- 同一时间只允许一个 4096-env Isaac trainer 或 evaluator。

### 阶段 1：实现与单元测试

实现顺序：

1. 增加 `prediction mask / representation adapter`，明确 22 维核心预测 slice；
2. 将 core 网络输出从 76 改为 22，aux 输出保留 18；
3. 将 leg q/gravity/height 改为积分，arm/gripper 冻结，wheel q 不计；
4. 拆分 core/integrated/aux loss 日志；
5. 修复 reward-before-limit-clamp 顺序；
6. 增加限位越界和梯度测试；
7. 运行 syntax、`git diff --check`、全部 SuperMimic 单元测试。

必须新增测试：

- `test_wm_core_prediction_dim_is_22`
- `test_arm_and_wheel_positions_are_not_scored`
- `test_leg_q_is_integrated_from_joint_velocity`
- `test_gravity_and_height_are_integrated_not_directly_predicted`
- `test_raw_out_of_limit_q_produces_negative_reward`
- `test_out_of_limit_reward_has_nonzero_actor_gradient`
- `test_auxiliary_prediction_remains_18d`
- `test_ppo_aligned_reward_still_has_19_terms`

### 阶段 2：限位修复诊断 resume

目的：不改 WM 架构，只修复 reward 顺序，确认问题判断正确。

输入：

```text
logs/supermimic_velocity_only/v2_stable_s42_continue_20k/checkpoints/checkpoint_00020000.pt
```

建议配置：

```text
iterations: 1000
num_envs: 4096
seed: 42
resume: current V4 20k checkpoint
reward: 原始 19 项
action noise: 0
critic warmup: 0
actor ramp: 0
wm replay: uniform
```

新日志目录：

```text
logs/supermimic_velocity_only/limit_reward_fix_resume20k_s42
```

保存 500、1000 checkpoint。训练退出且 GPU 释放后，用共同 18 条命令、seed
42/43/44 评测 1000 checkpoint。

诊断通过条件：

- fall 仍为 0；
- 三轴速度 MAE 总和相对 V4 20k 退化不超过 5%；
- real `joint_pos_limits` 的平均绝对值至少下降 50%；
- fixed-command real reward 不低于 V4 20k；
- imag limit penalty 不再恒为零。

该 resume 仅用于诊断，不作为 scratch 主结果，也不能替代正式 W1。

### 阶段 3：W1 scratch 5k

新目录：

```text
logs/supermimic_velocity_only/wm22_accel_s42
```

配置保持：

```text
task: Supermimic-AS2W-PiperX-VelocityOnly-Official-v0
num_envs: 4096
iterations: 5000
seed: 42
scratch: true
teacher/BC/anchor: disabled
history: 5
goal: direct body velocity, length 1
horizon: 32
utd: 0.4
wm_window: 8
wm_batches: 10
wm_batch: 2048
wm hidden: 1024 x 3
wm activation: GELU + LayerNorm
core prediction: 22
auxiliary prediction: 18
action noise: 0.1
critic warmup: 500
actor ramp: 1000
start sampling: uniform
WM replay: uniform
reward: 19 PPO-aligned terms
body pose tracking: disabled
```

先串行训练到 5k，保存 2k/5k。训练完全退出且 GPU 释放后再评测。

固定命令验收：

```text
18 commands x seeds 42/43/44 x 1000 steps
```

W1 进入 10k 的门槛：

- fall = 0；
- 三轴 MAE 总和 <= `0.243`；
- fixed-command real reward >= `0.030`；
- real `joint_pos_limits` 平均绝对值至少比 V4 20k 下降 50%；
- imag limit penalty 非零且与 raw overrun 正相关；
- wheel contact count >= 2.0；
- 视频中不再出现明显关节限位、僵硬顶死或异常轮腿分裂。

若 W1 5k 达不到门槛，不续训到 10k/20k，先定位 core loss、aux loss 和限位
梯度问题。

### 阶段 4：W1 续训 10k / 20k

仅当 W1 5k 通过门槛：

1. 从 W1 5k 原配置 resume 到 10k；
2. 10k 固定命令验收不得出现回归；
3. 从 10k resume 到 20k；
4. 每次续训和评测都必须独立目录，且前一个任务完全退出后再启动下一个。

不因 iteration 更长或训练 reward 更高自动选最后 checkpoint。

### 阶段 5：W2 safety margin，仅在必要时

启动条件：

- W1 的 imagined limit penalty 已非零；
- 但 real `joint_pos_limits` 仍高于 V4 20k 的 50%；
- 或 actor 持续把预测 q 推到边界并产生零梯度。

W2 作为独立分支，在 W1 最佳 checkpoint 或 scratch 起点上二选一。文档中必须明确
W2 是否仍保持严格 19 项 reward 对齐。

## 7. 最终报告要求

每个 checkpoint 报告：

- vx/vy/wz MAE；
- real reward；
- fall；
- leg/wheel action；
- wheel contact count；
- 19 项 reward 分项；
- imagined 与 real 的 `joint_pos_limits`、joint acceleration、wheel acceleration、
  contact force；
- core WM loss、integrated consistency loss、aux WM loss；
- imag-real reward gap；
- raw joint-limit overrun mean/fraction；
- training env steps、optimizer steps 和 wall-clock；
- fixed evaluator 54,000 control steps 和 wall-clock。

训练 reward、imagined reward 和 WM loss 不能替代固定命令验收。

## 8. 预期结论与新实验的边界

本实验回答三个明确问题：

1. 去掉 76 维完整 state residual 后，WM 是否更容易训练并降低 imag-real gap；
2. 修复 reward-before-clamp 后，actor 是否学会避让真实关节限位并改善步态；
3. 22 维速度级核心预测是否能在相同 scratch 数据预算下达到或超过 V4 的固定命令性能。

它不试图完全复现官方 motion/velocity 双链路，也不增加 learned reward head、
observation head、termination head 或 wheel/arm torque 辅助项。
