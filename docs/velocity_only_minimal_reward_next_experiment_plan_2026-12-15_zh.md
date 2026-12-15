# 纯速度 SuperMimic：最小化奖励与去辅助头的下一阶段实验计划

日期：2026-12-15  
基线：W12 6000（严格 scratch 谱系，已通过当前全部目标门槛）  
目标：验证“减少 PPO 奖励项、去掉 contact/torque 辅助头、采用官方式运动学奖励”是否能得到更可靠的 WM 和更可泛化的策略。

## 1. 对当前问题的判断

### 1.1 结论

你的判断**方向正确，但表述需要修正**：

> 不是所有 imagined reward 都“完全由难以估计的内容组成”，也不是所有 PPO
> 奖励项都同样难；问题集中在少数依赖 learned auxiliary head 的物理量，
> 以及 19 项奖励对 WM 预测误差的复合放大。

更准确地说：

1. imagination 中除了 action、previous action 和 command 外，所有下一时刻
   奖励量都来自 WM 的预测状态；
2. PPO 19 项奖励中，有 18/19 项至少依赖 WM 预测状态或预测 auxiliary；
   只有 `action_rate_l2` 主要依赖已知的 action 序列；
3. 其中 6 项直接依赖难以预测的接触/力矩辅助量：
   - `feet_contact_without_cmd`
   - `joint_torques_l2`
   - `joint_power`
   - `undesired_contacts`
   - `undesired_base_link_contacts`
   - `contact_forces`
4. W12 用解析 PD 力矩替代了 `joint_torques_l2` 和 `joint_power` 的 learned
   torque head，但 contact-related 项仍然依赖 WM 的 contact force/count head，
   W12 的 `support_contact` shaping 也依赖它；
5. 当前 `reward_aux` 18 维不仅被预测，还被写入下一时刻 `state`，下一步又作为
   WM 输入。接触力和力矩因此进入了 autoregressive feedback loop；接触切换的
   不连续性会在 32 步 imagination 中复合误差；
6. 官方 SuperMimic 不采用 contact force/torque head。它预测的是
   representation 中的速度增量，再从积分后的运动学状态计算少量 tracking
   奖励，避免在奖励中使用难预测的接触力学量。

因此，“奖励项过多 + contact/torque 不可估计 + WM exploitation”是 W3/W4/W5
高耗能和后期退化的重要原因之一。但 W12 也证明：

> 只要把最关键的能量项改成解析 PD 梯度，并控制辅助误差和学习率，WM 仍然
> 可以学出低耗能策略。

所以下一阶段不是“SuperMimic 不能做”，而是：

> **把奖励限制为 WM 可可靠预测的运动学量和已知 action 量，并从 WM 中移除
> 不需要的接触/力矩辅助头，验证这是否同时改善 WM 预测、策略质量和泛化性。**

## 2. 现有 W12 的直接证据

### 2.1 辅助头误差

W12 `train_log.csv` 的 WM 分组误差：

| WM 分组 | W3 5k | W12 6k | 说明 |
|---|---:|---:|---|
| base lin vel RMSE | 0.05085 | 0.04070 | 速度预测可用 |
| base ang vel RMSE | 0.17835 | 0.13450 | 较高但可降 |
| gravity RMSE | 0.00812 | 0.00462 | 姿态预测较好 |
| joint pos RMSE | 0.02767 | 0.01808 | 积分后可接受 |
| joint vel RMSE | 1.14046 | 0.98867 | 仍较大 |
| body height RMSE | 0.00537 | 0.00194 | 较好 |
| leg torque RMSE | **5.156 N·m** | **4.235 N·m** | 实测腿力矩 RMS 约 6.36 N·m |
| wheel contact force RMSE | **62.36 N** | **47.21 N** | 典型轮力约 56–92 N |
| contact count error | 0.01869 | 0.01443 | 均值小但瞬时切换会错 |

腿力矩 RMSE 约为实测 RMS 的 `66%`，轮接触力 RMSE 约为典型轮力的
`50–65%`。这些误差在 reward 中不是简单加性噪声，而会改变：

```text
contact 项的上下排序
support contact 的梯度方向
torque/power 的局部最优
32 步闭环 imagination 的状态分布
```

### 2.2 为什么 19 项 PPO 奖励会放大问题

PPO 19 项中有大量相关、相互竞争的惩罚：

```text
hip/thigh/calf 三个姿态项
joint_mirror
action_rate
joint_torques_l2
joint_acc_l2
joint_acc_wheel_l2
joint_power
joint_pos_limits
undesired_contacts
undesired_base_link_contacts
contact_forces
feet_contact_without_cmd
stand_still_vel
stand_still_wheel_vel
```

它们并非全部独立。很多项只是对同一个动作分布的不同二阶矩或不同接触事件
重复惩罚。结果不是“信息更丰富”，而是：

1. 奖励 misspecification 增加；
2. actor 可以寻找某些项的 WM 偏差方向；
3. 某个 reward 项的错误梯度可以抵消其他项的正确梯度；
4. auxiliary head 的误差同时影响 reward 和下一状态；
5. 奖励权重需要联动调参，难以区分“策略变差”与“WM 偏差”。

### 2.3 W12 已经证明的部分

W12 的解析 PD 修改是有效的：

```text
tau = Kp * (action_scale * action - q_rel) - Kd * qdot
```

它把 `joint_torques_l2` 和 `joint_power` 的梯度从 learned torque head
移到了物理控制律上，最终把 work/m 从 219 降到 79.9。

这说明：

- 不应把所有 WM 预测都视为不可用；
- 应该区分“运动学可积分量”和“接触/力矩辅助量”；
- 对于确实需要优化的能量，解析控制律比 learned torque head 可靠。

## 3. 下一阶段的核心改动

## 3.1 奖励 profile

保留旧 `ppo19` profile，新增两个最小化 profile，不直接覆盖现有结果。

### Profile A：`official_velocity_minimal`

只使用少量、全部可由积分后的运动学状态或已知 action 计算的项：

```text
1. track_lin_vel_xy_exp
   Gaussian 速度跟踪，2.0 * dt

2. track_ang_vel_z_exp
   Gaussian yaw-rate 跟踪，1.0 * dt

3. body_upright_exp
   目标 pitch=0, roll=0 的 Gaussian 姿态项
   建议初始权重 0.1–0.2 * dt

4. body_height_exp
   目标 height=0.4466 的 Gaussian 高度项
   建议初始权重 0.05–0.1 * dt

5. action_rate_l2
   官方式 action delta 惩罚
   初始使用当前 PPO 的 -0.01 * dt
   另做 -0.1 * dt 的官方强度消融

6. soft_joint_limit
   预测 leg q 相对软限位的 overrun 惩罚
   初始使用官方 -2.0 * dt
```

不包含：

```text
contact force / contact count
leg torque
joint power
joint acceleration
undesired contacts
base contacts
standstill 专属项
hip/thigh/calf 单独姿态惩罚
joint mirror
```

这 6 项都来自：

- predicted base linear/angular velocity；
- integrated gravity / body height；
- integrated joint positions；
- known current/previous action。

它们不需要 learned contact/torque head。

### Profile B：`official_velocity_energy`

在 Profile A 上只增加**一个**物理一致的解析能量项：

```text
leg_abs_mechanical_power =
    -lambda * sum_j |tau_j * qdot_j| * dt

tau_j =
    250 * (action_scale_j * action_j - q_rel_j) - 6 * qdot_j
```

建议 `lambda = 1e-3`（等效于 W12 的 `joint_power` 原始权重乘 50）。
这里不增加 learned torque 或 contact head。

这个 profile 专门验证：

> 去掉了 contact/torque 辅助头以后，单个解析机械功率项是否仍足以维持
> 低耗能行为。

如果 Profile A 已经满足 work/m，则 Profile B 作为能量权重剂量对照，不应
默认把它当作更好。

## 3.2 去掉 reward auxiliary head

新的最小化 profile 使用：

```text
state_dim = 58 physical
reward_aux_dim = 0
```

也就是说，最小化 WM 不再输入、输出或预测：

```text
12 leg applied torques
4 wheel contact forces
2 contact counts
```

原因：

1. contact/torque 是连续动力学和接触求解器的输出，不是 compact state 中
   可唯一反演的状态；
2. 它们的误差远大于核心速度/姿态误差；
3. 把它们反馈进下一时刻 state 会造成误差自回归；
4. 下一阶段 target policy 的奖励不需要它们；
5. evaluator 仍然从真实 Isaac 读取 contact/torque，评估口径不变。

注意：这不是删除评估指标，而是删除**训练时 WM 对接触/力矩的预测依赖**。
每轮评估仍报告：

```text
原始 19 项 real reward
contact
work/m
pitch std
action diff
视频
```

## 3.3 精简 WM 输入和输出

最小化 WM 的输入从当前 175 维缩减为官方式动力学输入：

```text
58-D physical state
+ 16-D current action (proc 后归一化)
+ 54-D simulator context
= 128 维
```

其中 54-D simulator context 直接使用 privileged environment parameters：

```text
base payload
base COM
end-effector payload
foot friction
link friction
joint stiffness/damping gain scale
```

明确不输入：

```text
velocity command
body pose command
EE goal
previous action
reward auxiliary state
```

原因：

- 物理动力学不依赖期望速度命令；
- command、EE goal、body pose 是任务输入，不应进入物理 dynamics；
- previous action 已经通过当前状态和历史/动作项提供信息，官方
  `Dynamics` 不使用独立 prev_action 输入；
- 当前 67-D context 中前 13 维是 task goal，加入 WM 会制造伪相关并降低
  对不同命令/任务的泛化。

输出从 40 维缩减为核心 22 维：

```text
Δbase_lin_vel          3
Δbase_ang_vel          3
Δ12 leg joint velocity 12
Δ4 wheel velocity      4
合计                   22
```

继续用与官方一致的积分方式：

- leg q 从 leg qdot 积分；
- gravity 从角速度积分并归一化；
- body height 从 z 线速度积分；
- arm/gripper 保持冻结；
- wheel position 保持零/冻结。

后续可选消融：

```text
core30：预测全部 24 个 joint velocity（更接近官方 GenCoordRepresentation）
```

但第一轮先使用 22 维，避免叠加两个变量。

## 4. 需要补充考虑的其他问题

### 4.1 Reward 时间尺度

所有项必须统一使用 `dt=0.02` 和同一 per-step 尺度。当前 PPO 权重、
官方 `tracking_reward` 权重和 `joint_power` 权重不能直接混用；必须在真实
轨迹上统计每项：

```text
mean magnitude
variance
对总 reward 的贡献
对 actor gradient 的贡献
```

建议先做离线 reward audit，再决定幂次/权重。

### 4.2 奖励项之间必须有层次

建议优先级：

```text
速度跟踪 > 姿态/高度 > action rate > joint limit > 能量（Profile B）
```

如果 contact/torque 全部删除后 work/m 上升，不要立刻把 19 项加回来。
应先检查：

- Profile A 是否出现明显抬轮；
- pitch/height 是否出现异常；
- 是否需要只增加一个解析功率项；
- 是否需要通过姿态/高度目标促使多轮接地；
- 是否需要改变 action scale/filter，而不是增加难估计 reward。

### 4.3 WM 训练目标和终止

仍保留官方式：

```text
WM 训练：8 步 rollout supervised loss
policy：32 步 imagination + critic bootstrap
终止：predicted gravity/height 的 soft termination
```

终止概率由可积分的姿态/高度计算，不使用 contact/torque 辅助头。
不要使用 learned termination scalar head。

### 4.4 Actor 不能泄露 privileged

最小化 WM 可以接收 54-D simulator context，但部署 actor 仍只能使用：

```text
compact49 observation + history5 + command goal
```

evaluator 必须确认 actor 输入中没有 privileged、contact force 或 WM 预测
torque。

### 4.5 训练分布和评估分布

不能只看训练 reward：

- 训练命令分布保持现有配置，但评估必须覆盖 18 条固定命令；
- 增加未参与调试的命令/连续命令切换；
- 至少做 seed 42/43/44 评估；
- 通过后再做 rough terrain、外力和摩擦/质量扰动测试；
- 当前 5k 训练只有一个模型 seed，不能把 evaluator seed 方差当作训练
  seed 泛化性。

### 4.6 官方式 WM 的 physics context 仍需 DR

精简 context 不能等同于删除 domain randomization。WM 应继续接收：

- 摩擦；
- base/EE payload；
- COM；
- actuator gain scale；
- 轮/连杆接触参数中可获得的动态量。

如果去掉这些，WM 会重新变成无上下文的光滑模型，反而更容易被 actor
利用。

### 4.7 解析力矩的 DR 和饱和

当前 `Kp=250, Kd=6` 是标称值，没有考虑：

- 每个环境的 actuator gain 随机化；
- effort limit；
- 实际 PD delay/子步执行。

下一阶段如果保留解析功率项，需要：

1. 使用环境实际 gain scale（能从 privileged/actuator context 得到时）；
2. 记录解析预测与真实 applied torque 的误差；
3. 对饱和力矩做显式 clip 或把该项降级为 diagnostic，而不是默认真实梯度。

## 5. 实验矩阵

### Phase 0：零训练诊断

在编写任何训练脚本前完成：

1. 从 W12 6000 和 W3 5k 的真实轨迹中计算 WM 各分组 RMSE；
2. 将 19 项 reward 按“已知 action / 可积分 kinematic / learned aux”分类；
3. 统计每项真实 reward 的均值、方差和与总 reward 的相关系数；
4. 在真实轨迹上模拟 Profile A/B，检查：
   - Profile A 与原始 19 项排序是否一致；
   - Profile B 的功率项是否与 work/m 目标方向一致；
   - 是否存在零命令、低速或转向命令下的尺度异常；
5. 记录当前 W12 的接触力/力矩误差，作为减少奖励项前的基线。

### W13-A：`official_velocity_minimal`

```text
reward profile = official_velocity_minimal
reward_aux_dim = 0
WM input = 58 physical + 16 action + 54 sim_context
WM output = 22 core deltas
scratch = true
envs = 4096
seed = 42
iterations = 5000
horizon = 32
wm_window = 8
official proprio noise = on
projection = smooth
filter = leg 0.7 / wheel 0.5（可先沿用，另做关闭消融）
```

验收：

- 2k：WM 无 NaN，core RMSE 不差于 W3/W12；
- 5k：原 19 项 real reward、18 命令 MAE、contact、work/m、pitch、视频全部记录；
- 如果 tracking/姿态/fall 通过而 work/m 仍高，说明需要保留一个解析功率项；
- 如果 contact<2，先分析接触缺失，不恢复 contact head。

### W13-B：`official_velocity_energy`

只在 W13-A 出现“tracking/姿态可行但 work/m>100”时运行：

```text
Profile A 的 6 项
+ 单个解析 leg_abs_mechanical_power 项
lambda = 1e-3
```

若 W13-A 已经满足 work/m<=100，Profile B 作为剂量对照，不默认替代 A。

### W13-C：官方接口消融

仅在 W13-A/B 至少有一个短程成功时运行：

```text
A 的 reduced reward
WM context = 54 privileged only
无 prev_action 输入
可选 core30（全部 24 joint velocity）
```

这一组用来区分：

- 奖励减少带来的收益；
- WM 输入去掉 command/body_pose/EE goal 带来的收益；
- prev_action 或无 aux 状态带来的收益。

### 多 seed 与延长

只有 W13-A 或 W13-B 通过 5k 的全部门槛后，才：

1. 运行 seed43/44；
2. 继续到 10k；
3. 做 rough terrain、外力、摩擦/质量分布、未见命令测试；
4. 再决定是否回到 W12 的 analytic energy 方案。

## 6. 下一步主门槛

训练目标改了，所以**不能用训练日志里的 reward 替代验收**。每个候选
checkpoint 都必须使用原始 19 项 real evaluator：

```text
fall = 0
18-command MAE sum <= 0.243
real reward >= 0.040
contact >= 2.0
work/m <= 100
pitch std <= 0.02
video 无单轮枢轴/明显抽搐
```

新增 WM 质量门槛：

```text
核心 RMSE 不高于当前 W12 对照：
base lin vel <= 0.041
gravity <= 0.0047
joint pos <= 0.018
joint vel <= 0.99
body height <= 0.002
```

注意：不同 reward profile 的 WM 核心误差必须在相同评估状态集上比较，不能用
训练随机状态均值直接比较。

## 7. 失败时的诊断顺序

### 情况 A：W13-A tracking 好，但 work/m 高

优先：

1. 检查动作差、pitch、contact、视频；
2. 运行 Profile B（一个解析功率项）；
3. 不要恢复 contact/torque 辅助头。

### 情况 B：W13-A work/m 低，但 contact<2

优先：

1. 检查预测/真实轮高度、姿态和动作模式；
2. 调整 body height/upright 权重；
3. 检查 filter/projection 是否造成轮动作不足；
4. 最后才考虑基于运动学 FK 的 wheel clearance proxy，而不是 learned
   contact force head。

### 情况 C：WM core 误差反而变差

优先：

1. 检查 state/action/context 归一化；
2. 检查 8-step WM loss 权重、学习率和 batch；
3. 检查是否把 command/EE goal 误送入 WM；
4. 比较 58 physical-only 与保留 diagnostic aux 但不进入 reward 的版本。

### 情况 D：5k 后 reward 正常但评估退化

优先：

1. 检查 actor action_rate/低通；
2. 检查 WM exploitation（用真实 WM ranking 诊断脚本）；
3. 降 lr 或增加 checkpoint 密度；
4. 不要直接增加 19 项中的更多项来“压住”问题。

## 8. 预期结果与可证伪假设

### 假设 H1

如果 contact/torque auxiliary 是主要误差源，那么删除 aux 后：

- W13 WM core RMSE 应不高于 W12；
- WM ranking 在 W3/PPO/低耗能轨迹上的排序偏差应减小；
- actor 后期崩坏率应下降。

若 WM core 没有改善，则“auxiliary head 是核心瓶颈”不成立，需要继续查
representation、数据覆盖和 BPTT/训练目标。

### 假设 H2

如果官方式 kinematic reward 足以表达速度任务，那么：

- 4–6 个运动学项可达到 MAE/fall/姿态；
- 只有 work/m 可能仍需一个解析能量项；
- 不应出现“必须恢复 contact force reward 才能稳定”的情形。

若少量运动学项始终无法学会多轮支撑，说明支撑行为需要新的表达，不应简单
认为 19 项奖励都应该恢复。

### 假设 H3

如果 task command 进入 WM 输入是混淆因素，那么改为 54-D simulator context
后：

- 训练 WM 对命令的依赖下降；
- 未见命令/连续命令切换下的误差更稳定；
- actor 的评价仍保持 compact、无 privileged。

## 9. 代码实现清单

下一 session 应新增：

1. `wm_reward_profile` 配置：
   - `ppo19`
   - `official_velocity_minimal`
   - `official_velocity_energy`
2. `wm_input_mode` 配置：
   - `legacy_context_67`
   - `official_dynamics_54`
3. physical-only state 支持：
   - `reward_aux_dim=0`
   - WM core-only 输出
4. 记录的字段：
   - profile 名称；
   - reward 每一项均值/方差；
   - core WM RMSE；
   - 是否使用 aux；
   - 是否使用 prev_action；
   - wm context 维度；
   - analytic power 权重。
5. 单元测试：
   - 最小 reward 不依赖 `reward_aux`；
   - 删除 aux 后 state/output 维度正确；
   - command/body pose/EE goal 不出现在 WM 输入；
   - actor 仍不接收 privileged；
   - Profile A/B 的梯度可反传到 actor；
   - 旧 `ppo19` 行为保持不变。

## 10. 结束语

W12 已经把“如何在这个任务上通过全门槛”走通，但它仍然是 PPO 19 项目标 +
辅助预测 + 强 shaping 的工程解。下一步的真正问题是：

> 把奖励改成少量运动学项后，SuperMimic 的 WM 是否能重新成为一个可靠的
> 可微动力学模型，而不是依赖大量物理辅助头的局部拟合器？

这个实验比继续在 W12 上加 patch 更有解释价值，也更接近官方 SuperMimic
的 representation 和 reward 设计。
