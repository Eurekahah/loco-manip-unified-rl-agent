# 下一个 Session Prompt：AS2W-PiperX SuperMimic 5D body command

> 历史状态（2026-12-08）：S4 Body5D 已执行并判定失败。当前任务与实验代码
> 已移除，仅保留
> [`S4 失败记录`](supermimic_scratch_s4_body5d_2026-12-07_zh.md) 和
> [`步态诊断`](supermimic_body5d_velocity_gait_diagnosis_2026-12-07_zh.md)。
> 下文是原始实施计划，不应在未解决轮地接触、四轮一致性和联合姿态边界前
> 直接重复。

你在 `/home/zyp/loco-manip-unified-rl-agent` 继续 AS2W-PiperX 的
SuperMimic scratch 训练。先完整阅读：

```text
docs/supermimic_scratch_lessons_2026-12-06_zh.md
docs/supermimic_scratch_master_2026-12-06_zh.md
docs/supermimic_scratch_s2_3d_2026-12-06_zh.md
```

## 分支与基线

- 当前分支：`codex/as2w-piperx-supermimic-scratch`
- 代码基线：启动时的当前分支 HEAD；功能基线为 `95f6245`
- 不修改 E3/E5 warm-start 路线，不加载 PPO/BC/teacher；
- 不自动 push、merge 或修改 `main`；
- 新实验使用独立 task、log 和 checkpoint。

当前最佳 balanced 速度策略：

```text
checkpoints/supermimic_scratch/s2_3d/best_balanced_iter5000.pt
```

它已经证明三维 `[vx,vy,wz]`、三 seed 20 秒测试全部零摔倒。当前控制的
command 只有速度三项；body height/pitch/roll 和 EE target 都是固定的。

## 本 Session 目标

把 actor 的可控命令从：

```text
[vx, vy, wz]
```

扩展到：

```text
[vx, vy, wz, height, pitch]
```

约束：

- `roll=0`；
- arm 和 EE 继续固定，不在本 Session 控制；
- 不在本 Session 同时改 WM 架构、Muon、BF16 或 learned contact；
- 先证明 5D body command 可从随机初始化学习。

## S4 观测与 goal 契约

新增独立 task，例如：

```text
Supermimic-AS2W-PiperX-Scratch-Body5D-v0
```

新增 direct command goal mode，例如 `body_pose_command`，维度为5。

新的 compact actor 输入应为：

```text
current = 51
[ang_vel 3, gravity 3, command 5, leg_pos 12,
 leg_vel 12, previous_action 16]

history = 5 × 51
[ang_vel 3, gravity 3, leg_pos 12, leg_vel 12,
 previous_action 16, command 5]
```

要求：

- base_velocity command 提供 `[vx,vy,wz]`；
- body_pose command 提供 `[height,pitch,roll]`；
- compact command 取 `body_pose[0:2]`，不包含 roll；
- command 的物理单位和输入顺序写入 checkpoint/actor layout；
- history 每帧保存自己的 command；
- old S1/S2 checkpoint 仍按3维 command 读取，不回退兼容性；
- 新 5D task 与旧3D task 完全独立。

不要直接 resume S2 actor：输入和 goal 维度已改变。主证据必须是新的随机初始化
5D run。若后续实现部分 warm-start，只能作为加速实验，不能替代 scratch 主结果。

## Environment

在现有 scratch easy reset 上增加 body command：

```text
vx ∈ [-1,1]
vy ∈ [-1,1]
wz ∈ [-1,1]
height：先使用包含默认站高的保守区间，例如 [0.40,0.45] m
pitch：先使用 [-0.15,0.15] rad
roll = 0
```

保持：

- x/y/yaw reset；
- roll/pitch reset = 0；
- initial velocity = 0；
- 无外力、无 push；
- arm/EE target 固定；
- curriculum 暂时固定，不在训练中动态放难度。

第一轮不要直接加入 roll；height/pitch 稳定后再独立扩展。

## Reward 对齐

当前真实任务有：

```text
track_lin_vel_xy_exp
track_ang_vel_z_exp
body_height_tracking
body_pitch_tracking
```

H85 任务没有 `upward`。

因此 WM imagined reward 必须：

- 保留 `upward=0`；
- 增加 height tracking；
- 增加 pitch tracking；
- 使用 `body_pose command` 的目标值；
- pitch 可从 compact gravity 推导，但必须和真实环境的 pitch 量纲、符号一致；
- 新增 reward 项不能改变已有权重，先按真实任务中对应权重实现。

必须测试 reward 分项，不能只比较总 reward。

## 机械臂 IK 约束

当前 `ee_ik` 是 0 维 policy action，arm target 来自固定 `ee_pose` command。
它不是完全不可观测，但 arm 执行不是 actor 联合动作，会给 WM 引入外生动态。

本 Session：

1. 保持 EE target 固定；
2. 先把 arm 对 WM 的干扰控制在固定、可重复的实验条件；
3. 可选单独 smoke 比较固定 IK target 与 HoldJointPosition 固定 arm；
4. 不把 EE/arm action 混入 5D body command 主实验。

不要因为一次差异就把 WM loss 高归因于 IK；需单独对照。

## 训练起点

沿用 scratch S2 的有效 recipe：

```text
4096 envs
direct goal_length=1
history_length=5
horizon=32
utd=2
wm_window=8
wm_batches=8
wm_batch=2048
wm_hidden=1024,1024,1024
wm_structured=true
wm_activation=gelu
wm_only_iters=1000
policy_update_interval=1
actor_lr_scale=0.5
action_noise=0.25–0.30
policy_ema=0.995
pi_batch=2048
require_scratch=true
无 teacher/BC/DAgger/anchor/resume
```

新结果首轮至少跑到 10k；保存 5k/10k/20k。

## Command 采样

第一轮可采用：

```text
10% zero velocity + standing pose
30% pure vx
10% pure vy
15% pure yaw
15% pure height/pitch
20% full 5D uniform
```

若直接5D混合表现不稳，不改 WM；先建立独立可回退的小阶段：

1. zero velocity + height/pitch only；
2. pure vx + height/pitch；
3. full 5D。

每个阶段独立 log/checkpoint，不覆盖前一阶段。

## Evaluator 必须扩展

固定命令 evaluator 新增：

```text
--height_commands
--pitch_commands
```

输出：

- vx/vy/wz 均值和绝对误差；
- body height 均值和绝对误差；
- body pitch 均值和绝对误差；
- roll 漂移；
- fall/timeout rate；
- 20 秒 survival；
- action magnitude；
- reward 分项。

评测矩阵至少包括：

```text
pure vx ±
pure vy ±
pure yaw ±
height low/high
pitch ±
速度 + height/pitch 组合
全部 zero command
```

所有固定命令跑 1000 steps（20 s），至少 seed 42/43/44。

## 成功线

5D balanced checkpoint 必须同时满足：

- 10k 预算内；
- pure vx 不相对 S2 明显退化；
- height 固定指令的稳态误差显著下降；
- pitch ±0.15 rad 能稳定跟踪；
- 组合速度 + height/pitch 20 s 零摔倒；
- 多 seed 可复现；
- actor 实际持续更新；
- WM 8-step RMSE 不出现持续发散。

首轮成功标准可以低于速度 S2：

```text
height 误差 < 0.03 m
pitch 误差 < 0.08 rad
20 秒零摔倒
```

先达到稳定和方向正确，再提高精度。

## 若失败

按以下顺序定位，不叠加 teacher/anchor：

1. command 进入 actor state/history 的映射错误；
2. height/pitch goal 单位或符号错误；
3. 真实与 imagined height/pitch reward 不一致；
4. 姿态命令范围过难；
5. actor 探索不足；
6. WM 对 pitch/arm 外生响应的误差；
7. 最后才改 WM 架构。

保留每阶段配置和失败原因，便于后续减少重复修改。

## 下一阶段预留：EE 由模型控制

本 Session 只做设计评审，不把 EE 控制并入主训练。

后续 EE 方向应选一种明确接口：

### A. IK target 仍是 command，actor 控制 arm joint actions

- EE pose target 进入 goal/observation；
- actor action 从16维扩展到22维：12腿+4轮+6 arm joint；
- gripper 暂固定；
- 必须新增 EE 位置/姿态 tracking reward；
- history 的 previous_action 同步扩展；
- WM action dim、action scaling、history 和 evaluator 全部同步；
- rollout/play 时不再使用 CommandDrivenIK 覆盖 actor 的 arm action。

推荐优先采用 A。

### B. actor 直接输出 EE delta action

- actor 输出 EE 位姿 delta；
- 经 IK 转成 arm joint target；
- 仍需把 IK 映射和 arm action 状态写入 WM/历史；
- action semantics 与仿真执行链更复杂，暂不作为第一选择。

在进入 EE 阶段前，必须先完成：

- 5D body command；
- 固定 arm 对照；
- 显式 EE tracking reward；
- arm action layout；
- 16→22维 action 的 checked mapping；
- 确定部署接口是 joint target 还是 EE delta。

如果没有完成这些前置条件，不要直接把 EE 加入主模型并声称 WM-RL 学到全身
移动操作。

## 最终交付

本 Session 结束至少交付：

- 新的 5D task 和训练/eval 脚本；
- 5k/10k checkpoint；
- scratch 审计；
- 固定 height/pitch 和 5D combined 多 seed 结果；
- 至少一条 height 和一条 pitch play MP4；
- 更新经验文档中的成功/失败条目；
- 给出下一步 EE 接口的最终选择建议。
