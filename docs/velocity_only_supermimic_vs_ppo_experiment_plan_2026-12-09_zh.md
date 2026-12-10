# 纯速度控制：官方 SuperMimic baseline vs PPO 实验设计

状态：设计已确认，两个独立任务与训练/评测脚本已实现，并通过 8-env smoke。
实验 A 已在 4096 env 上启动，目标 5000 iterations；实验 B 等实验 A 验收后启动。

已确认的关键决策：

- 两个实验都使用 uniform command reset；
- 两个实验都使用 uniform replay-state sampling，不启用 low-return sampling；
- 纯速度 PPO 使用 5 帧 MLP history encoder；
- PPO 保留当前 PPORoA 实现；
- SuperMimic 训练到 5k 时必须先做中途验收，再决定是否继续；
- 纯速度 PPO 至少训练 5000 iterations。

## 1. 实验目标

增加两个完全独立的新任务：

1. **官方 SuperMimic 训练循环 baseline**
   - 使用当前 AS2W-PiperX 环境和 PPO-aligned reward；
   - 移除 WM-only warmup、teacher、BC、EMA、action noise；
   - WM 与 policy 从第一次正式更新开始交替训练。

2. **纯速度 PPO baseline**
   - 保留当前 PPORoA 实现；
   - 去掉 body height/pitch/roll 控制；
   - 输入裁剪到与 SuperMimic 速度实验相同的可观测信息；
   - 至少训练 5000 iterations。

两个实验用于比较达到相同 reward 或相近速度性能所需的：

- environment steps；
- wall-clock time；
- 最终固定命令误差；
- 动作风格和接触统计。

不要求在同一 iteration 或同一 env-step 上比较最终性能。

正式执行顺序固定为：

1. 先训练并验收实验 A 的 2k/5k checkpoint；
2. 根据 5k 中途验收决定实验 A 停止、继续到 10k，或继续到 20k；
3. 最后训练实验 B 的 PPO，至少 5000 iterations；
4. 两个实验都完成后按 steps-to-target 和 wall-clock-to-target 汇总。

## 2. 已确认的共同实验条件

### 2.1 环境

```text
robot = AS2W-PiperX HeadMount H85D435
num_envs = 4096
physics_dt = 0.005 s
decimation = 4
control_dt = 0.02 s
episode_length = 20 s
```

### 2.2 动作

```text
12 leg joint position targets
+ 4 wheel velocity targets
= 16 actions
```

机械臂固定默认姿态，不参与策略动作。

### 2.3 速度命令

```text
[vx, vy, wz]
vx, vy, wz in [-1, 1]
```

命令混合：

```text
10% zero
40% pure vx
10% pure vy
20% pure wz
20% uniform 3D
```

命令重采样周期与当前 scratch 3D 实验一致：

```text
8-12 s
```

### 2.4 Randomization

两个新任务继承同一个速度-only环境配置，因此固定使用相同的：

- friction randomization；
- base mass / inertia / COM randomization；
- actuator gain randomization；
- reset joint noise；
- x/y/yaw reset；
- no initial velocity；
- no push；
- no external force/torque。

### 2.5 Reward

共同 reward 基于当前 PPO-aligned 22 项 reward，但根据要求删除三项 body pose
tracking：

```text
body_height_tracking
body_pitch_tracking
body_roll_tracking
```

保留 19 项：

```text
is_terminated
track_lin_vel_xy_exp
track_ang_vel_z_exp
feet_contact_without_cmd
stand_still_vel
stand_still_wheel_vel
hip_joint_pos_penalty
thigh_joint_pos_penalty
calf_joint_pos_penalty
joint_mirror
action_rate_l2
joint_torques_l2
joint_acc_l2
joint_acc_wheel_l2
joint_power
joint_pos_limits
undesired_contacts
undesired_base_link_contacts
contact_forces
```

body pose command 仍作为内部常量存在，用于 joint-position penalty 的
“默认姿态/非默认姿态”门控，但不再作为 actor 控制目标，也不计算 height/pitch/roll
tracking reward。

## 3. 当前输入差异确认

### 3.1 当前 PPO 输入

现有 H85 PPO：

```text
policy = 83
  ang_vel 3
  + gravity 3
  + velocity_command 3
  + joint_pos 24
  + joint_vel 24
  + previous_action 16
  + ee_goal 7
  + body_pose_cmd 3

history = 10 x 70 = 700
actor input = policy 83 + history latent 32 = 115
critic input = critic 86 + privileged 54 = 140
action = 16
```

### 3.2 当前 SuperMimic 输入

当前 PPO reward 对齐的 scratch 3D：

```text
current_obs = 49
  ang_vel 3
  + gravity 3
  + velocity_command 3
  + leg_pos 12
  + leg_vel 12
  + previous_action 16

history = 5 x 49 = 245
direct goal = 3
HistoryActor input = 49 + 245 + 3 = 297
WM physical state = 76
context = 67
action = 16
```

PPO 和 SuperMimic 当前确实不同：

- PPO 使用 24 关节位置/速度，并包含固定 EE 与 body pose 输入；
- SuperMimic 只保留 12 个腿位置/速度，不包含机械臂/轮位置；
- PPO 使用 10 帧 TCN history；
- SuperMimic 使用 5 帧直接 flatten history；
- SuperMimic 另有显式 direct velocity goal。

### 3.3 实验共同输入（已实现）

两个实验共享以下环境观测函数：

```text
current policy obs = 49
  ang_vel * 0.25 (3)
  + projected_gravity (3)
  + velocity_command (3)
  + leg_pos (12)
  + leg_vel * 0.05 (12)
  + previous_action (16)
```

历史每一帧为：

```text
raw ang_vel (3)
  + projected_gravity (3)
  + leg_pos (12)
  + raw leg_vel (12)
  + previous_action (16)
  + that frame's velocity_command (3)
= 49
```

历史顺序与 SuperMimic `history_step_from_state()` 一致，而不是简单复制当前策略
观测。两实验都不对 compact observation 加观测噪声。

## 4. 新任务设计

### 4.1 共享速度-only环境

新增：

```text
AS2WPiperXVelocityOnlyPPOEnvCfg
```

放在新目录，不改原任务：

```text
tasks/manager_based/locomotion/velocity/config/wheeled/
  as2w_piperx_velocity_only/
```

继承：

```text
AS2WPiperXH85D435AttitudeEnvCfg
```

只在子类中覆盖：

- body pose 固定默认高度/pitch/roll；
- body pose 不再重采样；
- EE goal 固定默认目标；
- command mix 固定；
- 删除三项 body pose tracking reward；
- 增加共享的 compact observation/history/goal group。

原 SuperMimic 3D、H85 PPO attitude 和原 PPO play 配置都不修改。

### 4.2 实验 A：官方 SuperMimic 风格 baseline

新任务：

```text
Supermimic-AS2W-PiperX-VelocityOnly-Official-v0
```

训练脚本：

```text
scripts/reinforcement_learning/supermimic/
  train_velocity_only_official_supermimic.sh
```

配置：

```text
--ppo_reward_alignment
--exclude_body_pose_reward
--wm_only_iters 0
--wm_window 8
--wm_batches 10
--wm_batch 2048
--wm_hidden 1024,1024,1024
--wm_activation gelu
--wm_structured
--horizon 32
--pi_batch 4096
--policy_update_interval 1
--lr 2e-4
--actor_lr_scale 1.0
--policy_ema 0
--action_noise 0
--action_limit 100
--history_length 5
--goal_mode body_velocity
--goal_length 1
--utd 2
```

trainer 已增加常量学习率模式：

```text
--lr_schedule constant
```

默认仍保持原 cosine schedule，只有新任务使用 constant。

checkpoint：

```text
2k / 5k / 10k / 20k
```

训练到 5k 后暂停并执行中途验收。满足以下任一条件时停止：

- **完全崩溃**：
  - 出现 NaN / Inf loss 或参数；
  - 固定命令 fall rate 明显高于随机初始化阶段；
  - 三个速度轴均失去控制，固定命令 reward 低于 random-policy 基线；
- **训练平台期**：
  - 5k 相对 2k 的固定命令 real reward 提升小于 2%；
  - 三个速度轴的 `vx+vy+wz` 平均绝对误差总和提升小于 3%；
  - 动作幅值、fall rate 或 reward 分项没有改善，且至少一个主要指标退化。

如果 5k 没有崩溃且仍有明确提升，则继续到 10k，并在相同条件下再次检查是否续跑到
20k。不能只根据训练内 reward 决定停止，必须使用固定命令验收。

### 4.3 实验 B：速度-only PPO

新任务：

```text
PPO-AS2W-PiperX-VelocityOnly-v0
PPO-AS2W-PiperX-VelocityOnly-play-v0
```

训练入口继续使用：

```text
scripts/reinforcement_learning/rsl_rl/train.py
```

PPO observation：

| 组 | 维度 | 内容 |
|---|---:|---|
| `policy_compact` | 49 | SuperMimic compact current |
| `velocity_goal` | 3 | direct `[vx,vy,wz]` |
| `history` | 5 x 49 = 245 | per-frame command history |
| `critic_compact` | 52 | base_lin_vel 3 + policy_compact 49 |
| `privileged` | 54 | same privileged env params |

`obs_groups`：

```python
{
    "policy": ["policy_compact", "velocity_goal"],
    "critic": ["critic_compact", "velocity_goal", "privileged"],
    "history": ["history"],
    "privileged": ["privileged"],
}
```

这样 actor 可获得的信息为：

```text
current 49
+ direct goal 3
+ past 5 x 49
```

与 SuperMimic actor 的信息集合一致。

网络差异：

- SuperMimic：49+245+3 直接 flatten 后送入 MLP；
- PPO：policy 52 与 history latent 送入 actor。

已确认 PPO 使用：

```text
history_encoder_type = "mlp"
history_encoder_mlp_hidden_dims = (256, 128)
latent_dim = 32
```

当前 TCN 默认卷积核 `(4,3,2)` 不适用于长度5；如果保留 TCN，需要另设较短 kernel，
会额外改变 PPO 网络结构。

PPO runner：

```text
class_name = OnPolicyRunnerHis
policy.class_name = ActorCriticHistory
algorithm.class_name = PPORoA
num_steps_per_env = 24
num_envs = 4096
history_length = 5
actor_hidden_dims = 512,256,128
critic_hidden_dims = 512,256,128
latent_dim = 32
clip_actions = 100
```

PPO 网络实测维度：

```text
Actor Linear      : 84 -> 512
Critic Linear     : 109 -> 512
History MLP       : 245 -> 256 -> 128 -> 32
Privileged encoder: 54 -> 128 -> 64 -> 32
```

`clip_actions=100`。为隔离算法差异，实验 A 也使用 `action_limit=100`，而不是旧
SuperMimic scratch 实验的 3。

从随机初始化开始，不 resume 原 PPO teacher。

至少训练：

```text
5000 iterations
```

checkpoint：

```text
500 / 1000 / 2000 / 5000
```

按当前本机吞吐估算，5000 PPO iterations：

```text
5000 x 4096 x 24 = 491,520,000 env steps
预计约 10 h
```

如果 5000 iter 后指标仍显著提升，再单独决定是否延长到 10k/20k。

## 5. 效率对比方法

不要求相同 iteration 或相同 env steps 下比较最终性能。

两个任务都输出训练曲线：

- wall-clock；
- environment steps；
- real reward；
- episode return；
- velocity tracking error；
- fall/timeout rate；
- action magnitude；
- contact metrics。

定义“达到目标性能”：

1. 三个 eval seed、固定命令全部零摔倒；
2. vx/vy/wz 误差达到同一阈值；
3. real reward 达到同一阈值；
4. 若速度和reward近似，再比较动作风格。

报告：

- steps-to-target；
- wall-clock-to-target；
- 最终 checkpoint 性能；
- 达到相近性能时的 total env steps；
- 达到相近性能时的 total wall time。

## 6. 固定评测

两个任务使用同一个统一 evaluator：

```text
pure vx: -1, -0.5, +0.5, +1
pure vy: -1, -0.5, +0.5, +1
pure wz: -1, -0.5, +0.5, +1
6 combined commands
= 18 commands
```

每条 20 秒，3 个 seed。

指标：

- vx/vy/wz mean and absolute error；
- real reward 及 reward components；
- fall/timeout/survival；
- body height；
- leg action abs/std；
- wheel action abs/std；
- 四轮动作符号一致性；
- 每步平均轮接触数；
- 轮心相对高度；
- 轮速估计与机身速度误差；
- WM 8-step RMSE（仅 SuperMimic）。

## 7. 代码修改清单

已新增：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/
  config/wheeled/as2w_piperx_velocity_only/
    __init__.py
    observations.py
    env_cfg.py
    rewards.py
    agents/
      __init__.py
      ppo_cfg.py

scripts/reinforcement_learning/supermimic/
  train_velocity_only_official_supermimic.sh
  eval_velocity_only_supermimic.sh

scripts/reinforcement_learning/rsl_rl/
  train_velocity_only_ppo.sh
  eval_velocity_only_ppo.sh
```

已复用：

```text
H85D435AttitudeEnvCfg、SCENE、ACTION、TERMINATION 和 EVENT 配置
PPO reward auxiliary state
现有 PPORoA / ActorCriticHistory
现有 fixed-command evaluator
```

原任务文件不修改，只新增独立任务注册。

## 8. 已确认决策

### Q1. Uniform command/replay reset

官方 SuperMimic 使用基于 motion-clip return 的 reset sampling。当前是直接速度命令，
没有 motion-clip bins。

最终决定：

- 两个实验都使用 uniform command reset；
- 不实现一个仅为本实验定制、但不属于官方 motion 数据的 return bin sampler；
- 在结果中明确这是与官方 motion task 的剩余差异。

### Q2. 小 history PPO 编码器

5 x 49 history 无法使用当前 `(4,3,2)` TCN。

最终决定：

- PPO 改用 MLP history encoder `(256,128) -> latent32`；
- 保持 history 输入量与 SuperMimic 一致；
- 在文档中承认网络编码方式仍不同。

### Q3. PPO 算法

最终决定保留当前 PPORoA：

- 与仓库现有 PPO 实现一致；
- 保留 history/privileged adaptation 和 teacher reconstruction regularization；
- 只去掉 body pose command/observation。

### Q4. SuperMimic 5k 中途验收

实验 A 默认先训练到 5000 iterations，并保留 2k 和 5k checkpoint。不能只看
训练内 reward，必须对 2k/5k 使用相同固定命令 evaluator。

满足任一条件即停止，不再续跑到 10k：

- 出现 NaN/Inf、参数崩溃或世界模型/actor 完全失稳；
- 固定命令 fall rate 明显高于 2k；
- 三轴均失去控制；
- 5k 相对 2k 的 real reward 提升 `< 2%`；
- 三轴平均绝对误差总和改善 `< 3%`；
- 动作幅值、fall rate、reward 分项均无改善且至少一个主要指标退化。

只有在 5k 未崩溃且仍有明确提升时，才从 5k resume 到 10k；10k 后使用同一门槛决定
是否继续到 20k。

## 9. 实现与 smoke 验收

新增任务：

```text
PPO-AS2W-PiperX-VelocityOnly-v0
PPO-AS2W-PiperX-VelocityOnly-play-v0
Supermimic-AS2W-PiperX-VelocityOnly-Official-v0
Supermimic-AS2W-PiperX-VelocityOnly-Official-play-v0
```

正式训练命令：

```bash
docker exec isaaclab230-dev bash -lc \
  'cd /workspace/loco-manip-unified-rl-agent && \
   scripts/reinforcement_learning/supermimic/train_velocity_only_official_supermimic.sh'
```

当前实验 A run：

```text
logs/supermimic_velocity_only/official_velocity_only_s42/
```

实验 A 训练完后固定命令验收：

```bash
docker exec isaaclab230-dev bash -lc \
  'cd /workspace/loco-manip-unified-rl-agent && \
   scripts/reinforcement_learning/supermimic/eval_velocity_only_supermimic.sh \
   logs/supermimic_velocity_only/official_velocity_only_s42/checkpoints/checkpoint_00005000.pt'
```

实验 B 正式训练：

```bash
docker exec isaaclab230-dev bash -lc \
  'cd /workspace/loco-manip-unified-rl-agent && \
   scripts/reinforcement_learning/rsl_rl/train_velocity_only_ppo.sh'
```

已完成 8-env smoke：

- SuperMimic 的 state/WM 为 76（58 物理 + 18 reward auxiliary）；
- actor layout 为 current49 + history5×49 + goal3；
- PPO observation 组为 49 / 3 / 245 / 52 / 54；
- PPO actor/critic 输入为 84 / 109，action 为 16；
- 两个任务的 RewardManager 都只有相同的 19 项；
- SuperMimic checkpoint 正确记录 `lr_schedule=constant` 和
  `include_body_pose_tracking=false`；
- `tests/supermimic/test_core.py`：31 passed。

与官方 SuperMimic 的剩余差异：

- 平台为 Isaac Lab/PhysX，而不是 mjlab/MuJoCo Warp；
- 任务是直接速度命令，不是 motion clip；
- 使用 1024×3 WM，而非官方 2048×3、BF16、Muon/compile/CUDA graph；
- 没有 return-based motion-clip reset sampler；
- PPO 保持仓库的 PPORoA，而不是 vanilla PPO。
