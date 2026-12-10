# AS2W-PiperX SuperMimic 复现总览（2026-12-08）

本文汇总当前 AS2W-PiperX 上的 SuperMimic 复现思路、计算链路、与官方实现的
差异、模型性能以及训练效率估算。

结论先行：

- 当前复现的是 SuperMimic 的**可微世界模型 + imagined rollout + 策略 BPTT**
  核心范式，不是官网 G1 人形 motion-tracking benchmark 的逐项复刻。
- Warm-start 路线 E3/E5 的命令精度最好，但使用了 PPO/BC actor 热启动，不能作为
  from-scratch 证据。
- 严格 scratch 路线 S1/S2/S3 从完全随机初始化训练，其中 S2 已学会完整的
  body-frame `[vx, vy, wz]` 三维速度控制，是当前最重要的复现结果。
- S4 Body5D 虽然达到部分数值门槛，但出现腿辅助滚动、height 固定偏置和联合姿态
  边界退化，最终判定失败，不作为基线。

相关原始记录：

- [Scratch 总报告](supermimic_scratch_master_2026-12-06_zh.md)
- [S1：strict scratch pure vx](supermimic_scratch_s1_2026-12-05_zh.md)
- [S2：strict scratch 三维速度](supermimic_scratch_s2_3d_2026-12-06_zh.md)
- [S3：wheel-only pure vx](supermimic_scratch_wheel_only_2026-12-06_zh.md)
- [S4：Body5D 失败案例](supermimic_scratch_s4_body5d_2026-12-07_zh.md)
- [E3/E5 warm-start recipe](supermimic_recipe_research_2026-12-04_zh.md)
- [PPO reward 对齐 3D scratch 实验](supermimic_ppo_reward_alignment_2026-12-09_zh.md)
- [纯速度 SuperMimic vs PPO 实验设计](velocity_only_supermimic_vs_ppo_experiment_plan_2026-12-09_zh.md)
- [官方与开源实现对比](supermimic_open_source_reproduction_zh.md)

## 1. 任务与数据契约

### 1.1 机器人

训练对象是 Isaac Lab 中的 AS2W-PiperX：

- 12 个腿关节；
- 4 个轮关节；
- 一条 Piper X 机械臂和夹爪。

SuperMimic scratch 任务只让 actor 控制 16 维腿轮动作：

```text
action[16] = 12 leg position + 4 wheel velocity
```

机械臂由 `HoldJointPositionAction` 固定在默认姿态，保持 PD 力矩，但不进入 actor
动作空间。这样可以避免由固定 IK command 引入 actor 无法决定的控制通道。

### 1.2 World-model state

世界模型使用手工定义的紧凑物理状态：

```text
state[58] =
  base_lin_vel[3]
  + base_ang_vel[3]
  + projected_gravity[3]
  + joint_pos_rel[24]
  + joint_vel[24]
  + body_height[1]
```

轮关节位置没有物理参考零点，因此写入 state 前置零，避免 world model 学习无界轮相位。

### 1.3 Context

```text
context[67] =
  velocity command[3]
  + body pose command[3]
  + EE goal[7]
  + privileged simulator context[54]
```

机械臂虽然不是 actor 动作，EE 目标和机械臂关节状态仍保留在 context/state 中，
因为机械臂的 PD 力矩、质心和接触仍会影响整机动力学。

### 1.4 当前 scratch actor 输入

最终 S1/S2/S3 使用 `compact_motion`：

```text
current_obs[49] =
  ang_vel[3]
  + gravity[3]
  + command[3]
  + leg_pos[12]
  + leg_vel[12]
  + previous_action[16]
```

历史窗口：

```text
history = 5 x 49
```

每一帧历史保存该时刻自己的 command，不能把当前 command 复制到全部历史帧。

与旧部署接口的区别：

- PPO/旧 SuperMimic 路线使用 `policy_obs[83] + history[10 x 70]`；
- strict scratch 使用 `current_obs[49] + history[5 x 49]`；
- scratch checkpoint 保存自己的 layout，evaluator 会按 checkpoint 恢复；
- 真正上机部署时还需要把 compact observation adapter 接到实机传感器。

## 2. 计算链路

```text
Isaac Lab AS2W-PiperX
  ├─ 采集 state[58], context[67], action[16], prev_action
  │  reward, done, episode step
  ↓
GPU replay buffer
  ├─ 连续 8-step 窗口 → 监督训练 world model
  └─ 采样策略起点 → 重建 5 x 49 history
  ↓
Actor:
  current_obs[49] + history[5 x 49] + direct goal[3] → action[16]
  ↓
冻结参数的 world model 中进行 32-step imagined rollout
  ↓
可微速度奖励 + soft termination + survival masking
  ↓
反向传播到 actor
  ↓
冻结 critic 参数但保留输入梯度，形成 horizon 末端 bootstrap
  ↓
GAE 拟合 critic
  ↓
policy EMA → checkpoint → fixed-command evaluator
```

### 2.1 环境采集

每个控制步：

1. 从当前 actor 得到 clean action；
2. 根据配置加入 action noise；
3. 将执行动作送入 Isaac Lab；
4. 保存执行动作、干净动作、previous action、`s`、`s'`、context、reward 和 done；
5. 更新 observer normalizer 和 world-model normalizer。

训练 action noise 会进入仿真，但 actor 自己的历史使用 clean action，避免把探索噪声永久
写进策略观测。

### 2.2 World model

World model 是残差动力学：

```text
s_(t+1) = structured_integration(s_t, f(s_t, a_t, context_t, a_(t-1)))
```

主要实现：

- state、action、context 和 residual target 使用 running normalization；
- `a_exec = a * action_scale + action_offset`；
- MLP 为 `1024 x 1024 x 1024`；
- 每层 LayerNorm + GELU；
- 输出为残差，初始最后一层权重和 bias 置零；
- structured 模式预测速度和修正量；
- gravity、joint position 和 body height 使用半隐式位置积分；
- 每步预测后执行 `sanitize_state()`；
- WM 训练窗口为 8 步，每轮 8 batches x 2048 windows；
- episode reset 产生的“瞬移”样本从动力学 target 中屏蔽。

核心代码：

- `source/rl_training/rl_training/supermimic/models.py`
- `source/rl_training/rl_training/supermimic/trainer.py`
- `source/rl_training/rl_training/supermimic/env_adapter.py`

### 2.3 Actor

当前 actor 是确定性的多层历史 MLP：

```text
[current_obs, flattened history, flattened direct goal]
  -> 512 -> 256 -> 128 -> action[16]
```

- 层间 LayerNorm + GELU；
- action clamp 到 `[-3, 3]`；
- 默认使用 EMA 权重做评测和部署；
- 没有递归编码器、TCN 或 history reconstruction loss。

### 2.4 Imagined reward 与 critic

可微 reward 主要复刻能从紧凑状态计算的 Isaac Lab 项：

| 项 | 权重 |
|---|---:|
| `track_lin_vel_xy_exp` | +2.0 |
| `track_ang_vel_z_exp` | +1.0 |
| `upward` | +0.08；scratch/H85 任务显式设为 0 |
| `body_height_tracking` | +0.001 |
| `stand_still_vel` | -0.2 |
| `stand_still_wheel_vel` | -5e-5 |
| `joint_pos` | -0.1，近似原任务的分组惩罚 |
| `action_rate_l2` | -0.01 |
| `joint_acc_l2` | -2e-7 |

接触力、力矩和地形射线不进入 world model。soft termination 在机身倾斜或高度过低时
平滑降低 survival。

Critic 输入由 compact state、context 和 previous action 拼接。Actor 更新时冻结 critic
参数，但保留 critic 输入对 actor 的梯度；随后使用 imagined rollout 的 GAE target
单独更新 critic。

## 3. 复现阶段

### 3.1 Warm-start/fine-tune：E3/E5

这一路线用于证明 world-model fine-tuning 可以改善已有 actor：

1. 先训练 PPO teacher；
2. 用 teacher trajectory 做 BC，得到可用的初始 actor；
3. 使用 10 帧 x 9 维 waypoint goal；
4. 训练结构化 world model；
5. 使用 policy EMA、behavior anchor 和特殊命令采样；
6. E5 将 `teacher_dagger_weight` 设为 0，避免 teacher MSE 主导 actor。

重要限制：

- 该路线不是 from-scratch；
- E5 只验证 `vx/wz`，没有验证 `vy`；
- E4/E6 表明把 teacher DAgger 加入正式 actor loss 会让训练 reward 变好，但部署命令误差
  变差。

### 3.2 Strict scratch：S1/S2/S3

Strict scratch 合约：

```text
actor_init = null
world_model_init = null
critic_init = null
resume = null
teacher_mix = 0
teacher_dagger_weight = 0
actor_anchor_weight = 0
bc_steps = 0
require_scratch = true
```

实验顺序：

| 实验 | 控制范围 | 目的 |
|---|---|---|
| S1 | 12 腿 + 4 轮，pure vx | 验证从零能否学会基本滚动 |
| S3 | 固定 12 腿，仅 4 轮，pure vx | 判断轮控制本身是否可探索 |
| S2 | 12 腿 + 4 轮，完整 `[vx,vy,wz]` | 当前主三维速度基线 |
| S4 | 增加 height/pitch | 扩展姿态控制，最终失败 |

### 3.3 Scratch 关键配方

```text
num_envs = 4096
history_length = 5
goal_mode = body_velocity
goal_length = 1
horizon = 32
utd = 2
wm_window = 8
wm_batches = 8
wm_batch = 2048
wm_hidden = 1024,1024,1024
wm_activation = gelu
wm_structured = true
wm_only_iters = 1000
policy_update_interval = 1
actor_lr_scale = 0.5
policy_ema = 0.995
pi_batch = 2048
action_noise = 0.25-0.30
```

训练先做 1000 iteration 的 world-model warm-up，之后每个 iteration 更新 WM，并按
`policy_update_interval=1` 更新 actor/critic。

### 3.4 评测

默认固定命令评测：

- 每个命令至少 20 秒（1000 control steps）；
- 20 step warmup；
- 强制写入固定 command；
- 记录实测 vx/vy/wz、绝对误差、fall/timeout/survival、真实 reward 分项和动作幅值；
- 至少 3 个 evaluator seed；
- checkpoint 选择使用 fixed-command 指标，不使用训练 reward。

训练后还会把同一个 scratch 策略放到原 H85D435 复杂 reset/push 环境做泛化探针。

## 4. 与官方 SuperMimic 的主要差异

| 项目 | 官方 SuperMimic | 当前 AS2W 复现 |
|---|---|---|
| 仿真平台 | mjlab / MuJoCo Warp | Isaac Lab / PhysX |
| 默认任务 | G1 人形全身 motion tracking | AS2W-PiperX 四轮足速度控制 |
| 目标 | 未来参考动作窗口 | 单帧 `[vx,vy,wz]` direct command |
| 状态 | gencoord 或 maxcoord 完整参考状态 | 58 维紧凑物理状态 |
| Actor | MultiEncoderAE + goal latent | 单任务历史 MLP |
| History | 官方配置相关 | 5 x 49 locomotion history |
| Goal encoder | 每任务一个 encoder，共享 decoder | 无独立 goal encoder |
| WM | 2048 x 2048 x 2048 | 1024 x 1024 x 1024 |
| WM 精度/优化 | BF16、Muon、compile、CUDA graph | FP32、Adam，无 Muon/compile |
| WM 训练 | 10 batches x 2048，window 8 | 8 batches x 2048，window 8 |
| Policy | horizon 32、batch 4096、replay ratio 16 | horizon 32、batch 2048、UTD 2 |
| 训练阶段 | WM/policy 从 buffer 满足条件后同时训练 | 额外 1000 iter WM-only warm-up |
| Reset 采样 | return/failure-focused sampling | 简单 reset + uniform replay start |
| Action noise | 官方后期移除 collection noise | scratch 使用 0.25-0.30 |
| Reward | 参考动作 tracking 为主 | 9 项速度/正则 reward 近似 |
| 机械臂 | 人形全身关节参与 | 固定默认姿态，不进入 actor |
| 部署接口 | 官方 proprio/motion observation | scratch compact observation |

共同点：

- world model 都是可微动力学；
- actor 都在 imagined rollout 上做短 horizon BPTT；
- critic 主要提供 bootstrap，参数在 actor 更新时冻结；
- action 在进入动力学前执行 `scale/offset`；
- 训练和选模都要区分 imagined reward 与真实部署指标。

核心差异不是算法公式，而是**任务难度和信息量**：

- 官方 actor 跟踪一段未来参考动作；
- 当前 scratch actor 直接接收单帧速度命令，并从零探索轮地接触；
- 因此当前方法更接近“困难控制探索 + SuperMimic optimizer”，而不是官网
  motion-tracking 的完整 benchmark。

## 5. 模型性能

不同实验的任务和命令覆盖不同，不能只按一个误差数字横向排名。

### 5.1 E5 warm-start

模型：

```text
logs/supermimic_recipe/e5_no_dagger_iter1800.pt
```

| 指标 | 旧最佳 | E5 EMA |
|---|---:|---:|
| vx 平均绝对误差 | 0.099 m/s | **0.062 m/s** |
| wz 平均绝对误差 | 0.230 rad/s | **0.151 rad/s** |
| 固定命令摔倒 | 0 | 0 |

- 三个 evaluator seed 的结果为 `0.060/0.058/0.067 m/s` 和
  `0.149/0.152/0.153 rad/s`；
- 20 秒 `vx=0.5` 长测误差约 `0.0756 m/s`；
- 零命令平均 `vx=-0.0042 m/s`；
- 仅覆盖 `vx/wz`，且依赖 PPO/BC actor 起点。

### 5.2 S1 strict scratch pure vx

模型：

```text
logs/supermimic_scratch/s1_vx/best_iter20000.pt
```

- 20k iteration；
- 约 3 h 48 min；
- 41,222,144 environment steps；
- actor 实际更新 19,000 次；
- 三个 seed 的 vx 平均绝对误差：`0.0373 +/- 0.0036 m/s`；
- 五档固定 vx 命令均 20 秒零摔倒；
- H85 复杂 reset/push 下 vx 误差约 `0.0364 m/s`，仍零摔倒；
- 限制是只训练 vx，仍有少量非指令 yaw 漂移。

### 5.3 S3 wheel-only pure vx

模型：

```text
logs/supermimic_scratch/wheel_only_vx/best_iter10000.pt
```

- 10k iteration；
- 20 秒平均 vx 绝对误差约 `0.0382 m/s`；
- 五档命令零摔倒；
- 未训练的 pure yaw 误差约 `0.50-1.00 rad/s`；
- 结论是四轮动作本身可探索，但不具备未训练的全向能力。

### 5.4 S2 strict scratch 三维速度

当前推荐的严格 scratch 基线：

```text
logs/supermimic_scratch/s2_3d/best_balanced_iter5000.pt
logs/supermimic_scratch/s2_3d/best_balanced_iter5000_actor_ema_jit.pt
```

三个 seed、20 条命令、每条 20 秒：

| checkpoint | vx error | vy error | wz error | fall |
|---|---:|---:|---:|---:|
| S2 5k | **0.0919** | **0.0670** | **0.1346** | 0 |
| S2 10k | 0.0692 | 0.0947 | 0.1665 | 0 |

最终选择 5k，而不是 10k。10k 改善了部分 vx/yaw 指标，但明显损害 vy 和组合命令。

H85 复杂 reset/push 泛化：

| 分组 | vx error | vy error | wz error |
|---|---:|---:|---:|
| 全部 20 条 | 0.0956 | 0.0750 | 0.1451 |

所有命令均 `fall_rate=0`。

World-model 8-step 开环 normalized RMSE：

```text
S1 20k: 0.724
S2 5k:  0.684
S2 10k: 0.665
```

该 RMSE 是所有归一化状态维度的综合误差，不是物理单位统一的单指标。

### 5.5 S4 Body5D 失败案例

数值结果：

```text
vx error      0.0494 m/s
vy error      0.0419 m/s
wz error      0.0922 rad/s
height error  0.0261 m
pitch error   0.00714 rad
fall rate     0
```

但最终没有通过行为验收：

- 正 vx 时四轮动作符号分裂；
- 强制腿动作归零后，正向速度基本消失；
- height 有约 `+2.5 cm` 固定偏置，响应增益约 `0.745`；
- 高高度与 pitch 极值组合时腿动作接近饱和，pitch 向零衰减。

因此 S4 不作为可用模型或代码基线。

### 5.6 PPO reward 对齐 3D scratch

2026-12-09 增加了 22 项 H85 PPO reward 的 imagined 对齐实现，并训练 10k：

```text
logs/supermimic_scratch/s3d_ppo_reward/checkpoint_00005000.pt
```

5k checkpoint 的三个 eval seed、共同 16 命令、每条 20 秒均值：

```text
vx 0.0490 m/s
vy 0.0373 m/s
wz 0.0862 rad/s
fall rate 0
```

10k 结果反而退化到 `vx/vy/wz = 0.0634/0.0692/0.1023`。因此选择 5k。
PPO reward 对齐明显改善了数值跟踪，但动作仍然偏腿辅助：5k 的 leg action
absolute mean 约 `0.965`，vx=1 的 wheel action 约 `1.92`，而 PPO teacher 分别约
`0.901` 和 `2.48`。

详见 [PPO reward 对齐实验](supermimic_ppo_reward_alignment_2026-12-09_zh.md)。

## 6. 训练效率估算

### 6.1 Iteration 的含义不同

当前 SuperMimic 的 `iteration` 是一次训练更新轮次。配置中 `utd=2`，代码累积
`1/utd`，因此平均约每 2 个 iteration 执行一次向量化环境 step：

```text
SuperMimic env steps / iteration
  ~= num_envs / utd
  = 4096 / 2
  = 2048
```

Isaac Lab PPO 的一次 iteration 通常会采集 `num_steps_per_env=24` 步：

```text
PPO env steps / iteration
  = num_envs x num_steps_per_env
  = 4096 x 24
  = 98,304
```

因此不能直接比较 SuperMimic 和 PPO 的 iteration 数字。

### 6.2 SuperMimic 4096 env 实测和估算

| iteration | 理论 env steps，`4096/2` | 实际或估算 steps | 墙钟时间 | 状态 |
|---:|---:|---:|---:|---|
| 5k | 10.24M | **10,502,144** | **约 1 h 0 min** | S2 5k 实测 |
| 10k | 20.48M | **20,742,144** | **约 2 h 9 min** | S2 10k 实测 |
| 20k | 40.96M | **41,222,144** | **约 3 h 48 min** | S1 20k 实测 |
| 20k 三维 S2 外推 | 40.96M | 约 41.0M | **约 4 h 18 min** | 按 S2 10k 墙钟线性外推 |

实测和理论值的少量差异来自 UTD 累积取整、日志统计边界和实际执行步数。

### 6.3 PPO 4096 env、20k iteration

本地 H85D435 attitude PPO 配置：

```text
num_envs = 4096
num_steps_per_env = 24
max_iterations = 20000
```

总环境步：

```text
20000 x 4096 x 24 = 1,966,080,000
                  ~= 1.966B environment steps
```

本机 H85D435 PPO 从 `model_0.pt` 到 `model_19999.pt` 约用时：

```text
约 41.0 h
```

这是 RTX 3080 Laptop 16 GB 上的本地实测墙钟；该 PPO run 仍是热启动微调，而不是
从零训练，因此不能把它称为完整的同任务 PPO from-scratch 成本。

平均吞吐估算：

```text
PPO iteration 速率  ~= 20,000 / 41 h ~= 488 iter/h
PPO 单个 iter 时间  ~= 41 h / 20,000 ~= 7.38 s
PPO env 数据吞吐    ~= 1.966B / 41 h ~= 48.0M env steps/h
```

### 6.4 20k 对 20k 的粗略比较

| 指标 | SuperMimic strict scratch 20k | PPO 20k |
|---|---:|---:|
| 环境数 | 4096 | 4096 |
| 每 iteration 环境步 | 约 2048 | 98,304 |
| 总环境步 | 约 41.0M | 约 1.966B |
| 总数据量比例 | 1x | 约 48x |
| 墙钟时间 | 3.8-4.3 h | 约 41 h |
| 墙钟时间比例 | 1x | 约 10x |

换算后：

- PPO 20k 的环境交互数据约为 SuperMimic 20k 的 **48 倍**；
- PPO 的墙钟时间约为 SuperMimic 的 **10 倍**；
- 若按 20k 对 20k 的墙钟比较，约相当于 **9-11 倍加速**；
- 若使用 S2 5k 约 1 h 与 PPO 20k 约 41 h 相比，墙钟差约 41 倍，但两者训练预算和任务
  覆盖不同，不能直接宣称 41 倍算法加速。

这些数字只能作为工程成本参考。严格的算法效率结论需要：

1. 同机器人、同动作空间、同观测和同奖励；
2. PPO 与 SuperMimic 都从相同随机初始化开始；
3. 使用相同 fixed-command 验收门槛；
4. 统计多个 seed 的 wall time、environment steps 和成功率。

目前尚未完成这组严格对照。

## 7. 当前能力边界

已经证明：

- SuperMimic-style WM-RL 可以在 Isaac Lab AS2W-PiperX 上训练；
- 可以完全不依赖 PPO/BC/teacher/resume，从零学会 pure vx；
- 可以进一步从零学习完整 `[vx,vy,wz]` 三维 body-frame 速度；
- 简单 reset 训练出的 S2 策略在复杂 reset/push 下仍全部零摔倒；
- wheel-only 动作空间本身可以探索出稳定前进。

尚未完成：

- 与同任务 PPO 的严格加速比；
- 机械臂联合操作；
- 显式轮地接触或 learned contact；
- 可靠的 height/pitch/roll 联合控制；
- 复杂楼梯正式性能；
- sim-to-real 验证；
- scratch compact observation 与真实机器人部署接口的完整对接。

## 8. 当前推荐模型

若要继续做严格的 SuperMimic scratch 实验，建议以 S2 5k 为基线：

```text
logs/supermimic_scratch/s2_3d/best_balanced_iter5000.pt
logs/supermimic_scratch/s2_3d/best_balanced_iter5000_actor_ema_jit.pt
```

若只关心 `vx/wz` 且允许 teacher/BC warm-start，E5 EMA 的命令精度更高：

```text
logs/supermimic_recipe/e5_no_dagger_iter1800.pt
```

不建议把 S4 Body5D 用作部署基线。其代码已移除，仅保留失败诊断和本地 checkpoint。
