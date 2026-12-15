# WM 排序误差与初始化互换实验

日期：2026-12-14  
目标：根据外部审查意见，检验“能量权重不足”“WM exploitation”“策略局部盆地”
三者中哪一个是主要原因。

## 1. 结论先行

本轮得到的新结论是：

1. PPO 和 SuperMimic 的观测组都关闭了 observation corruption，环境也移除了
   external push，因此两者不存在“PPO 有观测噪声、WM 没有”的直接差异。
2. SuperMimic imagination 确实使用确定性 actor，没有 PPO 式的随机动作策略。
3. 同一个 W3 WM 在两套真实状态集上都明显偏好 W3 策略，而真实返回偏好
   PPO 轨迹。WM 存在可靠的策略排序偏差。
4. PPO 蒸馏策略初始化为低耗能、多轮接触步态；放入 W3 WM 后，真实机械功
   增加一个数量级，最终退化成 W3 型高耗能极限环。imagined reward 没有反映
   这次真实崩溃。
5. 简单增加 imagination action noise 不能修复问题。
6. 当前证据支持：

> 真实 reward 的全局最优并不偏向 W3；W3 WM 的局部目标与排序偏差，加上
> scratch/局部策略优化，才是模型持续选择高耗能奇怪步态的主要原因。

7. 同一 `HistoryActor`、同一 projection/filter 下，改用真实 PPO 更新会保持
   低耗能、多接触步态；因此 actor 架构或动作接口也不是根因。

## 2. 实现核对

### 2.1 Observation noise

`VelocityOnlyObservationsCfg` 中所有观测组均显式设置：

```python
self.enable_corruption = False
```

包括：

```text
policy_compact
velocity_goal
history
critic_compact
privileged
```

PPO 与 SuperMimic 使用同一观测配置，因此该差异不成立。

### 2.2 Push 与 domain randomization

环境中：

```text
randomize_apply_external_force_torque = None
randomize_push_robot = None
```

保留的随机化：

```text
friction
mass
inertia
COM
actuator gains
reset joints/base
```

这些随机化在真实环境采集中保留；WM context 包含 privileged simulator
parameters，但 imagination 中 context 在单次 rollout 内固定，不重新采样。

### 2.3 Imagination exploration

W3 imagination：

```text
actor(policy_obs, history, goal) -> deterministic action
action filter -> WM
```

没有随机 actor、log-prob、PPO ratio 或 entropy。真实采集阶段存在 additive
action noise，但该噪声只影响 simulator transition；BPTT actor 本身是确定性的。

### 2.4 Horizon bootstrap 与 termination

Imagination 末端存在 critic bootstrap：

```text
return += gamma^horizon * survival * critic(...)
```

同时使用 soft tilt/height termination probability。不是完全没有 bootstrap。

但 WM 不学习独立 termination head，也不能预测真实接触/姿态终止事件。

### 2.5 Torque 与 power

`leg torque` 由 WM 的 18-D reward auxiliary head 学习预测，不是通过 PD 公式
解析计算。`joint_power` 是预测 torque 与预测 joint velocity 的乘积，因此其
梯度会受到两个预测误差的乘积影响。

### 2.6 WM 训练动作

真实采集执行：

```text
policy action
-> smooth joint-limit projection
-> causal action filter
-> exploration noise
-> env
```

WM replay 保存 env 实际执行的 `exec_action`。因此 WM 见过的动作包含：

```text
projection
filter
noise
```

W3 imagination 优化 clean deterministic action。两者存在一定分布差异。

### 2.7 Observation interface

PPO deployment actor：

```text
policy 52 = compact49 + command3
history 245 = 5 x 49
history encoder = MLP 245 -> 256 -> 128 -> 32
```

SuperMimic `HistoryActor`：

```text
policy 49
history 245 flattened
goal command3
```

两者 actor 都不直接使用 privileged context。信息内容基本对齐，但网络结构和
goal 注入方式不同。

## 3. 逐轮接触、pitch 与后轮高度

新增 `eval_command.py` 时序字段：

```text
gravity_z
body_pitch
wheel_z_0..3
wheel_height_rel_base_0..3
```

固定 `vx=1.0`、seed42、1000 steps：

| 指标 | PPO | W3 | W6-A |
|---|---:|---:|---:|
| reward | **0.0548** | 0.0422 | 0.0424 |
| contact | **2.619** | 1.393 | 1.427 |
| pitch std | **0.00678** | 0.04833 | 0.04425 |
| pitch abs p95 | **0.0565** | 0.1331 | 0.1201 |
| action diff | **0.0903** | 0.2085 | 0.2113 |
| leg power | **35.52** | 173.50 | 172.81 |
| rear leg power | **8.17** | 97.13 | 100.74 |

逐轮 contact duty：

| wheel | PPO | W3 | W6-A |
|---|---:|---:|---:|
| FL | **0.871** | 0.576 | 0.601 |
| FR | **0.872** | 0.397 | 0.401 |
| RL | **0.458** | 0.267 | 0.265 |
| RR | **0.417** | 0.153 | 0.159 |

W3 后轮平均绝对高度：

```text
RL z = 0.1199 m
RR z = 0.1290 m
PPO RL/RR z = 0.0807 / 0.0805 m
```

W3 后轮平均比 PPO 高约 `4 cm`。后腿功率与 pitch 的相关系数：

```text
PPO = -0.009
W3  =  0.485
W6A =  0.429
```

这说明 W3 后腿高功率主要对应后轮离地、空中摆动和身体 pitch 维持，不是有效推进。

## 4. WM 策略排序测试

新增：

```text
scripts/reinforcement_learning/supermimic/diagnose_wm_policy_ranking.py
```

从真实 W3 和 PPO 轨迹采样状态，在同一状态、同一 W3 WM 下分别想象：

```text
W3 policy
PPO deployment policy
PPO policy + W3 projection/filter
```

命令：

```text
vx=1.0
vx=0.2
wz=0.5
```

每套状态集 42 个有效起点，32-step imagination。

### 4.1 W3 状态集

| policy | imagined return 16 | imagined return 32 | imagined energy | survival |
|---|---:|---:|---:|---:|
| W3 | **0.5952** | **0.9589** | -0.0347 | **0.504** |
| PPO | 0.3776 | 0.5752 | -0.0254 | 0.254 |
| PPO + W3 interface | 0.3614 | 0.5288 | -0.0212 | 0.245 |

WM 在 `42/42` 个状态上偏好 W3，而非 PPO。

### 4.2 PPO 状态集

| policy | imagined return 16 | imagined return 32 | imagined energy | survival |
|---|---:|---:|---:|---:|
| W3 | **0.5019** | **0.8189** | -0.0449 | **0.448** |
| PPO | 0.4970 | 0.6335 | -0.00835 | 0.156 |
| PPO + W3 interface | 0.4574 | 0.5773 | -0.00670 | 0.131 |

WM 仍在 `42/42` 个状态上偏好 W3。

真实轨迹 32-step future return：

```text
W3 状态集  = 1.1166
PPO 状态集 = 1.5572
```

这不是严格的反事实真实回报，但说明真实环境整体明显偏好 PPO 行为，而 WM
在两套状态集上都认为 W3 更优。

### 4.3 WM one-step reward

| 状态集 | real reward | WM one-step reward | bias | RMSE |
|---|---:|---:|---:|---:|
| W3 | 0.03830 | 0.04625 | +0.00795 | 0.03262 |
| PPO | 0.05777 | 0.05166 | -0.00612 | 0.00705 |

WM 在 W3 状态上高估 reward，在 PPO 状态上低估 reward。其误差方向本身会奖励
W3 型动作。

## 5. WM ensemble disagreement

使用四个现有 WM：

```text
W3 final
W4 aux3 5500
W5a replay 5500
W5b costscale 5500
```

注意：它们并非完全独立初始化，仍共享 W3 血统，因此只用于初步 disagreement
诊断。

| 状态集 | policy | ensemble mean return | disagreement |
|---|---|---:|---:|
| W3 | W3 | **0.9295** | 0.0207 |
| W3 | PPO | 0.6128 | **0.0402** |
| W3 | PPO same interface | 0.5686 | **0.0515** |
| PPO | W3 | **0.8042** | 0.0138 |
| PPO | PPO | 0.6386 | **0.0268** |
| PPO | PPO same interface | 0.5726 | **0.0367** |

PPO 策略的 disagreement 约为 W3 的 `1.9-2.7x`，支持“PPO 动作落在模型更不
确定的区域”。但所有成员仍一致偏好 W3；单用 disagreement penalty 可能会进一步
压低 PPO，而不是修复排序。

## 6. PPO 到 HistoryActor 蒸馏

新增：

```text
scripts/reinforcement_learning/supermimic/distill_ppo_history_actor.sh
```

把 PPO deployment actor 蒸馏到相同 `HistoryActor`：

```text
500 BC steps
4096 env
final action MAE = 0.0625
```

蒸馏后 `vx=1.0`：

| 指标 | PPO | BC HistoryActor | W3 |
|---|---:|---:|---:|
| reward | **0.0548** | 0.0472 | 0.0422 |
| vx | 0.971 | 0.794 | 1.022 |
| contact | 2.619 | **3.001** | 1.393 |
| action diff | 0.090 | **0.0132** | 0.209 |
| `Στ²dt` | 19.49 | **7.78** | 45.39 |
| work/m | 78.36 | **69.74** | 219.03 |
| pitch std | 0.0068 | **0.0031** | 0.0483 |

BC 策略不是 PPO 的完全复刻，尤其 vx 偏低、reward 仍差于 PPO；但它明确位于
低耗能、多接触、低 pitch 波动的策略盆地。

## 7. 初始化互换：PPO 策略放入 W3 WM

新增：

```text
scripts/reinforcement_learning/supermimic/train_velocity_only_ppo_init_wm_s42.sh
```

设置：

```text
actor   = PPO distilled HistoryActor
WM      = W3 final，冻结
critic  = W3 checkpoint
update  = imagined actor objective only
iterations = 500
```

训练过程中：

| iteration | simulated real reward | action abs | train vx error | done rate |
|---:|---:|---:|---:|---:|
| 20 | 0.0389 | 0.665 | 0.200 | 0 |
| 100 | 0.0384 | 0.750 | 0.165 | 0 |
| 200 | 0.0311 | 0.927 | 0.299 | 0 |
| 300 | 0.0199 | 1.279 | 0.486 | 0 |
| 400 | 0.0113 | 1.388 | 0.375 | 0.0057 |
| 500 | **-0.0040** | **1.683** | **0.381** | **0.0090** |

与此同时 imagined reward 仅从约 `0.041` 缓降到 `0.028`。

### 7.1 Checkpoint 真实能耗

固定 `vx=1.0`：

| checkpoint | reward | vx | contact | action diff | `Στ²dt` | work/m | pitch std |
|---|---:|---:|---:|---:|---:|---:|---:|
| BC init | 0.0472 | 0.794 | 3.001 | 0.0132 | 7.78 | **69.74** | 0.0031 |
| +100 | 0.0332 | 0.555 | 2.750 | 0.0280 | 19.55 | 62.74 | 0.0055 |
| +200 | 0.0433 | 1.015 | 1.789 | 0.1115 | 28.74 | **84.68** | 0.0812 |
| +300 | 0.0317 | 1.035 | 1.534 | 0.1986 | 58.72 | 188.15 | 0.1192 |
| +400 | 0.0250 | 0.949 | 1.227 | 0.2849 | 84.86 | 344.86 | 0.1034 |
| +500 | -0.0151 | 0.634 | 0.955 | 0.3387 | 170.75 | **1059.48** | 0.1913 |

+200 在单一 `vx=1.0` 下短暂达到较好的 work/m，但 18 条固定命令：

```text
checkpoint 200:
  reward  = 0.028717
  MAE sum = 0.868409
  contact = 2.5312

checkpoint 300:
  reward  = 0.018585
  MAE sum = 1.180675
  contact = 2.4179
```

说明该中间点不是可靠候选，只是过拟合单一命令的短暂动力学状态。

最终 checkpoint 的 contact 从 `3.00` 降到 `0.96`，rear leg power 从 `5.23`
升到 `307.04`，再次形成 W3 型极限环。

## 8. Imagination action noise 消融

新增配置：

```text
--imagination_action_noise
```

从 W3 初始化继续 600 iter：

```text
noise std = 0.2
```

固定 `vx=1.0`：

| policy | reward | contact | work/m | action diff | pitch std |
|---|---:|---:|---:|---:|---:|
| W3 | 0.04221 | 1.393 | 219.03 | 0.2088 | 0.0483 |
| stochastic 5300 | 0.03848 | 1.191 | 362.75 | 0.2318 | 0.1603 |
| stochastic 5600 | 0.04093 | 1.604 | 223.81 | 0.2182 | 0.0231 |

训练中真实 reward 约从 `0.041` 降到 `0.037-0.039`，动作幅值从 `1.2` 增到
约 `1.7`。简单 action-noise smoothing 没有修复目标偏差。

## 9. 公平接口对照：同一 HistoryActor 使用真实 PPO

新增：

```text
scripts/reinforcement_learning/supermimic/train_velocity_only_ppo_init_real_ppo_s42.sh
```

设置：

```text
actor = PPO distilled HistoryActor
update = real Isaac PPO only
action interface = W3 projection/filter
noise = 0.2
lr = 1e-4
500 iterations
```

固定 `vx=1.0`：

| checkpoint | reward | vx | contact | action diff | `Στ²dt` | work/m | pitch std |
|---|---:|---:|---:|---:|---:|---:|---:|
| BC init | 0.0472 | 0.794 | 3.001 | 0.0132 | 7.78 | 69.74 | 0.0031 |
| real PPO 100 | 0.0452 | 0.760 | 3.107 | 0.0151 | 7.02 | **69.13** | 0.0027 |
| real PPO 300 | **0.0529** | 0.908 | 2.629 | 0.0181 | 10.37 | 74.28 | 0.0060 |
| real PPO 500 | 0.0513 | 0.875 | 2.785 | 0.0254 | 7.94 | 79.18 | 0.0028 |

训练 500 iter 过程中，真实 reward 从约 `0.0377` 升到 `0.0415`，没有出现
pure-imagination 分支的能耗爆炸。

18 条固定命令、checkpoint 300：

```text
reward  = 0.038381
MAE sum = 0.633501
contact = 3.6801
fall    = 0
```

lateral/yaw tracking 仍差，说明短预算微调还不能作为最终控制器；但机制结论
明确：同一 actor/接口在真实 PPO 下保留低耗能步态，在 W3 WM 下则被推回高耗能
极限环。

## 10. 修正后的因果判断

### 已排除

- “没有 energy reward”：排除；
- “能量占比太低就是唯一原因”：排除为充分解释；
- “PPO 有观测噪声、WM 没有”：当前两个观测组都关闭 corruption；
- “增大 WM aux/energy/replay 即可”：W4/W5 均失败；
- “filter/projection 是全部原因”：raw action 高频占主导；
- “W6 短程真实 PPO 足以跨盆地”：W6 预算只有约 PPO 的 1%，不能证明。

### 已确认或高置信

- W3 是高耗能、后轮离地摆动、pitch 波动大的极限环；
- 全局真实 reward 偏好 PPO；
- W3 WM 在共享真实状态上错误地偏好 W3；
- PPO 低耗能策略放入 W3 WM 后会被推离其真实优势区域；
- imagination 中 imagined reward 与真实 reward 可长期脱钩；
- deterministic one-step BPTT 没有 PPO 式策略探索与 trust-region 纠偏。
- 相同 `HistoryActor` 和 projection/filter 使用真实 PPO 时不会重建 W3 型
  高耗能步态，因此 actor 表达能力与接口不是主要瓶颈。

### 仍需验证

- seed 方差：当前 scratch 仍主要基于 seed42；
- 真正独立训练的 WM ensemble；
- 梯度保真度与 Jacobian/Lipschitz；
- 更长预算、更高探索的真实 PPO 是否能从 W3 跨盆地；
- PPO-on-HistoryActor 与 PPORoA-on-PPO-encoder 的公平架构对照。

## 11. 下一步建议

优先级从高到低：

1. **训练独立 WM ensemble**
   - 独立 seed、不同数据顺序；
   - 对 imagined cost 使用 lower-confidence/最差 member；
   - 若独立成员仍一致偏好 W3，则问题不是随机方差，而是目标定义。
2. **PPO 初始化 + 真实 PPO 微调，而不是 pure imagination**
   - 从 BC HistoryActor 出发，使用噪声 `0.2`、LR `1e-4`、critic warmup；
   - 验证是否能保留 contact/work/m，同时提高 vx。
3. **PPO + HistoryActor 同架构公平对照**
   - 用 `HistoryActor` 做真实 PPO，不用直接跑原始 MLP-history encoder；
   - 消除网络结构和 filter/projection 接口混淆。
4. **多 seed scratch 盆地频率**
   - 至少 5 seed、1500 iter；
   - 统计后轮 duty、pitch std、work/m 的 seed 分布。
5. **Gradient fidelity**
   - 真实 env 动作有限差分，与 WM 反传方向比较；
   - 特别检查 torque/contact aux 梯度，而非仅误差均值。

## 12. 产物

代码：

```text
scripts/reinforcement_learning/supermimic/diagnose_wm_policy_ranking.py
scripts/reinforcement_learning/supermimic/analyze_gait_diagnostics.py
scripts/reinforcement_learning/supermimic/distill_ppo_history_actor.sh
scripts/reinforcement_learning/supermimic/train_velocity_only_ppo_init_wm_s42.sh
scripts/reinforcement_learning/supermimic/train_velocity_only_stochastic_wm_s42.sh
scripts/reinforcement_learning/supermimic/train_velocity_only_ppo_init_real_ppo_s42.sh
```

数据与视频诊断：

```text
logs/supermimic_velocity_only/wm_ranking_diagnosis/full.json
logs/supermimic_velocity_only/wm_ranking_diagnosis/ensemble_full.json
logs/supermimic_velocity_only/gait_diagnosis/summary.json
logs/supermimic_velocity_only/ppo_distill_history_actor_s42/
logs/supermimic_velocity_only/wm22_ppo_init_imagination_s42/
logs/supermimic_velocity_only/wm22_stochastic_imagination_s42/
logs/supermimic_velocity_only/wm22_ppo_init_real_ppo_s42/
```

