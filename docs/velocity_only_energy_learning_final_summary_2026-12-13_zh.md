# 纯速度 SuperMimic 低耗能学习问题：整体总结

日期：2026-12-13  
任务：AS2W-PiperX velocity-only，19 项 PPO-aligned real reward  
主对照：同任务 PPO 5k、SuperMimic W3 5k、W4/W5/W6 诊断分支

2026-12-14 后续的 WM 策略排序、逐轮接触/离地、PPO 初始化互换和同接口真实 PPO
对照见：
`velocity_only_wm_ranking_initialization_swap_2026-12-14_zh.md`。
该后续实验把主因进一步定位为 W3 WM 的策略排序/模型 exploitation，而不是
`HistoryActor` 架构或动作接口。

## 1. 核心结论

SuperMimic 并不是“没有能量奖励”。W3 的真实能量惩罚约占每步
reward 的 `5.5%`，而且 imagined/real 能量项量级接近。低耗能行为没有
学出来，主要原因不是少写了一项奖励，而是下面几个因素叠加：

1. 能量项相对速度、接触和状态项很弱；
2. 策略只通过可微 WM 的短期想象回报更新，不等价于真实 on-policy RL；
3. WM 局部误差与动作投影/滤波共同形成可被利用的局部最优；
4. scratch actor 最终锁进一个速度跟踪尚可、但真实机械代价很高的
   wheel-leg 混合极限环；
5. PPO 没有保留该步态，因为它在真实环境中 reward 更低、机械功更高，
   且 PPO 的 on-policy/trust-region 更新不会持续强化这种偏差动作。

W6 真实环境 PPO 纠偏可以改善一部分代价，但没有完成步态模式切换。
当前结论是：

> 奇怪步态不是高效解。SuperMimic 学到的是 WM 局部目标下的稳定局部解；
> 真实纠偏和真实能量加权都能缓解症状，但仅靠局部 actor 微调很难离开
> W3 的控制盆地。

## 2. 这个步态到底有多耗能

固定命令 `vx=+1.0 m/s`、seed 42、1000 control steps、20 steps warmup：

| 指标 | PPO | V4 | W3 |
|---|---:|---:|---:|
| real reward / step | **0.05477** | 0.02759 | 0.04226 |
| vx | 0.972 | 0.978 | 1.023 |
| contact count | **2.620** | 1.736 | 1.392 |
| `Στ²dt` | **19,086** | 26,523 | 44,437 |
| `Σ|τq̇|dt` | **1,491** | 1,898 | 4,387 |
| mechanical work / m | **78.36** | 99.09 | **219.03** |
| positive work / m | **54.39** | 66.43 | **145.35** |

W3 相对 PPO：

- 机械功/m `2.80x`；
- 腿机械功 `4.88x`；
- 轮机械功 `1.24x`；
- `Στ²` `2.33x`。

因此这不是“模型发现了更省能的奇怪步态”，而是后腿大范围往返摆动、
正负功相互抵消的高耗散步态。

## 3. 哪些关节贡献了额外耗能

W3 相对 PPO 的平均绝对机械功率：

| joint | W3 / PPO |
|---|---:|
| RL thigh | **32.4x** |
| RL calf | **14.3x** |
| RR calf | **17.1x** |
| RR thigh | **9.1x** |
| FR thigh | 3.79x |
| FL calf | 4.63x |

主要异常集中在后腿 thigh/calf。它不是正常的被动承重，而是持续、双向、
大范围做功。与此同时 W3 的接触从 PPO 的 `2.62` 降到 `1.39`，说明它用
更少、更不连续的支撑点维持速度。

## 4. 为什么“有能量奖励”仍然会学到它

### 4.1 能量信号存在，但占比很小

W3 在 `vx=+1.0` 下的能量项：

| 口径 | torque² | power | leg acc | wheel acc | total energy |
|---|---:|---:|---:|---:|---:|
| imagined / step | -0.000807 | -0.000477 | -0.001043 | -0.000532 | **-0.002858** |
| real / step | -0.000823 | -0.000405 | -0.000608 | -0.000477 | **-0.002312** |

imagined/real 能量项并没有完全脱节，但其真实占比只有约 `5.5%`。
W3 和 PPO 的 reward 差中约 `87.7%` 来自速度、接触、状态分布等其他
项，而不是能量项本身。

### 4.2 WM 优化不是 PPO

SuperMimic actor 每个 iteration 通过 32-step differentiable WM rollout
反向传播 imagined return。它没有：

- 真实环境 action/reward 的 on-policy ratio；
- PPO clipping/trust region；
- 真实接触切换的因果反馈；
- 对 WM 模型误差的显式不确定性惩罚。

actor 可以找到“imagined return 高、真实速度也尚可”的动作。这个动作
在真实 Isaac 中会形成后腿高频摆动和少轮接触的稳定极限环。

### 4.3 动作限制与滤波改变了局部最优

W2/W3 的 joint-limit projection 和 leg/wheel causal filter 降低了明显
抖动，但没有根除高频来源。W3 final 的 projected/raw action diff 相关性
约 `0.979`，projection 触发比例与 action diff 的相关只有 `0.0355`。
因此主因是 actor 原始输出，而不是边界 projection 单独开关。

滤波和投影改善了动作空间局部几何，却也把 scratch 优化导向当前这种
轮腿分工。它们是局部最优形成条件的一部分，不是唯一根因。

## 5. 为什么 PPO 没有探索并保留这种步态

PPO 不是不能表示它。原因是真实优化下它没有优势：

1. PPO 每一步都能看到真实 Isaac torque、power、contact 和 acceleration；
2. 它的 on-policy 数据与 trust region 使大幅偏离滚动区的动作必须提高真实 return；
3. W3 的真实 reward 低于 PPO，真实机械功约为 PPO 的 `2.8x`；
4. PPO 的探索会抑制而非累积这种局部偏差动作。

PPO 最终形成接触更多、机械功显著更低、reward 更高的轮腿滚动结构。

## 6. 失败分支回顾

### W4：提高 WM auxiliary loss

从 W3 final 继续 500 iteration，`wm_aux_loss_scale=3`：

| checkpoint | 三轴 MAE 和 | reward | contact |
|---|---:|---:|---:|
| W3 final | **0.2354** | **0.04165** | 1.571 |
| W4 5250 | 0.2505 | 0.03794 | 1.525 |
| W4 5500 | 0.3402 | 0.03447 | 1.443 |

失败。contact force RMSE 后期重新上升，策略退化。

### W5a：高真实功率/接触 replay

seed 42：

```text
MAE sum = 0.31366
reward  = 0.03616
contact = 1.488
```

失败。让 WM 多看高功耗窗口没有改变 actor 的局部最优。

### W5b：放大 imagined 能量项

配置：

```text
torque² 3x
power 5x
leg acceleration 3x
wheel acceleration 2x
```

5500 iteration seed 42：

```text
MAE sum = 0.283343
reward  = 0.039320
contact = 1.608447
```

真实 `vx=1`：

```text
reward          = 0.03702
vx              = 0.901
contact         = 1.341
Στ²dt           = 48,440
work / m        = 267.18
```

比 W3 的 `219.03` 更差。继续放大 imagined energy 只会放大 WM 偏差。

## 7. W6-A：真实环境 PPO 纠偏

实现路径：

- 从 W3 5k 恢复同一个 `HistoryActor`；
- 冻结 WM 和 imagined-policy 更新；
- 在真实 Isaac 中收集 24-step rollout；
- 记录 HistoryActor 的 policy observation、history、goal 和 old log-prob；
- 用真实 reward 计算 GAE，执行 PPO clipping；
- 不加载 PPO teacher，不跨架构复制 PPO actor；
- actor/critic optimizer reset，LR `5e-5`，3 epochs，8 minibatches。

训练 600 iteration，4096 env，新增约 `5.94M` simulator env steps、
60 次真实 PPO update。

### 7.1 三 seed 固定命令结果

18 条共同命令、seed 42/43/44、每 seed 1000 steps：

| policy | vx MAE | vy MAE | wz MAE | MAE sum | reward | contact | fall |
|---|---:|---:|---:|---:|---:|---:|---:|
| W3 final | 0.081281 | 0.063671 | 0.086263 | 0.231215 | 0.041642 | 1.569502 | 0 |
| **W6-A 5500** | **0.075657** | **0.054214** | **0.081545** | **0.211416** | **0.042665** | **1.579025** | **0** |
| W6-B 5500 | 0.077438 | 0.059473 | 0.084291 | 0.221203 | 0.042354 | 1.588454 | 0 |

W6-A 相对 W3：

```text
reward              +2.46%
MAE sum             -8.56%
contact             +0.61%
torque² penalty     -2.86%（代价更小）
power penalty       -2.95%
action-rate penalty -5.07%
leg-acc penalty     -4.86%
wheel-acc penalty   -8.90%
```

### 7.2 W6-A 的耗能变化

`vx=+1.0`、seed 42：

| policy | reward | `Στ²dt` | work/m | positive work/m | action diff |
|---|---:|---:|---:|---:|---:|
| PPO | **0.054776** | **19.49** | **78.36** | **54.39** | **0.0904** |
| W3 | 0.042212 | 45.39 | 219.03 | 145.35 | 0.2088 |
| W6-A 5500 | 0.042441 | 46.08 | **212.04** | **139.98** | 0.2115 |

改善主要是轮功下降；后腿模式没有消失：

- RL thigh 平均机械功率从 W3 的 `32.4x PPO` 升到 `34.8x`；
- RL calf 从 `14.3x` 升到 `16.1x`；
- leg absolute work 仅下降 `0.39%`；
- wheel absolute work 下降 `7.60%`。

因此 W6-A 是“真实纠偏有效但不足”，不能称为逃离原盆地。

## 8. W6-B：真实 Isaac 中放大能量项

为进一步区分“能量权重”与“局部盆地”，W6-B 保持 W6-A 架构，但只在
真实训练 reward 中把现有四项能量惩罚乘 3。评估仍是原始 19 项 reward。

`vx=+1.0`、seed 42：

| policy | reward | `Στ²dt` | work/m | positive work/m | action diff |
|---|---:|---:|---:|---:|---:|
| W3 | 0.042212 | 45.39 | 219.03 | 145.35 | 0.2088 |
| W6-A | 0.042441 | 46.08 | 212.04 | 139.98 | 0.2115 |
| W6-B | **0.042627** | **44.67** | **208.02** | **135.70** | **0.2030** |

W6-B 的能耗指标优于 W6-A：

```text
work/m relative to W3  -5.02%
τ²dt relative to W3    -1.59%
action diff            -2.75%
```

但后腿仍是异常：

- RL thigh 平均机械功率为 PPO 的 `35.2x`；
- RL calf 为 `15.3x`；
- RR calf 为 `16.6x`；
- 腿 absolute work 只下降 `1.38%`，改善仍主要来自轮功。

三 seed 总体反而略差于 W6-A：

```text
W6-B reward 0.042354 < W6-A 0.042665
W6-B MAE    0.221203 > W6-A 0.211416
```

这说明放大真实能量项能进一步降低某些能耗指标，但仍不能自动完成
低耗能步态切换。

## 9. 对“模型从哪学出这种步态”的最终回答

它不是从 demonstration、teacher 或 PPO 轨迹复制出来的。W3 是严格
scratch：没有 teacher、BC、anchor 或外部 actor 初始化。

它来自：

1. random actor 在 WM 想象回报中的策略梯度；
2. 速度目标对多条腿/轮协作方式是欠约束的；
3. WM 对后腿力矩、腿速和轮接触的局部偏差；
4. 32-step local BPTT 可以稳定强化短时 imagined 优势；
5. action projection/filter 塑造了局部动作流形；
6. replay 起点和实际控制闭环共同形成稳定极限环。

“稳定极限环”是这里的“学到了吗”的关键：它不是逐帧随机噪声，而是在
闭环反馈中重复出现的后腿摆动模式。真实纠偏降低了它的幅度和轮端成本，
但没有把它切换到 PPO 的多接触低功模式。

## 10. 当前最佳与验收状态

当前综合最佳：

```text
logs/supermimic_velocity_only/wm22_energy_w6a_real_ppo_s42/
  checkpoints/checkpoint_00005500.pt
```

三 seed：

```text
MAE sum = 0.211416
reward  = 0.042665
fall    = 0
contact = 1.579025
```

仍未满足完整门槛：

- contact `1.579 < 2.0`；
- 真实机械功仍是 PPO 的 `2.7x` 左右；
- 视频仍可见后腿高频摆动；
- 尚未恢复 PPO 的连续多轮接触。

因此应把 W6-A 标记为“有明确改进的最佳候选”，而非问题已解决。

## 11. 下一步建议

### 优先级 1：WM ensemble disagreement pessimism

训练 2-4 个不同 seed/窗口的 WM，对高 disagreement 的 imagined
torque/power/contact cost 降低信任，而不是继续乘大能量权重。目标是阻止
actor 利用单一 WM 的局部错误。

### 优先级 2：多样化起步和全局模式搜索

从多个 scratch seed、不同 replay 起点或显式多模态初始化训练短策略池，
先按真实 reward/energy 筛选，再做真实 PPO correction。当前单条 W3
轨迹的局部 PPO 已证明改善有限。

### 优先级 3：如果接受非 scratch 语义，使用 PPO 行为先验

可以蒸馏 PPO 的连续接触滚动模式，再在新任务 reward 下微调。但这必须
明确标记为 teacher/BC 分支，不能再声称是 scratch SuperMimic 学到了
低耗能行为。

### 不建议继续做

- 单纯继续提高 WM energy/aux 权重；
- 单纯继续加强 action filter；
- 只按训练 reward 选择 checkpoint；
- 只看平均 reward 而不看机械功/接触/逐关节功率。

## 12. 代码与复现产物

新增/修改核心代码：

```text
source/rl_training/rl_training/supermimic/real_ppo.py
source/rl_training/rl_training/supermimic/trainer.py
scripts/reinforcement_learning/supermimic/train.py
scripts/reinforcement_learning/supermimic/analyze_energy_timeseries.py
scripts/reinforcement_learning/supermimic/train_velocity_only_energy_w6a_real_ppo.sh
scripts/reinforcement_learning/supermimic/train_velocity_only_energy_w6b_real_energy_ppo.sh
```

主要数据：

```text
logs/supermimic_velocity_only/energy_analysis/w6ab_comparison.json
logs/supermimic_velocity_only/energy_analysis/w3_vx1p0_energy.csv
logs/supermimic_velocity_only/energy_analysis/w6a_5500_vx1p0_energy.csv
logs/supermimic_velocity_only/energy_analysis/w6b_5500_vx1p0_energy.csv
logs/supermimic_velocity_only/wm22_energy_w6a_real_ppo_s42/w6ab_three_seed_summary.json
logs/supermimic_velocity_only/wm22_energy_w6a_real_ppo_s42/real_ppo_log.csv
logs/supermimic_velocity_only/wm22_energy_w6b_real_energy_ppo_s42/real_ppo_log.csv
```

视频：

```text
logs/supermimic_velocity_only/wm22_accel_projection_filter085_s42/
  videos_leg0p7_wheel0p5/forward_vx1p0.mp4
logs/supermimic_velocity_only/wm22_energy_w6a_real_ppo_s42/
  videos/forward_vx1p0.mp4
```

验证：

```text
52 SuperMimic unit tests passed
git diff --check passed
no remaining trainer/evaluator process
GPU released after evaluation
```

