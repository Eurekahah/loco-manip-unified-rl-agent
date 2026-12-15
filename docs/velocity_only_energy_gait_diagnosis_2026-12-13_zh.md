# 纯速度策略奇怪步态的能量与力矩分析

日期：2026-12-13  
对照：PPO 纯速度 5k、V4 20k、W3 final

补充：能量 reward 数值占比、W5a 高能耗 replay 结果和下一步 W5b 设计见文末。
完整后续实验（W6-A 真实 PPO 纠偏、W6-B 真实能量加权）和最终结论见：
`velocity_only_energy_learning_final_summary_2026-12-13_zh.md`。

## 1. 问题

需要回答：

1. SuperMimic scratch 策略的奇怪步态是不是因为效率更高；
2. 为什么 PPO 在相同任务/reward 下没有探索出这种步态；
3. 哪些关节贡献了额外耗能；
4. 如何根据分析继续实验。

## 2. 数据口径

固定命令 `vx=+1.0 m/s`，seed42，1000 control steps，20 steps warmup。

同一 AS2W-PiperX play 环境下比较：

- PPO：`model_4999.pt`，无 SuperMimic action filter；
- V4：`checkpoint_00020000.pt`；
- W3 final：`checkpoint_00005000_filter_leg0p7_wheel0p5.pt`。

逐控制步记录所有 12 腿和 4 轮：

- applied torque `τ`；
- joint velocity `q̇`；
- mechanical power `τq̇`；
- absolute work `|τq̇|dt`；
- positive / negative work；
- wheel force/contact；
- base velocity、reward 和 action。

控制步长 `dt=0.02 s`。

## 3. 总体结果

| metric | PPO | V4 | W3 final |
|---|---:|---:|---:|
| real reward / step | **0.05477** | 0.02759 | 0.04226 |
| vx | 0.9717 | 0.9782 | 1.0230 |
| contact count | **2.620** | 1.736 | 1.392 |
| total leg `Στ²dt` | **18,780** | 26,014 | 43,789 |
| total wheel `Στ²dt` | **305.6** | 509.7 | 648.0 |
| total `Στ²dt` | **19,086** | 26,523 | 44,437 |
| leg absolute work | **696.2** | 939.8 | 3,400.5 |
| wheel absolute work | **794.6** | 958.1 | 986.9 |
| total absolute work | **1,490.8** | 1,897.9 | 4,387.4 |
| absolute work / m | **78.36** | 99.09 | 219.03 |
| positive work | **1,034.7** | 1,272.3 | 2,911.5 |
| positive work / m | **54.39** | 66.43 | 145.35 |

相对 PPO：

### V4

```text
total Στ²           1.39x
total absolute work 1.27x
absolute work / m   1.26x
positive work / m   1.22x
```

### W3 final

```text
total Στ²           2.33x
leg Στ²             2.33x
wheel Στ²           2.12x
total absolute work 2.94x
leg absolute work   4.88x
wheel absolute work 1.24x
absolute work / m   2.80x
positive work / m   2.67x
```

结论：

- 奇怪步态不高效；
- W3 在同样前进速度附近比 PPO 多消耗约 2.8 倍机械功；
- 额外成本主要来自腿，尤其是 rear thigh/calf 和 front thigh；
- PPO 也不是“四轮完全不抬”，但其接触更多、机械功显著低、真实 reward 更高。

## 4. 逐关节力矩平方和机械功率

每项单位：

- `mean τ²`：关节力矩平方均值；
- `mean |P|`：平均绝对机械功率；
- `mean P+`：平均正向机械功率。

| joint | PPO τ² | V4 τ² | W3 τ² | PPO \|P\| | V4 \|P\| | W3 \|P\| | W3/PPO \|P\| |
|---|---:|---:|---:|---:|---:|---:|---:|
| FL hip | 175.9 | 54.8 | 83.9 | 2.86 | 2.25 | 4.10 | 1.43x |
| FL thigh | 183.8 | 45.6 | 253.7 | 7.39 | 3.01 | 17.48 | 2.37x |
| FL calf | 40.0 | 243.4 | 221.6 | 3.45 | 9.43 | 15.98 | 4.63x |
| FR hip | 166.5 | 43.9 | 51.7 | 2.32 | 3.13 | 4.17 | 1.80x |
| FR thigh | 181.3 | 20.9 | 473.6 | 6.87 | 1.60 | 26.04 | 3.79x |
| FR calf | 41.7 | 133.7 | 95.0 | 4.49 | 3.88 | 8.67 | 1.93x |
| RL hip | 56.2 | 14.3 | 80.7 | 1.51 | 1.00 | 4.26 | 2.82x |
| RL thigh | **10.3** | 15.8 | **491.7** | **1.48** | 1.10 | **47.81** | **32.4x** |
| RL calf | **12.4** | 247.4 | **187.1** | **1.04** | 2.77 | **14.87** | **14.3x** |
| RR hip | 66.7 | 46.4 | 43.1 | 1.91 | 2.27 | 2.09 | 1.09x |
| RR thigh | **13.1** | 107.8 | **99.5** | **1.27** | 4.37 | **11.58** | **9.1x** |
| RR calf | **11.4** | 354.6 | **154.9** | **0.97** | 13.19 | **16.63** | **17.1x** |

W3 的主要异常：

- RL thigh 平均机械功率约 PPO 的 32 倍；
- RL calf 约 14 倍；
- RR calf 约 17 倍；
- RR thigh 约 9 倍；
- FR/FL thigh 也显著增加。

W3 后腿不是被动承重，而是在做大范围、高频、双向的腿摆/蹬地动作。

## 5. 正负功

| quantity | PPO | V4 | W3 |
|---|---:|---:|---:|
| leg positive work | 261.9 | 346.2 | 2,026.9 |
| leg negative work | -434.3 | -593.7 | -1,373.7 |
| wheel positive work | 772.8 | 926.1 | 884.6 |
| wheel negative work | -21.8 | -31.9 | -102.2 |

W3 的问题不是纯“轮子多出力”，而是：

1. 腿持续注入额外正功；
2. 又有大量负功被耗散；
3. 因此净推进收益很低，机械往返成本很高；
4. 与视频中的腿摆动、单轮枢轴和身体扭转一致。

## 6. 轮接触与承载

四个轮平均接触力：

| wheel | PPO mean / std (N) | V4 mean / std (N) | W3 mean / std (N) |
|---|---:|---:|---:|
| FL | 113.9 / 79.5 | 113.8 / 120.8 | 88.6 / 99.6 |
| FR | 118.3 / 78.3 | 52.2 / 95.4 | 102.2 / 156.0 |
| RL | 31.6 / 52.5 | 35.4 / 80.7 | 56.6 / 125.2 |
| RR | 33.6 / 56.2 | 96.9 / 125.4 | 59.1 / 167.4 |

PPO 是前轮重载、后轮辅助的三轮/四轮滚动结构，接触更连续。
W3 接触均值更低、波动更大，且四轮承载切换更剧烈。

## 7. 为什么它还学到这种步态

它是 scratch，没有 teacher、BC 或 anchor。步态来自 actor 对 world-model imagined reward 的 BPTT 优化，而不是复制 PPO 动作。

更具体地：

1. 速度目标对多种腿/轮组合是欠约束的；
2. 19 项 reward 已有 torque/power/acceleration/contact 惩罚，但 actor 看到的是 WM 预测，不是真实 Isaac 物理；
3. W3 WM 的 joint velocity、leg torque、wheel contact force 仍有明显误差；
4. actor 可以找到“真实速度跟踪尚可、imagined 成本偏低”的动作；
5. projection/filter 又改变了动作空间的局部几何，使优化落在不同的 wheel-leg 分工；
6. 这是较低真实 reward 的局部解，不是高奖励的隐式节能步态。

## 8. 为什么 PPO 没有探索出这种步态

不是 PPO 在结构上不能表示它，而是它在这个 reward 下没有优势：

- PPO 在真实 Isaac 环境采样，torque/power/contact/acceleration 成本是真实值；
- PPO 使用 on-policy 数据和 trust region，偏离稳定滚动区的奇怪动作必须立即提高真实 return；
- W3 的奇怪步态 real reward 为 `0.0423`，PPO 为 `0.0548`；
- W3 机械功约 PPO 的 2.8 倍；
- 因此 PPO 的长时真实探索会抑制而非强化这种步态。

PPO 当然可能在有限探索中短暂产生类似动作，但它不会形成局部最优；SuperMimic BPTT 则会放大 WM 对成本和接触的建模偏差。

## 9. W4 aux3× 实验结果

为验证“提高 WM auxiliary loss 是否能减少真实能耗”，从 W3 final resume 500 iteration：

```text
wm_aux_loss_scale=3.0
leg filter alpha=0.7
wheel filter alpha=0.5
```

训练内：

- contact force RMSE 初期下降，但后段重新升到约 `67.3 N`；
- leg torque RMSE 后段约 `5.51`；
- training reward 从约 `0.0395` 降到 `0.0354`；
- 出现周期性退化。

seed42 fixed-command：

| checkpoint | 三轴和 | reward | contact | action rate | torque penalty | power penalty |
|---|---:|---:|---:|---:|---:|---:|
| W3 final baseline | **0.23541** | **0.04165** | 1.571 | **-0.01726** | -0.06431 | -0.003820 |
| W4 5250 | 0.25049 | 0.03794 | 1.525 | -0.02730 | -0.07549 | -0.00439 |
| W4 5500 | 0.34020 | 0.03447 | 1.443 | -0.03457 | -0.08264 | -0.00488 |

W4 没有改善真实策略，停止该分支。

## 10. 下一步实验设计

单纯提高 aux group loss 已经失败，下一步应改变采样/优化目标，而不是继续加权重。

建议 W5 分两阶段：

### W5a：contact/energy-focused replay

保持 strict 19 term 权重和 WM 接口，仅改变 replay：

- 50% uniform；
- 50% 选自高真实 `|τq̇|`、高 contact variance、高 WM contact error 的窗口；
- 不增加 reward term/head；
- 从 W3 final resume 500-1000 iteration；
- 评估 real mechanical work/m、contact、tracking。

目的：让 WM 和 actor 看到当前策略真实忽略的高成本接触区，而不是用全局 aux scale 稀释速度/重力误差。

### W5b：real-cost calibrated imagined reward

只在 W5a 仍失败时启动，作为明确改变 19 项等价性的独立分支：

- 用 W3/PPO 对照学习 imag/real scale；
- 对 `joint_torques_l2`、`joint_power`、`joint_acc_l2` 使用 pessimistic correction；
- 必须报告为 W5b，不再声称 strict 19 项 reward 完全对齐；
- 目标不是单纯降低 torque，而是达到 PPO 的 reward/energy ratio。

### 验收新增指标

- total and leg/wheel `Στ²`；
- `Σ|τq̇|` per meter；
- positive/negative work；
- per-joint power table；
- contact count/force mean/std；
- real reward；
- action rate；
- fixed-command MAE/fall。

## 11. 产物

逐关节能量数据：

```text
logs/supermimic_velocity_only/energy_analysis/ppo_vx1p0_energy.csv
logs/supermimic_velocity_only/energy_analysis/v4_vx1p0_energy.csv
logs/supermimic_velocity_only/energy_analysis/w3_vx1p0_energy.csv
```

低速/转向逐关节数据：

```text
logs/supermimic_velocity_only/energy_analysis/{ppo,v4,w3}_{vx0p2,wz0p5}.csv
```

W4：

```text
logs/supermimic_velocity_only/wm22_energy_w4_aux3_s42/
```

## 12. 为什么“有 energy reward”仍然学不到

### 12.1 能量 reward 确实存在

在 `vx=+1.0`，W3 训练终点的 imagined energy terms：

| term | imagined / step |
|---|---:|
| action rate | -0.000676 |
| joint torque² | -0.001494 |
| leg acceleration | -0.000351 |
| wheel acceleration | -0.000255 |
| leg power | -0.000082 |
| **energy total** | **-0.002858** |

同策略真实 fixed-command 按相同 reward 公式计算：

| term | real / step |
|---|---:|
| action rate | -0.000333 |
| joint torque² | -0.001119 |
| leg acceleration | -0.000443 |
| wheel acceleration | -0.000348 |
| leg power | -0.000070 |
| **energy total** | **-0.002312** |

所以能量项不是零，也不是整体严重缺失。相反：

- imagined torque² 比 real 更大；
- imagined action rate 约为 real 的 2 倍；
- accelerations 约低 20–27%；
- 总 imagined/real energy penalty 只相差约 24%。

### 12.2 但能量信号占比很小

在 vx=1 的每步 reward 中：

| policy | real reward | energy penalty | energy / reward |
|---|---:|---:|---:|
| PPO | 0.05477 | -0.000775 | -1.41% |
| V4 | 0.02759 | -0.001302 | -4.72% |
| W3 | 0.04225 | -0.002312 | -5.47% |

W3 比 PPO 多出的能量惩罚约 `-0.00154/step`，只解释了 W3/PPO reward 差
`0.01252/step` 的约 12.3%。剩余差距主要来自：

- velocity tracking；
- contact；
- action/phase；
- termination 和状态分布；
- 整体步态质量。

因此不能把问题简化成“energy 权重完全没给”。

### 12.3 真正的问题是优化路径

SuperMimic 当前 actor 更新是：

```text
actor action
  -> differentiable WM
  -> 32-step imagined reward
  -> direct BPTT actor update
```

它和 PPO 的区别不是 reward 表，而是优化问题：

1. PPO 每一步都从真实 Isaac 环境得到 reward，energy/contact 与 action 的因果关系准确；
2. PPO 用 on-policy batch 和 trust region，在策略分布层面比较动作；
3. SuperMimic 只沿当前 actor 的局部 deterministic trajectory 对 WM 求梯度；
4. actor 没有显式 second-order trust region，也没有用真实环境纠偏；
5. 32-step BPTT 中能量项只占总 return 很小部分，远端梯度容易淹没；
6. WM 的 torque、contact 和 joint velocity 虽然分开预测得尚可，但联合相位/乘积仍不准确；
7. 一旦 actor 形成 wheel-leg 混合局部盆地，继续短程 BPTT 会在该盆地内改善，而不是跨越到 PPO 的滚动策略。

这不是“效率奖励完全缺失”，而是：

```text
局部可微想象优化
  + 弱能量信号
  + 不完美动力学
  + 无 PPO trust region/on-policy 纠偏
  = 高耗能局部解
```

## 13. W4/W5a 为什么都失败

### W4：aux loss 3x

结果：

| checkpoint | 三轴和 | reward | contact |
|---|---:|---:|---:|
| W3 final | **0.2354** | **0.04165** | 1.571 |
| W4 5250 | 0.2505 | 0.03794 | 1.525 |
| W4 5500 | 0.3402 | 0.03447 | 1.443 |

aux RMSE 初期短暂下降，随后随 policy 分布变化上升。仅提高 auxiliary group loss 没有让
actor 选择低能耗动作。

### W5a：高真实功率/接触 replay

从 W3 final resume 500 iteration，保持 strict 19 reward，只改变 replay：

```text
50% uniform
50% archive:
  real leg power > 1.3 * running EMA
  or contact force > 120 N
  or low return / done / high WM error
```

到 5500：

- contact-force RMSE 约 `68.2 N`；
- leg torque RMSE 约 `5.56`；
- training reward 约 `0.03535`；
- seed42 fixed command：

```text
MAE sum = 0.31366
reward   = 0.03616
contact  = 1.488
```

W5a 也失败。说明仅把高成本窗口更多送入 replay，仍不足以改变 actor 的局部最优。

## 14. 下一步 W5b：real-cost calibration

证据表明 W4/W5a 已排除：

- 单纯放大 aux loss；
- 单纯提高高能耗 replay 比例。

下一阶段必须改变 imagined reward 的成本校准，而不是继续改 replay：

### 方案

从 W3 final 或最佳 checkpoint resume，独立 W5b：

```text
velocity / posture reward: 保持原权重
energy effective multiplier:
  joint_torques_l2: 3x
  joint_power:      5x
  joint_acc_l2:     3x
  joint_acc_wheel:  2x
```

这只是诊断性 pessimistic cost，不是 strict 19-term equivalence。

### 关键校准来源

不要手工固定倍率作为最终方案。先每 100 iteration 记录：

- imagined/real torque²；
- imagined/real leg power；
- imagined/real action rate；
- imagined/real joint/wheel acceleration；
- contact force。

再根据 `real_cost / imagined_cost` 更新倍率，目标是让 imagined cost 与真实 cost
的均值比进入近似 `[0.8, 1.2]`。

### W5b 验收

- fixed-command MAE sum ≤ 0.243；
- reward ≥ W3 final `0.04164`，目标接近 PPO `0.0548`；
- contact ≥ 2.0；
- total `Σ|τq̇|/m` 至少下降 30%；
- 后腿 absolute work 至少下降 30%；
- action rate 不高于 W3 final；
- 视频无单轮枢轴；
- fall = 0。

在 W5b 验证前，不应继续 W1/V4 式长训练，也不应再通过增加 iteration 期待自动跳出局部盆地。

## 15. W5b 实际结果：成本放大没有解决局部盆地

W5b 配置：

```text
imagined joint_torques_l2: 3x
imagined joint_power:      5x
imagined leg_acc_l2:       3x
imagined wheel_acc_l2:     2x
```

从 W3 final 训练 500 iteration，固定 19 项真实 evaluator 不变。

### fixed-command seed42

| run | 三轴和 | reward | contact |
|---|---:|---:|---:|
| W3 final | **0.2354** | **0.04165** | 1.571 |
| W5b 5500 | 0.2833 | 0.03932 | 1.608 |

W5b：

- contact 有轻微改善；
- torque/power reward term 看似改善；
- 但 tracking 明显退化，reward 下降。

### 真实逐关节能量

`vx=+1.0`：

| metric | PPO | W3 final | W5b 5500 |
|---|---:|---:|---:|
| reward | **0.05477** | **0.04226** | 0.03702 |
| vx | 0.972 | 1.023 | 0.901 |
| contact | **2.620** | 1.392 | 1.341 |
| total `Στ²dt` | **19,086** | 44,437 | 48,440 |
| absolute work | **1,491** | 4,387 | 4,713 |
| absolute work / m | **78.36** | 219.03 | **267.18** |
| positive work / m | **54.39** | 145.35 | 154.36 |

因此 W5b 在高速度下真实能耗反而恶化约 22%。惩罚放大只是驱动 actor 找到另一个
imagined-cost 较低、真实效率仍差的局部动作。

## 16. 更深层结论

SuperMimic 学不到低能耗行为不是因为没有 energy reward，而是因为当前优化器缺少：

1. 真实环境 on-policy 反馈；
2. policy distribution 层面的 trust region；
3. 对 WM 误差的 uncertainty/pessimism；
4. 足够强的状态价值梯度；
5. 从当前高耗能吸引域逃逸的机制。

单纯增加：

- energy weight；
- aux loss；
- high-cost replay；

都没有解决。

下一步不应继续在“改一个 scalar weight”上迭代。应进入独立的 policy-optimization 实验：

### W6-A：real-environment corrective fine-tune

保留 W3 actor 作为初始化，在真实 Isaac env 上用 PPO/PPORoA 小学习率 fine-tune：

- 不是 scratch；
- 不是 teacher distillation；
- 用真实 reward 纠正 WM 局部偏差；
- 评估 fixed-command energy/contact/tracking。

这直接回答“PPO 机制是否能逃出该局部盆地”。

### W6-B：WM ensemble disagreement pessimism

若必须保留纯 model-based 训练：

- 增加 ensemble disagreement 作为 cost uncertainty；
- 对高 disagreement 的 imagined energy/contact 降低信任；
- 不增加 learned reward head；
- 需要新 replay 和诊断设计。

优先级 W6-A 更高，因为当前证据已经明确指向 training signal / optimizer，而不是 reward
表本身。
