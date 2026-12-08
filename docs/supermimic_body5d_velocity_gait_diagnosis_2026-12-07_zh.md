# Body5D 默认姿态速度跟踪与步态失败诊断（2026-12-07）

## 最终判定

本诊断用于解释为什么 Body5D 实验最终被拒绝。速度跟踪和零摔倒率不能代表
行为正确：正 vx 时四轮动作符号分裂，actor 将动作预算转移到腿；强制腿动作
归零后正向速度基本消失。该策略虽然能完成部分固定命令，但没有恢复 PPO
对照中的轮主导滚动行为，因此未通过遥操部署验收。

## 目的

固定 body pose 为默认值：

```text
height = 0.4466 m
pitch = 0 rad
roll = 0 rad
```

只测试速度跟踪，并分析为什么纯 vx 命令会出现明显腿动作。

## 速度命令矩阵

checkpoint：

```text
checkpoints/supermimic_scratch/body5d_strict_highbody/checkpoint_00005000.pt
```

共 53 条命令，seed 42/43/44，每条 1000 steps（20 s）：

- 24 条 pure vx/vy/wz，速度 `±0.25/±0.5/±0.75/±1.0`；
- 12 条 xy 组合；
- 16 条 xyz 组合；
- 1 条 zero command。

全部 159 条 rollout `fall_rate=0`、`survival_rate=1`。

### 分组速度误差

| group | commands | vx | vy | wz | height | pitch |
|---|---:|---:|---:|---:|---:|---:|
| pure vx | 8 | **0.0368** | 0.0239 | 0.0821 | 0.0269 | 0.0028 |
| pure vy | 8 | 0.0518 | **0.0643** | 0.1052 | 0.0263 | 0.0054 |
| pure wz | 8 | 0.0418 | 0.0310 | **0.0802** | 0.0257 | 0.0034 |
| xy | 12 | 0.0642 | 0.0753 | 0.1258 | 0.0257 | 0.0064 |
| xyz | 16 | 0.0905 | 0.1035 | 0.1573 | 0.0253 | 0.0067 |
| zero | 1 | 0.0380 | 0.0246 | 0.0634 | 0.0251 | 0.0036 |

pure vx 分速度结果：

| command | actual vx | abs error | action abs |
|---:|---:|---:|---:|
| -1.00 | -1.0236 | 0.0301 | 1.569 |
| -0.75 | -0.7626 | 0.0243 | 1.295 |
| -0.50 | -0.4975 | 0.0215 | 1.014 |
| -0.25 | -0.2454 | 0.0286 | 0.718 |
| +0.25 | +0.2481 | 0.0359 | 0.670 |
| +0.50 | +0.4775 | 0.0441 | 0.735 |
| +0.75 | +0.7582 | 0.0460 | 0.817 |
| +1.00 | +1.0510 | 0.0637 | 0.929 |

速度能力本身结论明确：pure vx 最好，纯 vy 和三维组合明显更难，但所有命令
都能稳定完成。

## 步态对照

使用相同 Body5D scratch environment、相同 6 条命令、seed 42：

```text
vx = -1.0, -0.5, 0.25, 0.5, 1.0, 0
height = 0.4466
pitch = 0
```

对照策略：

- SuperMimic 5k actor EMA；
- H85D435 PPO teacher `model_19999.pt`。

### 关键指标

以 vx=+1.0 为例：

| metric | SuperMimic | PPO teacher |
|---|---:|---:|
| body height | 0.4726 m | 0.4378 m |
| mean wheel center z | 0.0943 m | 0.0826 m |
| wheel relative lift > 5 mm | 23.3% | 13.1% |
| wheel relative lift > 10 mm | 1.0% | 1.0% |
| wheel relative lift > 20 mm | 0% | 0% |
| wheel air fraction | 65.5% | 43.4% |
| all-four-wheel contact fraction | 0.8% | 4.2% |
| leg action standard deviation | 0.365 | 0.188 |
| leg action dominant frequency | 2.91 Hz | 4.44 Hz |
| real reward | 0.0357 | 0.0531 |

轮动作均值：

| command | SuperMimic wheel actions | PPO wheel actions |
|---|---|---|
| vx=-0.5 | `[-1.99, -0.97, -1.46, -1.90]` | `[-1.40, -1.19, -0.98, -0.94]` |
| vx=+0.5 | `[-0.50, -0.09, +0.31, -1.04]` | `[+0.82, +1.56, +1.69, +1.53]` |
| vx=+1.0 | `[-0.29, +0.18, +0.93, -0.89]` | `[+1.61, +2.66, +2.90, +2.78]` |

最重要的异常是：

- 负 vx 时 SuperMimic 的四个轮动作基本同向；
- 正 vx 时四个轮动作符号分裂，部分轮甚至反转；
- 同时腿动作方差显著增大；
- PPO 在正 vx 时四轮仍全部同向，并将动作主要分配给轮。

vx=1 时两者总动作幅值都约 0.93，但分配完全不同：

| action group | SuperMimic | PPO |
|---|---:|---:|
| leg action abs mean | 1.008 | 0.419 |
| wheel action abs mean | 0.569 | 2.485 |

因此差异不是 SuperMimic 单纯动作更大，而是它把控制预算从轮转移到了腿。

## 腿动作是否必要

增加诊断参数：

```text
--zero_leg_actions
```

保留 actor 的轮动作，强制 12 个腿动作归零：

| vx command | normal vx error | zero-leg vx error |
|---:|---:|---:|
| -1.0 | 0.0383 | 0.5668 |
| -0.5 | 0.0183 | 0.2031 |
| +0.25 | 0.0369 | 0.2500 |
| +0.5 | 0.0433 | 0.5000 |
| +1.0 | 0.0728 | 1.0000 |

腿动作归零后，正 vx 几乎完全失去前进能力；负 vx 也明显退化。说明当前 actor
确实依赖腿辅助推进，而不是仅靠四轮滚动。

## 为什么没有 feet_air_time 仍会抬腿

`feet_air_time` 权重为 0，且 active reward list 中没有该项。但这并不会禁止
腿动作。原因是：

1. actor 的 16 维动作中有 12 维就是腿关节位置，零输出才代表默认站姿；
2. SuperMimic actor 直接优化 world-model imagined reward，而不是真实环境
   reward；
3. imagined reward 包含速度、姿态、action rate 和 joint acceleration，
   但不包含轮地接触、feet air time、contact force 或 torque；
4. compact actor state 没有四个轮的独立接触/高度，只有平均 body height；
5. 因此“腿辅助滚动”在真实环境中会损失真实 reward，但在 WM reward 中可能
   被当成有效的速度控制；
6. 真实任务里的 `feet_contact_without_cmd` 只在命令范数 `<0.5` 时奖励首次
   触地，对 vx=±1 不提供约束；
7. `undesired_contacts` 排除了轮体本身，直接失去轮接触不构成该项惩罚；
8. `contact_forces` 只惩罚超过阈值的接触力，并没有“所有轮必须保持接触”的
   目标。

此外，正 vx 的轮动作不协调说明这是随机初始化探索后形成的非对称局部最优，
不是 command sampling 的正负偏置：采样器对 vx 使用完整对称区间。四个轮轴
也都在 URDF 中统一为 `(0, 1, 0)`。

## 物理上是否真的“抬脚”

SuperMimic 的轮心相对最低轮通常只抬高几毫米。vx=1 时：

- 相对抬高 >5 mm：23.3%；
- 相对抬高 >10 mm：1.0%；
- 相对抬高 >20 mm：0%。

所以视觉上明显的“抬腿”主要是髋/大腿/小腿在持续做非周期补偿动作，轮体并没有
形成大幅 swing foot gait。接触力却出现明显重分配：vx=1 时四轮平均力约
`[70, 83, 46, 32] N`，而 PPO 约 `[77, 80, 76, 74] N`。当前策略更像前轮承重、
后轮卸载并用腿辅助推进。

## 结论与下一轮建议

当前现象不是 `feet_air_time` 缺失造成的“步行奖励漏洞”，而是：

```text
腿动作没有被动作空间或 imagined reward 限制
+ 训练分布是对称的
+ WM 无法感知轮地接触
+ 真实 reward 中的接触/力/力矩代价没有进入 actor 梯度
→ 正 vx 形成腿辅助滚动局部最优
```

下一轮若要恢复 PPO 式四轮滚动，建议做独立实验：

1. 增加 `leg_action_l2` 或 `leg_joint_velocity_l2`，仅在默认 body pose、
   非楼梯任务中启用；
2. 对纯 vx/vy 增加四轮动作一致性惩罚，例如惩罚
   `std(wheel_action[12:16])` 或要求平均符号一致；
3. 增加“所有轮保持接触”的 real/imagined 代理；若进入 imagined reward，
   必须把轮接触状态或各轮相对高度加入 WM state；
4. 对 positive vx 单独做 warm-start 或课程，验证是否只是对称性破缺；
5. 保留 `--zero_leg_actions --trace_output` 作为回归测试，检查后续策略是否
   重新学会轮主导滚动。

## 文件

```text
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/eval_velocity_default_pose/
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/gait_analysis/
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/gait_analysis/gait_summary_same_task.json
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/gait_analysis/zero_leg_actions/seed42.log
```
