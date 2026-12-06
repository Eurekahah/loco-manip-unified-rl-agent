# AS2W-PiperX scratch S2 三维速度记录（2026-12-06）

## 目的

S1 只证明纯 vx。S2 从新的随机初始化直接学习完整 body-frame
`[vx, vy, wz]`，不复用 S1 actor、WM 或 critic。

## 实验入口

```text
task: Supermimic-AS2W-PiperX-Scratch-3D-v0
train: scripts/reinforcement_learning/supermimic/train_scratch_s2_3d.sh
eval: scripts/reinforcement_learning/supermimic/eval_scratch_s2_3d.sh
logs: logs/supermimic/2026-12-06_scratch_s2_3d/
checkpoints: checkpoints/supermimic_scratch/s2_3d/
```

## 协议

- actor/WM/critic 全部随机；strict scratch；
- compact observation 49、history `5 x 49`、goal 直接三维命令；
- 简单 reset（x/y/yaw），先不叠加 roll/pitch/push；
- vx/vy/wz ranges 均为 `[-1, 1]`；
- command mix：10% zero、40% pure vx、10% pure vy、20% pure yaw，
  剩余 20% uniform；
- 4096 envs，horizon 32，WM-only 1000 iter，action noise 0.3；
- 5k/10k/20k checkpoint。

## 状态

3D task 和训练/evaluator smoke 已通过；scratch 审计确认三个模型均为随机
初始化。正式训练将在 wheel-only S3 结束后启动，避免 16 GB GPU 上并行训练
造成 OOM。

## 2000 iter 轴诊断

正式 S2 已于 2026-12-06 16:07（Asia/Shanghai）启动。2k checkpoint 的
250-step 轴探针显示明显非对称冷启动：

| axis | commands | measured | mean abs error | fall |
|---|---|---|---:|---:|
| vx | `-1/-0.5/0/0.5/1` | `-0.303/-0.099/0.045/0.136/0.252` | 0.498 | 0 |
| vy | `-1/-0.5/0/0.5/1` | `-0.008/-0.007/0.014/0.005/0.005` | 0.604 | 0 |
| wz | `-1/-0.5/0.5/1` | `-0.859/-0.469/0.039/0.035` | 0.436 | 0 |

负向 vx/yaw 已形成动作，正向 vx/yaw 仍弱，vy 基本未学。2k 训练内误差
`vx/vy/wz≈0.24/0.19/0.31` 的下降也不能替代固定命令结论。继续跑到 5k/10k，
判断是否只是探索时序问题。

## 5000 iter 固定命令

14 个 pure-axis 命令、1000 steps（20 s），全部零摔倒：

| axis | mean abs error | 典型实测 |
|---|---:|---|
| vx | 0.0833 | `-1→-0.828`, `1→0.960` |
| vy | 0.0994 | `-1→-0.792`, `1→0.885` |
| wz | 0.1159 | `-1→-0.985`, `1→0.992` |

6 个 combined `[vx,vy,wz]` 命令、20 s，也全部零摔倒：

| vx/vy/wz cmd | measured vx/vy/wz | error vx/vy/wz |
|---|---|---|
| `0.5/0.5/0.5` | `0.473/0.504/0.522` | `0.071/0.061/0.134` |
| `0.5/-0.5/0.5` | `0.636/-0.610/0.384` | `0.147/0.121/0.198` |
| `0/0.5/0.5` | `0.121/0.483/0.514` | `0.136/0.071/0.146` |
| `-0.5/0.5/-0.5` | `-0.561/0.407/-0.448` | `0.098/0.100/0.127` |
| `0/-0.5/-0.5` | `0.012/-0.438/-0.478` | `0.094/0.094/0.156` |
| `0/0.5/-0.5` | `-0.070/0.485/-0.455` | `0.096/0.052/0.133` |

combined 平均误差为 `vx 0.107 / vy 0.083 / wz 0.149`。5k 时已经明确证明：
完全随机初始化的 WM-RL 学会完整 body-frame 三维速度控制，而不依赖任何
外部 actor/teacher。训练继续到 10k，用于最终 checkpoint 和多 seed 验收。

## 完成状态与最终选择

正式 S2 在 10k milestone 后按计划停止：

- 墙钟 `7,712.151 s`（约 `2 h 9 min`）；
- `20,742,144` environment steps；
- actor 更新 `9,000` 次；
- WM normalized loss `18.74`；
- 训练内 `vx/vy/wz` 平均绝对误差约 `0.0878/0.0849/0.2507`。

### 三 seed 12 个 20 秒正式评测

每个 seed 覆盖 14 个 pure-axis 命令和 6 个组合命令（共 20 条），
1000 steps。所有 seed、checkpoint 和命令均零摔倒。

| checkpoint | 全部 20 命令平均 vx/vy/wz 误差（seed 平均） | 组合 6 命令平均 vx/vy/wz 误差 |
|---|---|---|
| 5k | **0.0919 / 0.0670 / 0.1346** | **0.1101 / 0.0727 / 0.1521** |
| 10k | 0.0692 / 0.0947 / 0.1665 | 0.0941 / 0.1364 / 0.2324 |

10k 改善了 vx/yaw 的部分轴指标，但明显损害 vy 与组合控制；因此部署选择
5k 的 balanced checkpoint，而不是机械选择最后 checkpoint：

```text
checkpoints/supermimic_scratch/s2_3d/best_balanced_iter5000.pt
checkpoints/supermimic_scratch/s2_3d/best_balanced_iter5000_actor_ema_jit.pt
```

5k checkpoint SHA-256：

```text
c4fe5fbbad1982e9dde569507345f3b82a7750a0c4bed650a702a71f9ed81b5d
```

选中 5k checkpoint 时的实际训练成本为 `3,609.562 s`（约 `1 h 0 min`）、
`10,502,144` environment steps、`4,000` 次 actor 更新。

10k checkpoint SHA-256：

```text
859e159ac5b33f8f6d28b5f810231f132f649e07e92289e68cd461749e14b548
```

WM 8-step normalized RMSE：5k `0.684`，10k `0.665`；lin-vel RMSE 分别
`0.0576/0.0567`。长训 WM 基本稳定，但策略在 5k 后出现显著的多轴性能权衡。

### hard-H85 泛化

不继续训练，把 balanced 5k 放到原
`Supermimic-AS2W-PiperX-H85D435-v0`，启用 roll/pitch、初速度、外力和周期
push，运行同样 20 条命令 × 1000 steps。全部 `fall_rate=0`：

| command group | vx error | vy error | wz error |
|---|---:|---:|---:|
| pure vx | 0.0761 | 0.0372 | 0.1142 |
| pure vy | 0.1111 | 0.1256 | 0.1786 |
| pure yaw | 0.0699 | 0.0658 | 0.1151 |
| combined | 0.1162 | 0.0703 | 0.1629 |
| 全部 20 条 | 0.0956 | 0.0750 | 0.1451 |

复杂 reset/push 下精度有小幅变差，但仍全部零摔倒，说明 balanced 5k 的三维
速度策略没有依赖简单 reset。

产物：

```text
recordings/supermimic_scratch_s2/best_balanced_iter5000_combined_12s_h264.mp4
recordings/supermimic_scratch_s2/s2_training_curves_12s_h264.mp4
```

### 单轴方向视频

以下视频均使用 balanced 5k 策略，单环境、640×360、10 秒（500 steps）：

| 命令 | 实测 vx/vy/wz | 摔倒 |
|---|---|---|
| `vx=+0.5` | `0.505/0.000/-0.003` | 0 |
| `vx=-0.5` | `-0.607/-0.010/-0.018` | 0 |
| `vy=+0.5` | `0.009/0.472/-0.000` | 0 |
| `vy=-0.5` | `-0.045/-0.464/-0.027` | 0 |
| `wz=+0.5` | `-0.002/0.033/0.479` | 0 |
| `wz=-0.5` | `-0.075/-0.019/-0.484` | 0 |

视频目录：

```text
recordings/supermimic_scratch_s2/axes/
```
