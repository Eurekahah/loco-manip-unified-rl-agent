# AS2W-PiperX wheel-only scratch S3 记录（2026-12-06）

## 目的

独立验证“只有四个轮动作可学习、12 个腿动作固定为零”时，SuperMimic-style
WM-RL 能否从完全随机初始化学会纯 vx 滚动控制。该实验用于判断核心滚动控制
本身是否可学，并与 S1 的 16 维腿轮联合控制对照。

## 协议

- task：`Supermimic-AS2W-PiperX-Scratch-v0`；
- actor、WM、critic 随机初始化，所有外部路径为空；
- strict scratch，无 teacher/BC/DAgger/anchor/resume；
- compact observation `49`，history `5 x 49`，goal 为直接 body-frame vx；
- 4096 envs，horizon 32，WM window 8，WM-only 1000 iter；
- actor 每轮更新，action noise 0.25，wheel noise 0.3；
- `hold_legs=true`，12 个腿动作固定为 0；
- 20% zero、80% pure vx；
- milestone：5k/10k/20k。

## 路径

```text
logs/supermimic/2026-12-05_scratch_wheel_only_vx/
checkpoints/supermimic_scratch/wheel_only_vx/
scripts/reinforcement_learning/supermimic/train_scratch_wheel_only.sh
```

## 完成状态

正式 4096-env 训练已于 2026-12-06 05:52（Asia/Shanghai）启动。actor 从
1000 iter 后开始更新；截至 2440 iter，reward 和 WM loss 均有限，GPU 显存约
10 GB。至少跑到 10k 后再做固定命令和 20 秒生存评测，不用早期训练 reward
下结论。

### 3000 iter 诊断

250 steps（5 s）固定命令、`actor_ema`：

| vx cmd | vx mean | abs error | fall |
|---:|---:|---:|---:|
| -1.0 | -0.914 | 0.086 | 0 |
| -0.5 | -0.589 | 0.089 | 0 |
| 0.0 | 0.000 | 0.020 | 0 |
| 0.5 | 0.529 | 0.047 | 0 |
| 1.0 | 0.734 | 0.266 | 0 |

平均 vx 绝对误差约 `0.101`，已清楚出现双向滚动；`vx=1` 仍明显欠速。

### 5000 iter 正式 20 秒

| vx cmd | vx mean | vx abs error | fall | timeout |
|---:|---:|---:|---:|---:|
| -1.0 | -0.965 | 0.036 | 0 | 0.00102 |
| -0.5 | -0.545 | 0.047 | 0 | 0.00102 |
| 0.0 | -0.023 | 0.029 | 0 | 0.00102 |
| 0.5 | 0.520 | 0.029 | 0 | 0.00102 |
| 1.0 | 0.935 | 0.065 | 0 | 0.00102 |

20 秒平均 vx 绝对误差约 `0.0415`，五档零摔倒。短测与长测存在差异，
说明 wheel-only 仍有零速/低速漂移，但核心滚动控制方向已经成立。

对同一 5k checkpoint 直接给纯 yaw 命令（5 s 诊断），`wz=-1/-0.5/0.5/1`
的实测 `wz` 仅约 `0.002/0.003/0.003/0.004 rad/s`，对应误差
`1.002/0.503/0.497/0.996 rad/s`。这与训练分布一致：本轮 S3 只训练了 pure vx，
不能宣称 wheel-only 已学会 yaw。三维覆盖由后续 S2 验证。

### 10000 iter 正式 20 秒

| vx cmd | vx mean | vx abs error | fall | timeout |
|---:|---:|---:|---:|---:|
| -1.0 | -0.958 | 0.042 | 0 | 0.00102 |
| -0.5 | -0.530 | 0.034 | 0 | 0.00102 |
| 0.0 | -0.006 | 0.011 | 0 | 0.00102 |
| 0.5 | 0.475 | 0.030 | 0 | 0.00102 |
| 1.0 | 0.926 | 0.074 | 0 | 0.00102 |

10k 平均 vx 绝对误差约 `0.0382`，五档均零摔倒，WM loss 约 `9.33`。
训练在 10k milestone 后按计划停止，没有续跑到 20k。

产物：

```text
checkpoints/supermimic_scratch/wheel_only_vx/checkpoint_00010000.pt
checkpoints/supermimic_scratch/wheel_only_vx/best_iter10000_actor_ema_jit.pt
```

checkpoint SHA-256：

```text
66535167331bdbf80db27b0f1ea432b8b2c238cad5cbc0dd61aadcad2936e9c1
```

训练曲线视频：

```text
recordings/supermimic_scratch_wheel_only/s3_training_curves_12s_h264.mp4
```

结论：四轮单独学习可以形成稳定 pure-vx 双向滚动，且 5k 的 vx 精度已经接近
联合 S1；在 pure-vx 上，失败并不来自“轮控制本身不可探索”。这组策略没有训练
yaw/vy，不能用于全向能力结论。
