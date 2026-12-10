# SuperMimic 世界模型收敛曲线：两个 WM run

PPO 实验没有世界模型，因此这里比较两个实际包含 WM 的 SuperMimic-style run：

- **Velocity-only official-style**：当前 A，5k iterations，无 WM-only warmup；
- **Scratch-3D PPO-reward-aligned**：上一轮 PPO reward 对齐的三维速度 scratch，
  10k iterations，前 1000 iterations 为 WM-only warmup。

两个 run 的任务和 actor 数据分布并不完全相同，因此曲线用于观察 WM 随训练数据
分布变化的趋势，不能把最终 loss 绝对值解释成完全同口径的模型精度排名。

![WM convergence](imgs/supermimic_wm_convergence_two_runs_2026-12-10.png)

左图为 `wm_loss`，即归一化状态维度的训练平方误差之和；右图为 `wm_err8`，
即 8-step imagined rollout 的归一化 RMSE。纵轴使用对数尺度。浅色细线是每 20
iteration 的原始日志，粗线是 5 点中心移动平均，末端 marker 使用原始最终值。

## 关键数值

| run | iterations | wm_loss 最小值 | wm_err8 最小值 | 1k 时 WM loss / err8 | 2k 时 WM loss / err8 | 5k 时 WM loss / err8 | 最终 WM loss / err8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Velocity-only official-style | 5,000 | 0.1354 @40 | 0.0477 @40 | 13.285 / 0.444 | 19.310 / 0.619 | 37.818 / 0.801 | 37.818 / 0.801 |
| Scratch-3D PPO-reward-aligned | 10,000 | 10.087 @1020 | 0.3739 @1100 | 10.160 / 0.378 | 11.610 / 0.513 | 18.668 / 0.631 | 17.923 / 0.602 |

## 解读

1. 两个 run 都没有表现出“loss 单调下降并稳定”的曲线。
2. Scratch-3D 在 1000 iteration 左右的 WM-only warmup 阶段能看到下降和最低点；
   actor 开始更新后，数据分布变难，WM loss 和 8-step RMSE 再次上升，之后在高位
   缓慢波动。
3. Velocity-only official-style 没有 WM-only warmup，actor 从训练开始就改变采样
   分布。因此其起点很低，但 loss 随策略探索快速上升；这不能直接解释为 WM 参数
   发散。
4. 真正判断 WM 是否可用仍然需要固定数据上的 open-loop rollout；训练日志中的
   `wm_loss`/`wm_err8` 会受到当前 actor 数据分布变化影响。

## 产物

- 图片：`docs/imgs/supermimic_wm_convergence_two_runs_2026-12-10.png/.svg`
- 绘图脚本：`scripts/reinforcement_learning/supermimic/plot_wm_convergence_two_runs.py`
- A 日志：`logs/supermimic_velocity_only/official_velocity_only_s42/train_log.csv`
- S3D 日志：`logs/supermimic/2026-12-09_scratch_s3d_ppo_reward/train_log.csv`

复现命令：

```bash
docker exec isaaclab230-dev bash -lc '
cd /workspace/loco-manip-unified-rl-agent &&
/isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/plot_wm_convergence_two_runs.py
'
```
