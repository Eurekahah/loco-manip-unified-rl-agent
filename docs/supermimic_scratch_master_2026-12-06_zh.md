# AS2W-PiperX SuperMimic scratch 总报告（2026-12-06）

## 核心结论

已完成不依赖 PPO actor、BC actor、已有 SuperMimic actor、在线 teacher、
behavior anchor 或 resume checkpoint 的 SuperMimic-style WM-RL 训练，
并从完全随机初始化学会 AS2W-PiperX 的 body-frame 三维速度跟踪。

最终 balanced 结果是 S2 5k checkpoint：三个 eval seed、20 条 fixed
commands（14 纯轴 + 6 组合）、每条 20 秒，全部零摔倒。20 命令平均误差为
`vx 0.0919 / vy 0.0670 / wz 0.1346`。

## S1：16-D 腿轮联合，pure vx

- 20,000 iter，4096 envs，墙钟约 3 h 48 min；
- actor 实际更新 19,000 次；
- 5k/10k/20k checkpoint 全部通过 scratch 审计；
- 20k EMA 三 eval seed 的 vx 平均绝对误差：
  `0.0373 ± 0.0036`；
- 三 seed 的五个固定命令均 20 s 零摔倒；
- hard-H85 reset/push 探针的平均 vx 误差约 `0.0364`，仍零摔倒。

详见 [S1 实验记录](supermimic_scratch_s1_2026-12-05_zh.md)。

## S3：四轮动作，legs held

10k 最终 20 s 平均 vx 绝对误差约 `0.0382`，五档零摔倒。5k 时已达到
`0.0414`，说明核心滚动控制从零可探索；但该策略只训练 pure vx，直接测 pure
yaw 时误差约 `0.50–1.00 rad/s`。

详见 [wheel-only 记录](supermimic_scratch_wheel_only_2026-12-06_zh.md)。

## S2：完整三维速度

独立随机初始化训练到 10k，墙钟约 2 h 9 min。5k balanced checkpoint 在
pure vx/vy/yaw 与 combined 命令上均零摔倒；10k 的 vx 更准，但 vy 和组合
误差回退，因此最终选 5k 而不是最后 checkpoint。

balanced 5k 在复杂 H85 reset/push 上跑 20 条命令 × 20 秒也全部零摔倒；
整体平均误差为 `vx 0.0956 / vy 0.0750 / wz 0.1451`。

选中 5k 时训练墙钟约 1 h、sim steps `10,502,144`、actor 更新 `4,000` 次。

最终 checkpoint：

```text
checkpoints/supermimic_scratch/s2_3d/best_balanced_iter5000.pt
checkpoints/supermimic_scratch/s2_3d/best_balanced_iter5000_actor_ema_jit.pt
```

详见 [S2 记录](supermimic_scratch_s2_3d_2026-12-06_zh.md)。

## 关键限制

- S1 的 fixed-command 精度提升与总 real reward 不完全同向；真实 reward
  分项显示 20k 的 tracking 更高，但 joint-torque 代价也更高；
- WM 8-step 开环误差在 10k 最低，20k 回升到约 `0.724`；
- S1 策略仍存在少量非指令 yaw 漂移；
- S2 10k 相比 5k 出现 vx/vy/wz 的 checkpoint trade-off；
- 尚无同任务、同观测的 from-scratch PPO 严格对照，因此不能给出正式加速比。
