# AS2W-PiperX SuperMimic scratch 总报告（2026-12-06）

工程经验与下一步 prompt：

- [成功/失败改动清单](supermimic_scratch_lessons_2026-12-06_zh.md)
- [下一 Session 5D body command prompt](supermimic_next_session_prompt_2026-12-06_zh.md)
- [S4 严格 scratch Body5D 失败案例](supermimic_scratch_s4_body5d_2026-12-07_zh.md)
- [Body5D 默认姿态速度与步态失败诊断](supermimic_body5d_velocity_gait_diagnosis_2026-12-07_zh.md)

## 核心结论

已完成不依赖 PPO actor、BC actor、已有 SuperMimic actor、在线 teacher、
behavior anchor 或 resume checkpoint 的 SuperMimic-style WM-RL 训练，
并从完全随机初始化学会 AS2W-PiperX 的 body-frame 三维速度跟踪。

S4 使用单一严格 scratch run，尝试把 command 扩展到
`[vx, vy, wz, height, pitch]`。5k balanced checkpoint 在三 seed、25 条固定
命令、每条 20 秒的验收中全部零摔倒，平均误差为
`vx 0.0494 / vy 0.0419 / wz 0.0922`、height `0.0261 m`、
pitch `0.00714 rad`。该结果不依赖姿态阶段 warm-start，但最终未通过行为
验收：默认姿态 pure-vx 出现非对称轮动作并依赖腿辅助推进，height 还存在
约 `+2.5 cm` 固定偏置，高高度与 pitch 极值耦合时跟踪明显衰减。

失败实验的本地 checkpoint（不纳入代码基线）：

```text
checkpoints/supermimic_scratch/body5d_strict_highbody/checkpoint_00005000.pt
```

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

## S4：严格 scratch 五维 body command（未通过）

独立随机初始化训练到 10k，5k/10k checkpoint 均通过 scratch 审计。虽然 10k
在部分分解上改善，但 pure vx、height、pitch 和多数组合略退，因此选择 5k。

- 5k actor 更新 4,000 次，`10,502,144` sim steps，约 1 h 2 min；
- 三 eval seed 共 75 条 20 秒固定命令，`fall_rate=0`；
- height `0.0261 m < 0.03`；
- pitch `0.00714 rad < 0.08`；
- WM 8-step normalized RMSE `0.624`，无持续发散；
- height/pitch 回放位于 `recordings/supermimic_scratch_body5d/pose/`。

最终拒绝该实验作为基线的理由是：

- 正 vx 时四轮动作符号分裂，actor 将控制预算从轮转移到腿；
- 强制腿动作归零后正向速度基本消失，说明策略依赖腿辅助推进；
- 默认站立 height 有约 `+2.5 cm` 的恒定偏置，height 响应增益仅约 `0.745`；
- `height=0.45 m` 与 `|pitch|=0.15 rad` 组合时腿动作接近饱和，姿态向零衰减。

对应代码和一次性脚本已删除，只保留失败记录。详见
[S4 Body5D 失败记录](supermimic_scratch_s4_body5d_2026-12-07_zh.md)。

## 关键限制

- S1 的 fixed-command 精度提升与总 real reward 不完全同向；真实 reward
  分项显示 20k 的 tracking 更高，但 joint-torque 代价也更高；
- WM 8-step 开环误差在 10k 最低，20k 回升到约 `0.724`；
- S1 策略仍存在少量非指令 yaw 漂移；
- S2 10k 相比 5k 出现 vx/vy/wz 的 checkpoint trade-off；
- S4 的 roll 仍固定为 0，arm/EE target 仍固定；
- S4 的 imagined height/pitch shaping 使用 20/2，尚未与真实任务的 0.001
  权重做完整对齐消融；
- 扩展姿态矩阵显示 height command 存在约 `+2.5 cm` 的 signed bias，响应
  增益约 `0.745`；height=0.45 与 pitch 极值组合时腿动作接近饱和，pitch
  会向零衰减；
- S4 尚未覆盖复杂 push/terrain 的 5D 泛化矩阵；
- 尚无同任务、同观测的 from-scratch PPO 严格对照，因此不能给出正式加速比。

## 指标口径

训练中的 `wm_loss` 是 58 个归一化状态维度的平方误差之和，不是这些维度的
平均值，也不是单位一致的 RMSE。例如 loss `20` 约等价于
`20 / 58 = 0.345` 的归一化每维 MSE、约 `0.587` 的归一化 RMSE。
独立 8-step 开环评测更接近可解释口径：S1 20k 为 `0.724`，S2 5k/10k 为
`0.684/0.665`。其中 lin-vel RMSE 约 `0.057 m/s`，body-height RMSE 约
`0.0013 m`，主要剩余误差来自高动态关节状态。

真实 reward 是每 `0.02 s` 控制步的加权值。任务主奖励
`track_lin_vel_xy_exp` 最高贡献 `2*0.02=0.04`，`track_ang_vel_z_exp`
最高贡献 `0.02`，其他项和正则在两者基础上增减。因此 real reward `0.01–0.055`
是正常量级；`0.055` 已接近非常高的逐步跟踪收益，`0.013` 则表示高速/组合
命令下存在明显动作、力矩和接触代价。

checkpoint 选择使用固定命令 rollout 的实时 vx/vy/wz、摔倒率和生存时间，
不使用训练内或 imagined reward。固定命令评测会强制每个环境执行指定命令，
避免随机命令分布和训练 reward 正则项掩盖部署指标。
