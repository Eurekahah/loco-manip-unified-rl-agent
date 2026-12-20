# W13 Phase 0：最小奖励诊断

> 归档说明（2026-12-20）：本文记录历史实验。相应训练及评估脚本位于 Git 分支 archive/supermimic-w13-w14-20261220（cf39fd9）；当前实现取舍与修正结论见 [复现阶段总结](supermimic_reproduction_lessons_2026-12-20_zh.md)。

日期：2026-12-15
任务：`Supermimic-AS2W-PiperX-VelocityOnly-Official-v0`
范围：零训练诊断；未运行 teacher、BC、PPO 更新或任何新训练。

## 1. 诊断产物

真实评测数据：

```text
logs/supermimic_velocity_only/wm22_w13_diagnostics/
  w12_6000_seed42_step_data.npz
  w12_6000_seed42_reward_components.json
  w12_6000_seed42_zero_low_step_data.npz
  w3_5000_seed42_step_data.npz
  w3_5000_seed42_reward_components.json
  w3_5000_seed42_zero_low_step_data.npz
  phase0_diagnostics.json
```

采集口径为 seed 42、18 条固定命令、每条命令 980 个有效步
（`1000 - 20 warmup`），共 17,640 个真实环境样本；零命令和 `vx=0.2`
另用 480 个有效步单独采集。

离线分析代码：

```text
scripts/reinforcement_learning/supermimic/diagnose_minimal_reward_w13.py
```

## 2. JIT 前 WM 分组误差

从 W12 `train_log.csv` 的 iteration `5020..6000`（50 个有限观测）提取，
`iteration 6000` 即 JIT 前最终候选值。数值与既定参考完全一致。

| WM 分组 | W12 6000 | W12 5020–6000 均值 ± std | W3 5000 |
|---|---:|---:|---:|
| base lin vel RMSE | 0.04070 | 0.03871 ± 0.00401 | 0.05085 |
| base ang vel RMSE | 0.13450 | 0.13938 ± 0.00410 | 0.17835 |
| gravity RMSE | 0.00462 | 0.00571 ± 0.00087 | 0.00812 |
| joint pos RMSE | 0.01808 | 0.01775 ± 0.00189 | 0.02767 |
| joint vel RMSE | 0.98867 | 1.06739 ± 0.03020 | 1.14046 |
| body height RMSE | 0.00194 | 0.00200 ± 0.00022 | 0.00537 |
| leg torque RMSE | 4.23475 | 4.20823 ± 0.25434 | 5.15602 |
| wheel contact force RMSE | 47.2108 | 50.0719 ± 1.6387 | 62.3633 |
| contact count error | 0.01443 | 0.01422 ± 0.00102 | 0.01869 |

W12 相较 W3 显著改善了 core 状态和接触/力矩误差，但 W12 仍承担 18 维
reward aux 的预测和反馈，且这些误差在 32 步 imagination 中会复合。

## 3. 19 项奖励分类

分类口径：

- A：只依赖已知 current/previous action；
- B：可由 WM 积分后的运动学状态计算；
- C：直接依赖 learned aux（torque、contact force 或 contact count）。

结果：A=1 项，B=12 项，C=6 项。

```text
A (1):
  action_rate_l2

B (12):
  is_terminated
  track_lin_vel_xy_exp
  track_ang_vel_z_exp
  stand_still_vel
  stand_still_wheel_vel
  hip_joint_pos_penalty
  thigh_joint_pos_penalty
  calf_joint_pos_penalty
  joint_mirror
  joint_acc_l2
  joint_acc_wheel_l2
  joint_pos_limits

C (6):
  feet_contact_without_cmd
  joint_torques_l2
  joint_power
  undesired_contacts
  undesired_base_link_contacts
  contact_forces
```

其中 6 个 C 项全部需要 learned torque/contact head。删除 aux 后，这几项
无法被可靠地用于 imagination，必须从 W13 训练目标中移除。

## 4. 真实 evaluator 分项统计

以下数值为逐时刻加权奖励贡献，已把 Isaac Lab `_step_reward` 的
per-second 值乘以 `dt=0.02`。`corr` 为该项与 total reward 的逐样本
Pearson 相关系数；零方差项记为 `—`。占比之和为 100%。

| 项 | 类 | W12 mean | W12 std | W12 占比 | W12 corr | W3 mean | W3 std | W3 占比 | W3 corr |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `is_terminated` | B | +0.000000 | 0.000000 | +0.00% | — | +0.000000 | 0.000000 | +0.00% | — |
| `track_lin_vel_xy_exp` | B | +0.038859 | 0.001281 | +82.46% | 0.196 | +0.036940 | 0.002962 | +88.70% | 0.288 |
| `track_ang_vel_z_exp` | B | +0.018290 | 0.002205 | +38.81% | 0.417 | +0.018810 | 0.001864 | +45.17% | 0.287 |
| `feet_contact_without_cmd` | C | +0.000000 | 0.000000 | +0.00% | — | +0.000000 | 0.000000 | +0.00% | — |
| `stand_still_vel` | B | -0.000035 | 0.000079 | -0.07% | 0.332 | -0.000038 | 0.000089 | -0.09% | 0.204 |
| `stand_still_wheel_vel` | B | -0.000033 | 0.000089 | -0.07% | 0.003 | -0.000126 | 0.000246 | -0.30% | -0.017 |
| `hip_joint_pos_penalty` | B | -0.005700 | 0.000419 | -12.10% | 0.035 | -0.006056 | 0.000471 | -14.54% | 0.103 |
| `thigh_joint_pos_penalty` | B | -0.000286 | 0.000077 | -0.61% | -0.059 | -0.000344 | 0.000120 | -0.83% | 0.032 |
| `calf_joint_pos_penalty` | B | -0.000307 | 0.000078 | -0.65% | -0.014 | -0.000364 | 0.000153 | -0.88% | 0.078 |
| `joint_mirror` | B | -0.000006 | 0.000004 | -0.01% | -0.007 | -0.000019 | 0.000014 | -0.05% | 0.047 |
| `action_rate_l2` | A | -0.000198 | 0.000183 | -0.42% | 0.113 | -0.000347 | 0.000311 | -0.83% | 0.274 |
| `joint_torques_l2` | C | -0.000522 | 0.000322 | -1.11% | 0.270 | -0.001292 | 0.000882 | -3.10% | 0.243 |
| `joint_acc_l2` | B | -0.000729 | 0.001233 | -1.55% | 0.697 | -0.001864 | 0.002878 | -4.48% | 0.715 |
| `joint_acc_wheel_l2` | B | -0.001787 | 0.005832 | -3.79% | 0.906 | -0.002861 | 0.008467 | -6.87% | 0.877 |
| `joint_power` | C | -0.000026 | 0.000016 | -0.05% | 0.262 | -0.000077 | 0.000054 | -0.18% | 0.253 |
| `joint_pos_limits` | B | +0.000000 | 0.000000 | +0.00% | — | -0.000042 | 0.000279 | -0.10% | -0.020 |
| `undesired_contacts` | C | +0.000000 | 0.000000 | +0.00% | — | +0.000000 | 0.000000 | +0.00% | — |
| `undesired_base_link_contacts` | C | +0.000000 | 0.000000 | +0.00% | — | +0.000000 | 0.000000 | +0.00% | — |
| `contact_forces` | C | -0.000392 | 0.000279 | -0.83% | 0.277 | -0.000673 | 0.000554 | -1.62% | 0.384 |

关键观察：

1. 速度跟踪项是绝对主导的正奖励：W12 两项毛贡献合计 121.27%，W3
   133.87%；其余项将净值拉回 100%。
2. 6 个 C 项合计仅占 W12 的 **-1.99%** 和 W3 的 **-4.90%**，其中
   `joint_power` 只占 -0.05%/-0.18%。它们占据 6/19 的条目并引入
   contact/torque 高误差自回归，但真实 reward 信号很小。
3. `hip_joint_pos_penalty` 是最大的惩罚项（-12.10%/-14.54%），
   `joint_acc_wheel_l2` 与总 reward 的相关性最高（0.906/0.877）。这主要
   是代数相关性：二者幅度大且被包含在 total reward 内，不代表它们对
   速度任务本身有同等信息价值。W13 明确不再继承这些重复惩罚。
4. `is_terminated`、`feet_contact_without_cmd`、`joint_pos_limits` 和两个
   undesired-contact 项在正常轨迹上为 0（W3 有极小限位项），无法提供
   排序信息，却扩大了 WM 奖励维度。

## 5. Reduced profile 定义与尺度

统一步长 `dt=0.02`。Profile A 初始权重取建议区间中值：

```text
track_lin_vel_xy_exp   2.0   双 Gaussian，沿用 PPO 当前 kernel
track_ang_vel_z_exp    1.0   sigma=sqrt(0.2)
body_upright_exp       0.15  pitch sigma=0.05, roll sigma=0.04，目标 0
body_height_exp        0.08  sigma=0.04，目标 0.4466 m
action_rate_l2        -0.01  sum((a_t - a_{t-1})^2)
soft_joint_limit      -2.0   12 个 leg q 相对软限位的 overrun 之和
```

Profile B 只增加一个解析功率项：

```text
tau_j = 250 * (action_scale_j * action_j - q_rel_j) - 6 * qdot_j
leg_abs_power = -1e-3 * sum_j |tau_j * qdot_j| * dt
```

### 5.1 与原始 19 项 reward 的方向一致性

| 指标 | W12 | W3 |
|---|---:|---:|
| Profile A vs original，逐时刻 Pearson | 0.452 | 0.362 |
| Profile A vs original，逐时刻 Spearman | 0.737 | 0.545 |
| Profile A vs original，18 命令均值 Pearson | 0.745 | 0.779 |
| Profile A vs original，18 命令均值 Spearman | 0.849 | 0.591 |
| Profile B vs original，逐时刻 Pearson | 0.569 | 0.490 |
| Profile B vs original，逐时刻 Spearman | 0.821 | 0.733 |
| Profile B vs original，18 命令均值 Spearman | 0.864 | 0.628 |

Profile A 与原始 19 项在命令级和多数逐时刻排序上同向；加入一个解析功率
项后，逐时刻 Spearman 从 0.737/0.545 提升到 0.821/0.733。W3 的命令级
Spearman 较低，说明少量运动学项无法完全复现原 19 项对高耗能异常步态的
排序，这正是需要用真实 evaluator 验证 Profile A/B 的原因。

### 5.2 零命令、低速、前进、侧向、转向尺度

下表 `leg work/m` 是真实轨迹中由实测腿力矩计算的**腿部**绝对机械功每米；
正式 `work/m` 还包含轮端机械功，因此固定 `vx=1` 时 W12/W3 的正式参照分别为
`79.91 / 219.03`，与表中腿部数值不同并不冲突。

W12 6000：

| 命令 | original | Profile A | Profile B | power 项 | 解析功率 W | leg work/m |
|---|---:|---:|---:|---:|---:|---:|
| zero `[0, 0, 0]` | 0.0485 | 0.0622 | 0.0621 | -0.0001 | 6.70 | — |
| low `[0.2, 0, 0]` | 0.0522 | 0.0624 | 0.0619 | -0.0004 | 21.21 | 82.13 |
| forward `[1, 0, 0]` | 0.0488 | 0.0626 | 0.0617 | -0.0009 | 45.33 | 28.37 |
| lateral `[0, 0.5, 0]` | 0.0482 | 0.0606 | 0.0595 | -0.0011 | 56.44 | — |
| turn `[0, 0, 0.5]` | 0.0509 | 0.0624 | 0.0618 | -0.0006 | 30.15 | — |

W3 5000：

| 命令 | original | Profile A | Profile B | power 项 | 解析功率 W | leg work/m |
|---|---:|---:|---:|---:|---:|---:|
| zero `[0, 0, 0]` | 0.0398 | 0.0611 | 0.0580 | -0.0031 | 153.89 | — |
| low `[0.2, 0, 0]` | 0.0430 | 0.0610 | 0.0577 | -0.0032 | 162.35 | 770.79 |
| forward `[1, 0, 0]` | 0.0436 | 0.0591 | 0.0558 | -0.0033 | 165.38 | 153.73 |
| lateral `[0, 0.5, 0]` | 0.0421 | 0.0580 | 0.0547 | -0.0034 | 167.50 | — |
| turn `[0, 0, 0.5]` | 0.0422 | 0.0604 | 0.0572 | -0.0031 | 156.59 | — |

尺度判断：

1. Profile A 的理论最大值为 `(2.0 + 1.0 + 0.15 + 0.08) * 0.02 = 0.0646`，
   实测均值为 0.0580–0.0626；跟踪项占实际值约 93%，姿态/高度合计约
   6%，没有某一个新项压过速度跟踪，也没有命令相关爆炸。
2. Profile B 的功率项在 W12 为 -0.0001 至 -0.0011，在 W3 为
   -0.0031 至 -0.0034。它只占 Profile A 的 0.2%–5.8%，但在 32 步
   imagination 中直接惩罚腿摆动；尤其在 W3 零/低速仍然有约 154–162 W
   的空转摆动，会被持续惩罚，方向合理。
3. 解析功率与真实机械功方向一致：
   - 逐时刻“负解析功率奖励”与“负实测腿功率”的 Pearson/Spearman：
     W12 `0.765 / 0.849`，W3 `0.876 / 0.920`；
   - forward 命令内逐时刻 Pearson/Spearman：
     W12 `0.563 / 0.692`，W3 `0.805 / 0.897`；
   - 全网格平均解析功率/实测功率：W12 `64.60 / 63.90 W`
     （比值 1.01），W3 `181.96 / 192.39 W`（比值 0.946）；
   - 固定 `vx=1` 时 W3/W12 的正式 `work/m` 比为
     `219.03 / 79.91 = 2.74`；同一网格 forward 的解析腿功率比为
     `165.38 / 45.33 = 3.65`，方向一致。后者只含腿部功率，且解析值
     不包含轮端功，不能要求数值比完全相等。
4. 解析 PD 力矩仍不是精确真实力矩：全网格腿力矩 RMSE 为 W12
   `4.36 N·m`（实测 RMS `9.33`）、W3 `6.55 N·m`（实测 RMS `14.67`），
   相对误差约 45%–47%。因此它适合作为 Profile B 的定向能量代理，
   不应被当作真实接触/执行器动力学替代品。

## 6. Phase 0 结论与进入 W13-A 的条件

诊断支持继续验证最小奖励假设：

1. 删除 learned contact/torque aux 主要移除的是 6 个真实贡献仅
   -2% 至 -5% 的项，却同时移除 18 维辅助状态的自回归误差；
2. 保留 6 个运动学/action 项的 Profile A 与原始 19 项总体同向，尺度集中在
   速度跟踪，适合作为 W13-A 的唯一训练目标；
3. Profile B 的单个解析功率项与真实腿功率和正式 `work/m` 的改善方向一致，
   适合作为 W13-A 在“tracking/fall/pitch/contact 可行但 work/m > 100”时的
   条件性后续，而不是默认替换；
4. 原始 19 项仍必须完整保留在 evaluator 中，用作唯一正式验收。

据此进入实现阶段：

```text
reward profile = official_velocity_minimal
state = 58 physical
reward_aux_dim = 0
WM input = 58 physical + 16 proc(action) + 54 simulator context = 128
WM output = core22（不含 aux）
```

W13-A 从随机 actor/WM/critic 开始，不能从 W12 初始化。只有 W13-A 满足
“tracking/fall/pitch/contact 基本可行且 work/m > 100”时，才按上述定义从
scratch 运行 W13-B。
