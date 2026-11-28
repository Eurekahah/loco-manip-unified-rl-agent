# M20 静止重训 / AS2W 对锁静止保护（2026-11-28）

> **2026-11-28 更新**：M20-Piper 的静止重训已停止，M20 专属的任务注册与
> `DeeproboticsM20ActionsCfg_NoFilter` / `FlatEnvWBCConfig_Standstill` 配置已回退，
> 本文 M20 部分只保留作实验记录。通用的静止奖励
> （`stand_still_wheel_common_vel_l2` / `stand_still_vel_l1_deadband` /
> `stand_still_displacement_l1`）、近零命令死区工具与回归测试保留，
> 供 AS2W 后续训练使用。AS2W 当前仍使用 A0 checkpoint（不做锚定微调）。
> AS2W 各姿态下的实测静止包络见
> [`docs/as2w_pose_standstill_zh.md`](as2w_pose_standstill_zh.md)。

本文记录两件事：

1. **M20**：用 no-filter 的新任务从零重训，让零命令下的策略自己站住；
2. **AS2W**：不破坏现有“前后轮对锁”局部最优，微调时用零命令参考策略锚定。

代码全部在 `codex/as2w-piperx` 工作树上。旧任务、旧 checkpoint、
`low_speed_filter` 代码都保留，不影响加载。

## 0. 结论摘要

* M20 新任务：`History-Adaptation-Deeprobotics-M20-Standstill-v0`（PLAY：`...-play-v0`）。
  动作项改回普通 `JointPositionActionCfg` / `JointVelocityActionCfg`，**不加载**
  `low_speed_filter`，**不使用** `all_zero_hard_zero`。
* 新增 3 项静止奖励：四轮**共模**轮速、底盘速度 **L1 + 死区**、零命令**净位移**。
  可选的差动轮速 / 轮力矩项默认权重 0。
* **5k 筛选结果（2026-11-28，iter 4999）**：B2（common `-0.1` + L1 `-0.5`）最好，
  零命令 `disp 0.0243 m / 6 s`、轮速共模 `+0.0086 rad/s`、无摔倒，前后轮
  平均力矩反向（前负后正），呈对锁形态；但 vx 跟踪误差 `+9.3 %`、yaw 跟踪误差 `+70 %`，
  **没有同时通过 `< 5 %` 的跟踪门槛**。B3/B4 的 displacement 项把 yaw 能力压得
  更狠（yaw 误差 2.4~2.6 倍），不推荐。因此 5k 只作为筛选：正式替换必须跑 20k，
  并每 500 iter 用“静止 + 跟踪”双门槛选点。B1 的 1500 iter 能过静止门槛
  （`0.0105 m / -0.0065 rad/s`），但 2000 iter 后又回到滚动，不可持续。
  同一探针还复现了 09-30 生产 checkpoint（vx `+0.052 m/s`、共模 `-0.575`），
  与用户 1-env 实测 `+0.0544 / -0.607` 一致，说明本地终评链路可信。
* AS2W 微调任务：`History-Adaptation-AS2W-PiperX-StandstillAnchor-v0`（PLAY 同名 `-play-v0`）。
  PPO 对零命令样本加 `MSE(pi_theta, pi_ref)`，参考策略是
  `history_anchor_as2w_piperx/2026-11-26_21-45-28_remote4096_20k/model_19999.pt`。
  但 1k iter 的 A1（coef 1.0）/ A2（coef 5.0）都未能保住零命令对锁：
  A2 仍有 0.138 m / 6 s 位移、0.0255 m/s 平均速度。**当前结论：AS2W 不做微调，
  继续使用 A0 参考 checkpoint；anchor 实现保留，未来必须用回归门槛验证后才能替换。**
* 统一评估：遥操 env + 13 维高层动作，`absolute_commands=False`，关闭 push / 低速滤波，
  64 envs、warmup 40、记录 300 步（6 s）。零命令测完再用 `--base-command` 测三组运动命令。

## 1. 为什么不能只加大 `stand_still_vel_l2`

M20 现有局部最优是约 `vx = +0.054 m/s` 的匀速前滚。此时
`stand_still_vel_l2 = -2 * 0.054^2 ≈ -0.0058/s`，而每回合总回报约 `1.9/s`，
占比不到 0.5%。再加上零命令 env 只占一部分，梯度被进一步稀释。

二次型在 0 附近**梯度趋零**：速度从 0.05 降到 0.02，奖励只改善
`-2*(0.05^2-0.02^2) ≈ -0.0042/s`。PPO 没有动力消掉最后几厘米每秒。

因此新增的是 **L1 死区**项：

```
err = max(||v_xy|| - 0.01, 0)
reward = -0.5 * err * 1[zero cmd]
```

在 0.05 m/s 处仍有 `0.04 * 0.5 = 0.02/s` 的恒定压力，约为二次型的 4 倍，
且不会在 0 附近被抹平。可选 `lpf_tau=0.3 s` 抓“慢而持续”的滚动，默认关闭
（B2/B3 用的是无低通版本，便于归因）。

## 2. 为什么用 common-mode，而不是 `Σω²`

对锁静止的轮速形态是 `[+a, +a, -a, -a]`（前后反向）：

* `Σω² = 4a²` —— 与“四轮同向滚动 `[+a,+a,+a,+a]`”完全一样大。加大
  `stand_still_wheel_vel_l2` 会把对锁所需的差动微动一起压掉，可能破坏
  轮式倒立摆的平衡。
* `common = mean(ω)` —— 对 `[+a,+a,-a,-a]` 恒为 0；对 `[+a,+a,+a,+a]`
  等于 `a`。只惩罚“四轮同向滚动”，不碰对锁。

实测：AS2W 零命令 `common ≈ +0.012 rad/s`，即使权重 -0.5 也只有
`-0.5 * 0.012² ≈ -7e-5/s`，几乎无感；M20 当前 `common ≈ -0.607`，
权重 -0.1 时约 `-0.037/s`，权重 -0.2 时约 `-0.074/s`，足以形成压力。

可选的 `stand_still_wheel_diff_vel_l2`（惩罚 `Σ(ω_i-mean)²`）默认 0：
它正好会压掉对锁差动，只在对锁抖动/打滑严重时再 A/B。

## 3. 为什么 AS2W 不能加轮力矩惩罚

AS2W 零命令实测轮力矩 `[-0.482, -1.175, +1.962, +2.819] N·m`：前后轮持续
反向出力，位移为零。**对锁静止的本质就是持续力矩**，加 `Στ²` 会直接惩罚
这个机制，把策略推向“松轮/滚动”或“频繁调整”。

因此 `stand_still_wheel_torque_l2` 默认权重 0。只有实机轮电机过热/力矩超限时，
才做“力矩上限”或带小权重的 A/B，且必须同时回归零命令位移。

## 4. 代码改动

### 4.1 奖励（`velocity/mdp/rewards.py`）

公共零命令门控 `_standstill_mask`：`||cmd_xy|| < thr` 且可选 `|wz| < thr`。
所有静止项共用同一判据。

* `stand_still_wheel_common_vel_l2`：`mean(ω_wheel)^2 * 1[zero] * slope_gate`
* `stand_still_vel_l1_deadband`：`max(||v_xy||-deadband,0) * 1[zero] * gate`，
  可选一阶低通（`lpf_tau`）
* `stand_still_displacement_l1`：命令进入零区间/复位时记录 `anchor_xy`，
  返回 `max(||p_xy-anchor||-deadband,0) * 1[zero]`
* `stand_still_wheel_diff_vel_l2` / `stand_still_wheel_torque_l2`：默认 0

`velocity/mdp/commands.py` 新增 `near_zero_cmd_deadband`，通过
`velocity/mdp/command_utils.py::apply_near_zero_command_deadband` 实现：
`||cmd_xy|| < d` 且 `|wz| < d` 时整条命令置零。默认 0 = 旧行为逐位不变。

### 4.2 M20 no-filter 任务

* `DeeproboticsM20ActionsCfg_NoFilter`：腿 `JointPositionActionCfg` 0.25、
  轮 `JointVelocityActionCfg` 20.0；无滤波。这里保留 M20 现有轮动作尺度
  20.0；任务描述里提到的 `scale=5.0` 是 AS2W 的轮动作尺度，直接搬到 M20 会
  改变动作语义和旧 checkpoint 的基线，因此没有采用。
* `WBCStandstillCommandsCfg`：零命令比例落在 `rel_zero_cmd_envs=0.2`
  （本仓库 WBC 用分层采样，`rel_standing_envs` 被置 0）；resample 10 s；
  `near_zero_cmd_deadband=0`。
* `WBCStandstillRewardsCfg`：默认 = B3（common -0.1 / L1 -0.5 / displacement -0.5）；
  保留原有 23 项与 `stand_still_vel_l2`、`stand_still_wheel_vel_l2`。
* `FlatEnvWBCConfig_Standstill` / `_PLAY`；注册
  `History-Adaptation-Deeprobotics-M20-Standstill-v0` 与 `...-play-v0`。

### 4.3 AS2W 零命令参考策略锚定

* `low_level/observations.py::AnchorCfg`：新增 `anchor` 观测组（1 维 mask），
  不进入 policy/critic，旧 checkpoint 完全兼容。
* `ppo_roa.py`：加载冻结参考策略；在 PPO mini-batch 上取 `mask>0.5` 的样本，
  `loss += coef * MSE(policy.act_inference(obs), ref.act_inference(obs))`，
  记录 `Loss/standstill_anchor`。没有零命令样本时返回 0。
* runner cfg：`AS2WPiperXStandstillAnchorPPORunnerCfg`（coef 1.0，参考路径见上）。

## 5. 训练命令

两台 Linux 主机：`1460`（M20 A/B）与 `618`（AS2W 保护 + 收尾的 B3/B4）。
统一 `seed=42`、`num_envs=4096`；A/B 不改这些量。

```bash
# M20（示例：B2）
ITERS=5000 NUM_ENVS=4096 SEED=42 \
  bash /root/_tmp_run_train.sh History-Adaptation-Deeprobotics-M20-Standstill-v0 B2_common_l1 \
  env.rewards.stand_still_displacement.weight=0.0

# 不依赖上面的临时 wrapper 时，等价于：
source /root/miniconda3/etc/profile.d/conda.sh && conda activate env_isaaclab
/root/autodl-tmp/IsaacLab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task History-Adaptation-Deeprobotics-M20-Standstill-v0 --headless \
  --num_envs 4096 --seed 42 --max_iterations 5000 --run_name B2_common_l1 \
  env.rewards.stand_still_displacement.weight=0.0

# B0: 三项权重全 0；B1: common 保持 -0.1，其余 0；B3: 默认。
# B4: 再覆盖 env.commands.base_velocity.rel_zero_cmd_envs=0.3 \
#     env.commands.base_velocity.near_zero_cmd_deadband=0.05

# AS2W（从参考 checkpoint 继续 1k iter）
ITERS=1000 NUM_ENVS=4096 SEED=42 \
  bash /root/_tmp_run_train.sh History-Adaptation-AS2W-PiperX-StandstillAnchor-v0 A1_anchor_coef1 \
  --resume --load_run 2026-11-26_21-45-28_remote4096_20k --checkpoint model_19999.pt
# A2 追加 agent.algorithm.standstill_anchor_coef=5.0
```

注意：resume 的 `load_run` 是相对 **新 experiment_name** 解析的。已在
`history_anchor_as2w_piperx_standstill/` 下建指向旧 run 的符号链接，旧目录不动。

## 6. 统一评估协议

零命令与运动命令都走同一条链路，避免“低层 env 直接钉命令”和部署语义不一致：

```bash
# 1) 训练 checkpoint -> 部署策略（纯 torch，不需要 Sim）
python scripts/reinforcement_learning/rsl_rl/export_deploy_policy.py \
  --run <run_dir> --checkpoint model_XXXXX.pt

# 2) 零命令（warmup 40 + 300 步 = 6 s）
python scripts/tools/probe_teleop_zero_command.py --headless \
  --task <Teleop-History task> --checkpoint <run>/exported_deploy/policy.pt \
  --num_envs 64 --steps 300 --warmup 40 --no_push --no-low-speed-filter \
  --out logs/probe/<name>_zero64.json

# 3) 运动命令（各 3 s）
for c in 0.5,0,0 0,0.5,0 0,0,0.5; do
  python scripts/tools/probe_teleop_zero_command.py --headless \
    --task <Teleop-History task> --checkpoint <run>/exported_deploy/policy.pt \
    --num_envs 64 --steps 150 --warmup 40 --no_push --no-low-speed-filter \
    --base-command $c --out logs/probe/<name>_track_$(echo $c|tr , _).json
done
```

探针会显式设置 `absolute_commands=False`（cfg 与 live term 各一次），否则
EE / body_pose 可能按绝对目标解释，零命令不再是零增量。

> 说明：2026-11-28 之前生成的 JSON 里 `low_speed_filter_applied` 被误写成
> “cfg 里存在 filter 对象”，而不是“filter 实际启用”。这些探针都带了
> `--no-low-speed-filter`，实际执行的是 `filt.enabled=False`。新版探针已拆成
> `low_speed_filter_available`（对象是否存在）和
> `low_speed_filter_applied`（实际是否启用）；最终 4999 checkpoint 的 JSON 应显示
> `available=true, applied=false`。旧 JSON 的数值本身不受影响。

记录：净位移、`mean |v_xy|`、`mean |yaw|`、四轮 ω / 共模、四轮力矩 / 净力矩、
高度、复位与摔倒次数；运动命令另记 `mean_vx/vy`、`tracking_lin_error`、
`tracking_yaw_error`。

### 验收线

M20（相对同 seed / 同 env 数 / 同 iter 的 B0 no-filter baseline）：

* 零命令 `disp_xy < 0.02 m / 6 s`（目标 `< 0.01`），无摔倒；
* `|mean(ω)| < 0.05 rad/s`；
* 优先看到前后轮力矩反向（对锁），而不是四轮同向滚动；
* 三组运动命令跟踪退化 `< 5%`。

AS2W（A1/A2 相对 A0）：

* 零命令 `|v_xy| < 0.005 m/s`、`|yaw| < 0.01 rad/s`，无摔倒；
* 轮力矩仍保持前后反向对锁；
* 运动命令跟踪退化 `< 2~5%`。

零命令结果可以用 `scripts/reinforcement_learning/rsl_rl/check_standstill_regression.py`
做自动门槛检查（默认 `|v|<0.005`、`|yaw|<0.01`、`|common|<0.05`、`disp<0.02`、
`resets=0`、`falls=0`）；返回非零即表示该 checkpoint 不能替换参考策略。

## 7. A/B 结果

固定：64 envs、seed 42、warmup 40、300 步；`abs_commands=False`、无 push、无滤波。

| 组 | 配置 | disp_xy (m/6s) | mean |v_xy| (m/s) | mean |yaw| (rad/s) | 轮速共模 | 摔倒 | vx 跟踪误差 |
|---|---|---|---|---|---|---|---|
| A0 | AS2W 参考 checkpoint | 0.00058 | 0.00057 | 0.0034 | +0.0159 | 0 | 0.078 |
| A1 | 1k iter, anchor coef 1.0 (`model_20998.pt`) | 0.2295 | 0.0486 | 0.0329 | +0.2157 | 0 | 0.2266 |
| A2 | 1k iter, anchor coef 5.0 (`model_20998.pt`) | 0.1384 | 0.0255 | 0.0147 | +0.2671 | 0 | 0.1011 |
| B0 | M20 no-filter, 新奖励全 0 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| B1 | B0 + common (-0.1) | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| B2 | B1 + L1 (-0.5) | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| B3 | B2 + displacement (-0.5) | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| B4 | B3 + zero-cmd 0.3 + deadband 0.05 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

A0 的 64-env 轮速 `[+0.0358,+0.0069,+0.0410,-0.0202]`、力矩
`[-0.479,-1.181,+1.945,+2.846]`，与用户 1-env 实测
`[+0.036,+0.004,+0.035,-0.027]` / `[-0.482,-1.175,+1.962,+2.819]` 一致。
A0 三组运动命令的实测：vx 0.430（err 0.078）、vy 0.369（err 0.144）、
yaw 0.244（err 0.281）。

A1/A2 的 1k 微调都**没有**通过 AS2W 验收：A1 零命令 vx 跟踪误差反而升到 0.2266，
A2 为 0.1011；零命令轮速共模也从 A0 的 +0.0159 漂到 +0.2157 / +0.2671。
anchor loss 本身在训练日志里约为 A1 `1.5e-3`、A2 `6e-4`，乘 coef 后的正则项约
`1.5e-3 / 3e-3`，远不足以抵消默认 PPO 学习率在 1k iter 内造成的策略漂移。
因此 A1/A2 只作为“锚定能训练、能日志、能单元测试”的可行性验证，不能作为
部署候选。若要继续这条路，必须提高 coef 或降低 lr，并用上面的回归门槛卡住。

### M20 早期 checkpoint（500 iter，仅看趋势）

| 组 | disp_xy (m/6s) | mean |v_xy| (m/s) | 轮速共模 | 净轮力矩 (N·m) | 摔倒 |
|---|---|---|---|---|---|
| B0_500 | 0.5008 | 0.0812 | +0.9011 | -0.0153 | 0 |
| B1_500 | 0.2831 | 0.0496 | -0.5517 | -0.1555 | 0 |
| B2_500 | 0.1773 | 0.0322 | -0.3558 | -0.1064 | 0 |

B1 的 common-mode 已经把四轮同向滚动从 B0 的 `+0.90` 压到 `-0.55`，B2 再压到
`-0.36`，方向正确但 500 iter 远未收敛；最终是否达到 `<0.05` 以 5k checkpoint 为准。

### M20 中期 checkpoint（1000 / 1500 iter）

| 组 | iter | disp_xy (m/6s) | mean |v_xy| (m/s) | 轮速共模 | 净轮力矩 (N·m) | vx 跟踪误差 |
|---|---|---|---|---|---|---|
| B0 | 1000 | 0.1202 | 0.0184 | +0.1459 | -0.0734 | 0.1208 |
| B1 | 1000 | 0.0264 | 0.00713 | -0.0770 | -0.0827 | 0.0481 |
| **B1** | **1500** | **0.0127** | **0.00348** | **-0.00435** | **-0.0411** | 0.0928 |
| B2 | 1000 | 0.0430 | 0.00959 | -0.1045 | -0.0819 | 0.0449 |
| B2 | 1500 | 0.1437 | 0.0263 | -0.2860 | -0.0764 | 0.0907 |
| B3 | 1500 | 0.0976 | 0.0187 | -0.2041 | -0.0830 | 0.0697 |
| B4 | 1500 | 0.0857 | 0.0167 | -0.1785 | -0.0566 | 0.0410 |

B1 在 1500 iter 已经满足 M20 零命令验收（disp `0.0127 < 0.02`、速度
`0.00348 m/s`、共模 `|−0.00435| < 0.05`、无摔倒），而 B2/B3/B4 仍明显偏滚。
这说明 **B1（只加 common-mode，权重 -0.1）已经足够**；继续加 L1 / displacement
在当前权重下反而没有改善。最终是否保持，以 5k checkpoint 和运动跟踪回归为准。

需要特别记录：B1 后续 checkpoint **不是单调收敛**。同一 `model_1500.pt` 复测两次
分别得到 disp `0.0127 / 0.0119 m`、共模 `-0.0043 / -0.0061`，可复现；但
`model_2000` 为 `0.0657 m / +0.0245`，`model_2500` 为 `0.226 m / -0.438`，
`model_3000` 为 `0.103 m / -0.211`。即 common-mode 项足以把策略推过静止点，
但当前权重/零命令比例还不足以把它稳定锁住，训练会在“静止/滚动”之间摆动。
因此**必须做 checkpoint 选择**；当前最佳是 B1 `model_1500.pt`，最后以 5k
checkpoint 的回归结果决定是否替换。若最终仍摆动，建议下一步把 common 权重从
`-0.1` 提到 `-0.2 ~ -0.5`（或把零命令比例提到 0.3）再训，而不是继续堆 L1。

### M20 零命令选点曲线（`disp_xy` / `common`）

每格为 `净位移 m /6 s | 四轮共模 rad/s`；均为 64 env、warmup 40、300 步。
`—` 表示该 checkpoint 没有成功探针（多为 NVML 故障，不是策略结果）。

| iter | B0 | B1 | B2 | B3 | B4 |
|---|---|---|---|---|---|
| 500 | 0.5008 / +0.9011 | 0.2831 / -0.5517 | 0.1773 / -0.3558 | 0.1722 / +0.2931 | 0.0575 / -0.1380 |
| 1000 | 0.1202 / +0.1459 | 0.0264 / -0.0770 | 0.0430 / -0.1045 | 0.1386 / +0.2228 | 0.1053 / -0.2217 |
| 1500 | — | **0.0127 / -0.00435** | 0.1437 / -0.2860 | 0.0976 / -0.2041 | 0.0857 / -0.1785 |
| 2000 | 0.1485 / +0.2495 | 0.0657 / +0.0245 | 0.2498 / -0.4791 | 0.0960 / +0.1610 | 0.3825 / -0.7321 |
| 2500 | — | 0.2262 / -0.4376 | — | — | — |
| 3000 | — | 0.1030 / -0.2111 | — | 0.3086 / +0.5487 | 0.1210 / -0.2550 |
| 4000 | — | — | — | — | — |

结论：只有 B1 在 1500 iter 同时压住净位移和共模；但它的 2000/2500/3000 又
回到滚动，说明单靠 common-mode 的 -0.1 还不足以形成**稳定吸引域**。B3/B4
在部分点已经出现所希望的前后轮反向力矩（例如 B4_3000：
`[-0.876,-0.217,+0.650,+0.369]`），但位移仍未过关。最终选点必须同时看
`disp_xy`、`common` 和轮力矩形态，不能只看训练 reward。

### 7.1 5k 终评（iter 4999，64 env）

训练结束后 1460 / 618 两台主机的 GPU 都进入
`Failed to initialize NVML: Unknown Error`（`torch.cuda.is_available() == False`），
无法再启动新的 Isaac Sim。为了不让终评卡死，4999 checkpoint 的探针改在本地
`env_isaac_lab`（Isaac Sim 5.1 / IsaacLab 5.1，RTX A4000）上跑，代码、任务配置、
探针参数完全相同。跨版本可比性做了实测校准（格式 `disp m /6s | common rad/s`）：

| checkpoint | 远程 IsaacLab 2.3（64 env） | 本地 IsaacLab 5.1（64 env） |
|---|---|---|
| B1_1500 | 0.0127 / -0.00435 | 0.0105 / -0.00647 |
| B1_3000 | 0.1030 / -0.2111 | 0.1027 / -0.2102 |

差异 ≤ 2 mm 和 0.002 rad/s，结论一致；因此 4999 的本地数字可以和前面 500–3000 的
远程数字放在同一张表里比较。**部署验收仍应以目标机（远程）复测为准。**

#### 零命令（warmup 40 + 300 步 = 6 s）

| 组 | 配置 | disp_xy (m/6s) | mean \|v_xy\| | mean \|yaw\| | common (rad/s) | 四轮 ω (FL,FR,RL,RR) | 四轮 τ (N·m) | 摔倒 |
|---|---|---|---|---|---|---|---|---|
| B0 | 新奖励全 0 | 0.1691 | 0.02596 | 0.00324 | +0.2877 | +0.286,+0.267,+0.310,+0.288 | +0.288,-0.366,+0.225,-0.193 | 0 |
| B1 | common -0.1 | 0.1692 | 0.03077 | 0.00868 | -0.3255 | -0.339,-0.340,-0.336,-0.286 | -0.604,-0.669,+0.210,+0.972 | 0 |
| **B2** | **common -0.1 + L1 -0.5** | **0.0243** | **0.00333** | **0.00301** | **+0.0086** | +0.008,-0.021,-0.008,+0.055 | -0.405,+0.016,-0.140,+0.482 | 0 |
| B3 | B2 + disp -0.5 | 0.0461 | 0.01016 | 0.00686 | -0.0928 | -0.118,-0.106,-0.073,-0.074 | -0.262,-0.108,+0.315,+0.004 | 0 |
| B4 | B3 + zero 0.3 + deadband 0.05 | 0.0384 | 0.00497 | 0.00352 | +0.0452 | +0.007,+0.027,+0.072,+0.074 | -0.660,+0.111,+0.077,+0.422 | 0 |

每 env 净位移分布（同一批 64 env）：

| 组 | min | median | p90 | max | `> 2 cm` |
|---|---|---|---|---|---|
| B0 | 0.0317 | 0.1899 | 0.2031 | 0.2366 | 64/64 |
| B1 | 0.0702 | 0.1745 | 0.2592 | 0.2759 | 64/64 |
| B2 | 0.0045 | 0.0209 | 0.0481 | 0.0844 | 35/64 |
| B3 | 0.0105 | 0.0471 | 0.0633 | 0.0798 | 61/64 |
| B4 | 0.0001 | 0.0265 | 0.0858 | 0.1241 | 50/64 |

#### 运动命令（各 3 s，误差 / 相对 B0 的倍数）

| 组 | vx 误差 | × | vy 误差 | × | yaw 误差 | × | 达成 vx / vy / yaw（命令 0.5） |
|---|---|---|---|---|---|---|---|
| B0 | 0.0475 | 1.000 | 0.0720 | 1.000 | 0.1581 | 1.000 | 0.479 / 0.514 / 0.364 |
| B1 | 0.0656 | 1.381 | 0.0646 | 0.897 | 0.1754 | 1.109 | 0.528 / 0.522 / 0.329 |
| B2 | 0.0520 | 1.093 | 0.0773 | 1.073 | 0.2692 | **1.703** | 0.517 / 0.546 / 0.233 |
| B3 | 0.0636 | 1.339 | 0.0991 | 1.375 | 0.4120 | **2.606** | 0.526 / 0.438 / 0.088 |
| B4 | 0.1490 | **3.136** | 0.2009 | **2.789** | 0.3776 | **2.389** | 0.604 / 0.697 / 0.127 |

#### 09-30 生产 checkpoint 同机复测（真正的跟踪基线）

本地仓库里有 `2026-09-30_19-36-00_cloud_cap12_20k` 的部署策略，用同一探针复测：

| 项目 | 本地 64 env | 用户 1-env 实测 |
|---|---|---|
| base vx | +0.0521 m/s | +0.0544 m/s |
| 四轮 ω | -0.607,-0.598,-0.541,-0.556 | -0.650,-0.670,-0.544,-0.566 |
| 轮速共模 | -0.5754 rad/s | -0.607 rad/s |
| 四轮 τ (N·m) | -0.692,+0.033,+0.330,+0.097 | -0.718,+0.161,+0.317,+0.123 |
| disp_xy | 0.2988 m / 6 s | — |

复现了“约 0.05 m/s 匀速前滚”的局部最优（6 s 位移 ≈ 0.30 m），说明本地探针
与用户 1-env 实测一致。它的三组跟踪误差：vx `0.0644`、vy `0.1584`、yaw `0.1058`
（达成 0.499 / 0.634 / 0.514）。以它为基线，5k 各组的倍数是：

| 组 | vx × | vy × | yaw × |
|---|---|---|---|
| B0 | 0.737 | 0.455 | 1.494 |
| B1 | 1.019 | 0.408 | 1.658 |
| B2 | 0.808 | 0.488 | 2.545 |
| B3 | 0.988 | 0.626 | 3.895 |
| B4 | 2.314 | 1.268 | 3.569 |

注意：**5k 与 20k 生产策略直接比，混入了训练长度差异**，因此这里的 `<1` 不代表
“更好”，只说明 09-30 自身的零命令滚动反而污染了它的线速度跟踪。真正可比的
`<5 %` 必须在同一条 20k 训练里做 checkpoint 间比较。但 yaw 的 1.5~3.9 倍差距
是稳定的：**凡加入 L1 / displacement 的组，转向能力都明显下降**。

#### checkpoint 选点（零命令 `disp / common`）

| iter | B1 | B2 |
|---|---|---|
| 500 | 0.2831 / -0.5517 | 0.1773 / -0.3558 |
| 1000 | 0.0264 / -0.0770 | 0.0430 / -0.1045 |
| 1500 | **0.0105 / -0.0065**（本地） | 0.1437 / -0.2860 |
| 2000 | 0.0657 / +0.0245 | 0.2498 / -0.4791 |
| 2500 | 0.2262 / -0.4376 | — |
| 3000 | 0.1027 / -0.2102（本地） | — |
| 3500 | — | 0.1378 / +0.2222 |
| 4000 | 0.1062 / -0.1950（本地） | 0.1665 / +0.2748 |
| 4500 | — | 0.0534 / +0.0276 |
| 4999 | 0.1692 / -0.3255 | **0.0243 / +0.0086** |

#### 结论

1. **B2 是 5k 里唯一接近静止验收的组合**：共模 `+0.0086 < 0.05`、速度
   `0.0033 m/s`、无摔倒、前后轮平均力矩反向（前负后正）的持续对锁；但
   `disp 0.0243` 仍略高于 `0.02`，且 35/64 个 env 超过 2 cm，说明还**没有真正锁死**。
2. **displacement 项（B3）没有帮助**：它把净位移从 0.024 拉到 0.046，同时把 yaw
   跟踪误差放大到 2.6 倍。原因是对锁本身靠“轮子反向持续出力”，而净位移项在
   yaw 机动时也通过策略状态间接受影响；不建议默认开启。
3. **B4（zero 0.3 + deadband 0.05）不比 B2 好**：位移 0.038、yaw 误差 2.4 倍、
   vx/vy 误差 3 倍（明显过冲），不推荐作为默认配置。
4. **common-mode 单独用（B1）会摆动**：1500 iter 过门槛、2000 iter 后回到滚动。
   这说明 `common` 能把策略推过静止点，但 `-0.1` 的强度还不足以形成稳定吸引域。
5. 所有组都**没有同时**满足“静止 + 跟踪退化 < 5%”。5k 只够做筛选，不能据此
   宣布替换。

用回归门槛脚本实测 B2_4999（参考 B0_4999，按 M20 验收线覆盖 `0.005 / 0.02 / 0.05`）：

```text
mean_speed_mps          0.02596 -> 0.00333  limit 0.00500  PASS
mean_abs_yaw_rate       0.00324 -> 0.00301  limit 0.01000  PASS
wheel_common_mean       0.28767 -> 0.00865  limit 0.05000  PASS
net_displacement        0.16906 -> 0.02425  limit 0.02000  FAIL
resets / falls          0       -> 0        limit 0        PASS
[standstill-regression] FAIL: net_displacement_m_mean
```

即 B2 只差“净位移”一项：`0.0243` vs 目标 `0.02`。这也再次说明 5k 不够，
需要 20k 把最后 4 mm 收掉。

#### 推荐的 20k 正式实验（等 GPU 恢复后）

以 B2 为基础，不改 seed / env 数：

```bash
ITERS=20000 NUM_ENVS=4096 SEED=42 \
  bash /root/_tmp_run_train.sh History-Adaptation-Deeprobotics-M20-Standstill-v0 B5_common_l1_20k \
  env.rewards.stand_still_wheel_common_vel.weight=-0.1 \
  env.rewards.stand_still_vel_l1.weight=-0.5 \
  env.rewards.stand_still_displacement.weight=0.0 \
  env.commands.base_velocity.rel_zero_cmd_envs=0.2 \
  env.commands.base_velocity.near_zero_cmd_deadband=0.0
```

每 500 iter 跑一次 `_tmp_eval_run.sh`，用两条门槛同时卡：

```bash
python scripts/reinforcement_learning/rsl_rl/check_standstill_regression.py \
  --reference logs/probe/B0_4999_local_zero64.json \
  --candidate logs/probe/B5_model_XXXXX_zero64.json \
  --max-speed 0.005 --max-disp 0.02 --max-common 0.05
```

再加人工看三组运动命令：`vx/vy/yaw` 误差相对 B0_4999 放大 `< 5 %` 才可考虑替换。
如果 20k 仍然摆动，再单独扫 `common=-0.2`（一次只改一个量），不要同时堆 L1 /
displacement / zero 比例。

#### 本次 run 目录（未 commit，checkpoint 保留）

| 组 | run 目录 | 终评 checkpoint |
|---|---|---|
| B0 | `logs/rsl_rl/history_adaptation/2026-11-27_23-44-46_B0_no_filter_base` | `model_4999.pt` |
| B1 | `logs/rsl_rl/history_adaptation/2026-11-27_23-45-51_B1_common_only` | `model_1500.pt` / `model_4999.pt` |
| B2 | `logs/rsl_rl/history_adaptation/2026-11-27_23-45-55_B2_common_l1` | `model_4500.pt` / `model_4999.pt` |
| B3 | `logs/rsl_rl/history_adaptation/2026-11-28_01-15-53_B3_common_l1_disp` | `model_4999.pt` |
| B4 | `logs/rsl_rl/history_adaptation/2026-11-28_01-16-18_B4_zero30_deadband` | `model_4999.pt` |
| A1 | `logs/rsl_rl/history_anchor_as2w_piperx_standstill/2026-11-28_00-00-34_A1_anchor_coef1` | `model_20998.pt` |
| A2 | `logs/rsl_rl/history_anchor_as2w_piperx_standstill/2026-11-28_00-01-59_A2_anchor_coef5` | `model_20998.pt` |

每个组的 `params/env.yaml` 已保存实际生效的奖励权重和命令配置，可直接核对
（例如 B0 三项新奖励权重都是 0，B4 是 `rel_zero_cmd_envs=0.3` +
`near_zero_cmd_deadband=0.05`）。

## 8. 常见坑

* **不要在训练期重新引入 hard zero**：历史实测 reward -16%、摔倒率
  6.8%→26.2%，部署收益为 0。
* **不要靠加大 `Σω²` 压静止**：它会压掉轮式倒立摆需要的差动微动。
* **不要给 AS2W 加轮力矩惩罚**：对锁靠的就是持续反向力矩。
* **A/B 不改 seed / env 数 / 训练 iter**，否则不可比。
* M20 的 history 策略本来就有 `stand_still_vel/wheel` 和 ramp；问题不是“没加”，
  而是 0.05 m/s 处梯度太弱。
* 零命令探针必须 `absolute_commands=False`；否则 EE/底盘命令可能不是零。
* 若 M20 新奖励下仍滚动，先查 common 项权重和零命令 env 比例（`rel_zero_cmd_envs`），
  不要怀疑几何：强制反向轮目标实验已证明 M20 能站住。

## 9. 辅助工具

`scripts/reinforcement_learning/rsl_rl/probe_zero_cmd_lowlevel.py` 可直接用
`model_*.pt` 在低层 env 上快速看趋势（无需导出），并把 base_velocity /
body_pose / ee_pose 都钉到零/默认值；但**正式验收数字以遥操探针为准**，
因为高层 wrapper 的零动作语义（EE/body 增量=0）更接近部署。

* `scripts/tools/probe_teleop_zero_command.py` 现在支持固定姿态
  （`--body-height-delta / --body-pitch / --body-roll / --ee-d*`）、
  摩擦覆盖（`--friction`）和速度扰动（`--kick-v*`）。
* AS2W 当前 A0 策略在姿态维度的完整实测包络见
  [`docs/as2w_pose_standstill_zh.md`](as2w_pose_standstill_zh.md)：
  默认站姿 0 位移，但 pitch ≤ -15°、roll ≤ -5°、下蹲 -5~-9 cm 会持续前滚。
