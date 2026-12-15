# 纯速度 SuperMimic：严格 scratch 低耗能步态最终总结

日期：2026-12-15  
任务：`Supermimic-AS2W-PiperX-VelocityOnly-Official-v0`  
最终候选：
`logs/supermimic_velocity_only/wm22_w12_analytic_energy_stability_s42/checkpoints/checkpoint_00006000.pt`

## 1. 结论

W12 在严格 scratch SuperMimic 谱系内达到了本轮全部既定目标，没有使用
PPO teacher、PPO 蒸馏、BC、外部 actor 初始化或真实环境 PPO 更新。

W12 6000 在三组独立评估 seed 上的 18 命令结果为：

| evaluator seed | 18 命令 MAE 和 | reward | contact | fall |
|---:|---:|---:|---:|---:|
| 42 | 0.195000 | 0.047127 | 2.3377 | 0 |
| 43 | 0.178932 | 0.047594 | 2.3713 | 0 |
| 44 | 0.185885 | 0.047289 | 2.3290 | 0 |
| 三 seed 均值 | **0.186605** | **0.047336** | **2.3460** | **0** |

固定命令 `vx=+1.0`、1000 control steps、20 warmup steps 的结果：

| evaluator seed | reward | contact | work/m | pitch std |
|---:|---:|---:|---:|---:|
| 42 | 0.047370 | 2.5245 | 79.91 | 0.00306 |
| 43 | 0.047303 | 2.4684 | 85.25 | 0.00239 |
| 44 | 0.048329 | 2.4225 | 79.10 | 0.00229 |

对照全部目标门槛：

| 目标 | 门槛 | W12 6000 | 判定 |
|---|---:|---:|---|
| fall | 0 | 0（三 seed） | 通过 |
| 18 命令 MAE 和 | <= 0.243 | 0.1789–0.1950 | 通过 |
| real reward | >= 0.040 | 0.04713–0.04759 | 通过 |
| contact | >= 2.0 | 2.329–2.371 | 通过 |
| work/m (`vx=1`) | <= 100 | 79.10–85.25 | 通过 |
| pitch std (`vx=1`) | <= 0.02 | 0.00229–0.00306 | 通过 |
| 视频 | 无单轮枢轴/明显抽搐 | 前进、转向、低速均通过目视检查 | 通过 |

## 2. 最终候选与 W3、PPO 的对照

`vx=+1.0`、seed 42：

| 指标 | PPO 参照 | W3 scratch | W12 6000 |
|---|---:|---:|---:|
| real reward | 0.05478 | 0.04221 | 0.04737 |
| vx | 0.971 | 1.022 | 1.027 |
| contact | 2.619 | 1.393 | **2.524** |
| `action_diff_l1` | 0.0904 | 0.2088 | **0.0463** |
| `Στ²dt` | 19.49 | 45.39 | **10.05** |
| work/m | 78.36 | 219.03 | **79.91** |
| pitch std | 0.00678 | 0.04833 | **0.00306** |
| leg `Σ|P|` | 35.52 W | 173.50 W | **31.44 W** |
| rear-leg `Σ|P|` | 8.17 W | 97.13 W | **12.64 W** |

关键变化：

1. W3 的高耗能后腿摆动问题已消除：机械功/m 从 `219.0` 降到 `79.9`，
   与 PPO 的 `78.4` 接近；
2. 平均轮接触从 W3 的 `1.39` 恢复到 `2.52`，不再依赖少轮支撑；
3. 动作变化量从 W3 的 `0.209` 降到 `0.046`，低于 PPO 的 `0.090`；
4. pitch 标准差从 W3 的 `0.0483` 降到 `0.0031`，低于目标 `0.02`；
5. 原 19 项 reward 仍低于 PPO，但高于 W3，且满足 `>= 0.040` 的目标。

## 3. 为什么 W12 有效

### 3.1 之前未完成的问题

W3 学到的是稳定但高耗能的局部解：

- 后轮离地；
- 后腿持续双向摆动，正负机械功相互抵消；
- WM 的 learned auxiliary torque head 在 imagination 中提供能量梯度，
  数值均值接近不代表梯度方向和排序正确；
- 原有 `joint_power` 权重很小；实测真实轨迹表明，它能解释的奖励差有限。

W9/W10/W11 已确认补齐官方 proprio noise 和 projection 是有效方向，但：

- W10-B 的 tracking/reward 仍弱；
- W10-C 在 W10-B 上再开 filter 导致 broad-command 退化；
- W11 只在 W10-B 上加 support-contact shaping，基础策略太弱，
  最终又出现退化；
- 单纯提高 learned-head 能量权重或继续 filter 都不是有效解法。

### 3.2 W12 的四项关键改动

1. **解析 PD 力矩/功率梯度**

   腿动作是相对默认站姿的位置增量，状态中的 `joint_pos` 同样相对默认站姿。
   imagination 中直接使用真实控制律：

   ```text
   tau = Kp * (action_scale * action - q_rel) - Kd * qdot
   Kp = 250, Kd = 6
   ```

   用该解析力矩替换 `joint_torques_l2` 和 `joint_power` 中的 learned
   auxiliary torque，避免 actor 利用 WM torque head 的局部误差。
   用真实 Isaac 轨迹核对时，闭式公式的腿力矩 RMSE 约为 `6.99 N·m`
   （实测腿力矩 RMS 约 `13.65 N·m`）。

2. **直接增加机械功率优化强度**

   在保留原 19 项评估 reward 不变的前提下，W12 训练想象目标使用：

   ```text
   joint_torques_l2           x3
   joint_power                x50
   joint_acc_l2               x3
   joint_acc_wheel_l2         x2
   ```

   `joint_power` 的解析梯度直接降低 `Σ|tau * qdot|`，因此比只放大
   learned torque head 更可靠。

3. **多轮支撑与姿态 shaping**

   只加入 imagination 训练目标，不改变最终 19 项 evaluator：

   ```text
   support_contact =
       -0.01 * relu(2.0 - soft_contact_count)^2

   attitude_stability =
       -10.0 * dt
       * (pitch^2 + roll^2
          + 0.02 * (ang_vel_x^2 + ang_vel_y^2))
   ```

   `support_contact` 只在非零速度命令时生效，使用 WM 的 4 轮接触力辅助量。
   `attitude_stability` 直接约束 pitch/roll，但不把 body-pose reward 混入
   原始 19 项评估。

4. **低学习率与随机化，避免重新进入 WM exploitation**

   ```text
   resume = W3 checkpoint 5000
   lr = 5e-5 constant
   official proprio noise = on
   imagination_action_noise = 0.1
   action projection = smooth
   action filter = leg 0.7 / wheel 0.5
   iterations = 6500（从 5000 继续 1500 iter）
   ```

   低 lr 让策略从已有的 fall-free W3 平稳迁移；官方 proprio noise 与
   stochastic imagination action 抑制确定性高增益反馈；W12 中每个
   250 iter 留 checkpoint，最终选 6000 而不是只看训练终点的 6500。

## 4. 严格 scratch 谱系与无 teacher 证明

最终模型不是从 PPO 或 demonstration 初始化，而是从本任务最早 scratch
run 开始的同一控制策略谱系：

```text
wm22_accel_s42
  require_scratch = true
  actor/world_model/critic = random
  teacher = none, BC = 0, anchor = 0
        |
        v
wm22_accel_projection_fixed_s42
        |
        v
wm22_accel_projection_filter085_s42
        |
        v
wm22_w12_analytic_energy_stability_s42
        |
        v
checkpoint_00006000.pt
```

检查结果：

- 起始 `wm22_accel_s42/checkpoint_00002000.pt` 中
  `require_scratch=True`、`scratch_verified=True`；
- 后续每个 checkpoint 均记录
  `teacher_checkpoint=None`、`bc_steps=0`、`teacher_mix=0.0`、
  `actor_anchor_weight=0.0`；
- W12 checkpoint 的 `real_ppo_enabled=False`；
- 不存在任何 PPO policy update、PPO teacher、BC 或外部 actor 初始化。

这里的“scratch”指整个训练谱系从随机 actor/WM/critic 开始；W12 是
对同一 scratch 策略 lineage 的继续训练，不是重新随机初始化。

## 5. W11 与 W10 阶段结果

### W10-B：official noise + smooth projection

从 W9 2500 继续，最佳 checkpoint 3500：

```text
vx=1: reward 0.03721, contact 1.364, work/m 258.74
18cmd: reward 0.03862, MAE 0.32930, contact 1.135, fall 0
```

### W10-C：W10-B 再开 leg 0.7 / wheel 0.5 filter

4000 checkpoint：

```text
18cmd: reward 0.03677, MAE 0.39723, fall 0.00612
pitch std = 0.204
```

因此继续在 W10-B 血统上叠加 filter 被否决。

### W11：W10-B + support-contact shaping

W11 4000：

```text
vx=1: reward 0.04039, contact 1.514, work/m 191.83,
      pitch std 0.163, action_diff 0.170
18cmd: reward 0.03676, MAE 0.39306, contact 1.318,
       fall 0.00306
```

失败原因：

- 起点 W10-B 的 tracking 与支撑本身较弱；
- learned contact/torque auxiliary head 的误差会被 support 梯度放大；
- 训练后期 `sim_r` 从约 `0.027` 降到 `0.025`，出现退化。

## 6. 视频验收

最终 checkpoint `6000` 录制了三段 500-step、50 FPS 视频：

```text
logs/supermimic_velocity_only/wm22_w12_analytic_energy_stability_s42/
  videos/forward_vx1p0.mp4
  videos/turn_wz0p5.mp4
  videos/low_speed_vx0p2.mp4
```

视频日志：

| 场景 | 实际 vx/vy/wz 均值 | reward | contact | fall |
|---|---|---:|---:|---:|
| forward `vx=1.0` | 1.029 / 0.006 / -0.021 | 0.04727 | 2.533 | 0 |
| turn `wz=0.5` | -0.020 / -0.021 / 0.442 | 0.05131 | 3.050 | 0 |
| low `vx=0.2` | 0.210 / 0.001 / -0.021 | 0.05242 | 3.858 | 0 |

目视抽帧检查：

- 前进时机身直立、四轮支撑，无单轮枢轴；
- 转向时四轮协同，无明显单点 pivot；
- 低速时保持多轮接地；
- 没有 W3 的明显后腿高频摆动或关节抽搐。

## 7. 代码与测试产物

实现文件：

```text
source/rl_training/rl_training/supermimic/rewards.py
source/rl_training/rl_training/supermimic/trainer.py
scripts/reinforcement_learning/supermimic/train.py
scripts/reinforcement_learning/supermimic/train_velocity_only_w12_analytic_energy_stability.sh
tests/supermimic/test_core.py
```

新增能力：

- `analytic_leg_pd_torque`：解析 PD 腿力矩；
- `attitude_stability_penalty`：pitch/roll/xy 角速度稳定 shaping；
- `leg_torque_override`：允许解析力矩替换 learned auxiliary torque；
- `--wm_analytic_pd_energy`、
  `--wm_leg_pd_stiffness`、`--wm_leg_pd_damping`；
- `--wm_attitude_weight`、
  `--wm_attitude_angular_velocity_weight`。

验证：

```text
57 SuperMimic 单元测试通过
git diff --check 通过
python py_compile 通过
```

## 8. 评估数据路径

```text
logs/supermimic_velocity_only/wm22_w12_analytic_energy_stability_s42/
  checkpoints/checkpoint_00006000.pt
  eval/energy_summary.json
  eval/gait_summary.json
  eval/final_comparison_energy.json
  eval/final_comparison_gait.json
  eval/grid_summary.json
  eval/w12_6000_three_seed_grid_summary.json
  eval/w12_6000_extra_seed_energy.json
  eval/w12_6000_extra_seed_gait.json
  eval/w12_6000_seed42_reward_components.json
  eval/w12_6000_seed43_reward_components.json
  eval/w12_6000_seed44_reward_components.json
  eval/w12_6000_seed42_grid.log
  eval/w12_6000_seed43_grid.log
  eval/w12_6000_seed44_grid.log
```

## 9. 残余限制

W12 已达到本轮全部明确门槛，但仍需保留以下技术事实：

1. 训练 imagination 使用了额外的 support/attitude shaping，而验收始终使用
   原始 19 项 reward；因此 W12 的 `reward=0.047` 是独立真实环境指标，
   不是训练 shaping 分数。
2. W12 的 reward 仍低于 PPO 参照的 `0.055`。目标不是超过 PPO，而是在
   scratch SuperMimic 内达到既定低耗能、多支撑、稳定姿态门槛。
3. action diff 已比 W3 降低约 4.5 倍，但 `leg_power` 频谱仍有高频成分；
   由于动作幅值和 pitch 很小、视频无可见抽搐，当前验收判为通过。
4. 该结果是单条 scratch lineage、单一模型 seed 的 checkpoint；evaluator
   seed 42/43/44 均通过，但主训练 seed 方差仍未做多训练 seed 复现。
5. 最终策略依赖同一 lineage 中已引入的 smooth projection 与 causal filter
   （leg 0.7 / wheel 0.5）。这些接口在 final evaluator 中保持一致，不能与
   无 projection/filter 的部署接口直接等价比较。

## 10. 一句话总结

> W3 的高耗能抽搐不是因为“SuperMimic 没有能量奖励”，而是因为 learned
> WM energy head、弱映射权重和高增益局部解的组合。W12 通过解析 PD 能量
> 梯度、直接功率 shaping、多轮支撑/姿态约束、官方 proprio noise 和低 lr
> 续训，把同一 scratch 谱系从 `work/m=219、contact=1.39、pitch_std=0.048`
> 推进到 `work/m=79.9、contact=2.52、pitch_std=0.003`，并达到全部既定门槛。
