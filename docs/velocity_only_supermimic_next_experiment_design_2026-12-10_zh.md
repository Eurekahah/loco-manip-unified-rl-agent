# 纯速度 SuperMimic-style scratch baseline：下一轮实验设计

日期：2026-12-10  
目标：保留当前 19 项 PPO-aligned reward，改进 SuperMimic-style
velocity-only scratch baseline，使真实 reward、固定命令跟踪和 WM 稳定性同时改善。

## 1. 当前结论

现有 A0：

```text
run: logs/supermimic_velocity_only/official_velocity_only_s42
iterations: 5000
envs: 4096
UTD CLI value: 2.0
control steps / iteration: 0.5
transition 数: 约 10.5M
fixed-command reward/step: 0.02256
三轴误差总和: 0.34668
fall: 0
```

A0 不是完全未学习：

- 训练内三轴误差明显下降；
- 固定命令误差 2k→5k 改善 8.59%；
- WM-only 未启用，actor 从早期就改变数据分布；
- WM 8-step error 从约 0.23 持续升到 0.76；
- imagined reward 在 2k 后基本停滞，真实 reward 回退；
- actor action abs 持续变大，hip/contact 等负项抵消速度项收益。

因此下一轮要分别验证：

1. 增加每个 iteration 的真实控制数据；
2. 减慢 actor 对早期不准确 WM 的利用；
3. 改善 actor start 与 WM window 的 replay sampling；
4. 在 5k 筛选后，把胜出 recipe 延长到 20k。

## 2. 冻结的设计决策

以下内容在 V1-V3 中保持不变：

### Reward

- 保留当前 19 项 PPO-aligned reward；
- 保留 `--exclude_body_pose_reward`；
- 不恢复 height/pitch/roll tracking；
- 不新增人工接触或步态 shaping。

### WM 接口

保持当前接口，不在首轮实验同时修改模型维度：

```text
WM 输入:
  physical state 58
  + reward auxiliary 18
  + action 16
  + context 67
  + prev_action 16
  = 175

WM 输出:
  next state 76，经 structured integration
```

reward auxiliary 保持：

```text
12 leg applied torques
4 wheel contact force norms
1 non-wheel contact count
1 base contact count
```

首轮不增加：

- 4 wheel torque；
- 8 arm/gripper torque；
- 24 关节全 torque；
- learned reward head；
- learned observation head；
- learned termination head。

原因：

- 当前 reward 的 torque/power 项只消费 12 个腿关节力矩；
- 轮加速度由 wheel joint velocity 差分计算，不消费 wheel torque；
- 机械臂固定，不进入 actor action，也没有 torque reward；
- observation 和 termination 当前可以由 predicted state 解析重构，不需要额外 head。

### Task / Actor

- task：`Supermimic-AS2W-PiperX-VelocityOnly-Official-v0`
- num_envs：4096
- seed：42
- compact observation
- history：5 x 49
- direct body velocity goal：3
- horizon：32
- pi batch：4096
- policy update interval：1
- WM：1024 x 3、GELU、structured
- WM window：8
- WM batches：10 x 2048
- action limit：100
- scratch：无 teacher、BC、EMA、anchor、外部 actor/WM/critic 初始化
- command mix：10% zero / 40% vx / 10% vy / 20% wz / 20% 3D

## 3. 实验矩阵

### V0：现有基线

不重跑。作为所有比较的基线：

```text
utd CLI = 2.0
真实 control steps / iteration = 0.5
action noise = 0
actor ramp = 无
critic warmup = 无
start sampling = uniform
WM replay = uniform
iterations = 5000
```

### V1：只修正数据/更新比例

只改变：

```text
--utd 0.4
```

当前 trainer 使用：

```python
step_accumulator += 1.0 / utd
```

因此 `utd=0.4` 才对应每个 iteration 平均 2.5 个真实 control steps，
接近论文 Table A.5 的 data-to-update ratio 0.4。

预期 5k 数据：

```text
5000 x 2.5 x 4096 = 51.2M transitions
```

目的：只回答“5 倍真实数据是否是主要瓶颈”，不同时改变 actor 稳定化或采样。

### V2：V1 + actor 稳定化

在 V1 上增加：

```text
--action_noise 0.1
--critic_warmup_iters 500
--actor_ramp_iters 1000
```

语义：

1. 前 500 iterations actor 不更新，但 critic 可更新；
2. 第 500-1500 iterations actor learning rate 从 0 线性升到配置值；
3. WM 仍每个 iteration 更新；
4. base learning rate 仍为 2e-4，先不加入 cosine schedule。

目的：避免 actor 在 replay 很短、WM 尚不稳定时快速改变数据分布。

### V3：V2 + 改进 sampling

在 V2 上增加：

```text
--start_sampling low_return
```

并实现 WM replay 混合：

```text
50% uniform replay
25% low-return/failure-prioritized windows
25% archive windows
```

archive 保存：

- 高 normalized WM error；
- 低 real reward；
- 发生过真实 termination 的窗口。

目的：让 WM 持续复习困难、失败和高误差状态，避免 replay 被当前较窄的 actor gait 主导。

### V4：胜出 recipe 延长到 20k

只在 V1-V3 的 5k 固定命令验收出现明确收益时执行。

V4 必须：

- 从获胜 run 的 5k checkpoint 原配置 resume；
- 不重跑前 5k；
- 保存 10k、20k checkpoint；
- 不改变 reward、WM 接口或 command mix；
- 保持相同 random seed。

## 4. 5k 验收与筛选

训练结束后，串行评测三个 candidate 的 2k/5k checkpoint。不得在训练未退出时启动
evaluator。

评测：

- 共同 18 条固定命令；
- 每条 1000 control steps；
- seed 42、43、44；
- 记录 vx/vy/wz MAE、real reward、fall、leg/wheel action、四轮接触数。

主要比较对象：

| 指标 | A0 2k | A0 5k |
|---|---:|---:|
| vx/vy/wz MAE | 0.0919/0.0891/0.1983 | 0.1085/0.0777/0.1605 |
| 三轴总和 | 0.37926 | 0.34668 |
| real reward/step | 0.02403 | 0.02256 |
| fall | 0.000132 | 0 |
| leg action abs | 1.0878 | 1.1587 |
| wheel action abs | 1.7666 | 2.2646 |
| 轮接触数 | 1.633 | 1.597 |

候选成功条件：

- 三 seed 固定命令 fall 不高于 A0 5k；
- real reward 高于 0.02256，最好超过 A0 2k 的 0.02403；
- 三轴总和低于 0.34668；
- 至少一个方向满足 reward 提升 ≥2% 或三轴误差改善 ≥3%；
- WM physical 和 auxiliary 分组误差不能持续发散。

若 V1-V3 都没有优于 A0，停止该训练 recipe 扩预算，先做 WM 分项诊断。

## 5. 必须新增的训练诊断

当前只有聚合 `wm_loss` 和 `wm_err8`，不足以下一步归因。新增分组误差日志：

```text
base_lin_vel_rmse
base_ang_vel_rmse
gravity_rmse
joint_pos_rmse
joint_vel_rmse
body_height_rmse
leg_torque_rmse
wheel_contact_force_rmse
contact_count_error
```

另外记录：

```text
real_reward_per_step
imag_reward_per_step
imag_minus_real_reward
actor_action_abs
real_control_steps_total
replay_age_or_sampling_mix
```

这些量用于判断 WM 发散来自：

- 物理 state；
- torque；
- contact；
- 还是 imagined/real reward gap。

## 6. 条件实验

只有在 V3 仍未解决 WM 发散时，才进入接口实验：

### C1：split auxiliary loss

- 保持 reward auxiliary 18 维；
- 将 physical loss、torque loss、contact-force loss 和 contact-count loss 分组加权；
- 不增加新维度。

### C2：contact probability head

- 4 个轮接触由直接 force 回归改为 contact probability + force；
- contact probability 使用 BCE；
- 验证是否改善 contact-dependent reward 和真实 fall。

### C3：4 wheel torque auxiliary

- 只作为可选 WM 辅助量；
- 不改变 `joint_torques_l2` 和 `joint_power` 的 reward 定义；
- 需要证明轮 torque 能降低 contact/velocity error，否则删除。

不计划加入 mechanical arm torque。

## 7. 训练纪律

- 只使用一台 16 GiB 单卡；
- 任何时刻最多一个 4096-env Isaac 训练或 evaluator；
- 每个 run 独立目录；
- 不覆盖旧日志；
- 训练退出并释放显存后才能评测；
- 训练 reward 不作为最终验收；
- 不并行跑 V1/V2/V3；
- 不 commit，除非用户明确要求。

建议目录：

```text
logs/supermimic_velocity_only/v1_data_ratio_s42
logs/supermimic_velocity_only/v2_stable_s42
logs/supermimic_velocity_only/v3_sampling_s42
logs/supermimic_velocity_only/v3_sampling_s42_continue_20k
```

## 8. 执行顺序

1. 实现并测试 actor ramp、critic warmup 和 WM 分组日志；
2. 跑 V1 5k；
3. 跑 V1 2k/5k 固定命令评测；
4. 若 V1 有用，跑 V2 5k；
5. 跑 V2 2k/5k 固定命令评测；
6. 若 V2 仍有用，实现 priority/archive WM replay 并跑 V3 5k；
7. 跑 V3 2k/5k 固定命令评测；
8. 选择 5k 固定命令最佳者，决定是否 resume 到 20k；
9. 若进入20k，在10k、20k重复同样验收和停止门槛。
