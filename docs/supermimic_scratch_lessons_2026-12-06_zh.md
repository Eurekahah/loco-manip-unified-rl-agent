# AS2W-PiperX SuperMimic scratch 经验与失败清单

## 1. 结论

当前已验证的最有效路线是：

```text
直接 body-frame 命令
+ 紧凑 locomotion 观测
+ 可探索的动作噪声
+ actor 每轮更新
+ WM-only warm-up
+ 简单 reset
+ 固定命令评测选模
```

该组合能从随机初始化训练出稳定三维速度控制。它不是单一变量的消融结论；
改变其中任一项时，应保持其它项不变。

## 2. 建议保留的最优配置

### 2.1 直接命令 goal，不使用 waypoint

S1/S2 使用：

```text
goal = [vx_body, vy_body, wz_body]
goal_length = 1
goal_dim = 3
```

对比旧实现：

```text
10 帧 × 9 维 waypoint = 90 维 goal
```

旧 waypoint 要求随机 actor 同时理解未来位置、yaw、height 和姿态轨迹。
直接命令显著降低了初始探索难度。后续增加 height/pitch 时，也应优先采用
直接 5 维命令，不要退回长 waypoint。

### 2.2 紧凑 actor 输入

当前 `compact_motion`：

```text
current observation = 49
history = 5 × 49

current:
[ang_vel 3, gravity 3, command 3, leg_pos 12,
 leg_vel 12, previous_action 16]

history frame:
[ang_vel 3, gravity 3, leg_pos 12, leg_vel 12,
 previous_action 16, command 3]
```

关键点是：

- 删除机械臂位置/速度历史；
- 删除轮子角度历史；
- 删除固定 EE goal 和 body-pose 重复观测；
- 保留 12 个 hip/thigh/calf 腿关节位置和速度；
- 保留 16 维上一动作；
- history 每帧存自己的 command，不能把当前 command 复制到全部历史帧。

严格说，旧实现的轮子位置曾在 state/history 中被显式置零，但仍占用接口维度。
新实现直接把它们从 actor 输入中删除。WM 物理 state 仍可保留这些维度，用于
动力学学习和诊断。

### 2.3 足够且持续的 actor 更新

推荐起点：

```text
num_envs = 4096
horizon = 32
utd = 2.0
wm_window = 8
wm_batches = 8
wm_batch = 2048
wm_hidden = 1024,1024,1024
wm_structured = true
wm_activation = gelu
wm_only_iters = 1000
policy_update_interval = 1
actor_lr_scale = 0.5
action_noise = 0.25–0.30
policy_ema = 0.995
pi_batch = 2048
```

之前 actor 每 10 轮更新、action noise 为 0、只训练几百到 3000 iter 的配置，
不能作为 scratch 失败证据。

### 2.4 简单 reset 起步

当前有效 reset：

```text
x/y random
yaw random
z = standing height
roll/pitch = 0
initial velocity = 0
no external force/torque
no push
```

外部 push 不进入 action，也没有在 WM context 中编码，因此 WM 不可能可靠预测
事件发生时刻。先删除它们，避免把不可观测事件计入 WM 拟合误差。

复杂 H85 reset/push 只作为训练后的泛化探针。balanced S2 5k 在复杂 H85 上
20 条三维命令、20 秒仍全部零摔倒，说明简单 reset 训练并非只适用于无扰动环境。

### 2.5 Reward 的语义对齐

- H85 真实任务没有 `upward`，WM imagined reward 也必须设 `upward=0`；
- height/pitch 增加后，WM reward 必须同步增加真实任务中存在的 height/pitch
  跟踪项；
- 不能用训练内 reward 选 checkpoint。

### 2.6 Checkpoint 选择

必须使用固定命令 rollout：

- 固定 vx/vy/wz；
- 每条运行 20 秒；
- 输出实际速度、绝对误差、fall/timeout；
- 至少三个 evaluator seed；
- 同时看动作幅值、reward 分项和 WM 开环误差。

S2 5k 与 10k 对比：

| checkpoint | 20 命令平均 vx/vy/wz 误差 |
|---|---|
| 5k | **0.0919 / 0.0670 / 0.1346** |
| 10k | 0.0692 / 0.0947 / 0.1665 |

所以 10k 的 vx 更准，但最终 balanced 选择 5k。

## 3. 已验证的产物

### Pure vx，腿轮联合

```text
checkpoints/supermimic_scratch/s1_vx/best_iter20000.pt
```

- 20k iter，4096 envs；
- 墙钟约 3 h 48 min；
- 三 eval seed vx 误差 `0.0373 ± 0.0036`；
- 20 秒零摔倒；
- 复杂 H85 泛化误差约 `0.0364`。

### Wheel-only pure vx

```text
checkpoints/supermimic_scratch/wheel_only_vx/best_iter10000.pt
```

- 10k iter；
- 20 秒 vx 误差约 `0.0382`；
- 纯 yaw 未训练，直接测试失败，不能据此宣称 wheel-only 已学会 yaw。

### 完整三维速度

```text
checkpoints/supermimic_scratch/s2_3d/best_balanced_iter5000.pt
checkpoints/supermimic_scratch/s2_3d/best_balanced_iter5000_actor_ema_jit.pt
```

- 5k iter，约 1 h，10.5M env steps；
- 三 eval seed × 20 命令 × 20 秒，全部零摔倒；
- 20 命令平均误差 `vx 0.0919 / vy 0.0670 / wz 0.1346`；
- 复杂 H85 reset/push 下也全部零摔倒。

## 4. 失败或不应重复的改动

| 改动 | 结果 | 结论 |
|---|---|---|
| 长时间提高 teacher mix | 部署误差变差 | 不解决问题 |
| DAgger 权重 10 或 2 | 训练 reward 变高但 fixed-command 变差 | 不要用 teacher action MSE 做主 loss |
| 增大 behavior anchor | 限制策略改进 | 不作为 scratch 方案 |
| action noise=0 细调 | 无收益或略差 | 不重复 |
| actor interval=10 | 1000 iter 仅约 100 次更新 | 不是公平 scratch baseline |
| 200–3000 iter 判定 from-scratch 失败 | 探索和更新明显不足 | 不据此下结论 |
| 在简单速度任务上叠加复杂 reset | 随机 actor 几乎只采到失败 | 先简后难 |
| WM 训练中包含 push/外力 | 事件不可从 action/context 预测 | 先删除，后显式建模 |
| 直接用训练 reward 选 checkpoint | 与真实命令误差不同向 | 必须 fixed-command 评测 |
| 默认选最后 checkpoint | S2 10k 的 vy/组合控制回退 | 选 balanced checkpoint |

## 5. 指标口径

`wm_loss` 是 58 维归一化平方误差之和：

```text
loss ≈ sum_dim(normalized_error_dim^2)
```

loss=20 约等于每维 normalized MSE=0.345、normalized RMSE=0.587。它不是单维
MSE，也不是物理单位一致的误差。

当前独立 8-step 开环 RMSE：

- S1 20k：`0.724`
- S2 5k：`0.684`
- S2 10k：`0.665`

速度项的 RMSE 约 `0.057 m/s`，height 约 `0.0013 m`，joint state 仍是主要误差源。

Real reward 是每 `0.02 s` 的逐步加权值。主跟踪项上限约
`track_lin=0.04 + track_ang=0.02`，再叠加正负正则项。因此：

- wheel-only 稳定策略约 `0.054`，接近上限；
- 完整三维策略约 `0.013–0.016`，表示跟踪已完成但力矩/动作代价高；
- 不能用 `0.0x` 与常见逐步 reward≈1 的任务直接比较。

## 6. 机械臂 IK 的判断

当前 `ee_ik` 是 **0 维 policy action**：

```text
arm target = ee_pose command
policy action does not include arm/IK target
```

它不是完全不可观测：WM context 含 EE command，WM state 含 arm joint state。
但它不是由 actor 联合控制的外生控制通道，arm 动态会对机体力矩、COM 和接触
产生 actor 无法直接决定的响应。

建议：

1. 下一阶段继续固定 arm/EE，先只增加 height/pitch；
2. 可单独比较当前 IK 固定目标和 HoldJointPosition 固定 arm，确认是否为显著
   WM mismatch；
3. 只有完成 5D body command 后，才研究 actor 显式输出 arm action 与 EE reward。

