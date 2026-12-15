# W9：官方 SuperMimic proprio noise 复现实验

日期：2026-12-14  
范围：严格 scratch SuperMimic，无 teacher、BC、PPO 权重或 PPO policy update。

## 1. 复现缺口

对照官方代码时发现：

```text
supermimic/envs/world_model_env.py::_synth_sensor()
  -> compute_actor_sensor(..., noisy=True)

WorldModelEnv.reset()
  -> _warmstart_past_sensors()
  -> add_proprio_noise(...)
```

官方 SuperMimic 会在 imagination 中给当前 sensor 和 history 加 proprio
噪声。此前的 W1/W3 没有实现该机制。

官方噪声范围：

```text
projected_gravity ±0.05
base_ang_vel      ±0.20 rad/s
joint_pos         ±0.01 rad
joint_vel         ±0.50 rad/s
action             0
```

当前 compact 49-D observation/history 已完成对应缩放和列掩码：

```text
current observation:
  ang_vel * 0.25 -> ±0.05
  joint_vel * 0.05 -> ±0.025
  command/action -> 0

history:
  raw ang_vel -> ±0.20
  raw joint_vel -> ±0.50
  command/action -> 0
```

噪声只在 imagination 中启用，部署 actor 保持无噪声。

## 2. W9 配置

```text
num_envs = 4096
observation = compact49
history = 5 x 49
19 PPO-aligned rewards
WM velocity22
horizon = 32
critic warmup = 500
actor ramp = 1000
action_noise = 0
action_projection = none
action_filter = none
require_scratch
```

代码：

```text
scripts/reinforcement_learning/supermimic/train_velocity_only_w9_proprio_noise.sh
scripts/reinforcement_learning/supermimic/train_velocity_only_w9_proprio_noise_resume5k.sh
```

## 3. seed42：相同 5k 预算直接对照

固定 `vx=1.0`、1000 steps：

| policy | reward | contact | action diff | `Στ²dt` | work/m | positive work/m |
|---|---:|---:|---:|---:|---:|---:|
| W1，无 proprio noise | 0.012015 | 0.829 | 0.5173 | 120.17 | 441.61 | 273.62 |
| **W9，官方 proprio noise** | **0.023988** | **0.912** | **0.3258** | **103.28** | **294.46** | **190.78** |

变化：

```text
reward              +99.7%
contact             +10.1%
action diff         -37.0%
Στ²dt               -14.0%
work/m              -33.3%
positive work/m     -30.3%
```

18 条固定命令：

| policy | vx MAE | vy MAE | wz MAE | MAE sum | reward | fall |
|---|---:|---:|---:|---:|---:|---:|
| W1 5k | 0.206663 | 0.104240 | 0.182463 | 0.493367 | 0.012921 | 0 |
| **W9 5k** | **0.099485** | **0.073237** | **0.129028** | **0.301750** | **0.027621** | **0** |

因此 proprio noise 不是无关细节，它显著降低了高频动作和机械功，并改善跟踪。

## 4. 多 seed 1500 iter 方差

### 4.1 `vx=1.0` 机械指标

| seed | reward | vx | contact | action diff | work/m | leg power | rear power |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.00778 | 0.099 | 1.339 | 0.244 | 1056.73 | 148.75 | 74.92 |
| 43 | 0.00945 | 0.041 | **1.701** | 0.332 | **1605.28** | 144.94 | **35.21** |
| 44 | **0.00955** | **0.621** | 0.936 | 0.320 | 668.47 | 400.40 | 273.98 |

### 4.2 18 命令

| seed | MAE sum | reward | contact | fall |
|---:|---:|---:|---:|---:|
| 43 | 1.086575 | 0.013617 | - | 0 |
| 44 | 1.156146 | 0.007668 | - | **0.004082** |

1500 iter 时 actor 刚刚结束 ramp，三个 seed 都未形成稳定速度策略，且方差很大。
所以早期 1500-iter 不能用于确认最终 gait 品质，只能用于发现问题和粗筛。

seed42 扩到 5k 后显著改善，说明需要与 W1 相同预算比较。

## 5. 结论

本轮确认：

1. 官方 proprio noise 是当前实现缺失的真实复现项；
2. 补齐后 strict scratch 在同一 seed/预算下 reward、动作平滑和能耗均显著改善；
3. 单独补 noise 仍不足以达到 V4/W3 的效果；
4. 1500-iter 多 seed 方差过大，seed44 还出现 fall；
5. W3 的高耗能步态不能只归因于“缺少 observation noise”，但 noise 缺失确实
   放大了抖动与高增益反馈。

## 6. 下一实验

严格保持无 teacher/BC/PPO，下一步应做 **W9-B：official proprio noise +
joint-limit projection + causal action filter，从零 scratch 训练 5k**。

理由：

- proprio noise 已证明能够降低动作高频和机械功；
- W2/W3 已证明 projection/filter 能显著降低关节限位和动作率；
- 两者的组合尚未在 scratch 5k 中测试；
- W3 没有 official proprio noise，因此当前最佳 scratch 并不是完整官方机制
  与工程稳定器的组合。

W9-B 配置：

```text
official proprio noise
action_projection = smooth
margin = 0.1
leg filter alpha = 0.7
wheel filter alpha = 0.5
action_noise = 0
strict scratch
5k iterations
seed 42/43/44
```

优先目标：

```text
action diff < 0.20
contact >= 2.0
work/m <= 100
MAE sum <= 0.243
fall = 0
```

## 7. 产物

```text
logs/supermimic_velocity_only/wm22_w9_proprio_noise_s42/
logs/supermimic_velocity_only/wm22_w9_proprio_noise_s43/
logs/supermimic_velocity_only/wm22_w9_proprio_noise_s44/
logs/supermimic_velocity_only/wm22_w9_proprio_noise_summary.json
logs/supermimic_velocity_only/wm22_w9_proprio_noise_gait_summary.json
```

验证：

```text
53 SuperMimic tests passed
```

