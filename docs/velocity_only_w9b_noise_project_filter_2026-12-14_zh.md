# W9-B：官方 proprio noise + projection/filter 联合 scratch

日期：2026-12-14

## 1. 实验目的

在 W9 证明官方 proprio noise 能显著改善 strict W1 后，验证以下组合：

```text
official proprio noise
joint-limit smooth projection
leg action filter alpha = 0.7
wheel action filter alpha = 0.5
strict scratch
no teacher/BC/PPO
```

希望同时获得：

- noise 带来的低增益和鲁棒性；
- projection/filter 带来的低 action rate 和稳定接触。

## 2. 配置

```text
num_envs = 4096
iterations target = 5000
seed = 42
history = 5 x 49
19 PPO-aligned rewards
WM velocity22
critic warmup = 500
actor ramp = 1000
action_noise = 0
```

脚本：

```text
scripts/reinforcement_learning/supermimic/train_velocity_only_w9b_noise_project_filter.sh
```

训练到 3340 iteration 时根据持续退化提前停止，并评测已保存的 2k/3k checkpoint。

## 3. 训练过程

```text
800 iter:  sim reward ~0.039
1400 iter: sim reward ~0.033
1600 iter: sim reward ~0.022
1800 iter: sim reward ~0.029
2500 iter: sim reward ~0.019
3000 iter: sim reward ~0.014
3340 iter: sim reward ~0.008
           action_abs ~1.35
           train yaw abs error ~0.47
```

后半段持续退化，没有出现 W3 式恢复，故提前停止。

## 4. 固定 `vx=1.0` 结果

| checkpoint | reward | vx | contact | action diff | `Στ²dt` | work/m |
|---|---:|---:|---:|---:|---:|---:|
| W9 5k，无 projection/filter | **0.0240** | **1.019** | 0.912 | 0.326 | **103.3** | **294.5** |
| W9-B 2k | 0.0230 | 0.525 | 1.141 | **0.253** | 125.5 | 1133.5 |
| W9-B 3k | 0.0121 | 0.348 | 1.196 | 0.362 | 180.3 | 1944.7 |
| W3 5k | **0.0422** | **1.022** | **1.393** | **0.209** | **45.4** | **219.0** |

W9-B 2k 虽然 action diff 较低，但速度不足，机械功/m 极高。3k 继续退化。

## 5. 18 条固定命令

| checkpoint | MAE sum | reward | fall |
|---|---:|---:|---:|
| W9-B 2k | 0.854116 | 0.025059 | 0 |
| W9-B 3k | 1.011217 | 0.013829 | **0.003061** |

仍未形成稳定的三轴速度策略。

## 6. 结论

1. 同时从 scratch 开启 official proprio noise 和 projection/filter 没有产生
   预期协同，反而使优化更容易退化；
2. W3 之前的良好结果依赖分阶段训练：
   `W1 scratch -> W2 projection -> W3 filter`；
3. W9-B 不适合继续到 5k，提前终止。

## 7. 下一步

保持严格 scratch，不引入 teacher/BC/PPO，按照原先成功的课程顺序执行：

```text
W10-A:
  official proprio noise
  no projection/filter
  scratch 训练到 3k

W10-B:
  从 W10-A 3k resume
  开启 joint-limit projection
  再训练 2k

W10-C:
  从 W10-B resume
  开启 leg 0.7 / wheel 0.5 causal filter
  再训练 2k
```

核心问题是：W3 的成功是否来自“分阶段稳定器”，而不是同时开启所有接口。

## 8. 产物

```text
logs/supermimic_velocity_only/wm22_w9b_noise_project_filter_s42/
logs/supermimic_velocity_only/wm22_w9b_noise_project_filter_s42/eval/energy_summary.json
logs/supermimic_velocity_only/wm22_w9b_noise_project_filter_s42/eval/grid_summary.json
```

验证：

```text
53 SuperMimic tests passed
```

