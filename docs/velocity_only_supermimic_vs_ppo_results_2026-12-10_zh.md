# 纯速度 SuperMimic vs PPO 结果与训练曲线（2026-12-10）

本文记录三个可视化/验收对象：

| 编号 | 策略 | checkpoint / run | 说明 |
|---|---|---|---|
| A-2k | SuperMimic official-style | `checkpoint_00002000.pt` | A run 的 2k 预算视图 |
| A-5k | SuperMimic official-style | `checkpoint_00005000.pt` | A run 的完成态 |
| B-5k | PPO / PPORoA | `model_4999.pt` | 已完成 5000 次更新；RSL-RL 最终文件按最后一个更新编号命名 |

**A-2k 与 A-5k 是同一个 SuperMimic run 的两段训练曲线，不是两个独立训练。**
因此两条曲线在 2k 之前重合；本文把 2k 作为较早的预算视图，把 5k 作为完整 run。

## 1. 训练奖励曲线

绘图样式仿照 SuperMimic 论文 arXiv:2610.28480 中的 training return 图：白底、
无上/右边框、蓝色表示 SuperMimic、橙色表示 PPO、最终点使用 marker、水平虚线
表示较早预算的训练奖励水平，并同时给出 wall-clock 和 environment steps 两种横轴。

![Training reward vs wall-clock time](imgs/velocity_only_training_reward_vs_wall_time_2026-12-10.png)

![Training reward vs environment steps](imgs/velocity_only_training_reward_vs_env_steps_2026-12-10.png)

曲线口径：

- SuperMimic 使用 `train_log.csv` 中的 `sim_reward`，即真实仿真中的每环境步奖励；
- PPO 使用控制台中的 `Mean reward / Mean episode length`，转换为每环境步奖励，
  避免把“每回合 return”和 SuperMimic 的“每步 reward”直接混画；
- 浅色细线为原始日志，粗线为移动平均；
- steps 图使用对数横轴，因为 A-5k 约 10.5M steps，而 B-5k 约 491.5M steps。

最终训练内 reward/step：

| 对象 | iterations | environment steps | wall-clock | training reward/step |
|---|---:|---:|---:|---:|
| A-2k | 2,000 | 4,358,144 | 34:05 | 0.02669 |
| A-5k | 5,000 | 10,502,144 | 1:30:49 | 0.02250 |
| B-5k | 5,000 | 491,520,000 | 5:46:57 | 0.05605 |

注意：上表是训练内 reward，不是最终验收指标。最终选择使用下方固定命令 real reward。

## 2. 共同固定命令统计

评测口径：

- 18 条共同命令；
- 每条 20 秒 / 1000 control steps；
- SuperMimic warmup 20 steps；
- PPO warmup 20 steps；
- 三个 evaluator seed：42、43、44；
- 表中数值为三 seed、18 命令的平均；
- 轮接触数是四个轮中接触力大于 1 N 的平均数量。

| 对象 | vx MAE | vy MAE | wz MAE | 三轴总和 | real reward/step | fall | leg action abs | wheel action abs | 轮接触数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A-2k | 0.09189 | 0.08907 | 0.19829 | 0.37926 | 0.02403 | 0.000132 | 1.0878 | 1.7666 | 1.633 |
| A-5k | 0.10854 | 0.07769 | 0.16045 | 0.34668 | 0.02256 | 0 | 1.1587 | 2.2646 | 1.597 |
| B-5k | **0.06995** | **0.05183** | **0.09082** | **0.21260** | **0.05303** | 0 | **0.3251** | **1.1630** | **3.077** |

### 2.1 B 的 checkpoint 变化

| checkpoint | vx MAE | vy MAE | wz MAE | 三轴总和 | real reward/step | fall | leg abs | wheel abs | 轮接触数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B-500 | 0.09480 | 0.26916 | 0.09891 | 0.46287 | 0.04326 | 0 | 0.4253 | 1.2515 | 3.832 |
| B-1000 | 0.08066 | 0.07060 | 0.10611 | 0.25738 | 0.05080 | 0 | 0.4058 | 1.2410 | 3.249 |
| B-2000 | 0.07236 | 0.05895 | 0.09427 | 0.22558 | 0.05238 | 0 | 0.3611 | 1.1575 | 3.133 |
| B-5000 | 0.06995 | 0.05183 | 0.09082 | 0.21260 | 0.05303 | 0 | 0.3251 | 1.1630 | 3.077 |

PPO 在 500 iterations 时 reward 已超过 SuperMimic 的 2k/5k 固定命令 reward，
但 vy 仍是弱项。到 1000 iterations 时，三轴误差总和已经优于 A-2k 和 A-5k。
按已有 checkpoint 和相邻点线性插值，PPO 综合速度跟踪达到 A 水平约在
950-1000 iterations；500 和 1000 之间没有保存正式验收 checkpoint。

## 3. 三 seed 一致性

| 对象 | vx std | vy std | wz std | 三轴总和 std | reward std |
|---|---:|---:|---:|---:|---:|
| A-2k | 0.00571 | 0.00239 | 0.00951 | 0.01727 | 0.000644 |
| A-5k | 0.00334 | 0.00222 | 0.00423 | 0.00255 | 0.000322 |
| B-5k | 0.02309 | 0.01612 | 0.01851 | 0.05772 | 0.001605 |

PPO 的平均性能更高，但 seed 方差明显大于 SuperMimic。尤其 seed42 的三轴误差总和
约 0.1351，而 seed43/44 分别约 0.2292/0.2735。

## 4. 纯 vx 命令下的轮接触与抬腿行为

下表为三 seed 平均。A 在纯 vx 命令下也经常只有约 1-2 个轮接触，说明它频繁抬轮/抬腿；
B 在大部分中低速直线命令下保持接近四轮接触，但高速时也会失去一个轮。

| 对象 | vx +0.5 接触数 | vx +1.0 接触数 |
|---|---:|---:|
| A-2k | 1.42 / 4 | 1.27 / 4 |
| A-5k | 1.87 / 4 | 1.57 / 4 |
| B-500 | 3.81 / 4 | 3.29 / 4 |
| B-1000 | 3.66 / 4 | 3.05 / 4 |
| B-2000 | 3.82 / 4 | 3.06 / 4 |
| B-5000 | 3.77 / 4 | 3.04 / 4 |

因此：

1. “SuperMimic 的轮经常抬起”成立；它具有明显的腿辅助动作风格。
2. “PPO 始终四轮着地”不成立；B 在 vx ±1 时通常只有约 3 个轮接触。
3. B 的平均接触更完整、leg action 更小，整体更接近轮式底盘。

## 5. 零命令静止行为

seed42、20 秒、固定零命令：

| 对象 | vx/vy/wz MAE | real reward/step | leg action abs | wheel action abs | 轮接触数 | fall |
|---|---:|---:|---:|---:|---:|---:|
| A-2k | 0.0522 / 0.0344 / 0.1047 | 0.03222 | 0.454 | 0.849 | 2.669 | 0 |
| A-5k | 0.0589 / 0.0457 / 0.1467 | 0.02663 | 0.573 | 0.943 | 1.590 | 0 |
| B-5k | **0.0174 / 0.0078 / 0.0258** | **0.06075** | **0.105** | **0.202** | **3.912** | 0 |

B-5k 的零命令速度误差和动作幅值明显更低。

## 6. 如何解读“PPO 更好但 SuperMimic 更快”

两套方法的 iteration 含义不同：

- SuperMimic 使用 UTD=2，平均约 `4096 / 2 = 2048` env steps/iteration；
- PPO 使用 `num_steps_per_env=24`，约 `4096 x 24 = 98,304` env steps/iteration。

因此：

- A-5k 约 10.50M env steps、1.5 小时；
- B-5k 约 491.52M env steps、5.8 小时；
- B 达到 A 的三轴综合水平约需 1000 iterations、98.40M env steps、1.16 小时；
- A 到自己的 2k 水平只需 4.36M env steps、34 分钟。

结论应表述为：

- PPO 在更大的数据预算下达到更高的最终性能和更低的动作幅值；
- SuperMimic official-style 在达到自身可用水平时仍有明显更低的样本和墙钟成本；
- 不能直接用“5000 iterations vs 5000 iterations”得出两者每步效率相同的结论。

## 7. 产物

曲线：

- `docs/imgs/velocity_only_training_reward_vs_wall_time_2026-12-10.png/.svg`
- `docs/imgs/velocity_only_training_reward_vs_env_steps_2026-12-10.png/.svg`

可复现脚本：

- `scripts/reinforcement_learning/supermimic/plot_velocity_only_training_reward.py`

原始训练和评测：

- `logs/supermimic_velocity_only/official_velocity_only_s42/train_log.csv`
- `logs/supermimic_velocity_only/official_velocity_only_s42_eval_rerun_console.log`
- `logs/rsl_rl/ppo_as2w_piperx_velocity_only/train_velocity_only_s42.console.log`
- `logs/rsl_rl/ppo_as2w_piperx_velocity_only/eval_full`

复现命令：

```bash
docker exec isaaclab230-dev bash -lc '
cd /workspace/loco-manip-unified-rl-agent &&
/isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/plot_velocity_only_training_reward.py
'
```
