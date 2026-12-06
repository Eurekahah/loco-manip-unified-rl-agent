# AS2W-PiperX SuperMimic scratch S1 记录（2026-12-05）

## 目标与边界

本轮只验证一个公平问题：完全不加载 PPO/BC/已有 SuperMimic actor、在线
teacher、WM critic 或 resume checkpoint，SuperMimic-style WM-RL 能否从随机
初始化学会 body-frame 速度跟踪。

首轮先只训练零命令和纯 `vx`，不追步态、抬腿效率、`vy`、`yaw` 或复杂 reset。
任何结果都不能与 E3/E5 warm-start 混为同一证据。

## 独立配套

| 项目 | 新路径 |
|---|---|
| task | `Supermimic-AS2W-PiperX-Scratch-v0` |
| 训练日志 | `logs/supermimic/2026-12-05_scratch_s1_vx/` |
| milestone | `checkpoints/supermimic_scratch/s1_vx/` |
| 训练脚本 | `scripts/reinforcement_learning/supermimic/train_scratch_s1_vx.sh` |
| wheel-only | `scripts/reinforcement_learning/supermimic/train_scratch_wheel_only.sh` |
| scratch 审计 | `scripts/reinforcement_learning/supermimic/verify_scratch.py` |

原有 `Supermimic-AS2W-PiperX-H85D435-v0`、E3/E5 checkpoint 和部署路线不变。

## S1 协议

- actor、WM、critic 全部随机初始化；所有外部路径为空；
- `teacher_mix=0`、DAgger/BC/behavior anchor 全部关闭；
- `require_scratch=true`，违反合约时 trainer 直接拒绝启动；
- 当前观测 `49 = ang_vel 3 + gravity 3 + command 3 + leg_pos 12 +
  leg_vel 12 + previous_action 16`；
- history `5 x 49`，逐帧保存命令，不复制当前命令；
- goal 为单帧直接 body-frame `[vx, vy, wz]`，无 waypoint、位置、姿态；
- reset 只随机平面 x/y/yaw；roll/pitch、初速度、外力、push 关闭；
- command 只含 20% zero 和 80% pure `vx in [-1, 1]`；
- H85 真实奖励没有 `upward`，imagined reward 也显式设为
  `upward=0`；
- 4096 envs，horizon 32，WM window 8，`utd=2`，action noise 0.25，
  actor LR scale 0.5，WM-only 1000 iter；之后 actor/critic 每轮更新；
- 5k/10k/20k 分别保存独立 checkpoint。

compact current observation 的切片顺序固定为：

```text
[ang_vel(3), gravity(3), command(3), leg_pos(12),
 leg_vel(12), previous_action(16)]
```

compact history frame 的顺序固定为：

```text
[ang_vel(3), gravity(3), leg_pos(12), leg_vel(12),
 previous_action(16), command(3)]
```

腿关节按 profile 的
`FL/FR/RL/RR × (hip,thigh,calf)` 显式映射，不依赖动作项拼接下标猜测。

## 启动

脚本面向 `isaaclab230-dev` 容器：

```bash
docker exec -it isaaclab230-dev \
  /workspace/loco-manip-unified-rl-agent/scripts/reinforcement_learning/supermimic/train_scratch_s1_vx.sh
```

另有 `ITERATIONS`、`SEED`、`LOG_DIR`、`CHECKPOINT_DIR` 环境变量可覆盖默认值。

## Scratch 审计

```bash
docker exec isaaclab230-dev /isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/verify_scratch.py \
  --checkpoint logs/supermimic/2026-12-05_scratch_s1_vx/checkpoint_00005000.pt \
  --require_actor_updates 1
```

checkpoint 的 `config`、`state_layout`、`actor_layout`、
`initialization` 和 `policy_updates` 应同时满足：外部路径为 `null`，
三个模型均为 `random`，teacher 未加载，且 actor 更新次数大于 0。

## 固定命令评测

checkpoint 保存 compact observation mode 和 5-step history，evaluator 从
checkpoint 恢复这些布局，不需要手工改 task：

```bash
docker exec isaaclab230-dev /isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/eval_command.py \
  --task Supermimic-AS2W-PiperX-Scratch-v0 \
  --headless \
  --checkpoint logs/supermimic/2026-12-05_scratch_s1_vx/checkpoint_00005000.pt \
  --actor_key actor_ema \
  --commands=-1.0,-0.5,0,0.5,1.0 \
  --wz_commands=0,0,0,0,0 \
  --steps 1000 \
  --warmup_steps 20
```

## 完成状态

CPU 核心测试 `30 passed`。64-env 与 16-env Isaac smoke 均完成随机初始化、
WM 更新、actor 更新和 checkpoint 审计。正式 4096-env S1 已于
`2026-12-05 15:15`（Asia/Shanghai）启动。1000 iter 前 WM-only 约
`2.6 iter/s`，actor 开始更新后约 `1.2–1.3 iter/s`。

### 诊断 checkpoint 结果

以下均为 250 steps（5 s）、20 steps warmup、`actor_ema`，只用于判断学习方向，
不能替代最终 20 s 验收。

| iteration | actor updates | vx 均值 `(-1,-0.5,0,0.5,1)` | vx 平均绝对误差 | done |
|---:|---:|---|---:|---:|
| 1500 | 500 | `-0.018,-0.017,0.009,0.002,0.004` | 0.597 | 0 |
| 2000 | 1000 | `-0.635,-0.612,-0.001,0.545,0.699` | **0.201** | 0 |

2000 iter 的结果表明策略已经出现正确的双向滚动方向，零命令也只漂移约
`0.001 m/s`。但 `vx=1` 仍明显欠速，且训练内 real reward 与 imagined reward
出现背离；继续跑到 5k 后再判断模型误差、探索和优化层的瓶颈。

2500 iter 的正式 20 s 诊断（1000 steps，`actor_ema`）：

| vx cmd | vx mean | wz mean | vx abs error | wz abs error | done rate |
|---:|---:|---:|---:|---:|---:|
| -1.0 | -0.847 | -0.101 | 0.153 | 0.108 | 0.00102 |
| -0.5 | -0.670 | -0.034 | 0.171 | 0.064 | 0.00102 |
| 0.0 | -0.005 | 0.010 | 0.006 | 0.020 | 0.00102 |
| 0.5 | 0.400 | -0.016 | 0.136 | 0.124 | 0.00102 |
| 1.0 | 1.234 | -0.102 | 0.260 | 0.171 | 0.00102 |

20 s 平均 vx 绝对误差约 `0.145`，wz 约 `0.097`。每个 done rate 接近
`1/980`，符合 episode 到时重置，但该版本 evaluator 尚未区分 timeout 与摔倒；
后续评测已增加独立 `fall_rate` / `timeout_rate` 列。

正式 S1 已于 `2026-12-06 03:04`（Asia/Shanghai）完成 20,000 iter：

- 墙钟 `13,675.637 s`（约 `3 h 48 min`）；
- 累计 `41,222,144` 个 environment steps；
- actor 实际更新 `19,000` 次；
- 最终 WM normalized loss 约 `22.43`；
- 最终 imagined reward 约 `0.05565`，训练内 real reward 约 `0.01292`；
- 最终平均 action absolute magnitude 约 `1.697`。

主要产物：

```text
checkpoints/supermimic_scratch/s1_vx/checkpoint_00020000.pt
checkpoints/supermimic_scratch/s1_vx/best_iter20000_actor_ema_jit.pt
```

20k checkpoint SHA-256：

```text
6087d29a355e599dc4ebc5c6a309f1cc0a3db40138d84ab5ef82b845d46fbeed
```

训练曲线视频：

```text
recordings/supermimic_scratch_s1/s1_training_curves_12s_h264.mp4
```

最终 low LR 阶段训练内 real、imagined reward 仍明显背离，因此没有用训练
reward 选模。

真实 scratch rollout 上的开环 WM 8-step 评测使用 16 env、128 steps、
action noise 0.1 和 256 个窗口：

| checkpoint | normalized RMSE | lin vel RMSE | ang vel RMSE | gravity RMSE | height RMSE |
|---|---:|---:|---:|---:|---:|
| 5k | 0.702 | 0.0480 | 0.2227 | 0.00614 | 0.00181 |
| 10k | **0.596** | 0.0412 | 0.2065 | 0.00466 | 0.00106 |
| 20k | 0.724 | 0.0404 | 0.2106 | 0.00386 | 0.00109 |

WM 在 10k 后开环误差回升，最差分项是关节状态；因此“长训稳定”并未完全
满足。策略的真实固定命令指标仍持续改善，但 imagined/real gap 和 WM 20k
退化说明训练后期存在 world-model exploitation。

真实仿真 reward 分项均值（五档命令，250 steps）解释了 fixed-command 与
总 reward 的不同向：`track_lin_vel_xy_exp` 从 5k 的 `1.899` 升到 10k 的
`1.942`、20k 的 `1.963`，但 `joint_torques_l2` 从 `-0.488` 降到 `-0.417`
后又到 `-0.518`。20k 相比 10k 的跟踪收益约 `+0.021`，力矩代价约
`-0.101`，因此总 reward 回落。当前结果应描述为“命令精度提高、力矩成本
也提高”，不能描述成所有优化目标一致改善。

### 正式 20 秒评测

每个 checkpoint 运行 1000 steps、20 steps warmup、五个固定 vx 命令。
`fall_rate=0`；`timeout_rate` 每个命令约 `1/980`，对应 20 秒 episode
到时重置，不是摔倒。

| checkpoint | actor | eval seed | vx 平均绝对误差 | wz 平均绝对误差 | 摔倒 |
|---|---|---:|---:|---:|---:|
| 5k | EMA | 42 | 0.0657 | 0.0896 | 0 |
| 10k | EMA | 42 | 0.0522 | 0.0935 | 0 |
| 20k | EMA | 42 | **0.0338** | 0.0775 | 0 |
| 20k | EMA | 43 | 0.0372 | 0.0997 | 0 |
| 20k | EMA | 44 | 0.0409 | 0.0844 | 0 |
| 20k | live | 42 | 0.0356 | 0.0765 | 0 |

20k EMA 三 seed 的 vx 误差均值为 `0.0373 ± 0.0036`，三 seed 全零摔倒。
20k EMA seed 42 的五个 vx 实测均值为
`-0.988 / -0.498 / 0.001 / 0.458 / 0.986`。

### 复杂 H85 泛化探针

不继续训练，直接把同一 20k EMA 策略放到原
`Supermimic-AS2W-PiperX-H85D435-v0`，启用 roll/pitch ±0.3 rad、初速度
±0.2、外力和周期 push，仍运行五个固定 vx 命令 1000 steps（20 s）：

| vx cmd | vx mean | vx abs error | fall rate | timeout rate |
|---:|---:|---:|---:|---:|
| -1.0 | -0.976 | 0.032 | 0 | 0.00102 |
| -0.5 | -0.502 | 0.034 | 0 | 0.00102 |
| 0.0 | 0.003 | 0.027 | 0 | 0.00102 |
| 0.5 | 0.518 | 0.037 | 0 | 0.00102 |
| 1.0 | 0.981 | 0.053 | 0 | 0.00102 |

复杂 reset 下平均 vx 绝对误差约 `0.0364`，五档仍全部零摔倒。该测试说明
S1 策略并非只适配简化 reset，但仍只验证纯 vx，不代表 `vy`、`wz` 已完成。

同一硬难度、1000-step 条件下，现有 PPO teacher 的 vx 平均绝对误差约
`0.0432`，S1 为 `0.0364`；teacher 的训练内 reward 更高，说明两者的 smoothness /
regularization 取舍不同，不能只按 reward 比较。该 teacher 也不是 from-scratch
基线：H85 attitude 微调本身从 `model_0` 到 `model_19999` 约 `41.0 h`，且仍从
更早的 HeadMount 20k checkpoint 热启动。S1 为 `3.8 h` 独立随机初始化；
两者任务和观测不同，因此这里只作为成本参考，不宣称严格的同任务 PPO 加速比。

结论：S1 满足当前纯 vx 初步成功线——固定命令连续 20 秒不摔，误差从 2500
iter 的约 `0.145` 降到约 `0.034`，零命令不漂移，actor 每轮有实际更新。
这证明该 SuperMimic 配置可以从完全随机初始化学会基本双向滚动，不依赖
PPO/BC/teacher。

限制：

- 本轮没有训练 `vy` 和 `wz`；不能据此宣称全向速度控制完成；
- 纯 vx 时仍存在少量非指令 yaw 漂移，个别 seed 在 `vx=-1` 的 20 秒平均
  `|wz|` 约 `0.16 rad/s`；
- imagined/real reward gap 很大，后续应把 WM 与真实 reward 对齐作为独立
  实验，而不能叠加 teacher 后宣称 scratch 成功；
- 这只是仿真结果，不是部署结论。
