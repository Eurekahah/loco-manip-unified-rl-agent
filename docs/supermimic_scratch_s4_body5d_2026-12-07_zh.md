# AS2W-PiperX scratch S4 Body5D 失败记录（2026-12-07）

## 最终状态

本实验未通过最终验收，不作为可用策略、代码基线或后续推荐模型。5k checkpoint
虽然达到首轮数值门槛，但默认姿态速度控制出现轮动作符号分裂和腿辅助推进，
姿态控制还存在固定 height 偏置、响应增益不足及高高度/pitch 联合边界退化。
这些问题会改变机器人真实滚动行为，不能由零摔倒率或平均绝对误差抵消。

2026-12-08 清理时已移除 Body5D 训练、任务注册、评测扩展和一次性脚本；本文
保留原始测量、失败判据和后续建议，作为失败案例。下文“首轮目标”“成功线”
等表述均指当时的数值门槛，不代表最终通过。

## 首轮数值验收

S4 已从单一随机初始化的 5D Body5D run 完成首轮目标，不加载 posture、
S2、PPO、BC、teacher 或任何预处理 actor/WM/critic。

最终部署 checkpoint 是 5k，而不是最后保存的 10k：

```text
checkpoints/supermimic_scratch/body5d_strict_highbody/checkpoint_00005000.pt
```

三 evaluator seed、25 条固定命令、每条 1000 steps（20 s）的结果为：

| metric | 三 seed 平均 |
|---|---:|
| `vx` absolute error | **0.0494 m/s** |
| `vy` absolute error | **0.0419 m/s** |
| `wz` absolute error | **0.0922 rad/s** |
| height absolute error | **0.0261 m** |
| pitch absolute error | **0.00714 rad** |
| fall rate | **0** |

75 条命令均满足 `survival_rate=1`。这同时达到：

- height 误差 `< 0.03 m`；
- pitch 误差 `< 0.08 rad`；
- 组合速度 + height/pitch 命令 20 s 零摔倒；
- 三个 seed 可复现；
- 10k 训练预算内；
- actor 实际更新；
- WM 8-step 独立评测无持续发散。

## 实验入口

```text
task: Supermimic-AS2W-PiperX-Scratch-Body5D-v0
train: scripts/reinforcement_learning/supermimic/train_scratch_body5d.sh
eval: scripts/reinforcement_learning/supermimic/eval_scratch_body5d.sh
record: scripts/reinforcement_learning/supermimic/record_body5d_pose.sh
logs: logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/
checkpoints: checkpoints/supermimic_scratch/body5d_strict_highbody/
```

正式训练命令：

```bash
ITERATIONS=17000 \
WM_BODY_HEIGHT_WEIGHT=20 \
WM_BODY_PITCH_WEIGHT=2 \
CHECKPOINT_ITERS=5000,10000,17000 \
LOG_DIR=.../2026-12-07_scratch_body5d_strict_highbody \
CHECKPOINT_DIR=.../body5d_strict_highbody \
scripts/reinforcement_learning/supermimic/train_scratch_body5d.sh
```

成功线在 10k 已达到，因此训练在 10k checkpoint 后主动停止，没有继续消耗
GPU 跑到 17k。

## 契约

- command：`[vx, vy, wz, height, pitch]`；
- 单位：`m/s, m/s, rad/s, m, rad`；
- `roll=0`；arm/EE target 固定；
- actor current observation：51 维；
- history：`5 x 51`，每帧保存自己的 command；
- command 范围：速度 `[-1,1]`、height `[0.40,0.45] m`、
  pitch `[-0.15,0.15] rad`；
- command mix：10% zero、30% pure vx、10% pure vy、15% pure yaw、
  15% body pose，剩余 20% full 5D；
- pitch 与 evaluator 统一使用 `asin(-gravity_x)`。

## 训练配方

```text
4096 envs
direct goal_length=1
history_length=5
horizon=32
utd=2
wm_window=8
wm_batches=8
wm_batch=2048
wm_hidden=1024,1024,1024
wm_structured=true
wm_activation=gelu
wm_only_iters=1000
policy_update_interval=1
actor_lr_scale=0.5
action_noise=0.3
policy_ema=0.995
pi_batch=2048
require_scratch=true
wm_body_height_weight=20
wm_body_pitch_weight=2
```

姿态 reward 权重是 imagined rollout 的训练 shaping。真实任务的 height/pitch
reward 权重仍保持原值 `0.001`，没有为评测修改部署任务。这个差异是 10k
短预算下学到姿态控制的关键，后续若做正式 reward 对齐，应把这个差异显式
消融。

## Scratch provenance

`initialization.json`：

```text
require_scratch=true
scratch_verified=true
resume=null
actor_init=null
world_model_init=null
critic_init=null
models.actor=random
models.world_model=random
models.critic=random
teacher_loaded=false
```

checkpoint 审计：

| checkpoint | actor updates | scratch verified |
|---|---:|---|
| 5k | 4,000 | true |
| 10k | 9,000 | true |

5k 达到成功线时：

```text
sim_steps = 10,502,144
wall_s = 3,736.912（约 1 h 2 min）
```

checkpoint SHA-256：

```text
5k:  b14c6741c18f2e8e2f9f5c87c9dc8e827c97b37b6c98769b7252afb8ef03e6ab
10k: 7337a7b66c7253445a6767ca2cba70b6f1b2d08f8dde552491341c44a7a6f006
```

## 5k / 10k A/B

使用同一个 8 命令短探针、actor EMA、seed 42：

| group | 5k vx/vy/wz | 10k vx/vy/wz | 5k height/pitch | 10k height/pitch |
|---|---|---|---|---|
| pure vx | **0.0313**/0.0223/0.0820 | 0.0383/0.0235/0.0893 | **0.0274/0.00247** | 0.0279/0.00301 |
| pure height | **0.0316/0.0180/0.0448** | 0.0434/0.0255/0.0597 | **0.0279/0.00443** | 0.0285/0.00314 |
| pure pitch | 0.0932/0.0544/**0.0782** | **0.0660/0.0338**/0.0924 | **0.0190/0.0235** | 0.0192/0.0259 |
| combined | **0.0504**/0.0906/**0.1334** | 0.0547/**0.0763**/0.1430 | **0.0193/0.0247** | 0.0203/0.0264 |
| zero | 0.0399/0.0236/**0.0640** | **0.0305**/0.0236/0.0722 | **0.0250/0.00389** | 0.0252/0.00308 |

10k 在部分分解上改善，但 pure vx、height、pitch 和多数组合指标轻微退步。
依据多目标部署规则，最终选择 5k balanced checkpoint。

## 正式三 seed 验收

命令集合包含 14 个 pure-axis/pose 命令、6 个速度+姿态组合命令、4 个额外
组合和 1 个全 zero 命令，共 25 条。每条 1000 steps。

| seed | vx | vy | wz | height | pitch | fall |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.04915 | 0.04704 | 0.09309 | 0.02601 | 0.00714 | 0 |
| 43 | 0.04961 | 0.03874 | 0.09264 | 0.02607 | 0.00714 | 0 |
| 44 | 0.04941 | 0.03984 | 0.09099 | 0.02609 | 0.00715 | 0 |
| average | **0.04939** | **0.04187** | **0.09224** | **0.02606** | **0.00714** | **0** |

日志中的 `timeout_rate=0.00102041` 来自 1000-step 末端边界的单次 reset，
不是摔倒；所有命令的 `fall_rate=0` 且 `survival_rate=1`。

### 三 seed 分组平均

| group | commands | vx | vy | wz | height | pitch | fall |
|---|---:|---:|---:|---:|---:|---:|---:|
| pure vx | 5 | 0.0403 | 0.0277 | 0.0865 | 0.0270 | 0.00307 | 0 |
| pure vy | 5 | 0.0528 | 0.0563 | 0.1037 | 0.0264 | 0.00610 | 0 |
| pure wz | 4 | 0.0418 | 0.0335 | 0.0842 | 0.0258 | 0.00338 | 0 |
| pure height | 2 | 0.0167 | 0.0133 | 0.0387 | **0.0286** | 0.00333 | 0 |
| pure pitch | 2 | 0.0723 | 0.0434 | 0.0911 | 0.0189 | **0.0233** | 0 |
| combined | 6 | 0.0686 | 0.0646 | 0.1242 | 0.0274 | **0.0107** | 0 |
| zero | 1 | 0.0352 | 0.0253 | 0.0680 | 0.0251 | 0.00364 | 0 |

pure vx 的 `0.0403 m/s` 误差优于 S2 5k 的 `0.0833 m/s`，5D 扩展没有造成
pure vx 退化。

## 扩展姿态矩阵诊断

为排查“姿态看起来不太对”，补跑了 107 条命令 × seed 42/43/44 × 1000 steps
的扩展矩阵：

- 15 条零速 height × pitch 密集网格；
- 60 条 vx/vy/wz 各轴与姿态极值/中值组合；
- 32 条 full-5D 组合；
- 每条命令记录逐 0.4 s 的 signed error 和 16 维 action trace。

扩展矩阵总体结果：

| metric | 三 seed 平均 |
|---|---:|
| height absolute error | 0.02551 m |
| height signed bias `actual-command` | **+0.02551 m** |
| pitch absolute error | 0.01504 rad |
| pitch signed bias | -0.00157 rad |
| fall rate | 0 |

### 时序

| step window | height abs / signed | pitch abs / signed |
|---|---|---|
| 100-300 | 0.02530 / +0.02530 m | 0.01554 / -0.00222 rad |
| 300-500 | 0.02528 / +0.02528 m | 0.01561 / -0.00215 rad |
| 500-700 | 0.02528 / +0.02528 m | 0.01567 / -0.00209 rad |
| 700-900 | 0.02526 / +0.02526 m | 0.01553 / -0.00234 rad |
| 900-980 | 0.02530 / +0.02530 m | 0.01532 / -0.00202 rad |

误差从 warmup 后开始就是固定偏置，不存在“再等一会儿会收敛”的瞬态问题。

### Height 指令响应

| height command | 实际平均 height | signed bias |
|---:|---:|---:|
| 0.400 m | 0.4341 m | +0.0341 m |
| 0.425 m | 0.4559 m | +0.0309 m |
| 0.450 m | 0.4661 m | +0.0161 m |

零速姿态网格拟合：

```text
actual_height =
    0.1377 + 0.7450 * height_command
    - 0.0155 * |pitch_command|
    - 0.0002 * pitch_command
```

理想响应应为 `actual_height = height_command`。当前响应增益只有约 `0.745`，
并且整体偏高；因此不是 evaluator 公式错误，而是 policy 对 height command
的可用响应被压缩，并带有约 2.5 cm 的恒定偏置。

### Pitch 方向与耦合

| pitch command | 实际平均 pitch（全矩阵） | signed bias | 绝对误差 |
|---:|---:|---:|---:|
| -0.150 | -0.1383 | +0.0117 | 0.0158 |
| -0.075 | -0.0740 | +0.0010 | 0.00325 |
| 0.000 | +0.0006 | +0.0006 | 0.00398 |
| +0.075 | +0.0739 | -0.0011 | 0.00393 |
| +0.150 | +0.1342 | -0.0158 | 0.0197 |

pitch 符号正确，但极值向零衰减，且正方向比负方向衰减更多。纯姿态
网格的 pitch 平均误差只有 `0.00673 rad`；加入速度后，各轴组合升到
`0.014-0.018 rad`，说明速度控制会占用腿的控制余量。

高高度与 pitch 极值的耦合最明显：

| command | 实际 height/pitch | pitch error |
|---|---|---:|
| h=0.450, p=-0.150 | 0.4667 / -0.1251 | 0.0249 |
| h=0.450, p=+0.150 | 0.4637 / +0.1107 | 0.0393 |

同一姿态下 `action_0=FL_hip` 与 `action_6=RL_hip` 在对应 pitch 方向几乎
100% 时间达到 action limit `3.0`。把部署 action limit 临时提高到
3.5/4.0/5.0 后，height/pitch 误差没有改善，说明进一步加大策略输出没有新增
有效控制权限；瓶颈在高伸展姿态下的腿/接触/姿态控制竞争，而非单纯 tanh
或 action clamp。

### 高高度姿态边界

又补跑了 `height={0.425,0.435,0.445,0.450}`、
`pitch={±0.15,±0.125,±0.10,0}` 的零速网格，3 个 seed 共 84 条命令，
全部零摔倒。主要边界：

| height | pitch | 实际 pitch | pitch 绝对误差 | roll | action abs |
|---:|---:|---:|---:|---:|---:|
| 0.425 | ±0.150 | -0.152 / +0.151 | 0.0030 / 0.0016 | 0.017 / 0.033 | 0.70 / 0.62 |
| 0.435 | ±0.150 | -0.146 / +0.142 | 0.0050 / 0.0086 | 0.066 / 0.015 | 0.86 / 0.80 |
| 0.445 | ±0.150 | -0.132 / +0.126 | 0.0187 / 0.0243 | 0.072 / 0.028 | 0.92 / 0.84 |
| 0.450 | ±0.150 | -0.127 / +0.115 | 0.0230 / 0.0346 | 0.071 / 0.031 | 0.93 / 0.85 |
| 0.450 | ±0.100 | -0.091 / +0.084 | 0.0097 / 0.0163 | 0.059 / 0.024 | 0.88 / 0.82 |

结论是命令域虽然是矩形 `[0.40,0.45] x [-0.15,0.15]`，但当前策略的
可靠联合姿态域不是矩形：

- `height <= 0.435`：`|pitch| <= 0.15` 可稳定跟踪；
- `height >= 0.445`：建议把 `|pitch|` 限制在约 `0.10`；
- `height=0.45, |pitch|=0.15` 属于当前策略的高伸展边界，不适合作为
  “精确姿态”工作点。

### EMA 对照

同 107 命令 seed 42 下：

| actor | height abs | pitch abs |
|---|---:|---:|
| `actor` | 0.02535 m | 0.01400 rad |
| `actor_ema` | 0.02551 m | 0.01494 rad |

EMA 不是 height 偏置来源；非 EMA 的 pitch 略好，但差异不足以改变结论。

所有 321 条扩展命令仍为 `fall_rate=0`，因此这是跟踪质量问题，不是稳定性
问题。后续若继续追求姿态精度，应优先：

1. 在 height/pitch 联合空间增加训练权重和采样密度；
2. 对高高度 + 非零 pitch 的边界样本加强训练；
3. 检查腿部高伸展姿态的接触/力矩余量，而不是提高 action limit；
4. 对 height 增加 signed bias / 响应增益诊断指标，不能只看绝对误差。

默认姿态速度矩阵、正/负 vx 的非对称轮动作和 PPO 同任务对照见
[Body5D 默认姿态速度与步态诊断](supermimic_body5d_velocity_gait_diagnosis_2026-12-07_zh.md)。

## WM 独立 8-step 评测

```text
num_envs=64
steps=128
windows=2048
action_noise=0.1
seed=42
```

| metric | result |
|---|---:|
| normalized RMSE, 8-step | **0.6239** |
| lin-vel RMSE | 0.0510 m/s |
| body-height RMSE | 0.00165 m |
| gravity RMSE | 0.00584 |
| joint RMSE | 0.6678 |

逐步 normalized RMSE：

```text
0.568, 0.605, 0.604, 0.635, 0.636, 0.642, 0.628, 0.668
```

误差随 horizon 缓慢增加，没有持续发散，且优于 warm-start 17k 候选训练内
约 `0.69-0.72` 的开环水平。

## 回放

4 段各 500 steps、50 FPS、640x360，并保留原始 MP4 与 H.264：

```text
recordings/supermimic_scratch_body5d/pose/height_0p40_h264.mp4
recordings/supermimic_scratch_body5d/pose/height_0p45_h264.mp4
recordings/supermimic_scratch_body5d/pose/pitch_neg_0p15_h264.mp4
recordings/supermimic_scratch_body5d/pose/pitch_pos_0p15_h264.mp4
```

画面叠加实测值。8 秒抽帧示例：

- height 0.40 m：指令 0.40，实际约 0.43；
- height 0.45 m：指令 0.45，实际约 0.47；
- pitch -0.15 rad：指令 -0.15，实际约 -0.12；
- pitch +0.15 rad：指令 +0.15，实际约 +0.11。

## 诊断经验

1. 默认 imagining height/pitch 权重 `0.001` 时，普通 scratch 5D 能学速度，
   但基本忽略姿态。
2. 机械动作响应探针证明腿动作可以改变 height/pitch，失败不是机械不可达。
3. posture-only 阶段可稳定学姿态；但 posture warm-start 不能作为 scratch
   主证据。
4. 单一 strict scratch run 直接使用 height 20、pitch 2 的 imagined shaping，
   在 2k 已同时出现速度下降与姿态 reward 增长，5k 达到首轮数值门槛；后续
   步态与边界诊断否定了部署可用性。
5. 10k 不一定更好；固定命令 A/B 仍是选择 checkpoint 的必要步骤。

## 剩余限制

- roll 固定为 0，未纳入 command；
- arm/EE target 固定，actor 仍不直接输出 arm joint action；
- height/pitch imagined shaping 与真实任务的 `0.001` 权重尚未对齐消融；
- 本轮只到 10k，且没有复杂 push/terrain 的 5D 泛化矩阵；
- 没有同任务 from-scratch PPO 严格对照，不能报告正式加速比。
- 默认姿态 pure-vx 出现非对称局部最优，正 vx 依赖腿辅助推进；
- 最终 Body5D 实验因步态、height 偏置和联合姿态边界问题判定失败。

## 验收文件

```text
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/initialization.json
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/train_log.csv
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/eval_5k_probe/
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/eval_10k_probe/
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/eval_5k_full/
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/eval_extended_matrix/
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/eval_extended_matrix/high_pose_boundary/
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/action_response/probe.log
logs/supermimic/2026-12-07_scratch_body5d_strict_highbody/wm_5k/wm8.json
```
