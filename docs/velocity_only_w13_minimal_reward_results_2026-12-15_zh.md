# W13 最小奖励与 physical-only WM 实验结果

> 归档说明（2026-12-20）：本文记录历史实验。相应训练及评估脚本位于 Git 分支 archive/supermimic-w13-w14-20261220（cf39fd9）；当前实现取舍与修正结论见 [复现阶段总结](supermimic_reproduction_lessons_2026-12-20_zh.md)。

日期：2026-12-15
任务：`Supermimic-AS2W-PiperX-VelocityOnly-Official-v0`
训练谱系：严格 scratch，无 teacher、BC、PPO 或外部 actor 初始化。

## 1. 结论

**W13-A 失败，不运行 W13-B。**

W13-A 确实是按最小奖励训练的，不是 19 项：

```text
reward profile = official_velocity_minimal
state = 58 physical
reward_aux_dim = 0
WM input = 128 = 58 physical + 16 action + 54 sim context
WM output = 22 core deltas
训练 reward = 6 项：
  track_lin_vel_xy_exp
  track_ang_vel_z_exp
  body_upright_exp
  body_height_exp
  action_rate_l2
  soft_joint_limit
```

训练日志 `reward_components.csv` 每行只有上述 6 项为非 NaN。Isaac 环境启动时显示的
`Reward Manager contains 19 active terms` 是任务环境的评测 reward manager，不是
SuperMimic 的 imagination 训练目标。

按本次会话用户最新要求，正式验收采用真实 evaluator 轨迹上的轻量化
`official_velocity_minimal` 6 项 reward；原始 19 项只保留作诊断对照。

即便采用轻量化 reward，W13-A 仍明确失败：

1. best checkpoint 2000 的三 seed 18 命令真实 Profile A reward 为 **0.0411**，
   低于 W12 的 **0.0611** 和 W3 的 **0.0586**；Profile B 仅 **0.0250**。
   如果机械沿用原 `0.040` 的数值线，Profile A 仅高出约 2.9%，但同口径下远低于
   W12/W3，且下面的所有行为门槛均失败，因此不能据此判为通过。
2. tracking、fall、pitch、contact、work/m 全部未达到既定行为门槛：
   - 18 命令 MAE sum = **0.726**（门槛 `<= 0.243`）；
   - contact = **0.679**（门槛 `>= 2.0`）；
   - pitch std = **0.123**（门槛 `<= 0.02`）；
   - fall_rate_sum = **0.00442**（门槛 `0`）；
   - 固定 `vx=1` work/m = **885.6**（门槛 `<= 100`）。
3. 在同一真实状态集上，W13-A 的 8 步 WM core RMSE 比 W12 更差，说明删除
   contact/torque aux 没有改善 WM 可靠性。
4. 视频可见明显姿态倾斜、低 contact 和不稳定运动，与数值指标一致。

因此，本轮结果不支持“仅用 6 项运动学奖励 + physical-only core22 WM 即可从 scratch
独立学出稳定速度策略”的假设。

## 2. 实验配置与时间

W13-A：

```text
run_name = wm22_w13a_minimal_kinematic_s42
num_envs = 4096
iterations = 5000
seed = 42
horizon = 32
wm_window = 8
wm_batches = 10
wm_batch = 2048
wm_hidden = 1024,1024,1024
wm_activation = gelu
wm_structured = true
wm_prediction_mode = core22_noaux
wm_input_mode = official_dynamics_54
official proprio noise = on
action_projection = smooth
action_filter = leg 0.7 / wheel 0.5
lr = 2e-4 constant
require_scratch = true
```

训练实际耗时 `6562.6s`，约 **1 小时 49 分**，`19:54` 左右完成：

```text
checkpoint 2000  ~= 18:47
checkpoint 3500  ~= 19:20
checkpoint 5000  ~= 19:54
```

所有里程碑 checkpoint 均记录：

```text
scratch_verified = true
actor/world_model/critic = random
teacher_checkpoint = None
bc_steps = 0
teacher_mix = 0
actor_anchor_weight = 0
real_ppo_enabled = False
state reward_aux_dim = 0
WM input dim = 128
WM auxiliary prediction dim = 0
```

W13-B 脚本已准备：

```text
scripts/reinforcement_learning/supermimic/
  train_velocity_only_w13b_minimal_energy_s42.sh
```

其配置只比 W13-A 多一个 `leg_abs_mechanical_power` 项（`lambda=1e-3`）。
按计划，只有 W13-A 的 tracking/fall/pitch/contact 基本可行且 `work/m > 100`
时才运行。W13-A 未通过这些前提，因此 **W13-B 未启动**。若启动，其预计训练耗时
与 W13-A 接近，约 **1 小时 49 分**。

## 3. 固定命令 `vx=1.0` 验收

seed 42、1000 steps、20 warmup。`Profile A/B` 为在真实 evaluator 状态上计算的
轻量化真实 reward；`19项` 仅作诊断对照。

| checkpoint | Profile A | Profile B | 19项 reward | contact | work/m | pitch std | action diff |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **2000** | **0.04009** | **0.02417** | **0.01835** | **0.699** | **885.6** | **0.170** | **0.449** |
| 3500 | 0.03006 | -0.00129 | -0.00191 | 0.553 | 2246.6 | 0.180 | 0.660 |
| 5000 | 0.03152 | 0.00244 | 0.00158 | 0.584 | 1166.5 | 0.273 | 0.659 |

2000 是三个 checkpoint 中相对最好的一项，但三项均远未达标。

## 4. 18 命令网格（seed 42）

`Profile A/B` 直接来自真实轨迹状态与动作；`MAE sum` 为 vx/vy/wz 三项 MAE 之和。

| checkpoint | Profile A | Profile B | 19项 reward | MAE sum | contact | pitch std | action diff | fall_rate_sum |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2000** | **0.04094** | **0.02489** | **0.01762** | **0.7336** | **0.686** | **0.121** | **0.456** | **0.00612** |
| 3500 | 0.03081 | 0.00097 | 0.00082 | 1.0977 | 0.542 | 0.178 | 0.638 | 0.00816 |
| 5000 | 0.02882 | -0.00193 | -0.00485 | 1.1482 | 0.568 | 0.231 | 0.757 | 0.01429 |

最佳 checkpoint 选为 **2000**。

## 5. 最佳 checkpoint 2000 三 seed 轻量化验收

| evaluator seed | Profile A | Profile B | MAE sum | contact | pitch std | action diff | fall_rate_sum |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.04094 | 0.02489 | 0.7336 | 0.686 | 0.1208 | 0.4556 | 0.00612 |
| 43 | 0.04105 | 0.02488 | 0.7345 | 0.682 | 0.1239 | 0.4512 | 0.00510 |
| 44 | 0.04143 | 0.02512 | 0.7102 | 0.670 | 0.1240 | 0.4543 | 0.00204 |
| **均值** | **0.04114** | **0.02496** | **0.7261** | **0.679** | **0.1229** | **0.4537** | **0.00442** |

Profile A 分项三 seed 均值：

```text
track_lin_vel_xy_exp   +0.02578
track_ang_vel_z_exp    +0.01477
body_upright_exp       +0.00052
body_height_exp        +0.00152
action_rate_l2         -0.00146
soft_joint_limit       -0.00000
```

与原始 19 项相比，轻量化 Profile A 在 W13-A 上给出的排序结论一致：2000 最好，
但远弱于 W12/W3，核心问题仍是策略本身没有学出稳定行走，而非 reward 权重单位。

## 6. 与 W12、W3 的轻量化真实验收对照

同一 seed 42、同一 18 命令网格、同一 Profile A 公式：

| 策略 | Profile A | Profile B | contact | pitch std | action diff | MAE sum | fall_rate_sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| **W12 6000** | **0.06107** | **0.05978** | **2.338** | **0.0063** | **0.1616** | **0.1950** | **0** |
| W3 5000 | 0.05862 | 0.05498 | 1.571 | 0.0245 | 0.2265 | — | — |
| W13-A 2000 | 0.04094 | 0.02489 | 0.686 | 0.1208 | 0.4556 | 0.7336 | 0.00612 |
| W13-A 3500 | 0.03081 | 0.00097 | 0.542 | 0.1777 | 0.6382 | 1.0977 | 0.00816 |
| W13-A 5000 | 0.02882 | -0.00193 | 0.568 | 0.2309 | 0.7566 | 1.1482 | 0.01429 |

## 7. 训练过程与 WM 质量

### 7.1 训练后期行为

W13-A 的 actor 动作幅值从初期约 0.08 持续增大到 5000 iter 的 **2.37**，
真实 19 项 reward 从初期约 0.040 降到 **-0.0058**，未出现后期恢复。
这与早期 scratch/W9 的 WM exploitation/模式漂移现象一致。

最终训练日志（iteration 5000）：

```text
imag_reward = 0.0326
sim_reward  = -0.0058
actor_action_abs = 2.37
wm_total_loss = 1.75
wm_core_delta_loss = 2.77
```

### 7.2 同一真实状态集上的 WM 公平对照

使用同一 W12 actor、同一 seed 42、64 envs × 128 steps 采集真实轨迹，保存的
physical state SHA256 与 action SHA256 在两个 WM 评测中完全一致；在相同的
2048 个 8 步窗口上比较：

| 指标 | W12 WM | W13-A 2000 WM | 变化 |
|---|---:|---:|---:|
| WM input dim | 175 | 128 | 去 task/prev/aux |
| reward aux | 有（18 维） | 无 | 删除 |
| base lin vel RMSE | 0.08735 | **0.14249** | 更差 |
| base ang vel RMSE | 0.33463 | **0.59397** | 更差 |
| gravity RMSE | 0.01186 | **0.03333** | 更差 |
| joint pos RMSE | 0.03796 | **0.05641** | 更差 |
| joint vel RMSE | 1.63627 | **2.07062** | 更差 |
| body height RMSE | 0.00784 | **0.01229** | 更差 |
| 物理 core RMSE | 1.0558 | **1.3397** | 更差 |

因此，删除 aux 与 task context 后，WM 在所有 core 分组上均未改善。结合训练轨迹，
原因不只是 aux 误差：当前 scratch 优化过程、policy/WM 相对学习速度以及重复的
WM exploitation 才是更直接的问题。

## 8. 视频验收

视频位于：

```text
logs/supermimic_velocity_only/wm22_w13a_minimal_kinematic_s42/videos/
  forward.mp4
  turn.mp4
  low_speed.mp4
  sheets/forward_sheet.jpg
  sheets/turn_sheet.jpg
  sheets/low_speed_sheet.jpg
```

| 场景 | 实测 vx | 实测 wz | reward | contact | fall |
|---|---:|---:|---:|---:|---:|
| forward `vx=1.0` | 0.749 | -0.049 | 0.0186 | 0.706 | 0 |
| turn `wz=0.5` | -0.075 | 0.282 | 0.0166 | 0.706 | 0 |
| low `vx=0.2` | 0.207 | -0.180 | 0.0153 | 0.646 | 0.0021 |

抽帧目视检查：机身明显前倾/侧倾，速度跟踪差，低速时出现横向漂移和失稳；没有
达到 W12 的“四轮支撑、无单轮枢轴、无明显抽搐”标准。

## 9. 实现与验证

主要代码变更：

```text
source/rl_training/rl_training/supermimic/rewards.py
  - OfficialVelocityRewardWeights
  - official_velocity_minimal_reward_components（严格不读取 reward_aux）
  - official_velocity_energy_reward_components

source/rl_training/rl_training/supermimic/models.py
  - WM input_mode: legacy_context_67 / official_dynamics_54
  - velocity22 支持 reward_aux_dim=0
  - core22_noaux 强制 aux=0，输出仅 22 维

source/rl_training/rl_training/supermimic/trainer.py
  - wm_reward_profile / wm_input_mode 与 profile 权重配置
  - official_dynamics_54 只输入 58 physical + 16 action + 54 sim context
  - profile 日志、均值/方差统计、checkpoint 元数据与 scratch 审计

scripts/reinforcement_learning/supermimic/train.py
  - 新增 CLI profile、input mode 和 profile 权重参数

scripts/reinforcement_learning/supermimic/eval_command.py
  - W13 checkpoint 的 WM state 可为 aux=0，但真实 evaluator 仍从环境读取
    contact/torque，不把评估辅助量反馈给 actor

scripts/reinforcement_learning/supermimic/eval_world_model.py
  - 支持 official_dynamics_54、core22_noaux 与共享 actor 的公平 WM 对照
```

新增离线诊断/验收脚本：

```text
scripts/reinforcement_learning/supermimic/
  diagnose_minimal_reward_w13.py
  analyze_w13_lightweight_acceptance.py
```

验证结果：

```text
git diff --check                                  通过
python -m py_compile                             通过
SuperMimic 单元测试                              66 passed
W13-A 2-env smoke（Profile A/B）                   通过
W13-A 4096-env 5000-iter 严格 scratch 训练          完成
```

## 10. 后续建议

1. 不要恢复 contact/torque aux 作为默认方案；它没有在本轮带来收益。
2. W13-A 的直接失败点是 scratch policy 在 WM 尚未稳定时迅速漂移。下一步应优先
   做可控诊断：降低 actor lr、增加 WM-only warmup、拉开 WM 与 actor 更新节奏，
   并在固定真实步数上监控动作幅值和 WM core RMSE。
3. 在 W13-A 未达到 fall-free、contact>=2、pitch<=0.02 之前，不应启动 W13-B；
   否则 analytic power 只会叠加在已经失稳的策略上。
4. 若重新测试 Profile A，建议保持当前 reward 定义和 core22 WM 不变，只改一项
   训练动力学因素（例如 actor_lr 或 wm_only_iters），以便把“奖励设计问题”和
   “scratch 优化稳定性问题”分开。
