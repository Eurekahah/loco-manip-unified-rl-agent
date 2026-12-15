# 下一 Session Prompt：速度级 WM 与关节限位

请在 `/home/zyp/loco-manip-unified-rl-agent` 中继续纯速度
SuperMimic-style scratch 实验。

首先完整阅读：

```text
docs/velocity_only_wm_acceleration_limit_experiment_plan_2026-12-11_zh.md
docs/velocity_only_supermimic_vs_ppo_results_2026-12-10_zh.md
docs/velocity_only_supermimic_next_experiment_design_2026-12-10_zh.md
docs/supermimic_ppo_reward_alignment_2026-12-09_zh.md
```

同时对照官方代码：

```text
/home/zyp/supermimic-references/supermimic-official/src/supermimic/representations.py
/home/zyp/supermimic-references/supermimic-official/src/supermimic/models.py
/home/zyp/supermimic-references/supermimic-official/src/supermimic/learners/wm_learner.py
/home/zyp/supermimic-references/supermimic-official/src/supermimic/learners/policy_learner.py
```

本轮目标不是完整复现官方 motion/velocity 双链路，也不是继续盲目增加 iteration。
本轮只验证两个明确问题：

1. 将 WM 核心预测从完整 76 维 state residual 改为速度级 22 维；
2. 修复 imagined joint-limit reward 在 sanitize/clamp 后恒为零的问题。

必须保持：

- 外部 WM state 接口仍为 58 physical + 18 reward auxiliary；
- auxiliary 仍为 12 leg torque + 4 wheel contact force + 2 contact count；
- 不增加 wheel/arm torque；
- 不增加 learned reward/observation/termination scalar head；
- 19 项 PPO-aligned reward；
- 不恢复 body pose tracking；
- 4096 envs；
- scratch 主实验无 teacher/BC/anchor；
- 每次只运行一个 4096-env Isaac trainer 或 evaluator。

本轮 WM 要求：

- 核心网络只预测：

```text
Δbase_lin_vel     3
Δbase_ang_vel     3
Δ12 leg joint vel 12
Δ4 wheel joint vel 4
= 22
```

- 12 个 leg joint positions 由速度积分；
- projected gravity 和 body height 由速度积分；
- 6 个 arm joint 和 2 个 gripper joint 的 q/qdot 在 imagined rollout 中冻结；
- 4 个 wheel joint positions 不预测、不计 loss；
- 18 维 reward auxiliary 使用独立输出 slice 和监督 loss；
- 拆分记录 core delta loss、integrated consistency loss、aux loss 和 total loss。

Joint-limit 修复要求：

- reward 必须使用未按 joint limit 裁剪的 raw predicted leg q；
- `sanitize_state` 只能在 reward 之后处理 NaN/Inf、宽边界和可选 projection；
- 保持原始 19 项 reward 权重，第一版不加入新 margin；
- 增加 raw overrun 和 imagined/real `joint_pos_limits` 诊断；
- 增加单元测试，证明越界 q 会产生负 reward 和非零 actor 梯度。

执行前检查：

```bash
git status --short
git log -3 --oneline
ps -eo pid,etime,cmd | rg 'supermimic/train.py|eval_command.py'
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
```

不要覆盖未提交修改，不要删除旧日志或 checkpoint。

执行顺序：

1. 检查代码和当前 V4 20k 日志，记录当前的限位问题；
2. 实现 22 维核心预测、aux 独立输出和 loss 分组；
3. 修复 reward-before-clamp；
4. 增加单元测试；
5. 运行 syntax、`git diff --check` 和全部 SuperMimic 单元测试；
6. 可选但推荐：从当前 V4 20k checkpoint resume 1000 iteration，仅修复限位
   reward 顺序，做诊断 resume；独立日志目录，不作为 scratch 主结果；
7. 串行训练 W1 scratch 5k；
8. trainer 完全退出、GPU 释放后评测 2k/5k；
9. 只有通过文档门槛才 resume 到 10k/20k；
10. safety margin/action projection 仅在 exact hinge 仍失败时作为独立 W2。

W1 关键配置：

```text
num_envs=4096
iterations=5000
seed=42
utd=0.4
horizon=32
wm_window=8
wm_batches=10
wm_batch=2048
wm_hidden=1024,1024,1024
action_noise=0.1
critic_warmup_iters=500
actor_ramp_iters=1000
start_sampling=uniform
wm_replay_sampling=uniform
19 PPO-aligned rewards
no body pose tracking
```

推荐的独立目录：

```text
logs/supermimic_velocity_only/limit_reward_fix_resume20k_s42
logs/supermimic_velocity_only/wm22_accel_s42
```

每个 evaluator 使用独立目录，例如：

```text
.../eval_2k
.../eval_5k
.../eval_10k
.../eval_20k
```

固定命令验收：

```text
共同 18 条命令
seed 42/43/44
每条 1000 control steps
```

W1 5k 晋级门槛：

- fall = 0；
- 三轴 MAE 总和 <= 0.243；
- real reward >= 0.030；
- real `joint_pos_limits` 平均绝对值至少比 V4 20k 下降 50%；
- imagined limit penalty 不再恒为零；
- wheel contact count >= 2.0；
- 视频中不再出现明显关节限位、僵硬顶死或异常轮腿分裂。

如果 W1 5k 未达到门槛，不继续 10k/20k。

最终报告：

- vx/vy/wz MAE；
- real reward 和 19 项分项；
- fall；
- leg/wheel action；
- wheel contact count；
- core/integrated/aux/total WM loss；
- WM 分组误差；
- raw joint-limit overrun；
- imag/real joint-limit、joint acceleration、wheel acceleration、contact force；
- imag-real reward gap；
- env steps、optimizer steps、wall-clock；
- 前进、低速、转向视频。

训练 reward 和 WM loss 不能替代固定命令验收。
