# 下一 Session Prompt

请在 `/home/zyp/loco-manip-unified-rl-agent` 中继续纯速度
SuperMimic-style scratch baseline 实验。

首先完整阅读：

```text
docs/velocity_only_supermimic_next_experiment_design_2026-12-10_zh.md
docs/velocity_only_supermimic_vs_ppo_results_2026-12-10_zh.md
docs/supermimic_wm_convergence_two_runs_2026-12-10_zh.md
docs/supermimic_ppo_reward_alignment_2026-12-09_zh.md
docs/velocity_only_supermimic_vs_ppo_experiment_plan_2026-12-09_zh.md
```

目标不是重跑 V0，而是按文档依次测试：

```text
V1: 只将当前 CLI --utd 从 2.0 改为 0.4
V2: V1 + action noise 0.1 + critic warmup 500 + actor ramp 1000
V3: V2 + low-return/failure start sampling + 50/25/25 WM replay sampling
V4: 只有固定命令验收明显胜出时，从最佳 5k resume 到 20k
```

必须保持：

- 19 项 PPO-aligned reward；
- 不恢复 body pose tracking；
- 当前 WM 接口：58 physical + 18 reward auxiliary；
- auxiliary 仍是 12 leg torque + 4 wheel contact force + 2 contact count；
- 首轮不增加 wheel/arm torque，不增加 learned reward/observation/termination head；
- 4096 env、scratch、无 teacher/BC；
- 每次只运行一个 4096-env Isaac 训练或 evaluator。

先检查：

```bash
git status --short
git log -3 --oneline
docker exec isaaclab230-dev bash -lc '
  cd /workspace/loco-manip-unified-rl-agent
  ps -eo pid,etime,cmd | grep -E "[s]upermimic/train.py|[e]val_command.py|[e]val_fixed_command.py"
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
'
```

不要覆盖工作区已有未提交修改，不要删除旧日志或 checkpoint。

实现要求：

1. 为 `TrainConfig`/`train.py` 增加 actor ramp 与 critic warmup 参数；
2. 保持 V1 为单变量实验，只改 UTD；
3. 增加 WM 分组误差日志；
4. 仅在 V3 实现 WM priority/archive replay；
5. 增加对应单元测试；
6. 每个 run 使用独立日志目录。

执行顺序：

1. 先做语法和单元测试；
2. 串行训练 V1 5k；
3. 训练进程完全退出、GPU 释放后评测 V1 的 2k/5k；
4. 根据固定命令结果决定是否运行 V2；
5. 同样决定 V3；
6. 选择 5k 固定命令最佳者，再决定是否 resume 到 10k/20k。

最终验收必须使用共同 18 条固定命令和 seed 42/43/44，报告：

- vx/vy/wz MAE；
- real reward；
- fall；
- leg/wheel action；
- wheel contact count；
- WM physical/torque/contact 分组误差；
- imag-real reward gap；
- steps 和 wall-clock。

训练内 reward 不能替代固定命令验收。
