# 下个 Session 开工 Prompt：H85D435 Rough 平地全姿态重训

> 直接把本文件整段作为下个 session 的起始 prompt。

## 1. 任务目标

继续 `AS2W-PiperX-HeadMount-H85D435` 的 rough 重训实验。当前结论是：

- 不再从 Axis / Hard Axis 继续训练；
- 不再从楼梯 checkpoint 开始 rough；
- 改为从平地全姿态 checkpoint 开始完整 rough 训练链；
- 扰动课程从线性 ramp 改为按滚动摔倒率自适应；
- 修复 pure yaw 训练不足的问题。

先完整阅读：

```text
docs/as2w_piperx_h85d435_rough_retrain_plan_zh.md
docs/as2w_piperx_h85d435_rough_training_zh.md
docs/as2w_piperx_h85d435_model_registry_zh.md
```

## 2. 环境与仓库

```text
仓库：D:\nvidia-isaac-sim\loco-manip-unified-rl-agent
Isaac Lab：D:\nvidia-isaac-sim\IsaacLab-5.1.0
Python：C:\Users\autolab\miniconda3\envs\env_isaac_lab\python.exe
Shell：PowerShell
时区：Asia/Shanghai
```

必须使用 PowerShell，不要使用 bash/WSL。

工作区当前有未提交修改，包括 teleop wrapper、Axis 任务、评测文档和训练队列。
先运行：

```powershell
git status --short
```

不要回滚不属于本 session 的改动。

## 3. 当前实验状态

已完成的探索性 Axis 训练：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-13_21-46-26_local_h85d435_rough_axis_3000/model_2999.pt

logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-14_04-37-02_local_h85d435_rough_hard_axis_2000/model_1999.pt
```

结论：

- 零命令和 pure vy 的横向漂移有改善；
- pure yaw 跟踪没有改善，仍约 `0.40 rad/s`；
- Main Axis mixed 5D 略退化，pure vy 出现 1 次倾角终止；
- 不继续从 Axis / Hard Axis 续训。

当前 rough 基线：

```text
Main: 2026-12-11_20-28-38_local_h85d435_rough_main_resume3_10000/model_9999.pt
Hard: 2026-12-12_04-45-00_local_h85d435_rough_hard_resume2_4000/model_3999.pt
```

下一轮起点改为：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/
2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt
```

## 4. 必须实现的改动

### 4.1 摔倒率自适应扰动课程

在 rough curriculum 中新增 `disturbance_levels_fall_gated`，替代线性
`disturbance_ramp`。

建议参数：

```text
initial_scale = 0.20
min_scale = 0.10
max_scale = 1.00
window_episodes = 200
window_steps = 4000
target_fall_rate_low = 0.01
target_fall_rate_high = 0.03
increase_step = 0.02
decrease_factor = 0.85
cooldown_steps = 1000-2000
```

规则：

```text
fall_rate > high:
    scale 快速下降

fall_rate < low 且 mean_distance 足够:
    scale 缓慢增加

low <= fall_rate <= high:
    保持不变
```

必须带滞回和冷却，scale 不得低于 0.10。日志记录 scale、fall rate、mean distance
和调整原因。

### 4.2 新 rough retrain 任务

新增任务，不修改现有 rough 基线：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Easy-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-Hard-v0
```

课程建议：

- Easy：完整 5D 语义，不使用纯轴特殊采样，standing 10%；
- Main：`zero 10% / vx 10% / vy 10% / yaw 10% / uniform 60%`；
- Hard：保持 Main 采样，先观察 yaw，再决定是否增加 pure yaw 比例。

### 4.3 Yaw 奖励修正

当前：

```text
track_lin_vel_xy_exp = 2.0
track_ang_vel_z_exp = 0.15
```

第一轮把 `track_ang_vel_z_exp` 改为 `0.5`。不要同时大幅修改采样比例、学习率和奖励。
如果 0.5 仍不足，再做 1.0 的独立 A/B。

### 4.4 禁止课程重置的中途续训

当前 checkpoint 不保存 terrain level、command stage、disturbance scale、history buffer
或 env common step counter。

因此：

- 每个阶段新建 run；
- 阶段间从上一阶段最终 checkpoint 热启动；
- 同一阶段内不要中途 resume 后继续用连续 iteration 解释课程；
- 若必须 resume，先实现 curriculum state 保存/恢复，否则不要启动长训练。

## 5. 代码位置

优先检查并修改：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/rough_env_cfg.py

source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/stair_env_cfg.py

source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/stair_curriculum.py

source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/agents/rsl_rl_ppo_cfg.py

source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/__init__.py

scripts/tools/run_local_training_queue.py
```

## 6. 验证顺序

1. 静态编译；
2. `probe_task_cfg.py` 解析三个新任务；
3. 命令采样探针检查 Main 的 `10/10/10/10/60` 分布；
4. 扰动课程单元测试：高摔倒率下降、低摔倒率上升、滞回区间保持、scale clamp；
5. 16 env、2 iteration 的 Easy/Main/Hard smoke；
6. 确认 checkpoint 加载来源和 curriculum 日志；
7. 全部通过后再启动正式训练。

smoke 示例：

```powershell
conda run --no-capture-output -n env_isaac_lab python scripts\reinforcement_learning\rsl_rl\train.py `
  --task History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Retrain-v0 `
  --num_envs 16 --max_iterations 2 --seed 42 --headless `
  --resume --reset_iteration `
  --checkpoint "logs\rsl_rl\history_anchor_as2w_piperx_headmount_h85d435\2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k\model_19999.pt" `
  --run_name smoke_h85d435_rough_retrain
```

## 7. 正式训练建议

阶段与预计时间：

```text
Easy 2000  = 4.6 h
Main 10000 = 22.8 h
Hard 4000  = 9.1 h
合计       ≈ 36.5 h
```

加启动和保存，预计 `37-40 h`。

正式启动前先向用户确认训练窗口。启动后设置一个预计完成时间之后 20-30 分钟的
一次性 heartbeat 检查训练状态和效果。

## 8. 评测要求

基线：

```text
Flat Attitude model_19999
Current Rough Main model_9999
Current Rough Hard model_3999
```

候选：

```text
Rough Retrain Main
Rough Retrain Hard
```

固定命令：

```text
zero
pure +vx / -vx
pure +vy / -vy
pure +wz / -wz
mixed 5D
```

记录 `error_vel_xy`、`error_vel_yaw`、摔倒/终止、四轮接触、最小 Fz、penetration、
height/pitch 和 EE 误差。必须分 flat、rough、slope、boxes 统计。

## 9. 交付物

- 自适应扰动 curriculum 和单元测试；
- 三个 retrain 任务及 runner；
- 训练队列条目；
- 命令采样和扰动 curriculum 探针；
- 训练结果与评测文档；
- 更新 `docs/as2w_piperx_h85d435_rough_retrain_plan_zh.md`；
- 给出是否替换现有 Main/Hard 部署模型的明确结论。
