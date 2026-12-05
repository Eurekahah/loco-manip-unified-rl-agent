# SuperMimic AS2W-PiperX 修改与测试交接（2026-12-04）

## 1. 当前状态

* 分支：`codex/as2w-piperx`
* 工作区有未提交修改，没有 commit/push。
* 主训练容器：`isaaclab230-dev`
* 仓库容器路径：`/workspace/loco-manip-unified-rl-agent`
* 本机 GPU：RTX 3080 Laptop 16 GB
* 已验证：`tests/supermimic/test_core.py` 共 23 个 CPU 测试通过。

## 2. 已完成的 SuperMimic 修改

### 2.1 未来 waypoint goal

`supermimic/state.py` 新增：

```text
goal = 10 帧 × 9 维
每帧 = [vx, vy, wz, x, y, yaw, height, pitch, roll]
```

默认每 5 个控制步采样一帧，覆盖约 1 秒。速度使用 smoothstep 过渡，
位置和 yaw 在当前 heading frame 中积分，因此偏航命令会产生带曲率的局部轨迹。

相关参数：

```text
--goal_mode waypoint|velocity
--goal_length 10
--goal_stride 5
--goal_ramp_steps 8
```

旧 6 维 velocity-ramp 仍保留：

```text
--goal_mode velocity
```

### 2.2 actor / world model

* `HistoryActor` 增加未来 goal 输入和 goal running normalization。
* actor 当前输入：

  ```text
  policy_obs(83) + history(10×70) + goal(10×9)
  ```

* 没有历史 TCN、latent reconstruction 或 decoder reconstruction loss。
* world-model batch 和残差 target 做 running normalization。
* action 在进入 world model 前执行：

  ```text
  action_proc = raw_action * action_scale + action_offset
  ```

  与官方 `Dynamics.proc` 一致。

### 2.3 轮关节状态

wheel joint position 是无界量，直接进入状态/history 会导致 WM loss 达到数百到上千。
现在：

* SuperMimic 的状态、policy observation、history 中 wheel positions 置零。
* wheel velocity 保留。
* teacher 仍接收 Isaac Lab 原始的未修改 history。

### 2.4 Teacher 与 BC

新增 `supermimic/teacher.py`：

* 加载 RSL-RL `ActorCriticHistory` checkpoint。
* 使用 deterministic `act_inference`。

新增训练入口参数：

```text
--teacher_checkpoint
--teacher_mix
--teacher_mix_iters
--bc_steps
--bc_lr
--actor_init
```

当前已验证 recipe：

1. teacher BC 1024 个 vectorized steps。
2. 4.19M teacher samples，约 100 秒。
3. action MAE 从约 0.37 降到约 0.03。
4. 用 `bc_actor.pt` 初始化 SuperMimic actor。
5. SuperMimic 阶段 WM 和 actor 每个 iteration 同时更新。
6. 前约 800 iter 使用 `teacher_mix=0.3`，之后完全关闭 teacher。

teacher 不进入 WM loss、actor loss 或最终推理。

### 2.5 训练日志

`train_log.csv` 新增：

```text
actor_sim_reward
teacher_sim_reward
teacher_env_frac
actor_action_abs
teacher_action_abs
```

已有 actor 总梯度、不同 imagination 时刻的动作梯度，以及 9 个奖励分项。

### 2.6 环境任务

新增 H85/D435 SuperMimic 任务：

```text
Supermimic-AS2W-PiperX-H85D435-v0
Supermimic-AS2W-PiperX-H85D435-play-v0
```

当前训练中机械臂保持固定目标/PD，不进入 policy 的 16 维动作。

### 2.7 评测脚本

新增：

```text
scripts/reinforcement_learning/supermimic/eval_command.py
```

支持：

```text
--commands        vx 命令列表
--wz_commands     对应的 yaw-rate 命令
--steps
--warmup_steps
--real_time
--action_override
--no_force_commands
--headless
```

评测脚本会从 checkpoint 自动读取 goal mode、goal length、goal stride 和 goal dim。

## 3. 已验证结果

当前最佳是 fixed-command recipe 的 E5 EMA checkpoint：

```text
checkpoints/supermimic_recipe/e5_no_dagger_iter1800.pt
```

它在三个评测 seed 上平均为 `0.062 m/s / 0.151 rad/s`，9 个命令 500 步评测
均零摔倒。旧最佳同条件为 `0.099 / 0.230`，分别降低约 38% 和 34%。
完整 recipe、对照和视频见
`docs/supermimic_recipe_research_2026-12-04_zh.md`。

旧的 2000 iter checkpoint 结果保留作 baseline：

| vx 命令 | vx 实测 | 绝对误差 | 摔倒率 |
|---:|---:|---:|---:|
| -1.0 | -0.823 | 0.178 | 0 |
| -0.5 | -0.560 | 0.088 | 0 |
| 0.0 | 0.009 | 0.050 | 0 |
| 0.5 | 0.413 | 0.095 | 0 |
| 1.0 | 1.063 | 0.114 | 0 |

偏航：

| wz 命令 | wz 实测 | 绝对误差 | 摔倒率 |
|---:|---:|---:|---:|
| -1.0 | -0.686 | 0.350 | 0 |
| -0.5 | -0.441 | 0.139 | 0 |
| 0.5 | 0.406 | 0.147 | 0 |
| 1.0 | 0.698 | 0.306 | 0 |

旧最佳 baseline checkpoint：

```text
logs/supermimic/2026-12-04_waypoint10_bc1024_actorlr01_resume2000/last.pt
```

前向误差稍低、偏航稍弱的 checkpoint：

```text
logs/supermimic/2026-12-04_waypoint10_bc1024_resume5000/last.pt
```

## 4. 测试命令

以下命令都在宿主机执行。

### 4.1 CPU 单元测试

```bash
docker exec isaaclab230-dev \
  /isaac-sim/python.sh -m pytest -q \
  tests/supermimic/test_core.py
```

预期：

```text
27 passed
```

### 4.2 1 个 iteration 的 headless smoke

```bash
docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/train.py \
  --task Supermimic-AS2W-PiperX-H85D435-v0 \
  --num_envs 8 \
  --iterations 1 \
  --warmup_steps 4 \
  --horizon 4 \
  --wm_window 4 \
  --wm_batches 1 \
  --wm_batch 8 \
  --pi_batch 8 \
  --goal_mode waypoint \
  --goal_length 10 \
  --goal_stride 5 \
  --log_every 1 \
  --save_interval 1 \
  --headless
```

检查日志中以下值有限：

```text
wm_loss
pi_loss
v_loss
imag_reward
imag_survival
```

### 4.3 单独做 teacher BC

只生成 BC actor，不进入 SuperMimic：

```bash
TEACHER=/workspace/loco-manip-unified-rl-agent/checkpoints/remote_attitude_20k/2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt

docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/train.py \
  --task Supermimic-AS2W-PiperX-H85D435-v0 \
  --headless \
  --num_envs 4096 \
  --iterations 0 \
  --goal_mode waypoint \
  --goal_length 10 \
  --goal_stride 5 \
  --goal_ramp_steps 8 \
  --teacher_checkpoint "$TEACHER" \
  --bc_steps 1024 \
  --bc_lr 0.0003 \
  --teacher_mix 0 \
  --teacher_mix_iters 0 \
  --warmup_steps 0 \
  --log_dir logs/supermimic/bc_only_test
```

产物：

```text
logs/supermimic/bc_only_test/bc_actor.pt
logs/supermimic/bc_only_test/bc_metrics.json
```

### 4.4 从 BC actor 开始正式训练

```bash
TEACHER=/workspace/loco-manip-unified-rl-agent/checkpoints/remote_attitude_20k/2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt
BC_ACTOR=logs/supermimic/2026-12-04_waypoint10_bc1024_only_4096env/bc_actor.pt

docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/train.py \
  --task Supermimic-AS2W-PiperX-H85D435-v0 \
  --headless \
  --num_envs 4096 \
  --iterations 2000 \
  --lr_schedule_iterations 2000 \
  --goal_mode waypoint \
  --goal_length 10 \
  --goal_stride 5 \
  --goal_ramp_steps 8 \
  --horizon 16 \
  --utd 2.0 \
  --wm_batches 5 \
  --wm_batch 4096 \
  --pi_batch 2048 \
  --actor_init "$BC_ACTOR" \
  --actor_lr_scale 0.1 \
  --teacher_checkpoint "$TEACHER" \
  --teacher_mix 0.3 \
  --teacher_mix_iters 800 \
  --wm_only_iters 0 \
  --policy_update_interval 1 \
  --action_noise 0.1 \
  --log_every 20 \
  --save_interval 100 \
  --log_dir logs/supermimic/train_from_bc_test
```

本机预期吞吐：`2.2–2.5 it/s`。

### 4.5 断点续训

```bash
docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/train.py \
  --task Supermimic-AS2W-PiperX-H85D435-v0 \
  --headless \
  --num_envs 4096 \
  --iterations 5000 \
  --lr_schedule_iterations 5000 \
  --goal_mode waypoint \
  --goal_length 10 \
  --goal_stride 5 \
  --goal_ramp_steps 8 \
  --horizon 16 \
  --utd 2.0 \
  --wm_batches 5 \
  --wm_batch 4096 \
  --pi_batch 2048 \
  --actor_lr_scale 0.05 \
  --teacher_mix 0 \
  --teacher_mix_iters 0 \
  --wm_only_iters 0 \
  --policy_update_interval 1 \
  --action_noise 0.1 \
  --resume logs/supermimic/2026-12-04_waypoint10_bc1024_actorlr01_resume2000/last.pt \
  --log_dir logs/supermimic/resume_from_2000_test
```

### 4.6 固定前向命令评测

```bash
docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/eval_command.py \
  --task Supermimic-AS2W-PiperX-H85D435-v0 \
  --checkpoint /workspace/loco-manip-unified-rl-agent/logs/supermimic/2026-12-04_waypoint10_bc1024_actorlr01_resume2000/last.pt \
  --commands=-1.0,-0.5,0,0.5,1.0 \
  --steps 500 \
  --warmup_steps 20 \
  --headless
```

### 4.7 固定偏航命令评测

```bash
docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/eval_command.py \
  --task Supermimic-AS2W-PiperX-H85D435-v0 \
  --checkpoint /workspace/loco-manip-unified-rl-agent/logs/supermimic/2026-12-04_waypoint10_bc1024_actorlr01_resume2000/last.pt \
  --commands=0,0,0,0 \
  --wz_commands=-1.0,-0.5,0.5,1.0 \
  --steps 500 \
  --warmup_steps 20 \
  --headless
```

### 4.8 前向 + 偏航联合评测

```bash
docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/eval_command.py \
  --task Supermimic-AS2W-PiperX-H85D435-v0 \
  --checkpoint /workspace/loco-manip-unified-rl-agent/logs/supermimic/2026-12-04_waypoint10_bc1024_actorlr01_resume2000/last.pt \
  --commands=0.5,0.5,-0.5,-0.5 \
  --wz_commands=0.5,-0.5,0.5,-0.5 \
  --steps 500 \
  --warmup_steps 20 \
  --headless
```

## 5. 观察重点

有效训练应看到：

* `actor_sim_reward` 非负并维持，不随 teacher 关闭突然塌缩；
* `imag_reward` 缓慢上升；
* `imag_survival` 上升或稳定；
* `wm_err8` 保持在 `O(1e-3)`；
* `action_gn25/50/75` 不应长期全部为 0；
* `teacher_env_frac` 在 teacher 阶段接近 0.3，阶段结束后为 0；
* 固定命令评测中 `done_rate` 为 0 或很低。

需要注意：

* WM loss 下降并不等于真实控制学会；必须同时看 `actor_sim_reward` 和固定命令评测。
* `teacher_mix=1.0` 但没有 BC 时，replay 中没有 actor 自身动作分布，teacher 关闭时通常发生断崖。
* 当前从零训练 400–1000 iter 的旧实验奖励基本不升，不建议作为正式 baseline。

## 6. 已知问题

* GUI 黑屏与 SuperMimic 训练/评测数值无关。
* 容器当前缺少完整 NVIDIA Container Toolkit，图形链路需要 X11、GLX/GLVND 和 RTX 配置。
* `--enable_cameras` 不是低层控制训练所必需；当前任务不需要相机。
* `Supermimic-AS2W-PiperX-H85D435-play-v0` 会重新开放 body pose 范围，
  与当前在固定高度/姿态命令上训练的 checkpoint 不完全匹配。数值评测应使用训练任务 ID。

## 7. 主要改动文件

```text
source/rl_training/rl_training/supermimic/state.py
source/rl_training/rl_training/supermimic/models.py
source/rl_training/rl_training/supermimic/trainer.py
source/rl_training/rl_training/supermimic/env_adapter.py
source/rl_training/rl_training/supermimic/rewards.py
source/rl_training/rl_training/supermimic/teacher.py
scripts/reinforcement_learning/supermimic/train.py
scripts/reinforcement_learning/supermimic/eval_command.py
source/rl_training/rl_training/tasks/manager_based/locomotion/supermimic/
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/actions.py
tests/supermimic/test_core.py
```

详细实验记录见：

```text
docs/as2w_piperx_supermimic_zh.md
docs/supermimic_open_source_reproduction_zh.md
```
