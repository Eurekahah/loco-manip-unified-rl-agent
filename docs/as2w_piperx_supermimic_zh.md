# AS2W-PiperX 的 SuperMimic 风格低层训练复现

> 目标：在现有 AS2W-W + PiperX（四轮足 + 机械臂）代码上，复刻 SuperMimic
> “**仿真采数据 → 可微世界模型 → imagined rollout 反传策略**”的训练范式，
> 同时保留 `[vx, vy, wz]` 速度指令接口与多地形能力。
>
> 设计原则：**不替换现有 PPO，不改部署接口，不做侵入式修改**。新训练栈是独立入口，
> 复用 AS2W 现有的 Isaac Lab 环境、观测、动作与奖励语义。

> 官方、轮腿和四足开源实现的复现结果与横向对比见
> [`supermimic_open_source_reproduction_zh.md`](supermimic_open_source_reproduction_zh.md)。

> **2026-12-04 当前最佳**：E5 EMA（structured 1024 WM + special command
> sampling + policy EMA + anchor，`teacher_dagger_weight=0`）。固定 `vx/wz`
> 三评测 seed 平均误差为 `0.062 m/s / 0.151 rad/s`，旧最佳为 `0.099 / 0.230`。
> 完整 recipe、消融与视频见
> [`supermimic_recipe_research_2026-12-04_zh.md`](supermimic_recipe_research_2026-12-04_zh.md)。

## 1. 为什么单独做一套训练器

仓库里已经有 `History-Adaptation-AS2W-PiperX-v0` + `OnPolicyRunnerHis` 的 PPO 路径。
SuperMimic 与 PPO 的差异在于“策略梯度从哪来”：

* PPO：真实环境 rollout，优势估计 + clipped surrogate；
* SuperMimic：学习一个可微世界模型，在模型里做短 horizon BPTT，用可微奖励反传策略。

两者对环境接口的要求一致，但训练循环完全不同。因此这里新增 `supermimic/` 子包，
只把环境当作“数据源”，不触碰原 PPO 的 runner、checkpoint 和部署导出。

## 2. 本体观测接口与未来 goal

AS2W-PiperX 的单帧本体观测和历史仍沿用 PPO 策略的部署语义：

| 项 | 维度 | 说明 |
|---|---:|---|
| `policy_obs` | 83 | `ang_vel*0.25 + gravity + cmd + joint_pos + joint_vel*0.05 + last_action + ee_goal + body_pose` |
| `history` | 10 x 70 = 700 | 单帧 `ang_vel + gravity + joint_pos + joint_vel + last_action` |
| `goal` | 10 x 9 = 90 | 每帧 `[vx, vy, wz, x, y, yaw, height, pitch, roll]` |
| `action` | 16 | 12 腿位置 + 4 轮速度；SuperMimic 训练中机械臂固定默认姿态，不占动作维度 |

`goal` 由轻量 waypoint planner 从当前状态和速度/高度/姿态命令生成，覆盖约 1 s。它不依赖
全局坐标系，部署时需要同时运行同一个 planner。旧 6 维 velocity-ramp goal 可通过
`--goal_mode velocity` 复现。

世界模型不直接吃 83/700，而是维护一个**紧凑物理状态**，再把它确定性地映射回部署观测：

```
state (58)   = base_lin_vel(3) + base_ang_vel(3) + projected_gravity(3)
               + joint_pos_rel(24) + joint_vel_rel(24) + body_height(1)
context (67) = base_velocity(3) + body_pose(3) + ee_goal(7) + privileged(54)
```

这样想象 rollout 不需要调用 Isaac Lab 的 observation manager，同时策略输入与真机部署完全一致。
`joint_pos_rel` 为相对默认姿态的关节角；`body_height` 为轮心到机身的等效高度。

## 3. 代码结构

```
source/rl_training/rl_training/supermimic/
  state.py        # StateLayout / ContextLayout / 观测重建 / 状态清洗
  models.py       # WorldModel（残差动力学）、HistoryActor（官方式多帧直接输入）、Critic
  rewards.py      # 可微速度奖励 + soft termination
  buffer.py       # GPU 环形回放，按窗口/起点采样并重建 10 帧历史
  env_adapter.py  # 唯一接触 Isaac Lab 的模块
  trainer.py      # collect -> fit world model -> imagined BPTT -> fit critic

source/rl_training/rl_training/tasks/manager_based/locomotion/supermimic/
  __init__.py                    # Gym 任务注册
  config/as2w_piperx_env_cfg.py  # flat / play / stairs 三个变体

scripts/reinforcement_learning/supermimic/train.py   # 训练入口
scripts/reinforcement_learning/supermimic/eval_command.py  # 固定速度命令评测
tests/supermimic/test_core.py                        # 纯 CPU 单测
```

## 4. 任务 ID

| 任务 ID | 用途 |
|---|---|
| `Supermimic-AS2W-PiperX-v0` | 平地全向速度 `[vx, vy, wz] ∈ ±1.0` |
| `Supermimic-AS2W-PiperX-play-v0` | 可视化 / 回放 |
| `Supermimic-AS2W-PiperX-Stairs-v0` | 复用现有楼梯多地形任务（30% 平地 + 35% 上楼 + 35% 下楼） |
| `Supermimic-AS2W-PiperX-H85D435-v0` | H85/D435 平台，复用已训练 attitude PPO teacher |

三个任务都继承自现有 `AS2WPiperXFlatEnvCfg` / `AS2WPiperXStairEnvCfg`，因此观测组、
动作项、命令项和奖励项与 PPO 路径逐位一致。

## 5. 训练命令

平地全向速度：

```powershell
C:\Users\autolab\miniconda3\envs\env_isaac_lab\python.exe `
  scripts/reinforcement_learning/supermimic/train.py `
  --task Supermimic-AS2W-PiperX-v0 `
  --num_envs 4096 `
  --iterations 20000 `
  --headless
```

楼梯多地形：

```powershell
C:\Users\autolab\miniconda3\envs\env_isaac_lab\python.exe `
  scripts/reinforcement_learning/supermimic/train.py `
  --task Supermimic-AS2W-PiperX-Stairs-v0 `
  --num_envs 4096 `
  --iterations 20000 `
  --headless
```

小规模冒烟（8 env、2 iteration，验证 reset/step/保存）：

```powershell
python scripts/reinforcement_learning/supermimic/train.py `
  --task Supermimic-AS2W-PiperX-v0 --num_envs 8 --iterations 2 `
  --warmup_steps 4 --wm_batches 1 --wm_batch 8 `
  --pi_batch 8 --horizon 4 --wm_window 4 --log_every 1 --headless
```

常用参数：

| 参数 | 默认 | 含义 |
|---|---:|---|
| `--utd` | 0.5 | 每次参数更新对应的环境步数（update-to-data） |
| `--horizon` | 32 | 世界模型想象步数，与官方默认一致 |
| `--goal_mode` | `waypoint` | `waypoint` 积分未来局部轨迹；`velocity` 为旧 6 维速度 ramp |
| `--goal_length` / `--goal_stride` | 10 / 5 | 未来 10 帧，每 5 个控制步一帧，约 1 s |
| `--wm_window` | 8 | 世界模型训练的多步窗口 |
| `--wm_only_iters` | 0 | 仅用于诊断的可选世界模型单独热身；官方 SuperMimic 在同一轮交替更新 WM 与 policy |
| `--wm_batches` | 10 | 每次 WM 更新的 batch 组数，与官方默认一致 |
| `--pi_batch` | 4096 | 每次 actor/critic 更新的起点数，与官方默认一致 |
| `--actor_lr_scale` | 1.0 | actor 学习率相对 WM/critic 的倍率 |
| `--bc_steps` / `--bc_lr` | 0 / 3e-4 | 可选 teacher 行为克隆步数与学习率 |
| `--actor_init` | None | 从 BC actor checkpoint 热启动 SuperMimic |
| `--policy_update_schedule` | `0:1` | 默认每个 WM update 同时更新 actor/critic；保留该参数用于消融 |
| `--policy_update_interval` | 1 | 固定 interval，覆盖 schedule，便于消融 |
| `--gamma` / `--lam` | 0.99 / 0.95 | critic GAE 折扣与 λ |
| `--action_noise` | 0.1 | 仅加到送仿真执行的动作，用于 WM 控制数据覆盖；policy 历史保存干净动作 |
| `--policy_return_scale` | 1.0 | actor 回报缩放，只改变梯度尺度，不改变最优策略 |

## 6. 训练循环

每次迭代：

1. `collect()`：用当前 actor 与环境交互，把 `(s, s', a, a_prev, context, r, done, ep_step)` 写入环形 buffer；
2. `update_world_model()`：在 buffer 中采连续窗口，做 `s_{t+1} = s_t + f(s_t, a_t, c_t, a_{t-1})` 多步残差预测；
3. `update_policy()`：从 buffer 采起点并重建 10 帧历史，在世界模型里想象 `horizon` 步，
   用可微奖励反传 actor。默认与第 2 步在同一个 iteration 内连续执行，不设独立的
   WM-only 训练阶段；
4. `_fit_critic()`：在同一条想象轨迹上用 **GAE** 拟合价值函数，供下一轮 bootstrap。

SuperMimic 任务的机械臂由 `HoldJointPositionAction` 每步写回默认关节目标，保持 PD 力矩；
`ee_pose` 命令不再驱动 IK。部署 policy 观测维度仍保持 83/700。实验表明额外屏蔽
arm/gripper 的 world-model loss 没有收益，因此保留它们在状态模型中。

Actor 使用官方式多帧 proprio 输入：当前 83 维观测与 `10 x 70` 历史直接 flatten
后送入 MLP，不使用 TCN/重建解码器。`train_log.csv` 同时记录速度跟踪、角速度跟踪、
upright、高度、stand-still、动作平滑和 joint acceleration 的 imagined reward 分项。
world model 在进入 action normalizer 前先执行 `a_exec = raw_action * action_scale + action_offset`，
与官方 `Dynamics.proc` 一致；state、处理后的 action、context 和残差 target 都做 running normalization。

> 官方实现没有独立的 WM-only 阶段：replay buffer 满足 `wm.horizon` 后，world model
> 和 policy 在同一个 update 中依次训练。官方外层循环每次推进一个向量化环境步，
> 再由 `replay_ratio` 决定更新次数；本实现的 iteration 则是一次参数更新轮次
> （默认先采集 `1/utd = 2` 个环境步），因此两边的 iteration 数字不能直接等价比较。

世界模型细节：

* 输入做 running normalization，输出预测 `delta`，残差加到当前状态；
* 用 Bryson 尺度平衡各状态分量；
* 训练窗口按 `done` 掩码：episode 结束那一步的 `next_state` 是 reset 后的状态，不能学习；
* 每步做 `sanitize_state()`，防止数值发散。

## 7. 可微奖励

`rewards.py` 复刻了现有任务中**能从紧凑状态观测到**的主要项：

| 项 | 权重 | 与 `RewardsCfg` 对齐 |
|---|---:|---|
| `track_lin_vel_xy_exp` | 2.0 | 完全一致（双高斯核） |
| `track_ang_vel_z_exp` | 1.0 | 完全一致 |
| `upward` | 0.08 | 完全一致 |
| `body_height_tracking` | 0.001 | 完全一致 |
| `stand_still_vel` | -0.2 | 一致 |
| `stand_still_wheel_vel` | -5e-5 | 一致 |
| `joint_pos` | -0.1 | 近似（真实任务按 hip/thigh/calf 分组） |
| `action_rate_l2` | -0.01 | 一致 |
| `joint_acc_l2` | -2e-7 | 一致 |

接触力、力矩、地形射线等**不可从紧凑状态观测**的项仍交给仿真器，不在世界模型里硬学。
每项都乘 `step_dt`，与 Isaac Lab `RewardManager.compute(dt)` 的约定一致。

`termination_prob()` 用 soft termination 近似摔倒：`projected_gravity` 倾角过大或
`body_height` 过低时，继续概率平滑下降。

## 8. 产物

默认输出到 `logs/supermimic/as2w_piperx/<timestamp>/`：

| 文件 | 内容 |
|---|---|
| `last.pt` | actor / world model / critic / optimizer / config / layout 的完整 checkpoint |
| `actor_jit.pt` | TorchScript actor，输入 `(policy_obs[83], history[700])`，输出 `action[16]` |
| `actor_layout.json` | 部署侧维度声明 |
| `train_log.csv` | 每次日志的 wm/pi/value/reward/survival/fps |
| `reward_components.csv` | imagined reward 的逐项分解 |

恢复训练：`--resume logs/supermimic/as2w_piperx/<timestamp>/last.pt`。

## 9. 已知限制

* **世界模型不含接触/地形**：楼梯任务的速度跟踪仍主要靠想象奖励与 privileged 上下文，
  没有显式建模轮地接触；复杂地形的收益需要长训练验证。
* **楼梯任务命令是“慢速前进”**：复用现有楼梯任务，`vx ∈ (0, 0.9)`、`vy = wz = 0`，
  不是完整全向速度；平地任务才是 `[vx, vy, wz] ∈ ±1.0`。
* **奖励是近似**：`joint_pos` 惩罚用单一权重近似原任务的分组权重；接触类奖励不在世界模型内。
* **历史窗口按 buffer 重建**：与 Isaac Lab `CircularBuffer` 的“首帧重复”语义对齐，
  但跨 episode 的极少数边界帧仍是近似。
* **尚未做真机验证**，也尚未与现有 PPO 做定量对照（成功率、跟踪误差、能耗）。

## 10. 验证

> **2026-12-03 数值稳定性修复**：`termination_prob()` 的倾角不再用
> `acos(-gravity_z)`。机器人竖直时 `-gravity_z == 1`，该点的 `acos` 导数为无穷，
> 会经 imagined survival 污染 actor BPTT，并让参数在第一次策略更新后变成 NaN。
> 现改为 `atan2(||gravity_xy||, -gravity_z)`，物理含义仍是总倾角，但在 upright
> 点梯度有限。官方 SuperMimic 对 `acos` 输入显式留出 `1e-7` margin；
> `RadiantForever/supermimic_wheelbipe` 则直接对旋转矩阵 `R[...,2,2]` 做 sigmoid，
> 同样避开了反三角函数奇异点。

纯 CPU 单测（不需要 Isaac Sim）：

```powershell
C:\Users\autolab\miniconda3\envs\env_isaac_lab\python.exe -m pytest tests/supermimic -q
```

覆盖：layout 维度、83 维观测重建与轮关节置零、700 维历史、世界模型前向/反传、
actor 前向/JIT trace、buffer 窗口与起点采样、done 掩码、奖励与 soft termination 的有限性、
upright 姿态下 soft termination 的反向梯度有限性、`sanitize_state` 的 NaN 清洗。

已实测：

* `pytest tests/supermimic -q`：27 passed，其中包含 actor 经 world model 多步
  imagined rollout 获得有限非零 BPTT 梯度、以及冻结 critic 输入仍能反传到 actor 的回归测试；
* `Supermimic-AS2W-PiperX-v0`：8 env、2 iteration，使用默认 `wm_only_iters=0`；
  第一轮即同时得到有限的 WM loss、policy loss、value loss 和 imagined survival，
  证明 WM 与 policy 从同一轮开始交替更新；
* `Supermimic-AS2W-PiperX-v0`：8 env、2 iteration，`state=58 obs=83 history=70x10 action=16 context=67`，
  world model 与 policy 更新均正常，产物齐全；
* `Supermimic-AS2W-PiperX-Stairs-v0`：4 env、1 iteration，地形创建、采集、世界模型与策略更新均正常。
* 低 actor 频率和 WM-only 阶段只作为诊断，不进入默认配方；它们会让动作分布接近冻结，
  不能证明 world model 具备策略演化下的控制能力。
* 官方式多帧 direct-history actor + 每轮同时更新 WM/policy：4096 env、200 iteration，
  reward 从约 0.032 小幅升到 0.034，其中 `track_ang_vel_z_exp` 从约 0.0091 升到
  0.0116，而 `track_lin_vel_xy_exp` 基本不升（0.0169 → 0.0166）；约 130 iteration
  后 WM loss 仍出现突增。这说明 history encoder 不是唯一根因，控制梯度/奖励问题仍需继续定位。
* 进一步把 action scale/offset 加入 WM 输入后，4096 env、200 iteration 的 WM loss
  保持在约 `1.0–1.5`，显式修复了此前约 130 轮后的突增。reward 仍主要靠
  `track_ang_vel_z_exp` 上升，`track_lin_vel_xy_exp` 基本不变；actor 对 `vx` 命令的
  wheel action 响应仍很弱。
* 恢复 clean/executed 分离后的 action noise=0.1：200 轮内 WM loss 约 `2.2–7.4`，
  imagined survival 从约 0.33 升到 0.38，但 `track_lin_vel_xy_exp` 仍在 0.0166 附近，
  没有形成前进策略。该结果支持“动作探索不足不是唯一原因”。

## 11. 奖励梯度与固定命令控制诊断

### 11.1 critic bootstrap

此前 bootstrap 被包在 `torch.no_grad()` 中，critic 对 actor 的更新贡献恒为零。
官方 actor-critic 实现会冻结 critic 参数，但保留输入梯度通过 critic 和 world model
回传到 actor。现已改为相同语义，并增加回归测试。实际诊断中，加入该梯度前后 actor
参数梯度范数约为 `0.098` 和 `0.096`，因此它不是“actor 奖励不敏感”的主要来源。

`train_log.csv` 新增：

* `sim_reward`：采样阶段真实 Isaac Lab 奖励；
* `pi_gradnorm`：裁剪前 actor 总梯度范数；
* `action_gn0/25/50/75/100`：imagined horizon 各阶段动作梯度范数。

### 11.2 固定命令评测

```bash
/home/zyp/isaaclab230-dev/run.sh exec \
  scripts/reinforcement_learning/supermimic/eval_command.py \
  --task Supermimic-AS2W-PiperX-v0 --headless \
  --checkpoint logs/supermimic/<run>/last.pt \
  --commands=-0.5,0,0.5,1.0 --steps 300 --warmup_steps 20
```

脚本直接比较真实 `root_lin_vel_b`、`root_ang_vel_b`、真实奖励、终止率和轮动作。
policy 动作布局为前 12 维腿、后 4 维轮；轮状态关节在 articulation 中为
`[14, 15, 16, 17]`，不能拿状态关节下标去索引 16 维 policy 动作。

### 11.3 实验结论

| 实验 | WM 稳定性 | imagined `track_lin` | 真实固定命令 |
|---|---|---|---|
| critic 可微 + 普通动作噪声，续训至 520 | 370 轮后升至约 `60–77` | 基本平 | 四组 `vx` 均接近 0 |
| 仅轮动作噪声 `0.5`，续训至 500 | 约 `4.7–8.2`，无大爆炸 | 约 `0.0163–0.0167` | 四组 `vx` 仍接近 0 |
| held-legs + 轮动作噪声，从旧 ckpt 续训 | 300 轮后仍明显漂移 | 基本平 | 仍无命令响应 |
| held-legs + 轮动作噪声，从零训练至 400 | 300 轮前约 `1.8–2.3`，之后升至约 `50–64` | 约 `0.0165–0.0170` | `vx=-0.5/0/0.5/1.0` 实测约 `-0.131/-0.092/-0.095/-0.048 m/s` |

绕过 actor 直接测试轮动作时，四轮同时给 `+1`，120 步后真实平均
`vx≈0.298 m/s`。因此仿真和动作 scale 不是主要问题；当前失败集中在
world model 的控制雅可比、survival 后段衰减，以及 actor 学出的轮动作相互抵消。
继续单纯增加 iteration 之前，下一步应引入可信的 BC/pose teacher 或物理轮速先验，
让 actor 初始具备正确的命令到轮动作方向。

## 12. waypoint goal + teacher BC 的最终验证

后续实测验证了该方向。最终 recipe：

```text
waypoint goal: 10 frames, stride 5, 9-D/frame
teacher BC: 1024 vectorized steps = 4.19M samples, about 100 s
supervised action MAE: 0.37 (64 steps) -> 0.03 (1024 steps)
SuperMimic: WM + actor every iteration
actor LR scale: 0.1 until 2000 iter, 0.05 for later continuation
```

关键现象：

* `teacher_mix=1.0` 且无 BC 时，teacher 关闭后真实奖励立即从约 0.05 塌缩到负数；
  原因是 replay 中没有 actor 自身动作分布，并非 waypoint goal 失效。
* 64 步 BC 欠拟合，混采后 actor 奖励仍接近 0；扩到 1024 步后，四组命令评测 0 摔倒，
  但零命令漂移约 `0.49 m/s`。
* 以 BC actor 热启动并保持每轮 WM/actor 更新，2000 iter 后零命令漂移降到约
  `0.009 m/s`，没有 teacher 关闭断崖。

机器：RTX 3080 Laptop 16 GB，4096 env，horizon 16，UTD 2.0，WM batch 4096，
policy batch 2048。吞吐约 `2.2–2.5 it/s`。

2000 iter checkpoint 的 500-step 固定命令评测：

| vx 命令 | vx 实测 | 绝对误差 | 摔倒率 |
|---:|---:|---:|---:|
| -1.0 | -0.823 | 0.178 | 0 |
| -0.5 | -0.560 | 0.088 | 0 |
| 0.0 | 0.009 | 0.050 | 0 |
| 0.5 | 0.413 | 0.095 | 0 |
| 1.0 | 1.063 | 0.114 | 0 |

纯偏航评测：

| wz 命令 | wz 实测 | 绝对误差 | 摔倒率 |
|---:|---:|---:|---:|
| -1.0 | -0.686 | 0.350 | 0 |
| -0.5 | -0.441 | 0.139 | 0 |
| 0.5 | 0.406 | 0.147 | 0 |
| 1.0 | 0.698 | 0.306 | 0 |

2500 iter 的前向误差进一步降到 `0.083–0.099`，但偏航略退化。因此：

* 最均衡 checkpoint：
  `logs/supermimic/2026-12-04_waypoint10_bc1024_actorlr01_resume2000/last.pt`
* 前向更优 checkpoint：
  `logs/supermimic/2026-12-04_waypoint10_bc1024_resume5000/last.pt`（保存时 iteration 2499）

本机估算：1000 iter 约 7 分钟，5000 iter 约 36 分钟，20k iter 约 2.4 小时，
不含环境启动、checkpoint 保存和固定命令评测。当前 2000–2500 iter 已证明训练链路
和 waypoint 控制方向正确，但仍不是最终精度。
