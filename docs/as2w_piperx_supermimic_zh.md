# AS2W-PiperX 的 SuperMimic 风格低层训练复现

> 目标：在现有 AS2W-W + PiperX（四轮足 + 机械臂）代码上，复刻 SuperMimic
> “**仿真采数据 → 可微世界模型 → imagined rollout 反传策略**”的训练范式，
> 同时保留 `[vx, vy, wz]` 速度指令接口与多地形能力。
>
> 设计原则：**不替换现有 PPO，不改部署接口，不做侵入式修改**。新训练栈是独立入口，
> 复用 AS2W 现有的 Isaac Lab 环境、观测、动作与奖励语义。

## 1. 为什么单独做一套训练器

仓库里已经有 `History-Adaptation-AS2W-PiperX-v0` + `OnPolicyRunnerHis` 的 PPO 路径。
SuperMimic 与 PPO 的差异在于“策略梯度从哪来”：

* PPO：真实环境 rollout，优势估计 + clipped surrogate；
* SuperMimic：学习一个可微世界模型，在模型里做短 horizon BPTT，用可微奖励反传策略。

两者对环境接口的要求一致，但训练循环完全不同。因此这里新增 `supermimic/` 子包，
只把环境当作“数据源”，不触碰原 PPO 的 runner、checkpoint 和部署导出。

## 2. 接口保持不变（部署态）

AS2W-PiperX 的部署接口逐位保持不变：

| 项 | 维度 | 说明 |
|---|---:|---|
| `policy_obs` | 83 | `ang_vel*0.25 + gravity + cmd + joint_pos + joint_vel*0.05 + last_action + ee_goal + body_pose` |
| `history` | 10 x 70 = 700 | 单帧 `ang_vel + gravity + joint_pos + joint_vel + last_action` |
| `action` | 16 | 12 腿位置 + 4 轮速度；机械臂由 `ee_pose` 命令经 IK 驱动，不占动作维度 |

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
  models.py       # WorldModel（残差动力学）、HistoryActor（TCN 历史编码）、Critic
  rewards.py      # 可微速度奖励 + soft termination
  buffer.py       # GPU 环形回放，按窗口/起点采样并重建 10 帧历史
  env_adapter.py  # 唯一接触 Isaac Lab 的模块
  trainer.py      # collect -> fit world model -> imagined BPTT -> fit critic

source/rl_training/rl_training/tasks/manager_based/locomotion/supermimic/
  __init__.py                    # Gym 任务注册
  config/as2w_piperx_env_cfg.py  # flat / play / stairs 三个变体

scripts/reinforcement_learning/supermimic/train.py   # 训练入口
tests/supermimic/test_core.py                        # 纯 CPU 单测
```

## 4. 任务 ID

| 任务 ID | 用途 |
|---|---|
| `Supermimic-AS2W-PiperX-v0` | 平地全向速度 `[vx, vy, wz] ∈ ±1.0` |
| `Supermimic-AS2W-PiperX-play-v0` | 可视化 / 回放 |
| `Supermimic-AS2W-PiperX-Stairs-v0` | 复用现有楼梯多地形任务（30% 平地 + 35% 上楼 + 35% 下楼） |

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
  --warmup_steps 4 --wm_only_iters 1 --wm_batches 1 --wm_batch 8 `
  --pi_batch 8 --horizon 4 --wm_window 4 --log_every 1 --headless
```

常用参数：

| 参数 | 默认 | 含义 |
|---|---:|---|
| `--utd` | 0.5 | 每次参数更新对应的环境步数（update-to-data） |
| `--horizon` | 16 | 世界模型想象步数 |
| `--wm_window` | 8 | 世界模型训练的多步窗口 |
| `--wm_only_iters` | 500 | 先只训练世界模型的迭代数 |
| `--gamma` / `--lam` | 0.99 / 0.95 | critic GAE 折扣与 λ |
| `--action_noise` | 0.1 | 采集时叠加的动作噪声 |

## 6. 训练循环

每次迭代：

1. `collect()`：用当前 actor 与环境交互，把 `(s, s', a, a_prev, context, r, done, ep_step)` 写入环形 buffer；
2. `update_world_model()`：在 buffer 中采连续窗口，做 `s_{t+1} = s_t + f(s_t, a_t, c_t, a_{t-1})` 多步残差预测；
3. `update_policy()`：从 buffer 采起点并重建 10 帧历史，在世界模型里想象 `horizon` 步，
   用可微奖励反传 actor；
4. `_fit_critic()`：在同一条想象轨迹上用 **GAE** 拟合价值函数，供下一轮 bootstrap。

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

纯 CPU 单测（不需要 Isaac Sim）：

```powershell
C:\Users\autolab\miniconda3\envs\env_isaac_lab\python.exe -m pytest tests/supermimic -q
```

覆盖：layout 维度、83 维观测重建与轮关节置零、700 维历史、世界模型前向/反传、
actor 前向/JIT trace、buffer 窗口与起点采样、done 掩码、奖励与 soft termination 的有限性、
`sanitize_state` 的 NaN 清洗。

已实测：

* `Supermimic-AS2W-PiperX-v0`：8 env、2 iteration，`state=58 obs=83 history=70x10 action=16 context=67`，
  world model 与 policy 更新均正常，产物齐全；
* `Supermimic-AS2W-PiperX-Stairs-v0`：4 env、1 iteration，地形创建、采集、世界模型与策略更新均正常。
