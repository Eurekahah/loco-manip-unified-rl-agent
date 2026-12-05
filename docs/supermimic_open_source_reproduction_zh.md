# SuperMimic 官方与开源复现记录

> 目的：用可运行的开源实现校准 AS2W-PiperX 的 SuperMimic 训练配方，而不是继续只靠
> 本地 imag reward 调参。

## 1. 参考仓库

参考代码位于宿主机：

```text
/home/zyp/supermimic-references/
  supermimic-official/          # HybridRobotics/supermimic
  supermimic_wheelbipe/         # RadiantForever/supermimic_wheelbipe
  supermimic-quadruped/         # Houserz/supermimic-quadruped
  wheeled-legged_RL/            # wheelbipe USD 资产和 PPO teacher
  mjlab/                        # 四足复现锁定的 mjlab commit
```

MuJoCo Warp / Isaac Lab 参考环境运行在专用 Docker 容器 `supermimic-ref-dev`：

```bash
# 查看 CUDA 和 uv
bash /home/zyp/isaaclab230-dev/run_mjlab.sh status

# 进入参考容器
bash /home/zyp/isaaclab230-dev/run_mjlab.sh shell
```

该容器与 `isaaclab230-dev` 完全分离，只挂载 `supermimic-references` 和独立缓存。

## 2. 官方 SuperMimic

官方仓库是 G1 人形全身动作跟踪，基于 `mjlab` / MuJoCo Warp。它需要同级的
`mjlab_research`、G1 模型和 LAFAN1 动作 registry。

官方训练路径的关键特征：

* replay buffer 至少覆盖一个 WM window 后，同一 update 同时训练 WM 和 policy；
* 没有默认 WM-only 阶段；
* actor 接收 history 和 task goal，不直接接收“让真实机器人从零探索速度控制”的稀疏任务；
* actor loss 是 imagined differentiable return，critic 只对 horizon 末端 bootstrap；
* `Dynamics.proc(action) = action * action_scale + action_offset`。

官方默认任务是参考动作跟踪，不是四轮足的直接轮地速度控制。论文可以扩展 velocity
goal，但公开 G1 配置的默认 `slot_mix` 仍是 motion-only。

## 3. 轮腿开源复现

`RadiantForever/supermimic_wheelbipe` 是最接近 AS2W 的参考：

| 项目 | wheelbipe | AS2W 当前实现 |
|---|---|---|
| 机器人 | 2 腿 + 2 轮 | 4 腿 + 4 轮 + 机械臂 |
| actor 动作 | 4 腿 + 2 轮 = 6 | 12 腿 + 4 轮 = 16 |
| actor 输入 | `10 x 46` proprio history + 40-D future goal | 当前 83 + `10 x 70` history |
| 速度表示 | 未来若干帧速度/高度序列 | 单帧 `[vx, vy, wz]` |
| reward | 约 19 项，含 exp + square tracking | 9 项近似 reward |
| WM 输入 | invariant state + current action + sim context | state + action + prev action + context |
| 场景 | 平地、2 轮 2 腿 | 平地、4 轮 4 腿 |

该复现公开的实际训练配置：

```text
4096 env
24000 iterations
warmup_steps=1500
wm_only_iters=800
horizon=16
utd=2.0
wm_batches=5
wm_batch=8192
pi_batch=4096
```

作者文档明确说明：

* 轮腿接触较硬，world model 从零起步容易发散；
* 实际配方在前 800 轮混入 PPO teacher 轨迹，teacher mix 为 0.3；
* 没有做“完全不用 teacher”的对照，因此不能声称该配方能从零独立达到相同效果；
* 从零训练前约 1000 轮的想象数据会是“随机乱蹬”。

这与 AS2W 本地只训练 200-500 iteration、没有 teacher/reference data 的实验完全不在
同一训练量级。

### 3.1 实际复现结果

使用上游 USD 和 `flat_and_rotation/2026-07-19_21-16-33` PPO teacher：

* `selftest_cpu.py` 全部通过；
* 零动作静置：根高度约 `0.179 m`，倾角 `cos≈0.998`；
* FK 最大误差 `1.87e-7 m`；
* teacher 16 条命令全部存活；
* 20 iteration 的 SuperMimic 端到端 smoke 正常完成，WM loss 从约 `2.40` 降到 `1.15`；

作者发布的 24000 轮推理 checkpoint 在同一容器中评测：

```json
{
  "norm_return": 0.9838720560073853,
  "n_failed": 0,
  "mean_abs_e_lin": 0.06906139105558395,
  "mean_abs_e_ang": 0.04948599636554718,
  "mean_abs_e_h": 0.0021793306805193424
}
```

与 README 的 `0.983`、0 失败一致。这证明该开源实现、其资产和训练结果本身可复现。

## 4. 四足开源复现

`Houserz/supermimic-quadruped` 基于 `mjlab`，提供 Rover X1 模型、运动数据管线和
完整的 SuperMimic 训练代码。

其纯摇杆控制不是直接把 stick 输入送给 actor，而是：

```text
stick [vx, vy, wz]
  -> walking planner
  -> future reference motion
  -> SuperMimic tracking policy
  -> 12-DoF quadruped joint action
```

因此 SuperMimic 学的是“跟踪一个可行参考动作”，而不是从随机探索中直接发现轮地接触
控制。公开完整训练配置为 20480 env、50000 iteration、约 72 GiB GPU；
README 同时给出 1024 env / 1024 batch 的小配置。

### 4.1 实际复现结果

在专用 Docker 容器内安装 GPU 环境：

```text
torch 2.14.1+cu130
warp 1.18.0
MuJoCo 3.16.0
mjlab 1.6.0
```

验证结果：

* `pytest -q`：`50 passed, 32 skipped`；
* 下载 release 中的 99 条 Rover clips（约 44 MB）；
* 1024 env、1024 WM batch、1024 policy batch 完成 100 iteration smoke；
* 首次 `torch.compile` 约 3 分钟，之后约 `2-3 it/s`，显存约 `3.9 GiB`；
* WM 8-step normalized error 从约 `4.17` 降到 `0.137`；
* 生成 `ckpt_latest.pt` 和 `ckpt_0000100.pt`。

100 iteration 不足以学出动作，但完整环境、数据、WM/actor/critic 更新和 checkpoint
链路均已验证。

## 5. 对 AS2W 的直接结论

当前 AS2W 实现的问题不是“BPTT 不可能学会速度控制”，而是我们使用了该范式中最难的
任务设定：

1. 没有未来 reference/goal，只给 actor 单帧速度命令；
2. 没有可靠的 PPO teacher 或 BC 热启动；
3. reward 只有 9 项近似，缺少 square tracking、机身姿态、torque/power、接触等约束；
4. 同时控制 12 个腿动作和 4 个轮动作，远难于 wheelbipe 的 4+2；
5. 训练只有几百轮，而成功复现使用数千到数万轮；
6. WM 输入多了 `prev_action`，与两个开源实现的主要 dynamics 输入不同；
7. actor 输入把当前观测和 10 帧历史拼接，而 wheelbipe 主要使用 history + future goal。

### 建议的下一轮 AS2W 改造

优先级从高到低：

1. **先获得可信 PPO teacher**：可以从现有 AS2W PPO checkpoint 采数据，或者先训练一个
   平地 PPO 基线；
2. **把速度命令展开为未来 goal**：给 actor 未来 10 帧的局部轨迹，而不是只给当前 3 维
   命令；
3. **启用 teacher mixed replay**：前若干轮用 teacher trajectory 填充 WM buffer，但保持
   actor 每轮仍可更新；
4. **补齐可微 reward 的平方误差项和姿态约束**，使其不只是 exp tracking；
5. **减少初始控制维度**：先固定机械臂，再尝试固定腿，只训练 4 轮；
6. 使用 4096 env、UTD 约 2、horizon 16、至少数千 iteration，再判断收敛。

不建议继续把“WM-only 时长”或“actor 更新频率”当作主要调参变量。它们能降低 WM loss，
但也会降低动作分布变化，无法单独证明 actor 能从模型中得到真实控制梯度。

## 6. 未来 goal 与 waypoint planner

三个公开实现的 goal 来源不同，但共同点都是给 actor 一段未来参考，而不是只给当前 command：

| 实现 | goal 来源 | actor 看到的未来信息 |
|---|---|---|
| 官方 motion task | 参考动作 clip 的窗口 | 10 帧、stride 5，约 0.9 s 的关节和 root 参考 |
| wheelbipe | 速度 command clip | 10 帧 `[vx, vy, wz, height]`，遇到 command 切换时能看到未来切换 |
| 四足复现 | walking planner | 25 帧上下文 + 摇杆条件，预测未来 50 帧参考，再送 tracker |

AS2W 当前加入的是轻量 waypoint planner，不额外训练 planner 网络：

```text
当前本体状态 + [vx, vy, wz, height, pitch, roll] command
  -> smoothstep 速度/姿态过渡
  -> 在当前 heading frame 积分 x/y/yaw
  -> 10 帧 stride-5 的未来 waypoint
```

每个 goal frame 为：

```text
[vx, vy, wz, x, y, yaw, height, pitch, roll]
```

默认覆盖约 1 s。直线命令产生直线参考，偏航命令会产生带曲率的局部轨迹。它比“未来 10 帧
重复同一个速度”多了位置、朝向和姿态连续性，也保留全局坐标无关性。可通过
`--goal_mode waypoint|velocity` 做 A/B；旧 checkpoint 仍按保存的 `goal_mode`/`goal_dim`
加载。

AS2W 本轮实测进一步确认：单加未来 goal 能稳定 WM，但不能解决 `teacher_mix=1.0` 后
actor 没有真实接管分布的问题；teacher 关闭时真实奖励仍会塌缩。加入 1024 步、
4.19M 样本的 teacher BC 热启动，并在 SuperMimic 阶段保持 WM/actor 同轮更新后，
2000 iter 的前向命令绝对误差为 `0.050–0.178 m/s`，偏航 `0.5 rad/s` 误差约
`0.14–0.15 rad/s`，所有固定命令评测均为 0 摔倒。详情见
[`as2w_piperx_supermimic_zh.md`](as2w_piperx_supermimic_zh.md)。
