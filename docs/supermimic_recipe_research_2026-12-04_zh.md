# SuperMimic recipe 调研与 AS2W 实验计划（2026-12-04）

## 1. 结论

原最优 checkpoint 的主要瓶颈不是训练轮数，而是 world model 与真实仿真之间的
optimism gap：

- 最优 checkpoint 的真实 sim reward 约 `0.024`，imagined reward 约 `0.057`；
- 固定 `vx=0.5 m/s` 的 12 s 实测均值约 `0.450 m/s`，但零命令仍有约 `0.15 rad/s`
  的偏航漂移；
- 直接把 actor LR scale 从 `0.1` 提到 `0.5` 后，imagined reward 微升，但真实
  sim reward 从约 `0.024` 降到 `0.015`，动作幅度继续增大。这说明模型误差被
  policy 放大，而不是 policy 更新不足。

实验验证后的正解是：先修 world model 的状态积分方式和容量，再用高质量 actor
热启动、policy EMA、behavior anchor 和偏向单轴命令的采样做短程 WM-RL。
最终 E5 recipe 在 seed `42/43/44` 的固定 `vx/wz` 评测上，把三 seed 平均
vx 误差从旧最优的 `0.099` 降到 `0.062`，wz 误差从 `0.230` 降到 `0.151`，
分别降低约 `38% / 34%`；九个固定命令在所有 seed 上均零摔倒。

## 2. 官方 recipe

官方仓库：<https://github.com/HybridRobotics/supermimic>

论文：<https://arxiv.org/abs/2610.28480>

官方最新代码的默认 hyperparameter：

| 项目 | 官方值 |
|---|---|
| World-model window | 8 |
| World-model update | 10 batches × 2048 windows |
| Dynamics MLP | 2048 × 2048 × 2048 |
| Policy imagination horizon | 32 |
| Policy batch | 4096 |
| Actor / critic LR | `2e-4` |
| Adam betas | `(0.9, 0.95)` |
| Gradient clip | global 1.0，actor 再逐元素 0.1 |
| Replay ratio / UTD | 16 / 0.4 |
| 环境数 | 4096 |
| Replay buffer | 每个环境 1000 steps |
| Goal | 未来 10 帧 motion reference |
| Observation | 当前 proprio + 最近 10 帧 |
| Reset | return-based reset sampling：50% uniform、40% 低 return softmax、10% 历史 focus |
| 训练长度 | 320k iterations |

官方后续 commit 的重要改动：

- `89fc294`：只预测 joint acceleration，其余状态用物理积分；
- `aec4a5e`：所有 MLP 使用 pre-norm LayerNorm + GELU；
- `133c0f0`：critic value 按最大可达 return 截断；
- `8edc582`：加入 return-based reset sampling；
- `0e5ff6b`：policy、critic、world model 的 hidden matrix 改用 Muon；
- `d88804a`：dynamics 和 imagined actor 用 BF16；
- `7e94b07`：移除 collection action noise，因为噪声会进入 actor 自己观测的
  previous action；在干净评测下反而增加失败 clip；
- `5fb9229`：body velocity reward 改为 anchor heading frame。

## 3. 社区复现的关键结论

### 3.1 supermimic_vibed

<https://github.com/zita-ch/supermimic_vibed>

其 acceleration-only world model、analytic integration、LayerNorm + GELU 和
strided 约 0.9 s goal window 在 40 个 LAFAN1 clips 上把达到 0/40 failure 的
时间从 1.31 h 降到 0.95 h。该结论只有单次运行，但改动方向与官方后续 commit
一致。

### 3.2 SuperMimic-Reproduced

<https://github.com/CuboiLeo/SuperMimic-Reproduced>

其实验日志显示：

- 论文的纯 proprio 观测在长 LAFAN1 clips 上会持续漂移；
- 添加 anchor-relative root pose 后，LAFAN1 benchmark 从约 `0.56` 提升到
  `0.904`；
- BONES-SEED 中位长度只有约 5.8 s，因此论文的主 benchmark 对长时漂移不敏感。

对 AS2W 的启示：当前任务是局部 body-frame velocity command，不需要 global
motion tracking，但 fixed-command rollout 若持续 10–20 s，必须重视 yaw 和高度
的长期积分误差。

### 3.3 BlinkMimic

<https://github.com/fuyichen0725/blinkmimic>

其相对 SuperMimic baseline 的有效改动包括：

- semi-implicit world model：网络预测 velocity increments，新增位置用 trapezoidal
  integration；
- 对 world-model batch 做左右镜像增强；
- policy EMA；
- 从失败点前 10 s 增加 reset；
- policy batch 减半、policy LR 短期提高，达到训练目标后再衰减；
- Muon 和 CUDA graph。

其中最适合 AS2W 的第一批改动是 semi-implicit WM、policy EMA 和失败状态优先
采样。镜像增强对左右对称的腿式机器人也更适合，但轮式关节和手臂镜像需要单独
定义，暂不优先。

### 3.4 UniSuperMimic / Speedrun

<https://github.com/Motphys/Uni-SuperMimic>

<https://github.com/MetaCircleAI/supermimic-speedrun>

其 recipe 强调：

- policy EMA `0.98–0.995`；
- WM-only warm-up；
- BF16、`torch.compile`、CUDA graph；
- 提高 LR 并配合 Muon；
- 最终记录只用固定 iteration 的 checkpoint，并做完整确定性评测。

速度快不能直接证明算法更适合 AS2W，但其结构说明“短迭代、强优化器 + 稳定 WM”
可以替代大量低质量更新。

### 3.5 轮足直接复现

`supermimic_wheelbipe` 是当前找到的最接近 AS2W 的公开轮足复现：

<https://github.com/RadiantForever/supermimic_wheelbipe>

其关键结论与当前改动一致：

- 轮角无界，因此世界模型只保留轮速，不把轮子相位放进状态；
- 老师和失败样本都可以进入 replay，但老师只在世界模型预热阶段混采；
- 轮足接触比人形运动追踪更硬，使用 `horizon=16`、`utd=2`、4096 envs，
  并显式 `sanitize` 想象状态；
- 训练参数为 `wm_batches=5, wm_batch=8192, pi_batch=4096`，
  WM-only 800 iter，之后 WM 与 policy 同步更新；
- 其公开结果达到 16 条速度命令零摔倒，但作者也明确说明老师混采没有做
  “完全不给老师”的严格消融。

`go2w-supermimic` 是另一个轮足公开实现：

<https://github.com/uwvwko-zzz/go2w-supermimic>

其代码同样把轮角排除在 38 维状态外；腿部目标为默认姿态加 `0.25*a`，
轮速目标为 `clamp(15*a, -35, 35) rad/s`。其训练入口默认使用按 reset 截断的
连续窗口，并支持 prioritized replay。该实现的世界模型更小
（三层 512、SiLU、直接增量），但工程接口印证了“轮速可学、轮角不可直接学”
这一关键判断。

### 3.6 BlinkMimic 2 的消融

<https://github.com/jyl681/blinkmimic2>

BlinkMimic 2 公开了相对完整的学习曲线和消融。对当前任务最有价值的部分不是
其 motion exam 调度，而是以下训练稳定性结论：

- policy EMA `0.995` 作为部署权重通常比在线 actor 稳定；
- `pi_batch=2048`、较短 horizon 和计划好的学习率衰减可以比单纯增加更新更有效；
- Muon 能减少优化不稳定，但必须和完整 gradient clipping 一起评估；
- 最终选模必须固定 iteration 或固定评测，不能使用训练内 reward 单独挑权重。

本任务的 E4 再次验证了最后一点：训练内 reward 明显提高，但固定命令误差变差。

本轮还通过 `miao-org/awesome-supermimic` 的 2026-12-04 索引及其项目复核表，
检查了公开的 46 个复现/扩展。对轮足最有信息量的是
`supermimic_wheelbipe`、`go2w-supermimic` 和 BlinkMimic 2；其余主要是人形、
感知地形或部署项目，不能直接迁移为 AS2W 的速度命令 recipe。

## 4. 与当前实现的差距

| 项目 | 当前 E5 最优 | 官方/社区 |
|---|---:|---:|
| World model | 1024×1024×1024 structured increment | 2048×2048×2048 / acceleration-level |
| WM activation | GELU | LayerNorm + GELU |
| State integration | velocity correction + semi-implicit position/gravity | velocity increment + analytic position integration |
| Actor LR | base 约 `2e-4`，实际 scale 0.1 且 schedule 已衰减 | `2e-4` 或更高 |
| Policy EMA | 0.995，部署选 EMA | 0.98–0.995 |
| Critic clamp | 有 | 有 |
| Reset sampling | uniform replay start | return/failure focused |
| Teacher / BC | 仅用于起点 actor；E5 的 teacher loss 权重为 0 | 官方主结果不用 teacher BC |
| BF16 / compile | 无 | 有 |

teacher BC 解决冷启动方向问题，但不是最终性能来源。E4/E5 的严格对照说明，
把 teacher action 持续加入 actor loss 会产生训练 reward 与部署误差背离；更好的
做法是 BC/好 actor 热启动后，让 policy 通过结构化 WM 自行改进。

## 5. 已启动实验

### E1：长 LR schedule + 高 actor LR

Resume 最优 `resume2000`：

- `lr_schedule_iterations=5000`
- `actor_lr_scale=0.5`
- `action_noise=0.05`

结果：负。imagined reward 从约 `0.052` 升到 `0.055`，真实 sim reward 从约
`0.024` 降到 `0.015`，action absolute mean 从约 `0.95` 升到 `1.22`。说明
policy 正在利用 WM error，而不是改善真实控制。

日志：

```text
logs/supermimic/2026-12-04_recipe_e1_longlr_actor05_noise05/train_log.csv
```

### E2：structured 1024 world model

从 BC actor 重新训练 WM：

- 1024×1024×1024
- GELU
- semi-implicit position/gravity/height drift
- WM-only 200 iterations
- WM 8 batches × 2048
- actor LR scale 0.2
- teacher mix 0.3 前 800 iterations
- 3000 iterations

日志：

```text
logs/supermimic/2026-12-04_recipe_e2_structured1024_wm200/train_log.csv
```

验收必须同时比较：

1. 真实 sim reward；
2. imagined-real reward gap；
3. WM 8-step raw error；
4. 固定 `vx/wz` 命令评测；
5. 12 s 以上视频中的 yaw/height 漂移。

阶段性结果：

- WM 在约 200 iter 后已明显优于旧模型，normalized WM loss 从约 `49` 降到
  `12–16`；
- 但 policy 在 teacher mix 关闭后继续退化，到 1200 iter 时真实 sim reward
  仅约 `0.017`；
- 因此 E2 作为完整 recipe 为负，但保留它的 structured world-model 权重。

日志：

```text
logs/supermimic/2026-12-04_recipe_e2b_structured1024_ema_actor01/train_log.csv
```

### E3：好 actor + structured WM + anchor + 特殊命令

E2 说明“单独换 WM”不足；E1 说明“单独提高 actor LR”会利用模型误差。E3 因而
组合：

- actor 从原最优 `resume2000` 初始化；
- WM / critic 从 E2b structured 1024 checkpoint 初始化；
- policy EMA `0.995`；
- actor 对该次运行起点做 behavior anchor，权重 `2.0`；
- 命令采样：10% zero、40% pure-vx、10% pure-vy、20% pure-yaw、20% uniform；
- actor LR scale `0.1`，action noise `0.05`，horizon 16。

300 iter 固定命令评测：

| vx 命令 | 旧最优绝对误差 | E3 live | E3 EMA |
|---:|---:|---:|---:|
| -1.0 | 0.178 | 0.127 | **0.107** |
| -0.5 | **0.088** | 0.060 | 0.101 |
| 0.0 | 0.050 | 0.048 | **0.037** |
| 0.5 | 0.095 | 0.142 | **0.086** |
| 1.0 | 0.114 | 0.079 | **0.074** |

纯偏航 E3 EMA：

| wz 命令 | 旧最优绝对误差 | E3 EMA |
|---:|---:|---:|
| -1.0 | 0.350 | **0.323** |
| -0.5 | 0.139 | **0.123** |
| 0.5 | 0.147 | **0.139** |
| 1.0 | 0.306 | **0.218** |

前 300 iter 内，E3 真实 sim reward 稳定在约 `0.027`，高于旧最优的约
`0.024`，且 imagined reward 约 `0.0555`，optimism gap 明显小于旧模型。

PPO teacher 同条件五档 vx 评测的绝对误差约为
`0.039 / 0.031 / 0.031 / 0.064 / 0.052 m/s`。E3 尚未达到 teacher，
但已经明显缩小差距。

E3 当前 checkpoint：

```text
logs/supermimic/2026-12-04_recipe_e3_bestactor_structuredwm_anchor_specialcmd/last.pt
```

E3 训练到 1200 iter 后的最终联合评测：

| 指标 | 旧最优 | E3 live | E3 EMA |
|---|---:|---:|---:|
| vx 绝对误差均值 | 0.105 | **0.067** | **0.066** |
| wz 绝对误差均值 | 0.236 | 0.172 | **0.169** |
| 摔倒环境数 | 0 | 0 | 0 |

前向各档 EMA 误差为
`0.068 / 0.056 / 0.041 / 0.103 / 0.062`。偏航各档 EMA 误差为
`0.236 / 0.134 / 0.129 / 0.177`。因此 E3 替代旧 `resume2000`，成为当前
最佳候选：

```text
checkpoints/supermimic_recipe/e3_iter1200.pt
```

### E4：teacher DAgger

E3 仍落后 PPO teacher，尤其是前向误差 `0.03–0.06`。E4 在每次 collection 中记录
teacher 对 policy 实际访问状态的 action，并在 actor loss 中加入
`teacher_dagger_weight=10` 的 MSE。该 loss 是 DAgger 式在线蒸馏，不会把
teacher 带入部署推理。

E4 从 E3 初始化，保留特殊命令采样、structured WM、EMA 和 `0.5` behavior
anchor。日志：

```text
logs/supermimic/2026-12-04_recipe_e4_teacher_dagger10/train_log.csv
```

1800 iter 结果：训练内真实 sim reward 从 E3 的约 `0.025` 升到 `0.034`，
actor action absolute mean 从约 `1.04` 收敛到 `0.67`（teacher 约 `0.55`），
且固定命令评测零摔倒。但部署指标反向恶化：

| E4 权重 | vx 平均绝对误差 | wz 平均绝对误差 |
|---|---:|---:|
| live actor | 0.171 | 0.200 |
| EMA actor | 0.147 | 0.200 |

同条件 PPO teacher 的前向五档平均误差约 `0.042 m/s`。因此 E4 是明确的负结果：
DAgger MSE 降得很好，但没有转化为部署命令误差；E3 仍保持最佳。训练内 reward
不能作为唯一选模指标。

### E5：无 DAgger 同起点对照

E5 与 E4 从同一个 E3 checkpoint、使用完全相同的 seed、命令采样、structured
WM、EMA、anchor 和 LR schedule，只把 `teacher_dagger_weight` 从 10 改为 0。
其作用是把 E4 的变化单独归因于 online DAgger。

日志：

```text
logs/supermimic/2026-12-04_recipe_e5_no_dagger_control/train_log.csv
```

E5 完成 1800 iter。最后 100 iter 的真实 sim reward 均值约 `0.0249`，imagined
reward 约 `0.0572`；与 E4 的 `0.0340 / 0.052` 相比，没有用 teacher action
制造训练 reward 增长。固定命令评测结果：

| 模型 | vx 五档平均绝对误差 | wz 四档平均绝对误差 | done |
|---|---:|---:|---:|
| E3 1200 EMA | 0.066 | 0.169 | 0 |
| E5 1800 live | 0.062 | 0.156 | 0 |
| **E5 1800 EMA** | **0.060** | **0.149** | **0** |

E5 EMA 各档误差：

- vx：`0.060 / 0.051 / 0.048 / 0.076 / 0.065 m/s`；
- wz：`0.185 / 0.144 / 0.115 / 0.151 rad/s`。

因此新的可复用主 recipe 是 E3 的 1200 初始化/训练配置，再从该 checkpoint 以
完全相同的配置续训到 1800 iter，并且 `teacher_dagger_weight=0`。E5 相比 E3
进一步改善，同时不需要 teacher 进入 actor loss。最佳部署权重选 EMA。

```text
checkpoints/supermimic_recipe/e5_no_dagger_iter1800.pt
sha256 546bea48fcede1264be7276248c1385101fd34928962300e63d596b663abf454
```

### E6：DAgger weight 2

E6 与 E4/E5 使用相同的 E3 起点和全部其它参数，只把
`teacher_dagger_weight` 从 10 降到 2。1800 iter 的训练内 reward 约 `0.0334`，
action absolute mean 约 `0.74`。固定命令评测：

| 模型 | vx 五档平均绝对误差 | wz 四档平均绝对误差 | done |
|---|---:|---:|---:|
| E4 DAgger=10 EMA | 0.147 | 0.200 | 0 |
| E6 DAgger=2 EMA | 0.101 | 0.154 | 0 |
| **E5 DAgger=0 EMA** | **0.060** | **0.149** | **0** |

因此不是“DAgger 稍弱一点就能兼得”：即使权重降到 2，vx 误差仍比 E5 高约
`68%`，wz 也略差。当前实现下不建议把 teacher action MSE 放进正式 actor loss。

### E7：action noise 消融

E7 从 E3 使用与 E5 相同的参数续训到 1800 iter，只把 `action_noise` 从 `0.05`
改为 0。训练内 reward 约 `0.0253`，与 E5 接近。固定评测：

| 模型 | vx 五档平均绝对误差 | wz 四档平均绝对误差 | done |
|---|---:|---:|---:|
| E7 noise=0 EMA | 0.062 | 0.159 | 0 |
| **E5 noise=0.05 EMA** | **0.060** | **0.149** | **0** |

官方移除 collection noise 的方向在 AS2W 上没有带来额外收益。保留 `0.05`
目前略好，但差距可能处在 seed noise 范围内；正式默认仍按实测选 E5。

### 固定评测与视频

主评测在训练任务 `Supermimic-AS2W-PiperX-H85D435-v0` 上固定
`vx={-1,-0.5,0,0.5,1}` 与 `wz={-1,-0.5,0.5,1}`，每个命令 500 步，
前 20 步预热。E5 EMA 的详细输出：

```text
logs/supermimic/2026-12-04_recipe_e5_no_dagger_control/eval_ema.log
```

三个评测 seed 的稳健性结果：

| 模型 | seed 42 vx/wz | seed 43 vx/wz | seed 44 vx/wz | 三 seed 均值 vx/wz |
|---|---:|---:|---:|---:|
| 旧最佳 actor | 0.108 / 0.219 | 0.106 / 0.223 | 0.081 / 0.249 | 0.099 / 0.230 |
| **E5 EMA** | 0.060 / 0.149 | 0.058 / 0.152 | 0.067 / 0.153 | **0.062 / 0.151** |

旧最佳三 seed 的 vx/wz 标准差为 `0.0149 / 0.0165`，E5 为
`0.0048 / 0.0022`；E5 不仅均值更低，跨评测 seed 也更稳定。

20 秒长测中，`vx=0.5` 的平均误差为 `0.0756 m/s`，零命令平均 `vx=-0.0042 m/s`；
两个环境各触发一次 episode timeout，没有摔倒终止。输出：

```text
recordings/supermimic_recipe_best/e5_ema_20s.log
```

浏览器兼容视频：

```text
recordings/supermimic_recipe_best/e5_ema_forward_12s_h264.mp4
recordings/supermimic_recipe_best/e5_ema_yaw_10s_h264.mp4
```

前向视频为 `vx=0.5 m/s`、12 秒，实测均值 `0.445 m/s`，0 摔倒；偏航视频为
`wz=0.5 rad/s`、10 秒，实测均值 `0.463 rad/s`，0 摔倒。HUD 中的 instantaneous
yaw 会有周期波动，应与整段平均误差一起看，不能只截取单帧判断。

评测命令：

```bash
docker exec -i isaaclab230-dev /isaac-sim/python.sh \
  scripts/reinforcement_learning/supermimic/eval_command.py \
  --task Supermimic-AS2W-PiperX-H85D435-v0 \
  --headless \
  --checkpoint checkpoints/supermimic_recipe/e5_no_dagger_iter1800.pt \
  --actor_key actor_ema \
  --commands=-1.0,-0.5,0,0.5,1.0,0,0,0,0 \
  --wz_commands=0,0,0,0,0,-1.0,-0.5,0.5,1.0 \
  --steps 500 \
  --warmup_steps 20
```

日志中的 `GLFW initialization failed` 是无窗口容器的正常现象，offscreen RGB
camera 仍能渲染 MP4。`arm_link6/visuals` unresolved reference 与
`heading command not active` warning 没有阻断 physics、policy 或录像；固定评测
核心数值完整且有限。GUI 黑屏属于窗口/X11/GLX 链路，与本 recipe 的数值无关。

## 6. 后续候选

按优先级：

1. 以 E3 -> E5 为默认 recipe，不把 E4 的强 DAgger 放入主配置；
2. 用至少 3 个 seed 复验 E5 与 E7，当前两者差距尚不足以忽略随机性；
3. 从 replay 低 reward / high termination 状态优先采样 policy start states；
4. critic 改为 LayerNorm + GELU，并保留 value ceiling；
5. 仅在结构化 WM 稳定后尝试 Muon、BF16 和 `torch.compile`；
6. 最后再做世界模型镜像增强或 command curriculum。
