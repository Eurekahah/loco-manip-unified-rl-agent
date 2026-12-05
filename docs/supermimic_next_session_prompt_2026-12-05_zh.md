# 下一个 Session Prompt：AS2W-PiperX SuperMimic from scratch

你在 `/home/zyp/loco-manip-unified-rl-agent` 继续 AS2W-PiperX 的 SuperMimic
式训练研究。主容器是 `isaaclab230-dev`，GPU 是 RTX 3080 Laptop 16 GB。

## 分支要求

- 当前应位于 `codex/as2w-piperx-supermimic-scratch`。
- 该分支从 `codex/as2w-piperx-supermimic-recipe` 的提交分出。
- 不要把 E3/E5 warm-start 结果改坏；它是上界/fine-tune baseline。
- 新实验全部使用独立 `logs/supermimic/...` 和 checkpoint 路径。
- 不自动 push、merge 或修改 `main`。

## 当前任务

当前最高优先级不是抬腿、奖励细节或继续调 behavior anchor，而是证明：

> 完全不使用 PPO actor、BC actor、已有 actor 或在线 teacher，只提供
> `[vx, vy, wz]` body-frame command，SuperMimic-style WM-RL 能否从随机初始化
> 学到稳定速度跟踪？

不能把 E3/E5 的 PPO-prior fine-tune 当成 SuperMimic 训练加速的主结果。
如果最终依赖已经训好的 PPO，那么总成本必须包含 PPO 训练时间，并明确说明
它不再是 from-scratch 加速证据。

## 已确认事实

### 外部证据

- 官方 SuperMimic 源码包含 3D body-frame velocity task：
  `/home/zyp/supermimic-references/supermimic-official/src/supermimic/tasks/task_spec.py`
- Go2W 发布了 scratch checkpoint：
  `/home/zyp/supermimic-references/go2w_supermimic_2026-12-04/logs/go2w_terrain_v7_40000/model_40000.json`
  其中 `init_actor=""`、`resume=""`，输出目录名包含 `scratch_seed0`，
  训练 40000 iter，action noise 0.15，actor scale 0.3，horizon 32。
- `quadruped_supermimic` 使用 3D velocity command、gait phase、learned contact、
  action noise 0.3、WM/critic warm-up 和更高 actor LR：
  `/home/zyp/supermimic-references/quadruped_supermimic_2026-12-04/src/config/go2/go2_reference_supermimic_config.py`

### 本项目已确认事实

- 过去的 from-scratch 结果不能证明范式失败：多数只有 200–3000 iter；
  其中 1000 iter 实验的 `policy_update_interval=10`，actor 只更新约 100 次；
  另一个 direct run action noise 为 0。
- 当前 E5 固定命令三 seed 平均为 `vx 0.062 / wz 0.151`，但使用旧 PPO actor
  热启动，仅作为 fine-tune baseline。
- 当前 H85 reset 包含 roll/pitch ±0.3 rad、初速度 ±0.2、外力 ±10 N/Nm 和
  push；对随机 actor 过难。
- 当前 actor 约 873 维输入，包含 90 维 waypoint goal、10×70 history；
  对 from-scratch 不必要地复杂。
- H85 真实环境关闭 `upward`，WM reward 仍有 `upward=0.08`，需要在后续实验
  中修正，但不应把它当作唯一根因。

详细背景先读：

```text
docs/supermimic_stage_handoff_2026-12-05_zh.md
docs/supermimic_recipe_research_2026-12-04_zh.md
```

## 禁止重复的探索

不要再次围绕以下方向做主要优化：

- 提高 PPO teacher mix；
- 增大 teacher DAgger；
- 增大 behavior anchor；
- 在 E5 上继续小幅调 reward；
- 以训练内 reward 升高作为成功；
- action noise=0 的细调；
- 用 200–1000 iter 的 from-scratch 结果直接下结论。

## 下一阶段实验设计

先做**公平 from-scratch protocol**，不要先做复杂腿式步态。

### S0：建立可核查的 scratch 配置

- actor、WM、critic 全部随机初始化；
- `actor_init=null`、`resume=null`；
- 不加载 `teacher_checkpoint`；
- 不用 BC、teacher mix、DAgger、behavior anchor；
- 在 checkpoint/config 中明确记录上述条件；
- 保留一个专门验证“没有加载任何外部 actor”的 smoke 检查。

### S1：最小命令与最小观测

优先实现/验证一个实验变体：

- goal 直接使用 3D `[vx_body, vy_body, wz_body]`，先不要 10×9 waypoint；
- actor 历史裁剪到移动控制必要项，目标约 5×49：
  `ang_vel 3 + gravity 3 + leg_pos 12 + leg_vel 12 + previous_action 16 + command 3`；
- 去掉固定机械臂和轮角历史维度；
- 保留从 state 到部署观测的一致映射；
- 若完整 83/700 接口暂时必须保留，至少提供独立 scratch task，不要改坏当前部署路线。

候选训练起点：

- 4096 envs；
- action noise 0.2–0.3；
- horizon 32；
- WM window 8，batch 2048，updates 4–10；
- pi/imagination batch 2048–8192；
- actor 每轮更新，不能 interval 10；
- actor LR 从当前 fine-tune 的 scale 0.1 提高到 0.3–1.0；
- WM-only warm-up 500–1500 iter；
- 之后 critic warm-up 200–500 iter；
- actor ramp 500–1000 iter。

### S2：reset 与 command curriculum

第一阶段把难度降下来：

- reset 默认只随机 x/y/yaw；
- roll/pitch、初速度、外力、push 先关闭；
- command 先只含零命令和纯 vx；
- 成功后在独立分支逐步加入 yaw、vy、组合命令、roll/pitch、初速度、push。

每阶段都必须保持可回退的独立 log/checkpoint，不要覆盖前一阶段。

### S3：wheel-only 对照

并行做一个 `hold_legs` wheel-only from-scratch baseline：

- 只有 4 个轮动作可学习；
- 腿固定默认姿态；
- 先验证纯 vx 和 yaw；
- 用于判断“核心滚动控制”是否本身可学，还是腿轮联合探索导致失败。

不要先追步态或抬腿效率。

### S4：只有 S1–S3 仍失败时再改模型

按顺序检查：

1. WM 的 action scaling、structured integration、reset mask、normalization；
2. WM/真实环境的 reward 对齐，先移除 H85 中不存在于真实环境的 `upward`；
3. 学习接触/足高 proxy 或 learned contact head；
4. phase sin/cos 和接触周期；
5. 更强历史 encoder / MoE；
6. Muon、BF16、torch.compile。

不要同时修改这些变量。

## 验收标准

每个实验至少记录：

- 是否真正随机初始化；
- 实际训练 iteration、sim steps、墙钟时间；
- 训练/测试固定命令的 vx、wz 误差；
- 20 秒生存率、摔倒率；
- imagined/real reward gap；
- WM 8-step error 和长训稳定性；
- 采集 rollout 的成功/失败比例；
- actor 更新次数；
- action noise、actor LR、reset 难度。

初步成功线：

```text
纯 vx 固定命令连续 20 s 不摔
vx 绝对误差显著下降，不明显依赖 zero command
actor 每轮实际有更新
训练 reward 和真实固定命令指标同向
```

至少跑到 10k iteration，并在 5k/10k/20k 保留 checkpoint。不要用 200–1000 iter
直接判定失败。

## 最终交付

如果成功：

- 给出无 actor/teacher/BC 加载证据；
- 与 PPO from-scratch 的总墙钟时间对比；
- 给出固定命令多 seed 结果；
- 给出训练和 play MP4；
- 更新实验矩阵和可复现命令。

如果失败：

- 保留每一层失败实验与配置；
- 明确指出失败在哪一层：WM、reward、探索、state/goal、reset 或优化；
- 不在失败基线上叠加 teacher/anchor 后宣称 SuperMimic 成功。
