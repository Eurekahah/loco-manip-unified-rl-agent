# W14 官方对齐 GenCoord 速度实验

> 归档说明（2026-12-20）：本文记录历史实验。相应训练及评估脚本位于 Git 分支 archive/supermimic-w13-w14-20261220（cf39fd9）；当前实现取舍与修正结论见 [复现阶段总结](supermimic_reproduction_lessons_2026-12-20_zh.md)。

日期：2026-12-16
任务：`Supermimic-AS2W-PiperX-VelocityOnly-Official-v0`
原则：严格 scratch；按单任务速度控制需求移除官方多源 encoder/decoder，其余能对齐的部分尽量对齐官方。

## 1. 结论

**W14 失败。**

在真正使用官方 GenCoord 表示、官方 8 步 Bryson WM loss、官方 proprio/噪声、
官方 raw-action 接口和官方 MLP 尺寸后，当前轮足速度任务仍无法从随机权重学出
可用步态：

```text
最佳 checkpoint 5000，三 seed 18 命令：
  official reward mean = 0.03313   (理论上限约 0.06)
  原始 19 项 reward      = -0.01817
  MAE sum                = 1.8422
  contact                = 0.767
  fall_rate_sum          = 0.00272

固定 vx=1：
  official reward        = 0.02996
  原始 19 项 reward      = -0.02048
  contact                = 0.820
  work/m                 = 457.7
  pitch std              = 0.1105
  action diff            = 0.1860
```

视频中机器人明显后仰/抬轮并后退：指令 `vx=+1.0`，实测 `vx=-0.626`，robot
无法保持直立多轮支撑。因此所有既定门槛均失败。

## 2. 已对齐官方的部分

新增 `official_gencoord` 并行模式，完整保留 W1-W13 legacy 路径：

- 状态：`aux(root_pos3, root_quat4) + rep_state(58)`
  - rep 为 `[z, g_b, v_b, w_b, q(24), vj(24)]`
  - 关节 q 使用相对 default pose 坐标；与官方绝对坐标只差常量偏移，积分、loss
    与 proprio 等价。
- 预测：`[Δv_b(3), Δω_b(3), Δvj(24)] = 30`，不再用旧 22-D core 接口。
- 积分：官方 semi-implicit 方式，`substep_coeff=0.625`；root velocity 先在全速度
  更新后旋回新 root frame；quaternion/gravity/height/joint 均按官方方式积分。
- WM 输入：`rep_state(58) + proc(action)(16) + sim_ctx(54) = 128`；
  不含 command、body pose、EE goal、previous action、reward aux。
- WM 架构：MLP `128 -> 2048 -> 2048 -> 2048 -> 30`，LayerNorm + GELU；
  `state/action` 使用官方 `(x-mean)/(std+eps)` empirical normalization；
  无 context normalizer、无 target normalizer；推理使用 CUDA bfloat16 autocast。
- WM loss：官方 GenCoord `loss_blocks`：root pos、root rot matrix、joint pos、
  joint vel；官方 Bryson nominal errors `(0.01, 0.02, 0.1, 3.14)`；
  8-step window 只评分前 7 个预测；replay sampling 避开 episode 内 done window。
- Actor：按用户要求去掉多源 encoder/decoder，使用单任务 MLP，尺寸与官方 decoder
  一致 `(2048,1024,512,256)`；输入 normalized proprio history `5×70` + raw goal3。
- Proprio：官方顺序与 raw noise：
  `[gravity(3), ang_vel(3), joint_pos(24), joint_vel(24), last_action(16)]`；
  noise half-width `(0.05, 0.20, 0.01, 0.50, 0)`；训练/imagination 均加噪，
  evaluator 加性噪声关闭。
- 动作：官方式 raw actor 输出，无 clamp、无 joint projection、无 causal filter、
  无 action noise。
- Critic：官方 `rep_state(58)+goal(3)+sim_ctx(54) -> 256 -> 128 -> 1`，
  LayerNorm+GELU，不使用 previous action。
- 命令：官方范围 `vx±1.5, vy±0.5, wz±3.14`；每步 uniform goal noise
  `(0.5, 0.5, 0.785)` 并 clamp；reward 仍跟踪 clean command，模拟官方
  “actor 看到噪声命令、奖励由真实 reference 定义”的结构。
- `start_sampling=low_return` 近似官方 ReturnSampler；RL 更新节奏与官方一致：
  4096 envs、`utd=0.4`、WM 10×2048×8、actor horizon32、lr 2e-4、
  gamma 0.99、lambda 0.95、actor grad clip 1.0/0.1。
- 唯一显存折中：16 GB GPU 上官方完整尺寸会 OOM，因此对 imagined actor/WM 前向
  使用 activation checkpointing；计算与梯度语义不变。

## 3. 仍存在的客观差距

1. **参考运动缺失**：官方 velocity slot 仍共享 motion-tracking reward。
   velocity-only 任务没有 reference body trajectory，因此官方 tracking reward 中
   两个 `mean_body_pos` / `mean_body_orientation` 项无法定义，仅保留速度、
   upright、height 四项运动学项和官方 `action_rate=-0.1`、`joint_limit=-2`。
2. **命令来源不同**：官方 velocity goal 来自 reference motion 的 25 帧居中速度；
   当前任务只有随机 constant command + 官方噪声，缺少 motion velocity 的先验分布。
3. **机器人不同**：官方为 G1 humanoid，当前为 AS2W-PiperX 轮足/机械臂平台。
4. **优化器**：当前容器的 Torch 2.7 没有 `torch.optim.Muon`；官方 hidden weights
   使用 Muon、其余 Adam，本实现暂时全部使用 Adam（metadata 已记录
   `official_muon_available=false`）。
5. **compile/CUDA graph**：官方对 WM/policy rollout 使用 `torch.compile`/CUDA graph；
   当前保持 eager 执行。

## 4. 训练与验收数据

训练耗时 `10253.4s`，约 **2 小时 51 分**；checkpoint 时间：

```text
2000 ~= 22:18
3500 ~= 23:10
5000 ~= 00:01
```

### 4.1 固定 `vx=1.0`、seed42

| checkpoint | official reward | 19项 reward | contact | work/m | pitch std | action diff |
|---:|---:|---:|---:|---:|---:|---:|
| 2000 | 0.03042 | -0.02681 | 0.721 | 1940.7 | 0.1257 | 0.259 |
| 3500 | 0.02717 | -0.03052 | 0.768 | 1194.4 | 0.1676 | 0.242 |
| **5000** | **0.02996** | **-0.02048** | **0.820** | **457.7** | **0.1105** | **0.186** |

### 4.2 18 命令、seed42

| checkpoint | official reward | 19项 reward | MAE sum | contact | fall_rate_sum |
|---:|---:|---:|---:|---:|---:|
| 2000 | 0.03257 | -0.02475 | 1.8281 | 0.686 | 0.01327 |
| 3500 | 0.03127 | -0.02300 | 1.9554 | 0.746 | 0.04286 |
| **5000** | **0.03367** | **-0.01729** | **1.8051** | **0.779** | **0.00102** |

### 4.3 最佳 checkpoint 5000 三 seed

| seed | official reward | 19项 reward | MAE sum | contact | fall_rate_sum |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.03367 | -0.01729 | 1.8051 | 0.779 | 0.00102 |
| 43 | 0.03262 | -0.01977 | 1.8992 | 0.767 | 0.00408 |
| 44 | 0.03309 | -0.01745 | 1.8224 | 0.754 | 0.00306 |
| **mean** | **0.03313** | **-0.01817** | **1.8422** | **0.767** | **0.00272** |

### 4.4 WM 训练误差与视频

W14 5000 训练日志：

```text
wm_total_loss         0.01168
base_lin_vel_rmse     0.12749
base_ang_vel_rmse     0.54023
gravity_rmse          0.02283
joint_pos_rmse        0.03728
joint_vel_rmse        4.39219
body_height_rmse      0.00741
```

均差于 W12 的对应参考。视频抽帧位于：

```text
logs/supermimic_velocity_only/wm22_w14_official_gencoord_s42/videos/
  forward.mp4
  forward_sheet.jpg
```

## 5. 实现验证

```text
SuperMimic tests        74 passed
git diff --check        通过
py_compile              通过
2-env smoke             通过
4096-env 5000 iter      完成
scratch_verified        true
```

W14 脚本：

```text
scripts/reinforcement_learning/supermimic/
  train_velocity_only_w14_official_gencoord_s42.sh
```

## 6. 判断

在本任务上，“官方 GenCoord WM + 官方 proprio/raw-action/MLP + 单任务速度目标”
仍然失败。原因不只是实现细节：官方 velocity slot 依赖 reference motion 提供的
运动先验与完整 motion-tracking reward；移除 reference motion 后，纯随机速度
命令 + 从随机策略开始，在有轮足/机械臂的平台上也缺乏足够可学的稳定步态约束。

若继续接近官方，同时保留纯速度目标，下一步应优先补回 reference motion/专业
动作数据与对应 tracking/reference sampler，而不是继续调 reward 权重。
