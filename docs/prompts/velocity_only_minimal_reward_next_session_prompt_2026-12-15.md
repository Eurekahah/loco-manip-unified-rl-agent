# 下一 Session Prompt：最小化奖励、去接触/力矩辅助头与官方式 WM

请在 `/home/zyp/loco-manip-unified-rl-agent` 中继续纯速度 SuperMimic 实验。

## 当前状态

W12 6000 已完成并提交到严格 scratch SuperMimic 谱系：

```text
commit 0d055b5
feat(supermimic): add scratch energy and stability experiments
```

当前候选：

```text
logs/supermimic_velocity_only/
  wm22_w12_analytic_energy_stability_s42/
  checkpoints/checkpoint_00006000.pt
```

W12 在 seed42/43/44 的 18 命令评估中通过全部门槛：

```text
MAE sum = 0.1866
real reward = 0.04734
contact = 2.346
fall = 0
vx=1 work/m = 79.1–85.3
pitch std = 0.0023–0.0031
```

但 W12 仍然是 PPO 19 项 reward + 18 维 learned auxiliary + 强 shaping 的
工程解。下一阶段要验证一个更根本的问题：

> 在 imagination 中删除 learned contact/torque 辅助头，只保留少量官方式
> 运动学奖励，是否能得到更可靠的 WM 和更可泛化的控制策略？

## 必读文档

开始前完整阅读：

```text
docs/velocity_only_supermimic_final_summary_2026-12-15_zh.md
docs/velocity_only_minimal_reward_next_experiment_plan_2026-12-15_zh.md
docs/velocity_only_wm_ranking_initialization_swap_2026-12-14_zh.md
docs/velocity_only_w9_official_proprio_noise_2026-12-14_zh.md
```

同时对照官方 SuperMimic：

```text
/home/zyp/supermimic-references/supermimic-official/
  src/supermimic/representations.py
  src/supermimic/models.py
  src/supermimic/learners/wm_learner.py
  src/supermimic/learners/policy_learner.py
  src/supermimic/utils/tracking_reward.py
```

## 硬约束

必须保持严格 scratch SuperMimic：

- 不使用 PPO teacher；
- 不蒸馏 PPO；
- 不行为克隆；
- 不加载外部 actor checkpoint；
- 不运行真实环境 PPO 更新；
- 不覆盖 W12/W3 等已有日志或 checkpoint；
- 只允许 SuperMimic 自身机制、官方 proprio noise、projection/filter、
  以及无 teacher 的任务级 reward profile；
- 训练与评测严格串行，同一时间只运行一个 4096-env Isaac trainer 或 evaluator；
- evaluator 始终使用原始 19 项 PPO-aligned real reward，不能拿新的训练
  reward 代替验收。

## 第一步：零训练诊断

在改训练目标前，先做并保存：

```text
logs/supermimic_velocity_only/wm22_w13_diagnostics/
```

完成以下诊断：

1. 从 JIT 前的 W12 `train_log.csv` 提取各组 WM 误差：

   ```text
   base_lin_vel_rmse
   base_ang_vel_rmse
   gravity_rmse
   joint_pos_rmse
   joint_vel_rmse
   body_height_rmse
   leg_torque_rmse
   wheel_contact_force_rmse
   contact_count_error
   ```

2. 将原始 19 项 reward 分类为：

   ```text
   A: 已知 action / previous action
   B: 可由 WM 积分后的 kinematic state 计算
   C: 直接依赖 learned aux（torque/contact force/contact count）
   ```

3. 在 W3 和 W12 的真实 evaluator 轨迹上统计每一项的：

   ```text
   mean
   std
   占总 reward 的均值贡献
   与 total reward 的相关性
   ```

4. 在真实轨迹上离线计算两个 reduced profile：

   ```text
   official_velocity_minimal
   official_velocity_energy
   ```

   检查：

   - 零命令、低速、前进、侧向、转向命令的尺度是否合理；
   - `official_velocity_minimal` 是否与原始 19 项 reward 的方向一致；
   - 单个 analytic power 项是否与 work/m 目标方向一致；
   - 是否存在某一项被 19 项 reward 放大但实际无关的情况。

诊断结果写入新的短文档：

```text
docs/velocity_only_w13_minimal_reward_diagnostics_2026-12-15_zh.md
```

不要跳过 Phase 0 直接跑训练。

## 第二步：实现最小 reward profile

新增 profile，保留旧的 `ppo19` 行为：

```text
--wm_reward_profile ppo19
--wm_reward_profile official_velocity_minimal
--wm_reward_profile official_velocity_energy
```

### Profile A：`official_velocity_minimal`

只保留 6 个运动学/action 项：

```text
1. track_lin_vel_xy_exp
   - 继续使用现有 Gaussian velocity tracking kernel
   - reward weight = 2.0

2. track_ang_vel_z_exp
   - 继续使用现有 Gaussian yaw-rate tracking kernel
   - reward weight = 1.0

3. body_upright_exp
   - 目标 pitch=0, roll=0
   - 建议使用 Gaussian，初始权重 0.1–0.2

4. body_height_exp
   - 目标 body height = 0.4466
   - 建议 Gaussian，初始权重 0.05–0.1

5. action_rate_l2
   - 先使用当前 PPO 的 -0.01 * dt
   - 另保留官方强度 -0.1 * dt 作为后续消融

6. soft_joint_limit
   - 仅对 leg q 相对软限位 overrun
   - 初始使用 -2.0 * dt
```

Profile A 明确不包含：

```text
contact forces
contact counts
leg torque
joint power
joint acceleration
undesired contacts
base contacts
standstill 专属项
hip/thigh/calf 单独惩罚
joint mirror
```

### Profile B：`official_velocity_energy`

在 Profile A 上只增加一个解析机械功率项：

```text
leg_abs_power =
    -lambda * sum_j |tau_j * qdot_j| * dt

tau_j =
    250 * (action_scale_j * action_j - q_rel_j) - 6 * qdot_j

lambda = 1e-3
```

先不要把 lambda 继续调大；如果效果不够，先检查 WM/core 误差和姿态/contact，
再按剂量增加。

## 第三步：精简 WM 状态和输入

为新 profile 增加 physical-only WM 模式：

```text
state = 58 physical
reward_aux_dim = 0
```

不再预测和反馈：

```text
12 leg torques
4 wheel contact forces
2 contact counts
```

最小化 WM 输入：

```text
58 physical state
+ 16 proc(action)
+ 54 privileged simulator context
= 128
```

54 维 simulator context 取自现有 `privileged_env_params_v4`：

```text
base payload
base COM
end-effector payload
foot friction
link friction
joint stiffness/damping gain scale
```

明确不要输入 WM：

```text
velocity command
body pose command
EE pose goal
previous action
reward auxiliary
```

这条规则只作用于 WM dynamics。Actor 仍使用：

```text
compact49 observation + history5 + command goal
```

actor 不能接收 privileged、contact force 或 WM torque 预测。

WM 输出：

```text
Δbase_lin_vel          3
Δbase_ang_vel          3
Δ12 leg joint velocity 12
Δ4 wheel velocity      4
= 22
```

保留积分方式：

- leg q 从 leg qdot 积分；
- gravity 从角速度积分；
- body height 从 z 速度积分；
- arm/gripper 冻结；
- wheel position 冻结/置零。

如果实现需要兼容旧 checkpoint，保留 legacy 路径；不要破坏 `ppo19`。

## 第四步：测试

新增单元测试至少覆盖：

1. `official_velocity_minimal` 不访问 `reward_aux`；
2. `reward_aux_dim=0` 时 WM 输出只有 22 维 core；
3. WM 输入中不包含 command、body pose、EE goal、previous action、aux；
4. actor 的部署/proprio 输入仍不包含 privileged；
5. Profile A 的 6 项 reward 对 actor 有有限梯度；
6. Profile B 的 analytic power 对 actor 有有限梯度；
7. legacy `ppo19` 回归测试保持不变；
8. `git diff --check` 和全部 SuperMimic 测试通过。

## 第五步：W13-A 训练

先跑：

```text
run_name = wm22_w13a_minimal_kinematic_s42
task = Supermimic-AS2W-PiperX-VelocityOnly-Official-v0
reward profile = official_velocity_minimal
reward_aux_dim = 0
scratch = true
num_envs = 4096
seed = 42
iterations = 5000
horizon = 32
wm_window = 8
wm_batches = 10
wm_batch = 2048
wm_hidden = 1024,1024,1024
wm_activation = gelu
wm_structured = true
wm_prediction_mode = core22_noaux
official proprio noise = true
action_projection = smooth
action_filter = leg 0.7 / wheel 0.5
lr = 2e-4 constant
save checkpoints = 2000, 3500, 5000
```

不要从 W12 checkpoint 初始化这个实验。W13-A 必须从随机 actor/WM/critic
开始，才能验证 minimal reward 是否能独立学出结果。

训练后依次评测：

```text
vx=1.0，seed42，1000 steps，timeseries + reward components
18-command grid，seed42
best checkpoint 再做 seed43/44
```

至少记录：

```text
WM core RMSE
原始 19 项 real reward
18 命令 MAE
contact
work/m
pitch std
fall
action diff
视频
```

## 第六步：何时运行 W13-B

只有 W13-A 的结果满足以下条件之一时，才运行
`official_velocity_energy`：

```text
tracking、fall、pitch、contact 基本可行
但 work/m > 100
```

否则先诊断，不要用增加更多 reward 项来掩盖问题：

- 如果 contact<2：检查动作模式、姿态/高度项、filter/projection，以及是否
  需要运动学 wheel clearance proxy；
- 如果 WM core RMSE 比 W12 更差：检查 normalization、replay、lr、WM loss；
- 如果 5k 后期退化：降低 lr，增加 checkpoint 密度，检查 WM ranking /
  model exploitation。

W13-B 从 scratch 开始，不继承 W13-A actor；配置文件只比 W13-A 多一个
analytic power 项。

## 第七步：多 seed 与扩展

只有 W13-A 或 W13-B 在 5k 通过全部门槛后：

1. seed43/44 训练或至少完整 evaluator 检查；
2. 继续到 10k，检查是否退化；
3. 做未见命令、连续命令切换、rough terrain、外力、摩擦/质量边界测试；
4. 最后再决定是否保留 analytic power，以及是否把过滤/投影作为默认接口。

## 验收门槛

训练 reward 只用于诊断；正式验收必须使用原始 19 项 real evaluator：

```text
fall = 0
18-command MAE sum <= 0.243
real reward >= 0.040
contact >= 2.0
work/m <= 100
pitch std <= 0.02
视频无单轮枢轴、无明显抽搐
```

WM 额外质量门槛：

```text
base_lin_vel_rmse_before_jit = 0.04070
gravity_rmse = 0.00462
joint_pos_rmse = 0.01808
joint_vel_rmse = 0.98867
body_height_rmse = 0.00194
```

其中 reference 值来自 W12 6000 的训练日志；必须在相同评估状态集上做
fair comparison。

## 最终交付

下一 session 结束时必须给出：

1. Phase 0 诊断结论；
2. 修改文件与测试结果；
3. W13-A/B 的完整训练与固定命令评测；
4. 原始 19 项 reward、work/m、contact、pitch、action diff 和视频；
5. 与 W12/PPO 的对照表；
6. 是否支持最小奖励假设的明确判断，以及下一步建议。

不要在没有通过固定命令验收的情况下，仅凭训练 reward 认定成功。
