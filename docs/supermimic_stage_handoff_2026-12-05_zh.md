# AS2W-PiperX SuperMimic 阶段交接（2026-12-05）

## 1. 分支与阶段结论

- 基线分支：`codex/as2w-piperx`
- 阶段基线 commit：`1944636`
- 本阶段分支：`codex/as2w-piperx-supermimic-recipe`
- 下一阶段分支：`codex/as2w-piperx-supermimic-scratch`

本阶段完成的是 SuperMimic-style WM-RL 的 **warm-start/fine-tune recipe**，
不是“不依赖 PPO actor 的最终 SuperMimic 复现”。

当前最佳 checkpoint 是 E5 EMA：

```text
checkpoints/supermimic_recipe/e5_no_dagger_iter1800.pt
sha256: 546bea48fcede1264be7276248c1385101fd34928962300e63d596b663abf454
```

固定命令三评测 seed（42/43/44）结果：

| 模型 | vx 平均绝对误差 | wz 平均绝对误差 |
|---|---:|---:|
| 旧最佳 `resume2000` | 0.099 | 0.230 |
| **E5 EMA** | **0.062** | **0.151** |

E5 各 seed：

```text
seed 42: vx 0.060, wz 0.149
seed 43: vx 0.058, wz 0.152
seed 44: vx 0.067, wz 0.153
```

九个固定命令在三个 seed 上均未摔倒。20 秒长测中，`vx=0.5` 的误差为
`0.0756 m/s`，零命令平均 `vx=-0.0042 m/s`；两个环境各出现一次正常 episode
timeout，没有摔倒终止。

## 2. 当前最优路线

### 2.1 初始权重

E3 使用：

```text
Actor:
logs/supermimic/2026-12-04_waypoint10_bc1024_actorlr01_resume2000/last.pt

WM/Critic:
logs/supermimic/2026-12-04_recipe_e2b_structured1024_ema_actor01/last.pt
```

E2b 的 actor 已退化，因此 E3 只取 E2b 的结构化 WM/critic，不取 E2b actor。

### 2.2 E3

- 0 → 1200 iteration
- structured 1024×1024×1024 WM
- GELU
- semi-implicit position/velocity integration
- 轮关节位置不进入 WM state/history
- WM window 8，8 batches × 2048
- horizon 16，UTD 2，pi batch 2048
- base LR `2e-4`，actor LR scale `0.1`
- policy EMA `0.995`
- behavior anchor `2.0`
- action noise `0.05`
- command mix：10% zero、40% pure vx、10% pure vy、20% pure yaw、20% uniform
- waypoint goal：10 帧 × 9 维，stride 5，ramp 8

E3 最终固定评测：

```text
vx 0.066
wz 0.169
```

### 2.3 E5

从 E3 恢复，继续到 1800 iteration：

- behavior anchor 从 `2.0` 降到 `0.5`
- `teacher_mix=0`
- `teacher_dagger_weight=0`
- 其余主要配置与 E3 相同
- 使用新的 1800 iter cosine schedule，LR 重新打开后衰减
- 部署选 `actor_ema`

可复现 E5 续训脚本：

```text
scripts/reinforcement_learning/supermimic/reproduce_e5_recipe.sh
```

## 3. 实验矩阵

### 3.1 早期从零/官方替代方案的失败记录

这些结果不能直接证明 SuperMimic from scratch 不可行。多数实验预算过短，或
actor 更新频率/探索噪声明显不足。保留它们是为了减少后续重复探索。

| 实验 | 配置要点 | 结果 | 后续是否建议重复 |
|---|---|---|---|
| direct-history 4096env 200 iter | 每轮 actor 更新，action noise 0 | WM 初期收敛，后期 loss 突增；imag reward 约 0.032，没有形成前进 | 否，训练预算太短 |
| direct-scaled-action 4096env 200 iter | 修复 action scale/offset 后 | WM 较稳定，track reward 仍基本不变 | 否，预算太短 |
| clean/executed action + noise 0.1 | 200 iter | surv 从约 0.33 升到 0.38，track_lin 无改善 | 否，只能作为早期诊断 |
| stable pi4096/h32 1000 iter | `policy_update_interval=10`、actor scale 0.25、noise 0.1 | 1000 iter 中 actor 只更新约 100 次，imag reward 约 0.031，surv 约 0.35 | 否，不是公平 from-scratch baseline |
| pi interval 10 长跑 | 同上，延长至约 3000 iter | WM 仍出现 loss 突增，imag reward 下降，policy 无有效前进 | 否 |
| hold-legs wheel-only scratch 400–500 iter | 固定腿、仅轮动作 | reward 约 0.028，正向命令下 vx 仍接近 0 或反向 | 否，预算/配置不足；可用新 recipe 重做 |
| critic bootstrap 修复 | actor 梯度通过冻结 critic 输入 | actor grad 约 0.098 → 0.096，不是主要根因 | 已修复，无需重复 |

### 3.2 本阶段正式对照

| 实验 | 变化 | 训练内 reward | 固定命令 vx/wz | 结论 |
|---|---|---:|---:|---|
| E1 | old best，actor LR scale 0.5，long LR，noise 0.05 | 0.0188 | 未作为最终评测 | **负**：imag reward 升但真实 reward 降 |
| E2 | structured WM 从 BC actor 重建，WM-only 200 | 0.0236 | 未作为最终评测 | WM 有改善，但 policy 不采纳 |
| E2b | structured WM + EMA + actor LR 0.1 | 0.0177 | 未作为最终评测 | **负**：WM loss 降到 13–16，但 actor 退化 |
| E3 | old best actor + E2b WM + special commands + anchor 2.0 | 0.0250 | **0.066 / 0.169** | **正**：替代旧最佳 |
| E4 live | E3 + teacher DAgger 10 | 0.0340 | 0.171 / 0.200 | **强负** |
| E4 EMA | 同上 | 0.0340 | 0.147 / 0.200 | **强负** |
| E5 live | E3 + anchor 0.5 + no DAgger | 0.0249 | 0.062 / 0.156 | 正 |
| **E5 EMA** | 同上 | 0.0249 | **0.060 / 0.149** | **当前最佳** |
| E6 | E3 + teacher DAgger 2 | 0.0334 | 0.101 / 0.154 | **负** |
| E7 | E3 + action noise 0 | 0.0253 | 0.062 / 0.159 | 无收益，略差 |

关键结论：

- WM 变好不等于 policy 变好。
- 训练内 reward 不能用于选模。
- DAgger 权重 2 和 10 都让部署命令误差变差。
- 当前 actor history/replay 接口下，不建议把 teacher action MSE 放进正式
  actor loss。
- action noise 0 没有超过 noise 0.05。

## 4. 代码改动摘要

主要修改：

```text
source/rl_training/rl_training/supermimic/models.py
source/rl_training/rl_training/supermimic/state.py
source/rl_training/rl_training/supermimic/rewards.py
source/rl_training/rl_training/supermimic/buffer.py
source/rl_training/rl_training/supermimic/env_adapter.py
source/rl_training/rl_training/supermimic/trainer.py
source/rl_training/rl_training/supermimic/teacher.py
scripts/reinforcement_learning/supermimic/train.py
scripts/reinforcement_learning/supermimic/eval_command.py
scripts/reinforcement_learning/supermimic/reproduce_e5_recipe.sh
source/rl_training/rl_training/tasks/manager_based/locomotion/supermimic/
tests/supermimic/test_core.py
```

包含：

- structured/semi-implicit world model；
- 轮关节位置屏蔽；
- future waypoint goal；
- policy EMA；
- behavior anchor；
- teacher BC/mix/DAgger；
- critic value clamp；
- 命令采样比例；
- 固定命令 evaluator 与 MP4 录制；
- 相关 CPU 测试。

验证：

```text
docker exec isaaclab230-dev /isaac-sim/python.sh \
  -m pytest -q tests/supermimic/test_core.py

27 passed
```

`py_compile`、`bash -n` 和 `git diff --check` 均通过。

## 5. 本地未提交产物

以下大文件保留在本地，不进入 Git：

```text
checkpoints/supermimic_recipe/e3_iter1200.pt
checkpoints/supermimic_recipe/e5_no_dagger_iter1800.pt
checkpoints/supermimic_recipe/e6_dagger2_iter1800.pt

logs/supermimic/2026-12-04_recipe_e3_bestactor_structuredwm_anchor_specialcmd/
logs/supermimic/2026-12-04_recipe_e4_teacher_dagger10/
logs/supermimic/2026-12-04_recipe_e5_no_dagger_control/
logs/supermimic/2026-12-04_recipe_e6_teacher_dagger2/
logs/supermimic/2026-12-04_recipe_e7_no_action_noise/

recordings/supermimic_recipe_best/e5_ema_forward_12s_h264.mp4
recordings/supermimic_recipe_best/e5_ema_yaw_10s_h264.mp4
```

视频：

- 前向 12 s：`vx=0.5`，实测均值 `0.445 m/s`，0 摔倒。
- 偏航 10 s：`wz=0.5`，实测均值 `0.463 rad/s`，0 摔倒。

## 6. 已知问题与不应重复的探索

- GUI 黑屏与数值训练无关；headless RGB camera 可以正常生成 MP4。
- `GLFW initialization failed` 在无窗口容器中正常。
- `arm_link6/visuals` unresolved reference 没有阻断当前 physics/policy/evaluator。
- H85 真实环境关闭了 `upward`，但 WM reward 仍使用 `upward=0.08`；
  这是明确的 reward mismatch，下一步应修正。
- `feet_contact_without_cmd` 在低命令时奖励 `first_contact` 次数，可能诱导
  抬腿/触地周期；`vx=0.5` 的严格门控不直接触发它，因此不能用它单独解释
  0.5 m/s 时的抬腿。抬腿问题暂不作为当前最高优先级。
- 不要再通过提高 teacher 权重、扩大 DAgger、增加 behavior anchor 来解决
  from-scratch 问题。

## 7. 下一阶段优先级

当前主问题已经改变：

> 不用 PPO actor、BC actor、已有 SuperMimic actor 或在线 teacher，只给
> `[vx, vy, wz]` command goal，能否从零训练出稳定 velocity policy？

下一阶段详细 prompt：

```text
docs/supermimic_next_session_prompt_2026-12-05_zh.md
```

详细实验记录：

```text
docs/supermimic_recipe_research_2026-12-04_zh.md
docs/supermimic_recipe_results_2026-12-04.csv
docs/supermimic_open_source_reproduction_zh.md
```
