# H85D435 下一轮实验计划：楼梯奖励解绑与 Critic 特权观测

日期：2026-12-17

## 1. 基线

当前统一多地形候选基线为 Hybrid Reset-Fix：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_hybrid/
  2026-12-16_21-38-41_remote_hybrid_stairs_resetfix_noboxes_6000/model_5999.pt
```

固定评测结果：

| 场景 | 前进距离 | Root Z gain | 终止 |
|---|---:|---:|---:|
| 标准 up-mid | `0.076 m` | `-0.016 m` | `0` |
| Hybrid 自身较缓楼梯 | `1.312 m` | `+0.142 m` | `0` |
| 标准 down-mid | `1.761 m` | `-0.341 m` | `0` |

非楼梯四类地形的 5D 跟踪稳定、无终止，但目前仍不能作为统一多地形+楼梯候选。

当前网络输入：

```text
policy      83   = 本体当前单帧
history     700  = 70 x 10 帧
privileged  54   = 质量、质心、摩擦、增益等域随机化参数
critic      140  = clean policy 83 + base_lin_vel 3 + privileged 54
action      16
```

已确认：

- actor 已带 TCN history encoder，不是单帧策略；
- critic 已包含 `base_lin_vel` 和 `base_ang_vel`，无需重复添加；
- critic 缺少高度扫描、机身相对局部地面高度和四轮接触/法向力；
- 70 维 history 帧不含速度命令、EE 命令和机身姿态命令；
- 当前 `feet_air_time_capped` 的 `torch.clamp` 缺少 `min=0.0`；
- 楼梯上仍启用了 `body_height_tracking`、`body_pitch_tracking`、`body_roll_tracking`，
  而楼梯命令把姿态固定为默认平姿，可能压制标准楼梯所需的俯仰。

## 2. 假设

1. **H1**：楼梯上的刚体姿态跟踪奖励是当前标准楼梯推进不足的主要原因。
   当楼梯命令已经固定 body pose 时，再对楼梯奖励“始终平姿”会阻止轮足跨阶。
2. **H2**：给 critic 增加训练期特权观测，可降低盲策略的 value 方差、提高楼梯样本效率；
   因为 critic 不部署，actor 仍保持严格盲输入。

## 3. 实验矩阵

所有正式训练使用：

```text
num_envs: 4096
seed: 42
iterations: 2000 per arm
learning_rate: 8.0e-5
initial checkpoint: Hybrid Reset-Fix model_5999.pt
resume mode: 新 run + reset iteration；不中途续训同一 run
```

### Arm A：RewardFix

只修正奖励，不改任何网络输入：

1. 在 `pyramid_stairs` 和 `pyramid_stairs_inv` 上关闭：
   - `body_height_tracking`
   - `body_pitch_tracking`
   - `body_roll_tracking`
2. 非楼梯地形保持这些 body tracking 奖励不变。
3. 修正 `feet_air_time_capped`：

```python
bonus = torch.clamp(last_air_time - threshold, min=0.0, max=max_bonus)
```

4. actor、history、privileged、critic、命令采样、地形比例、reset 和 seed 全部不变。

### Arm B：RewardFix + CriticPriv

在 Arm A 基础上，只给 critic 追加以下特权输入：

1. `terrain_relative_height`：root 高度减去局部有效射线地面高度，1 维；
2. 四轮接触标志，4 维；
3. 四轮法向力，4 维，按 O(1) 缩放并 clip；
4. 本地 yaw 对齐高度扫描，高度按 O(1) 缩放，无效射线填固定值：
   - 首选 `1.6 m x 1.0 m @ 0.10 m`，17 x 11 = 187 维；
   - 如果 training iteration 开销超过 Arm A 25%，降到 `1.2 m x 0.8 m @ 0.10 m`，
     13 x 9 = 117 维。

实现约束：

- 新增独立的 `critic_extra` 观测组，不修改现有 `critic` 和 `privileged` 组；
- `obs_groups["critic"] = ["critic", "privileged", "critic_extra"]`；
- `height_scan` 不进入 policy、history 或 privileged；
- `base_lin_vel` 保留原位置，不重复添加；
- 当前不把命令加入 history，不改 10 帧窗口，不改 privileged 教师目标。

### Warm-start 规则

Arm B 的 critic 输入维度增加，但不能随机重置整个 critic：

1. actor、history encoder、privileged encoder、教师 decoder 全部按原 shape 加载；
2. 新建 critic 第一层为 `[512, 140 + N]`；
3. 将旧 `[512, 140]` 列复制到前 140 列；
4. 新增的 N 列初始化为 0；
5. 其余 critic 层原样加载；
6. optimizer 不强行恢复旧状态，使用新 run 的 fresh optimizer。

这样在首次参数更新前，新 critic 在旧输入子空间上的输出与旧 critic 严格相同。

## 4. 验证顺序

1. 静态编译和相关单元测试；
2. 新增/扩展 layout probe，打印四组观测和 critic 总维度；
3. 断言 Arm A/B 的 `policy=83`、`history=700`、`privileged=54`、`action=16`
   与基线完全一致；
4. 对 Arm B 做同状态、同 history 的 actor 输出逐元素一致性测试；
5. 做 critic zero-expand 迁移单元测试：新增列未更新前 value 与旧 critic 完全一致；
6. 运行命令采样探针，确认楼梯仍 100% 纯 vx，非楼梯仍是 5D 分层采样；
7. 16 env、2 iteration smoke；
8. 分别测 64 env 的 iteration time，确认 height scan 开销；
9. 确认无 NaN、无 shape mismatch、无 actor/export 布局变化后再启动正式训练。

## 5. 训练与检查

两个 arm 串行运行，不抢同一张 GPU。预计每个 arm：

```text
2000 iterations x 3.5-4.0 s/iter ~= 2.0-2.3 h
```

训练时至少记录：

- `Iteration time`、显存、NaN；
- total reward；
- 各 terrain type 的 mean terrain level 和 rolling fall rate；
- 上楼梯 progress-fail、velocity stall、termination；
- `Loss/value`，若训练器可低成本提供，则记录 explained variance；
- Arm B 的 height scan 开销比例。

启动后在预计完成时间后 20-30 分钟设置一次性 heartbeat。若日志出现 NaN、吞吐下降超过
30% 或 actor/export 布局变化，立即停止并诊断。

## 6. 评测

按现有统一口径：

```text
16 env、600 steps、warmup 100、seed 42、vx=0.3 m/s、无 push
```

至少评测：

1. Hybrid 自身楼梯几何 up；
2. 标准 up-mid；
3. 标准 down-mid；
4. flat、random rough、up slope、down slope 的 8 档 5D。

每个 arm 在 `500 / 1000 / 1500 / 2000` checkpoint 检查楼梯前进和 z gain；
非楼梯 5D 可只测最佳 checkpoint，避免无谓渲染和仿真。

记录：

- 前进距离、root z gain；
- 终止、前后轮接触率、min Fz、penetration；
- `error_vel_xy`、`error_vel_yaw`、body height/pitch；
- EE 位置/姿态误差（若沿用现有探针）。

## 7. 判定规则

1. **Arm A 达标**：标准 up-mid `>2.5 m`、z gain `>0.4 m`、无终止，
   且非楼梯 5D 无明显退化。说明楼梯 body tracking 是主要阻塞。
2. **Arm B 优于 Arm A**：在同样无 actor 泄漏的前提下，value loss / explained variance
   更好，或更早达到楼梯门槛、摔倒更低、迭代开销可接受。满足则保留 critic 特权输入。
3. **Arm B 无收益**：如果任务表现和 value 指标均无改善，或开销超过 25%，
   则不引入 height scan，只保留 reward fix。
4. **两者都不达标**：不要继续长训或盲目扩大 critic。读取失败帧和日志，下一轮只做一个变量：
   - 匹配楼梯 riser 高度与课程；
   - `feet_air_time` 的地形/转向门控；
   - 或重新评估 history 加入命令的独立模型。

## 8. 非目标

本轮不做：

- 不让 actor 看高度图或基座线速度；
- 不把 height scan 塞进 privileged 教师重建目标；
- 不把 history 从 70 改为 83 维；
- 不改变楼梯 vx 0.2-0.4 m/s；
- 不恢复 boxes；
- 不在同一轮同时修改奖励、历史窗口、学习率和噪声上限。
