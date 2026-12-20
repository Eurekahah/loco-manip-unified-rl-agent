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


## 2026-12-17 RewardFix 与 CriticPriv 启动记录

任务前缀为 `History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-`，后缀分别为 `RewardFix-v0`、`RewardFix-CriticPriv-v0` 和 `RewardFix-CriticPriv-play-v0`。
远程必须使用当前工作树的 source/rl_training 和 rsl_rl 作为 PYTHONPATH。训练使用 train.py --headless --task <完整任务名> --seed 42 --num_envs 4096 --resume --reset_iteration --checkpoint <基线绝对路径> --max_iterations 2000 --run_name h85A_4096（B 使用 h85B_4096）。
两个任务均使用全新优化器。首轮前 actor 逐元素一致，critic 用双精度容差 1e-10 比较，输入分别为 140 和 336。64 环境各运行 15 轮，最后 10 轮中位数 1.215 和 1.330 秒，增加 9.5%。保留 17×11 扫描。

### 12 月 17 日双机运行更新

17:41 起两臂在独立 RTX 3090 上并行，635 的串行队列已取消，A 进程继续运行。

| 组别 | SSH 端口 | /root/autodl-tmp 下的目录 | 日志 |
| --- | --- | --- | --- |
| RewardFix | 635 | loco-manip-h85d435-retrain-v2 | /tmp/h85A4096.log |
| CriticPriv | 381 | loco-manip-h85d435-critic381 | /tmp/h85B4096.log |

381 复用本机 retrain-v2 的机器人资产，训练代码和 H85D435 资产共 455 个文件与 635 哈希一致，基线权重另行校验一致。两机使用各自目录设置 PYTHONPATH。381 重新通过命令采样和 16 环境两轮测试。开销对比优先使用 635 同机短测，双机步时也受主机负载影响。

## 2026-12-17 双机完训与标准楼梯判定

两臂均完成 2000 轮，最终权重为 model_1999.pt。下表路径相对于各机 logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_hybrid/。按标准上楼梯终止数最少、爬升最高、位移最大的顺序筛选。

| 组别 | 最佳诊断权重 | 标准 up-mid 水平位移 / 爬升 (m) | 末 100 轮平均 value loss | 末 100 轮平均秒数 |
| --- | --- | --- | --- | --- |
| A | 2026-12-17_17-29-11_h85A_4096/model_1999.pt | 0.771 / +0.086 | 0.01702 | 3.926 |
| B | 2026-12-17_17-41-08_h85B_4096/model_1000.pt | 0.824 / +0.087 | 0.00984 | 4.069 |

两组标准上楼梯均零终止，但距离与爬升均未达标。维持默认部署模型，结束本轮训练。B 末段价值损失低约 42%，同机短测开销约 9.5%，保留为训练选项，actor 保持盲策略。单种子下两组最佳爬升相差不足 1 mm，无法据此认定跨阶能力改善。下一轮只调整训练上楼梯的 riser 高度范围以匹配标准任务。详见 docs/review/h85d435_hybrid_stairs_eval_zh.md。

## 2026-12-17 21:44 从零初始化对照

继续使用双机 RewardFix 和 RewardFix-CriticPriv，分别指定 --run_name scratch17A 和 --run_name scratch17B。两组 train.py 均使用 --hybrid_scratch --seed 42 --num_envs 4096 --max_iterations 6000 --headless，不加载任何权重或优化器。初始化共享参数哈希相同，B 的 196 个额外输入权重列为零。噪声标准差 0.15，初始地形等级统一为 0，扰动从 0.20 起步。按原 20 列比例分配地形，所有类别共同更新同一策略，各环境独立升降级。相对续训同时改变起点、噪声、课程及训练预算，不能单独归因于其中一项。

日志位于各机 /tmp/scratch17A.log 和 /tmp/scratch17B.log。计划评测 1500、3000、4500、5999，使用 Hybrid pyramid_stairs_inv、标准 up-mid 和 down-mid，并复核正对首阶及非楼梯八档结果。

## 2026-12-18 从零训练验收

**停止本轮训练，维持原部署候选。** 两臂各 6000 轮，上楼课程平均等级在每轮日志中均为 0。四档标准上楼共 128 次环境测试，无一次爬升达到 5 cm。上轮续训最佳 A、B 的平均爬升为 8.6 和 8.7 cm，本次从零训练均未复现。B 的末段价值损失略高，未显示额外 critic 观测能突破首阶。保留实现供研究，不作为默认配置。

635 的 A 与 381 的 B 权重位于各自 logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_hybrid/2026-12-17_21-44-37_scratch17A 或 scratch17B 目录，最终权重 model_5999.pt。按标准上楼终止最少、爬升最高、水平位移最大依次筛选，均选到 model_3000.pt，仅供诊断。与上轮相比，初始化、探索噪声、课程起点及预算同时改变，不能单独归因于随机初始化。建议下一轮先固定单阶，逐档测量首阶通过率，再检验受阻后的卸载和抬轮奖励。详表见 docs/review/h85d435_hybrid_stairs_eval_zh.md。
