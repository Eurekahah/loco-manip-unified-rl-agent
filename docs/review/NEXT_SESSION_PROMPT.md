# 下个 Session 开工 Prompt：H85D435 楼梯奖励解绑与 Critic 特权观测

> 直接把本文件整段作为下个 session 的起始 prompt。

继续 `AS2W-PiperX-HeadMount-H85D435` 的盲策略统一多地形训练。当前不是推倒重来，
而是解决两个已经定位的问题：

1. 楼梯上仍启用 body height/pitch/roll tracking 奖励，可能压制正常俯仰和跨阶；
2. critic 已含 `base_lin_vel`，但缺少高度、地形相对高度和轮地接触特权信息。

先完整阅读：

```text
docs/review/h85d435_critic_privileged_experiment_plan_zh.md
docs/review/h85d435_hybrid_stairs_eval_zh.md
docs/as2w_piperx_h85d435_rough_training_zh.md
docs/as2w_piperx_low_level_rl_handoff_zh.md
```

## 1. 环境和仓库

```text
本地仓库：D:\nvidia-isaac-sim\loco-manip-unified-rl-agent
Isaac Lab：D:\nvidia-isaac-sim\IsaacLab-5.1.0
Python：C:\Users\autolab\miniconda3\envs\env_isaac_lab\python.exe
Shell：PowerShell
时区：Asia/Shanghai
```

必须使用 PowerShell，不要使用 bash/WSL。开始前运行：

```powershell
git status --short
git log -5 --oneline
```

当前分支基线提交应为 `01b283b feat(teleop): add H85D435 multi-model launcher`。
不要回滚不属于本 session 的修改。

远程 635：

```text
host: root@10.60.144.11
port: 635
worktree: /root/autodl-tmp/loco-manip-h85d435-retrain-v2
conda: /root/miniconda3/envs/env_isaaclab
```

凭据从用户已提供的 SSH 信息获取，不要写入仓库、日志或 commit。

## 2. 当前已知事实

基线 checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_hybrid/
  2026-12-16_21-38-41_remote_hybrid_stairs_resetfix_noboxes_6000/model_5999.pt
```

当前结果：

- 非楼梯 5D 跟踪稳定、无终止；
- Hybrid 自身较缓楼梯：`1.312 m / +0.142 m`；
- 标准 up-mid：`0.076 m / -0.016 m`；
- 尚未达到统一候选门槛 `>2.5 m / >0.4 m`。

当前网络：

```text
policy=83, history=70 x 10, privileged=54, action=16
critic=140 = clean policy 83 + base_lin_vel 3 + privileged 54
```

不要误判：

- actor 不是单帧，已经有 TCN history encoder；
- critic 已经有 `base_lin_vel` 和 `base_ang_vel`；
- 真正缺的是高度扫描、地形相对高度、四轮接触和法向力；
- current history 不含命令，但本轮不要修改 10x70 history；
- `feet_air_time_capped` 当前缺少 `min=0.0`，这是明确的奖励实现错误。

## 3. 本轮目标

按计划实现两个严格隔离的训练 arm：

### Arm A：RewardFix

1. `feet_air_time_capped` 改为 `clamp(..., min=0.0, max=max_bonus)`；
2. 只在 `pyramid_stairs` / `pyramid_stairs_inv` 上关闭：
   `body_height_tracking`、`body_pitch_tracking`、`body_roll_tracking`；
3. 其他地形和其他奖励不变；
4. actor、history、privileged、critic 和部署布局全部不变。

### Arm B：RewardFix + CriticPriv

在 Arm A 基础上只给 critic 增加：

1. `terrain_relative_height` 1 维；
2. 四轮接触标志 4 维；
3. 四轮法向力 4 维；
4. 本地 yaw 对齐高度扫描：
   - 首选 1.6 m x 1.0 m @ 0.10 m，17 x 11 = 187 维；
   - 若使训练步时比 Arm A 增加超过 25%，改用 1.2 m x 0.8 m @ 0.10 m，
     13 x 9 = 117 维。

必须使用独立 `critic_extra` 观测组：

```python
obs_groups["critic"] = ["critic", "privileged", "critic_extra"]
```

禁止：

- `height_scan` 进入 policy、history、privileged；
- 重复添加 `base_lin_vel`；
- 修改 privileged 教师目标或 teacher reconstruction；
- 修改 actor、history encoder、楼梯 vx、地形比例、boxes 状态；
- 同时修改 10 帧窗口或把命令加入 history。

## 4. Warm-start 要求

Arm A 网络 shape 不变，可从基线 checkpoint 加载并开新 run。

Arm B 只扩充 critic 第一层。必须显式迁移：

1. 加载 actor、history encoder、privileged encoder、teacher decoder；
2. 新建 `[512, 140 + N]` 的 critic 第一层；
3. 原 `[512, 140]` 权重复制到前 140 列；
4. 新增 N 列初始化为 0；
5. 其余 critic 层原样加载；
6. optimizer 用新 run 的 fresh optimizer，不恢复旧 optimizer state。

在首次参数更新前，新 critic 对旧 140 维输入的输出应和原 critic 完全一致。
新增列没有梯度更新前，actor 输出必须与旧 checkpoint 逐元素一致。

## 5. 需要新增或修改的任务

建议注册两个新任务和一个 play 任务，避免污染现有 Hybrid 基线：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-RewardFix-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-RewardFix-CriticPriv-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-RewardFix-CriticPriv-play-v0
```

先检查现有命名和 `__init__.py`，不要复制整套配置；通过继承现有
`AS2WPiperXH85D435RoughRetrainHybridStairsEnvCfg` 和 runner 实现最小差异。

任务名可微调，但必须在实现后记录到文档和训练命令中。

## 6. 必须做的验证

按以下顺序，不要跳过：

1. `py_compile` 和相关 pytest；
2. 新增 layout probe：打印 `policy/history/privileged/critic/critic_extra/action` 维度；
3. 断言 Arm A/B：
   - policy 83；
   - history 10 x 70；
   - privileged 54；
   - action 16；
4. Arm B critic 维度 = 原 140 + 新增 N；
5. actor 输出一致性测试：同 policy/history 下新模型与旧模型逐元素一致；
6. critic zero-expand 迁移测试；
7. 地形 mask 单元测试：楼梯返回 0 mask，其他地形保持原 reward；
8. `feet_air_time_capped` 单元测试：不足 threshold 时不得产生负值；
9. 命令采样探针：楼梯仍 100% 纯 vx，其他地形仍是 5D 分层采样；
10. 16 env、2 iteration smoke；
11. 64 env 短测 iteration time，确认 height scan 开销；
12. 确认 actor-only 部署导出布局不变。

## 7. 正式训练

Arm A 和 Arm B 串行运行，不要并发抢 GPU。两臂使用相同：

```text
num_envs: 4096
seed: 42
iterations: 2000
learning_rate: 8.0e-5
start checkpoint: Hybrid Reset-Fix model_5999.pt
new runs with reset iteration
```

每个 arm 预计约 `2.0-2.3 h`。启动前先把本地修改通过明确文件列表同步到远程
worktree；不要整仓库覆盖，不要覆盖远程 logs。

启动后在预计完成时间后设置一次性 heartbeat，同时每 30-60 分钟读取：

- iteration、iteration time、显存；
- 各 terrain level 和 rolling fall rate；
- 楼梯 progress-fail、velocity stall、termination；
- `Loss/value`（若能低成本记录 explained variance，则同时记录）。

出现 NaN、actor 布局变化、显存异常或 iteration time 超过 Arm A 30%，立即停止并诊断。

## 8. 评测和判定

沿用现有口径：16 env、600 steps、warmup 100、seed 42、`vx=0.3 m/s`、无 push。

每个 arm 至少评测 checkpoint `500 / 1000 / 1500 / 2000`：

1. Hybrid 自身楼梯 up；
2. 标准 up-mid；
3. 标准 down-mid；
4. 最佳 checkpoint 再测 flat、random rough、up slope、down slope 的 8 档 5D。

最终规则：

- Arm A 标准 up-mid `>2.5 m`、z gain `>0.4 m`、无终止，且非楼梯 5D 无明显退化：
  说明楼梯 body tracking 奖励是主因。
- Arm B 比 Arm A value 更好或更早达标、终止更低、开销可接受：
  保留 critic 特权观测，但仍不能把高度图放入 actor。
- Arm B 无收益或开销超过 25%：
  不引入 height scan。
- 两臂都不达标：
  不继续长训；保存失败视频和日志，下一轮只选一个变量：
  匹配楼梯 riser 高度、`feet_air_time` 地形门控、或独立评估带命令的 history。

## 9. 交付物

- RewardFix 与 CriticPriv 两个新任务及 runner；
- critic `critic_extra` 观测、height scanner 和 zero-expand 迁移逻辑；
- 相关单元测试、layout probe、采样探针；
- Arm A/B 训练日志与对照表；
- 楼梯和非楼梯固定命令评测；
- 若达标，录制标准 up-mid 成功视频；若失败，录制标准 up-mid 诊断视频；
- 更新 `docs/review/h85d435_critic_privileged_experiment_plan_zh.md`、
  `docs/as2w_piperx_h85d435_model_registry_zh.md` 和相关评测文档；
- 给出是否保留 critic 特权观测、是否替换默认部署候选的明确结论。
