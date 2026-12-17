# H85D435 Hybrid Stairs 评测与诊断

日期：2026-12-16

## 模型

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_hybrid/
2026-12-16_18-24-50_remote_hybrid_stairs_fix_2000/model_1999.pt
```

远程训练日志：`logs/remote/hybrid_stairs_fix_635.log`

## 采样验证

`probe_terrain_command_sampling.py` 通过：

- `pyramid_stairs` / `pyramid_stairs_inv`：`vx=1.000`，其余命令为 0；
- 其他五类地形：保持约 `10/10/10/10/60` 的 5D 分层采样；
- 楼梯上的 body pose 固定为默认高度与零 pitch/roll；
- 楼梯上的 EE 目标固定在当前位姿。

## 非楼梯 5D mixed 结果

16 env、250 steps、warmup 50、seed 42、无 push、固定机械臂。
表中为 `error_vel_xy / error_vel_yaw`。

| 地形 | Hybrid Fix | Old Hard |
|---|---:|---:|
| Flat | `0.0558 / 0.1149` | `0.0521 / 0.1020` |
| Random rough | `0.0999 / 0.1536` | `0.0841 / 0.1445` |
| Up slope | `0.1020 / 0.1448` | `0.1003 / 0.1058` |
| Down slope | `0.0970 / 0.1967` | `0.0843 / 0.1371` |
| Boxes | `0.2715 / 0.2876` | `0.2742 / 0.2044` |

五类地形全部 8 档固定命令测试窗口内均无终止；height/pitch 未出现塌陷。
但相对 Old Hard，Hybrid Fix 的 yaw 误差在多数地形上有所上升。

## 楼梯前进能力

16 env、600 steps、warmup 100、seed 42、`vx=0.3 m/s`、Up/Down-mid。

| 模型与场景 | 前进距离 | Root Z gain | 前/后轮接触率 | Min Fz | Penetration | 终止 |
|---|---:|---:|---:|---:|---:|---:|
| 专用楼梯模型 Up-mid | `3.10 m` | `+0.522 m` | `0.542 / 0.759` | `-5.4 N` | `0` | `0` |
| Hybrid 首轮 Up-mid | `0.352 m` | `+0.031 m` | `0.884 / 0.918` | `-27.0 N` | `0` | `0` |
| Hybrid Fix Up-mid | `0.133 m` | `+0.010 m` | `0.971 / 0.971` | `-8.4 N` | `0` | `0` |
| 专用楼梯模型 Down-mid | `3.46 m` | `-0.497 m` | `0.807 / 0.540` | `≈0 N` | `0` | `0` |
| Hybrid Fix Down-mid | `3.161 m` | `-0.503 m` | `0.663 / 0.829` | `≈0 N` | `0` | `0` |

上楼梯速度扫描（Hybrid Fix）：

| 命令 `vx` | 前进距离 | Root Z gain |
|---:|---:|---:|
| `0.2 m/s` | `0.003 m` | `0.000 m` |
| `0.3 m/s` | `0.013 m` | `-0.001 m` |
| `0.4 m/s` | `0.517 m` | `+0.052 m` |

## 诊断结论

1. Hybrid Fix 已经能正常完成下楼梯，且非楼梯 5D 命令没有稳定性问题。
2. 上楼梯能力没有恢复，反而从首轮 `0.352 m` 降到 `0.133 m`。
3. 低速度 `0.2-0.3 m/s` 几乎原地受阻，`0.4 m/s` 也只能上约 0.05 m。
4. 四轮接触率很高且无穿地/倾倒，说明不是失稳，而是楼梯推进/跨阶能力不足。
5. 根因更可能是从 Old Hard `model_3999` 热启动导致楼梯协调能力缺失，
   单纯锁姿态和缩短 EE 目标并未解决。

诊断视频：

```text
logs/eval/hybrid_stairs/diagnostic_up_stairs_vx03.mp4
```

## 下一轮修复建议

不建议继续在该 checkpoint 上长训。下一轮应：

1. 从专用楼梯模型 `model_3000.pt` 热启动，而不是从 Old Hard；
2. 先用较高楼梯比例（例如 50% stairs）并保持楼梯纯 vx、固定姿态和固定 EE；
3. 逐步加入 rough/slope/boxes，并把非楼梯 5D 比例从低到高恢复；
4. 先通过上楼梯 `vx=0.3 m/s`、前进≥2.5 m 的门槛，再扩展多地形训练；
5. 若必须从 Hard 出发，加入楼梯专家蒸馏/回放约束，防止楼梯协调能力遗忘。

## Reset / 课程修正版（2026-12-16）

根据首轮失败诊断，重新调整训练配置：

- reset 的 `x/y` 恢复为 `(0, 0)`，roll/pitch 收窄到 `±0.05`，避免在
  `1.5 m` 楼梯平台边缘出生；
- 取消固定 level 6，所有环境从 `0-4` 随机初始地形等级开始；
- 移除 boxes，保留 40% 楼梯占比；
- 地形比例调整为 `15% flat + 25% rough + 10% up slope + 10% down slope
  + 20% up stairs + 20% down stairs`；
- 继续从 Old Hard `model_3999.pt` 热启动，不使用专用楼梯 checkpoint。

关于“没摔倒但卡住”的课程逻辑：

- `stair_terrain_levels_fall_gated` 除摔倒降级外，已有 progress-fail 降级；
- 理论距离 `required = ||cmd_xy|| * max_episode_length_s`；
- 若 `required > 0.2 m` 且实际位移小于
  `min(required * 0.25, 1.0 m)`，则降低该环境地形等级；
- 对 `vx=0.3 m/s`、20 秒回合，降级阈值是 `1.0 m`；
- 上一轮结束后上楼梯等级约 `3.83`，其他地形约 `6`，说明该降级逻辑确实生效。

新训练：

```text
host: 635
pid: 53089
iterations: 6000
num_envs: 4096
seed: 42
log: logs/remote/hybrid_stairs_resetfix_noboxes_635.log
```

启动后初期 mean terrain level 约 `1.93`，速度约 `3.5-3.7 s/iteration`。

### Reset-Fix 最终结果（2026-12-17）

最终 checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_hybrid/
2026-12-16_21-38-41_remote_hybrid_stairs_resetfix_noboxes_6000/model_5999.pt
```

最终训练日志：

- mean reward 约 `52.0`；
- mean terrain level `5.80`；
- flat `5.91`、rough `5.83`、up slope `5.75`、down slope `6.20`、
  up stairs `5.15`、down stairs `6.16`；
- up stairs rolling fall rate `1.34%`，其余地形 `0-0.39%`。

采样探针：boxes 已移除，六类地形存在；上下楼梯 100% 纯 `vx`，其余四类保持 5D。

非楼梯 5D mixed 结果（16 env、250 steps、seed 42、无 push、静态机械臂）：

| 地形 | `error_vel_xy` | `error_vel_yaw` | 最大 height / pitch 误差 | 终止 |
|---|---:|---:|---:|---:|
| Flat | `0.0537` | `0.0862` | `0.0221 m / 0.0111 rad` | `0` |
| Random rough | `0.0863` | `0.1202` | `0.0191 m / 0.0151 rad` | `0` |
| Up slope | `0.0745` | `0.0891` | `0.0178 m / 0.0191 rad` | `0` |
| Down slope | `0.0808` | `0.1085` | `0.0209 m / 0.0400 rad` | `0` |

楼梯前进能力（16 env、600 steps、warmup 100、seed 42、无 push）：

| 场景 | 前进距离 | Root Z gain | 前/后轮接触率 | Min Fz | Penetration | 终止 |
|---|---:|---:|---:|---:|---:|---:|
| 标准 up-mid（riser 0.04-0.12） | `0.076 m` | `-0.016 m` | `0.995 / 0.909` | `≈0 N` | `0` | `0` |
| Hybrid 自身楼梯几何 up | `1.312 m` | `+0.142 m` | `0.894 / 0.891` | `0 N` | `0` | `0` |
| 标准 down-mid（riser 0.04-0.10） | `1.761 m` | `-0.341 m` | `0.795 / 0.938` | `≈0 N` | `0` | `0` |

诊断：

- reset 与课程修正有效：在自身较缓的楼梯几何上，上楼梯从失败版的
  `0.133 m` 前进、`+0.010 m` 爬升，提升到 `1.312 m / +0.142 m`，开始真实跨阶；
- 但仍未达到统一候选门槛（`>2.5 m / >0.4 m`），且换到标准更陡的 up-mid 后仍会卡在
  台阶前；
- 标准 down-mid 可下降 `0.341 m`，但比专用楼梯模型的 `-0.497 m` 弱；
- 非楼梯 5D 跟踪稳定、无终止，且比 Old Hard 的 yaw 跟踪更好。

失败诊断视频：

```text
logs/eval/hybrid_stairs/resetfix_diagnostic_up_stairs_vx03.mp4
```

结论：Reset-Fix 已证明 reset/课程方向正确，但当前 checkpoint 仍不能作为统一
多地形+楼梯候选。下一步优先处理楼梯上的额外 body tracking 奖励约束（标准楼梯
需要允许俯仰），再考虑匹配楼梯 riser 高度或提高探索噪声；不建议直接继续长训。
