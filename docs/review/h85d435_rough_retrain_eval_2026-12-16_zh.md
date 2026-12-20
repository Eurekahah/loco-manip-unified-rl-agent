# H85D435 Rough Retrain 评测摘要

日期：2026-12-16

## 训练结果

Main continuation：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-15_22-12-04_remote_main_cont_from1300_5700/model_5699.pt
```

Hard：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
2026-12-15_22-23-14_remote_hard_from_main100_4000/model_3999.pt
```

最终训练日志：

- Main 各地形 rolling fall rate 均为 `0`；
- Hard 除 boxes 外均为 `0`，boxes rolling fall rate 为 `0.78%`；
- Main 最终 mean reward 约 `56.3`；
- Hard 最终 mean reward 约 `47.0`。

## 固定命令口径

- 12 env、250 steps、warmup 50、seed 42、无 push、固定机械臂；
- 5D 命令：zero、`±vx`、`±vy`、`±wz`、mixed 5D；
- mixed 5D：`[0.5, 0.2, 0.3, 0.40, -0.1]`；
- 地形：flat、random rough、up slope、down slope、boxes。

## Mixed 5D 对比

单位为 `error_vel_xy / error_vel_yaw`，即 `m/s / rad/s`。

| 地形 | New Main | Old Main | New Hard | Old Hard |
|---|---:|---:|---:|---:|
| Flat | `0.0444 / 0.0895` | `0.0457 / 0.1721` | `0.0521 / 0.1020` | `0.0558 / 0.2946` |
| Random rough | `0.0848 / 0.1250` | `0.0674 / 0.2381` | `0.0841 / 0.1445` | `0.0794 / 0.3159` |
| Up slope | `0.0716 / 0.0984` | `0.0645 / 0.2048` | `0.1003 / 0.1058` | `0.0799 / 0.3512` |
| Down slope | `0.0589 / 0.1214` | `0.0689 / 0.2944` | `0.0843 / 0.1371` | `0.0868 / 0.3258` |
| Boxes | `0.2461 / 0.1915` | `0.1465 / 0.3398` | `0.2742 / 0.2044` | `0.1920 / 0.4538` |

## 结论

1. 新 Main/Hard 的 yaw 跟踪显著改善，误差普遍下降约 `44%-70%`。
2. 新 Main 的 height/pitch 误差明显小于旧 Main。
3. 新 Main 在 random rough 和 boxes 上的 mixed xy 误差分别增加约 `26%` 和 `68%`；
   因此未满足“全面替代旧 Main”的 xy 跟踪门槛。
4. 新 Hard 在 up slope 和 boxes 上的 mixed xy 误差分别增加约 `25%` 和 `43%`；
   同样不建议直接替代旧 Hard。
5. 新模型稳定性更好，boxes 固定命令测试窗口内没有终止；训练日志 boxes rolling
   fall rate 为 `0.78%`。

建议：

- 默认通用 rough 部署继续使用旧 Main `model_9999.pt`；
- 新 Main `model_5699.pt` 作为 yaw/body-pose 优先的候选；
- 新 Hard `model_3999.pt` 作为高难地形稳定性和姿态候选；
- 若下一轮继续优化，应优先降低 rough/boxes 的 mixed xy 跟踪误差，而不是继续提高
  yaw 奖励。

## 地形录像

三模型五类地形 MP4 已保存在：

```text
logs/eval/rough_retrain/videos_remote/easy/<terrain>.mp4
logs/eval/rough_retrain/videos_remote/main/<terrain>.mp4
logs/eval/rough_retrain/videos_remote/hard/<terrain>.mp4
```

抽帧总览：

```text
logs/eval/rough_retrain/frames_remote/easy_terrains_montage.png
logs/eval/rough_retrain/frames_remote/main_terrains_montage.png
logs/eval/rough_retrain/frames_remote/hard_terrains_montage.png
```

所有视频均为 1280x720、299 帧，抽帧确认 flat、rough、上坡、下坡和 boxes
地形与模型对应正确。
