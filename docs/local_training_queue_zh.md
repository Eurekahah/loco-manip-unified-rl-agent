# 本机训练队列与健康监控

远程 GPU 主机不可用后，训练改为本机 RTX A4000 16 GB 顺序执行。

## 队列内容

| 顺序 | 任务 | run_name | 迭代 |
|---|---|---|---|
| 1 | `History-Adaptation-AS2W-PiperX-HeadMount-v0` | `local_headmount_rigid_20k` | 20000 |
| 2 | `History-Adaptation-AS2W-PiperX-HeadMount-Flex-v0` | `local_headmount_flex_20k` | 20000 |
| 3 | `History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-v0` | `local_headmount_h85d435_attitude_20k` | 20000 |

H85D435 多地形无楼梯训练在楼梯模型之后追加：

| 顺序 | 队列 key | 任务 | 迭代 |
|---|---|---|---|
| 4 | `h85d435_rough_rehab` | `History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Easy-v0` | 1000 |
| 5 | `h85d435_rough_main` | `History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-v0` | 10000 |
| 6 | `h85d435_rough_hard` | `History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-v0` | 4000 |

三段训练从楼梯最佳 `model_3000.pt` 热启动，机械臂 IK 目标作为扰动，
不增加 `ee_position_tracking` / `ee_orientation_tracking` 奖励。

原版 `History-Adaptation-AS2W-PiperX-v0` 本机已有完整 20k 结果
（`logs/rsl_rl/history_anchor_as2w_piperx/2026-11-26_21-45-28_remote4096_20k/model_19999.pt`），
所以不重复排队。

H85D435 姿态微调从 HeadMount 的 `model_19999.pt` 热启动，使用
`--resume --reset_iteration --checkpoint <绝对路径>`，因此新 run 从第 0 次迭代
开始，旧 run 的 checkpoint 不会被覆盖。该任务的 `vx` 固定为 `[-1, 1] m/s`；
机身 height 先固定在默认站高、25k 步后放开，机身 pitch 先为 0、50k 步后放开，
机身 roll 全程为 0；末端姿态仍使用原来的三阶段 EE 课程，且移除了 `upward`
奖励。

单独启动该任务：

```powershell
C:\Users\autolab\miniconda3\python.exe scripts\tools\run_local_training_queue.py `
  --tasks h85d435_attitude --num-envs 4096 --iterations 20000 --seed 42
```

## 为什么用 4096 环境

本机实测（刚性版，3 迭代基准）：

| num_envs | 稳态 iter time | 吞吐 | 显存峰值 |
|---|---|---|---|
| 1024 | ~5.0 s | 4803 steps/s | - |
| 2048 | ~5.3 s | 9234 steps/s | 4.8 GB |
| 4096 | ~5.95 s | ~16k steps/s | 6.1 GB |

4096 与原版配置一致，且 16 GB 显存有充足余量，因此队列使用 4096。

## 实测与预估

正式训练前 13 迭代的稳态约 7.3–7.8 s/iter（比基准慢，因为基准前几迭代有缓存），
显存约 6.1 GB。按 7.8 s/iter 估算：

| 里程碑 | 预计耗时 |
|---|---|
| 5000 迭代 | 约 10.5–11 小时 |
| 20000 迭代（单任务） | 约 42–44 小时 |
| 两个任务总计 | 约 3.5–4 天 |

`logs/queue/status.json` 会持续刷新 `eta_milestone_s` / `eta_total_s`，它以最近 20 次
迭代的滑动平均计算，比静态估算更准。

## 健康监控

`scripts/tools/run_local_training_queue.py` 每 5 秒读取训练日志，并在以下情况
**立即杀掉整个进程树并停止队列**：

* 30 分钟内没有出现第一个迭代（启动/资产转换卡死）；
* 15 分钟内迭代号没有前进（采集中断）；
* 日志出现 `Traceback`、`CUDA error`、`out of memory`、`GPU crash is detected`、
  `No devices were found`、`illegal memory access` 等致命标记；
* `Mean reward` / `Mean value_function loss` / `Mean surrogate loss` 出现 NaN/Inf；
* `nvidia-smi` 不可用（GPU 掉线）；
* 显存连续两次超过 15500 MiB。

到达 5000 迭代时会打印一条 `[health]` 汇总：已用时间、平均迭代时间、总 ETA、
当前 `Mean reward` 和显存。它不会在 5000 停下，而是继续跑满 20000。

## 查看与停止

```powershell
Get-Content logs\queue\status.json
Get-ChildItem logs\queue | Sort-Object LastWriteTime -Descending | Select-Object -First 5
Select-String -Path logs\queue\*rigid_20k*.log -Pattern "Learning iteration|Mean reward" | Select-Object -Last 10
```

停止队列（必须杀进程树，否则训练子进程会残留）：

```powershell
taskkill /PID <orchestrator_pid> /T /F
```

`orchestrator_pid` 在启动时打印，也会出现在 `logs/queue/orchestrator.out.log` 对应的
`Get-Process` 中。每个任务每 500 迭代保存一次 `model_*.pt`，中断后可从最近的
checkpoint 续训。

## 注意

* 训练期间机器不能睡眠；已把交流电的睡眠/休眠超时设为 0。
* 同一张 GPU 只跑一个训练进程，不要再并行启动第二个。
* 5000 迭代时重点看 `Mean reward` 是否比前 500 迭代有改善；如果长期不动，
  需要检查奖励配置或课程学习，而不是继续盲跑。
