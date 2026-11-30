# 本机训练队列与健康监控

远程 GPU 主机不可用后，训练改为本机 RTX A4000 16 GB 顺序执行。

## 队列内容

| 顺序 | 任务 | run_name | 迭代 |
|---|---|---|---|
| 1 | `History-Adaptation-AS2W-PiperX-HeadMount-v0` | `local_headmount_rigid_20k` | 20000 |
| 2 | `History-Adaptation-AS2W-PiperX-HeadMount-Flex-v0` | `local_headmount_flex_20k` | 20000 |

原版 `History-Adaptation-AS2W-PiperX-v0` 本机已有完整 20k 结果
（`logs/rsl_rl/history_anchor_as2w_piperx/2026-11-26_21-45-28_remote4096_20k/model_19999.pt`），
所以不重复排队。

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
