# 远程训练队列（1460 / 1017）

本机不再跑训练。rigid（刚性头挂）跑 1460，flex（6-DOF 被动柔顺）跑 1017，两边并行、互不抢占。

## 主机

| 用途 | 地址 | 环境 | 代码 |
|---|---|---|---|
| rigid | `ssh -p 1460 root@10.60.144.11` | `/root/miniconda3/envs/env_isaaclab`（已就绪） | `/root/autodl-tmp/loco-manip-unified-rl-agent`（已用本机 tarball 覆盖同步） |
| flex | `ssh -p 1017 root@10.60.144.11` | 同上（本次补齐 `arm_pytorch_utilities` / `pytorch-seed` / `pytorch_kinematics` / `rsl-rl-lib 3.1.2`） | 同上（本次解包 tarball 部署） |

IsaacLab 均在 `/root/autodl-tmp/IsaacLab`（5.1.0，环境内 editable 安装）。

## 队列

| 顺序 | 主机 | 任务 | run_name | 迭代 | envs | seed |
|---|---|---|---|---|---|---|
| 1 | 1460 | `History-Adaptation-AS2W-PiperX-HeadMount-v0` | `headmount_rigid_20k_1460` | 20000 | 4096 | 42 |
| 2 | 1017 | `History-Adaptation-AS2W-PiperX-HeadMount-Flex-v0` | `headmount_flex_20k_1017` | 20000 | 4096 | 42 |

与原版 `AS2W-PiperX` 的 20k 配方一致（4096 envs / 24 steps / seed 42），只换机器人和任务。

## 监控

每台主机上：

- `/root/train_<run_name>.log` 训练日志
- `/root/train_<run_name>.status.json` 实时进度（iteration / 平均 iter 时间 / ETA / 显存 / reward）
- `/root/train_<run_name>.metrics.csv` 每分钟一条趋势
- `/root/train_<run_name>.health.log` 5000 iter 里程碑汇总
- `/root/train_<run_name>.pid` 进程组号

看进度：

```bash
cat /root/train_headmount_rigid_20k_1460.status.json
grep -a 'Learning iteration' /root/train_headmount_rigid_20k_1460.log | tail -1
```

停止：

```bash
kill -TERM -$(cat /root/train_headmount_rigid_20k_1460.pid)
```

## 看门狗（5000 iter 健康检查 + 异常自停）

`/root/watch_train.py` 每 5 秒解析日志，出现下列情况直接杀掉整个进程组：

- 致命标记：`Traceback`、`CUDA error`、`out of memory`、`illegal memory access`、`GPU crash is detected` 等；
- 15 分钟迭代号不前进；
- `Mean reward` 出现 NaN/Inf；
- 显存连续两次 > 20000 MiB；
- 单迭代 > 90 s 连续 3 次。

到 5000 iter 时往 `.health.log` 写一行：用时、平均 iter 时间、总 ETA、当前 reward、显存，然后继续跑满 20000。

## 关于「续训」的坑

`rsl_rl` 的 checkpoint 只存网络权重/优化器，**不存 curriculum 状态**。
本机那轮跑到 14704 iter 的 `model_14500.pt` 在 1460 上续训时，课程全部回到起点
（`body_height_rew_s2` 0.8 -> 0.001、`standing_env_ratio_ramp` 0.15 -> 0.032），
最慢一档（`lin_vel_x` 150000 steps ≈ 6250 iter）在剩余 5270 iter 内爬不满，
所以续训出来的「20000 iter」和原配方不等价 —— 已改为在 1460 从头干净跑 20k。

本机旧结果仍保留在 `logs/queue/` 与
`logs/rsl_rl/history_anchor_as2w_piperx_headmount/2026-11-28_13-42-26_local_headmount_rigid_20k`。
