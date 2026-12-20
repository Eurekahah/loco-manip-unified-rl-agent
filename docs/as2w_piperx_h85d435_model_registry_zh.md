# AS2W-PiperX H85D435 训练模型登记

更新日期：2026-12-13

本文统一记录当前分支已经完成的三类低层策略：

- 平地姿态模型
- 盲楼梯模型
- no-stairs rough 多地形模型

所有路径均相对仓库根目录。三类模型共用同一套低层布局：

```text
policy obs     83
critic obs     86
history obs    700
privileged     54
action         16 = 12 腿 + 4 轮；机械臂 IK 动作维度 0
```

## 1. 平地姿态模型

任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-play-v0
```

配置：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/attitude_env_cfg.py
```

训练口径：

| 项目 | 值 |
|---|---|
| 地形 | 平地 |
| `vx` | `[-1, 1] m/s` |
| 机身 height | 初始 `0.4466 m`，25k 步后放开到 `[0.33, 0.45] m` |
| 机身 pitch | 初始 `0`，50k 步后放开到 `[-0.35, 0.35] rad` |
| 机身 roll | 全程 `0` |
| EE 目标 | 原三阶段 EE 课程 |
| `upward` 奖励 | 移除 |
| 训练迭代 | `20000` |

最佳 checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/
  2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt
```

基本性能，64 env、600 步随机全姿态、无 push：

| 指标 | 结果 |
|---|---:|
| 终止次数 | `0` |
| 根高均值 | `0.3867 m` |
| 平均倾角 | `9.73 deg` |
| 最大倾角 | `21.46 deg` |
| height 误差 | `9.93 mm` |
| pitch 误差 | `0.0122 rad` |
| roll 误差 | `0.0059 rad` |
| EE 位置误差 | `15.63 mm` |
| EE 姿态误差 | `0.2524 rad` |

固定速度命令，64 env、1100 步/档、无 push：

| 命令 | `error_vel_xy` | `error_vel_yaw` | 摔倒率 |
|---|---:|---:|---:|
| `(0,0,0)` | `0.0144` | `0.0176` | `0` |
| `(+1,0,0)` | `0.0697` | `0.0979` | `0` |
| `(-1,0,0)` | `0.0680` | `0.0800` | `0` |

详细记录：

```text
docs/as2w_piperx_headmount_h85d435_training_eval_zh.md
```

## 2. 盲楼梯模型

任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-Long-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-up-mid-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-up-hard-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-down-mid-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Stairs-play-down-hard-v0
```

配置：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/stair_env_cfg.py
```

训练口径：

| 项目 | 值 |
|---|---|
| 地形 | `30% flat + 50% up + 20% down` |
| 上楼 riser | `0.04-0.12 m` |
| 下楼 riser | `0.04-0.10 m` |
| 初始地形等级 | random `0-4` |
| 命令 | `vx 0-1.0 m/s`, `vy=0`, `wz=0` |
| 环境数 | `4096` |
| 迭代 | `10500` |
| seed | `42` |
| `init_noise_std` | `0.35` |
| `max_noise_std` | `0.55` |
| learning rate | `2e-4` |
| constraint schedule | `0.05 -> 0.10` |

最佳平衡 checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
  2026-12-08_23-47-30_local_h85d435_stairs_long_mix_10500/model_3000.pt
```

固定地形评测，32 env、600 步、`vx=0.3 m/s`、`--no_push`：

| 地形 | 摔倒 | root z 变化 |
|---|---:|---:|
| up-mid | `0/32` | `+0.506 m` |
| up-hard | `0/32` | `+0.740 m` |
| down-mid | `0/32` | `-0.504 m` |
| down-hard | `1/32` | `-0.720 m` |
| flat | `0/32` | - |

说明：

- `model_7000` 上楼高度更高，但 flat 为 `2/32` 摔倒，因此只作为纯楼梯候选。
- 默认交付使用 `model_3000`，因为它同时满足上楼、下楼和平地回归。

部署态导出：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_stairs/
  2026-12-08_23-47-30_local_h85d435_stairs_long_mix_10500/
    exported_deploy/policy.pt
    exported_deploy/policy.onnx
    exported_deploy/policy_layout.json
```

详细记录：

```text
docs/as2w_piperx_h85d435_stair_training_zh.md
```

## 3. Rough 多地形模型

任务：

```text
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Easy-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-play-v0
History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-play-v0
```

配置：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/
  wheeled/as2w_piperx_headmount_h85d435/low_level/rough_env_cfg.py
```

训练地形：

| 阶段 | 地形组成 |
|---|---|
| Easy | flat `15%`, rough `45%` (`0.01-0.035`), up/down slope `20%/20%` (`<=0.25`) |
| Main | flat `10%`, rough `40%` (`0.01-0.05`), up/down slope `25%/25%` (`<=0.40`) |
| Hard | flat `15%`, rough `35%` (`0.02-0.08`), up/down slope `20%/20%` (`<=0.40`), boxes `10%` (`0.03-0.10 m`) |

命令与扰动：

```text
5D command = [vx, vy, wz, height, pitch], roll = 0
最终范围   = vx [-0.6, 1.0], vy +/-0.45, wz +/-0.75,
             height [0.33, 0.45], pitch +/-0.30
机械臂     = ee_pose 命令驱动 IK，无额外 EE 跟踪奖励
```

训练链路：

```text
Rehab 1000 iter -> Main 10000 iter -> Hard 4000 iter
Rehab 从楼梯 model_3000.pt 热启动
```

默认 Rough checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
  2026-12-11_20-28-38_local_h85d435_rough_main_resume3_10000/model_9999.pt
```

Hard 候选 checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
  2026-12-12_04-45-00_local_h85d435_rough_hard_resume2_4000/model_3999.pt
```

固定 5D 命令评测，16 env、200 步/档、seed 42、`--no_push`：

| 模型与地形 | IK 模式 | 平均 `error_vel_xy` | 平均 `error_vel_yaw` | 观察摔倒 |
|---|---|---:|---:|---:|
| Main / Rough-play | static | `0.071 m/s` | `0.224 rad/s` | `0` |
| Main / Rough-play | slow | `0.077 m/s` | `0.266 rad/s` | `0` |
| Hard / Rough-Hard-play | static | `0.122 m/s` | `0.341 rad/s` | `0` |
| Hard / Rough-Hard-play | slow | `0.122 m/s` | `0.354 rad/s` | `0` |

训练日志最终滚动摔倒率：

| 地形 | Main | Hard |
|---|---:|---:|
| flat | `0.00%` | `0.39%` |
| random_rough | `0.00%` | `0.39%` |
| up slope | `3.15%` | `2.84%` |
| down slope | `1.26%` | `1.17%` |
| boxes | - | `3.52%` |
| 整体 | `0.52%` | `0.47%` |

说明：

- Main `model_9999` 的速度跟踪更好，作为默认部署模型。
- Hard `model_3999` 的 EE 位置误差更低，作为高难地形候选。
- 固定评测没有跑完整 episode，因此“观察摔倒 0”不能替代长时摔倒率统计。

部署态导出：

```text
<Main run>/exported_deploy/policy.pt
<Main run>/exported_deploy/policy.onnx
<Main run>/exported_deploy/policy_layout.json

<Hard run>/exported_deploy/policy.pt
<Hard run>/exported_deploy/policy.onnx
<Hard run>/exported_deploy/policy_layout.json
```

详细记录：

```text
docs/as2w_piperx_h85d435_rough_training_zh.md
```

## 3.1 Rough Retrain 候选（2026-12-16）

Main continuation 最终模型：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
  2026-12-15_22-12-04_remote_main_cont_from1300_5700/model_5699.pt
```

Hard 最终模型：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_rough/
  2026-12-15_22-23-14_remote_hard_from_main100_4000/model_3999.pt
```

固定 mixed 5D 评测显示：

- yaw 跟踪误差比旧 Main/Hard 降低约 `44%-70%`；
- Main height/pitch 跟踪优于旧 Main；
- 但 rough/boxes 的 mixed xy 跟踪仍弱于旧模型；
- Hard boxes rolling fall rate 为 `0.78%`，满足稳定性目标；
- 当前不作为默认部署模型，保留为 yaw/body-pose 与高难地形候选。

详细评测：

```text
docs/review/h85d435_rough_retrain_eval_2026-12-16_zh.md
```

## 4. 选模原则

不能直接使用最后一个 checkpoint。每个任务都应按固定地形、固定命令、固定 seed 和固定回合长度评测：

1. 先保证硬地形不摔倒。
2. 比较速度、机身姿态和 EE/IK 跟踪误差。
3. 检查四轮接触、最小 Fz 和 penetration。
4. 比较带 push 的恢复能力。
5. 最后再考虑训练 reward 和 checkpoint 迭代号。

## 5. 遥操入口

四类模型共用同一套遥操代码，不需要复制 VR/键盘主脚本。统一入口：

```text
scripts/teleoperation/teleop_as2w_h85d435.py
```

启动器只切换以下三项：

| 模型 | `--model` | 地形 | 命令限幅 |
|---|---|---|---|
| 平地姿态 | `attitude` | 平地 | `vx/vy/wz ±1`，height `0.33-0.45 m`，pitch `±0.35 rad`，roll `0` |
| 盲楼梯 | `stairs` | 最高难度混合平地/上楼/下楼 | `vx 0-1 m/s`，`vy/wz=0`，机身 height/pitch/roll 固定 |
| Rough 默认 | `rough` | rough/slope，难度 `0.4-0.6` | 5D：`vx [-0.6,1.0]`、`vy ±0.45`、`wz ±0.75`、height/pitch 课程末值，roll `0` |
| Rough Hard | `rough-hard` | rough/slope/boxes，最高难度 | 同 Rough 默认 |

任务 ID 与默认部署策略：

| 模型 | 任务 ID | 默认 `exported_deploy/policy.pt` |
|---|---|---|
| `attitude` | `AS2W-PiperX-HeadMount-H85D435-Attitude-Teleop-History-v0` | 平地姿态 run `2026-12-01_14-19-30_...` |
| `stairs` | `AS2W-PiperX-HeadMount-H85D435-Stairs-Teleop-History-v0` | 楼梯 run `2026-12-08_23-47-30_...` |
| `rough` | `AS2W-PiperX-HeadMount-H85D435-Rough-Teleop-History-v0` | Rough Main run `2026-12-11_20-28-38_...` |
| `rough-hard` | `AS2W-PiperX-HeadMount-H85D435-Rough-Hard-Teleop-History-v0` | Rough Hard run `2026-12-12_04-45-00_...` |

原有 `AS2W-PiperX-HeadMount-H85D435-Teleop-History-v0` 保留为平地姿态兼容入口。
四个模型仍共用 `policy_obs 83 + history 10×70 -> action 16` 布局。

查看模型与默认策略是否存在：

```powershell
python scripts\teleoperation\teleop_as2w_h85d435.py --list-models
```

启动 VR 遥操：

```powershell
python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model attitude --interface vr --num_envs 1

python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model stairs --interface vr --num_envs 1

python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model rough --interface vr --num_envs 1

python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model rough-hard --interface vr --num_envs 1
```

键盘遥操只需把 `--interface vr` 改成 `--interface keyboard`。其他
`teleop_m20_piper_*.py` 参数会原样透传，例如：

```powershell
python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model rough --interface vr --num_envs 1 `
  --camera-view free --fisheye-rig four --render-interval 4
```

临时换 checkpoint 时，`--policy` 必须指向含 `policy_layout.json` 的部署态导出：

```powershell
python scripts\teleoperation\teleop_as2w_h85d435.py `
  --model rough --interface vr `
  --policy logs\rsl_rl\...\exported_deploy\policy.pt
```

启动器会校验 `kind=history`、`policy_obs_dim=83`、`history_length=10`、
`history_single_step_dim=70` 和 `action_dim=16`，避免把训练态 `model_*.pt`
或布局不匹配的策略误用于遥操。只查看最终子进程命令可加 `--print-command`。


## 2026-12-17 RewardFix 与 CriticPriv 启动记录

h85A_4096 和 h85B_4096 为双机并行训练的实验模型，起点为 Hybrid Reset-Fix model_5999.pt。部署布局自检通过，尚未通过地形评测，保持现有默认候选。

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

## 2026-12-18 从零训练验收

**停止本轮训练，维持原部署候选。** 两臂各 6000 轮，上楼课程平均等级在每轮日志中均为 0。四档标准上楼共 128 次环境测试，无一次爬升达到 5 cm。上轮续训最佳 A、B 的平均爬升为 8.6 和 8.7 cm，本次从零训练均未复现。B 的末段价值损失略高，未显示额外 critic 观测能突破首阶。保留实现供研究，不作为默认配置。

635 的 A 与 381 的 B 权重位于各自 logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_hybrid/2026-12-17_21-44-37_scratch17A 或 scratch17B 目录，最终权重 model_5999.pt。按标准上楼终止最少、爬升最高、水平位移最大依次筛选，均选到 model_3000.pt，仅供诊断。与上轮相比，初始化、探索噪声、课程起点及预算同时改变，不能单独归因于随机初始化。建议下一轮先固定单阶，逐档测量首阶通过率，再检验受阻后的卸载和抬轮奖励。详表见 docs/review/h85d435_hybrid_stairs_eval_zh.md。


## 2026-12-18 Hybrid SingleKernel 双种子从零重训

两组均完成 6000 轮并保存最终权重 model_5999.pt。635 seed42 的 run 为 2026-12-18_15-58-50_hybrid_v2_single_seed42，381 seed43 为 2026-12-18_15-59-24_hybrid_v2_single_seed43。均位于各机 logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_hybrid/，本地复制位于 logs/eval/hybrid_v2_single_seed42、logs/eval/hybrid_v2_single_seed43。

训练上楼课程双种子分别升至约 6 级；标准上楼 +0.3 m/s 仍未达标，+0.6 m/s 固定朝向 seed43 达 4.133 m / 0.461 m / 零终止。非楼梯偏航和姿态性能有退化。保留原部署候选，新权重为研究候选。完整记录见 [双种子实验结果](review/h85d435_hybrid_single_kernel_results_zh.md)。


## 2026-12-20 Hybrid V3 双种子研究模型

| 种子 | 最终权重 | 平地纯偏航 +0.4/-0.4 MAE (rad/s) | 标准+0.3上楼位移/爬升 (m) |
|---|---|---|---|
| 42 | `logs/eval/hybrid_v3_seed42/model_14999.pt` | 0.086/0.078 | 0.102/0.001 |
| 43 | `logs/eval/hybrid_v3_seed43/model_14999.pt` | 0.083/0.065 | 0.263/0.009 |

均完成15000轮从零训练，恢复原地偏航跟踪，低速上楼未达验收。保留为研究模型，维持既有部署候选。完整数据、轨迹与视频见各权重同目录，详见 [V3 双种子实验报告](review/h85d435_hybrid_v3_results_zh.md)。
