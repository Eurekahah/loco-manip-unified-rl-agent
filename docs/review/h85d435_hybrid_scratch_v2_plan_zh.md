# H85D435 Hybrid 从零重训修改计划

**状态**　仅完成配置复核与设计，未实施或启动训练。下一次 session 从第 4 节实施。

## 1. 目标

保留单一盲策略和原六类地形分配，让机器人在前进、后退遇阶时学会卸载及跨阶，同时保住非楼梯跟踪精度。全地形统一采用同一套单核平移奖励。取消核宽对照。若使用两台机器，建议用不同随机种子重复同一训练，观察首阶能力能否稳定出现。

对照依据见 [楼梯训练记录](../as2w_piperx_h85d435_stair_training_zh.md) 和 [Hybrid 评测与首阶诊断](h85d435_hybrid_stairs_eval_zh.md)。Easy 与 sc18 上楼高度范围同为 3–8 cm。Easy 第 500 轮上楼均级 6.32，sc18 两组 6000 轮均为 0，四档标准上楼共 128 次环境测试均未爬升 5 cm。Easy 第 500 轮实际噪声约 0.135，sc18 为 0.09 / 0.08。存在多项共同差异，不能将失败归于某一个参数。

## 2. 统一训练配置

| 项目 | 本轮决定 | 实施边界 |
|---|---|---|
| 偏航跟踪 | 权重 0.5，std 0.3 | 全地形相同，不做偏航消融 |
| 平移跟踪 | 权重 2.0 | 全部地形使用单核，std = √0.1，见第 3 节 |
| 腾空奖励 | 新任务全地形恢复历史有符号项，权重 1.0 | 只在首次触地结算，threshold 0.15 s，max_bonus 0.10，保留移动命令门控。短腾空有惩罚，长腾空有奖励 |
| 楼梯命令 | 上下楼 vx 复用非楼梯范围 [−0.6, 1.0] m/s，vy、wz 为 0 | 不再做窄速对照。沿用纯 x 采样的近零排除规则，固定机身 0.4466 m、pitch/roll 为 0，保持 EE 锚定 |
| 非楼梯命令 | 保留现有 5D 与 EE 采样 | 零、纯 x、纯 y、纯 yaw 各 10%，其余 60% 混合。速度重采样沿用 8–12 s |
| 地形 | 平地 15%、随机粗糙 25%、两类坡地各 10%、上楼和下楼各 20% | 上楼 pyramid_stairs_inv，3–8 cm；下楼 pyramid_stairs，3–7 cm。不开 boxes，不改台阶几何 |
| 课程 | 各环境从 0 级开始，推扰初始比例 0.20 | 保留分地形跌倒门槛 2%、晋级距离 2 m、降级上限 1 m 和现有扰动课程。记录未晋级原因 |
| 姿态及其他奖励 | 楼梯继续屏蔽高度、俯仰、横滚跟踪 | 非楼梯继续启用。保留净空、停滞、空转、力矩等原权重，不叠加新奖励 |
| 初始化 | 从零，init_noise_std 0.30，max_noise_std 0.50，初始学习率 3e−4 | 对齐 Easy 开头，保持 log 噪声、entropy_coef 0、adaptive、desired_kl 0.01。禁止 resume、旧权重、旧优化器 |

**计划中的工程选择**　两机均基于 RewardFix 普通 critic，维度 140，不加入 critic_extra。policy 83、history 10×70、privileged 54、action 16 不变。保留 sc18 的 constraint_coef_schedule=(0.10,0.10,0,6000)，这次只对齐 Easy 的探索噪声和初始学习率。Easy 的约束日程为 (0,0.1,3000,7000)，如后续研究早期约束，应独立测试。建议 635 用 seed 42、381 用 seed 43，均为 4096 环境、每轮 24 步、每 100 轮保存权重。

### 当前学习率如何调整

sc18 的 8e−5 是初始学习率。当前 [PPORoA](../../rsl_rl/rsl_rl/algorithms/ppo_roa.py) 在更新时按策略 KL 调整优化器学习率。平均 KL > 0.02 时除以 1.5，最低 1e−5；0 < KL < 0.005 时乘以 1.5，最高 1e−2；其余保持。新组仅把起点改到 3e−4，不固定全程学习率。对比时记录实际 Loss/learning_rate、KL（如已记录）、Policy/mean_noise_std，尤其是前 500 轮。不能用配置起点代替实测曲线。

## 3. 官方 M20 实现与本轮单核设计

核验来源为云深处官方 [DeepRoboticsLab/rl_training](https://github.com/DeepRoboticsLab/rl_training)，读取时远程默认分支 main 的 HEAD 为 `704ebfaa9312873f726906ec8b1cd960879a5a6d`。以下链接固定到该提交，便于复核。

- [任务注册](https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/__init__.py) 将 Rough-Deeprobotics-M20-v0 指向 DeeproboticsM20RoughEnvCfg。
- [基础配置](https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py#L599-L601) 设置 std = √0.5 ≈ 0.7071，[M20 Rough 配置](https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/rough_env_cfg.py#L235) 将平移权重设为 5.0。
- [奖励函数](https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/rewards.py#L63-L76) 在机身坐标系中计算平面速度误差平方和 e²，返回单个 exp(−e² / std²)。权重由奖励管理器施加。

**H85D435 本轮采用官方的单核形式，按去掉宽核的要求选取参数。** 当前 H85D435 的两个分量分母分别为 0.35² = 0.1225 和 0.1。删除前者，保留后者，去掉平均时的 1/2 系数。直接套用官方 std 会将保留分量的分母放大五倍。保留 H85D435 原权重 2.0，避免同时改变零误差时的峰值。

```python
# 新任务的平移跟踪项。std 在任务配置中显式设为 math.sqrt(0.1)。
error_sq = (command_xy - root_lin_vel_b[:, :2]).square().sum(dim=1)
return torch.exp(-error_sq / std**2)
```

对所有地形、所有速度使用同一核，不按静止状态或地形切换。不要把 0.1 当成 std。以下仅含平移跟踪和停滞两项，实际速度为零、纯 x 指令、v = |vx| > 0.1 时，加权和为 2 exp(−v² / 0.1) − v，未乘控制步长。

| v (m/s) | 单核平移跟踪 | 加入停滞项后 |
|---:|---:|---:|
| 0.20 | 1.341 | 1.141 |
| 0.30 | 0.813 | 0.513 |
| 0.40 | 0.404 | 0.004 |
| 0.60 | 0.055 | −0.545 |

在 0.3 m/s 处，去掉宽核后静止仍能从这两项得到正值。验收必须实际测量受阻时间和通过率，也要检查高速误差，不能用奖励变化代替运动表现。

## 4. 下个 session 的修改顺序

1. 用 PowerShell 执行 git status --short 和 git log -5 --oneline。保留现有未提交代码，尤其是 ab_cfg.py、ab_start.py、train.py 和奖励测试。读取 sc18/A 的 env.yaml、agent.yaml 和 2026-12-06_22-53-35_local_h85d435_stairs_easy_800 的 params。以下源码相对于 source/rl_training/rl_training/tasks/manager_based/locomotion/velocity。
2. 在 config/wheeled/as2w_piperx_headmount_h85d435 下继承 low_level/ab_cfg.py 的 RewardFix，新增一个 Hybrid-Stairs-RewardFix-SingleKernel-v0 任务和一个 runner，在 __init__.py 注册。保留 --hybrid_scratch 校验及初始化日志。旧任务、M20 与其他机器人行为不变。
3. 在 mdp/rewards.py 为 feet_air_time_capped 增加仅新任务启用的有符号模式或独立函数。按轮计算 clamp(last_air_time − 0.15, max=0.10) × first_contact 后求和。保留旧默认和对应测试。在新任务配置明确开启。监测短触地频率和长时间全轮贴地，防止策略靠不抬轮规避短腾空惩罚。
4. 在 mdp/commands.py 的楼梯分支复用实际非楼梯 lin_vel_x 边界，避免复制常量。当前楼梯直接 uniform_，不会自动执行非楼梯的近零过滤。仅在新任务使用 _sample_special_axis 采样，沿用 min_command_lin_xy=0.1 的排除规则。上下楼都要覆盖正、负方向；按有效区间均匀采样时正负约 64% / 36%。保留 stair mask、命令分类和非楼梯采样。核验 velocity_stall 及 wheel_spin_excess 的负向语义，不额外修改权重。
5. 为新任务绑定独立的单核平移跟踪函数。仅改配置中的 std 仍会调用现有双分量实现，必须同时替换函数入口。保留机身坐标系，管理器只加权一次。姿态屏蔽沿用原逻辑，平移项无需地形掩码。
6. 测试覆盖 0.05/0.15/0.25/0.40 s 首触地分别给 −0.10/0/+0.10/+0.10，未接触及静止命令为零。所有地形零误差返回 1，误差模长 √0.1 时返回 exp(−1)，误差 0.3 时返回 exp(−0.9)。补测正负镜像、横向与斜向误差，核对管理器加权峰值 2。扩展 scripts/reinforcement_learning/rsl_rl/probe_terrain_command_sampling.py 检查正负占比、近零、越界、姿态及 EE。检查现有 pytest、编译和16 环境 2 轮 smoke。
7. 同步明确的修改文件列表。635 使用 /root/autodl-tmp/loco-manip-h85d435-retrain-v2，381 使用 /root/autodl-tmp/loco-manip-h85d435-critic381。分别指定当前目录的 source/rl_training 与 rsl_rl 为 PYTHONPATH，使用 env_isaaclab。若双机复跑，除种子、运行名和路径外，两份配置应一致。记录初始参数哈希，不同种子不要求相同。旧日志和权重保留，使用新 run 名及独立评测目录。

## 5. 训练和验收安排

建议先以 1500 轮为观察窗口，保留继续至 6000 轮的预算。启动时配置 6000 轮，在第 500、800、1500 轮检查；评测和训练避免在同一卡争用。若上楼课程持续为 0，先核验采样、奖励符号、首阶轨迹与晋级条件，再决定是否继续。不要仅凭跌倒率低判定成功。出现 NaN、布局错误或训练异常先停止相关进程并诊断。下一次真正开跑后才设置巡检和按 ETA 更新的评测唤醒。

预期命令模板（待新任务注册后执行，以下为 635；若用 381 重复，将 seed 改为 43，运行名改为 hybrid_v2_single_seed43）：

```text
python scripts/reinforcement_learning/rsl_rl/train.py --task History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Hybrid-Stairs-RewardFix-SingleKernel-v0 --hybrid_scratch --headless --seed 42 --num_envs 4096 --max_iterations 6000 --run_name hybrid_v2_single_seed42
```

- 训练按地形和速度正负分桶。记录课程等级、推扰比例、滚动跌倒率、未达距离和跌倒门控拦截次数、停滞、净空、腾空正负贡献。汇总跨地形均值时分开显示，避免正负抵消。
- 楼梯保留 16 环境、600 步、预热 100、seed 42、无推扰、静态机械臂。主验收仍用 +0.3 m/s 的 Hybrid 上楼、标准 up-mid、down-mid。补测固定朝向和 −0.3 m/s，另用 ±0.6 检查较高速能力。前后分开报告，倒行用后轮作为先导轮。上楼方向由地形决定，反向指令不会把中心向外的上楼地形变成下楼。
- 同时保存预热期间与正式窗口的轨迹，统计首阶通过率、受阻时长、先导轮卸载与跨阶、后随轮跟进、沿命令方向位移、水平位移、爬升、终止。标准正向候选门槛仍为水平位移 >2.5 m、爬升 >0.4 m、零终止；单列反向结果，不以正向结果替代。固定命令速度扫描仅作验收，不再开窄命令训练组。
- 最佳及最终权重按 ab17 的平地、粗糙、双坡八档相同 5D 命令复测，250 步、预热 50。比较同口径均值和逐档最差退化，并单测非楼梯高速前进及倒退。检查速度、偏航、高度、俯仰和终止。与 ab17 续训及 sc18 从零结果分别比较。
- 训练种子分开报告，评测统一用 seed 42。若只有一个训练种子成功，先查初始条件与轨迹，不能判定稳定复现。若均失败，保留原部署候选，再单独研究首阶课程或受阻卸载。记录诊断视频、参数快照与模型登记。与 sc18 的差异体现整套修改的合并效果，不能单独归因于核函数。
