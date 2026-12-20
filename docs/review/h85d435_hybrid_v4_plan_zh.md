# H85D435 Hybrid V4 同种子实验

2026-12-21（UTC+8）启动。基于 V3，A/B 同时从零训练 15000 轮，每组 4096 环境、24 步/轮、seed 42，保存间隔 100 轮。

| 组 | 远端端口 | Critic 地形扫描 | 重建系数 | run 名称 |
|---|---:|---|---:|---|
| A | 635 | 187 维 | 1.0 | hybrid_v4_a_scan_recon_seed42 |
| B | 381 | 187 维 | 0.0 | hybrid_v4_b_scan_norecon_seed42 |
| C | 后续同机 | 无 | 1.0 | hybrid_v4_c_noscan_recon_seed42 |

全部组设置初始/最大 std=1.0，entropy=.003，扭矩权重 −2.5e−5。继承 V3 的命令、课程、事件、跟踪权重及延迟 ROA 约束。扫描使用 1.6×1.0 m、0.1 m 间距、yaw 对齐，50 Hz 更新，以根部相对射线命中地面高度作为 critic 输入。无效射线填零，截断到 ±1 m。Actor/critic 原始/历史/特权维度 83/86/700/54，扫描仅附加在 critic，所得 critic 总输入 327。重建关闭组保留 decoder 结构。

128 环境、20 轮 A/B smoke 通过。正式训练初始化共同参数 SHA256 为 850bf0e2852dad6bd6417b656d67fae96402f614f81c97571c7196bfc7855d12，扫描对应 critic 权重采用零填充。正式训练两组从第 0 地形级别进入，参数快照核实 seed、std、entropy、重建系数。两组第 1 轮实际 std 均达 1.00。

## 训练路径及评测

- 635 工作目录 /root/autodl-tmp/loco-manip-h85d435-retrain-v2，日志 /tmp/h85v4_a_train.log，run 2026-12-21_00-36-36_hybrid_v4_a_scan_recon_seed42。
- 381 工作目录 /root/autodl-tmp/loco-manip-h85d435-critic381，日志 /tmp/h85v4_b_train.log，run 2026-12-21_00-35-32_hybrid_v4_b_scan_norecon_seed42。
- 两组均在 logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435_hybrid_v4 下保存权重。00:38 抽样 A 3.90 s/轮、B 4.12 s/轮，日志 ETA 分别约 16:54、17:15 当地时间，17:30 安排验收触发器。
- 评测沿用 V3 的 16 环境、seed42、静态臂、无推扰，非楼梯八档 250 步/预热50步，楼梯 600 步/预热100步，标准和混合规格、默认及居中朝向，±.3/±.6 和带偏航。旧评测任务使用 --ignore_checkpoint_critic 严格加载其余所有网络参数。
- C 组用于扫描效率的短对照，待主实验结束后使用同一台 GPU 运行 3000 轮，分别比较样本效率、时间、显存和固定命令表现。
- 按 V3 标准 +.3 上楼前进 >2.5 m、爬升 >.4 m、0 终止，纯 yaw ±.4 MAE <.12；同时检查非楼梯姿态和速度、动作标准差及扭矩质量。
