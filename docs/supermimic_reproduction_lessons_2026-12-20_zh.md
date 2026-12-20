# SuperMimic 复现阶段总结与后续实现边界

日期 2026-12-20。当前平台 AS2W-PiperX；对照为隔壁官方源码复现工作区，以及 G1、AS2、AS2-W 和 AnyMotion 的实验。

## 1. 修正此前的认识

| 此前假设 | 复现后的认识 |
| --- | --- |
| 官方 velocity_only 是从随机速度命令直接学习的 locomotion | 公开 main 的 velocity_only 仍从 reference motion 生成速度目标，使用完整 motion-tracking reward。论文 Appendix G 的随机命令 RL encoder 是另一条训练路径，包含 motion/velocity 混合训练与 latent alignment。 |
| 只要速度跟踪、直立和高度奖励足够好，就能得到合理步态 | 根速度目标存在大量关节姿态与接触时序等价解。G1 和 AS2 实测可以准确跟踪却姿态异常。自然步态需要 reference 或明确的步态先验。 |
| 直接复刻 PPO 的 19 项奖励及对应状态即可用于可微 imagination | 真实仿真能直接获取的接触力、碰撞计数、力矩等量，在 WM 中可能难以预测，误差会被长 rollout 和 actor 梯度放大。首先按动力学可预测性设计状态，再定义可从该状态与动作计算的奖励。 |
| 删除辅助预测量即可改善 WM 与策略 | W13 反例说明物理状态 RMSE 也可能变差。优化节奏、数据覆盖和策略分布漂移仍然影响拟合质量。 |
| 将官方网络、GenCoord、噪声与损失搬过来就能复现速度步态 | W14 验证过这套技术路线，仍未得到可用策略。参考动作、可行命令、机器人类型及训练预算是独立影响因素。 |
| 轮足策略应照搬人型 vx/vy/wz 的命令范围，并预测所有关节位置 | 普通轮子有非完整约束；AS2-W 先固定 vy=0，连续轮角度在观测、WM 状态与位置损失中屏蔽，保留轮速。 |
| reward 或单步 WM loss 足以判断成功 | 以真实 rollout 的速度误差、跌倒、轮支撑、姿态、动作变化率、能耗和视频共同验收；同一真实轨迹上的多步 WM 对照用于定位误差。 |

## 2. 实验依据

本仓库 W13/W14 的完整数据见：

- [W13 Phase 0 诊断](velocity_only_w13_minimal_reward_diagnostics_2026-12-15_zh.md)
- [W13 最小奖励实验](velocity_only_w13_minimal_reward_results_2026-12-15_zh.md)
- [W14 GenCoord 实验](velocity_only_w14_official_gencoord_results_2026-12-16_zh.md)

W13-A 去除 18 维 torque/contact aux，采用 physical-only core22 和六项最小奖励。从 scratch 训练后最好的 2000 checkpoint 在三 seed、18 命令上 MAE sum 0.7261、平均轮接触数 0.679、pitch std 0.1229，固定 vx=1 的 work/m 为 885.6；均未达到行为验收目标。W13-B 只准备脚本，未启动。固定 W12 actor 与相同状态动作样本的 8 步 WM 对照中，W13-A 的 core RMSE 1.3397 高于 W12 的 1.0558。

W14 使用 GenCoord、8 步 Bryson loss、官方式 proprio、raw action、MLP 和 54 维 sim context，仍使用随机速度命令与简化 tracking reward。最佳 5000 checkpoint 三 seed MAE sum 1.8422、轮接触数 0.767；固定正向命令下实际后退（vx=-0.626）。其 reward 与 W13 公式不同，不能直接以数值比较策略优劣。

隔壁官方源码工作区依据为 ../supermimic_ws/supermimic（官方上游 HybridRobotics/supermimic；本地复现记录 commit 21c29b6），详见 REPRODUCTION_SUMMARY.md、REPRODUCTION.md，以及 src/supermimic/representations.py、tasks/env_cfgs.py、utils/velocity_reward.py。

| 隔壁实验 | 结果 |
| --- | --- |
| G1 随机速度 10k | 7 个命令探针无跌倒，非零线速度平均相对误差 0.042，姿态异常 |
| AS2 随机速度 10k | 7/7 无跌倒，相对误差 0.0645，步态压低、前后腿失衡 |
| AS2 reference tracking 10k | 11/11 clips 无跌倒，归一化 reward 0.925，关节 RMSE 0.087 rad |
| G1/AS2 motion + velocity 联合 10k | 两者速度分支均出现 2/7 跌倒；训练预算低于论文 Appendix G 的 100k |
| AS2-W 10k 含 lateral command | vy=+0.5 时前冲，vy 接近 0，横移未收敛 |
| AS2-W 30k，vy=0 + Go2-W dense shaping | 11/11 无跌倒，vx 相对误差 0.5–3.4%，+0.5 rad/s 实测 0.492；低高度仍有偏置 |
| AnyMotion AS2-W 14.5k | 104/104 strict success，return 0.9116；数据是 TO 合成特技轨迹 |

这些是不同机器人与不同训练配置的实验，不能作严格的单因素因果对照。随机速度加通用正则不足以确定自然步态，但随机速度加有效人工步态先验已经在 AS2-W 上取得较好的结果。AS2-W 30k 的 flat-ground 结果仍需在 AS2W-PiperX 上重新验证。

## 3. 当前代码的取舍

本分支保留可复用底层组件：

- WorldModel 支持 physical-only core22（58 维运动学状态、16 维动作、54 维动力学上下文，输出 22 维），及 GenCoord（存储 65 维，输入表示 58 维，输出速度增量 30 维）。旧模式仍使用原有默认值。
- GenCoord 的 quaternion、坐标变换、半隐式积分、Bryson 分组损失与 empirical normalizer；连续轮位置 mask 在采集、WM 输入、积分与可选位置损失中使用，轮速保留。
- StateLayout 和环境 adapter 的物理状态、官方式 proprio 与噪声；real_reward_aux 可独立读取真实 contact/torque 用于诊断。
- 底层单元测试与旧 PPO19 形状兼容测试。

以上是下一轮参考运动任务可复用的组件。当前训练 CLI、trainer、reward 和真实评估入口仍走已有路径，新组件尚未接入新的 reference tracking 训练任务。GenCoord 的 loss 调用需要传入与 WM 相同的 joint_position_mask。后续若继续接入应核实位置/速度 mask、sim context 归一化及 actuator target 契约。

原始 W13/W14 代码、脚本和完整评估逻辑保存于本地 Git 分支 archive/supermimic-w13-w14-20261220（cf39fd9），包含最小奖励/解析功率 profile、退化 tracking reward、单任务 actor/critic、命令噪声、trainer、replay avoid_done 和评估器。历史 W13/W14 checkpoint 的评估及文档提及的脚本应使用该归档版本。avoid_done 当时存在无有效窗口时回退到普通采样的行为，若后续采用需确认终止边界语义。

## 4. 下一轮设计原则

1. 优先建立可行的 AS2W-PiperX reference 数据，覆盖站立、前后进、转向、高度与机械臂目标对应的姿态。参考来源可为经过验证的控制器或轨迹优化；AnyMotion 的 104 条特技轨迹不能直接代替正常行走数据。先通过 reference tracking 验证动力学与策略训练闭环。
2. 若继续纯速度任务，以轮足非完整约束和经过验证的 Go2-W/AS2-W shaping 为起点。命令先使用 vx、yaw、height，并固定 vy=0；若需要侧向运动，单独定义可实现的机制与轨迹。
3. WM 输入以状态、处理后动作、影响动力学的 simulator context 为主。先预测速度增量，积分根姿态与关节状态；从已知状态及动作解析计算奖励。接触力、碰撞和力矩保留在真实评估端；若确需在 imagination 中使用，先验证可解析的 actuator 模型或独立辅助量的多步可预测性及梯度可信度。
4. reference tracking 与随机速度接口的 reward、reset、termination、goal 采样应分别对应各自任务。学习速度接口时再考虑共享 decoder、latent alignment、独立 critic 与 梯度路由；10k 混合实验的结果不足以判断完整论文配置。
5. 继续使用固定真实轨迹的 WM 多步评测，记录相同数据哈希、真实/imagined reward 差距、动作幅值和行为指标；训练预算按真实 sim steps 和更新量对齐。
