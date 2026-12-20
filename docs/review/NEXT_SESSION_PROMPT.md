# 仓库概况

本仓库基于 Isaac Lab 和 RSL-RL，当前研究对象为 AS2W-PiperX-HeadMount-H85D435 轮腿机器人。统一盲策略使用本体观测和历史编码器，部署时不依赖相机或地形高度图。

## 本地环境

- 仓库根目录为 `D:\nvidia-isaac-sim\loco-manip-unified-rl-agent`
- Isaac Lab 位于 `D:\nvidia-isaac-sim\IsaacLab-5.1.0`
- Python 解释器为 `C:\Users\autolab\miniconda3\envs\env_isaac_lab\python.exe`
- 使用 PowerShell，时区为 Asia/Shanghai。工作区可能有未提交修改，先查看 `git status --short` 和 `git log -5 --oneline`，保留已有工作。

## 代码与文档

- [机器人任务配置](../../source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/as2w_piperx_headmount_h85d435/) 包含任务注册、环境和训练参数。
- [共享 MDP](../../source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/) 包含奖励、命令采样和课程实现。
- [训练及评测脚本](../../scripts/reinforcement_learning/rsl_rl/) 与 [RSL-RL 算法](../../rsl_rl/rsl_rl/) 分开维护。
- `logs/rsl_rl/` 保存训练权重与参数快照，`logs/eval/` 保存评测数据、轨迹和视频。
- [模型登记](../as2w_piperx_h85d435_model_registry_zh.md) 和 [楼梯评测记录](h85d435_hybrid_stairs_eval_zh.md) 汇总已有结果。

## 当前研究状态

V2、V3 均已完训并完成评测。优先阅读 [V3 实验报告](h85d435_hybrid_v3_results_zh.md)、[V3 实验计划](h85d435_hybrid_v3_plan_zh.md)、[V2 实验结果](h85d435_hybrid_single_kernel_results_zh.md) 及 [历史对照](h85d435_hybrid_stairs_eval_zh.md)。

V3 两个种子均从零训练15000轮，原地偏航 ±0.4 rad/s MAE 已恢复至0.065–0.086，低速标准上楼仍严重受阻。非楼梯平移和机身高度、俯仰跟踪较 ab17 历史部署候选退化。当前模型距离部署要求仍较远，保留 ab17 历史候选并将 V2/V3 作为研究权重。下一轮训练前重新审视历史平地模型与统一策略的性能差距，并基于现有评测、训练及首阶轨迹研究原因。远程连接凭据按当次会话授权获取。

V3 的6000、10000和14999轮检查点、完整参数、训练日志、评测JSON、轨迹及视频已存于 `logs/eval/hybrid_v3_seed42` 和 `logs/eval/hybrid_v3_seed43`；训练主机仍保留原始日志和检查点。仓库按原有约定忽略 `logs/` 产物。
