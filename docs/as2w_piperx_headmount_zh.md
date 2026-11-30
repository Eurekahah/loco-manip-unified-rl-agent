# AS2-W X + Piper X 狗头安装版（`AS2W_PiperX_HeadMount`）

**状态**：刚性狗头版与柔顺版（6-DOF 被动关节）均已完成建模、任务注册和本地冒烟；
本机 4096 环境训练队列已启动（刚性版 -> 柔顺版，各 20k 迭代），见
`docs/local_training_queue_zh.md`。

**原版保留**：`deep_robotics_model/AS2W_PiperX/` 未改动；新资产在同级目录
`deep_robotics_model/AS2W_PiperX_HeadMount/`，机器人名 / URDF 名均为
`AS2W_PiperX_HeadMount`。

## 1. 改动

只改了一个 fixed joint：

```
base_to_arm (fixed)
  parent base_link -> child arm_base_link
  原版: xyz = (0, 0, 0.0798)
  新版: xyz = (0.20, 0, 0.145)   rpy = (0, 0, 0)
```

所有 link / joint 名称、关节轴、限位、惯量和网格都不变，因此控制、遥操作和
RL 代码仍可用原来的 body/joint 命名。总质量仍是 27.561 kg；整机零位 CoM 从
(0.013, 0, -0.087) 变为 (0.024, -0.0003, -0.083) m，前移约 11 mm、上移约 4 mm。

## 2. 为什么是 (0.20, 0.145)

对 `base_link.STL` 做向下射线扫描（5 mm 网格）得到前部“狗头”顶面：

| 项目 | 数值 |
|---|---|
| 头顶最高点 | z = 0.1326 m（x ≈ 0.20 m） |
| 新安装板足迹下的头顶高度 | z = 0.1140..0.1326 m |
| Piper X 安装板足迹 | x ∈ [0.1415, 0.24]，y ∈ [-0.04, 0.04] |
| 安装板底面 -> 头顶最高点 | **12.4 mm** |
| 原安装板足迹 | x ∈ [-0.0585, 0.04]，y ∈ [-0.04, 0.04] |

安装板保持水平（`rpy = 0`），比头顶最高点高 12.4 mm，给铝支架顶板留出厚度，
同时不把机械臂抬得过高。**铝支架本体还没有建模**，当前 `base_to_arm` 仍是刚性
fixed joint，等价于“无限刚度的支架”。

## 3. 检查图片

![四视图](imgs/as2w_piperx_headmount_views.png)

上排零位（q = 0），下排 ready 位（`arm_joint2 = 0.5, arm_joint3 = -0.5`）。
四列依次为等轴、侧视（+x 向右）、前视、俯视（+x 向右）。灰色 = AS2-W，
红色 = Piper X 安装板（重点检查），橙色 = Piper X 臂，青色 = JT128 雷达。

![头顶安装侧视特写](imgs/as2w_piperx_headmount_side_detail.png)

侧视特写：红色安装板底面与灰色头顶最高点之间为 12.4 mm；图上标出了该间隙。

![头顶轮廓与安装板足迹](imgs/as2w_piperx_headmount_profile.png)

`base_link` 顶面轮廓（y = 0 与 y = ±0.04）以及新旧安装板足迹。新安装板完全落在
前部头顶区域，没有压到雷达罩前沿。

重新生成：

```powershell
python scripts/tools/render_as2w_piperx_headmount_views.py
```

## 4. 支架晃动能不能在 Isaac Sim 里模拟？

**可以，但不能靠“给 fixed joint 调几个参数”实现。** fixed joint 的自由度为 0，
PhysX 里没有可调的刚度/阻尼；要模拟支架柔性，需要把安装关节换成有自由度的
柔性连接。可行路线按推荐顺序：

### 4.1 六自由度被动柔顺关节（已实现）

固定关节的自由度为 0，PhysX 里没有可调的刚度/阻尼，所以**不能只给
`base_to_arm` 加几个参数**。柔顺版 `AS2W_PiperX_HeadMount_Flex` 的做法是：

* 在机身六个螺孔安装点 `(0, 0, 0.0798)` 插入 3 个移动副 + 3 个转动副
  （URDF 没有 D6，只能拆成 3 prismatic + 3 revolute），每轴写入
  `stiffness` / `damping` 和很小的行程（±4 mm / ±0.035 rad）。
* 后面接刚性的铝支架 `bracket_link`（30×60×69 mm 立板 + 210×60×8 mm 顶板），
  再以 fixed joint 悬臂到 `arm_base_link`；臂根仍是 `(0.20, 0, 0.145)`。
* 6 个被动关节**不进入 actor**：不进 policy 输入、不进 history、不进动作空间，
  动作仍是 16 维；默认进入 critic（`INCLUDE_COMPLIANT_IN_CRITIC = True`），
  可以一键关闭做对照。
* `privileged_env_params_v4` 新增 `excluded_joint_regex`，把
  `^bracket_joint_.*` 排除后 privileged 仍是 54 维。
* 维度：30 DOF、action 16、policy 83、history 70×10、privileged 54；
  critic 152（含柔顺）或 140（不含）。
* 刚度/阻尼目前是占位值，必须实机辨识后替换：静态加载测“力-位移/力矩-转角”
  得到刚度；敲击/加速度计测固有频率和阻尼比。

### 4.2 柔性体支架（适合验证，不适合大规模训练）

把铝支架建成 deformable body，设置杨氏模量、阻尼和与刚性臂/机身的约束。
Isaac Sim 支持 deformable body，但柔性体与刚性 articulation 的耦合、4096 环境
并行和稳定性都更麻烦，建议只做少量环境的可视化/验证。

### 4.3 刚性支架 + 域随机化（最便宜的近似）

保留 fixed joint，在 reset 时给安装点加小幅 roll/pitch/yaw 偏置，并在训练中加
随机外力/力矩扰动。它不能复现真实振动频率，但能提高策略对安装误差和末端扰动
的鲁棒性，适合作为第一版基线。

### 4.4 推进顺序

1. 刚性狗头版已建模、注册任务并通过本地 1 环境冒烟，用于隔离“安装位置”的影响；
2. 柔顺版已建模、注册任务并通过本地冒烟，actor/critic 隔离按上面的方式实现；
3. 实机测支架静刚度、阻尼和固有频率，替换当前占位参数后再训练；
4. 对比实验：刚性版 / 柔顺版 / 柔顺版 critic 不看被动关节。

## 5. 当前进度与下一步

已完成：

1. 复制原版资产并注册 `AS2W-PiperX-HeadMount`（原 `AS2W-PiperX` 未改动）；
2. 注册 `AS2W-PiperX-HeadMount-Flex`，6 个被动关节 actor 不可见、critic 可配置；
3. 两个版本都通过本地 1 环境 1 迭代冒烟，checkpoint 维度符合预期。

待办：

1. 本机队列按原版相同 PPO / 观测 / 奖励 / 域随机化配置执行 4096 环境训练
   （刚性版先跑，柔顺版作为对照）；
2. 实机标定铝支架刚度/阻尼，替换柔顺版占位值；
3. 训练完成后导出 deploy policy，做刚性与柔顺的 sim2sim 对比。

### 5.1 注册任务时必须同步的几何常量（不能只改名字）

原版 `profile.py` 里有几个量是**按臂基座在车身中部**实测的；臂基座前移/抬高后
必须同步，否则末端目标会系统性地偏 65 mm：

| 常量 | 原版 | 狗头版 | 说明 |
|---|---|---|---|
| `ee_sampled_height` | 0.5264 | **0.5916** | base_link 0.4466 + 安装高度 0.145 |
| `ee_collision_lower` | (-0.32, -0.28, -0.54) | **(-0.52, -0.28, -0.6052)** | 安装点前移 0.20、抬高 0.0652，机体相对臂基座后移/下移 |
| `ee_collision_upper` | (0.34, 0.28, 0.05) | **(0.14, 0.28, -0.0152)** | 同上 |
| `ee_anchor` | (0.436, -0.122, 0) | **不变** | 定义在 arm_base_link 系，臂本身没变 |
| `ee_workspace` | p_l 0.30..0.52 等 | **先保持不变，再验证** | 需要重新检查头顶/雷达罩是否进入可达空间 |
| `default_base_height` | 0.4466 | **不变** | 腿/轮几何没变 |

碰撞盒的平移量按 `(-0.20, 0, -0.0652)` 估算：旧盒描述的是“臂基座周围的机体
包络”，新臂基座相对机体前移 0.20 m、抬高 0.0652 m，所以机体在新臂基座系里
后移 0.20 m、下移 0.0652 m。第一版可以先用这个平移盒，训练前再用网格 AABB
复核一遍，尤其是头顶和雷达罩附近。
