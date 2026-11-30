# AS2-W X + Piper X 狗头柔性安装版（`AS2W_PiperX_HeadMount_Flex`）

**状态**：模型、任务注册、1 环境冒烟均已完成；刚度/阻尼为占位值，等待实机标定；
本机 4096 环境训练队列已启动（先刚性版、后柔顺版，各 20k 迭代）。

**原版保留**：`deep_robotics_model/AS2W_PiperX/` 和刚性狗头版
`deep_robotics_model/AS2W_PiperX_HeadMount/` 都未改动。柔性版在同级目录
`deep_robotics_model/AS2W_PiperX_HeadMount_Flex/`。

## 1. 为什么不是“给 fixed joint 调参数”

`base_to_arm` 是 fixed joint，自由度为 0，PhysX 没有可调的刚度/阻尼，
所以无法通过给 fixed joint 设参数来模拟支架晃动。可行做法是把安装点换成
有自由度的被动关节：

```
base_link
  -> bracket_joint_x / y / z          (prismatic, 被动)
  -> bracket_joint_roll / pitch / yaw (revolute, 被动)
  -> bracket_link                     (刚性铝支架)
  -> bracket_arm_fixed                (fixed, 0.20 0 0.0652)
  -> arm_base_link
```

URDF 没有原生 D6 joint，因此 6 个自由度拆成 3 个移动副 + 3 个转动副。
6 个被动关节全部集中在机身中部六螺孔安装点 `(0, 0, 0.0798)`，
物理含义是“铝支架的弯曲/扭转柔度集中在一个弹簧-阻尼节点”。

## 2. 支架几何

`bracket_link` 是一个刚性 L 形铝件：

| 部件 | 尺寸 | 位置（base_link 系） |
|---|---|---|
| 立板 | 30 × 60 × 69 mm | x = -5..25 mm，z = 76..145 mm |
| 顶板 | 210 × 60 × 8 mm | x = -5..205 mm，z = 137..145 mm |

顶板从六螺孔处悬臂 200 mm 到狗头上方，Piper X 基座仍安装在
`(0.20, 0, 0.145)`，和刚性狗头版完全一致，因此两版只差“连接是否柔顺”。

## 3. 间隙核算

对 `base_link.STL` 做向下射线扫描：

| 项目 | 数值 |
|---|---|
| 狗头最高点 | z = 0.13266 m（x ≈ 0.199 m） |
| 支架顶板下表面 | z = 0.1370 m |
| 顶板 -> 狗头净空 | **4.3 mm** |
| JT128 雷达最高点 | z = 0.1242 m（顶板下方 12.8 mm） |
| 机身平台表面 | z = 0.0760 m |
| 六螺孔安装面 | z = 0.0798 m |

4.3 mm 是刻意留得很紧的，但 3 mm 的加工公差或机械臂负载引起的几毫米下垂
就可能吃掉它。若要更安全，可以：局部减薄顶板、在狗头正上方做避让凹槽，
或者整体抬高顶板（但这样会同时抬高臂根，破坏与刚性版的直接对比）。

另外顶板覆盖了雷达 x = 0.156..0.205 m 的区域，会遮挡 360° 雷达的后向扇区；
这是感知问题，不是碰撞问题。

## 4. 被动参数（占位值）

| 关节 | 刚度 | 阻尼 | 行程 |
|---|---|---|---|
| `bracket_joint_x` / `_y` | 150000 N/m | 200 N/(m/s) | ±4 mm |
| `bracket_joint_z` | 200000 N/m | 300 N/(m/s) | ±4 mm |
| `bracket_joint_roll` / `_pitch` | 1800 Nm/rad | 25 Nm/(rad/s) | ±0.035 rad |
| `bracket_joint_yaw` | 900 Nm/rad | 12 Nm/(rad/s) | ±0.035 rad |

这些值**不是实测值**，只是让仿真里能出现“受力后偏一点、然后衰减振荡”的行为。
实机标定方法：静态加载测力-位移 / 力矩-转角得到刚度；敲击 + 加速度计测
固有频率和阻尼比。标定后同时改 URDF 和 `deeprobotics.py` 里的
`AS2W_PIPERX_HEADMOUNT_FLEX_PASSIVE_STIFFNESS/DAMPING`，PhysX 会按配置显式写入。

## 5. 检查图片

![柔顺版四视图](imgs/as2w_piperx_headmount_flex_views.png)

上排零位，下排 ready 位。蓝色 = 铝支架（立板 + 顶板），红色 = Piper X 基座，
橙色 = 机械臂，青色 = JT128 雷达。

![柔顺版侧视特写](imgs/as2w_piperx_headmount_flex_side_detail.png)

侧视特写：标出了臂根安装面 0.1450、顶板下表面 0.1370、狗头最高点 0.13266、
六螺孔安装面 0.0798 和机身平台 0.0760。

![柔顺版高度剖面](imgs/as2w_piperx_headmount_flex_profile.png)

机身顶面轮廓与支架立板/顶板、新旧安装板足迹的对比。

重新生成：

```powershell
python scripts/tools/render_as2w_piperx_headmount_views.py --variant flex
```

## 6. 训练任务与 Actor/Critic 隔离

注册任务（`.../wheeled/as2w_piperx_headmount_flex/__init__.py`）：

* `History-Adaptation-AS2W-PiperX-HeadMount-Flex-v0`
* `History-Adaptation-AS2W-PiperX-HeadMount-Flex-play-v0`
* `Visualize-AS2W-PiperX-HeadMount-Flex-v0`

6 个被动关节的处理：

* **actor 不可见**：不进入 policy 输入、不进入 history、不进入动作空间；
* **critic 默认可见**：`profile.py` 里 `INCLUDE_COMPLIANT_IN_CRITIC = True`，
  改成 `False` 即可做对照；
* `privileged_env_params_v4(..., excluded_joint_regex=r"^bracket_joint_.*")`
  把被动关节从 privileged 向量里排除，保持 54 维不变。

本地 1 环境冒烟结果：

| 项目 | 数值 |
|---|---|
| 仿真 DOF | 30（24 主动 + 6 被动） |
| action | 16 |
| policy 输入 | 83 |
| history | 70 × 10 |
| privileged | 54 |
| critic（含柔顺） | 152 = 98 + 54 |
| critic（不含柔顺） | 140 = 86 + 54 |

与原版同配置的训练命令（4096 环境 / 20k 迭代 / seed 42）：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task History-Adaptation-AS2W-PiperX-HeadMount-Flex-v0 \
  --headless --num_envs 4096 --seed 42 --max_iterations 20000 \
  --run_name headmount_flex_4096_20k
```

刚性版把 task 换成 `History-Adaptation-AS2W-PiperX-HeadMount-v0` 即可。

## 7. 下一步

1. 本机队列先跑刚性版 4096 环境、20k 迭代、seed 42，再跑柔顺版；
2. 柔顺版先用相同配置跑一版，再根据实机晃动幅度决定是否调刚度/阻尼；
3. 实机标定铝支架刚度/阻尼，替换占位值；
4. 导出 deploy policy，做刚性 vs 柔顺的 sim2sim 对比。
