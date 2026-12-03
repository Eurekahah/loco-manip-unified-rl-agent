# AS2-W X + Piper X HeadMount + 前置低位 D435 支架

> **注意**：本文记录的是上一轮“仅 D435 背板”迭代。用户最终指定的整套
> `AS2_H85_D435.step` 平台集成见
> [`as2w_piperx_headmount_h85d435_zh.md`](as2w_piperx_headmount_h85d435_zh.md)。

**资产**：`deep_robotics_model/AS2W_PiperX_HeadMount_D435/`

**状态**：URDF、独立支架 URDF、Isaac USD、任务注册和 HeadMount checkpoint
播放测试均已完成。原 `AS2W_PiperX` 与 `AS2W_PiperX_HeadMount` 资产未改动。

## 1. 结论与交付物

支架来自：

```text
deep_robotics_model/前置D435低位版/AS2_H85_D435_背板.step
```

已转成整套固定连接件并装到现有 HeadMount 整机上：

```text
base_link
  -> d435_head_adapter_link       (fixed, 6061-T6 台阶转接板, 146.75 g)
  -> d435_bracket_link            (fixed, 原 D435 折弯背板, 21.93 g)
  -> d435_camera_link             (fixed, D435 25 x 90 x 25 mm 包络, 72 g)

base_link
  -> arm_base_link                (fixed, Piper X 基座, 0.215 0 0.1475)
```

主要文件：

| 文件 | 用途 |
|---|---|
| `deep_robotics_model/AS2W_PiperX_HeadMount_D435/urdf/AS2W_PiperX_HeadMount_D435.urdf` | 整机 31 links / 30 joints |
| `deep_robotics_model/前置D435低位版/urdf/d435_bracket.urdf` | 独立支架 + D435 包络，2 links / 1 joint |
| `deep_robotics_model/AS2W_PiperX_HeadMount_D435/d435_mass_properties.json` | 质量、CoM、惯量和装配坐标 |
| `scripts/tools/build_as2w_piperx_headmount_d435.py` | 从 STEP 重建全部文件 |

## 2. 为什么臂基座改成 `(0.215, 0, 0.1475)`

CAD 给出的关系是：

```text
支架基准 x - Piper X 臂基座 x = 39 mm
```

原 HeadMount 的臂基座在 `(0.20, 0, 0.145)`。直接保留这个位置时，支架基准会落在
`x = 0.239 m`，无法让背板四颗 M3 叉脚孔同时落在新加工的两条安装轨上。最终把
支架基准放在 `(0.254, 0, 0.145)`，由此得到：

```text
arm base          = (0.2150, 0, 0.1475)
bracket datum     = (0.2540, 0, 0.1450)
bracket - arm     = 0.0390 m
```

即：**臂基座向前移动 15 mm、向上移动 2.5 mm**。这与 CAD 关系、支架叉脚孔和
转接板的台阶高度同时吻合。

| 项目 | 原 HeadMount | D435 版 |
|---|---:|---:|
| `base_to_arm.x` | 0.2000 m | **0.2150 m** |
| `base_to_arm.z` | 0.1450 m | **0.1475 m** |
| 支架/相机安装基准 | 无 | 0.2540 m / 0.1450 m |
| 新增固定附件质量 | 0 | **240.68 g** |

### 2.1 为什么新增一块台阶转接板

实际 `base_link.STL` 前部是窄拱形传感器头罩，不是 CAD 名义平台那种 120 mm 宽的
平甲板。原支架叉脚跨距为 110 mm，不能直接落在头罩上。因此新增 6061-T6 台阶
转接板，几何组成如下：

| 区域 | 尺寸 / 位置（adapter 系） | 作用 |
|---|---|---|
| 左右安装轨 | 69 x 26 x 8 mm，y = +/-47 mm，z = 0.137..0.145 | 承接支架四颗 M3 叉脚 |
| 中央台面 | 59 x 68 x 4 mm，z = 0.1435..0.1475 | 承接 Piper X 臂座并与其底面共面 |
| 后横梁 | 10 x 120 x 8 mm，z = 0.137..0.145 | 连接两条安装轨并压在原头罩上方 |

转接板包围盒为 `x = 0.205..0.274`、`y = +/-0.06`、`z = 0.137..0.1475 m`。
四颗支架 M3 孔落在 `x = 0.248 / 0.260`、`y = +/-0.055 m`，正好位于左右安装轨上。

## 3. 坐标与几何

所有坐标均在 `base_link` 系（m）：

| link / 基准 | 原点 | 物理范围 | 说明 |
|---|---|---|---|
| `arm_base_link` | `(0.2150, 0, 0.1475)` | 臂座底面 z = 0.1475 | 与原臂关节/网格完全一致 |
| `d435_head_adapter_link` | `(0.2050, 0, 0.1370)` | x 0.205..0.274, y +/-0.06, z 0.137..0.1475 | 新增铝转接板 |
| `d435_bracket_link` | `(0.2540, 0, 0.1450)` | x 0.242..0.2765, y +/-0.06, z 0.145..0.1745 | STEP 背板 |
| `d435_camera_link` | `(0.2765, 0, 0.1640)` | x 0.2765..0.3015, y +/-0.045, z 0.1515..0.1765 | 镜头朝 `+X` |

固定关节：

```text
base_to_arm:                  (0.2150, 0, 0.1475)
base_to_d435_head_adapter:    (0.2050, 0, 0.1370)
d435_head_adapter_to_bracket: (0.0490, 0, 0.0080)
d435_bracket_to_camera:       (0.0225, 0, 0.0190)
```

支架基准就是原 STEP 四颗 M3 叉脚孔的中心平均位置。相机 link 原点在 D435 后表面
中心，实体从 `x = 0` 延伸到 `x = 0.025 m`。

## 4. 质量、惯量与摩擦

材料按 6061-T6 密度 `2.70 g/cm^3` 计算；相机按 72 g 包络计算。

| link | 质量 | CoM（link 系，m） | 主惯量 diag（kg m^2） |
|---|---:|---|---|
| `d435_head_adapter_link` | 0.1467504 kg | `(0.0307658, 0, 0.00532867)` | `(2.24593e-4, 6.63552e-5, 2.88493e-4)` |
| `d435_bracket_link` | 0.0219333 kg | `(0.0163204, 0, 0.00948444)` | `(2.24285e-5, 3.28735e-6, 2.18980e-5)` |
| `d435_camera_link` | 0.072 kg | `(0.0125, 0, 0)` | `(5.235e-5, 7.5e-6, 5.235e-5)` |

支架惯量还包含 `ixz = -8.8831e-7 kg m^2`；转接板包含 `ixz = -1.7030e-6 kg m^2`。
完整 3 x 3 张量见 `d435_mass_properties.json`。

| link | 静摩擦 | 动摩擦 | 恢复系数 | kp / kd |
|---|---:|---:|---:|---:|
| `d435_head_adapter_link` | 0.60 | 0.45 | 0.05 | 1e6 / 100 |
| `d435_bracket_link` | 0.60 | 0.45 | 0.05 | 1e6 / 100 |
| `d435_camera_link` | 0.50 | 0.40 | 0.05 | 1e6 / 100 |

Isaac 任务把新增三件从 HeadMount 的质量、惯量、材质随机化中排除，再在 startup
阶段写入上述固定值。播放环境实测质量分别为 `0.1467504 / 0.0219333 / 0.072 kg`，
材质分别为 `0.60/0.45`、`0.60/0.45`、`0.50/0.40`。

## 5. 对齐与干涉校核

对 `base_link.STL` 在转接板实际足迹内做向下射线扫描：

| 区域 | 机头最高点 | 对应铝件下表面 | 最小净空 |
|---|---:|---:|---:|
| 左右安装轨 | 0.12850 m | 0.13700 m | 8.5 mm |
| 中央台面 | 0.13193 m | 0.14350 m | 11.6 mm |
| 后横梁 | 0.13249 m | 0.13700 m | **4.5 mm** |
| 支架叉脚 | 0.12424 m | 0.14500 m | 20.8 mm |
| 相机投影区 | 0.12135 m | 0.15150 m | 30.2 mm |

按最近表面距离复核，转接板到 `base_link` 的最小距离约 **4.6 mm**。支架、相机到
机身的最小距离分别约 18 mm、26 mm。对 STEP/STL 做包含性抽样检查，未检出新增件
与机身、臂座、相机或彼此之间的体积穿插；叉脚底面、安装轨顶面、臂座底面和中央
台面之间是设计的共面贴合。

需要注意：臂座底面、支架叉脚上表面和中央台面都在 `z = 0.1475 m`。臂座 80 mm
宽度会压到两侧叉脚各约 6 mm 的窄条，但四颗 M3 紧固孔在 `y = +/-55 mm`，位于臂座
足迹之外。实机装配时应先固定 D435 背板，再上臂座，并按 CAD 说明检查螺钉退出空间。

![整机四视图](imgs/as2w_piperx_headmount_d435_views.png)

上排零位，下排 ready 位。灰色 = AS2-W，红色 = Piper X 基座，橙色 = 机械臂，
浅蓝 = 台阶转接板，深蓝 = D435 背板，黑色 = D435 包络。

![D435 安装侧视特写](imgs/as2w_piperx_headmount_d435_side_detail.png)

![机头顶面轮廓与安装足迹](imgs/as2w_piperx_headmount_d435_profile.png)

## 6. Isaac Sim 测试

### 6.1 几何探针

```powershell
conda run --no-capture-output -n env_isaac_lab cmd /c ^
  "%TEMP%\run_isaaclab.bat -p scripts\tools\probe_headmount_geometry.py ^
   --task Visualize-AS2W-PiperX-HeadMount-D435-v0 --headless --steps 10"
```

实测结果：

| 项目 | 结果 |
|---|---|
| active joints | 24 |
| bodies | 31（原 28 + 三个 D435 附件） |
| action | 16 |
| `arm_base - base` | `(0.215000, 0, 0.147500)` |
| adapter / bracket / camera | `(0.205000,0,0.137000)` / `(0.254000,0,0.145000)` / `(0.276500,0,0.164000)` |
| 10 步站立高度 | 0.448279 m；原 HeadMount 0.448306 m，差 0.03 mm |

`arm_link6/visuals` 是 HeadMount 原资产已有的未解析 visual 引用；原 HeadMount 在
同一探针下也会打印同样告警，不影响碰撞、质量或控制。

### 6.2 HeadMount checkpoint 直接播放

checkpoint：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount/
  2026-11-29_22-21-37_headmount_rigid_20k_1460/model_19999.pt
```

播放命令：

```powershell
conda run --no-capture-output -n env_isaac_lab cmd /c ^
  "%TEMP%\run_isaaclab.bat -p scripts\reinforcement_learning\rsl_rl\play.py ^
   --task History-Adaptation-AS2W-PiperX-HeadMount-D435-play-v0 ^
   --num_envs 1 --headless --max_steps 600 --checkpoint ^
   D:\nvidia-isaac-sim\loco-manip-unified-rl-agent\logs\rsl_rl\history_anchor_as2w_piperx_headmount\2026-11-29_22-21-37_headmount_rigid_20k_1460\model_19999.pt"
```

加载与运行结果：

| 项目 | 结果 |
|---|---|
| policy | 83 |
| critic | 140 |
| history | 70 x 10 = 700 |
| privileged | 54 |
| action | 16 |
| 播放长度 | 600 policy steps（约 12 s 仿真） |
| 终止次数 | **0** |
| 机身高度 | mean 0.3645 m，min 0.3500 m，max 0.4485 m |
| 最大倾角 | 21.29 deg |

播放配置带前进速度和机身 pitch 命令，因此平均高度低于纯站立高度，但 600 步内没有
摔倒或超时终止。录像和抽帧：

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount/
  2026-11-29_22-21-37_headmount_rigid_20k_1460/videos/play/rl-video-step-0.mp4
```

![HeadMount checkpoint 播放抽帧](imgs/as2w_piperx_headmount_d435_play_frames.png)

### 6.3 任务注册

```text
History-Adaptation-AS2W-PiperX-HeadMount-D435-v0
History-Adaptation-AS2W-PiperX-HeadMount-D435-play-v0
Visualize-AS2W-PiperX-HeadMount-D435-v0
```

任务包：

```text
source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/as2w_piperx_headmount_d435/
```

24 个主动关节的名称、顺序、轴、限位和 actuator 布局与 HeadMount 完全一致，因此
checkpoint 的 policy/critic/history/privileged 维度不变。仅固定基座位姿、末端命令
几何和三个固定附件不同。

## 7. 当前限制

1. 支架和转接板按**刚性 fixed joint** 建模，没有模拟铝件柔性、螺栓预紧和振动模态。
2. D435 是 25 x 90 x 25 mm 包络，没有建模镜头、USB-C、线束、螺钉和真实外壳细节。
3. 新增总质量 240.68 g 不含紧固件、线束和实际相机安装板误差。
4. checkpoint 是直接复用 HeadMount 模型，没有针对 D435 版重新训练。当前验证的是
   加载兼容性和 600 步稳定性，不代表末端位姿精度已经在实机上验证。
5. 该模型用于样机试装和仿真评审，不是已认证加工图。加工前仍需按 6061-T6 工艺、
   公差、螺纹深度和厂家承载限制出正式图纸。
6. 原始 CAD 说明中的 H85 名义甲板方案仍可作为后续替代：支架基准
   `(0.187, 0, 0.089)`、臂基座 `(0.148, 0, 0.0915)`，同样保持 39 mm 关系。本次
   当前机身的实际头罩高度不足以直接使用该甲板，因此采用台阶转接板。
7. 原始 CAD 说明明确：**厂家不建议把头部作为承力路径**，前转接桥会参与传递俯仰
   力矩，背部六孔的额定力矩也**尚未经厂家确认**。带臂行走时的支架承载、振动寿命和
   螺钉防松不能只靠静态装配校核，实机加工前必须向厂家确认接口额定值并做振动/载荷
   试验。

## 8. 重建与渲染

```powershell
C:\Users\autolab\miniconda3\python.exe scripts\tools\build_as2w_piperx_headmount_d435.py --force
C:\Users\autolab\miniconda3\python.exe scripts\tools\render_as2w_piperx_headmount_views.py --variant d435
```

构建脚本不会写回原 HeadMount 或原始 AS2W_PiperX 目录。
