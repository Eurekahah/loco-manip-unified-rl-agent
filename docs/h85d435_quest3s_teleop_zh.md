# H85D435 · Quest 3S 遥操使用与实现说明

更新于 2026-12-20。本文记录当前单环境 H85D435 VR 遥操的运行方式、手柄操作、控制实现和验证结果。

- [通用遥操及其他任务列表](teleop_checklist_zh.md)
- [视觉回传的原始设计与实现记录](quest3s_xlevr_usb_webrtc_plan_zh.md)
- [Fast Teleop 与 profiling](teleop_fast_path_zh.md)
- [AS2W 策略部署说明](as2w_deploy_sim2sim_sim2real_zh.md)

## 1. 启动遥操

当前推荐使用 Linux 宿主机、Isaac Sim 5.1 / Isaac Lab 2.3、Quest 3S 和 USB。示例使用 `isaaclab230-dev` 容器（host 网络及 host IPC），宿主机和容器共享仓库及 `/dev/shm`。

需要已经初始化的 `deep_robotics_model` 子模块和 H85D435 低层历史策略部署文件。默认路径为

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/exported_deploy/policy.pt
```

策略文件需另外准备。可通过容器环境变量 `RL_TRAINING_LOW_LEVEL_POLICY_AS2W_H85D435_TELEOP_HISTORY` 覆盖该路径。使用包括 history encoder 的部署态策略。

首次使用，在宿主机仓库根目录安装视频服务依赖，并确认 Quest 已启用 USB 调试且接受 ADB 授权。

```bash
uv venv --python /usr/bin/python3.12 ~/.cache/xlevr-media/venv
uv pip install --python ~/.cache/xlevr-media/venv/bin/python -r scripts/teleoperation/vr_media/requirements.txt
adb devices
```

终端一在宿主机执行

```bash
bash scripts/teleoperation/vr_media/launch_usb.sh camera
```

若媒体服务已在运行，继续使用现有服务。该脚本默认使用 WebCodecs，建立 USB TCP 8442/8443 反向转发，并在宿主机回环端口 8444 启动媒体服务。

终端二启动 TwoCylinder 任务。初次测试推荐 Balanced 分辨率和 Performance 渲染预设。

```bash
docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/teleoperation/teleop_m20_piper_vr.py \
  --task AS2W-PiperX-HeadMount-H85D435-TwoCylinder-Teleop-History-v0 \
  --num_envs 1 --headless \
  --fisheye-rig four --vr-display \
  --vr-quality balanced --vr-transport webcodecs \
  --vr-wrist-focus hold --rendering_mode performance
```

Quest 浏览器打开 `https://localhost:8443`，确认本机证书后选择 **Enter immersive robot view**。进入沉浸式会话后按右 B 标定手柄并开始控制。

TwoCylinder 任务要求把低圆台上的糖盒放到高圆台目标垫上。其他 H85D435 任务只需替换任务 ID，完整列表见通用遥操清单。结束时按 Ctrl+C 退出仿真，再退出媒体服务。媒体启动脚本只清理自己建立的 ADB 映射。

常用附加选项

| 选项 | 默认 | 行为 |
|---|---|---|
| `--vr-display` | 关闭 | 启用独立的头显全景和辅助图像 |
| `--vr-quality sd / balanced / hd` | hd | 画布 960×720 / 1440×1080 / 1920×1440 |
| `--rendering_mode performance` | balanced | 降低 RTX 渲染开销，保持选定画布尺寸 |
| `--no-vr-overview` | 第三视角开启 | 移除第三视角相机及面板 |
| `--no-vr-carry` | Carry 开启 | 保留夹持保持和原有三种控制模式，用于对照 |
| `--vr-carry-gain 0.5` | 1.0 | 调整姿态补偿强度，范围 0～1 |
| `--vr-carry-tau 0.35` | 0.35 s | 平滑参考姿态的时间常数，使用仿真控制时间 |
| `--vr-sim-slip` | 关闭 | 可选的仿真真值滑移诊断 |
| `--max-steps N` | 0 | 运行 N 个控制步后退出 |
| `--profile-json /tmp/vr_profile.json` | 无 | 将性能采样写入容器内 JSON |

WebRTC 是可选媒体路径，需要 TURN 配置。当前建议使用经过 USB 实测的 WebCodecs + H.264，其数据由 XLeVR WSS 代理。媒体和仿真应使用同一版本代码。

## 2. 手柄操作

下表适用于 H85D435 的 VR 入口。其他机器人及键盘入口保留各自的原有绑定。

| 手柄操作 | 功能 |
|---|---|
| 左摇杆 Y / X | 前后 / 横移 |
| 右摇杆 X | 转向 |
| 左握持键 | 机身姿态离合，按住时可移动或旋转左手 |
| 左扳机 | 按住持续升高机身 |
| 右握持键 | 机械臂离合，按住跟手，松开保持目标 |
| 右扳机 | 松开张开，按下闭合，行程调节驱动力上限 |
| 左摇杆按下 | 双指接触并按住右扳机时锁存夹持，再按解除 |
| 右摇杆按下 | 开关第三视角 |
| 右 A | 切换机械臂参考系与控制倍率 |
| 右 B | 开始控制、重新标定 |
| 左 X / Y | 重置任务 |
| 右握持键快速三击 | 自动收臂 |
| 收臂期间再次按下右握持键 | 中断收臂并继续跟手 |

底盘前进、横移最大命令均为 1 m/s，偏航最大命令为 1 rad/s。摇杆维持线性响应。H85D435 当前低层模型支持高度及俯仰控制，横滚目标受训练配置限制为零。

### 2.1 机械臂参考系

| HUD 模式 | 位置倍率 | 姿态倍率 | 控制参考 |
|---|---:|---:|---|
| BODY 1x | 1.0 | 1.0 | 机身 |
| WORLD 0.5x | 0.5 | 0.5 | 世界 |
| WORLD XYZ 0.3x | 0.3 | 锁定 | 世界 |
| CARRY 1x | 1.0 | 1.0 | 平滑姿态机身参考 |

无夹持保持时 A 循环 BODY → WORLD → WORLD XYZ → BODY。完成抓取并进入夹持保持后自动进入 CARRY。保持夹持时 A 循环 CARRY → WORLD → WORLD XYZ → BODY → CARRY，可在搬运结束后切换至精细模式进行放置。

若解除保持时仍处于 CARRY，则恢复进入 CARRY 前的普通模式。若已经切换至精细模式，保留当前模式。切换时从上一控制目标重新锚定，右手离合的冻结语义保持有效。

### 2.2 夹爪与夹持保持

H85D435 使用两个 prismatic 手指关节，各自最大行程 50 mm。当前仿真执行器每指驱动力上限为 10 N，位置刚度为 286 N/m，阻尼为 5 N·s/m。实际接触力还受物体、位置误差、动态接触和物理求解器影响。

VR 扳机读取连续行程 `t ∈ [0,1]`。`t ≤ 0.05` 时张开，否则闭合。

- 张开目标速度上限 0.10 m/s，闭合目标速度为 `0.02 + 0.06*t` m/s。
- 闭合驱动力上限为 `1 + 9*t` N，张开上限为 3 N，力上限以 10 N/s 变化。
- 接触前使用限速位置目标，接触后使用受限的虚拟弹簧目标，并维持对称的闭合目标。
- 双指接触力均超过 0.5 N 且仍按住扳机时，按下左摇杆锁存当前扳机行程。松开扳机后保持夹持，再按左摇杆解除。

HUD 中的 `L/R` 为仿真接触力，`Cap` 为每指驱动力上限，`H` 表示夹持保持，开度显示为两个关节位移绝对值之和。

运行时生成独立 USD 修正层，使用镜像后的第一根手指网格修复第二根手指的离群三角面，并为指面设置明确的仿真物理材质。原始 URDF、训练模型及资产子模块保持其版本。仿真刚体物体尚未包含压溃模型，10 N 也需要按真实夹爪规格重新标定。

### 2.3 自动收臂与中断

右握持键三次短按并松开，在 0.9 秒内完成。单次按住不超过 0.25 秒，间隔不超过 0.35 秒。点击期间手柄相对于起始位置移动不超过 35 mm，旋转不超过 15°。

收臂使用六个机械臂关节的默认姿态和五次平滑插值，最大规划关节速度为 1 rad/s，最短轨迹为 1.5 秒仿真时间。实际关节到位误差小于 2° 并稳定 0.2 秒后完成。执行期间暂停底盘行走和手柄末端跟随，保持机身目标及已有夹持。再次按下右握持键可立即取消轨迹并恢复跟手；X/Y 优先重置环境。

路径检查使用 URDF 碰撞网格包围盒采样与 PhysX 场景查询，运行时还检查异常接触、关节跟踪误差及超时。该检查是保守近似，完整自碰撞规划和携带物体的扫掠体尚未实现。

腕部 HUD 显示 `ARM RETURNING`、`HOME DONE`、`HOME CANCELLED`、`HOME BLOCKED` 或 `HOME FAILED`。WebSocket 将状态发送给浏览器并尝试手柄短震，支持情况取决于 WebXR 设备 API。恢复或取消后重新标定手柄。若实测末端已超出常规笛卡尔范围，交接时允许保持当前边界并向正常范围退回，禁止进一步向外扩大该边界。

## 3. 头显显示与控制实现

控制与媒体链路如下。

```text
Quest WebXR 手柄 → WSS/USB → VRLocoManipTeleop → 13 维高层命令
                                           ↓
                            TCP 参考系/Carry/Arm Home
                                           ↓
                               低层腿/轮策略 + IK + 夹爪

四路鱼眼 + 前视 + 腕部 + 第三视角 → RGB atlas → /dev/shm
                                      ↓
                          宿主 H.264 编码与 WSS → Quest
```

全景覆盖头显背景，垂直未覆盖区域保留黑色。左手前视与右手腕部面板跟随手柄位置并面向头显，不继承手柄自身旋转。第三视角跟随机身偏航，普通移动时显示机器人整体。H85D435 在精细世界模式或按住右离合时切换至夹爪侧向近景，按住离合时将两个辅助面板移至正前方。松开后延迟 1 秒恢复，1 秒内再次按下会延长显示时间。

腕部显示经过相机标定参数投影的 TCP 十字线，TCP 相对于 `gripper_base` 的局部偏移为 (0, 0, 0.165) m。还显示夹持状态及 IK 跟踪误差、关节限位和奇异位型提示。

| 实现文件 | 主要职责 |
|---|---|
| `scripts/teleoperation/teleop_m20_piper_vr.py` | 场景、VR 输入、控制与相机媒体入口 |
| `scripts/teleoperation/h85_teleop.py` | H85 USD 修正、连续夹爪、TCP 参考系与 HUD |
| `scripts/teleoperation/h85_arm_home.py` | 关节空间收臂、障碍检查、取消与交接 |
| `scripts/teleoperation/carry_attitude.py` | 独立的 IMU 姿态补偿算法 |
| `scripts/teleoperation/fast_teleop.py` | 物理热路径及实际渲染帧回调 |
| `source/rl_training/rl_training/devices/vr_loco_manip_teleop.py` | 手柄命令、离合、点击事件与回传 |
| `source/rl_training/rl_training/xtrainer_utils/XLeVR/web-ui/` | WebXR 输入、视频解码及头显面板 |

### 3.1 Carry 姿态补偿与部署边界

Carry 读取机身坐标系中的单位重力向量，由此估计俯仰和横滚，构造同偏航的低通参考姿态。设置实际倾斜旋转为 `R_B`，平滑参考旋转为 `R_S`，TCP 目标为 `p_S`，则补偿后的机身系目标为

```text
p_B = R_B^T R_S p_S
R_B_TCP = R_B^T R_S R_S_TCP
```

在当前实现中，位置补偿限幅为 60 mm，旋转补偿限幅为 10°，旋转向量更新速度不超过 2 rad/s。姿态扰动低于 0.5° 时采用零补偿，0.5°～1.5° 平滑增加至完整补偿，避免对微小姿态抖动过度响应。慢速姿态变化逐渐跟随参考低通，正常前进、横移和偏航继续跟随机身。

`carry_attitude.py` 仅依赖 PyTorch 和标准库，可作为独立模块复用。实机可从 IMU 融合姿态四元数计算机身系重力投影，再以实际控制周期调用 `CarryAttitude.update()`。仿真中使用 robot 的 `projected_gravity_b` 对应此输入。Carry 联动采用操作者的夹持保持状态，真实部署需由高层手柄锁存逻辑提供该状态；当前仿真中的接触力门控和收臂场景查询需要单独移植。

当前 Carry 尚未补偿机身真实平移和垂直升降扰动。实机没有经过验证的轮地接触和机身高度估计，因此第一版只启用姿态补偿。主动防滑、自动增力及基于物体真实位姿的在线滑移诊断均不属于 Carry 的控制输入。

## 4. 性能与验证结果

测试在本机 Ryzen 9 5900HX、RTX 3080 16 GB、32 GB 内存，单环境 CPU 物理和 20 ms 仿真控制周期下完成。

### 4.1 性能

实时因子采用仿真控制周期除以实测平均墙钟控制周期计算。头显刷新率、视频解码帧率及实际新场景渲染频率各自独立。

| H85D435 TwoCylinder 配置 | 平均控制周期 | 平均控制频率 | 实时因子 |
|---|---:|---:|---:|
| 无相机基线 | 13.42 ms | 74.5 Hz | 1.49 |
| 优化前 Balanced | 65.35 ms | 15.3 Hz | 0.31 |
| 只在新渲染帧时处理相机及 HUD | 37.72 ms | 26.5 Hz | 0.53 |
| 本版 Balanced，第三相机按需更新 | 32.73 ms | 30.6 Hz | 0.61 |
| 本版 Balanced 分辨率 + Performance 渲染 | 29.21 ms | 34.2 Hz | 0.68 |

本版静态 VR 性能测试各运行 200 个控制步，实际新场景渲染频率分别约为 7.8 Hz 和 8.8 Hz。VR 主循环只在实际渲染时更新第三相机位姿、读取相机、制作 HUD 及发布图像。控制和夹爪状态仍每 20 ms 仿真步更新。在不关闭相机的情况下，仍有同步 RTX 渲染开销，尚未达到实时因子 1。

### 4.2 搬运及控制

下列是预先对准糖盒的单次搬运对照，便于区分人工对准误差。它们不是完整抓取放置任务的统计成功率。

| 工况 | BODY | Carry |
|---|---|---|
| 0.2 rad/s 转身及 0.10 m/s 横移 | 未掉落 | 未掉落 |
| 0.5 rad/s 转身及 0.25 m/s 横移 | 掉落 | 掉落 |
| 较快搬运 TCP 高频位置 RMS | 4.55 mm | 4.42 mm |
| 较快搬运 TCP 世界系加速度 RMS | 6.42 m/s² | 6.08 m/s² |

低速工况中部分扰动指标增加，实际搬运稳定性仍需持续验证。低幅姿态抖动下过度补偿可能增大机械臂扰动，因此本版采用上述渐进补偿参数。对于幅度 5°、频率 1.5 Hz 的模拟俯仰信号，算法层目标角度 RMS 从 3.54° 降至 1.05°；该结果不等同于实际机械臂的闭环跟踪精度。

另外已验证三种普通模式对应的 TCP 位移倍率、收臂轨迹到位、中断后目标连续性、Carry 进入和退出目标连续性、H.264 画布与 HUD 发布。实际佩戴体验已经过多轮操作者反馈，实机振动能力、端到端动作到光子延迟及实机 Carry 补偿尚未量化。

## 5. 回归测试与排查

当前整理版本的遥操回归测试 84 项全部通过，使用推荐 Performance 配置的完整 VR 相机链路冒烟测试 100 步正常结束。

在已安装 Isaac Lab 和项目的容器内，进入仓库根目录运行

```bash
docker exec isaaclab230-dev /isaac-sim/python.sh -m pytest -q tests/teleop
```

无相机控制冒烟测试

```bash
docker exec isaaclab230-dev /isaac-sim/python.sh \
  scripts/teleoperation/teleop_m20_piper_vr.py \
  --task AS2W-PiperX-HeadMount-H85D435-TwoCylinder-Teleop-History-v0 \
  --headless --num_envs 1 --fisheye-rig none --max-steps 100
```

CPU / GPU 资源允许时，用第 1 节 VR 命令附加 `--max-steps 200 --profile-json /tmp/vr_profile.json` 做完整相机冒烟测试。

| 现象 | 排查 |
|---|---|
| Quest 无页面 | 检查 ADB 授权、8442/8443 reverse、容器 host 网络及本机证书 |
| 页面有控制但无图像 | 检查媒体服务 8444、host IPC、`--vr-display` 及双方代码版本 |
| 抓取后没有进入 Carry | 确认双指接触、扳机仍按下、左摇杆按下及 `--vr-carry` 开启 |
| Carry 不补偿微小晃动 | 查看 COMP 数值及 0.5° 渐进补偿起点 |
| HOME BLOCKED | 调整机械臂与环境相对位置后重试 |
| 姿态跟踪困难 | 切换 WORLD XYZ，观察关节限位提示，必要时三击右离合恢复 |
| 视频更新较慢 | 优先试 Balanced + Performance，必要时关闭第三相机或改用 SD |

目前仍值得进一步研究低层主动驻车、实机高度估计、视觉链路延迟和完整搬运成功率。继续优化时保留操作者的线性摇杆习惯及可中断的控制权交接。
