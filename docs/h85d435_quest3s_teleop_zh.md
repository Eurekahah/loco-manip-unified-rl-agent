# H85D435 · Quest 3S 遥操使用与实现说明

更新于 2026-12-20。本文记录当前单环境 H85D435 VR 遥操的运行方式、手柄操作、控制实现和验证结果。

- [通用遥操及其他任务列表](teleop_checklist_zh.md)
- [视觉回传的原始设计与实现记录](quest3s_xlevr_usb_webrtc_plan_zh.md)
- [Fast Teleop 与 profiling](teleop_fast_path_zh.md)
- [AS2W 策略部署说明](as2w_deploy_sim2sim_sim2real_zh.md)

## 1. 启动遥操

当前支持 Linux 宿主机、Isaac Sim 5.1 / Isaac Lab 2.3、Quest 3S 的 USB 和局域网 Wi-Fi 遥操。示例使用 `isaaclab230-dev` 容器（host 网络及 host IPC），宿主机和容器共享仓库及 `/dev/shm`。

需要已经初始化的 `deep_robotics_model` 子模块和 H85D435 低层历史策略部署文件。默认路径为

```text
logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/exported_deploy/policy.pt
```

策略文件需另外准备。可通过容器环境变量 `RL_TRAINING_LOW_LEVEL_POLICY_AS2W_H85D435_TELEOP_HISTORY` 覆盖该路径。使用包括 history encoder 的部署态策略。

首次使用，在宿主机仓库根目录安装视频服务依赖。USB 模式还需要 Quest 启用 USB 调试并接受 ADB 授权。

```bash
uv venv --python /usr/bin/python3.12 ~/.cache/xlevr-media/venv
uv pip install --python ~/.cache/xlevr-media/venv/bin/python -r scripts/teleoperation/vr_media/requirements.txt
```

USB 模式先执行 `adb devices` 确认设备授权。

终端一在宿主机执行

```bash
bash scripts/teleoperation/vr_media/launch_usb.sh camera
```

若媒体服务已在运行，继续使用现有服务。该脚本默认使用 WebCodecs，建立 USB TCP 8442/8443 反向转发，并在宿主机回环端口 8444 启动媒体服务。

纯 Wi-Fi 模式在终端一改用以下命令，无需 ADB 设备或 USB 连接。

```bash
bash scripts/teleoperation/vr_media/launch_media.sh wifi camera
```

两个模式使用同一个媒体服务，二选一启动。Wi-Fi 和 Orin NX 部署详见 [无线与离线部署](#6-无线与-jetson-orin-nx-离线部署)。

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

USB 模式下 Quest 浏览器打开 `https://localhost:8443`，Wi-Fi 模式打开 `https://<主机无线网卡 IPv4>:8443`。确认本机证书后选择 **Enter immersive robot view**。进入沉浸式会话后按右 B 标定手柄并开始控制。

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

当前整理版本的遥操回归测试 93 项全部通过，使用推荐 Performance 配置的完整 VR 相机链路冒烟测试 100 步正常结束。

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
| Quest 无页面 | Wi-Fi 检查 IP、UFW 防火墙、VPN、客户端隔离及端口监听；USB 检查 ADB 授权、8442/8443 reverse；两种模式均检查容器 host 网络及证书 |
| 页面有控制但无图像 | 检查媒体服务 8444、host IPC、`--vr-display` 及双方代码版本 |
| 抓取后没有进入 Carry | 确认双指接触、扳机仍按下、左摇杆按下及 `--vr-carry` 开启 |
| Carry 不补偿微小晃动 | 查看 COMP 数值及 0.5° 渐进补偿起点 |
| HOME BLOCKED | 调整机械臂与环境相对位置后重试 |
| 姿态跟踪困难 | 切换 WORLD XYZ，观察关节限位提示，必要时三击右离合恢复 |
| 视频更新较慢 | 优先试 Balanced + Performance，必要时关闭第三相机或改用 SD |

目前仍值得进一步研究低层主动驻车、实机高度估计、视觉链路延迟和完整搬运成功率。继续优化时保留操作者的线性摇杆习惯及可中断的控制权交接。


## 6. 无线与 Jetson Orin NX 离线部署

### 6.1 Wi-Fi 连接故障与修复记录（2026-12-20）

主机与 Quest 分别为 `192.168.31.148/24`、`192.168.31.235/24`，连接同一 5 GHz Wi-Fi。双向 ping 正常，USB reverse 正常，但 Quest 无法通过 Wi-Fi 建立 8442/8443 TCP 连接。主机 UFW 已启用且默认拒绝入站连接。放行这两个端口后，用户确认无线遥操恢复正常。主机 IP 可能随 DHCP 改变，实际配置应使用当前网段。

```bash
sudo ufw status verbose
sudo ufw allow from 192.168.31.0/24 to any port 8443 proto tcp
sudo ufw allow from 192.168.31.0/24 to any port 8442 proto tcp
ss -lntp | grep -E '844[234]'
```

8443 为 HTTPS 页面，8442 为 WSS 控制和 `/h264` 视频连接，8444 为宿主机回环媒体服务。8444 不需要对局域网开放。正常运行时 8442/8443 监听 `0.0.0.0` 或实际无线地址，8444 监听 `127.0.0.1`。容器使用 host 网络和共享 `/dev/shm`（host IPC）。Wi-Fi 下服务器的 8442 已建立连接应显示 Quest 局域网 IP；USB reverse 显示回环地址。

| 现象 | 处理 |
|---|---|
| 同 Wi-Fi、能 ping 但连接超时 | 优先检查 UFW 入站规则及 TCP 8442/8443 是否监听 |
| 两端 ping 不通 | 核对网段、SSID、AP 客户端隔离和热点配置 |
| Quest 连接 VPN 后访问异常 | Clash Meta 等 VPN/TUN 可能改变局域网路由，设置私网直连或临时关闭 VPN；本次关闭 VPN 后仍超时，最终确认为主机防火墙 |
| HTTPS 页面能开但手柄无响应 | 检查 8442 WSS、证书、浏览器控制台及是否进入 WebXR 会话，确认右 B 标定 |
| 手柄正常但无图像 | 检查 8442 的 `/h264` WSS、8444 服务、编码器日志、共享内存及 `--vr-display --vr-transport webcodecs` |
| 图像卡顿 | 检查无线干扰、信号、重传、编码耗时和实际源帧率；必要时选独立 5 GHz 信道及 Balanced 画布 |
| 头显提示网络无互联网 | 保持连接机器人热点，避免自动切换 Wi-Fi；用完整 HTTPS 局域网 IP 访问 |

本机 Quest 浏览器实测安全上下文 `isSecureContext=true`，`navigator.xr` 存在，A-Frame 和字体均从本地服务加载，资源记录无外部地址。`vendor/` 下的 A-Frame、Roboto 字体及纹理必须随部署复制。WebCodecs 无需 TURN/STUN、外部 DNS 或公网访问。无互联网的真机热点完整验证仍待执行。

### 6.2 HTTPS 自签名证书

对于自用 Quest，现有自签名证书已实测能够进入安全上下文，直接使用浏览器的高级/继续访问即可。证书例外通常会在浏览器会话或一定有效期内记住，刷新不一定每次都要确认；更换 IP、证书、浏览器数据或浏览器版本后可能重新提示。HTTPS/WSS 和 WebXR 必须同时可用，若浏览器禁止继续访问或 `navigator.xr` 不可用，则需建立可信证书。

当前仓库证书 CN 为 localhost，无 SAN；它有证书名称不匹配与自签名信任两类问题。自签名证书加入正确 SAN 能消除名称不匹配，但依然可能显示颁发者不受信任。现有证书自用可保留，正式部署建议每台机器人生成自己的证书及私钥。仓库已有私钥不适合作为多台设备或不受控网络上的身份凭证。

新版本支持环境变量 `XLEVR_CERTFILE` 和 `XLEVR_KEYFILE` 同时覆盖 HTTPS 和 WSS 的证书，无需修改仓库文件。固定 IP 例如 `192.168.50.1`，在 Orin 上生成证书：

```bash
mkdir -p ~/.config/xlevr/tls
chmod 700 ~/.config/xlevr/tls
openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 365 \
  -keyout ~/.config/xlevr/tls/key.pem \
  -out ~/.config/xlevr/tls/cert.pem \
  -subj '/CN=robot-vr' \
  -addext 'subjectAltName=DNS:localhost,DNS:robot-vr,IP:127.0.0.1,IP:192.168.50.1'
chmod 600 ~/.config/xlevr/tls/key.pem
export XLEVR_CERTFILE="$HOME/.config/xlevr/tls/cert.pem"
export XLEVR_KEYFILE="$HOME/.config/xlevr/tls/key.pem"
```

在启动 XLeVR 控制服务的进程环境中设置上述变量。容器需挂载证书目录并传入容器内路径（例如 `docker exec -e XLEVR_CERTFILE=/mounted/tls/cert.pem -e XLEVR_KEYFILE=/mounted/tls/key.pem ...`，前提是目录已挂载）。HTTPS/WSS 使用同一个证书，重启服务后生效。检查 `openssl x509 -in "$XLEVR_CERTFILE" -noout -dates -ext subjectAltName`。生成操作会覆盖指定证书文件，已有证书需要保留时改用新的目录。

如果希望彻底取消提示，可在自己的设备上建立私有 CA，以该 CA 签发带 IP SAN 的服务器证书，再把 CA 的公开根证书导入 Quest 的受信任证书存储（Quest 系统与浏览器版本可能限制导入或信任用户 CA，需实机确认）。整个流程可以离线完成，不需要公网证书或公网域名。私钥只保存在签发或服务设备，头显只需要根证书。是否建立 CA 取决于浏览器是否允许现有自签名证书例外；目前无需强制切换。

### 6.3 Wi-Fi 与 USB 实测（2026-12-20）

使用同一主机及 Quest 浏览器的 Wi-Fi 地址、USB localhost 地址，各两轮。HTTPS 小请求每轮 15 次，下载约 1.28 MB 本地资源每轮 5 次；H.264 媒体连接每轮 8 秒，HD 画布 1920×1440，目标 12 Mbps。媒体测试使用临时 `/h264` 接收客户端，未测硬件解码和屏幕光子延迟。HTTPS 小请求使用带查询参数的配置路径，返回小型 HTTP 响应（404），可比较往返请求开销。

| 指标 | Wi-Fi 5 GHz | USB reverse |
|---|---:|---:|
| 小请求中位数 | 约 28 ms | 约 11 ms |
| 文件下载中位数 | 约 169 ms | 约 23 ms |
| 有效下载速率 | 约 60 Mbps | 约 450 Mbps |
| 实际 H.264 接收帧率 | 7.34～7.46 FPS | 7.23～7.25 FPS |
| 接收码率 | 1.62～1.69 Mbps | 1.62～1.63 Mbps |
| 帧到达间隔 P95 | 323～336 ms | 157～159 ms |
| 相邻帧到达间隔与源时间戳间隔绝对差 P95 | 183～194 ms | 26～28 ms |

当前视频码率明显低于无线带宽，平均帧率接近，Wi-Fi 抖动较大。无线表现会随 AP、信道、干扰及距离而变化。真实 Orin 热点需再做相同测试，并测相机曝光至头显显示延迟。

### 6.4 Orin NX 热点、媒体和真机接入清单

1. 使用支持 AP 模式及 5 GHz 的 Wi-Fi 网卡/天线。`iw list` 中确认 AP 支持和可用信道。JetPack/Ubuntu 使用 NetworkManager 时，可创建固定 IP 热点（将 `wlan0` 替换为实际接口）：

   ```bash
   sudo nmcli connection add type wifi ifname wlan0 con-name Robot-VR ssid Robot-VR
   sudo nmcli connection modify Robot-VR 802-11-wireless.mode ap 802-11-wireless.band a \
     ipv4.method shared ipv4.addresses 192.168.50.1/24 ipv6.method disabled \
     wifi-sec.key-mgmt wpa-psk
   sudo nmcli --ask connection up Robot-VR
   ```

   按提示设置强密码。检查 `ip -4 addr show wlan0`，Quest 连接后应取得 `192.168.50.x` 地址。共享模式提供 DHCP，外网默认路由是否存在不影响局域网 IP 访问。若 UFW 已启用，按实际网段放行 8442/8443，并确认热点 DHCP UDP 67 可达。示例 `sudo ufw allow from 192.168.50.0/24 to any port 8443 proto tcp`，8442 同理；若 DHCP 被防火墙阻断，使用 `sudo ufw allow in on wlan0 to any port 67 proto udp`。选择当地允许且干扰较小的信道；必要时改用 `hostapd` 和 DHCP 服务或独立路由器。
2. 在 Orin NX（JetPack 6 / Linux aarch64）确认系统 GStreamer 和 NVIDIA 插件。JetPack 版本与 Python ABI 须匹配，使用系统 Python 的 venv 并允许系统 site-packages：

   ```bash
   sudo apt install python3-venv python3-gi gir1.2-gstreamer-1.0 gstreamer1.0-tools \
     gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad
   gst-inspect-1.0 nvvidconv
   gst-inspect-1.0 nvv4l2h264enc
   gst-inspect-1.0 h264parse
   python3 -c 'import gi; gi.require_version("Gst", "1.0"); from gi.repository import Gst; Gst.init(None)'
   python3 -m venv --system-site-packages ~/.cache/xlevr-media/venv
   ~/.cache/xlevr-media/venv/bin/pip install -r scripts/teleoperation/vr_media/requirements.txt
   ```

   `nvvidconv` / `nvv4l2h264enc` 来自 JetPack Multimedia API/GStreamer 组件；若缺失，安装与当前 JetPack/L4T 匹配的 `nvidia-l4t-gstreamer` 等 NVIDIA 软件包。若完全离线，先准备对应 aarch64/系统 Python 版本的 apt 包及 pip wheel（包括 PyAV、aiortc、aiohttp、numpy 依赖）。实际使用 Python 版本和可用 wheel 需在 JetPack 上确认。
3. 启动媒体服务（不需要连接 USB）：

   ```bash
   XLEVR_MEDIA_ENCODER=jetson bash scripts/teleoperation/vr_media/launch_media.sh wifi camera
   ```

   默认 `auto` 在存在 `/etc/nv_tegra_release` 时选择 `jetson`，普通 NVIDIA PC 使用 `h264_nvenc`。`jetson` 走 GStreamer appsrc → I420 → nvvidconv/NVMM → `nvv4l2h264enc` → h264parse → appsink，输出 Annex B、单 access unit、无 B 帧、每 15 帧 IDR 和重复 SPS/PPS，沿用现有 WSS 包格式。仅 WebCodecs 路径使用这套编码器，WebRTC 仍为原有 aiortc 路径。`XLEVR_MEDIA_ENCODER=libx264` 可显式用于 CPU 回退对照。媒体进程启动后打印实际编码器名；硬件插件缺失会报错，不会静默改用 CPU。
4. 真机控制服务需要在 Orin 上完成 XLeVR HTTPS/WSS 控制入口、相机采集（真实鱼眼/D435）、标定及图像拼接、机器人控制协议和已导出的低层策略推理。现有 `AtlasPublisher` 的共享文件协议 `/dev/shm/xlevr-rgb-atlas` 可复用，真实相机发送端需按同一布局发布 RGB、单调时钟时间戳和帧序号。容器部署需对应 GPU/视频设备及 NVIDIA runtime、host 网络/IPC 或显式共享 `/dev/shm`。Isaac Sim 仿真入口不是 Orin 上的真机控制入口，真机接口和策略运行时仍需连接实际机器人。
5. 先断开执行器或使用安全的调试模式，确认头显在断开公网后可以重新加载页面、进入沉浸模式、接收图像及手柄数据。确保断连/超时、退出 WebXR、重新连接、急停均能让真机进入规定的安全状态并需要重新标定。测定相机帧率、编码耗时、无线帧抖动、端到端延迟、Orin 功耗温度及 CPU/GPU 占用（`tegrastats`），再确定实际画布和帧率。当前编码配置保留 15 FPS 标称值和原有码率；若真机需要 30 FPS，需同步调整编码、实际源帧率、IDR 周期与 codec level 并进行头显解码测试。

Jetson 编码后端已接入代码。开发主机的 NVENC 及 libx264 H.264 WSS 路径均已实测收包和解码各 20 帧，GStreamer appsrc/appsink 使用桌面 x264 替代硬件段验证了 18 个 access unit、IDR 和时间戳。当前开发主机为 x86 + RTX，缺少 `nvv4l2h264enc`，实际 Jetson 硬件编码、热点及真机控制端到端验证需要在 Orin NX 上完成。
