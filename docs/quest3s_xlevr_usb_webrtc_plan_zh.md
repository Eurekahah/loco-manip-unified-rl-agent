# Quest 3S 遥操视觉回传实施计划

2026-12-18 · 交给实现模型 · 此文是计划，新增的文件名、命令行选项和端口均为建议。

## 1. 工作范围和现状

在 `/home/zyp/loco-manip-unified-rl-agent` 的 **`feat/xlevr-panorama-hand-displays`** 分支实施。该分支已从 `codex/as2w-piperx-supermimic-scratch` 的 `cf3d401` 创建。当前工作目录 `/home/zyp/isaaclab230-dev` 只有容器启动脚本。先看 `git status -sb`。原有 10 个修改和 9 个未跟踪文件涉及 SuperMimic 及训练记录，保留原状，按文件暂存自己的改动。不要重置、清理或提交其他工作。

用户已确定以下体验。

- 沉浸式 VR 全景完全覆盖现实背景。允许天顶、脚底无图区域为黑色。不要填补不存在的视野，不要拉伸图像来消除黑边。
- 左手上方显示机身前视，右手上方显示腕部。两块屏只继承手柄位置，手腕旋转不得带动屏幕旋转或改变偏移方向。
- 可选增强为按住右手机械臂离合时把腕部画面放大到眼前，松开恢复。建议做成可关闭的独立功能，首轮 A/B 试用再定默认值。
- 首选 WebRTC + H.264，通过 USB 使用 Quest Browser。保留当前纯控制模式、原有控制协议、按键、标定和桌面预览。整条链路应能在头显无 Wi-Fi、无公网时运行。
- 暂定使用 `AS2W-PiperX-HeadMount-H85D435-Teleop-History-v0` 单环境联调。本机有对应策略，用户尚未指定任务。共用入口仍需兼容已有 M20、AS2W 任务。

### 本机检查结果

| 项目 | 已验证事实及尚待验证项 |
|---|---|
| 头显 | ADB 识别 Quest 3S，Android 14，USB 设备协商 5000 Mbit/s。该值是链路速率。检查时 wlan0 无连接，未看到 USB IP 网卡 |
| 浏览器 | OculusBrowser 157.0.0.22.15，Chrome 157.0.8103.38。临时页面调用 `RTCRtpReceiver.getCapabilities('video')` 返回 H.264，含 `42e01f`、`packetization-mode=1`。系统列出 Qualcomm AVC 解码器 |
| 连接 | 临时 `adb reverse` 收到浏览器 HTTP 请求，已清理测试转发和页面。检查前后 reverse 列表均为空。设备休眠，尚未完成 WebXR 会话、TURN、实际解码与延迟测试 |
| 主机 | Ubuntu 26.04，RTX 3080 Laptop，驱动 580.196.07。宿主 FFmpeg 已成功执行 960×720、15 Hz、8 帧 h264_nvenc baseline 短测。PyAV 的 NVENC 可用性须单独验证 |
| 环境 | `isaaclab230-dev` 和 `isaaclab230-gui` 均用 host 网络和 host IPC。dev 的 Isaac Python 有 OpenCV、websockets 12.0，缺少 aiortc、av、gi。主机有 uv、Python 3.12、Node 24，未装 coturn，缺 GStreamer webrtcbin。优先在宿主独立环境部署媒体服务 |
| 资源 | 现有 A-Frame 1.7.1 从公网加载。离线运行须随项目提供锁定版本和许可证，并检查模型、字体等隐式网络请求。当前 XLeVR 证书 CN 为 localhost，未见 SAN，逐机验证安全上下文和 WSS 信任 |

## 2. 架构决策

将三路 RGB 合成一张视频画布，在主机只编码一次，在浏览器只解码一次。在 WebXR 用同一视频纹理的不同 UV 区域显示三个画面。所有头部观察和屏幕跟手逻辑在 Quest 本地 XR 帧循环执行。这样三块图像共享视频时间戳，头部和手部运动无需等待仿真回包。源相机可能不同步，分别记录源帧号与采样时间。

```text
Quest Browser                                  主机
  页面请求       ── ADB TCP 8443 ────────────── XLeVR HTTPS 页面与本地资源
  姿态和按键     ── ADB TCP 8442 / ──────────── 原控制服务 → VRLocoManipTeleop
  SDP 信令      ↔  ADB TCP 8442 /rtc ────────── 仅转发到本机媒体服务
  WebRTC 接收端 ↔  ADB TCP 3478 ─────────────── 本机 TURN TCP listener
                                                    ↕ 主机内 UDP relay
  视频纹理 ← H.264                     WebRTC 发送服务 ← 最新帧 ← Isaac Lab
```

### USB 媒体链路的关键验证

ADB reverse 转发 TCP。只转发网页和 SDP 信令端口，浏览器仍可能无法交换 ICE、DTLS、SRTP 数据包。第一候选为 **Quest 通过 TURN over TCP 访问主机 coturn，TURN 到发送端的 UDP 留在主机**。这里 TCP 指浏览器到 TURN 的连接，TURN 分配 UDP relay。WebRTC 在此路径仍可能遇到 TCP 队头阻塞。先做下节 P0 验证，不能把这条路径写成已跑通。

1. 在主机独立启动只供本次联调用的 coturn，可用隔离容器或临时配置。客户端监听限制在 `127.0.0.1:3478`，使用临时认证，禁公网 STUN、外部 peer 及不需要的监听。relay 显式绑定主机上发送端可达的非回环地址，限制 UDP 端口段和允许的 peer 地址。按实际网卡/Sockets 验证，避免依赖 TURN 默认接受 loopback peer。若机器离线无可用地址，可给媒体和 TURN 使用同一隔离 Docker bridge 的私网地址，映射 TCP 3478 到宿主回环，勿将任意 UDP 开放到局域网。
2. 浏览器首测配置 `iceServers: [{urls: "turn:127.0.0.1:3478?transport=tcp", username, credential}]`，`iceTransportPolicy: "relay"`。发送端仅公布 TURN 可达的本机候选，显式禁用默认公网 STUN。密钥不进仓库。保持已有控制连接和会话，不让媒体连接进入控制端的 clients 或 finally 清理逻辑。
3. Quest 创建 recvonly 视频 transceiver，优先协商 H.264 constrained baseline、packetization-mode 1。首版可等 ICE gathering 完成再交换 offer/answer，设置超时并记录 icecandidateerror，后续按需改用 trickle ICE。发送端仅 sendonly 视频，无摄像头、麦克风请求。
4. 用 `getStats()` 找 transport 的 selectedCandidatePairId，关联 local/remote candidate。验证浏览器本地 candidateType 为 relay，若浏览器提供 relayProtocol 则核对 tcp。候选本身 protocol 可以是 udp。结合 coturn 日志、主机 TCP 连接、头显 WLAN 未连接时的视频帧计数验证。记录 inbound-rtp 的 codecId 对应 video/H264、framesDecoded 持续增加、关键帧、丢包和抖动。不能只看 connected。
5. 若无网络接口时浏览器不收集 relay、禁用 localhost TURN 或连接不稳定，先核查安全上下文、TURN 认证、路由和 peer 限制。将具体错误记录到验证报告。若仍失败，转为 **H.264 over WSS + WebCodecs**，复用编码器和画布。先在安全上下文实测 VideoDecoder.isConfigSupported，定义 Annex B、序号、微秒 PTS、关键帧标记，首帧和重连发送 SPS/PPS + IDR，解码队列过长时请求新 IDR。仅当此方案也不可用才用独立 WSS JPEG 诊断。不要静默退回 Wi-Fi 或改变画面功能。
6. 使用现有 `8442` 的独立 WebSocket 连接和 `/rtc` 路径做信令，进入控制 handler **之前**分流。若选择另设端口，需同步改前端配置、证书验证和 USB 命令。媒体只接受本机受信页面的会话，限制 Origin、消息大小和并发。旧控制连接断开会释放双手 grip，视频断开绝不能触发该逻辑。

### 建议视频参数

| 区域 | 以画布左上为原点的像素范围，格式为 x, y, w, h |
|---|---|
| 全幅 | 0, 0, 960, 720 |
| 全景 | 0, 0, 960, 480 |
| 前视 | 0, 480, 320, 240 |
| 腕部 | 320, 480, 224, 224 |
| 其他 | 纯黑，可在调试模式加帧号和时间码 |

初始 15 FPS 上限，H.264 4:2:0、无 B 帧、关闭 lookahead、低延迟、约 1 秒一个 IDR，建议从 3–6 Mbps 试起。实际送帧由新渲染帧驱动。初始画布满足 Level 3.1 的宏块约束。尺寸与布局通过信令协商并校验偶数边界。提高全景分辨率时同步核查源鱼眼分辨率、编码级别和头显可解码上限。用归一化 UV，留半像素内边距隔离采样，关闭 mipmaps，处理 WebGL 的纵轴翻转。960 宽全景在 90° 视场仅约 240 个水平像素，首版先验证方向和延迟。

## 3. 分阶段实施和通过条件

下文以 `X` 代表 `source/rl_training/rl_training/xtrainer_utils/XLeVR`，以 `D` 代表 `source/rl_training/rl_training/devices`。按阶段提交，先解决媒体链路最大的未知项，再接入仿真。

### P0 · 无仿真 USB 视频验证

- 新建独立媒体工具目录，例如 `scripts/teleoperation/vr_media/`。用宿主 Python 3.12 隔离环境固定 aiortc、PyAV、numpy 版本，提供启动与清理命令，不修改 Isaac 自带 Python 环境。先用 aiortc 可工作的 H.264 软件编码跑通，再接入硬编。
- 提供最小本地页面和测试源。三块区域分别放前后左右、天空地面标记，前视和腕部用不同色块、可读文字、递增帧号。先在普通视频元素中播放，验证自动播放策略，使用 muted、playsinline 和用户点击启动。
- 按第 2 节完成 TURN/TCP + USB 验证。无 Wi-Fi 连续播放 5 分钟，记录选中候选、H.264 参数、解码 FPS、帧停顿、断线恢复。尝试停止媒体服务再恢复。若失败，先记录失败点，再按备选路径做同样的实测。不要在未跑通前投入完整 UI。
- 另测 Quest 实际页面的 `window.isSecureContext`、`navigator.xr.isSessionSupported('immersive-vr')` 及 WSS。若 HTTPS 自签名被拒，配置受信任的带 localhost SAN 的本地证书，或独立验证仅绑定回环的 localhost 安全上下文方案，不全局关闭浏览器安全机制。

### P1 · 相机生产与桌面 UI 解耦

- `scripts/teleoperation/teleop_m20_piper_vr.py` 已有 `needs_front_camera`、`needs_wrist_camera`、`add_fisheye_rig` 和 `fisheye_display.update(env)`。加显式 `--vr-display`，默认关闭。启用后相机创建独立于主视口、show_*、headless，保持 `enable_cameras=True`。鱼眼关闭时明确提示全景缺失或拒绝该组合。默认读取 env 0。
- `scripts/tools/fisheye_cli.py` 在 headless 下清空 GUI 标志，保留此行为，新增独立的 VR 消费需求。前视、腕部尺寸取相机实际 shape，不能把 240×240 腕部窗口当成实际 224×224 传感器。
- `scripts/tools/fisheye_teleop.py` 的 `TeleopFisheyeDisplay` 目前按窗口存在与否更新。提取共用帧读取接口，以源帧号和 reset 代数缓存。复用 `capture_panorama` 的思路，避免同时开启桌面和 VR 时重复拼接、GPU 回读、拷贝。注意 `_sensor_frame` 先访问 sensor.data 才能推进 frame。重置后清缓存，首帧到达前保持黑底。
- 保留 `scripts/tools/fisheye_gpu.py` 和现有 CPU 回退路径，禁止从编码线程访问 env、Isaac 传感器或尚未完成拷贝的 GPU buffer。读取与 GPU 同步仍可能阻塞主线程，单独 profile。仅有新帧且订阅端需要时追加 VR 开销。
- `scripts/teleoperation/fast_teleop.py` 默认 `--fast-render-hz 15`，先保持；`scripts/tools/fisheye_profiler.py` 增加取帧、拼接、读回、发布耗时及丢帧计数。
- 通过条件为 GUI 开关、headless、主视口 chest/wrist、重置四类场景都能拿到三路新帧。未启用 VR 时原键盘、VR、采集行为不变。

### P2 · 实时发送服务与生命周期

- 建议容器仅发布 RGB 快照，宿主独立进程做合成、编码、WebRTC。两个现有容器使用 host IPC，可用 `/dev/shm` 下会话唯一的 mmap 双缓冲，文件权限 0600，帧头含版本、代数、尺寸、序号、每路时间戳。可用非阻塞锁保护读写，冲突即丢帧。先验证容器与宿主可见性。小规模原型也可以使用有界的本机套接字，禁止主循环等待慢消费者。
- 发送端只取最新完整帧，编码和网络回压时覆盖未编码旧帧。视频 PTS 从单调时钟转换为 90 kHz；无需为补帧重复排队。信令可由 XLeVR 后台任务代理至媒体服务回环端口，媒体超时与控制接收隔离。
- 使用 aiortc 时显式设置 H.264 编解码偏好，检查协商结果。仅安装 NVENC 不会自动让 aiortc 使用硬编。若选 PyAV h264_nvenc 输出预编码 av.Packet，确认实际库支持、码流格式、SPS/PPS、时间基、可解包性、PLI 触发关键帧及码率反馈。预编码路径需要落实关键帧请求处理；不能只依靠自动转发。若维护成本高先保留已验证的软件编码，记录 CPU 占用和控制周期差异。
- `D/vr_loco_manip_teleop.py` 负责实际服务启动，`X/xlevr/inputs/vr_ws_server.py` 负责控制连接，`X/vr_monitor.py` 是独立监视入口。改实际链路，避免误改监视工具。页面使用运行时配置，避免再写死端口。按连接状态启动/停止视频，处理会话退出、仿真异常、重复进入、服务重启，释放任务、缓冲、端口和 peer connection。
- 通过条件为控制仍能独立工作，媒体连接被关闭不会触发 `handle_grip_release`。慢接收端不会导致积压失控。原控制连接断开仍执行原有释放逻辑。

### P3 · WebXR 全景与悬浮屏

- 修改 `X/web-ui/index.html`、`vr_app.js`、必要时 `interface.js`。当前按钮检查 immersive-ar 并调用 enterVR(true)，另设明确的 immersive-vr 路径，保留传统入口。只在视觉模式隐藏原手柄坐标文字和调试标签。使用本地 A-Frame 1.7.1，避免重复加载另一套 THREE。
- 建议新增 `rtc_receiver.js`、`xr_displays.js`。前者负责 SDP、视频元素、帧新鲜度和统计，后者只负责纹理、几何及跟踪。使用同一 THREE.VideoTexture 和三组 geometry UV，避免给共享纹理重复设置互相覆盖的 offset/repeat。首帧前显示黑底与等待提示，退出时 dispose 并移除监听。
- 全景使用朝内球体或等价背景着色器，视点位于球心。球心只跟随头部平移，球体旋转只应用进入会话时的朝向校准和可选重置偏航，不逐帧复制头部旋转。初始视线对准车头。单目双眼共用，允许上下黑区，无平移视差。校准视角不复用机械臂标定按键。
- `scripts/tools/fisheye_equirect.py` 中双目与四目生成方向的横向符号不同，应分别验证前、左、后、右和天地方向。先用标记图排查 UV，再用真实场景已知地标核验。若需修正，在 VR 纹理映射层按 rig 参数处理，勿改变原采集数据。
- 两块平面放在 XR 场景根节点，取 WebXR gripSpace 在同一参考系的位置，或确认 A-Frame 对应手部实体世界位置。位置 = 手柄世界位置 + 世界竖直方向 0.18 m。不得将平面作为继承旋转的手柄子节点。建议保持世界竖直并只绕竖轴朝向双眼中心，禁止从手柄读取面板旋转。初始左屏 0.24×0.18 m，右屏 0.20×0.20 m，等比例适配。追踪无效时隐藏对应屏，恢复后重新定位。
- 每个 XR tick 更新姿态，视频纹理仅在收到新帧时更新。不得用视频帧率驱动空间跟随。保持原始 `leftHand`、`rightHand`、`headset` 位姿不变，以免改变控制输入。

### P4 · 右手离合放大，可独立关闭

- `D/vr_loco_manip_teleop.py` 的 `_update_arm` 使用 `_grip["right"]`。右侧握持键按住时机械臂跟随，松开冻结。右扳机控制夹爪，左握持控制机身。前端复用 `vr_app.js` 的 rightGripDown 和 gripdown/gripup，不能吞事件、修改原报文或延迟机械臂起动。
- 建议新增 `--vr-wrist-focus off|hold`。hold 模式按住右握持超过约 120 ms，腕部画面在眼前约 0.8 m、略低于视线中心的位置放大到约 0.45 m 见方。短按不闪屏。切换约 120–180 ms，仅改变显示。使用同一腕部 UV 和纹理，焦点模式隐藏原右小屏，保留左屏及周边全景。松开立即启动恢复，返回手柄**当前**位置。
- UI 只跟随握持状态，不宣称机械臂已执行。若关闭机械臂离合，同步禁用此放大逻辑。右手跟踪丢失、会话隐藏、退出、视频超时或控制断开时清除放大状态，恢复后须重新按下。陈旧画面明确标示，长时间无帧应遮蔽旧图，严禁把冻结画面当成实时反馈。任何额外自动停机策略须由操作者单独确认。
- A/B 比较 off 与 hold。重点观察抓取时视野遮挡、微调时的稳定性和重复离合的舒适度。默认启用与否留给实测。

## 4. 启动与验收清单

以下是实现后的目标流程。当前只完成了检查和规划，未安装媒体组件、修改启动参数或持久配置转发。

1. 宿主启动媒体服务和隔离的 TURN 实例。交付时补齐依赖锁定、启动命令、临时凭据生成、停止与清理脚本。检查有无其他 ADB 设备及端口占用，有多台时用 `adb -s <serial>`；已有 reverse 映射不得覆盖。
2. 以下命令按单设备、无冲突、首选方案示例。

```bash
adb devices -l
adb reverse --list
adb reverse --no-rebind tcp:8443 tcp:8443
adb reverse --no-rebind tcp:8442 tcp:8442
adb reverse --no-rebind tcp:3478 tcp:3478
adb reverse --list
```

3. 以下是拟议的仿真命令，仅在实现新选项后使用。现有 `--livestream 2` 主要传出 Isaac 桌面画面。本方案直接获取三路 RGB，首轮不要叠加桌面直播。

```bash
cd /home/zyp/loco-manip-unified-rl-agent
docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/teleoperation/teleop_m20_piper_vr.py \
  --task AS2W-PiperX-HeadMount-H85D435-Teleop-History-v0 \
  --num_envs 1 --headless --fisheye-rig four \
  --panorama-width 960 --panorama-height 480 --fast-render-hz 15 \
  --vr-display --vr-transport webrtc --vr-wrist-focus hold
```

4. Quest 打开 `https://localhost:8443`，点击沉浸模式，先检查朝向，再做机械臂标定。测试结束关闭媒体服务，仅移除本轮新建的映射，例如 `adb reverse --remove tcp:3478`，避免 `--remove-all`。

### 自动化与实机检查

| 场景 | 通过标准 |
|---|---|
| 单元测试 | 三块画面裁剪、颜色、上下左右与黑边正确，帧号去重、重置、慢消费者丢旧帧、断线清理均有测试 |
| 旧功能 | 运行 `tests/teleop/` 下原有可用测试并补充媒体分流测试；关闭 VR 显示后，原控制入口、标定和本机预览行为不变 |
| 纯 USB | 无头显 WLAN，冷加载网页与本地资源成功。实测视频 H.264、relay 路径和帧计数；记录设备状态，不能以支持列表替代播放证据 |
| 投影 | 头转右能看到机器人右侧，回正后仍对车头，后方接缝和上下方向正确。四目、双目分测。全景无现实背景漏出 |
| 跟随 | 手柄静止原地翻腕时面板不翻转、偏移不绕手转；移动时同步跟随，手跟踪丢失隐藏，低视频 FPS 下姿态仍按 XR 帧更新 |
| 离合 | 按住右 grip 放大腕部且机械臂继续跟随；松开回当前手位，夹爪、左握持与其他按钮无错误触发。关闭放大功能时屏幕始终在手上方 |
| 异常 | 分别中断媒体、控制、USB，模拟重置和浏览器休眠恢复。视频单独断开时控制握持不被误释放，旧画面有告警；控制断开仍执行原逻辑。再进入时无重复事件、泄漏或旧帧 |
| 性能 | 同一任务、渲染配置、相机和操作下对照原预览、只取帧、取帧加推流。建议预热 30 秒后每组至少 2 分钟，另做 10 分钟连续运行。测主循环 Hz、控制周期和收包到消费 p50/p95、拼接/编码耗时、源与解码 FPS、丢帧、XR 帧间隔及内存增长 |

建议性能目标为推流后控制周期 p95 相对同相机基线增加不超过 10%，视频稳定时接收新帧数达到实际源帧数的 90% 以上。它们是首轮调优目标，若未达到请报告瓶颈。不要承诺固定 15 FPS。跨设备延迟不可直接相减不同系统时钟，使用时钟偏移估算和帧标记测采集至显示提交，报告误差。需要真实动作到光子延迟时再做高速摄影。浏览器 getStats 的解码/抖动耗时仅代表部分链路。

### 交付给操作者

- 提交每阶段变更文件、依赖清单、真实可执行的一键启动和清理脚本、头显操作及故障排查。标明最终实际采用的传输方式和硬件/软件编码器。
- 附测试环境、选中 ICE candidate pair、H.264 参数、帧率/控制时延对照表及验证结果。需要佩戴头显或按键的项目逐项标注已验证或待验证。
- 首个里程碑是 Quest 3S 在纯 USB 上显示三分区测试视频。先拿到这项结果，再决定是否使用备选传输，随后接入现有仿真相机。

## 5. 首轮实施记录（2026-12-19）

已实现相机独立读取、固定 960×720 合成画布、原子最新帧文件、独立媒体进程、WebRTC 发送与信令、NVENC H.264 / WebCodecs 备选通道、沉浸式球面与双手悬浮屏、右握持放大及本地 A-Frame 和字体。

### 实测结果

- Quest 3S 无 Wi-Fi，在 localhost 安全上下文中加载测试页。TURN/TCP 原型在观测期间的本地 ICE candidate 数为 0，PeerConnection 未进入 connected。此次无法确认 WebRTC 经纯 USB 的媒体连接。
- 同一头显的 WebCodecs 对 AVC constrained baseline 支持返回 true。宿主 PyAV 可打开 h264_nvenc。使用合成测试画面，经 USB WebSocket 持续实际解码，计数 28、58、88、118（间隔 2 秒），后续读取计数 892。未进行五分钟测量。
- H85D435 任务以 CPU 物理、headless、四鱼眼运行成功。100 步统计仿真主循环 34.95 FPS，合成与最新帧发布平均 0.98 ms，P95 2.01 ms。600 步统计 33.74 FPS，发布平均 1.12 ms、P95 2.16 ms。600 步测试期间，宿主客户端经正式 XLeVR WSS /h264 解码真实相机画布 30 帧，尺寸 960×720，画面非空。
- 原遥操 pytest 63 通过，2 失败。两个 FastTeleop 测试的假 Robot 缺少 actuators 属性，涉及的 FastTeleop 与测试文件本轮未改。
- 尚待佩戴头显验收真实场景球面方向、屏幕跟手、离合放大、HTTPS 证书交互、XR 刷新与真实动作到光子延迟。继续做同配置基线及长时间测试。

### 当前实际启动方式

本机已将媒体依赖安装在 ~/.cache/xlevr-media/venv，其他机器可通过以下两条命令安装。

```bash
cd /home/zyp/loco-manip-unified-rl-agent
uv venv --python /usr/bin/python3.12 ~/.cache/xlevr-media/venv
uv pip install --python ~/.cache/xlevr-media/venv/bin/python -r scripts/teleoperation/vr_media/requirements.txt
```

终端一启动媒体进程与 USB 转发。默认使用已验证的 WebCodecs 路径，只需 8442/8443，宿主媒体端口 8444 仅监听回环。退出脚本会清理它创建的映射。

```bash
scripts/teleoperation/vr_media/launch_usb.sh camera
```

终端二启动仿真。

```bash
docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/teleoperation/teleop_m20_piper_vr.py \
  --task AS2W-PiperX-HeadMount-H85D435-Teleop-History-v0 \
  --num_envs 1 --headless --fisheye-rig four \
  --vr-display --vr-transport webcodecs --vr-wrist-focus hold
```

在 Quest 打开 https://localhost:8443，选择 Enter immersive robot view。若出现证书警告，在确认是本机 XLeVR 之后使用浏览器的证书确认流程。

媒体独立测试可使用 launch_usb.sh test，在 Quest 打开 http://localhost:8444，选择 Start WebCodecs H.264 USB test。该模式不需要 Isaac Lab。若继续排查 WebRTC，安装 coturn 或提供 XLEVR_TURN_SERVER，并使用 XLEVR_MEDIA_TRANSPORT=webrtc 启动脚本，此时增加 3478 转发。仿真可使用 --vr-transport auto 或 webrtc，auto 在缺少 relay candidate 时尝试 WebCodecs，webrtc 强制使用 WebRTC。当前 WebRTC 默认 aiortc 软件编码，NVENC 用于 WebCodecs 备选路径。媒体画布初版固定为 960×720，源图像可调整但会缩放到固定区域。

## 6. 高清与第三视角版本（2026-12-19）

`--vr-display` 默认采用高清档。视频画布尺寸及四个区域由仿真端配置发送给 WebXR，媒体进程从帧头识别实际尺寸。三个清晰度档位均使用同一 H.264 视频轨道。

| `--vr-quality` | 单路鱼眼 | 全景 | 前视 | 腕部 | 第三视角 | 合成画布 | 编码目标码率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sd | 480×300 | 960×480 | 320×240 | 224×224 | 416×234 | 960×720 | 4 Mbps |
| balanced | 720×450 | 1440×720 | 480×360 | 336×336 | 624×350 | 1440×1080 | 8 Mbps |
| hd（默认） | 960×600 | 1920×960 | 640×480 | 448×448 | 832×468 | 1920×1440 | 12 Mbps |

第三视角采用独立相机 prim `VROverviewCamera`，视点相对于机器人根坐标系经偏航旋转后的默认偏移为 (0.35, -1.55, 0.65) m，观察目标偏移为 (0.55, 0, 0.05) m。位置随底盘移动，偏航随底盘转向，忽略机身俯仰和横滚。HUD 面板位于头显右上方，按右摇杆（按下，非拨动）切换显示。可使用 `--no-vr-overview` 减少渲染负载，或使用 `--vr-overview-offset X Y Z --vr-overview-target X Y Z` 调整视角。狭窄场景中如果相机被墙体遮挡，可调整偏移。

旧版媒体进程需退出并重新启动以使用新的 XVR2 帧头，Quest 页面也应刷新。媒体启动命令保持不变，建议使用已实测的 WebCodecs。两端在同一代码版本运行。

```bash
cd /home/zyp/loco-manip-unified-rl-agent
scripts/teleoperation/vr_media/launch_usb.sh camera
```

另一终端执行 LowShelf 双层货架抓放任务，将下层糖盒抓起后放至上层蓝色目标垫。

```bash
docker exec -it isaaclab230-dev /isaac-sim/python.sh \
  scripts/teleoperation/teleop_m20_piper_vr.py \
  --task AS2W-PiperX-HeadMount-H85D435-LowShelf-Teleop-History-v0 \
  --num_envs 1 --headless --fisheye-rig four \
  --vr-display --vr-quality hd --vr-transport webcodecs --vr-wrist-focus hold
```

测试结果：LowShelf 高清 200 步通过，主循环 14.88 Hz，主机从独立 NVENC 媒体服务解码 50 帧，12.2 FPS，约 5.5 Mbps。实测第三视角能够同时拍到机器人、机械臂、下层糖盒和上层蓝色目标垫。Quest 3S 通过临时 ADB reverse 在无 Wi-Fi 的条件下解码高清测试画面，12 秒内解码约 178 帧（约 15 FPS）。四区域合成与新旧遥操相关测试共 67 项通过。临时测试转发全部清除。用户仍需在沉浸式会话中实际操作，评估右上方屏幕位置和按钮切换体验。

实测截图位于本机 `outputs/vr_visual_check/lowshelf_overview_hd.png` 和 `outputs/vr_visual_check/lowshelf_atlas_hd.png`，由真实传输解码帧生成。

中等档同一 LowShelf 任务实测 200 步通过，主循环 17.91 Hz，最新帧发布平均 4.54 ms，P95 5.20 ms，主机解码 50 帧约 15.18 FPS。高清测试的主循环与图像速率略低于中等档，实际佩戴后可通过 `--vr-quality balanced` 选择更流畅的模式。
