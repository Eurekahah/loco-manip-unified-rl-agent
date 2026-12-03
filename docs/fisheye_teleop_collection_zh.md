# 鱼眼传感器：遥操与数据采集

双路和四路鱼眼传感器通过共享模块接入：

```text
scripts/tools/fisheye_cli.py       命令行参数与校验
scripts/tools/fisheye_teleop.py    相机创建、全景拼接、omni.ui 窗口
scripts/tools/fisheye_equirect.py  鱼眼投影与等距柱面 remap
scripts/tools/fisheye_gpu.py       GPU grid_sample 全景投影与融合
scripts/tools/fisheye_profiler.py  轻量 profiling
```

完整架构、实测性能和 GUI 验证见
[`fisheye_runtime_optimization_zh.md`](fisheye_runtime_optimization_zh.md)。
任务与采集入口的隔离方式见
[`demonstration_collection_architecture_zh.md`](demonstration_collection_architecture_zh.md)。
键盘/VR 的完整默认行为、按键和任务清单见
[`teleop_checklist_zh.md`](teleop_checklist_zh.md)。

键盘/VR 遥操默认启用四路鱼眼和三个附加预览窗口；数据采集脚本仍保持按任务显式配置。
可选模式：

```text
none      不启用鱼眼（遥操脚本用 --fisheye-rig none 关闭）
two/dual 前后两路鱼眼，Scene key: fisheye_front, fisheye_back
four      前左后右四路鱼眼，Scene key: fisheye_cam0..fisheye_cam3
```

所有相机都是 `Robot/base_link` 的子 prim，会随 M20 机器人刚性移动。默认安装位置为
`(-0.44, 0.0, 0.34) m`，即 `base_link` 尾部上方；单路理想等距鱼眼 FOV 为 200 度。

AS2W-PiperX 遥操复用同一套理想双目/四目鱼眼与拼接，但默认安装点改为
`(-0.24, 0.0, 0.28) m`（AS2W `base_link` 车尾上方），并可通过
`--fisheye-mount-pos X Y Z` 覆盖。

### 遥操默认值

以下参数不需要再写进命令：

```text
--num_envs 1
--fisheye-rig four
--fisheye-width 480 --fisheye-height 300
--panorama-width 960 --panorama-height 480
--panorama-backend gpu          # CUDA 不可用时自动回退 CPU
--show-panorama
--show-wrist-camera
--show-front-camera
--camera-view free              # 主视口保持原来的自由视角
```

GUI 会保留主视口的自由相机位置，并在底部自动排成一行：

```text
全景 560x280 | 腕部 240x240 | 前视 320x240
```

三个窗口按运行时 Kit 主窗口的实际宽高居中贴底排布，已计入窗口标题和边框，不会互相
重叠；不需要手动拖拽。若显式传入 `--panorama-window-pos`、`--wrist-window-pos` 或
`--front-window-pos`，则使用指定位置。headless 模式会自动关闭这些 UI 预览，不会因此报错。

## 遥操脚本

以下三个脚本支持 `--fisheye-rig`、全景/腕部/前视 UI 窗口：

```text
scripts/teleoperation/teleop_m20_piper_keyboard.py
scripts/teleoperation/teleop_m20_piper_vr.py
scripts/teleoperation/teleop_m20_loco_keyboard.py
```

默认四路全景（无需额外参数）：

```powershell
python scripts\teleoperation\teleop_m20_piper_keyboard.py `
  --task Isaac-M20-Piper-Teleop-History-v0
```

双路全景（切换前后相机）：

```powershell
python scripts\teleoperation\teleop_m20_piper_keyboard.py `
  --task Isaac-M20-Piper-Teleop-History-v0 `
  --fisheye-rig two
```

VR 默认命令相同，只需把脚本换成
`scripts\teleoperation\teleop_m20_piper_vr.py`。启用任一鱼眼模式后脚本会自动设置
`enable_cameras=True`。`--rendering_mode` 默认是 `balanced`；仍可用
`--rendering_mode performance/quality` 覆盖。要关闭某个预览窗口，使用
`--no-show-panorama`、`--no-show-wrist-camera` 或 `--no-show-front-camera`；
要关闭鱼眼和全景，使用 `--fisheye-rig none`。

## 数据采集脚本

```text
scripts/data/collect_demonstrations.py
```

支持相同的 `--fisheye-rig`、分辨率、FOV、安装位置和更新时间参数。默认只记录原始腕部
RGB 和原始鱼眼 RGB；`--record-panorama` 可显式追加拼接全景，
`--record_depth` 可显式请求深度。状态、action 和所有相机按 `--record-hz` 统一采样。
HDF5 由有界队列和后台 writer 逐帧扩展，默认 `lzf` 压缩。

四路采集示例：

```powershell
python scripts\data\collect_demonstrations.py `
  --task Isaac-M20-Piper-LowShelf-Collect-v0 `
  --input keyboard --num_envs 1 `
  --no-scene_camera --no-wrist_camera --no-top_camera `
  --fisheye-rig four `
  --fisheye-width 480 --fisheye-height 300 `
  --record-hz 10 --compression lzf --async-write `
  --profile-json outputs\four_fisheye_profile.json `
  --output recordings\low_shelf_place\four_fisheye.hdf5
```

HDF5 中对应组为：

```text
episodes/<episode>/camera/fisheye_front/rgb
episodes/<episode>/camera/fisheye_back/rgb

episodes/<episode>/camera/fisheye_cam0/rgb
episodes/<episode>/camera/fisheye_cam1/rgb
episodes/<episode>/camera/fisheye_cam2/rgb
episodes/<episode>/camera/fisheye_cam3/rgb
```

根节点还会写入 `fisheye_rig`、`fisheye_projection`、`fisheye_fov_deg`、
`fisheye_mount_pos_base_link`、`fisheye_lens_offset_m` 和
`fisheye_camera_names`，因此 HDF5 可以脱离启动命令独立描述鱼眼配置。

## 常用参数

```text
--fisheye-rig {none,two,dual,four} 遥操默认 four；two 是 dual 的别名
--fisheye-width                  单路宽度，默认 480
--fisheye-height                 单路高度，默认 300
--fisheye-fov-deg                理想鱼眼全 FOV，默认 200
--fisheye-mount-pos X Y Z        相对 base_link 的安装点
--fisheye-lens-offset            双路前后镜头半间距，默认 0.02 m
--fisheye-update-period          传感器更新周期；0 自动跟随预览/采样频率
--show-panorama                  遥操脚本默认开启全景窗口
--panorama-width                 全景宽度，默认 960
--panorama-height                全景高度，默认 480
--panorama-backend               auto / gpu / cpu，默认 gpu（不可用时回退 cpu）
--panorama-window-width          全景窗口预览宽度，默认 560
--panorama-window-height         全景窗口预览高度，默认 280
--panorama-window-pos X Y        可选固定位置；默认自动底部排布
--show-wrist-camera              遥操脚本默认开启腕部窗口
--wrist-display-hz               腕部 UI 刷新率，默认 20
--wrist-window-width             腕部窗口宽度，默认 240
--wrist-window-height            腕部窗口高度，默认 240
--wrist-window-pos X Y           可选固定位置；默认自动底部排布
--show-front-camera              遥操脚本默认开启前视窗口
--front-display-hz               前视 UI 刷新率，默认 20
--front-window-width             前视窗口宽度，默认 320
--front-window-height            前视窗口高度，默认 240
--front-window-pos X Y           可选固定位置；默认自动底部排布
--panorama-display-hz            全景 UI 刷新率，默认 12
--preview-hz                     GUI 预览参考频率，默认 15
--record-hz                      统一采样率，默认 10
--record-panorama                可选保存全景，默认关闭
--compression                    none / lzf / gzip1 / gzip4，默认 lzf
--async-write / --no-async-write 默认后台 writer
--writer-queue-size              默认 8
--profile-json                   输出轻量性能 JSON
--ui-snapshot-dir                保存主 viewport 和 UI 验证图
```

## 转 LeRobot

`scripts/data/convert_hdf5_to_lerobot.py` 会自动识别鱼眼组和可选
`fisheye_panorama`。只有鱼眼时从 `camera1`
开始编号；与原有 top/wrist/workcell 混采时，鱼眼从 `camera4` 开始编号。不同相机允许
使用不同分辨率。

```powershell
python scripts\data\convert_hdf5_to_lerobot.py `
  --input recordings\low_shelf_place\four_fisheye.hdf5 `
  --output data\lerobot\low_shelf_four_fisheye `
  --overwrite
```

当前 HDF5 默认保存原始鱼眼图像和相机位姿，可选保存全景。鱼眼组明确记录
`projection_model=fisheye_equidistant`、FOV、安装位置和镜头间距，不写普通针孔
`intrinsics`；不要把它当成普通针孔相机使用。
