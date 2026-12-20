# scripts/teleoperation/teleop_m20_piper_vr.py

import argparse
import copy
import sys
from pathlib import Path

import torch
import numpy as np
from isaaclab.app import AppLauncher

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from fisheye_cli import DEFAULT_FISHEYE_MOUNT_POS, add_fisheye_args, validate_fisheye_args
from teleop_cli import (
    add_standstill_filter_args,
    apply_standstill_filter_args,
    prefer_cpu_for_single_env_teleop,
)

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--width", type=int, default=1280, help="GUI viewport width.")
parser.add_argument("--height", type=int, default=720, help="GUI viewport height.")
parser.add_argument(
    "--relative-ik",
    action="store_true",
    help="IK 对比门控：把标定目标差分成每步相对位姿后送 IK；默认走绝对目标 IK",
)
parser.add_argument(
    "--render-interval",
    type=int,
    default=4,
    help=(
        "Isaac Sim 每多少个物理步渲染一次。默认 4（每个 env step 渲染一次，"
        "保证第一人称画面连续）；增大可降低渲染频率。"
    ),
)
parser.add_argument(
    "--camera-view",
    choices=("free", "chest", "wrist", "both"),
    default="free",
    help=(
        "主视口：free=自由视角（默认，保持原位置），chest/both=胸前，"
        "wrist=腕部；全景/腕部/前视另外在底部一排小窗口显示。"
    ),
)
parser.add_argument("--max-steps", type=int, default=0, help="Stop after N environment steps; 0 runs until exit.")
parser.add_argument(
    "--fast-teleop",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Use the lightweight teleoperation path; enabled by default.",
)
parser.add_argument(
    "--fast-render-hz",
    type=float,
    default=15.0,
    help="Wall-clock render frequency for fast teleoperation.",
)
parser.add_argument(
    "--fast-write-each-tick",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Write action targets every 5 ms physics tick; default writes once per 20 ms control tick.",
)
parser.add_argument(
    "--fast-robot-hot-loop",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Update robot targets/state at the hot period while other scene data stays at 20 ms.",
)
parser.add_argument(
    "--fast-robot-hot-period",
    type=float,
    default=0.01,
    help="Robot target/actuator update period for the fast robot hot loop.",
)
parser.add_argument(
    "--fast-robot-only-write",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Write only the robot articulation; enable only when no other articulation is commanded.",
)
parser.add_argument(
    "--ik-update-period",
    type=float,
    default=0.01,
    help="IK recompute period in simulation seconds; default 0.01 matches the 10 ms target write.",
)
parser.add_argument(
    "--profile-detailed",
    action="store_true",
    help="Profile action manager, low-level policy, IK, scene, simulation and render separately.",
)
add_fisheye_args(parser, include_panorama=True)
parser.add_argument("--vr-display", action="store_true")
parser.add_argument("--vr-quality", choices=("sd", "balanced", "hd"), default="hd",
                    help="VR atlas and camera resolution preset (balanced 1.5x, hd 2x).")
parser.add_argument("--vr-overview", action=argparse.BooleanOptionalAction, default=True,
                    help="Include an external robot-following camera in the VR view.")
parser.add_argument("--vr-overview-offset", type=float, nargs=3, default=(0.35, -1.55, 0.65),
                    metavar=("X", "Y", "Z"), help="External camera eye relative to yaw-aligned robot root, metres.")
parser.add_argument("--vr-overview-target", type=float, nargs=3, default=(0.55, 0.0, 0.05),
                    metavar=("X", "Y", "Z"), help="External camera look-at target relative to robot root, metres.")
parser.add_argument("--vr-wrist-focus", choices=("off", "hold"), default="off")
parser.add_argument("--vr-carry", action=argparse.BooleanOptionalAction, default=True,
                    help="Automatically enter IMU attitude compensation on gripper hold.")
parser.add_argument("--vr-carry-gain", type=float, default=1.0,
                    help="Fraction of estimated tilt disturbance compensated by Carry (0..1).")
parser.add_argument("--vr-carry-tau", type=float, default=0.35,
                    help="Carry roll/pitch reference low-pass time constant (simulation seconds).")
parser.add_argument("--vr-sim-slip", action="store_true",
                    help="Optional simulation-only slip diagnostic using object ground truth.")
parser.add_argument("--vr-transport", choices=("auto", "webrtc", "webcodecs"), default="auto")
parser.add_argument("--follow-chest-camera", action="store_true", help=argparse.SUPPRESS)
# 兼容旧启动命令：这三项现在已经是默认行为，保留为无操作开关，避免旧命令报错。
parser.add_argument("--arm-clutch", action="store_true", help=argparse.SUPPRESS)
parser.add_argument("--body-clutch", action="store_true", help=argparse.SUPPRESS)
parser.add_argument("--no-stick-shaping", action="store_true", help=argparse.SUPPRESS)
add_standstill_filter_args(parser)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(rendering_mode="balanced")
args = parser.parse_args()
camera_view = "chest" if args.follow_chest_camera else args.camera_view
if args.headless and camera_view != "free":
    parser.error("--camera-view 需要 GUI；headless 模式只能使用 free。")
if args.width <= 0 or args.height <= 0:
    parser.error("--width and --height must be positive")
if args.max_steps < 0:
    parser.error("--max-steps must be >= 0")
if args.fast_render_hz <= 0.0:
    parser.error("--fast-render-hz must be > 0")
if not 0.0 <= args.vr_carry_gain <= 1.0:
    parser.error("--vr-carry-gain must be in [0,1]")
if args.vr_carry_tau <= 0.0:
    parser.error("--vr-carry-tau must be positive")
if args.ik_update_period < 0.0:
    parser.error("--ik-update-period must be >= 0")
if args.fast_robot_hot_period <= 0.0:
    parser.error("--fast-robot-hot-period must be > 0")
from vr_media.frame_source import atlas_layout
vr_layout = atlas_layout(args.vr_quality)
if args.vr_display:
    # Honour explicit source-resolution overrides; the atlas still uses its selected preset.
    scale = vr_layout["width"] / 960
    for option, value in (
        ("fisheye-width", int(480 * scale)), ("fisheye-height", int(300 * scale)),
        ("panorama-width", vr_layout["regions"]["panorama"][2]),
        ("panorama-height", vr_layout["regions"]["panorama"][3]),
    ):
        if not any(arg == "--" + option or arg.startswith("--" + option + "=") for arg in sys.argv[1:]):
            setattr(args, option.replace("-", "_"), value)
    if np.linalg.norm(np.array(args.vr_overview_offset) - np.array(args.vr_overview_target)) < 0.01:
        parser.error("VR overview eye and target must differ")
validate_fisheye_args(parser, args, include_panorama=True)
if args.vr_display and args.fisheye_rig == "none":
    parser.error("--vr-display requires a fisheye rig")
prefer_cpu_for_single_env_teleop(args)
args.enable_cameras = bool(
    getattr(args, "enable_cameras", False)
    or args.fisheye_rig != "none"
    or camera_view != "free"
    or args.show_panorama
    or args.show_wrist_camera
    or args.show_front_camera
)
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# --- 以下在 sim 启动后 import ---
import gymnasium as gym
from isaaclab_tasks.utils import parse_env_cfg
from rl_training.devices.vr_loco_manip_teleop import VRLocoManipTeleop, VRLocoManipTeleopCfg
import rl_training.tasks  # noqa: F401
from fisheye_profiler import RuntimeProfiler
from fisheye_teleop import TeleopFisheyeDisplay, add_fisheye_rig
from fast_teleop import DetailedStepProfiler, FastTeleopStepper
from rl_training.tasks.manager_based.locomotion.highlevel.config.as2w_piperx_teleop.camera_cfg import (
    AS2W_PIPERX_FISHEYE_CAMERA_PREFIX,
    AS2W_PIPERX_PANORAMA_MOUNT_POS,
    is_as2w_piperx_task,
    make_as2w_piperx_wrist_camera,
)


def _resolve_fisheye_mount_pos() -> tuple[float, float, float]:
    """Use the AS2W tail/top mount unless the user explicitly overrides it."""
    if (
        is_as2w_piperx_task(args.task)
        and tuple(args.fisheye_mount_pos) == DEFAULT_FISHEYE_MOUNT_POS
    ):
        return AS2W_PIPERX_PANORAMA_MOUNT_POS
    return tuple(args.fisheye_mount_pos)


class _TeleopCameraRig:
    """Optionally bind the main GUI viewport to the chest/wrist camera.

    The default is ``free``: the main viewport keeps its original free camera
    while panorama/front/wrist previews live in the bottom-row UI windows.
    """

    def __init__(self, env, mode: str):
        self.mode = mode

        if mode == "free":
            return

        import omni.kit.commands
        from omni.kit.viewport.utility import get_active_viewport

        active_viewport = get_active_viewport()
        nav_camera_path = (
            str(env.scene["nav_camera"]._view.prim_paths[0])
            if mode in {"chest", "both"}
            else None
        )
        arm_camera_path = (
            str(env.scene["arm_camera"]._view.prim_paths[0])
            if mode in {"wrist", "both"}
            else None
        )

        primary_path = nav_camera_path if mode in {"chest", "both"} else arm_camera_path
        omni.kit.commands.execute(
            "SetViewportCamera",
            camera_path=primary_path,
            viewport_api=active_viewport,
        )

    def close(self):
        return


def main():
    profiler = RuntimeProfiler(args.profile_json, interval_s=args.profile_interval)
    # ── 1. 创建环境 ────────────────────────────────────────────────────
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.terminations.time_out = None
    apply_standstill_filter_args(env_cfg, args)
    if args.render_interval < 1:
        parser.error("--render-interval 必须 >= 1")
    env_cfg.sim.render_interval = int(args.render_interval)

    main_shows_front = camera_view in {"chest", "both"}
    main_shows_wrist = camera_view == "wrist"
    needs_front_camera = main_shows_front or args.show_front_camera or args.vr_display
    needs_wrist_camera = main_shows_wrist or args.show_wrist_camera or args.vr_display
    if needs_front_camera:
        from rl_training.tasks.manager_based.locomotion.highlevel.high_level_env_cfg import (
            HighLevelSceneCfg,
        )

        reference_scene_cfg = HighLevelSceneCfg(
            num_envs=args.num_envs, env_spacing=5.0
        )
        nav_cfg = copy.deepcopy(reference_scene_cfg.nav_camera)
        nav_cfg.prim_path = "{ENV_REGEX_NS}/Robot/base_link/nav_camera"
        nav_cfg.data_types = ["rgb"]
        nav_cfg.update_period = 0.0
        if args.vr_display:
            nav_cfg.width, nav_cfg.height = vr_layout["regions"]["front"][2:]
        else:
            nav_cfg.width = max(160, int(args.front_window_width))
            nav_cfg.height = max(120, int(args.front_window_height))
        env_cfg.scene.nav_camera = nav_cfg
    if needs_wrist_camera:
        wrist_width, wrist_height = vr_layout["regions"]["wrist"][2:] if args.vr_display else (224, 224)
        if is_as2w_piperx_task(args.task):
            arm_cfg = make_as2w_piperx_wrist_camera(
                width=wrist_width,
                height=wrist_height,
                update_period=0.0,
            )
        else:
            from rl_training.tasks.manager_based.locomotion.highlevel.config.low_shelf_place.scene_cfg import (
                make_wrist_camera,
            )

            arm_cfg = make_wrist_camera(
                width=wrist_width,
                height=wrist_height,
                update_period=0.0,
            )
        arm_cfg.data_types = ["rgb"]
        env_cfg.scene.arm_camera = arm_cfg

    overview_enabled = args.vr_display and args.vr_overview
    if overview_enabled:
        from rl_training.tasks.manager_based.locomotion.highlevel.config.low_shelf_place.scene_cfg import (
            make_workcell_camera,
        )
        overview_width, overview_height = vr_layout["regions"]["overview"][2:]
        overview_cfg = make_workcell_camera(
            width=overview_width, height=overview_height, update_period=0.0,
            with_depth=False, pos=tuple(args.vr_overview_offset), target=tuple(args.vr_overview_target),
            clipping_range=(0.05, 20.0),
        )
        overview_cfg.prim_path = "{ENV_REGEX_NS}/VROverviewCamera"
        overview_cfg.spawn.focal_length = 16.0
        overview_cfg.update_latest_camera_pose = True
        env_cfg.scene.vr_overview_camera = overview_cfg

    fisheye_mount_pos = _resolve_fisheye_mount_pos()
    fisheye_spec = add_fisheye_rig(
        env_cfg,
        mode=args.fisheye_rig,
        width=args.fisheye_width,
        height=args.fisheye_height,
        update_period=args.fisheye_update_period,
        fov_deg=args.fisheye_fov_deg,
        mount_pos=fisheye_mount_pos,
        lens_offset=args.fisheye_lens_offset,
        camera_prefix=(
            AS2W_PIPERX_FISHEYE_CAMERA_PREFIX
            if is_as2w_piperx_task(args.task)
            else "M20"
        ),
    )

    # 第一人称视角下 EE 目标箭头贴近镜头，会遮挡整个画面；遥操不需要该 marker。
    env_cfg.actions.pre_trained_pick_action.debug_vis = False
    env_cfg.actions.pre_trained_pick_action.debug_vis_ee_target_only = False
    if getattr(env_cfg, "commands", None) is not None and hasattr(env_cfg.commands, "ee_pose"):
        env_cfg.commands.ee_pose.debug_vis = False
    term_cfg = env_cfg.actions.pre_trained_pick_action
    # VR 遥操：执行端采用"绝对目标 = 标定基准 + 手柄偏移"语义（不滚动累加），
    # 避免手柄微小偏差被积分放大到极限；键盘脚本不设置此项，保持增量语义
    term_cfg.absolute_commands = True
    # IK 对比门控：两种模式都保留“目标偏移”作为高层命令/观测；
    # relative_ik 只改变送进 IK 的位姿形式（绝对 7D vs 每步相对 6D）。
    term_cfg.relative_ik_commands = bool(args.relative_ik)
    term_cfg.low_level_ee_actions.controller.command_type = "pose"
    term_cfg.low_level_ee_actions.controller.use_relative_mode = bool(args.relative_ik)
    term_cfg.low_level_ee_actions.debug_vis = False
    term_cfg.ik_update_period_s = args.ik_update_period
    h85 = "H85D435" in args.task
    if h85:
        import tempfile
        from h85_arm_home import ArmHome, configure_home_safety
        from h85_teleop import GraspFeedback, ManipulationReference, configure_h85

        asset_directory = tempfile.TemporaryDirectory(prefix="h85-vr-")
        urdf_path = env_cfg.scene.robot.spawn.asset_path
        configure_h85(env_cfg, asset_directory.name)
        configure_home_safety(env_cfg)
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    # 保险：关闭 Manager 级 debug 订阅，覆盖 command/action term 自己创建的 marker。
    env.command_manager.set_debug_vis(False)
    env.action_manager.set_debug_vis(False)
    # 再隐藏整个 /Visuals 调试层，避免已经 spawn 的 marker prim 仍然可见。
    import omni.usd
    from pxr import UsdGeom

    visuals_prim = omni.usd.get_context().get_stage().GetPrimAtPath("/Visuals")
    if visuals_prim.IsValid():
        UsdGeom.Imageable(visuals_prim).MakeInvisible()
    # gym.make 可能持有自己的 cfg 副本；运行期再写一次，确保 render_interval 真正生效。
    env.cfg.sim.render_interval = int(args.render_interval)
    env.sim.cfg.render_interval = int(args.render_interval)
    # 拿到执行端 action term，用于 B 键标定时重锚基准
    action_term = env.action_manager.get_term("pre_trained_pick_action")

    reference = (
        ManipulationReference(
            env, action_term, carry_enabled=args.vr_carry,
            carry_tau=args.vr_carry_tau, carry_gain=args.vr_carry_gain,
        ) if h85 else None
    )
    feedback = GraspFeedback(env, track_slip=args.vr_sim_slip) if h85 else None
    camera_rig = _TeleopCameraRig(env, camera_view)
    fisheye_display = TeleopFisheyeDisplay(
        fisheye_spec,
        show_panorama=args.show_panorama,
        stream_images=args.vr_display,
        overview_scene_key="vr_overview_camera" if overview_enabled else None,
        panorama_width=args.panorama_width,
        panorama_height=args.panorama_height,
        show_wrist_camera=args.show_wrist_camera and not main_shows_wrist,
        wrist_scene_key="arm_camera",
        wrist_display_hz=args.wrist_display_hz,
        panorama_display_hz=args.panorama_display_hz,
        preview_hz=args.preview_hz,
        panorama_backend=args.panorama_backend,
        wrist_window_width=args.wrist_window_width,
        wrist_window_height=args.wrist_window_height,
        wrist_window_pos=tuple(args.wrist_window_pos) if args.wrist_window_pos else None,
        panorama_window_width=args.panorama_window_width,
        panorama_window_height=args.panorama_window_height,
        panorama_window_pos=tuple(args.panorama_window_pos) if args.panorama_window_pos else None,
        show_front_camera=args.show_front_camera and not main_shows_front,
        front_scene_key="nav_camera",
        front_display_hz=args.front_display_hz,
        front_window_width=args.front_window_width,
        front_window_height=args.front_window_height,
        front_window_pos=tuple(args.front_window_pos) if args.front_window_pos else None,
        app_width=args.width,
        app_height=args.height,
        profiler=profiler,
        ui_snapshot_dir=args.ui_snapshot_dir,
    )

    # ── 2. 创建 VR 设备 ────────────────────────────────────────────────
    # 默认值即当前最舒服的组合：
    #   --no-stick-shaping --arm-clutch --body-clutch
    publisher = None
    if args.vr_display:
        from vr_media.frame_source import AtlasPublisher
        publisher = AtlasPublisher(quality=args.vr_quality)
        publisher.reset()
        import atexit
        atexit.register(publisher.close)
    device_cfg = VRLocoManipTeleopCfg(
        analog_gripper=h85,
        v_x_sensitivity=1.0 if h85 else 5.0,
        vr_display=args.vr_display,
        vr_transport=args.vr_transport,
        vr_wrist_focus=args.vr_wrist_focus,
        vr_panorama_mirror=args.fisheye_rig in ("two", "dual"),
        vr_layout=vr_layout,
        vr_overview=overview_enabled,
    )
    print(
        "[VR feel] "
        f"stick_shaping={device_cfg.stick_shaping_enabled} "
        f"arm_clutch={device_cfg.arm_clutch_enabled} body_clutch={device_cfg.body_clutch_enabled} "
        f"relative_ik={term_cfg.relative_ik_commands} render_interval={env.cfg.sim.render_interval} "
        f"camera_view={camera_view}"
    )
    teleop_interface = VRLocoManipTeleop(device_cfg)
    arm_home = ArmHome(env, action_term, reference, feedback, teleop_interface, urdf_path) if h85 else None
    detailed_profiler = None
    fast_stepper = None
    if args.profile_detailed:
        detailed_profiler = DetailedStepProfiler(env, profiler)
        detailed_profiler.install()
    if args.fast_teleop:
        fast_stepper = FastTeleopStepper(
            env,
            render_hz=args.fast_render_hz,
            write_targets_each_tick=args.fast_write_each_tick,
            robot_hot_loop=args.fast_robot_hot_loop,
            robot_hot_period_s=args.fast_robot_hot_period,
            robot_only_write=args.fast_robot_only_write,
            profiler=profiler,
        )
    # 摇杆斜率限制按仿真步长（而非墙钟）计算，不受仿真实时因子影响
    _step_dt = getattr(env, "step_dt", None)
    if _step_dt is not None:
        teleop_interface.set_step_dt(float(_step_dt))
    print(teleop_interface)

    # ── 3. 控制标志 ────────────────────────────────────────────────────
    teleoperation_active = True
    should_reset = False

    def request_reset() -> None:
        nonlocal should_reset
        should_reset = True
        if arm_home is not None:
            arm_home.reset()
        print("[Teleop] Reset requested — will execute on next step")

    def start_teleoperation() -> None:
        nonlocal teleoperation_active
        teleoperation_active = True
        print("[Teleop] Teleoperation ACTIVATED")

    def stop_teleoperation() -> None:
        nonlocal teleoperation_active
        teleoperation_active = False
        print("[Teleop] Teleoperation DEACTIVATED")

    def request_recalibrate() -> None:
        action_term.recalibrate()
        if reference is not None:
            reference.reset()
        print("[Teleop] Action-term reference recalibrated to current robot pose")

    # 左 X / 左 Y → 重置环境（VRLocoManipTeleop 内部已 reset 命令向量，此处额外 reset env + 重锚基准）
    teleop_interface.add_callback("R", request_reset)
    teleop_interface.add_callback("N", request_reset)
    # 右 B → 开始控制 + 重新标定（重锚执行端基准到机器人当前位姿）
    teleop_interface.add_callback("S", request_recalibrate)
    if reference is not None:
        teleop_interface.add_callback("A", reference.cycle)
        teleop_interface.add_callback("H", feedback.toggle_hold)
        teleop_interface.add_callback("HOME", arm_home.request)
        teleop_interface.add_callback("HOME_CANCEL", arm_home.request_cancel)

    print("\n" + "=" * 56)
    print("  VR 遥操作控制说明（底盘 + 机身姿态 + 机械臂 + 夹爪）")
    print("=" * 56)
    print("  ── 底盘速度 ──────────────────────────────────────")
    print("  左摇杆 Y        前进 / 后退  (v_x)")
    print("  左摇杆 X        左移 / 右移  (v_y)")
    print("  右摇杆 X        左转 / 右转  (ω_z)")
    print("  ── 机身姿态（相对标定原点，静止即保持）────────────")
    print("  左手 Z 移动     升高 / 降低机身  (Δheight)")
    print("  左手旋转        机身 pitch / roll")
    print("  左手扳机        按住持续升高机身")
    print("  ── 机械臂末端（相对标定原点，静止即保持）──────────")
    print("  右手位置偏移    EE 位置（x/y/z）")
    print("  右手旋转偏移    EE 姿态（roll/pitch/yaw）")
    print("  ── 夹爪 ──────────────────────────────────────────")
    print("  右手扳机        松开张开，按下夹紧，行程控制力上限" if h85 else "  右手扳机        按住开爪，松开合爪")
    if h85:
        print("  左摇杆按下      保持夹持并进入 CARRY / 解除保持" if args.vr_carry else
              "  左摇杆按下      双指接触后保持夹持 / 解除保持")
        print("  右 A            普通 1x / 世界 0.5x / 世界 XYZ 0.3x")
        if args.vr_carry:
            print("                  保持夹持时可进入 CARRY，按 A 切回精细操作")
        print("  右离合快速三击   自动收臂，再按离合可中断")
    print("  ── 全局 ──────────────────────────────────────────")
    print("  右 B           开始控制 + 重新标定")
    print("  左 X / 左 Y    重置环境 + 命令清零")
    print("=" * 56 + "\n")

    if overview_enabled:
        from isaaclab.utils.math import quat_apply, yaw_quat
        overview_eye = torch.tensor(args.vr_overview_offset, dtype=torch.float32, device=env.device).expand(args.num_envs, -1)
        overview_target = torch.tensor(args.vr_overview_target, dtype=torch.float32, device=env.device).expand(args.num_envs, -1)
        overview_camera = env.scene.sensors["vr_overview_camera"]

        def update_overview_pose():
            robot = env.scene["robot"]
            root = robot.data.root_pos_w
            yaw = yaw_quat(robot.data.root_quat_w)
            if reference is not None and (reference.world_locked or teleop_interface.right_focus_active):
                ee = robot.data.body_pos_w[:, action_term._ee_body_idx]
                q = robot.data.body_quat_w[:, action_term._ee_body_idx]
                center = ee + quat_apply(q, reference.tcp)
                eye = torch.tensor([0.35, -0.40, 0.22], device=env.device).expand(args.num_envs, -1)
                overview_camera.set_world_poses_from_view(center + quat_apply(yaw, eye), center)
                return
            overview_camera.set_world_poses_from_view(
                root + quat_apply(yaw, overview_eye),
                root + quat_apply(yaw, overview_target),
            )

    def update_overview_for_render():
        with profiler.measure("vr_overview_pose_ms"):
            update_overview_pose()

    before_render = update_overview_for_render if overview_enabled else None
    env.reset()
    if overview_enabled:
        update_overview_pose()
    teleop_interface.reset()
    action_term.recalibrate()
    profiler.reset_clock()

    # ── 4. 仿真主循环 ──────────────────────────────────────────────────
    step_count = 0
    while simulation_app.is_running():
        try:
            with torch.inference_mode():
                # 读取 13 维指令（已包含 gripper）
                # layout: [vx, vy, wz, Δex, Δey, Δez, Δer, Δep, Δeyaw,
                #          Δbh, Δbp, Δbr, gripper]
                cmd13: np.ndarray = teleop_interface.advance()   # (13,)

                if should_reset:
                    env.reset()
                    if publisher is not None:
                        publisher.reset()
                        fisheye_display.invalidate_stream_frames()
                    teleop_interface.reset()
                    action_term.recalibrate()
                    if reference is not None:
                        reference.reset()
                        feedback.reset()
                        arm_home.reset()
                    if overview_enabled:
                        update_overview_pose()
                    should_reset = False
                    print("[Teleop] Environment reset complete")
                    continue

                if overview_enabled and (fast_stepper is None or not teleoperation_active):
                    update_overview_for_render()
                if teleoperation_active:
                    actions = (
                        torch.tensor(cmd13, dtype=torch.float32, device=env.device)
                        .unsqueeze(0)
                        .expand(args.num_envs, -1)
                        .clone()
                    )   # (num_envs, 13)
                    if arm_home is not None:
                        if not (arm_home.active or arm_home.requested):
                            reference.sync_hold(feedback.gripper.held_travel is not None)
                        actions = arm_home.prepare(actions)
                    with profiler.measure("env_step_ms"):
                        if fast_stepper is not None:
                            fast_stepper.step(actions, before_render=before_render)
                        else:
                            env.step(actions)
                else:
                    with profiler.measure("env_step_ms"):
                        env.sim.render()

                if feedback is not None:
                    feedback.update()
                    arm_home.after_step()
                # Camera.data lazily pulls render buffers. Only process a new
                # rendered scene in the fast path, avoiding duplicate capture,
                # reprojection and HUD work on physics-only steps.
                if fast_stepper is None or not teleoperation_active or fast_stepper.last_step_rendered:
                    fisheye_display.update(env)
                    if publisher is not None:
                        with profiler.measure("vr_publish_ms"):
                            snapshot = fisheye_display.stream_snapshot()
                            if feedback is not None:
                                snapshot = feedback.overlay(
                                    snapshot, reference.mode, action_term, arm_home,
                                    carry_correction=reference.carry.correction,
                                )
                            publisher.publish(snapshot)
                step_count += 1

                if args.max_steps > 0 and step_count >= args.max_steps:
                    print(f"[Teleop] reached --max-steps={args.max_steps}")
                    break
                profiler.tick()

        except Exception as e:
            print(f"[Teleop] Error during simulation step: {e}")
            raise

    if publisher is not None:
        publisher.close()
    fisheye_display.save_ui_snapshots()
    fisheye_display.close()
    camera_rig.close()
    if detailed_profiler is not None:
        detailed_profiler.uninstall()
    env.close()
    if h85:
        asset_directory.cleanup()
    profiler.write(force=True)
    profiler.print_summary()


if __name__ == "__main__":
    main()
    simulation_app.close()
