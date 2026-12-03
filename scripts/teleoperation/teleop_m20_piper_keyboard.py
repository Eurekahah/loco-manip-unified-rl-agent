# scripts/teleoperation/teleop_m20_piper_keyboard.py

import argparse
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
    "--render-interval",
    type=int,
    default=4,
    help="Isaac Sim 每多少个物理步渲染一次；默认 4（每个 env step 渲染一次）。",
)
parser.add_argument(
    "--camera-view",
    choices=("free", "chest", "front", "wrist", "both"),
    default="free",
    help=(
        "主视口：free=自由视角（默认，保持原位置），chest/front=前视，"
        "wrist=腕部，both=前视主视口。全景/腕部/前视另外在底部一排小窗口显示。"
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
add_standstill_filter_args(parser)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(rendering_mode="balanced")
args = parser.parse_args()
if args.render_interval < 1:
    parser.error("--render-interval 必须 >= 1")
if args.width <= 0 or args.height <= 0:
    parser.error("--width and --height must be positive")
if args.headless and args.camera_view != "free":
    parser.error("--camera-view 需要 GUI；headless 模式只能使用 free。")
if args.max_steps < 0:
    parser.error("--max-steps must be >= 0")
if args.fast_render_hz <= 0.0:
    parser.error("--fast-render-hz must be > 0")
if args.ik_update_period < 0.0:
    parser.error("--ik-update-period must be >= 0")
if args.fast_robot_hot_period <= 0.0:
    parser.error("--fast-robot-hot-period must be > 0")
validate_fisheye_args(parser, args, include_panorama=True)
prefer_cpu_for_single_env_teleop(args)
args.enable_cameras = bool(
    getattr(args, "enable_cameras", False)
    or args.fisheye_rig != "none"
    or args.camera_view != "free"
    or args.show_panorama
    or args.show_wrist_camera
    or args.show_front_camera
)
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# --- 以下在 sim 启动后 import ---
import gymnasium as gym
from isaaclab_tasks.utils import parse_env_cfg
from rl_training.devices.keyboard_loco_manip_teleop import KeyboardLocoManipTeleop, KeyboardLocoManipTeleopCfg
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
    """Optionally bind the main viewport to a robot camera.

    The default is ``free``: the main viewport keeps its original free camera
    while panorama/front/wrist previews live in the bottom-row UI windows.
    """

    def __init__(self, env, mode: str):
        if mode == "free":
            return

        import omni.kit.commands
        from omni.kit.viewport.utility import get_active_viewport

        active_viewport = get_active_viewport()
        front_camera_path = (
            str(env.scene["front_camera"]._view.prim_paths[0])
            if mode in {"chest", "front", "both"}
            else None
        )
        wrist_camera_path = (
            str(env.scene["wrist_camera"]._view.prim_paths[0])
            if mode in {"wrist", "both"}
            else None
        )
        primary_path = (
            front_camera_path if mode in {"chest", "front", "both"} else wrist_camera_path
        )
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
    env_cfg.sim.render_interval = int(args.render_interval)
    apply_standstill_filter_args(env_cfg, args)

    main_shows_front = args.camera_view in {"chest", "front", "both"}
    main_shows_wrist = args.camera_view == "wrist"
    needs_front_camera = main_shows_front or args.show_front_camera
    needs_wrist_camera = main_shows_wrist or args.show_wrist_camera
    if needs_front_camera:
        from rl_training.tasks.manager_based.locomotion.highlevel.config.rear_pick.scene_cfg import (
            make_rear_pick_front_camera,
        )

        front_cfg = make_rear_pick_front_camera(
            width=640,
            height=480,
            update_period=0.0,
        )
        front_cfg.data_types = ["rgb"]
        env_cfg.scene.front_camera = front_cfg
    if needs_wrist_camera:
        if is_as2w_piperx_task(args.task):
            arm_cfg = make_as2w_piperx_wrist_camera(
                width=224,
                height=224,
                update_period=0.0,
            )
        else:
            from rl_training.tasks.manager_based.locomotion.highlevel.config.low_shelf_place.scene_cfg import (
                make_wrist_camera,
            )

            arm_cfg = make_wrist_camera(
                width=224,
                height=224,
                update_period=0.0,
            )
        arm_cfg.data_types = ["rgb"]
        env_cfg.scene.wrist_camera = arm_cfg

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

    env_cfg.actions.pre_trained_pick_action.debug_vis = False
    env_cfg.actions.pre_trained_pick_action.debug_vis_ee_target_only = False
    if getattr(env_cfg, "commands", None) is not None and hasattr(env_cfg.commands, "ee_pose"):
        env_cfg.commands.ee_pose.debug_vis = False
    env_cfg.actions.pre_trained_pick_action.low_level_ee_actions.debug_vis = False
    env_cfg.actions.pre_trained_pick_action.ik_update_period_s = args.ik_update_period
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    env.cfg.sim.render_interval = int(args.render_interval)
    env.sim.cfg.render_interval = int(args.render_interval)
    env.command_manager.set_debug_vis(False)
    env.action_manager.set_debug_vis(False)

    import omni.usd
    from pxr import UsdGeom

    visuals_prim = omni.usd.get_context().get_stage().GetPrimAtPath("/Visuals")
    if visuals_prim.IsValid():
        UsdGeom.Imageable(visuals_prim).MakeInvisible()

    camera_rig = _TeleopCameraRig(env, args.camera_view)
    fisheye_display = TeleopFisheyeDisplay(
        fisheye_spec,
        show_panorama=args.show_panorama,
        panorama_width=args.panorama_width,
        panorama_height=args.panorama_height,
        show_wrist_camera=args.show_wrist_camera and not main_shows_wrist,
        wrist_scene_key="wrist_camera",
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
        front_scene_key="front_camera",
        front_display_hz=args.front_display_hz,
        front_window_width=args.front_window_width,
        front_window_height=args.front_window_height,
        front_window_pos=tuple(args.front_window_pos) if args.front_window_pos else None,
        app_width=args.width,
        app_height=args.height,
        profiler=profiler,
        ui_snapshot_dir=args.ui_snapshot_dir,
    )

    # ── 2. 创建键盘设备 ────────────────────────────────────────────────
    device_cfg = KeyboardLocoManipTeleopCfg(
        v_x_sensitivity=0.6,
        v_y_sensitivity=0.4,
        omega_z_sensitivity=0.8,
        height_sensitivity=0.05,
        pitch_sensitivity=0.05,
        roll_sensitivity=0.05,
        ee_pos_sensitivity=0.05,
        ee_orn_sensitivity=0.05,
    )
    teleop_interface = KeyboardLocoManipTeleop(device_cfg)
    print(teleop_interface)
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

    # ── 3. 控制标志 ────────────────────────────────────────────────────
    teleoperation_active = True
    should_reset = False

    def request_reset() -> None:
        nonlocal should_reset
        should_reset = True
        print("[Teleop] Reset requested — will execute on next step")

    def start_teleoperation() -> None:
        nonlocal teleoperation_active
        teleoperation_active = True
        print("[Teleop] Teleoperation ACTIVATED")

    def stop_teleoperation() -> None:
        nonlocal teleoperation_active
        teleoperation_active = False
        print("[Teleop] Teleoperation DEACTIVATED")

    # L 键 → 重置环境（KeyboardLocoManipTeleop 内部 L 已 reset 命令向量，此处额外 reset env）
    teleop_interface.add_callback("L", request_reset)

    print("\n" + "=" * 56)
    print("  遥操作控制说明（底盘 + 机身姿态 + 机械臂 + 夹爪）")
    print("=" * 56)
    print("  ── 底盘速度 ──────────────────────────────────────")
    print("  ↑ / ↓          前进 / 后退  (v_x)")
    print("  ← / →          左移 / 右移  (v_y)")
    print("  Z  / X         左转 / 右转  (ω_z)")
    print("  ── 机身姿态（增量，松键归零）──────────────────────")
    print("  C  / V         升高 / 降低机身  (Δheight)")
    print("  B  / N         抬头 / 低头      (Δpitch)")
    print("  [  / ]         左倾 / 右倾      (Δroll)")
    print("  ── 机械臂末端位置（数字键盘，增量）────────────────")
    print("  Num8 / Num2    EE Δx +/-")
    print("  Num4 / Num6    EE Δy +/-")
    print("  Num7 / Num9    EE Δz +/-")
    print("  ── 机械臂末端姿态（数字键盘，增量）────────────────")
    print("  Num1 / Num3    EE Δroll  +/-")
    print("  Num0 / Num.    EE Δpitch +/-")
    print("  Num+ / Num-    EE Δyaw   +/-")
    print("  ── 夹爪 ──────────────────────────────────────────")
    print("  G              切换夹爪开/合（toggle）")
    print("  ── 全局 ──────────────────────────────────────────")
    print("  L              重置环境 + 命令清零")
    print("=" * 56 + "\n")

    env.reset()
    teleop_interface.reset()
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

                if teleoperation_active:
                    actions = (
                        torch.tensor(cmd13, dtype=torch.float32, device=env.device)
                        .unsqueeze(0)
                        .expand(args.num_envs, -1)
                        .clone()
                    )   # (num_envs, 13)
                    # print(
                    #     f"[Teleop] chassis=({cmd13[0]:.2f},{cmd13[1]:.2f},{cmd13[2]:.2f}) "
                    #     f"ee_pos=({cmd13[3]:.3f},{cmd13[4]:.3f},{cmd13[5]:.3f}) "
                    #     f"ee_orn=({cmd13[6]:.3f},{cmd13[7]:.3f},{cmd13[8]:.3f}) "
                    #     f"body=({cmd13[9]:.3f},{cmd13[10]:.3f},{cmd13[11]:.3f}) "
                    #     f"grip={int(cmd13[12])}"
                    # )
                    with profiler.measure("env_step_ms"):
                        if fast_stepper is not None:
                            fast_stepper.step(actions)
                        else:
                            env.step(actions)
                else:
                    with profiler.measure("env_step_ms"):
                        env.sim.render()

                fisheye_display.update(env)
                step_count += 1

                if should_reset:
                    env.reset()
                    teleop_interface.reset()
                    should_reset = False
                    print("[Teleop] Environment reset complete")
                if args.max_steps > 0 and step_count >= args.max_steps:
                    print(f"[Teleop] reached --max-steps={args.max_steps}")
                    break
                profiler.tick()

        except Exception as e:
            print(f"[Teleop] Error during simulation step: {e}")
            raise

    fisheye_display.save_ui_snapshots()
    fisheye_display.close()
    camera_rig.close()
    if detailed_profiler is not None:
        detailed_profiler.uninstall()
    env.close()
    profiler.write(force=True)
    profiler.print_summary()


if __name__ == "__main__":
    main()
    simulation_app.close()
