"""Shared teleoperation CLI defaults that must be applied before AppLauncher."""

from __future__ import annotations

import argparse
import sys


def _has_explicit_device(argv: list[str]) -> bool:
    return any(item == "--device" or item.startswith("--device=") for item in argv)


def prefer_cpu_for_single_env_teleop(
    args,
    *,
    argv: list[str] | None = None,
) -> bool:
    """Use CPU physics for single-env teleoperation unless explicitly overridden.

    Isaac Lab documents that CPU physics can reduce latency for single-env
    teleoperation because GPU pipelines pay synchronization overhead without
    amortizing it across many environments.
    """
    if int(getattr(args, "num_envs", 1)) != 1:
        return False
    argv = sys.argv[1:] if argv is None else argv
    if _has_explicit_device(argv):
        return False
    if str(getattr(args, "device", "")).startswith("cpu"):
        return False

    args.device = "cpu"
    print(
        "[Teleop] single-env teleoperation uses CPU physics by default; "
        "pass --device cuda:0 to override"
    )
    return True


def add_debug_vis_args(parser) -> None:
    """Add teleoperation debug-marker options shared by keyboard and VR scripts."""
    parser.add_argument(
        "--debug-vis",
        action="store_true",
        help=(
            "显示遥操调试标记：底盘期望/当前速度箭头，以及机械臂末端"
            "目标位姿和当前位姿坐标轴。"
            "默认关闭，避免第一人称视角被标记遮挡。"
        ),
    )
    parser.add_argument(
        "--debug-vis-ee-target-only",
        action="store_true",
        help=(
            "仅显示机械臂末端目标位姿和当前位姿坐标轴，不显示底盘速度箭头；"
            "该选项会自动开启 debug visualization。"
        ),
    )


def debug_vis_enabled(args) -> bool:
    """Return whether any teleoperation debug visualization was requested."""
    return bool(
        getattr(args, "debug_vis", False)
        or getattr(args, "debug_vis_ee_target_only", False)
    )


def apply_debug_vis_args(env_cfg, args) -> bool:
    """Apply teleoperation debug-marker options to the high-level action term."""
    actions = getattr(env_cfg, "actions", None)
    term = getattr(actions, "pre_trained_pick_action", None)
    if term is None:
        return False

    enabled = debug_vis_enabled(args)
    ee_target_only = bool(getattr(args, "debug_vis_ee_target_only", False))
    term.debug_vis = enabled
    term.debug_vis_ee_target_only = ee_target_only

    # The action term already renders the EE target. Keep command and low-level
    # IK markers disabled so a single target does not appear multiple times.
    commands = getattr(env_cfg, "commands", None)
    ee_pose = getattr(commands, "ee_pose", None) if commands is not None else None
    if ee_pose is not None and hasattr(ee_pose, "debug_vis"):
        ee_pose.debug_vis = False
    low_level_ee = getattr(term, "low_level_ee_actions", None)
    if low_level_ee is not None and hasattr(low_level_ee, "debug_vis"):
        low_level_ee.debug_vis = False

    print(
        "[Teleop] debug visualization: "
        f"enabled={enabled} ee_target_only={ee_target_only}"
    )
    return True


def add_standstill_filter_args(parser) -> None:
    """Add the standstill low-speed filter options shared by teleop scripts.

    These are the project-standard M20 values.  They mirror
    ``M20_STANDSTILL_PRESET`` in ``low_speed_filter.py`` (which this module
    cannot import directly because it must stay usable before AppLauncher);
    ``tests/teleop/test_teleop_cli.py`` asserts the two stay in sync.

    Deployment default: hard zero the *wheel* action for an all-zero base
    command (the trained low-level policy carries a wheel bias at standstill),
    while lateral / yaw commands only get a small dead band so they stay
    responsive.  Legs are never hard zeroed.
    """
    parser.add_argument(
        "--low-speed-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="启用低层腿/轮动作的静止低速滤波（默认开启）。",
    )
    parser.add_argument(
        "--standstill-hard-zero",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "vx=vy=wz=0 时把动作强制置零（默认开启）。"
            "关闭后退回“死区 + 低通”的软滤波。"
        ),
    )
    parser.add_argument(
        "--standstill-hard-zero-scope",
        choices=("wheel", "leg", "both"),
        default="wheel",
        help=(
            "硬停作用范围（默认 wheel）。只抑制轮子在零速命令下的动作；"
            "both 会把腿动作也归零（实验项，训练里开启会显著抬高摔倒率）。"
        ),
    )
    parser.add_argument(
        "--standstill-command-threshold",
        type=float,
        default=0.1,
        help="速度指令分量绝对值低于该阈值即视为 0（m/s 或 rad/s，默认 0.1）。",
    )
    parser.add_argument(
        "--standstill-leg-deadband",
        type=float,
        default=0.02,
        help="仅在 vx=0 时生效的腿部动作死区（归一化动作，默认 0.02）。",
    )
    parser.add_argument(
        "--standstill-leg-cutoff-hz",
        type=float,
        default=8.0,
        help="仅在 vx=0 时生效的腿部一阶低通截止频率（默认 8 Hz）。",
    )
    parser.add_argument(
        "--standstill-wheel-deadband",
        type=float,
        default=0.04,
        help="仅在 vx=0（vy/wz 可非零）时生效的轮子动作死区（默认 0.04）。",
    )
    parser.add_argument(
        "--standstill-wheel-cutoff-hz",
        type=float,
        default=2.0,
        help="仅在 vx=0 时生效的轮子一阶低通截止频率（默认 2 Hz）。",
    )
    parser.add_argument(
        "--standstill-wheel-all-zero-deadband",
        type=float,
        default=0.6,
        help=(
            "vx=vy=wz=0 时轮子动作死区（默认 0.6）。"
            "开启 --standstill-hard-zero 时该值不再影响全零命令，仅作为软滤波回退值。"
        ),
    )


def apply_standstill_filter_args(env_cfg, args) -> bool:
    """Write the teleop CLI filter options into the resolved low-level action cfg."""
    actions = getattr(env_cfg, "actions", None)
    term = getattr(actions, "pre_trained_pick_action", None)
    if term is None:
        return False
    applied = False
    scope = str(args.standstill_hard_zero_scope)
    hard_zero_terms = {
        "wheel": ("low_level_wheel_actions",),
        "leg": ("low_level_leg_actions",),
        "both": ("low_level_leg_actions", "low_level_wheel_actions"),
    }[scope]
    specs = (
        (
            "low_level_leg_actions",
            args.standstill_leg_deadband,
            args.standstill_leg_deadband,
            args.standstill_leg_cutoff_hz,
        ),
        (
            "low_level_wheel_actions",
            args.standstill_wheel_deadband,
            args.standstill_wheel_all_zero_deadband,
            args.standstill_wheel_cutoff_hz,
        ),
    )
    for name, deadband, all_zero_deadband, cutoff_hz in specs:
        action_cfg = getattr(term, name, None)
        filt = getattr(action_cfg, "low_speed_filter", None) if action_cfg is not None else None
        if filt is None:
            continue
        filt.enabled = bool(args.low_speed_filter)
        filt.command_threshold = float(args.standstill_command_threshold)
        filt.low_speed_threshold = float(deadband)
        filt.all_zero_low_speed_threshold = float(all_zero_deadband)
        filt.cutoff_hz = float(cutoff_hz)
        filt.all_zero_cutoff_hz = None
        filt.all_zero_hard_zero = bool(
            args.low_speed_filter and args.standstill_hard_zero and name in hard_zero_terms
        )
        applied = True
    if applied:
        print(
            "[Teleop] standstill filter: "
            f"enabled={bool(args.low_speed_filter)} "
            f"cmd_thr={args.standstill_command_threshold} "
            f"leg={args.standstill_leg_deadband}/{args.standstill_leg_cutoff_hz}Hz "
            f"wheel={args.standstill_wheel_deadband}/{args.standstill_wheel_cutoff_hz}Hz "
            f"all_zero={args.standstill_wheel_all_zero_deadband} "
            f"hard_zero={bool(args.low_speed_filter and args.standstill_hard_zero)}"
            f"({scope})"
        )
    return applied
