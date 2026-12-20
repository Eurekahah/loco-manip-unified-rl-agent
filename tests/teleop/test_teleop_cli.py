from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

from scripts.tools.teleop_cli import (
    add_debug_vis_args,
    add_standstill_filter_args,
    apply_debug_vis_args,
    apply_standstill_filter_args,
    debug_vis_enabled,
    prefer_cpu_for_single_env_teleop,
)
from scripts.tools.fisheye_cli import add_fisheye_args, bottom_row_layout

FILTER_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "source"
    / "rl_training"
    / "rl_training"
    / "tasks"
    / "manager_based"
    / "locomotion"
    / "velocity"
    / "mdp"
    / "low_speed_filter.py"
)


def _load_filter_module():
    spec = importlib.util.spec_from_file_location("low_speed_filter_teleop_test_module", FILTER_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_teleop_defaults_match_m20_standard_preset() -> None:
    parser = argparse.ArgumentParser()
    add_standstill_filter_args(parser)
    args = parser.parse_args([])
    preset = _load_filter_module().M20_STANDSTILL_PRESET

    assert args.standstill_command_threshold == preset.command_threshold
    assert args.standstill_leg_deadband == preset.leg_deadband
    assert args.standstill_leg_cutoff_hz == preset.leg_cutoff_hz
    assert args.standstill_wheel_deadband == preset.wheel_deadband
    assert args.standstill_wheel_cutoff_hz == preset.wheel_cutoff_hz
    assert args.standstill_wheel_all_zero_deadband == preset.wheel_all_zero_deadband


def test_single_env_teleop_defaults_to_cpu() -> None:
    args = SimpleNamespace(num_envs=1, device="cuda:0")

    changed = prefer_cpu_for_single_env_teleop(args, argv=[])

    assert changed
    assert args.device == "cpu"


def test_explicit_device_overrides_fast_default() -> None:
    args = SimpleNamespace(num_envs=1, device="cuda:0")

    changed = prefer_cpu_for_single_env_teleop(
        args,
        argv=["--device", "cuda:0"],
    )

    assert not changed
    assert args.device == "cuda:0"


def test_multi_env_keeps_device() -> None:
    multi_env = SimpleNamespace(num_envs=2, device="cuda:0")

    assert not prefer_cpu_for_single_env_teleop(multi_env, argv=[])
    assert multi_env.device == "cuda:0"


def test_debug_vis_defaults_off() -> None:
    parser = argparse.ArgumentParser()
    add_debug_vis_args(parser)

    args = parser.parse_args([])

    assert not args.debug_vis
    assert not args.debug_vis_ee_target_only
    assert not debug_vis_enabled(args)


def test_debug_vis_ee_target_only_enables_visualization() -> None:
    parser = argparse.ArgumentParser()
    add_debug_vis_args(parser)
    args = parser.parse_args(["--debug-vis-ee-target-only"])

    assert debug_vis_enabled(args)


def test_apply_debug_vis_args_configures_action_term() -> None:
    parser = argparse.ArgumentParser()
    add_debug_vis_args(parser)
    args = parser.parse_args(["--debug-vis-ee-target-only"])
    action_term = SimpleNamespace(
        debug_vis=False,
        debug_vis_ee_target_only=False,
        low_level_ee_actions=SimpleNamespace(debug_vis=True),
    )
    env_cfg = SimpleNamespace(
        actions=SimpleNamespace(pre_trained_pick_action=action_term),
        commands=SimpleNamespace(ee_pose=SimpleNamespace(debug_vis=True)),
    )

    assert apply_debug_vis_args(env_cfg, args)
    assert action_term.debug_vis
    assert action_term.debug_vis_ee_target_only
    assert not env_cfg.commands.ee_pose.debug_vis
    assert not action_term.low_level_ee_actions.debug_vis


def test_apply_debug_vis_args_defaults_to_disabled() -> None:
    parser = argparse.ArgumentParser()
    add_debug_vis_args(parser)
    args = parser.parse_args([])
    action_term = SimpleNamespace(
        debug_vis=True,
        debug_vis_ee_target_only=True,
        low_level_ee_actions=SimpleNamespace(debug_vis=True),
    )
    env_cfg = SimpleNamespace(
        actions=SimpleNamespace(pre_trained_pick_action=action_term),
        commands=SimpleNamespace(ee_pose=SimpleNamespace(debug_vis=True)),
    )

    assert apply_debug_vis_args(env_cfg, args)
    assert not action_term.debug_vis
    assert not action_term.debug_vis_ee_target_only
    assert not env_cfg.commands.ee_pose.debug_vis
    assert not action_term.low_level_ee_actions.debug_vis


def test_teleop_fisheye_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_fisheye_args(parser, include_panorama=True)
    parser.set_defaults(headless=False)

    args = parser.parse_args([])

    assert args.fisheye_rig == "four"
    assert args.panorama_backend == "gpu"
    assert args.show_panorama
    assert args.show_wrist_camera
    assert args.show_front_camera
    assert args.panorama_window_pos is None
    assert args.wrist_window_pos is None
    assert args.front_window_pos is None


def test_legacy_fisheye_defaults_stay_off() -> None:
    parser = argparse.ArgumentParser()
    add_fisheye_args(
        parser,
        include_panorama=True,
        rig_default="none",
        show_wrist_default=False,
        show_panorama_default=False,
        show_front_default=False,
    )
    parser.set_defaults(headless=False)

    args = parser.parse_args([])

    assert args.fisheye_rig == "none"
    assert not args.show_panorama
    assert not args.show_wrist_camera
    assert not args.show_front_camera


def test_bottom_row_layout_does_not_overlap() -> None:
    panels = [(560, 280, 52), (240, 240, 44), (320, 240, 44)]

    layout = bottom_row_layout(panels, app_width=1280, app_height=720)

    assert len(layout) == 3
    for (x, y, width, height), (_, _, title) in zip(layout, panels):
        assert x >= 0
        assert y >= 0
        assert x + width <= 1280
        assert y + height + title == 720 - 12
    for left, right in zip(layout, layout[1:]):
        assert left[0] + left[2] <= right[0]


def test_bottom_row_layout_scales_down_when_too_wide() -> None:
    panels = [(960, 480, 52), (640, 480, 44), (640, 480, 44)]

    layout = bottom_row_layout(panels, app_width=1280, app_height=720)

    assert sum(item[2] for item in layout) <= 1280
    for left, right in zip(layout, layout[1:]):
        assert left[0] + left[2] <= right[0]


def _standstill_args(**overrides):
    parser = argparse.ArgumentParser()
    add_standstill_filter_args(parser)
    args = parser.parse_args([])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _standstill_env_cfg():
    def _filter():
        return SimpleNamespace(
            enabled=True,
            command_threshold=0.1,
            low_speed_threshold=0.0,
            all_zero_low_speed_threshold=None,
            cutoff_hz=0.0,
            all_zero_cutoff_hz=None,
            all_zero_hard_zero=False,
        )

    leg = SimpleNamespace(low_speed_filter=_filter())
    wheel = SimpleNamespace(low_speed_filter=_filter())
    term = SimpleNamespace(low_level_leg_actions=leg, low_level_wheel_actions=wheel)
    return SimpleNamespace(actions=SimpleNamespace(pre_trained_pick_action=term)), leg, wheel


def test_standstill_hard_zero_defaults_to_wheel_only() -> None:
    env_cfg, leg, wheel = _standstill_env_cfg()

    assert apply_standstill_filter_args(env_cfg, _standstill_args())

    assert wheel.low_speed_filter.all_zero_hard_zero
    assert not leg.low_speed_filter.all_zero_hard_zero
    assert leg.low_speed_filter.enabled and wheel.low_speed_filter.enabled


def test_standstill_hard_zero_scope_both_also_zeroes_leg() -> None:
    env_cfg, leg, wheel = _standstill_env_cfg()

    assert apply_standstill_filter_args(
        env_cfg, _standstill_args(standstill_hard_zero_scope="both")
    )

    assert leg.low_speed_filter.all_zero_hard_zero
    assert wheel.low_speed_filter.all_zero_hard_zero


def test_standstill_hard_zero_can_be_disabled() -> None:
    env_cfg, leg, wheel = _standstill_env_cfg()

    assert apply_standstill_filter_args(env_cfg, _standstill_args(standstill_hard_zero=False))

    assert not leg.low_speed_filter.all_zero_hard_zero
    assert not wheel.low_speed_filter.all_zero_hard_zero


def test_standstill_filter_disabled_turns_everything_off() -> None:
    env_cfg, leg, wheel = _standstill_env_cfg()

    assert apply_standstill_filter_args(env_cfg, _standstill_args(low_speed_filter=False))

    for action_cfg in (leg, wheel):
        assert not action_cfg.low_speed_filter.enabled
        assert not action_cfg.low_speed_filter.all_zero_hard_zero
