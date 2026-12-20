"""Pure logic tests for the fall-gated stair curriculum."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = (
    ROOT
    / "source"
    / "rl_training"
    / "rl_training"
    / "tasks"
    / "manager_based"
    / "locomotion"
    / "velocity"
    / "config"
    / "wheeled"
    / "as2w_piperx"
    / "low_level"
)
PKG = (
    "rl_training.tasks.manager_based.locomotion.velocity.config.wheeled."
    "as2w_piperx.low_level"
)


def _install_stubs() -> None:
    for name in ("isaaclab", "isaaclab.assets", "isaaclab.managers", "isaaclab.terrains"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    sys.modules["isaaclab.assets"].Articulation = type("Articulation", (), {})
    sys.modules["isaaclab.terrains"].TerrainImporter = type("TerrainImporter", (), {})

    class SceneEntityCfg:
        def __init__(self, name="robot"):
            self.name = name

    sys.modules["isaaclab.managers"].SceneEntityCfg = SceneEntityCfg


class _Cfg:
    terrain_type = "generator"
    terrain_generator = None


class _Terrain:
    def __init__(self, n: int):
        self.cfg = _Cfg()
        self.terrain_levels = torch.zeros(n, dtype=torch.long)
        self.terrain_types = torch.arange(n)
        self.last_move_up = None
        self.last_move_down = None

    def update_env_origins(self, env_ids, move_up, move_down):
        self.last_move_up = move_up.clone()
        self.last_move_down = move_down.clone()
        self.terrain_levels[env_ids] += move_up.long() - move_down.long()
        self.terrain_levels.clamp_(min=0)


class _Data:
    def __init__(self, n: int):
        self.root_pos_w = torch.zeros(n, 3)


class _Asset:
    def __init__(self, n: int):
        self.data = _Data(n)


class _Scene:
    def __init__(self, n: int):
        self.robot = _Asset(n)
        self.terrain = _Terrain(n)
        self.env_origins = torch.zeros(n, 3)

    def __getitem__(self, name):
        assert name == "robot"
        return self.robot


class _Commands:
    def __init__(self, n: int):
        self.value = torch.zeros(n, 3)
        self.value[:, 0] = 0.5

    def get_command(self, name):
        assert name == "base_velocity"
        return self.value


class _Terminations:
    def __init__(self, n: int):
        self.terminated = torch.zeros(n, dtype=torch.bool)


class _EventManager:
    def __init__(self):
        self.active_terms = {"interval": ["randomize_push_robot"]}
        self.term_cfg = types.SimpleNamespace(
            params={
                "velocity_range": {
                    "x": (-0.6, 0.6),
                    "y": (-0.3, 0.3),
                    "yaw": (-0.25, 0.25),
                }
            }
        )
        self.set_calls = 0

    def get_term_cfg(self, name):
        assert name == "randomize_push_robot"
        return self.term_cfg

    def set_term_cfg(self, name, cfg):
        assert name == "randomize_push_robot"
        self.term_cfg = cfg
        self.set_calls += 1


class _Env:
    def __init__(self, n: int):
        self.device = torch.device("cpu")
        self.scene = _Scene(n)
        self.command_manager = _Commands(n)
        self.termination_manager = _Terminations(n)
        self.event_manager = _EventManager()
        self.max_episode_length_s = 20.0
        self.common_step_counter = 1


def _module():
    _install_stubs()
    path = CONFIG_DIR / "stair_curriculum.py"
    spec = importlib.util.spec_from_file_location(PKG + ".stair_curriculum", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _set_terrain_categories(
    env: _Env,
    names: tuple[str, ...],
    terrain_types: list[int] | None = None,
) -> None:
    proportions = 1.0 / len(names)
    env.scene.terrain.cfg.terrain_generator = types.SimpleNamespace(
        curriculum=True,
        num_cols=len(names),
        sub_terrains={
            name: types.SimpleNamespace(proportion=proportions)
            for name in names
        },
    )
    env.scene.terrain.terrain_types = torch.tensor(
        terrain_types
        if terrain_types is not None
        else [
            index % len(names)
            for index in range(env.scene.terrain.terrain_levels.numel())
        ]
    )


def test_promotes_after_distance_with_no_falls():
    module = _module()
    env = _Env(2)
    env.scene.robot.data.root_pos_w[:, 0] = torch.tensor([2.0, 0.0])
    out = module.stair_terrain_levels_fall_gated(env, torch.tensor([0, 1]), promotion_distance=1.6)
    torch.testing.assert_close(env.scene.terrain.last_move_up, torch.tensor([True, False]))
    torch.testing.assert_close(env.scene.terrain.last_move_down, torch.tensor([False, True]))
    assert float(out["rolling_fall_rate"]) == 0.0


def test_fall_demotes_even_after_distance():
    module = _module()
    env = _Env(1)
    env.scene.robot.data.root_pos_w[0, 0] = 2.0
    env.termination_manager.terminated[0] = True
    module.stair_terrain_levels_fall_gated(env, torch.tensor([0]), promotion_distance=1.6)
    torch.testing.assert_close(env.scene.terrain.last_move_up, torch.tensor([False]))
    torch.testing.assert_close(env.scene.terrain.last_move_down, torch.tensor([True]))


def test_high_rolling_fall_rate_blocks_promotion():
    module = _module()
    env = _Env(4)
    env.scene.robot.data.root_pos_w[:, 0] = 2.0
    env.termination_manager.terminated[:] = True
    module.stair_terrain_levels_fall_gated(env, torch.arange(4), promotion_distance=1.6)
    env.termination_manager.terminated[:] = False
    module.stair_terrain_levels_fall_gated(env, torch.arange(4), promotion_distance=1.6)
    torch.testing.assert_close(env.scene.terrain.last_move_up, torch.zeros(4, dtype=torch.bool))


def test_low_progress_demotes():
    module = _module()
    env = _Env(1)
    env.scene.robot.data.root_pos_w[0, 0] = 0.2
    module.stair_terrain_levels_fall_gated(
        env,
        torch.tensor([0]),
        promotion_distance=1.6,
        demotion_fraction=0.25,
        max_demotion_distance=0.8,
    )
    torch.testing.assert_close(env.scene.terrain.last_move_down, torch.tensor([True]))


def test_zero_command_does_not_promote():
    module = _module()
    env = _Env(1)
    env.command_manager.value[0, 0] = 0.0
    env.scene.robot.data.root_pos_w[0, 0] = 2.0
    module.stair_terrain_levels_fall_gated(env, torch.tensor([0]), promotion_distance=1.6)
    torch.testing.assert_close(env.scene.terrain.last_move_up, torch.tensor([False]))


def test_fall_rate_is_gated_per_terrain_category():
    module = _module()
    env = _Env(4)
    _set_terrain_categories(
        env,
        ("pyramid_stairs", "pyramid_stairs_inv"),
        terrain_types=[0, 0, 1, 1],
    )
    env.scene.robot.data.root_pos_w[:, 0] = 2.0
    env.termination_manager.terminated[0] = True

    out = module.stair_terrain_levels_fall_gated(
        env,
        torch.arange(4),
        promotion_distance=1.6,
        max_fall_rate=0.02,
    )

    # Downstairs has one fall in two resets, but that must not block upstairs.
    torch.testing.assert_close(
        env.scene.terrain.last_move_up,
        torch.tensor([False, False, True, True]),
    )
    assert float(out["rolling_fall_rate_pyramid_stairs"]) == 0.5
    assert float(out["rolling_fall_rate_pyramid_stairs_inv"]) == 0.0


def test_initial_reset_does_not_change_levels():
    module = _module()
    env = _Env(2)
    env.common_step_counter = 0
    env.scene.robot.data.root_pos_w[:, 0] = 2.0
    module.stair_terrain_levels_fall_gated(env, torch.tensor([0, 1]), promotion_distance=1.6)
    assert env.scene.terrain.last_move_up is None
    assert env.scene.terrain.last_move_down is None


_DISTURBANCE_SPEC = [
    {
        "term": "randomize_push_robot",
        "param": "velocity_range",
        "base": {
            "x": (-0.6, 0.6),
            "y": (-0.3, 0.3),
            "yaw": (-0.25, 0.25),
        },
    }
]


def _disturbance_env(module, n: int = 200):
    env = _Env(n)
    env.common_step_counter = 0
    module.disturbance_levels_fall_gated(
        env,
        torch.arange(n),
        _DISTURBANCE_SPEC,
        window_episodes=n,
        window_steps=4000,
        cooldown_steps=1500,
    )
    env.common_step_counter = 1
    env.scene.robot.data.root_pos_w[:, 0] = 0.8
    return env


def test_disturbance_decreases_quickly_on_high_fall_rate():
    module = _module()
    env = _disturbance_env(module)
    env.termination_manager.terminated[:] = True
    env.common_step_counter = 1600

    out = module.disturbance_levels_fall_gated(
        env,
        torch.arange(env.scene.robot.data.root_pos_w.shape[0]),
        _DISTURBANCE_SPEC,
        window_episodes=200,
        window_steps=4000,
        cooldown_steps=1500,
    )

    assert float(out["disturbance_scale"]) == pytest.approx(0.17)
    assert float(out["rolling_fall_rate"]) == pytest.approx(1.0)
    assert env.event_manager.term_cfg.params["velocity_range"]["x"] == pytest.approx((-0.102, 0.102))


def test_disturbance_increases_slowly_with_progress_and_low_fall_rate():
    module = _module()
    env = _disturbance_env(module)
    env.common_step_counter = 1600

    out = module.disturbance_levels_fall_gated(
        env,
        torch.arange(env.scene.robot.data.root_pos_w.shape[0]),
        _DISTURBANCE_SPEC,
        window_episodes=200,
        window_steps=4000,
        cooldown_steps=1500,
    )

    assert float(out["disturbance_scale"]) == pytest.approx(0.22)
    assert float(out["mean_moving_distance_m"]) == pytest.approx(0.8)


def test_disturbance_holds_inside_hysteresis_band():
    module = _module()
    env = _disturbance_env(module)
    env.termination_manager.terminated[:4] = True
    env.common_step_counter = 1600

    out = module.disturbance_levels_fall_gated(
        env,
        torch.arange(env.scene.robot.data.root_pos_w.shape[0]),
        _DISTURBANCE_SPEC,
        window_episodes=200,
        window_steps=4000,
        cooldown_steps=1500,
    )

    assert float(out["disturbance_scale"]) == pytest.approx(0.20)
    assert float(out["rolling_fall_rate"]) == pytest.approx(0.02)


def test_disturbance_requires_progress_before_increase():
    module = _module()
    env = _disturbance_env(module)
    env.scene.robot.data.root_pos_w[:, 0] = 0.1
    env.common_step_counter = 1600

    out = module.disturbance_levels_fall_gated(
        env,
        torch.arange(env.scene.robot.data.root_pos_w.shape[0]),
        _DISTURBANCE_SPEC,
        window_episodes=200,
        window_steps=4000,
        cooldown_steps=1500,
    )

    assert float(out["disturbance_scale"]) == pytest.approx(0.20)


def test_disturbance_scale_is_clamped():
    module = _module()
    env = _Env(200)
    env.common_step_counter = 0
    module.disturbance_levels_fall_gated(
        env,
        torch.arange(200),
        _DISTURBANCE_SPEC,
        initial_scale=0.10,
        window_episodes=200,
        window_steps=4000,
        cooldown_steps=1500,
    )
    env.scene.robot.data.root_pos_w[:, 0] = 0.8
    env.termination_manager.terminated[:] = True
    env.common_step_counter = 1600
    low = module.disturbance_levels_fall_gated(
        env,
        torch.arange(200),
        _DISTURBANCE_SPEC,
        initial_scale=0.10,
        window_episodes=200,
        window_steps=4000,
        cooldown_steps=1500,
    )
    assert float(low["disturbance_scale"]) == pytest.approx(0.10)

    env = _Env(200)
    env.common_step_counter = 0
    module.disturbance_levels_fall_gated(
        env,
        torch.arange(200),
        _DISTURBANCE_SPEC,
        initial_scale=0.99,
        window_episodes=200,
        window_steps=4000,
        cooldown_steps=1500,
    )
    env.scene.robot.data.root_pos_w[:, 0] = 0.8
    env.common_step_counter = 1600
    high = module.disturbance_levels_fall_gated(
        env,
        torch.arange(200),
        _DISTURBANCE_SPEC,
        initial_scale=0.99,
        window_episodes=200,
        window_steps=4000,
        cooldown_steps=1500,
    )
    assert float(high["disturbance_scale"]) == pytest.approx(1.0)


def test_disturbance_cooldown_blocks_repeated_adjustment():
    module = _module()
    env = _disturbance_env(module)
    env.termination_manager.terminated[:] = True
    env.common_step_counter = 1600
    first = module.disturbance_levels_fall_gated(
        env,
        torch.arange(200),
        _DISTURBANCE_SPEC,
        window_episodes=200,
        window_steps=4000,
        cooldown_steps=1500,
    )
    env.termination_manager.terminated[:] = False
    env.common_step_counter = 1700
    second = module.disturbance_levels_fall_gated(
        env,
        torch.arange(200),
        _DISTURBANCE_SPEC,
        window_episodes=200,
        window_steps=4000,
        cooldown_steps=1500,
    )

    assert float(first["disturbance_scale"]) == pytest.approx(0.17)
    assert float(second["disturbance_scale"]) == pytest.approx(0.17)


def test_accumulated_translation_handles_final_yaw_and_pure_rotation():
    module = _module()
    env = _Env(3)
    env.command_manager.value[:] = torch.tensor([0.0, 0.0, 0.4])
    env.scene.robot.data.root_pos_w[:, 0] = torch.tensor([2.0, 2.0, 0.0])
    term = types.SimpleNamespace(metrics={"expected_translation_m": torch.tensor([3.0, 0.0, 3.0])})
    env.command_manager.get_term = lambda name: term
    module.stair_terrain_levels_fall_gated(env, torch.arange(3), use_accumulated_translation=True)
    torch.testing.assert_close(env.scene.terrain.last_move_up, torch.tensor([True, False, False]))
    torch.testing.assert_close(env.scene.terrain.last_move_down, torch.tensor([False, False, True]))
