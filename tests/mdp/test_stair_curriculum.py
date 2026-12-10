"""Pure logic tests for the fall-gated stair curriculum."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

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


class _Env:
    def __init__(self, n: int):
        self.device = torch.device("cpu")
        self.scene = _Scene(n)
        self.command_manager = _Commands(n)
        self.termination_manager = _Terminations(n)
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
