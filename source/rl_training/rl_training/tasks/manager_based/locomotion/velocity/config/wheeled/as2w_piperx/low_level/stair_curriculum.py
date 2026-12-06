# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""Fall-gated stair terrain curriculum.

Distance alone is a poor promotion signal on a pyramid stair tile because the
spawn platform can be large enough for a robot to travel before touching a
step. This curriculum requires both useful progress and a low rolling fall
rate, and always demotes a fallen environment.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_FALL_WINDOW = 256


def _rolling_fall_rate(env: ManagerBasedRLEnv, fell: torch.Tensor) -> torch.Tensor:
    history = getattr(env, "_stair_fall_history", None)
    if history is None or history.device != fell.device:
        history = torch.zeros(_FALL_WINDOW, dtype=torch.bool, device=fell.device)
        env._stair_fall_history = history
        env._stair_fall_history_count = 0
        env._stair_fall_history_cursor = 0

    count = min(int(fell.numel()), _FALL_WINDOW)
    values = fell[-count:]
    cursor = int(env._stair_fall_history_cursor)
    indices = (cursor + torch.arange(count, device=fell.device)) % _FALL_WINDOW
    history[indices] = values
    env._stair_fall_history_cursor = (cursor + count) % _FALL_WINDOW
    env._stair_fall_history_count = min(int(env._stair_fall_history_count) + count, _FALL_WINDOW)

    valid = history[: int(env._stair_fall_history_count)]
    return valid.float().mean()


def stair_terrain_levels_fall_gated(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    promotion_distance: float = 1.6,
    demotion_fraction: float = 0.25,
    max_demotion_distance: float = 0.8,
    max_fall_rate: float = 0.02,
    min_required_distance: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Promote only after useful stair progress with a low rolling fall rate."""
    terrain: TerrainImporter = env.scene.terrain
    if terrain.cfg.terrain_type != "generator":
        return {"mean_level": torch.zeros((), device=env.device)}

    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    if env_ids.numel() == 0:
        return {
            "mean_level": torch.mean(terrain.terrain_levels.float()),
            "rolling_fall_rate": torch.zeros((), device=env.device),
        }
    if int(getattr(env, "common_step_counter", 0)) == 0:
        return {
            "mean_level": torch.mean(terrain.terrain_levels.float()),
            "promoted_frac": torch.zeros((), device=env.device),
            "demoted_frac": torch.zeros((), device=env.device),
            "fell_frac": torch.zeros((), device=env.device),
            "rolling_fall_rate": torch.zeros((), device=env.device),
            "mean_distance_m": torch.zeros((), device=env.device),
        }

    asset: Articulation = env.scene[asset_cfg.name]
    distance = torch.linalg.norm(
        asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
        dim=1,
    )
    command = env.command_manager.get_command("base_velocity")[env_ids]
    required = torch.norm(command[:, :2], dim=1) * env.max_episode_length_s
    fell = env.termination_manager.terminated[env_ids].bool()
    rolling_fall_rate = _rolling_fall_rate(env, fell)

    demotion_distance = torch.minimum(
        required * demotion_fraction,
        torch.full_like(required, max_demotion_distance),
    )
    progress_fail = (required > min_required_distance) & (distance < demotion_distance)

    move_up = (distance > promotion_distance) & ~fell & (rolling_fall_rate < max_fall_rate)
    move_down = (fell | progress_fail) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)

    state = {
        "mean_level": torch.mean(terrain.terrain_levels.float()),
        "promoted_frac": move_up.float().mean(),
        "demoted_frac": move_down.float().mean(),
        "fell_frac": fell.float().mean(),
        "rolling_fall_rate": rolling_fall_rate,
        "mean_distance_m": distance.mean(),
    }

    column_names = _column_names(terrain)
    if column_names is not None:
        levels = terrain.terrain_levels.float()
        for name in dict.fromkeys(column_names):
            cols = [column for column, column_name in enumerate(column_names) if column_name == name]
            mask = torch.isin(terrain.terrain_types, torch.tensor(cols, device=levels.device))
            if mask.any():
                state[f"level_{name}"] = levels[mask].mean()
    return state


_COLUMN_NAMES_CACHE: dict[int, list[str] | None] = {}


def _column_names(terrain: TerrainImporter) -> list[str] | None:
    key = id(terrain)
    if key in _COLUMN_NAMES_CACHE:
        return _COLUMN_NAMES_CACHE[key]
    try:
        generator = terrain.cfg.terrain_generator
        if generator is None or not generator.curriculum:
            return None
        names = list(generator.sub_terrains.keys())
        proportions = torch.tensor(
            [float(generator.sub_terrains[name].proportion) for name in names],
            dtype=torch.float64,
        )
        cumulative = torch.cumsum(proportions / proportions.sum(), dim=0)
        columns = []
        for column in range(generator.num_cols):
            normalized = (column + 0.001) / generator.num_cols
            index = int(torch.nonzero(normalized < cumulative, as_tuple=False)[0])
            columns.append(names[index])
    except Exception:
        columns = None
    _COLUMN_NAMES_CACHE[key] = columns
    return columns
