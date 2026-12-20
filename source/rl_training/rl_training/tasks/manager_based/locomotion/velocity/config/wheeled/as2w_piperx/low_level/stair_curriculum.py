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
_DISTURBANCE_STATE_KEY = "_fall_gated_disturbance_state"


def _rolling_fall_rate(
    env: ManagerBasedRLEnv,
    fell: torch.Tensor,
    category_ids: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Update the global fall history and, optionally, per-terrain histories."""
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
    rolling_fall_rate = valid.float().mean()
    if category_ids is None:
        return rolling_fall_rate

    state = getattr(env, "_stair_fall_history_by_category", None)
    if state is None:
        state = {}
        env._stair_fall_history_by_category = state

    category_rates: dict[int, torch.Tensor] = {}
    for category in torch.unique(category_ids).tolist():
        category = int(category)
        category_state = state.get(category)
        if category_state is None or category_state["history"].device != fell.device:
            category_state = {
                "history": torch.zeros(_FALL_WINDOW, dtype=torch.bool, device=fell.device),
                "count": 0,
                "cursor": 0,
            }
            state[category] = category_state

        category_fell = fell[category_ids == category]
        category_count = min(int(category_fell.numel()), _FALL_WINDOW)
        if category_count == 0:
            continue
        category_cursor = int(category_state["cursor"])
        category_indices = (
            category_cursor + torch.arange(category_count, device=fell.device)
        ) % _FALL_WINDOW
        category_state["history"][category_indices] = category_fell[-category_count:]
        category_state["cursor"] = (category_cursor + category_count) % _FALL_WINDOW
        category_state["count"] = min(
            int(category_state["count"]) + category_count,
            _FALL_WINDOW,
        )
        category_valid = category_state["history"][: int(category_state["count"])]
        category_rates[category] = category_valid.float().mean()

    return rolling_fall_rate, category_rates


def stair_terrain_levels_fall_gated(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    promotion_distance: float = 1.6,
    demotion_fraction: float = 0.25,
    max_demotion_distance: float = 0.8,
    max_fall_rate: float = 0.02,
    min_required_distance: float = 0.2,
    use_accumulated_translation: bool = False,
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
    if use_accumulated_translation:
        velocity_term = env.command_manager.get_term("base_velocity")
        required = velocity_term.metrics["expected_translation_m"][env_ids]
    fell = env.termination_manager.terminated[env_ids].bool()
    category_ids, category_names = _terrain_category_ids(terrain)
    category_fall_rates: dict[int, torch.Tensor] = {}
    if category_ids is not None:
        rolling_fall_rate, category_fall_rates = _rolling_fall_rate(
            env,
            fell,
            category_ids[env_ids],
        )
        env_category_ids = category_ids[env_ids]
        fall_gate = torch.stack(
            [
                category_fall_rates.get(
                    int(category),
                    torch.zeros((), device=fell.device),
                )
                for category in env_category_ids
            ]
        ) < max_fall_rate
    else:
        rolling_fall_rate = _rolling_fall_rate(env, fell)
        fall_gate = rolling_fall_rate < max_fall_rate

    demotion_distance = torch.minimum(
        required * demotion_fraction,
        torch.full_like(required, max_demotion_distance),
    )
    progress_fail = (required > min_required_distance) & (distance < demotion_distance)
    command_active = required > min_required_distance

    move_up = (distance > promotion_distance) & ~fell & fall_gate & command_active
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
    for category, rate in category_fall_rates.items():
        if category < len(category_names):
            state[f"rolling_fall_rate_{category_names[category]}"] = rate

    column_names = _column_names(terrain)
    if column_names is not None:
        levels = terrain.terrain_levels.float()
        for name in dict.fromkeys(column_names):
            cols = [column for column, column_name in enumerate(column_names) if column_name == name]
            mask = torch.isin(terrain.terrain_types, torch.tensor(cols, device=levels.device))
            if mask.any():
                state[f"level_{name}"] = levels[mask].mean()
    return state


def _active_event_term_names(env: ManagerBasedRLEnv) -> set[str]:
    """Return event names across all event modes."""
    terms = getattr(env.event_manager, "active_terms", {})
    if isinstance(terms, dict):
        names: set[str] = set()
        for mode_terms in terms.values():
            names.update(mode_terms)
        return names
    return set(terms)


def _scale_nested(value, scale: float):
    """Recursively scale numeric values, ranges and dictionaries."""
    if isinstance(value, dict):
        return {key: _scale_nested(item, scale) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_scale_nested(item, scale) for item in value)
    return value * scale


def _apply_disturbance_scale(
    env: ManagerBasedRLEnv,
    spec: Sequence[dict],
    scale: float,
) -> None:
    """Apply an absolute disturbance scale to every active event parameter."""
    active_terms = _active_event_term_names(env)
    for item in spec:
        term_name = item["term"]
        if term_name not in active_terms:
            continue
        term_cfg = env.event_manager.get_term_cfg(term_name)
        if term_cfg is None:
            continue
        new_value = _scale_nested(item["base"], scale)
        if term_cfg.params.get(item["param"]) != new_value:
            term_cfg.params[item["param"]] = new_value
            env.event_manager.set_term_cfg(term_name, term_cfg)


def _append_rolling_samples(
    state: dict,
    fell: torch.Tensor,
    distance: torch.Tensor,
    command_speed: torch.Tensor,
    step: int,
) -> None:
    """Append reset samples to the bounded episode/step rolling window."""
    window = int(state["window_episodes"])
    count = min(int(fell.numel()), window)
    if count == 0:
        return

    cursor = int(state["cursor"])
    indices = (cursor + torch.arange(count, device=fell.device)) % window
    state["fall_history"][indices] = fell[-count:]
    state["distance_history"][indices] = distance[-count:]
    state["command_speed_history"][indices] = command_speed[-count:]
    state["step_history"][indices] = step
    state["cursor"] = (cursor + count) % window
    state["count"] = min(int(state["count"]) + count, window)


def disturbance_levels_fall_gated(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    spec: Sequence[dict],
    initial_scale: float = 0.20,
    min_scale: float = 0.10,
    max_scale: float = 1.00,
    window_episodes: int = 200,
    window_steps: int = 4000,
    target_fall_rate_low: float = 0.01,
    target_fall_rate_high: float = 0.03,
    increase_step: float = 0.02,
    decrease_factor: float = 0.85,
    cooldown_steps: int = 1500,
    min_mean_distance: float = 0.5,
    min_command_speed: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Adapt push disturbance from the rolling episode termination rate.

    The scale decreases quickly above ``target_fall_rate_high``, increases
    slowly below ``target_fall_rate_low`` only when recent moving episodes cover
    enough distance, and stays fixed inside the target band. A cooldown prevents
    oscillation. The state is intentionally in-memory only, so each formal
    training stage must start a fresh run and only warm-start model weights.
    """
    if window_episodes <= 0 or window_steps <= 0:
        raise ValueError("window_episodes and window_steps must be positive.")
    if not 0.0 <= target_fall_rate_low < target_fall_rate_high <= 1.0:
        raise ValueError("target fall rates must satisfy 0 <= low < high <= 1.")
    if not 0.0 <= min_scale <= initial_scale <= max_scale:
        raise ValueError("disturbance scales must satisfy 0 <= min <= initial <= max.")
    if cooldown_steps < 0 or increase_step < 0.0 or not 0.0 < decrease_factor <= 1.0:
        raise ValueError("invalid disturbance adjustment parameters.")

    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    state = getattr(env, _DISTURBANCE_STATE_KEY, None)
    if state is None or int(state["window_episodes"]) != int(window_episodes):
        state = {
            "scale": float(initial_scale),
            "last_adjust_step": 0,
            "window_episodes": int(window_episodes),
            "fall_history": torch.zeros(
                int(window_episodes), dtype=torch.bool, device=env.device
            ),
            "distance_history": torch.zeros(
                int(window_episodes), dtype=torch.float32, device=env.device
            ),
            "command_speed_history": torch.zeros(
                int(window_episodes), dtype=torch.float32, device=env.device
            ),
            "step_history": torch.zeros(
                int(window_episodes), dtype=torch.long, device=env.device
            ),
            "count": 0,
            "cursor": 0,
        }
        setattr(env, _DISTURBANCE_STATE_KEY, state)
        _apply_disturbance_scale(env, spec, state["scale"])
        print(
            f"[curriculum] disturbance fall-gated initialized at {state['scale']:.2f}x "
            f"(step={env.common_step_counter})"
        )

    step = int(getattr(env, "common_step_counter", 0))
    if env_ids.numel() > 0 and step > 0:
        asset = env.scene["robot"]
        distance = torch.linalg.norm(
            asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
            dim=1,
        )
        command = env.command_manager.get_command("base_velocity")[env_ids]
        command_speed = torch.linalg.norm(command[:, :2], dim=1)
        fell = env.termination_manager.terminated[env_ids].bool()
        _append_rolling_samples(state, fell, distance, command_speed, step)

    count = int(state["count"])
    if count == 0:
        return {
            "disturbance_scale": torch.tensor(state["scale"], device=env.device),
            "rolling_fall_rate": torch.zeros((), device=env.device),
            "mean_distance_m": torch.zeros((), device=env.device),
        }

    fall_history = state["fall_history"][:count]
    distance_history = state["distance_history"][:count]
    speed_history = state["command_speed_history"][:count]
    step_history = state["step_history"][:count]
    recent = step_history >= step - int(window_steps)
    recent_fall = fall_history[recent]
    recent_distance = distance_history[recent]
    recent_speed = speed_history[recent]

    if recent_fall.numel() == 0:
        rolling_fall_rate = torch.zeros((), device=env.device)
        mean_distance = torch.zeros((), device=env.device)
        moving = torch.zeros_like(recent_speed, dtype=torch.bool)
    else:
        rolling_fall_rate = recent_fall.float().mean()
        mean_distance = recent_distance.mean()
        moving = recent_speed > min_command_speed
    mean_moving_distance = (
        recent_distance[moving].mean()
        if moving.any()
        else torch.zeros((), device=env.device)
    )

    reason = "warming_up"
    adjusted = False
    enough_samples = int(recent_fall.numel()) >= int(window_episodes)
    cooldown_ready = step - int(state["last_adjust_step"]) >= int(cooldown_steps)
    if step > 0 and enough_samples and cooldown_ready:
        old_scale = float(state["scale"])
        if float(rolling_fall_rate) > target_fall_rate_high:
            state["scale"] = max(min_scale, old_scale * decrease_factor)
            reason = "fall_rate_above_high"
        elif float(rolling_fall_rate) < target_fall_rate_low:
            if bool(moving.any()) and float(mean_moving_distance) >= min_mean_distance:
                state["scale"] = min(max_scale, old_scale + increase_step)
                reason = "fall_rate_below_low_with_progress"
            else:
                reason = "fall_rate_below_low_but_progress_low"
        else:
            reason = "fall_rate_in_target_band"
        state["last_adjust_step"] = step
        adjusted = abs(float(state["scale"]) - old_scale) > 1e-9
        if adjusted:
            _apply_disturbance_scale(env, spec, state["scale"])
        print(
            f"[curriculum] disturbance fall-gated scale={state['scale']:.2f}x "
            f"fall_rate={float(rolling_fall_rate):.4f} "
            f"mean_distance={float(mean_distance):.3f}m "
            f"mean_moving_distance={float(mean_moving_distance):.3f}m "
            f"reason={reason} step={step}"
        )

    return {
        "disturbance_scale": torch.tensor(state["scale"], device=env.device),
        "rolling_fall_rate": rolling_fall_rate,
        "mean_distance_m": mean_distance,
        "mean_moving_distance_m": mean_moving_distance,
        "disturbance_adjusted": torch.tensor(float(adjusted), device=env.device),
    }


_COLUMN_NAMES_CACHE: dict[int, list[str] | None] = {}
_CATEGORY_IDS_CACHE: dict[tuple[int, tuple[str, ...]], tuple[torch.Tensor, list[str]]] = {}


def _terrain_category_ids(terrain: TerrainImporter) -> tuple[torch.Tensor | None, list[str]]:
    """Map each terrain column to a stable sub-terrain category index."""
    column_names = _column_names(terrain)
    if column_names is None:
        return None, []

    category_names = list(dict.fromkeys(column_names))
    key = (id(terrain), tuple(column_names))
    cached = _CATEGORY_IDS_CACHE.get(key)
    if cached is None:
        category_index = {name: index for index, name in enumerate(category_names)}
        column_category_ids = torch.tensor(
            [category_index[name] for name in column_names],
            dtype=torch.long,
        )
        cached = (column_category_ids, category_names)
        _CATEGORY_IDS_CACHE[key] = cached

    column_category_ids, category_names = cached
    terrain_types = terrain.terrain_types
    return column_category_ids.to(terrain_types.device)[terrain_types], category_names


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
