#!/usr/bin/env python3
"""Plot velocity-only training reward in the style of the SuperMimic paper."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


REPO_ROOT = Path(__file__).resolve().parents[3]
A_TRAIN_LOG = (
    REPO_ROOT
    / "logs/supermimic_velocity_only/official_velocity_only_s42/train_log.csv"
)
B_TRAIN_LOG = (
    REPO_ROOT
    / "logs/rsl_rl/ppo_as2w_piperx_velocity_only/train_velocity_only_s42.console.log"
)
OUTPUT_DIR = REPO_ROOT / "docs/imgs"


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average with shorter windows at the boundaries."""
    if window <= 1:
        return values.copy()
    half = window // 2
    out = np.empty_like(values)
    for index in range(values.size):
        lo = max(0, index - half)
        hi = min(values.size, index + half + 1)
        out[index] = values[lo:hi].mean()
    return out


def load_supermimic() -> dict[str, np.ndarray]:
    with A_TRAIN_LOG.open(newline="") as file:
        rows = list(csv.DictReader(file))

    iterations = np.array([int(row["iteration"]) for row in rows], dtype=np.float64)
    wall_s = np.array([float(row["wall_s"]) for row in rows])
    env_steps = np.array([float(row["sim_steps"]) for row in rows])
    reward = np.array([float(row["sim_reward"]) for row in rows])
    return {
        "iteration": iterations,
        "wall_s": wall_s,
        "env_steps": env_steps,
        "reward_per_step": reward,
    }


def load_ppo() -> dict[str, np.ndarray]:
    """Parse per-iteration reward and episode length from the RSL-RL console log."""
    iterations: list[int] = []
    rewards_per_step: list[float] = []
    wall_s: list[float] = []
    env_steps: list[float] = []
    current: dict[str, str] = {}

    patterns = {
        "iteration": r"Learning iteration (\d+)/5000",
        "reward": r"Mean reward: ([0-9.eE+-]+)",
        "episode_length": r"Mean episode length: ([0-9.eE+-]+)",
        "env_steps": r"Total timesteps: (\d+)",
        "elapsed": r"Time elapsed: ([0-9:]+)",
    }

    with B_TRAIN_LOG.open(errors="replace") as file:
        for line in file:
            for key, pattern in patterns.items():
                match = re.search(pattern, line)
                if match:
                    current[key] = match.group(1)

            if "elapsed" not in current:
                continue

            required = ("iteration", "reward", "episode_length", "env_steps")
            if not all(key in current for key in required):
                current = {}
                continue

            hours, minutes, seconds = map(int, current["elapsed"].split(":"))
            iterations.append(int(current["iteration"]))
            rewards_per_step.append(
                float(current["reward"]) / max(float(current["episode_length"]), 1.0)
            )
            wall_s.append(hours * 3600.0 + minutes * 60.0 + seconds)
            env_steps.append(float(current["env_steps"]))
            current = {}

    if len(iterations) != 5000:
        raise RuntimeError(f"Expected 5000 PPO iterations, parsed {len(iterations)}")

    return {
        "iteration": np.asarray(iterations, dtype=np.float64),
        "wall_s": np.asarray(wall_s),
        "env_steps": np.asarray(env_steps),
        "reward_per_step": np.asarray(rewards_per_step),
    }


def subset(data: dict[str, np.ndarray], max_iteration: int) -> dict[str, np.ndarray]:
    mask = data["iteration"] <= max_iteration
    return {key: value[mask] for key, value in data.items()}


def style_axis(axis) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(direction="out", length=3, width=0.8, pad=2)
    axis.set_ylabel("Training reward / environment step", labelpad=5)


def draw_curve(
    axis,
    series: dict[str, np.ndarray],
    x_key: str,
    *,
    label: str,
    color: str,
    linewidth: float,
    linestyle: str,
    window: int,
    marker: str,
) -> None:
    x = series[x_key]
    if x_key == "wall_s":
        x = x / 3600.0
    y = series["reward_per_step"]
    smooth = moving_average(y, window)

    axis.plot(
        x,
        y,
        color=color,
        linewidth=0.7,
        alpha=0.18,
        zorder=1,
    )
    axis.plot(
        x,
        smooth,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        label=f"{label}  ({y[-1]:.4f}/step)",
        zorder=3,
    )
    axis.scatter(
        x[-1],
        y[-1],
        s=22,
        marker=marker,
        color=color,
        edgecolor="white",
        linewidth=0.7,
        zorder=4,
    )


def make_figure(
    supermimic: dict[str, np.ndarray],
    ppo: dict[str, np.ndarray],
    *,
    x_key: str,
    title: str,
    xlabel: str,
    stem: str,
    log_x: bool,
) -> None:
    a2k = subset(supermimic, 2000)
    a5k = supermimic
    b5k = ppo

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 7.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
        }
    )
    figure, axis = plt.subplots(figsize=(5.65, 3.45))

    draw_curve(
        axis,
        a2k,
        x_key,
        label="SuperMimic, 2k budget",
        color="#6baed6",
        linewidth=2.0,
        linestyle="--",
        window=5,
        marker="o",
    )
    draw_curve(
        axis,
        a5k,
        x_key,
        label="SuperMimic, 5k budget",
        color="#08519c",
        linewidth=1.5,
        linestyle="-",
        window=7,
        marker="s",
    )
    draw_curve(
        axis,
        b5k,
        x_key,
        label="PPO, 5000 iterations",
        color="#e6550d",
        linewidth=1.6,
        linestyle="-",
        window=51,
        marker="D",
    )

    target = float(a2k["reward_per_step"][-1])
    axis.axhline(
        target,
        color="0.45",
        linewidth=0.9,
        linestyle="--",
        label="SuperMimic 2k final training reward",
        zorder=0,
    )

    style_axis(axis)
    axis.set_xlabel(xlabel, labelpad=5)
    axis.set_title(title, loc="left", fontweight="bold", pad=7)
    if log_x:
        axis.set_xscale("log")
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:g}M" if value >= 1 else f"{value:.1f}M")
        )
        axis.set_xticks(
            [0.1, 1, 10, 100, 500],
            labels=["0.1", "1", "10", "100", "500"],
        )
        axis.set_xlabel(xlabel.replace("(M)", "(millions, log scale)"), labelpad=5)

    axis.legend(loc="lower right", frameon=False, handlelength=2.4)
    axis.set_ylim(-0.018, 0.061)
    figure.tight_layout(pad=0.7)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / f"{stem}.png"
    svg_path = OUTPUT_DIR / f"{stem}.svg"
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(svg_path, bbox_inches="tight")
    plt.close(figure)
    print(png_path)
    print(svg_path)


def main() -> None:
    supermimic = load_supermimic()
    ppo = load_ppo()
    make_figure(
        supermimic,
        ppo,
        x_key="wall_s",
        title="(a) Training reward vs wall-clock time",
        xlabel="Wall-clock time (h)",
        stem="velocity_only_training_reward_vs_wall_time_2026-12-10",
        log_x=False,
    )
    ppo_for_steps = {
        key: value.copy() for key, value in ppo.items()
    }
    ppo_for_steps["env_steps"] /= 1_000_000.0
    supermimic_for_steps = {
        key: value.copy() for key, value in supermimic.items()
    }
    supermimic_for_steps["env_steps"] /= 1_000_000.0
    make_figure(
        supermimic_for_steps,
        ppo_for_steps,
        x_key="env_steps",
        title="(b) Training reward vs environment steps",
        xlabel="Environment steps (M)",
        stem="velocity_only_training_reward_vs_env_steps_2026-12-10",
        log_x=True,
    )


if __name__ == "__main__":
    main()
