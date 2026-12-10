#!/usr/bin/env python3
"""Plot world-model convergence for the two completed SuperMimic-style runs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = REPO_ROOT / "docs/imgs"
RUNS = (
    {
        "label": "Velocity-only official-style",
        "color": "#08519c",
        "path": (
            REPO_ROOT
            / "logs/supermimic_velocity_only/official_velocity_only_s42/train_log.csv"
        ),
    },
    {
        "label": "Scratch-3D PPO-reward-aligned",
        "color": "#e6550d",
        "path": (
            REPO_ROOT
            / "logs/supermimic/2026-12-09_scratch_s3d_ppo_reward/train_log.csv"
        ),
    },
)


def moving_average(values: np.ndarray, window: int = 5) -> np.ndarray:
    half = window // 2
    result = np.empty_like(values)
    for index in range(values.size):
        lo = max(0, index - half)
        hi = min(values.size, index + half + 1)
        result[index] = values[lo:hi].mean()
    return result


def load_run(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    return {
        "iteration": np.asarray([float(row["iteration"]) for row in rows]),
        "wm_loss": np.asarray([float(row["wm_loss"]) for row in rows]),
        "wm_err8": np.asarray([float(row["wm_err8"]) for row in rows]),
    }


def main() -> None:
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
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.35))
    panels = (
        ("wm_loss", "(a) WM training loss", "Normalized MSE loss"),
        ("wm_err8", "(b) WM 8-step rollout error", "Normalized RMSE"),
    )

    for axis, (field, title, ylabel) in zip(axes, panels):
        for run in RUNS:
            data = load_run(run["path"])
            x = data["iteration"]
            y = data[field]
            smooth = moving_average(y)
            axis.plot(x, y, color=run["color"], linewidth=0.6, alpha=0.16)
            axis.plot(
                x,
                smooth,
                color=run["color"],
                linewidth=1.65,
                label=f"{run['label']}  ({y[-1]:.3f})",
            )
            axis.scatter(
                x[-1],
                y[-1],
                color=run["color"],
                s=22,
                marker="o" if field == "wm_loss" else "D",
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )

        axis.set_yscale("log")
        axis.set_xlabel("Training iteration")
        axis.set_ylabel(ylabel)
        axis.set_title(title, loc="left", fontweight="bold", pad=7)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(direction="out", length=3, width=0.8, pad=2)
        axis.grid(axis="y", color="0.9", linewidth=0.55)
        axis.set_axisbelow(True)

    axes[0].set_xlim(0, 10_200)
    axes[1].set_xlim(0, 10_200)
    figure.legend(
        handles=axes[0].get_legend_handles_labels()[0],
        labels=axes[0].get_legend_handles_labels()[1],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=2,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.09, 1, 1), pad=0.7)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_DIR / "supermimic_wm_convergence_two_runs_2026-12-10"
    figure.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)
    print(stem.with_suffix(".png"))
    print(stem.with_suffix(".svg"))


if __name__ == "__main__":
    main()
