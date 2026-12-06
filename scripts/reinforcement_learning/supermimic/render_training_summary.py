"""Render a compact training-curve MP4 from a SuperMimic train_log.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def _float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "nan"))
    except ValueError:
        return float("nan")


def _panel(
    frame: np.ndarray,
    rows: list[dict[str, str]],
    upto: int,
    key: str,
    title: str,
    origin: tuple[int, int],
    size: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    x0, y0 = origin
    width, height = size
    cv2.rectangle(frame, (x0, y0), (x0 + width, y0 + height), (55, 55, 55), 1)
    values = np.array([_float(row, key) for row in rows], dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    finite = [_float(row, key) for row in rows[: upto + 1]]
    finite = [value for value in finite if np.isfinite(value)]
    if not finite:
        return
    lo = float(min(values.min(), min(finite)))
    hi = float(max(values.max(), max(finite)))
    if hi - lo < 1e-9:
        hi = lo + 1.0
    xs = np.linspace(x0 + 12, x0 + width - 12, upto + 1)
    ys = []
    valid_x = []
    for x, row in zip(xs, rows[: upto + 1]):
        value = _float(row, key)
        if np.isfinite(value):
            valid_x.append(int(x))
            ys.append(int(y0 + height - 18 - (value - lo) / (hi - lo) * (height - 42)))
    if len(valid_x) > 1:
        points = np.stack([valid_x, ys], axis=1).astype(np.int32)
        cv2.polylines(frame, [points], False, color, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        title,
        (x0 + 12, y0 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"{finite[-1]:.5g}",
        (x0 + width - 145, y0 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=12.0)
    args = parser.parse_args()
    with open(args.train_log, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("train log is empty")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (1280, 720),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open {args.output}")
    frame_count = max(int(args.fps * args.seconds), 2)
    panels = (
        ("Imagined reward", "imag_reward", (90, 190, 255)),
        ("Real reward", "sim_reward", (120, 220, 140)),
        ("World-model loss", "wm_loss", (255, 160, 120)),
        ("Action magnitude", "actor_action_abs", (220, 150, 255)),
    )
    for frame_index in range(frame_count):
        frame = np.full((720, 1280, 3), 18, dtype=np.uint8)
        upto = min(len(rows) - 1, int((frame_index + 1) / frame_count * len(rows)))
        row = rows[upto]
        cv2.putText(
            frame,
            "AS2W-PiperX SuperMimic scratch S1",
            (28, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"iter {row.get('iteration', '?')}   actor updates {row.get('actor_updates', '?')}",
            (30, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (190, 220, 245),
            1,
            cv2.LINE_AA,
        )
        for index, (title, key, color) in enumerate(panels):
            col = index % 2
            row_index = index // 2
            _panel(
                frame,
                rows,
                upto,
                key,
                title,
                (30 + col * 625, 105 + row_index * 292),
                (595, 260),
                color,
            )
        writer.write(frame)
    writer.release()
    print(args.output.resolve())


if __name__ == "__main__":
    main()
