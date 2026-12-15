"""Analyze per-wheel support, pitch, and action/leg-power spectra."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


WHEELS = ("FL", "FR", "RL", "RR")


def _column(rows: list[dict[str, str]], name: str) -> np.ndarray:
    return np.asarray([float(row[name]) for row in rows], dtype=np.float64)


def _spectrum(values: np.ndarray, dt: float) -> dict[str, float]:
    values = values - values.mean()
    window = np.hanning(values.size)
    spectrum = np.abs(np.fft.rfft(values * window)) ** 2
    frequencies = np.fft.rfftfreq(values.size, d=dt)
    spectrum[0] = 0.0
    total = spectrum.sum()
    if total <= 0.0:
        return {
            "dominant_frequency_hz": 0.0,
            "fraction_above_5hz": 0.0,
            "fraction_above_10hz": 0.0,
        }
    return {
        "dominant_frequency_hz": float(frequencies[np.argmax(spectrum)]),
        "fraction_above_5hz": float(spectrum[frequencies >= 5.0].sum() / total),
        "fraction_above_10hz": float(
            spectrum[frequencies >= 10.0].sum() / total
        ),
    }


def summarize(label: str, path: Path) -> dict:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty diagnostics file: {path}")
    dt = 0.02
    wheel = {}
    for index, name in enumerate(WHEELS):
        force = _column(rows, f"wheel_force_{index}")
        z = _column(rows, f"wheel_z_{index}")
        relative_z = _column(rows, f"wheel_height_rel_base_{index}")
        contact = force > 1.0
        wheel[name] = {
            "contact_duty": float(contact.mean()),
            "contact_transition_rate_per_step": float(
                np.mean(contact[1:] != contact[:-1])
            ),
            "force_mean": float(force.mean()),
            "force_std": float(force.std()),
            "z_mean": float(z.mean()),
            "z_std": float(z.std()),
            "relative_height_mean": float(relative_z.mean()),
            "relative_height_std": float(relative_z.std()),
        }

    action_spectra = {}
    for index in range(16):
        action_spectra[index] = _spectrum(
            _column(rows, f"action_{index}"), dt
        )
    leg_power = np.stack(
        [_column(rows, f"leg_power_{index}") for index in range(12)],
        axis=-1,
    )
    action = np.stack(
        [_column(rows, f"action_{index}") for index in range(16)],
        axis=-1,
    )
    pitch = _column(rows, "body_pitch")
    leg_power_abs = np.abs(leg_power).sum(axis=-1)
    action_l1 = np.abs(np.diff(action, axis=0, prepend=action[:1])).mean(axis=-1)
    rear_power = np.abs(leg_power[:, 6:12]).sum(axis=-1)
    return {
        "label": label,
        "path": str(path.resolve()),
        "steps": len(rows),
        "reward": float(_column(rows, "reward").mean()),
        "contact_count": float(
            _column(rows, "wheel_contact_count").mean()
        ),
        "body_pitch_mean": float(pitch.mean()),
        "body_pitch_std": float(pitch.std()),
        "body_pitch_abs_p95": float(np.quantile(np.abs(pitch), 0.95)),
        "action_diff": float(action_l1.mean()),
        "leg_power_abs": float(leg_power_abs.mean()),
        "rear_leg_power_abs": float(rear_power.mean()),
        "leg_power_spectrum": _spectrum(leg_power_abs, dt),
        "action_diff_spectrum": _spectrum(action_l1, dt),
        "action_spectra": action_spectra,
        "rear_power_pitch_correlation": float(
            np.corrcoef(rear_power, pitch)[0, 1]
        ),
        "wheels": wheel,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", help="LABEL=PATH entries")
    parser.add_argument("--json_output", type=Path, required=True)
    args = parser.parse_args()
    summaries = []
    for item in args.inputs:
        if "=" not in item:
            raise ValueError(f"expected LABEL=PATH, got {item!r}")
        label, path = item.split("=", maxsplit=1)
        summaries.append(summarize(label, Path(path)))
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    with args.json_output.open("w") as f:
        json.dump({"summaries": summaries}, f, indent=2)

    print(
        "label,reward,contact,pitch_std,action_diff,"
        "leg_power,rear_power,power_f0,power_gt5,power_gt10"
    )
    for result in summaries:
        spectrum = result["leg_power_spectrum"]
        print(
            f"{result['label']},{result['reward']:.6g},"
            f"{result['contact_count']:.6g},"
            f"{result['body_pitch_std']:.6g},"
            f"{result['action_diff']:.6g},"
            f"{result['leg_power_abs']:.6g},"
            f"{result['rear_leg_power_abs']:.6g},"
            f"{spectrum['dominant_frequency_hz']:.6g},"
            f"{spectrum['fraction_above_5hz']:.6g},"
            f"{spectrum['fraction_above_10hz']:.6g}"
        )


if __name__ == "__main__":
    main()
