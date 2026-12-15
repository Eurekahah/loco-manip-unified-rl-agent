"""Summarize mechanical work and torque cost from eval_command timeseries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def summarize(label: str, path: Path, dt: float) -> dict:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty timeseries: {path}")

    required = {
        *[f"leg_torque_{index}" for index in range(12)],
        *[f"leg_velocity_{index}" for index in range(12)],
        *[f"wheel_torque_{index}" for index in range(4)],
        *[f"wheel_velocity_{index}" for index in range(4)],
    }
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    def values(name: str) -> list[float]:
        return [float(row[name]) for row in rows]

    distance = sum(abs(vx) for vx in values("vx")) * dt

    def joint_metrics(prefix: str, count: int) -> dict:
        result = {}
        for index in range(count):
            torque = values(f"{prefix}_torque_{index}")
            velocity = values(f"{prefix}_velocity_{index}")
            power = [tau * vel for tau, vel in zip(torque, velocity)]
            result[index] = {
                "mean_torque_squared": sum(tau**2 for tau in torque) / len(rows),
                "mean_abs_power": sum(abs(value) for value in power) / len(rows),
                "abs_work": sum(abs(value) for value in power) * dt,
                "positive_work": sum(max(value, 0.0) for value in power) * dt,
                "negative_work": sum(min(value, 0.0) for value in power) * dt,
            }
        return result

    leg = joint_metrics("leg", 12)
    wheel = joint_metrics("wheel", 4)
    leg_abs_work = sum(item["abs_work"] for item in leg.values())
    wheel_abs_work = sum(item["abs_work"] for item in wheel.values())
    leg_positive = sum(item["positive_work"] for item in leg.values())
    wheel_positive = sum(item["positive_work"] for item in wheel.values())
    leg_negative = sum(item["negative_work"] for item in leg.values())
    wheel_negative = sum(item["negative_work"] for item in wheel.values())
    leg_torque_squared = sum(
        item["mean_torque_squared"] for item in leg.values()
    )
    wheel_torque_squared = sum(
        item["mean_torque_squared"] for item in wheel.values()
    )

    return {
        "label": label,
        "path": str(path.resolve()),
        "steps": len(rows),
        "distance_m": distance,
        "reward": sum(values("reward")) / len(rows),
        "vx": sum(values("vx")) / len(rows),
        "contact": sum(values("wheel_contact_count")) / len(rows),
        "action_diff": sum(values("action_diff_l1")) / len(rows),
        "leg_acc_l1": sum(values("leg_joint_acc_l1")) / len(rows),
        "wheel_acc_l1": sum(values("wheel_joint_acc_l1")) / len(rows),
        "leg_torque_squared_dt": leg_torque_squared * dt,
        "wheel_torque_squared_dt": wheel_torque_squared * dt,
        "torque_squared_dt": (leg_torque_squared + wheel_torque_squared) * dt,
        "leg_abs_work": leg_abs_work,
        "wheel_abs_work": wheel_abs_work,
        "abs_work": leg_abs_work + wheel_abs_work,
        "abs_work_per_m": (leg_abs_work + wheel_abs_work) / max(distance, 1e-8),
        "positive_work_per_m": (leg_positive + wheel_positive) / max(distance, 1e-8),
        "leg_positive_work": leg_positive,
        "wheel_positive_work": wheel_positive,
        "leg_negative_work": leg_negative,
        "wheel_negative_work": wheel_negative,
        "leg_joints": leg,
        "wheel_joints": wheel,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "inputs",
        nargs="+",
        help="LABEL=PATH entries for eval_command timeseries CSV files.",
    )
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--json_output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for item in args.inputs:
        if "=" not in item:
            raise ValueError(f"input must be LABEL=PATH, got {item!r}")
        label, path = item.split("=", maxsplit=1)
        results.append(summarize(label, Path(path), args.dt))
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    with args.json_output.open("w") as f:
        json.dump({"summaries": results}, f, indent=2)

    keys = (
        "reward",
        "vx",
        "contact",
        "action_diff",
        "torque_squared_dt",
        "abs_work_per_m",
        "positive_work_per_m",
    )
    print("label," + ",".join(keys))
    for result in results:
        print(
            result["label"]
            + ","
            + ",".join(f"{result[key]:.6g}" for key in keys)
        )


if __name__ == "__main__":
    main()
