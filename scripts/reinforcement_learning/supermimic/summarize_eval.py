"""Summarize one or more SuperMimic fixed-command evaluation logs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def parse_eval(path: Path) -> dict:
    lines = path.read_text(errors="replace").splitlines()
    header_index = next(
        (index for index, line in enumerate(lines) if line.startswith("vx_cmd,")),
        None,
    )
    if header_index is None:
        raise ValueError(f"No fixed-command table in {path}")
    header = lines[header_index].split(",")
    data_lines = []
    for line in lines[header_index + 1 :]:
        if line.startswith(("2026-", "[", "Traceback", "Error ")):
            break
        if line and not line.startswith("vx_cmd,"):
            data_lines.append(line)
    rows = list(csv.DictReader([lines[header_index], *data_lines]))
    if not rows:
        raise ValueError(f"No command rows in {path}")

    def mean(name: str) -> float | None:
        if name not in rows[0]:
            return None
        return statistics.mean(float(row[name]) for row in rows)

    return {
        "path": str(path.resolve()),
        "commands": len(rows),
        "vx_abs_error_mean": mean("vx_abs_error"),
        "vy_abs_error_mean": mean("vy_abs_error"),
        "wz_abs_error_mean": mean("wz_abs_error"),
        "reward_mean": mean("reward"),
        "fall_rate_sum": sum(float(row.get("fall_rate", 0.0)) for row in rows),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--json_output", required=True, type=Path)
    args = parser.parse_args()
    summaries = [parse_eval(path) for path in args.logs]
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.json_output, "w") as f:
        json.dump({"evaluations": summaries}, f, indent=2)
    for summary in summaries:
        print(
            Path(summary["path"]).name,
            {
                key: summary[key]
                for key in (
                    "vx_abs_error_mean",
                    "vy_abs_error_mean",
                    "wz_abs_error_mean",
                    "reward_mean",
                    "fall_rate_sum",
                )
            },
        )


if __name__ == "__main__":
    main()
