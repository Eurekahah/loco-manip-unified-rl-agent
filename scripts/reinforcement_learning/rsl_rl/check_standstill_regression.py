#!/usr/bin/env python3
"""Gate a zero-command probe against the locked-in standstill baseline.

This is intentionally a pure JSON post-processor: run the unified teleop probe
for the reference and candidate checkpoints first, then point this script at
the two ``*_zero64.json`` files. A non-zero exit code means the candidate has
degraded past the acceptance limits and must not replace the reference policy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


DEFAULT_LIMITS = {
    "max_speed_mps": 0.005,
    "max_yaw_rate_radps": 0.01,
    "max_common_radps": 0.05,
    "max_displacement_m": 0.02,
    "max_resets": 0,
    "max_fall_terminations": 0,
}


def evaluate(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    limits: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Return one check record per acceptance metric.

    ``wheel_common_mean`` is compared by absolute value because the lock-in
    condition is ``|mean(omega)|`` regardless of rolling direction.
    """
    limits = dict(DEFAULT_LIMITS if limits is None else limits)
    specs = (
        ("mean_speed_mps", "max_speed_mps", False),
        ("mean_abs_yaw_rate_radps", "max_yaw_rate_radps", False),
        ("wheel_common_mean", "max_common_radps", True),
        ("net_displacement_m_mean", "max_displacement_m", False),
        ("resets_total", "max_resets", False),
        ("fall_terminations_total", "max_fall_terminations", False),
    )

    checks: list[dict[str, Any]] = []
    for metric, limit_key, use_abs in specs:
        if metric not in candidate:
            raise KeyError(f"candidate JSON missing metric {metric!r}")
        raw = float(candidate[metric])
        value = abs(raw) if use_abs else raw
        limit = float(limits[limit_key])
        checks.append(
            {
                "metric": metric,
                "value": value,
                "raw": raw,
                "limit": limit,
                "reference": float(reference.get(metric, float("nan"))),
                "passed": value <= limit,
            }
        )
    return checks


def format_report(checks: list[dict[str, Any]]) -> str:
    lines = ["metric                         ref        candidate     limit   result"]
    for check in checks:
        result = "PASS" if check["passed"] else "FAIL"
        lines.append(
            f"{check['metric']:<28} "
            f"{check['reference']:>10.5f} "
            f"{check['raw']:>14.5f} "
            f"{check['limit']:>8.5f}   {result}"
        )
    return "\n".join(lines)


def _load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Reference zero-probe JSON")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate zero-probe JSON")
    parser.add_argument("--max-speed", type=float, default=DEFAULT_LIMITS["max_speed_mps"])
    parser.add_argument("--max-yaw", type=float, default=DEFAULT_LIMITS["max_yaw_rate_radps"])
    parser.add_argument("--max-common", type=float, default=DEFAULT_LIMITS["max_common_radps"])
    parser.add_argument("--max-disp", type=float, default=DEFAULT_LIMITS["max_displacement_m"])
    parser.add_argument("--max-resets", type=int, default=DEFAULT_LIMITS["max_resets"])
    parser.add_argument(
        "--max-fall-terminations",
        type=int,
        default=DEFAULT_LIMITS["max_fall_terminations"],
    )
    args = parser.parse_args(argv)

    limits = {
        "max_speed_mps": args.max_speed,
        "max_yaw_rate_radps": args.max_yaw,
        "max_common_radps": args.max_common,
        "max_displacement_m": args.max_disp,
        "max_resets": args.max_resets,
        "max_fall_terminations": args.max_fall_terminations,
    }

    try:
        reference = _load(args.reference)
        candidate = _load(args.candidate)
        checks = evaluate(reference, candidate, limits)
    except (OSError, ValueError, KeyError) as exc:
        print(f"[standstill-regression] ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"[standstill-regression] reference={args.reference}")
    print(f"[standstill-regression] candidate={args.candidate}")
    print(format_report(checks))
    failed = [check["metric"] for check in checks if not check["passed"]]
    if failed:
        print(f"[standstill-regression] FAIL: {', '.join(failed)}")
        return 1
    print("[standstill-regression] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
