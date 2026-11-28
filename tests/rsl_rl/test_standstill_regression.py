"""Tests for the zero-command standstill regression gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "check_standstill_regression.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_standstill_regression", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _probe(**overrides):
    payload = {
        "mean_speed_mps": 0.0005,
        "mean_abs_yaw_rate_radps": 0.003,
        "wheel_common_mean": 0.015,
        "net_displacement_m_mean": 0.0006,
        "resets_total": 0,
        "fall_terminations_total": 0,
    }
    payload.update(overrides)
    return payload


def test_reference_matches_itself():
    module = _load_module()
    checks = module.evaluate(_probe(), _probe())
    assert all(check["passed"] for check in checks)


def test_rolling_candidate_fails_speed_and_common_checks():
    module = _load_module()
    checks = module.evaluate(
        _probe(),
        _probe(
            mean_speed_mps=0.048,
            wheel_common_mean=-0.22,
            net_displacement_m_mean=0.21,
        ),
    )
    failed = {check["metric"] for check in checks if not check["passed"]}
    assert {"mean_speed_mps", "wheel_common_mean", "net_displacement_m_mean"} <= failed
    assert not any(check["metric"] == "resets_total" and not check["passed"] for check in checks)


def test_common_mode_is_compared_by_absolute_value():
    module = _load_module()
    checks = module.evaluate(_probe(), _probe(wheel_common_mean=-0.06))
    common = next(check for check in checks if check["metric"] == "wheel_common_mean")
    assert common["value"] == 0.06
    assert not common["passed"]


def test_any_reset_fails_by_default():
    module = _load_module()
    checks = module.evaluate(_probe(), _probe(resets_total=1))
    resets = next(check for check in checks if check["metric"] == "resets_total")
    assert not resets["passed"]


def test_cli_returns_nonzero_for_regression(tmp_path):
    module = _load_module()
    reference = tmp_path / "reference.json"
    candidate = tmp_path / "candidate.json"
    reference.write_text(json.dumps(_probe()), encoding="utf-8")
    candidate.write_text(json.dumps(_probe(mean_speed_mps=0.02)), encoding="utf-8")
    assert module.main(["--reference", str(reference), "--candidate", str(candidate)]) == 1


def test_cli_returns_zero_for_reference(tmp_path):
    module = _load_module()
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(_probe()), encoding="utf-8")
    assert module.main(["--reference", str(path), "--candidate", str(path)]) == 0
