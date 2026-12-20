from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.teleoperation.teleop_as2w_h85d435 import (
    EXPECTED_LAYOUT,
    build_launch,
    load_model_profiles,
    validate_exported_policy,
)


def test_h85d435_profiles_have_distinct_tasks_and_policy_keys() -> None:
    profiles = load_model_profiles()

    assert set(profiles) == {"attitude", "stairs", "rough", "rough-hard"}
    assert len({profile.task_id for profile in profiles.values()}) == len(profiles)
    assert len({profile.policy_env_name for profile in profiles.values()}) == len(profiles)


def test_build_launch_selects_task_and_preserves_extra_args() -> None:
    profile = load_model_profiles()["stairs"]

    command, child_env = build_launch(
        profile,
        "keyboard",
        ["--num_envs", "1", "--camera-view", "free"],
    )

    assert command[1].endswith("teleop_m20_piper_keyboard.py")
    assert command[2:4] == ["--task", profile.task_id]
    assert command[-4:] == ["--num_envs", "1", "--camera-view", "free"]
    assert profile.policy_env_name not in child_env


def test_build_launch_rejects_task_override() -> None:
    profile = load_model_profiles()["rough"]

    with pytest.raises(ValueError, match="--task"):
        build_launch(profile, "vr", ["--task", "wrong-task"])


def _write_export(path: Path, layout: dict) -> Path:
    path.mkdir(parents=True)
    policy_path = path / "policy.pt"
    policy_path.write_bytes(b"placeholder")
    (path / "policy_layout.json").write_text(json.dumps(layout), encoding="utf-8")
    return policy_path


def test_policy_override_sets_model_specific_environment_variable(tmp_path: Path) -> None:
    profile = load_model_profiles()["rough-hard"]
    policy_path = _write_export(tmp_path / "exported_deploy", EXPECTED_LAYOUT)

    command, child_env = build_launch(
        profile,
        "vr",
        [],
        policy_path=policy_path,
        repo_root=tmp_path,
    )

    assert command[2:4] == ["--task", profile.task_id]
    assert child_env[profile.policy_env_name] == str(policy_path.resolve())


def test_policy_layout_mismatch_is_rejected(tmp_path: Path) -> None:
    bad_layout = dict(EXPECTED_LAYOUT)
    bad_layout["policy_obs_dim"] = 86
    policy_path = _write_export(tmp_path / "exported_deploy", bad_layout)

    with pytest.raises(ValueError, match="policy_obs_dim=86"):
        validate_exported_policy(policy_path)
