"""Launch AS2W-PiperX H85D435 teleoperation for a selected trained model.

The wrapper keeps the existing VR and keyboard teleoperation scripts unchanged
and selects the matching Gym task, terrain, command envelope, and default
low-level policy from one model registry.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PROFILE_PATH = (
    REPO_ROOT
    / "source"
    / "rl_training"
    / "rl_training"
    / "tasks"
    / "manager_based"
    / "locomotion"
    / "highlevel"
    / "config"
    / "as2w_piperx_headmount_h85d435_teleop"
    / "model_profiles.py"
)
TELEOP_SCRIPTS = {
    "vr": REPO_ROOT / "scripts" / "teleoperation" / "teleop_m20_piper_vr.py",
    "keyboard": REPO_ROOT / "scripts" / "teleoperation" / "teleop_m20_piper_keyboard.py",
}
EXPECTED_LAYOUT = {
    "kind": "history",
    "policy_obs_dim": 83,
    "history_length": 10,
    "history_single_step_dim": 70,
    "action_dim": 16,
}


@dataclass(frozen=True)
class ModelProfile:
    key: str
    task_id: str
    policy_env_key: str
    default_policy: str
    terrain: str
    command_envelope: str

    @property
    def policy_env_name(self) -> str:
        return f"RL_TRAINING_LOW_LEVEL_POLICY_{self.policy_env_key.upper()}"


def load_model_profiles(path: Path = MODEL_PROFILE_PATH) -> dict[str, ModelProfile]:
    """Load the registry without importing ``rl_training`` and Isaac Sim."""
    spec = importlib.util.spec_from_file_location(
        "_as2w_h85d435_teleop_model_profiles", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load model registry: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return {
        key: ModelProfile(
            key=profile.key,
            task_id=profile.task_id,
            policy_env_key=profile.policy_env_key,
            default_policy=profile.default_policy,
            terrain=profile.terrain,
            command_envelope=profile.command_envelope,
        )
        for key, profile in module.MODEL_PROFILES.items()
    }


def validate_exported_policy(policy_path: Path) -> Path:
    """Validate the TorchScript export and its deployment layout metadata."""
    policy_path = policy_path.expanduser().resolve()
    if not policy_path.is_file():
        raise ValueError(f"policy file does not exist: {policy_path}")

    layout_path = policy_path.with_name("policy_layout.json")
    if not layout_path.is_file():
        raise ValueError(
            f"missing {layout_path.name} next to {policy_path.name}; "
            "use the exported_deploy/policy.pt produced by export_deploy_policy.py"
        )

    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    mismatches = [
        f"{key}={layout.get(key)!r} (expected {expected!r})"
        for key, expected in EXPECTED_LAYOUT.items()
        if layout.get(key) != expected
    ]
    if mismatches:
        raise ValueError(
            "policy layout is not compatible with H85D435 teleoperation: "
            + ", ".join(mismatches)
        )
    return policy_path


def build_launch(
    profile: ModelProfile,
    interface: str,
    extra_args: list[str],
    *,
    policy_path: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[str], dict[str, str]]:
    """Build the child command and environment for one model profile."""
    if any(arg == "--task" or arg.startswith("--task=") for arg in extra_args):
        raise ValueError("--task is selected by --model and cannot be passed through")
    if interface not in TELEOP_SCRIPTS:
        raise ValueError(f"unsupported interface: {interface}")

    script = TELEOP_SCRIPTS[interface]
    command = [sys.executable, str(script), "--task", profile.task_id, *extra_args]
    child_env = os.environ.copy()
    if policy_path is not None:
        candidate = Path(policy_path).expanduser()
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        resolved_policy = validate_exported_policy(candidate)
        child_env[profile.policy_env_name] = str(resolved_policy)
    return command, child_env


def format_command(command: list[str], child_env: dict[str, str], profile: ModelProfile) -> str:
    """Format a copy-pasteable command for the current host shell."""
    env_value = child_env.get(profile.policy_env_name)
    if os.name == "nt":
        prefix = (
            f"$env:{profile.policy_env_name} = '{env_value}'; "
            if env_value
            else ""
        )
        return prefix + subprocess.list2cmdline(command)
    prefix = (
        f"{profile.policy_env_name}={shlex.quote(env_value)} "
        if env_value
        else ""
    )
    return prefix + shlex.join(command)


def _print_models(profiles: dict[str, ModelProfile], repo_root: Path) -> None:
    print("Available H85D435 teleoperation models:\n")
    for profile in profiles.values():
        policy_path = repo_root / profile.default_policy
        status = "ok" if policy_path.is_file() else "missing"
        print(f"- {profile.key}: {profile.task_id}")
        print(f"  terrain: {profile.terrain}")
        print(f"  commands: {profile.command_envelope}")
        print(f"  policy: {policy_path} [{status}]")
        print(f"  override: {profile.policy_env_name}=<policy.pt>")


def main(argv: list[str] | None = None) -> int:
    profiles = load_model_profiles()
    parser = argparse.ArgumentParser(
        description="Launch H85D435 teleoperation with a selected trained model."
    )
    parser.add_argument("--model", choices=tuple(profiles), default="attitude")
    parser.add_argument("--interface", choices=tuple(TELEOP_SCRIPTS), default="vr")
    parser.add_argument(
        "--policy",
        type=Path,
        help="Override the model's exported_deploy/policy.pt path.",
    )
    parser.add_argument(
        "--print-command",
        action="store_true",
        help="Print the resolved child command without starting Isaac Sim.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Show model tasks, terrains, command envelopes, and default policies.",
    )
    args, extra_args = parser.parse_known_args(argv)

    if args.list_models:
        _print_models(profiles, REPO_ROOT)
        return 0

    profile = profiles[args.model]
    try:
        command, child_env = build_launch(
            profile,
            args.interface,
            extra_args,
            policy_path=args.policy,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    if args.print_command:
        print(format_command(command, child_env, profile))
        return 0

    print(f"[H85D435 Teleop] model={profile.key} terrain={profile.terrain}")
    return subprocess.run(command, cwd=REPO_ROOT, env=child_env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
