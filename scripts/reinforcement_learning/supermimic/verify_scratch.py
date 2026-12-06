"""Audit a SuperMimic checkpoint for a no-external-actor scratch protocol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "source" / "rl_training" / "rl_training"))

from supermimic.trainer import (  # noqa: E402
    TrainConfig,
    initialization_manifest,
    scratch_contract_errors,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--require_actor_updates",
        type=int,
        default=0,
        help="Fail unless the checkpoint records at least this many actor updates.",
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = TrainConfig(**checkpoint.get("config", {}))
    saved_manifest = checkpoint.get("initialization", {})
    expected_manifest = initialization_manifest(config)
    errors = scratch_contract_errors(config)
    if not config.require_scratch:
        errors.append("require_scratch is false")
    if not saved_manifest.get("scratch_verified", False):
        errors.append("checkpoint initialization manifest is not scratch_verified")
    if saved_manifest.get("models") != expected_manifest["models"]:
        errors.append("saved model initialization provenance does not match config")
    if saved_manifest.get("teacher_loaded", True):
        errors.append("checkpoint reports a loaded teacher")
    actor_updates = int(checkpoint.get("policy_updates", 0))
    if actor_updates < args.require_actor_updates:
        errors.append(
            f"policy_updates={actor_updates} is below required "
            f"{args.require_actor_updates}"
        )

    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "iteration": int(checkpoint.get("iteration", 0)),
        "sim_steps": int(checkpoint.get("sim_steps", 0)),
        "policy_updates": actor_updates,
        "require_scratch": config.require_scratch,
        "external_paths": expected_manifest["external_paths"],
        "models": expected_manifest["models"],
        "teacher_loaded": expected_manifest["teacher_loaded"],
        "verified": not errors,
        "errors": errors,
    }
    print(json.dumps(summary, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
