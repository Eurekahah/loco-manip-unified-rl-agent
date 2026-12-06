"""Export a selected SuperMimic actor from a checkpoint to TorchScript."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "source" / "rl_training" / "rl_training"))

from supermimic.models import HistoryActor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--actor_key", default="actor_ema")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get(args.actor_key) is None:
        raise KeyError(f"checkpoint has no actor under {args.actor_key!r}")
    config = checkpoint.get("config", {})
    actor_layout = checkpoint.get("actor_layout", {})
    state_layout = checkpoint.get("state_layout", {})
    action_dim = int(actor_layout["action_dim"])
    action_mask = None
    action_ids = state_layout.get("wheel_action_ids")
    if config.get("hold_legs", False):
        action_mask = torch.zeros(action_dim)
        action_mask[action_ids or [12, 13, 14, 15]] = 1.0
    actor = HistoryActor(
        obs_dim=int(actor_layout["policy_obs_dim"]),
        action_dim=action_dim,
        history_length=int(actor_layout["history_length"]),
        history_step_dim=int(actor_layout["history_step_dim"]),
        action_limit=float(config.get("action_limit", 3.0)),
        action_mask=action_mask,
        goal_length=int(actor_layout["goal_length"]),
        goal_dim=int(actor_layout["goal_dim"]),
    )
    actor.load_state_dict(checkpoint[args.actor_key])
    actor.eval()
    example_obs = torch.zeros(1, actor.obs_dim)
    example_history = torch.zeros(1, actor.history_length * actor.history_step_dim)
    example_goal = torch.zeros(1, actor.goal_length * actor.goal_dim)
    traced = torch.jit.trace(actor, (example_obs, example_history, example_goal))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output))
    export_layout = {
        **actor_layout,
        "source_checkpoint": str(Path(args.checkpoint).resolve()),
        "source_actor_key": args.actor_key,
        "observation_mode": state_layout.get("observation_mode", "full"),
    }
    with open(output.with_suffix(".json"), "w") as f:
        json.dump(export_layout, f, indent=2)
    print(json.dumps(export_layout, indent=2))


if __name__ == "__main__":
    main()
