#!/usr/bin/env bash
set -euo pipefail

# Experiment B: current PPORoA implementation, velocity-only task.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
iterations="${ITERATIONS:-5000}"
seed="${SEED:-42}"
run_name="${RUN_NAME:-velocity_only_s42}"

cd "${repo_root}"
exec "${python_bin}" scripts/reinforcement_learning/rsl_rl/train.py \
  --task PPO-AS2W-PiperX-VelocityOnly-v0 \
  --headless \
  --num_envs 4096 \
  --max_iterations "${iterations}" \
  --seed "${seed}" \
  --run_name "${run_name}" \
  --logger tensorboard
