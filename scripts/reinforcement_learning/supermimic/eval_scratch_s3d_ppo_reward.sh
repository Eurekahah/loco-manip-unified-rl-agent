#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
checkpoint="${CHECKPOINT:-${repo_root}/logs/supermimic_scratch/s3d_ppo_reward/checkpoint_00005000.pt}"
actor_key="${ACTOR_KEY:-actor_ema}"
seed="${SEED:-42}"
steps="${STEPS:-1000}"
output_dir="${OUTPUT_DIR:-${repo_root}/logs/supermimic/2026-12-09_scratch_s3d_ppo_reward/eval}"

if [[ ! -f "${checkpoint}" ]]; then
  echo "Missing checkpoint: ${checkpoint}" >&2
  exit 1
fi
mkdir -p "${output_dir}"
cd "${repo_root}"

run_eval() {
  local label="$1"
  shift
  "${python_bin}" scripts/reinforcement_learning/supermimic/eval_command.py \
    --task Supermimic-AS2W-PiperX-Scratch-3D-PPOReward-v0 \
    --headless \
    --checkpoint "${checkpoint}" \
    --actor_key "${actor_key}" \
    --seed "${seed}" \
    --steps "${steps}" \
    --warmup_steps 20 \
    "$@" 2>&1 | tee "${output_dir}/${label}.log"
}

run_eval pure_vx \
  --commands=-1.0,-0.5,0.5,1.0 \
  --vy_commands=0,0,0,0 \
  --wz_commands=0,0,0,0

run_eval pure_vy \
  --commands=0,0,0,0 \
  --vy_commands=-1.0,-0.5,0.5,1.0 \
  --wz_commands=0,0,0,0

run_eval pure_wz \
  --commands=0,0,0,0 \
  --vy_commands=0,0,0,0 \
  --wz_commands=-1.0,-0.5,0.5,1.0

run_eval combined \
  --commands=0.5,0.5,0,-0.5,0,0 \
  --vy_commands=0.5,-0.5,0.5,0.5,-0.5,0.5 \
  --wz_commands=0.5,0.5,0.5,-0.5,-0.5,-0.5
