#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
checkpoint="${CHECKPOINT:-${repo_root}/logs/rsl_rl/history_anchor_as2w_piperx_headmount_h85d435/2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt}"
output="${OUTPUT:-${repo_root}/logs/eval/h85d435_attitude_20k/supermimic_3d_compare.json}"

if [[ ! -f "${checkpoint}" ]]; then
  echo "Missing checkpoint: ${checkpoint}" >&2
  exit 1
fi
mkdir -p "$(dirname "${output}")"

cd "${repo_root}"
"${python_bin}" scripts/reinforcement_learning/rsl_rl/eval_fixed_command.py \
  --task History-Adaptation-AS2W-PiperX-HeadMount-H85D435-Attitude-play-v0 \
  --headless \
  --num_envs 8 \
  --steps 500 \
  --warmup 20 \
  --seed 42 \
  --no_push \
  --checkpoint "${checkpoint}" \
  --commands="-1,0,0;-0.5,0,0;0.5,0,0;1,0,0;0,-1,0;0,-0.5,0;0,0.5,0;0,1,0;0,0,-0.5;0,0,0.5;0.5,0.5,0.5;0,0,0" \
  --label ppo_h85d435_20k \
  --out "${output}" 2>&1 | tee "${output%.json}.log"
