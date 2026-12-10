#!/usr/bin/env bash
set -euo pipefail

# Fixed-command acceptance for experiment B using the common 18-command grid.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
checkpoint="${1:-${CHECKPOINT:-}}"
output_dir="${OUTPUT_DIR:-${repo_root}/logs/rsl_rl/ppo_as2w_piperx_velocity_only/eval_full}"
checkpoint_name="$(basename "${checkpoint}" .pt)"

if [[ -z "${checkpoint}" || ! -f "${checkpoint}" ]]; then
  echo "usage: $0 <checkpoint.pt>   (or set CHECKPOINT)" >&2
  exit 2
fi
mkdir -p "${output_dir}"

commands="-1,0,0;-0.5,0,0;0.5,0,0;1,0,0;0,-1,0;0,-0.5,0;0,0.5,0;0,1,0;0,0,-1;0,0,-0.5;0,0,0.5;0,0,1;0.6,0.4,0.4;0.6,-0.4,0.4;-0.6,0.4,-0.4;-0.6,-0.4,-0.4;0.6,0,0.6;-0.6,0,-0.6"

cd "${repo_root}"
for seed in 42 43 44; do
  out="${output_dir}/${checkpoint_name}_seed${seed}.json"
  set +e
  "${python_bin}" scripts/reinforcement_learning/rsl_rl/eval_fixed_command.py \
    --task PPO-AS2W-PiperX-VelocityOnly-play-v0 \
    --headless \
    --num_envs 18 \
    --checkpoint "${checkpoint}" \
    --seed "${seed}" \
    --steps 1000 \
    --warmup 20 \
    --commands="${commands}" \
    --no_push \
    --no-low-speed-filter \
    --out "${out}"
  status=$?
  set -e
  if [[ ${status} -ne 0 && ! -s "${out}" ]]; then
    exit "${status}"
  fi
  if [[ ${status} -ne 0 ]]; then
    echo "[eval-wrapper] seed ${seed} exited ${status} after writing ${out}; continuing"
  fi
done
