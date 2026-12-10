#!/usr/bin/env bash
set -euo pipefail

# Fixed-command acceptance for experiment A. Runs the common 18-command grid
# (4 pure vx, 4 pure vy, 4 pure wz, 6 combined) for three evaluator seeds.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
checkpoint="${1:-${CHECKPOINT:-}}"
output_dir="${OUTPUT_DIR:-${repo_root}/logs/supermimic_velocity_only/eval}"

if [[ -z "${checkpoint}" || ! -f "${checkpoint}" ]]; then
  echo "usage: $0 <checkpoint.pt>   (or set CHECKPOINT)" >&2
  exit 2
fi
mkdir -p "${output_dir}"
run_name="$(basename "$(dirname "$(dirname "${checkpoint}")")")"
checkpoint_name="$(basename "${checkpoint}" .pt)"

vx="-1,-0.5,0,0,0,0,0.5,1,0,0,0,0,0.6,0.6,-0.6,-0.6,0.6,-0.6"
vy="0,0,-1,-0.5,0.5,1,0,0,0,0,0,0,0.4,-0.4,0.4,-0.4,0,0"
wz="0,0,0,0,0,0,0,0,-1,-0.5,0.5,1,0.4,0.4,-0.4,-0.4,0.6,-0.6"

cd "${repo_root}"
for seed in 42 43 44; do
  "${python_bin}" scripts/reinforcement_learning/supermimic/eval_command.py \
    --task Supermimic-AS2W-PiperX-VelocityOnly-Official-play-v0 \
    --headless \
    --checkpoint "${checkpoint}" \
    --seed "${seed}" \
    --steps 1000 \
    --warmup_steps 20 \
    --commands="${vx}" \
    --vy_commands="${vy}" \
    --wz_commands="${wz}" \
    --reward_components_output "${output_dir}/${run_name}_${checkpoint_name}_seed${seed}_reward_components.json"
done
