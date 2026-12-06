#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
checkpoint="${CHECKPOINT:-${repo_root}/checkpoints/supermimic_scratch/s2_3d/best_balanced_iter5000.pt}"
output_dir="${OUTPUT_DIR:-${repo_root}/recordings/supermimic_scratch_s2/axes}"
steps="${STEPS:-500}"

if [[ ! -f "${checkpoint}" ]]; then
  echo "Missing checkpoint: ${checkpoint}" >&2
  exit 1
fi
mkdir -p "${output_dir}"

record_axis() {
  local label="$1"
  local vx="$2"
  local vy="$3"
  local wz="$4"
  local raw_path="${output_dir}/${label}.mp4"
  local h264_path="${output_dir}/${label}_h264.mp4"
  "${python_bin}" scripts/reinforcement_learning/supermimic/eval_command.py \
    --task Supermimic-AS2W-PiperX-Scratch-3D-v0 \
    --headless \
    --checkpoint "${checkpoint}" \
    --actor_key actor_ema \
    --commands="${vx}" \
    --vy_commands="${vy}" \
    --wz_commands="${wz}" \
    --steps "${steps}" \
    --warmup_steps 20 \
    --video "${raw_path}" \
    --video_fps 50 \
    --video_width 640 \
    --video_height 360 \
    2>&1 | tee "${output_dir}/${label}.log"
  if command -v ffmpeg >/dev/null 2>&1; then
    ffmpeg -y -loglevel error \
      -i "${raw_path}" \
      -c:v libx264 -pix_fmt yuv420p -movflags +faststart \
      "${h264_path}"
  else
    echo "ffmpeg unavailable in this environment; kept ${raw_path}" >&2
  fi
}

cd "${repo_root}"
record_axis vx_pos_0p5 0.5 0.0 0.0
record_axis vx_neg_0p5 -0.5 0.0 0.0
record_axis vy_pos_0p5 0.0 0.5 0.0
record_axis vy_neg_0p5 0.0 -0.5 0.0
record_axis wz_pos_0p5 0.0 0.0 0.5
record_axis wz_neg_0p5 0.0 0.0 -0.5
