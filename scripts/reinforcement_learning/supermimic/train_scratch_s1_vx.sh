#!/usr/bin/env bash
set -euo pipefail

# Strict no-prior SuperMimic baseline. No actor/BC/teacher/anchor/resume and no
# world-model/critic initialization. The first stage uses zero and pure-vx
# commands, 5x49 locomotion-only history, and a direct 3-D body velocity goal.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
iterations="${ITERATIONS:-20000}"
seed="${SEED:-42}"
log_dir="${LOG_DIR:-${repo_root}/logs/supermimic/2026-12-05_scratch_s1_vx}"
checkpoint_dir="${CHECKPOINT_DIR:-${repo_root}/checkpoints/supermimic_scratch/s1_vx}"

if [[ -e "${log_dir}/train_log.csv" ]]; then
  echo "Refusing to overwrite existing run: ${log_dir}" >&2
  exit 1
fi
mkdir -p "${log_dir}" "${checkpoint_dir}"

cd "${repo_root}"
exec "${python_bin}" scripts/reinforcement_learning/supermimic/train.py \
  --task Supermimic-AS2W-PiperX-Scratch-v0 \
  --headless \
  --num_envs 4096 \
  --iterations "${iterations}" \
  --lr_schedule_iterations "${iterations}" \
  --seed "${seed}" \
  --observation_mode compact_motion \
  --history_length 5 \
  --goal_mode body_velocity \
  --goal_length 1 \
  --horizon 32 \
  --utd 2.0 \
  --wm_window 8 \
  --wm_batches 8 \
  --wm_batch 2048 \
  --wm_hidden 1024,1024,1024 \
  --wm_activation gelu \
  --wm_structured \
  --wm_lr_scale 1.0 \
  --wm_upward_weight 0.0 \
  --pi_batch 2048 \
  --policy_update_interval 1 \
  --policy_update_schedule 0:1 \
  --actor_lr_scale 0.5 \
  --policy_ema 0.995 \
  --action_noise 0.25 \
  --start_sampling uniform \
  --zero_cmd_ratio 0.2 \
  --lin_x_cmd_ratio 0.8 \
  --lin_y_cmd_ratio 0.0 \
  --ang_z_cmd_ratio 0.0 \
  --warmup_steps 64 \
  --wm_only_iters 1000 \
  --teacher_mix 0 \
  --teacher_mix_iters 0 \
  --teacher_dagger_weight 0 \
  --bc_steps 0 \
  --actor_anchor_weight 0 \
  --require_scratch \
  --log_every 20 \
  --save_interval 500 \
  --checkpoint_iters 5000,10000,20000 \
  --log_dir "${log_dir}" \
  --checkpoint_dir "${checkpoint_dir}"
