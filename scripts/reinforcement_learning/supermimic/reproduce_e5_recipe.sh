#!/usr/bin/env bash
set -euo pipefail

# Run inside isaaclab230-dev from any directory. E3_CHECKPOINT is the
# best-actor + structured-WM checkpoint described in
# docs/supermimic_recipe_research_2026-12-04_zh.md.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
e3_checkpoint="${E3_CHECKPOINT:-${repo_root}/checkpoints/supermimic_recipe/e3_iter1200.pt}"
teacher_checkpoint="${TEACHER_CHECKPOINT:-${repo_root}/checkpoints/remote_attitude_20k/2026-12-01_14-19-30_local_headmount_h85d435_attitude_20k/model_19999.pt}"
log_dir="${LOG_DIR:-${repo_root}/logs/supermimic/reproduce_e5_recipe}"

if [[ ! -f "${e3_checkpoint}" ]]; then
  echo "Missing E3 checkpoint: ${e3_checkpoint}" >&2
  exit 1
fi
if [[ ! -f "${teacher_checkpoint}" ]]; then
  echo "Missing teacher checkpoint: ${teacher_checkpoint}" >&2
  exit 1
fi

cd "${repo_root}"
exec "${python_bin}" scripts/reinforcement_learning/supermimic/train.py \
  --task Supermimic-AS2W-PiperX-H85D435-v0 \
  --headless \
  --num_envs 4096 \
  --iterations 1800 \
  --lr_schedule_iterations 1800 \
  --goal_mode waypoint \
  --goal_length 10 \
  --goal_stride 5 \
  --goal_ramp_steps 8 \
  --horizon 16 \
  --utd 2.0 \
  --wm_window 8 \
  --wm_batches 8 \
  --wm_batch 2048 \
  --wm_hidden 1024,1024,1024 \
  --wm_activation gelu \
  --wm_structured \
  --wm_lr_scale 1.0 \
  --pi_batch 2048 \
  --actor_lr_scale 0.1 \
  --policy_ema 0.995 \
  --actor_anchor_weight 0.5 \
  --start_sampling uniform \
  --zero_cmd_ratio 0.1 \
  --lin_x_cmd_ratio 0.4 \
  --lin_y_cmd_ratio 0.1 \
  --ang_z_cmd_ratio 0.2 \
  --teacher_checkpoint "${teacher_checkpoint}" \
  --teacher_mix 0 \
  --teacher_mix_iters 0 \
  --teacher_dagger_weight 0 \
  --wm_only_iters 0 \
  --policy_update_interval 1 \
  --action_noise 0.05 \
  --seed 42 \
  --log_every 10 \
  --save_interval 100 \
  --resume "${e3_checkpoint}" \
  --log_dir "${log_dir}"
