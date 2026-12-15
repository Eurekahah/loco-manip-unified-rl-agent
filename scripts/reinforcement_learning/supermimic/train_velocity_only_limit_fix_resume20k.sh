#!/usr/bin/env bash
set -euo pipefail

# Diagnostics-only continuation of V4. The WM remains the legacy 76-D
# structured model so the V4 checkpoint is architecture-compatible. Only the
# imagined reward-before-limit-clamp path changes.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
resume="${RESUME:-${repo_root}/logs/supermimic_velocity_only/v2_stable_s42_continue_20k/checkpoints/checkpoint_00020000.pt}"
run_name="${RUN_NAME:-limit_reward_fix_resume20k_s42}"
log_dir="${LOG_DIR:-${repo_root}/logs/supermimic_velocity_only/${run_name}}"
checkpoint_dir="${CHECKPOINT_DIR:-${log_dir}/checkpoints}"

if [[ ! -f "${resume}" ]]; then
  echo "Missing resume checkpoint: ${resume}" >&2
  exit 1
fi
if [[ -e "${log_dir}/train_log.csv" ]]; then
  echo "Refusing to overwrite existing run: ${log_dir}" >&2
  exit 1
fi
mkdir -p "${log_dir}" "${checkpoint_dir}"

cd "${repo_root}"
exec "${python_bin}" scripts/reinforcement_learning/supermimic/train.py \
  --task Supermimic-AS2W-PiperX-VelocityOnly-Official-v0 \
  --headless \
  --num_envs 4096 \
  --iterations 21000 \
  --seed 42 \
  --observation_mode compact_motion \
  --history_length 5 \
  --goal_mode body_velocity \
  --goal_length 1 \
  --horizon 32 \
  --utd 0.4 \
  --wm_window 8 \
  --wm_batches 10 \
  --wm_batch 2048 \
  --wm_hidden 1024,1024,1024 \
  --wm_activation gelu \
  --wm_structured \
  --wm_prediction_mode full \
  --ppo_reward_alignment \
  --exclude_body_pose_reward \
  --pi_batch 4096 \
  --policy_update_interval 1 \
  --lr 2e-4 \
  --lr_schedule constant \
  --actor_lr_scale 1.0 \
  --policy_ema 0 \
  --action_noise 0 \
  --critic_warmup_iters 0 \
  --actor_ramp_iters 0 \
  --action_limit 100 \
  --start_sampling uniform \
  --wm_replay_sampling uniform \
  --zero_cmd_ratio 0.1 \
  --lin_x_cmd_ratio 0.4 \
  --lin_y_cmd_ratio 0.1 \
  --ang_z_cmd_ratio 0.2 \
  --warmup_steps 64 \
  --wm_only_iters 0 \
  --teacher_mix 0 \
  --teacher_mix_iters 0 \
  --teacher_dagger_weight 0 \
  --bc_steps 0 \
  --actor_anchor_weight 0 \
  --log_every 20 \
  --save_interval 500 \
  --checkpoint_iters 20500,21000 \
  --log_dir "${log_dir}" \
  --checkpoint_dir "${checkpoint_dir}" \
  --resume "${resume}"
