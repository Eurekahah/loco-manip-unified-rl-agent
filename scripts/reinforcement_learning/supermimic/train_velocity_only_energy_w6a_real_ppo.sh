#!/usr/bin/env bash
set -euo pipefail

# W6-A: isolate real-environment trust-region correction.
#
# The actor starts from W3, but only real Isaac transitions update it. The
# world model and imagined-policy objective remain frozen. This intentionally
# tests whether the W3 local basin can be corrected without another WM fit.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
resume="${RESUME:-${repo_root}/logs/supermimic_velocity_only/wm22_accel_projection_filter085_s42/checkpoints/checkpoint_00005000_filter_leg0p7_wheel0p5.pt}"
run_name="${RUN_NAME:-wm22_energy_w6a_real_ppo_s42}"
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
  --iterations 5600 \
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
  --wm_prediction_mode velocity22 \
  --ppo_reward_alignment \
  --exclude_body_pose_reward \
  --pi_batch 4096 \
  --policy_update_interval 1 \
  --lr 5e-5 \
  --lr_schedule constant \
  --actor_lr_scale 1.0 \
  --policy_ema 0 \
  --action_noise 0.05 \
  --critic_warmup_iters 0 \
  --actor_ramp_iters 0 \
  --action_limit 100 \
  --action_projection smooth \
  --action_safety_margin 0.1 \
  --action_projection_softness 0.05 \
  --action_filter_alpha 0.7 \
  --wheel_action_filter_alpha 0.5 \
  --real_ppo_enabled \
  --real_ppo_only \
  --real_ppo_rollout_steps 24 \
  --real_ppo_epochs 3 \
  --real_ppo_minibatches 8 \
  --real_ppo_clip 0.2 \
  --real_ppo_value_coef 0.5 \
  --real_ppo_target_kl 0.015 \
  --real_ppo_reset_optimizers \
  --start_sampling uniform \
  --wm_replay_sampling uniform \
  --zero_cmd_ratio 0.1 \
  --lin_x_cmd_ratio 0.4 \
  --lin_y_cmd_ratio 0.1 \
  --ang_z_cmd_ratio 0.2 \
  --warmup_steps 0 \
  --wm_only_iters 0 \
  --teacher_mix 0 \
  --teacher_mix_iters 0 \
  --teacher_dagger_weight 0 \
  --bc_steps 0 \
  --actor_anchor_weight 0 \
  --log_every 20 \
  --save_interval 100 \
  --checkpoint_iters 5100,5200,5300,5400,5500,5600 \
  --log_dir "${log_dir}" \
  --checkpoint_dir "${checkpoint_dir}" \
  --resume "${resume}"
