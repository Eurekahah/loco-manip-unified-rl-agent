#!/usr/bin/env bash
set -euo pipefail

# Fair interface control:
#   actor = PPO distilled into HistoryActor
#   update = real Isaac PPO only (no WM training or imagined policy update)
#   action interface = same projection/filter as SuperMimic
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
actor_init="${ACTOR_INIT:-${repo_root}/logs/supermimic_velocity_only/ppo_distill_history_actor_s42/bc_actor.pt}"
w3_checkpoint="${W3_CHECKPOINT:-${repo_root}/logs/supermimic_velocity_only/wm22_accel_projection_filter085_s42/checkpoints/checkpoint_00005000_filter_leg0p7_wheel0p5.pt}"
run_name="${RUN_NAME:-wm22_ppo_init_real_ppo_s42}"
log_dir="${LOG_DIR:-${repo_root}/logs/supermimic_velocity_only/${run_name}}"
checkpoint_dir="${CHECKPOINT_DIR:-${log_dir}/checkpoints}"

if [[ ! -f "${actor_init}" ]]; then
  echo "Missing distilled actor: ${actor_init}" >&2
  exit 1
fi
if [[ ! -f "${w3_checkpoint}" ]]; then
  echo "Missing W3 checkpoint: ${w3_checkpoint}" >&2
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
  --iterations 500 \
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
  --lr 1e-4 \
  --lr_schedule constant \
  --actor_lr_scale 1.0 \
  --policy_ema 0 \
  --action_noise 0.2 \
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
  --checkpoint_iters 100,200,300,400,500 \
  --actor_init "${actor_init}" \
  --world_model_init "${w3_checkpoint}" \
  --critic_init "${w3_checkpoint}" \
  --log_dir "${log_dir}" \
  --checkpoint_dir "${checkpoint_dir}"
