#!/usr/bin/env bash
set -euo pipefail

# W12: continue the best fall-free scratch SuperMimic lineage (W3) with
# official proprio noise, stochastic imagination actions, analytic PD leg
# energy gradients, multi-wheel support shaping, and attitude stabilization.
# No teacher, behavior cloning, PPO, or external actor initialization is used.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
seed="${SEED:-42}"
run_name="${RUN_NAME:-wm22_w12_analytic_energy_stability_s${seed}}"
resume="${RESUME:-${repo_root}/logs/supermimic_velocity_only/wm22_accel_projection_filter085_s42/checkpoints/checkpoint_00005000_filter_leg0p7_wheel0p5.pt}"
log_dir="${LOG_DIR:-${repo_root}/logs/supermimic_velocity_only/${run_name}}"
checkpoint_dir="${CHECKPOINT_DIR:-${log_dir}/checkpoints}"

if [[ ! -f "${resume}" ]]; then
  echo "Missing scratch resume checkpoint: ${resume}" >&2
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
  --iterations 6500 \
  --seed "${seed}" \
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
  --wm_analytic_pd_energy \
  --wm_leg_pd_stiffness 250.0 \
  --wm_leg_pd_damping 6.0 \
  --wm_energy_torque_scale 3.0 \
  --wm_energy_power_scale 50.0 \
  --wm_energy_leg_acc_scale 3.0 \
  --wm_energy_wheel_acc_scale 2.0 \
  --wm_support_contact_weight 0.01 \
  --wm_support_contact_target 2.0 \
  --wm_support_contact_softness 2.0 \
  --wm_attitude_weight 10.0 \
  --wm_attitude_angular_velocity_weight 0.02 \
  --pi_batch 4096 \
  --policy_update_interval 1 \
  --lr 5e-5 \
  --lr_schedule constant \
  --actor_lr_scale 1.0 \
  --policy_ema 0 \
  --action_noise 0 \
  --imagination_action_noise 0.1 \
  --imagination_proprio_noise \
  --critic_warmup_iters 0 \
  --actor_ramp_iters 0 \
  --action_limit 100 \
  --action_projection smooth \
  --action_safety_margin 0.1 \
  --action_projection_softness 0.05 \
  --action_filter_alpha 0.7 \
  --wheel_action_filter_alpha 0.5 \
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
  --save_interval 250 \
  --checkpoint_iters 5250,5500,5750,6000,6250,6500 \
  --log_dir "${log_dir}" \
  --checkpoint_dir "${checkpoint_dir}" \
  --resume "${resume}"
