#!/usr/bin/env bash
set -euo pipefail

# Diagnostic initialization swap: distill the deployment PPO actor into the
# same HistoryActor layout used by SuperMimic. The resulting bc_actor.pt is
# then optimized under the W3 world model without any further PPO updates.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
teacher="${TEACHER_CHECKPOINT:-${repo_root}/logs/rsl_rl/ppo_as2w_piperx_velocity_only/2026-12-09_07-16-28_velocity_only_s42/model_4999.pt}"
log_dir="${LOG_DIR:-${repo_root}/logs/supermimic_velocity_only/ppo_distill_history_actor_s42}"
bc_steps="${BC_STEPS:-500}"

if [[ ! -f "${teacher}" ]]; then
  echo "Missing PPO teacher: ${teacher}" >&2
  exit 1
fi
if [[ -e "${log_dir}/bc_actor.pt" ]]; then
  echo "Refusing to overwrite existing distillation: ${log_dir}" >&2
  exit 1
fi
mkdir -p "${log_dir}"

cd "${repo_root}"
exec "${python_bin}" scripts/reinforcement_learning/supermimic/train.py \
  --task Supermimic-AS2W-PiperX-VelocityOnly-Official-v0 \
  --headless \
  --num_envs 4096 \
  --iterations 0 \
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
  --lr 2e-4 \
  --lr_schedule constant \
  --action_noise 0 \
  --action_limit 100 \
  --action_projection smooth \
  --action_safety_margin 0.1 \
  --action_projection_softness 0.05 \
  --action_filter_alpha 0.7 \
  --wheel_action_filter_alpha 0.5 \
  --teacher_checkpoint "${teacher}" \
  --teacher_history_encoder_type mlp \
  --teacher_mix 0 \
  --teacher_mix_iters 0 \
  --teacher_dagger_weight 0 \
  --bc_steps "${bc_steps}" \
  --bc_lr 3e-4 \
  --actor_anchor_weight 0 \
  --start_sampling uniform \
  --wm_replay_sampling uniform \
  --zero_cmd_ratio 0.1 \
  --lin_x_cmd_ratio 0.4 \
  --lin_y_cmd_ratio 0.1 \
  --ang_z_cmd_ratio 0.2 \
  --warmup_steps 0 \
  --wm_only_iters 0 \
  --log_every 20 \
  --save_interval 500 \
  --checkpoint_iters 1 \
  --log_dir "${log_dir}"
