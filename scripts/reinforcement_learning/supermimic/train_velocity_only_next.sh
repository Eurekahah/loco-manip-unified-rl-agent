#!/usr/bin/env bash
set -euo pipefail

# V1-V3 recipes from the 2026-12-10 velocity-only design. Each run gets an
# independent directory and refuses to reuse an existing train_log.csv.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
python_bin="${PYTHON_BIN:-/isaac-sim/python.sh}"
recipe="${RECIPE:-v1}"
iterations="${ITERATIONS:-5000}"
seed="${SEED:-42}"
resume="${RESUME:-}"

case "${recipe}" in
  v1)
    run_name="${RUN_NAME:-v1_data_ratio_s${seed}}"
    ;;
  v2)
    run_name="${RUN_NAME:-v2_stable_s${seed}}"
    ;;
  v3)
    run_name="${RUN_NAME:-v3_sampling_s${seed}}"
    ;;
  *)
    echo "RECIPE must be one of v1, v2, v3; got ${recipe}" >&2
    exit 2
    ;;
esac

log_dir="${LOG_DIR:-${repo_root}/logs/supermimic_velocity_only/${run_name}}"
checkpoint_dir="${CHECKPOINT_DIR:-${log_dir}/checkpoints}"
if [[ -e "${log_dir}/train_log.csv" ]]; then
  echo "Refusing to overwrite existing run: ${log_dir}" >&2
  exit 1
fi
mkdir -p "${log_dir}" "${checkpoint_dir}"

common_args=(
  --task Supermimic-AS2W-PiperX-VelocityOnly-Official-v0
  --headless
  --num_envs 4096
  --iterations "${iterations}"
  --seed "${seed}"
  --observation_mode compact_motion
  --history_length 5
  --goal_mode body_velocity
  --goal_length 1
  --horizon 32
  --utd 0.4
  --wm_window 8
  --wm_batches 10
  --wm_batch 2048
  --wm_hidden 1024,1024,1024
  --wm_activation gelu
  --wm_structured
  --ppo_reward_alignment
  --exclude_body_pose_reward
  --pi_batch 4096
  --policy_update_interval 1
  --lr 2e-4
  --lr_schedule constant
  --actor_lr_scale 1.0
  --policy_ema 0
  --action_limit 100
  --start_sampling uniform
  --zero_cmd_ratio 0.1
  --lin_x_cmd_ratio 0.4
  --lin_y_cmd_ratio 0.1
  --ang_z_cmd_ratio 0.2
  --warmup_steps 64
  --wm_only_iters 0
  --teacher_mix 0
  --teacher_mix_iters 0
  --teacher_dagger_weight 0
  --bc_steps 0
  --actor_anchor_weight 0
  --log_every 20
  --save_interval 500
  --checkpoint_iters 2000,5000,10000,20000
  --log_dir "${log_dir}"
  --checkpoint_dir "${checkpoint_dir}"
)

recipe_args=()
case "${recipe}" in
  v1)
    recipe_args+=(--action_noise 0)
    ;;
  v2)
    recipe_args+=(
      --action_noise 0.1
      --critic_warmup_iters 500
      --actor_ramp_iters 1000
    )
    ;;
  v3)
    recipe_args+=(
      --action_noise 0.1
      --critic_warmup_iters 500
      --actor_ramp_iters 1000
      --start_sampling low_return
      --wm_replay_sampling mixed
      --wm_uniform_fraction 0.5
      --wm_priority_fraction 0.25
      --wm_archive_fraction 0.25
    )
    ;;
esac

if [[ -n "${resume}" ]]; then
  recipe_args+=(--resume "${resume}")
else
  recipe_args+=(--require_scratch)
fi

cd "${repo_root}"
exec "${python_bin}" scripts/reinforcement_learning/supermimic/train.py \
  "${common_args[@]}" \
  "${recipe_args[@]}"
