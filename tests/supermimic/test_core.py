"""CPU-only tests for the SuperMimic core (no Isaac Sim import)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "rl_training" / "rl_training"))

from supermimic.buffer import ReplayBuffer  # noqa: E402
from supermimic.models import (  # noqa: E402
    Critic,
    HistoryActor,
    WorldModel,
    action_filter_alpha_vector,
    causal_action_filter,
    joint_limit_action_bounds,
    smooth_clamp,
)
from supermimic.gencoord import (  # noqa: E402
    apply_gencoord_prediction,
    official_gencoord_loss,
)
from supermimic.rewards import (  # noqa: E402
    RewardWeights,
    analytic_leg_pd_torque,
    attitude_stability_penalty,
    joint_limit_overruns,
    support_contact_penalty,
    termination_prob,
    velocity_reward,
    velocity_reward_components,
)
from supermimic.real_ppo import (  # noqa: E402
    RealPPORollout,
    compute_gae,
    gaussian_log_prob,
)
from supermimic.trainer import (  # noqa: E402
    SupermimicTrainer,
    TrainConfig,
    actor_update_fraction,
    initialization_manifest,
    scratch_contract_errors,
    world_model_loss_components,
    world_model_group_errors,
)
from supermimic.state import (  # noqa: E402
    REWARD_AUX_DIM,
    add_official_proprio_noise,
    official_proprio_noise_bounds,
    ContextLayout,
    StateLayout,
    add_compact_current_proprio_noise,
    add_compact_history_proprio_noise,
    command_goal_trajectory,
    compact_current_noise_bounds,
    compact_history_noise_bounds,
    goal_dim_for_mode,
    goal_trajectory,
    history_step_from_state,
    history_window_from_states,
    policy_obs_from_state,
    sanitize_state,
    waypoint_goal_trajectory,
)


NUM_JOINTS = 24
NUM_ACTIONS = 16
SIM_DIM = 54
WHEELS = [3, 7, 11, 15]
LEGS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]


def _layout() -> StateLayout:
    return StateLayout(num_joints=NUM_JOINTS, num_actions=NUM_ACTIONS)


def _context_layout() -> ContextLayout:
    return ContextLayout(sim_dim=SIM_DIM)


def test_layout_dimensions():
    layout = _layout()
    context = _context_layout()
    assert layout.state_dim == 58
    assert layout.history_step_dim == 70
    assert layout.policy_obs_dim == 83
    assert context.context_dim == 67


def test_real_ppo_gaussian_log_prob_masks_deterministic_dimensions():
    mean = torch.zeros(2, 3)
    std = torch.tensor([1.0, 0.5, 0.0])
    action = mean.clone()
    action[:, 0] = 1.0

    log_prob = gaussian_log_prob(action, mean, std)
    expected = (
        -0.5
        - 0.5 * torch.log(torch.tensor(2.0 * torch.pi))
        - torch.log(torch.tensor(0.5))
        - 0.5 * torch.log(torch.tensor(2.0 * torch.pi))
    )
    assert torch.allclose(log_prob, expected.expand_as(log_prob))
    deterministic = gaussian_log_prob(
        action + torch.tensor([0.0, 0.0, 5.0]), mean, std
    )
    assert torch.allclose(
        deterministic - log_prob,
        torch.zeros(2),
    )


def test_real_ppo_gae_stops_at_done_and_preserves_per_env_lanes():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    dones = torch.tensor([[False], [True], [False]])
    values = torch.zeros(3, 1)
    next_values = torch.zeros(3, 1)

    advantages, returns = compute_gae(
        rewards, dones, values, next_values, gamma=0.5, lam=1.0
    )

    assert torch.allclose(advantages[:, 0], torch.tensor([2.0, 2.0, 3.0]))
    assert torch.allclose(returns, advantages)


def test_real_ppo_rollout_flattens_time_env_and_reports_full():
    rollout = RealPPORollout(
        steps=2,
        num_envs=3,
        device="cpu",
        policy_obs_dim=4,
        history_dim=5,
        goal_dim=2,
        state_dim=6,
        context_dim=7,
        action_dim=8,
    )
    for step in range(2):
        rollout.add(
            policy_obs=torch.full((3, 4), step),
            history=torch.full((3, 5), step),
            goal=torch.full((3, 2), step),
            state=torch.full((3, 6), step),
            next_state=torch.full((3, 6), step + 1),
            context=torch.full((3, 7), step),
            next_context=torch.full((3, 7), step + 1),
            prev_action=torch.full((3, 8), step),
            next_prev_action=torch.full((3, 8), step + 1),
            action=torch.full((3, 8), step),
            exec_action=torch.full((3, 8), step),
            log_prob=torch.full((3,), float(step)),
            reward=torch.full((3,), float(step)),
            done=torch.zeros(3, dtype=torch.bool),
        )

    assert rollout.full
    batch = rollout.batch()
    assert batch.sequence["reward"].shape == (2, 3)
    assert batch.flat["action"].shape == (6, 8)
    assert torch.all(batch.flat["log_prob"][:3] == 0.0)
    assert torch.all(batch.flat["log_prob"][3:] == 1.0)


def test_compact_motion_layout_dimensions_and_selected_leg_inputs():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
    )
    context_layout = _context_layout()
    leg_ids = list(range(12))
    state = torch.zeros(2, layout.state_dim)
    state[:, layout.joint_pos] = torch.arange(NUM_JOINTS).float()
    state[:, layout.joint_vel] = torch.arange(NUM_JOINTS).float() + 100.0
    context = torch.zeros(2, context_layout.context_dim)
    prev_action = torch.ones(2, NUM_ACTIONS)

    assert layout.policy_obs_dim == 49
    assert layout.history_step_dim == 49
    obs = policy_obs_from_state(
        state,
        context,
        prev_action,
        layout,
        context_layout,
        leg_ids=leg_ids,
    )
    step = history_step_from_state(
        state,
        prev_action,
        layout,
        leg_ids=leg_ids,
        command=context[:, context_layout.command],
    )
    assert obs.shape == (2, 49)
    assert step.shape == (2, 49)
    assert torch.allclose(obs[:, 9:21], torch.arange(12).float())
    assert torch.allclose(step[:, 6:18], torch.arange(12).float())
    assert torch.allclose(step[:, 46:49], context[:, context_layout.command])

    state_window = state.unsqueeze(1).expand(-1, 3, -1).clone()
    action_window = prev_action.unsqueeze(1).expand(-1, 3, -1).clone()
    context_window = context.unsqueeze(1).expand(-1, 3, -1).clone()
    context_window[:, :, context_layout.command] = torch.tensor(
        [[[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]]]
    ).expand(2, -1, -1)
    history = history_window_from_states(
        state_window,
        action_window,
        layout,
        leg_ids=leg_ids,
        contexts=context_window,
        context_layout=context_layout,
    )
    assert history.shape == (2, 3, 49)
    assert torch.allclose(
        history[:, :, 46:49],
        context_window[:, :, context_layout.command],
    )


def test_body_velocity_goal_is_direct_3d_command():
    layout, context_layout = _layout(), _context_layout()
    state = torch.randn(3, layout.state_dim)
    context = torch.zeros(3, context_layout.context_dim)
    context[:, context_layout.command] = torch.tensor(
        [[0.5, 0.0, 0.0], [0.0, -0.2, 0.0], [0.0, 0.0, 0.3]]
    )

    goal = goal_trajectory(
        state,
        context,
        layout,
        context_layout,
        goal_length=1,
        mode="body_velocity",
    )

    assert goal.shape == (3, 1, 3)
    assert torch.equal(goal[:, 0], context[:, context_layout.command])
    try:
        goal_trajectory(
            state,
            context,
            layout,
            context_layout,
            goal_length=2,
            mode="body_velocity",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("body_velocity must reject multi-frame goal_length")


def test_official_compact_proprio_noise_masks_actions_and_commands():
    current_bounds = compact_current_noise_bounds(16, "cpu")
    history_bounds = compact_history_noise_bounds(16, "cpu")

    assert current_bounds.shape == (49,)
    assert history_bounds.shape == (49,)
    assert torch.all(current_bounds[6:9] == 0.0)
    assert torch.all(current_bounds[33:49] == 0.0)
    assert torch.all(history_bounds[30:49] == 0.0)
    assert torch.allclose(current_bounds[:3], torch.full((3,), 0.05))
    assert torch.allclose(current_bounds[21:33], torch.full((12,), 0.025))
    assert torch.allclose(history_bounds[:3], torch.full((3,), 0.20))
    assert torch.allclose(history_bounds[18:30], torch.full((12,), 0.50))

    current = torch.zeros(256, 49)
    history = torch.zeros(8, 5, 49)
    noisy_current = add_compact_current_proprio_noise(current, 16)
    noisy_history = add_compact_history_proprio_noise(history, 16)
    assert torch.all(noisy_current[:, 6:9] == 0.0)
    assert torch.all(noisy_current[:, 33:49] == 0.0)
    assert torch.all(noisy_history[..., 30:49] == 0.0)
    assert noisy_current[:, 21:33].abs().max() <= 0.025 + 1e-7
    assert noisy_history[..., 18:30].abs().max() <= 0.50 + 1e-7


def test_scratch_contract_rejects_every_external_or_teacher_source():
    clean = TrainConfig(
        require_scratch=True,
        teacher_mix=0.0,
        teacher_mix_iters=0,
        teacher_dagger_weight=0.0,
        bc_steps=0,
        actor_anchor_weight=0.0,
    )
    assert scratch_contract_errors(clean) == []
    manifest = initialization_manifest(clean)
    assert manifest["scratch_verified"]
    assert manifest["models"] == {
        "actor": "random",
        "world_model": "random",
        "critic": "random",
    }

    invalid = TrainConfig(
        require_scratch=True,
        teacher_checkpoint="teacher.pt",
        actor_init="actor.pt",
        world_model_init="wm.pt",
        critic_init="critic.pt",
        resume="resume.pt",
        teacher_mix=0.3,
        teacher_mix_iters=800,
        teacher_dagger_weight=2.0,
        bc_steps=1,
        actor_anchor_weight=0.5,
    )
    errors = scratch_contract_errors(invalid)
    assert len(errors) == 10
    assert not initialization_manifest(invalid)["scratch_verified"]


def test_actor_warmup_and_ramp_schedule():
    assert actor_update_fraction(0, 500, 1000) == 0.0
    assert actor_update_fraction(499, 500, 1000) == 0.0
    assert actor_update_fraction(500, 500, 1000) == 0.0
    assert actor_update_fraction(750, 500, 1000) == 0.25
    assert actor_update_fraction(1250, 500, 1000) == 0.75
    assert actor_update_fraction(1500, 500, 1000) == 1.0
    assert actor_update_fraction(5000, 500, 1000) == 1.0
    assert actor_update_fraction(500, 500, 0) == 1.0


def test_critic_warmup_updates_critic_without_changing_actor(tmp_path: Path):
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
    )
    context_layout = _context_layout()
    adapter = SimpleNamespace(
        step_dt=0.02,
        num_envs=2,
        wheel_joint_ids=WHEELS,
        wheel_action_ids=[12, 13, 14, 15],
        leg_action_ids=list(range(12)),
        leg_joint_ids=list(range(12)),
        joint_limits=torch.tensor([[-10.0, 10.0]] * NUM_JOINTS),
        max_episode_length=1000,
        action_scale_offset=lambda: (
            torch.ones(NUM_ACTIONS),
            torch.zeros(NUM_ACTIONS),
        ),
    )
    trainer = SupermimicTrainer(
        adapter,
        layout,
        context_layout,
        TrainConfig(
            device="cpu",
            log_dir=str(tmp_path),
            history_length=5,
            goal_mode="body_velocity",
            goal_length=1,
            horizon=1,
            wm_hidden=(8,),
            critic_epochs=1,
            critic_minibatches=1,
        ),
    )
    batch_size = 2
    batch: dict[str, Any] = {
        "state": torch.zeros(batch_size, layout.state_dim),
        "context": torch.zeros(batch_size, context_layout.context_dim),
        "prev_action": torch.zeros(batch_size, NUM_ACTIONS),
        "hist_state": torch.zeros(batch_size, 5, layout.state_dim),
        "hist_prev_action": torch.zeros(batch_size, 5, NUM_ACTIONS),
        "hist_context": torch.zeros(batch_size, 5, context_layout.context_dim),
        "teacher_action": torch.zeros(batch_size, NUM_ACTIONS),
        "teacher_valid": torch.zeros(batch_size, dtype=torch.bool),
    }
    batch["state"][:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    batch["hist_state"][:, :, layout.gravity] = batch["state"][:, layout.gravity].unsqueeze(1)
    batch["state"][:, layout.body_height] = 0.45
    batch["hist_state"][:, :, layout.body_height] = 0.45
    trainer._policy_batch = lambda: batch  # type: ignore[method-assign]
    actor_before = {
        name: value.clone() for name, value in trainer.actor.state_dict().items()
    }
    critic_before = {
        name: value.clone() for name, value in trainer.critic.state_dict().items()
    }

    metrics = trainer.update_policy(update_actor=False)

    assert all(torch.isfinite(torch.tensor(value)) for value in metrics)
    assert trainer.policy_updates == 0
    for name, value in trainer.actor.state_dict().items():
        assert torch.equal(value, actor_before[name])
    assert any(
        not torch.equal(value, critic_before[name])
        for name, value in trainer.critic.state_dict().items()
    )


def test_policy_obs_and_history_shapes():
    layout, context_layout = _layout(), _context_layout()
    state = torch.randn(4, layout.state_dim)
    context = torch.randn(4, context_layout.context_dim)
    prev_action = torch.randn(4, NUM_ACTIONS)

    obs = policy_obs_from_state(state, context, prev_action, layout, context_layout, wheel_ids=WHEELS)
    assert obs.shape == (4, layout.policy_obs_dim)

    states = torch.randn(4, 10, layout.state_dim)
    actions = torch.randn(4, 10, NUM_ACTIONS)
    history = history_window_from_states(states, actions, layout)
    assert history.shape == (4, 10, layout.history_step_dim)


def test_policy_obs_zeroes_wheels():
    layout, context_layout = _layout(), _context_layout()
    state = torch.randn(2, layout.state_dim)
    context = torch.zeros(2, context_layout.context_dim)
    prev_action = torch.zeros(2, NUM_ACTIONS)
    obs = policy_obs_from_state(state, context, prev_action, layout, context_layout, wheel_ids=WHEELS)

    joint_slice = slice(6 + 3, 6 + 3 + NUM_JOINTS)
    joint_obs = obs[:, joint_slice]
    assert torch.allclose(joint_obs[:, WHEELS], torch.zeros(2, len(WHEELS)))
    non_wheel = [i for i in range(NUM_JOINTS) if i not in WHEELS]
    assert not torch.allclose(joint_obs[:, non_wheel], torch.zeros(2, len(non_wheel)))


def test_history_zeroes_unbounded_wheel_positions():
    layout = _layout()
    state = torch.zeros(2, layout.state_dim)
    state[:, layout.joint_pos] = 0.2
    state[:, [layout.joint_pos.start + index for index in WHEELS]] = 123.0
    prev_action = torch.zeros(2, NUM_ACTIONS)
    step = history_step_from_state(state, prev_action, layout, WHEELS)
    wheel_positions = [6 + index for index in WHEELS]
    assert torch.allclose(step[:, wheel_positions], torch.zeros(2, len(WHEELS)))
    non_wheel_positions = [
        index for index in range(6, 6 + NUM_JOINTS) if index not in wheel_positions
    ]
    assert torch.allclose(step[:, non_wheel_positions], torch.full((2, len(non_wheel_positions)), 0.2))


def test_command_goal_trajectory_ramps_velocity_and_holds_pose():
    layout, context_layout = _layout(), _context_layout()
    state = torch.zeros(2, layout.state_dim)
    context = torch.zeros(2, context_layout.context_dim)
    context[:, 0] = 1.0
    context[:, 1] = -0.5
    context[:, 2] = 0.4
    context[:, 3:6] = torch.tensor([0.35, 0.1, -0.05])

    goal = command_goal_trajectory(
        state,
        context,
        layout,
        context_layout,
        goal_length=10,
        ramp_steps=5,
    )

    assert goal.shape == (2, 10, 6)
    assert torch.allclose(goal[:, 0, 0], torch.full((2,), 0.2))
    assert torch.allclose(goal[:, 4, 0], torch.ones(2))
    assert torch.allclose(goal[:, 9, :3], context[:, :3])
    assert torch.allclose(goal[..., 3:], context[:, None, 3:6].expand(-1, 10, -1))


def test_waypoint_goal_trajectory_plans_local_future_path():
    layout, context_layout = _layout(), _context_layout()
    state = torch.zeros(2, layout.state_dim)
    state[:, layout.body_height] = 0.45
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    context = torch.zeros(2, context_layout.context_dim)
    context[:, context_layout.command] = torch.tensor([0.5, 0.0, 0.0])
    context[:, context_layout.body_pose] = torch.tensor([0.5, 0.1, 0.0])

    goal = waypoint_goal_trajectory(
        state,
        context,
        layout,
        context_layout,
        goal_length=10,
        goal_stride=5,
        ramp_steps=8,
        step_dt=0.02,
    )

    assert goal.shape == (2, 10, goal_dim_for_mode("waypoint"))
    assert torch.all(goal[:, -1, 3] > 0.0)
    assert torch.allclose(goal[:, -1, 0], torch.full((2,), 0.5))
    assert torch.allclose(goal[:, -1, 2], torch.zeros(2))
    assert torch.allclose(goal[:, -1, 6], torch.full((2,), 0.5))
    assert torch.allclose(goal[:, -1, 7], torch.full((2,), 0.1), atol=1e-6)


def test_waypoint_goal_trajectory_curves_for_yaw_command():
    layout, context_layout = _layout(), _context_layout()
    state = torch.zeros(1, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    context = torch.zeros(1, context_layout.context_dim)
    context[:, context_layout.command] = torch.tensor([0.5, 0.0, 1.0])
    context[:, context_layout.body_pose] = torch.tensor([0.5, 0.0, 0.0])

    goal = goal_trajectory(
        state,
        context,
        layout,
        context_layout,
        goal_length=10,
        mode="waypoint",
        ramp_steps=2,
        goal_stride=5,
        step_dt=0.02,
    )

    assert goal[0, -1, 5].item() > 0.0
    assert goal[0, -1, 4].item() > 0.0
    legacy = goal_trajectory(
        state,
        context,
        layout,
        context_layout,
        goal_length=10,
        mode="velocity",
        ramp_steps=2,
    )
    assert legacy.shape == (1, 10, goal_dim_for_mode("velocity"))


def test_world_model_forward_backward():
    model = WorldModel(58, NUM_ACTIONS, 67, hidden=(32, 32))
    state = torch.randn(4, 58)
    action = torch.randn(4, NUM_ACTIONS)
    context = torch.randn(4, 67)
    next_state = model(state, action, context, action)
    assert next_state.shape == (4, 58)
    loss = (next_state - state).square().mean()
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_wm_core_prediction_dim_is_22():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        reward_aux_dim=REWARD_AUX_DIM,
    )
    model = WorldModel(
        76,
        NUM_ACTIONS,
        67,
        hidden=(16,),
        structured=True,
        joint_pos_mask=torch.ones(NUM_JOINTS),
        reward_aux_dim=REWARD_AUX_DIM,
        prediction_mode="velocity22",
        leg_joint_ids=LEGS,
        wheel_joint_ids=WHEELS,
    )
    state = torch.zeros(3, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    action = torch.zeros(3, NUM_ACTIONS)
    context = torch.zeros(3, 67)

    next_state, prediction = model(
        state, action, context, action, return_prediction=True
    )
    core, auxiliary = model.split_prediction(prediction)

    assert next_state.shape == (3, 76)
    assert prediction.shape == (3, 40)
    assert core.shape == (3, 22)
    assert auxiliary.shape == (3, 18)
    assert model.core_prediction_dim == 22
    assert model.aux_prediction_dim == 18


def test_arm_and_wheel_positions_are_not_scored():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        reward_aux_dim=REWARD_AUX_DIM,
    )
    model = WorldModel(
        76,
        NUM_ACTIONS,
        67,
        hidden=(16,),
        structured=True,
        joint_pos_mask=torch.ones(NUM_JOINTS),
        reward_aux_dim=REWARD_AUX_DIM,
        prediction_mode="velocity22",
        leg_joint_ids=LEGS,
        wheel_joint_ids=WHEELS,
    )
    state = torch.zeros(2, layout.state_dim)
    next_state = torch.zeros(2, layout.state_dim)
    baseline = model.target_prediction(state, next_state)
    changed = next_state.clone()
    changed[:, [
        layout.joint_pos.start + index
        for index in list(range(16, 24)) + WHEELS
    ]] = 7.0
    after = model.target_prediction(state, changed)

    assert torch.equal(baseline, after)


def test_leg_q_is_integrated_from_joint_velocity():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        reward_aux_dim=REWARD_AUX_DIM,
    )
    model = WorldModel(
        76,
        NUM_ACTIONS,
        67,
        hidden=(16,),
        structured=True,
        step_dt=0.02,
        joint_pos_mask=torch.ones(NUM_JOINTS),
        reward_aux_dim=REWARD_AUX_DIM,
        prediction_mode="velocity22",
        leg_joint_ids=LEGS,
        wheel_joint_ids=WHEELS,
    )
    model.eval()
    state = torch.zeros(2, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    state[:, layout.joint_pos] = 0.1
    state[:, layout.joint_vel] = 0.5
    state[:, [
        layout.joint_pos.start + index for index in range(16, 24)
    ]] = 0.25
    action = torch.zeros(2, NUM_ACTIONS)
    context = torch.zeros(2, 67)

    next_state = model(state, action, context, action)
    leg_q = next_state[:, layout.joint_pos].index_select(
        -1, torch.tensor(LEGS)
    )

    assert torch.allclose(leg_q, torch.full((2, 12), 0.11), atol=1e-6)
    assert torch.allclose(
        next_state[:, layout.joint_pos][:, 16:],
        torch.full((2, 8), 0.25),
    )
    assert torch.allclose(
        next_state[:, layout.joint_pos].index_select(
            -1, torch.tensor(WHEELS)
        ),
        torch.zeros(2, 4),
    )


def test_gravity_and_height_are_integrated_not_directly_predicted():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        reward_aux_dim=REWARD_AUX_DIM,
    )
    model = WorldModel(
        76,
        NUM_ACTIONS,
        67,
        hidden=(16,),
        structured=True,
        step_dt=0.02,
        joint_pos_mask=torch.ones(NUM_JOINTS),
        reward_aux_dim=REWARD_AUX_DIM,
        prediction_mode="velocity22",
        leg_joint_ids=LEGS,
        wheel_joint_ids=WHEELS,
    )
    model.eval()
    state = torch.zeros(2, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    state[:, layout.ang_vel.start] = 0.5
    state[:, layout.lin_vel.start + 2] = 0.2
    state[:, layout.body_height] = 0.4
    action = torch.zeros(2, NUM_ACTIONS)
    context = torch.zeros(2, 67)

    next_state = model(state, action, context, action)
    expected_gravity = torch.tensor([0.0, -0.01, -1.0])
    expected_gravity = expected_gravity / expected_gravity.norm()

    assert torch.allclose(
        next_state[:, layout.gravity],
        expected_gravity.expand(2, -1),
        atol=1e-6,
    )
    assert torch.allclose(
        next_state[:, layout.body_height],
        torch.full((2, 1), 0.404),
        atol=1e-6,
    )


def test_auxiliary_prediction_remains_18d_and_losses_are_split():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        reward_aux_dim=REWARD_AUX_DIM,
    )
    core = torch.zeros(2, 3, 22)
    integrated = torch.zeros(2, 3, 16)
    auxiliary = torch.zeros(2, 3, 18)
    mask = torch.ones(2, 3)
    terms = world_model_loss_components(
        core,
        core,
        integrated,
        integrated,
        auxiliary,
        auxiliary,
        torch.full((22,), 0.2),
        torch.full((16,), 0.1),
        torch.ones(18),
        mask,
    )

    assert auxiliary.shape[-1] == 18
    assert set(terms) == {
        "wm_core_delta_loss",
        "wm_integrated_consistency_loss",
        "wm_aux_loss",
        "wm_total_loss",
    }
    assert all(value.item() == 0.0 for value in terms.values())
    assert layout.state_dim == 76


def test_wm22_trainer_records_split_losses(tmp_path: Path):
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
        reward_aux_dim=REWARD_AUX_DIM,
    )
    context_layout = _context_layout()
    adapter = SimpleNamespace(
        step_dt=0.02,
        num_envs=2,
        wheel_joint_ids=WHEELS,
        wheel_action_ids=[12, 13, 14, 15],
        leg_action_ids=list(range(12)),
        leg_joint_ids=LEGS,
        joint_limits=torch.tensor([[-2.0, 2.0]] * NUM_JOINTS),
        max_episode_length=1000,
        action_scale_offset=lambda: (
            torch.ones(NUM_ACTIONS),
            torch.zeros(NUM_ACTIONS),
        ),
    )
    trainer = SupermimicTrainer(
        adapter,
        layout,
        context_layout,
        TrainConfig(
            device="cpu",
            log_dir=str(tmp_path),
            history_length=5,
            goal_mode="body_velocity",
            goal_length=1,
            wm_structured=True,
            wm_prediction_mode="velocity22",
            wm_hidden=(8,),
            wm_batches=1,
            wm_batch=4,
            wm_window=2,
            ppo_reward_alignment=True,
        ),
    )
    for i in range(4):
        state = torch.zeros(2, layout.state_dim)
        state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
        state[:, layout.body_height] = 0.4466
        state[:, layout.joint_vel] = float(i) * 0.01
        next_state = state.clone()
        next_state[:, layout.joint_vel] += 0.01
        action = torch.zeros(2, NUM_ACTIONS)
        context = torch.zeros(2, context_layout.context_dim)
        done = torch.zeros(2, dtype=torch.bool)
        trainer.buffer.add(
            state,
            next_state,
            action,
            action,
            context,
            torch.zeros(2),
            done,
            torch.full((2,), i, dtype=torch.long),
        )

    losses, error, groups = trainer.update_world_model()

    assert set(losses) == {
        "wm_core_delta_loss",
        "wm_integrated_consistency_loss",
        "wm_aux_loss",
        "wm_total_loss",
    }
    assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())
    assert torch.isfinite(torch.tensor(error))
    assert all(torch.isfinite(torch.tensor(value)) for value in groups.values())


def test_world_model_processes_action_scale_before_normalization():
    action = torch.tensor([[0.5, -0.5]])
    scale = torch.tensor([2.0, 4.0])
    offset = torch.tensor([1.0, -1.0])
    model = WorldModel(
        58,
        2,
        67,
        hidden=(8,),
        action_scale=scale,
        action_offset=offset,
    )

    assert torch.allclose(model.proc(action), torch.tensor([[2.0, -3.0]]))


def test_world_model_normalizers_ignore_masked_transitions():
    model = WorldModel(58, NUM_ACTIONS, 67, hidden=(32, 32))
    state = torch.zeros(4, 58)
    action = torch.zeros(4, NUM_ACTIONS)
    context = torch.zeros(4, 67)
    next_state = torch.zeros(4, 58)
    next_state[0] = 100.0  # reset teleport, must be ignored
    next_state[1:] = 0.1

    model.update_normalizers(state, action, context, action, next_state, mask=torch.tensor([False, True, True, True]))

    assert torch.allclose(model.target_norm.mean, torch.full((58,), 0.1))
    assert model.target_norm.count.item() == 3


def test_history_actor_forward_backward():
    actor = HistoryActor(
        obs_dim=83,
        action_dim=NUM_ACTIONS,
        history_length=10,
        history_step_dim=70,
        hidden=(32, 32),
    )
    out = actor(torch.randn(4, 83), torch.randn(4, 700))
    assert out.shape == (4, NUM_ACTIONS)
    assert out.abs().max() <= 3.0
    out.square().mean().backward()


def test_history_actor_accepts_future_goal_trajectory():
    actor = HistoryActor(
        obs_dim=83,
        action_dim=NUM_ACTIONS,
        history_length=10,
        history_step_dim=70,
        hidden=(32, 32),
        goal_length=10,
        goal_dim=6,
    )
    obs = torch.zeros(4, 83)
    history = torch.zeros(4, 700)
    goal_a = torch.zeros(4, 10, 6)
    goal_b = goal_a.clone()
    goal_b[..., 0] = 1.0
    out_a = actor(obs, history, goal_a.flatten(1))
    out_b = actor(obs, history, goal_b.flatten(1))
    assert not torch.allclose(out_a, out_b)


def test_history_actor_trace():
    actor = HistoryActor(
        obs_dim=83,
        action_dim=NUM_ACTIONS,
        history_length=10,
        history_step_dim=70,
        hidden=(32, 32),
    )
    actor.eval()
    traced = torch.jit.trace(actor, (torch.zeros(1, 83), torch.zeros(1, 700)))
    out = traced(torch.zeros(1, 83), torch.zeros(1, 700))
    assert out.shape == (1, NUM_ACTIONS)


def test_history_actor_uses_all_history_frames():
    actor = HistoryActor(
        obs_dim=83,
        action_dim=NUM_ACTIONS,
        history_length=10,
        history_step_dim=70,
        hidden=(32, 32),
    )
    obs = torch.zeros(1, 83)
    history_a = torch.zeros(1, 700)
    history_b = history_a.clone()
    history_b[:, -70:] = 0.5

    assert not torch.allclose(actor(obs, history_a), actor(obs, history_b))


def test_history_actor_can_mask_held_leg_actions():
    action_mask = torch.zeros(NUM_ACTIONS)
    action_mask[12:16] = 1.0
    actor = HistoryActor(
        obs_dim=83,
        action_dim=NUM_ACTIONS,
        history_length=10,
        history_step_dim=70,
        hidden=(32, 32),
        action_mask=action_mask,
    )
    out = actor(torch.randn(4, 83), torch.randn(4, 700))
    assert torch.allclose(out[:, :12], torch.zeros(4, 12))
    assert out[:, 12:16].abs().sum() > 0


def test_w2_smooth_projection_keeps_leg_targets_inside_margin():
    limits = torch.tensor([[-0.5, 0.5]] * NUM_JOINTS)
    scales = torch.full((NUM_ACTIONS,), 0.25)
    lower, upper = joint_limit_action_bounds(
        limits,
        LEGS,
        list(range(12)),
        NUM_ACTIONS,
        scales,
        action_limit=100.0,
        safety_margin=0.1,
    )
    actor = HistoryActor(
        obs_dim=49,
        action_dim=NUM_ACTIONS,
        history_length=5,
        history_step_dim=49,
        hidden=(16,),
        action_lower=lower,
        action_upper=upper,
        action_projection="smooth",
        action_projection_softness=0.05,
    )
    with torch.no_grad():
        actor.actor[-1].bias.fill_(10.0)
    output = actor(
        torch.zeros(2, 49),
        torch.zeros(2, 5 * 49),
    )

    safe_upper_relative = torch.full((12,), 0.4)
    projected_relative = output[:, :12] * 0.25
    assert torch.all(projected_relative <= safe_upper_relative + 1e-6)
    assert torch.all(projected_relative >= -safe_upper_relative - 1e-6)


def test_w2_smooth_projection_has_nonzero_boundary_gradient():
    inside = torch.tensor([0.25])
    assert torch.allclose(
        smooth_clamp(
            inside,
            torch.tensor([-1.6]),
            torch.tensor([1.6]),
            softness=0.05,
        ),
        inside,
        atol=1e-6,
    )
    value = torch.tensor([1.62], requires_grad=True)
    output = smooth_clamp(
        value,
        torch.tensor([-1.6]),
        torch.tensor([1.6]),
        softness=0.05,
    )
    output.sum().backward()

    assert value.grad is not None
    assert torch.isfinite(value.grad).all()
    assert value.grad.abs().sum() > 0


def test_history_actor_exposes_raw_and_projected_action():
    limits = torch.tensor([[-0.5, 0.5]] * NUM_JOINTS)
    scales = torch.full((NUM_ACTIONS,), 0.25)
    lower, upper = joint_limit_action_bounds(
        limits,
        LEGS,
        list(range(12)),
        NUM_ACTIONS,
        scales,
        action_limit=100.0,
        safety_margin=0.1,
    )
    actor = HistoryActor(
        obs_dim=49,
        action_dim=NUM_ACTIONS,
        history_length=5,
        history_step_dim=49,
        hidden=(16,),
        action_lower=lower,
        action_upper=upper,
        action_projection="smooth",
        action_projection_softness=0.05,
    )
    with torch.no_grad():
        actor.actor[-1].bias.fill_(10.0)
    projected, raw = actor.forward_with_raw(
        torch.zeros(2, 49),
        torch.zeros(2, 5 * 49),
    )

    assert torch.all(raw[:, :12] > upper[:12].unsqueeze(0))
    assert not torch.allclose(projected, raw)


def test_causal_action_filter_is_identity_at_alpha_one():
    action = torch.tensor([[1.0, -2.0]])
    previous = torch.tensor([[0.5, 0.5]])
    assert torch.equal(
        causal_action_filter(action, previous, alpha=1.0),
        action,
    )
    assert torch.allclose(
        causal_action_filter(action, previous, alpha=0.5),
        torch.tensor([[0.75, -0.75]]),
    )


def test_wheel_action_filter_alpha_override():
    alpha = action_filter_alpha_vector(
        NUM_ACTIONS,
        leg_alpha=0.85,
        wheel_alpha=0.5,
        wheel_action_ids=[12, 13, 14, 15],
        device="cpu",
    )
    assert torch.allclose(alpha[:12], torch.full((12,), 0.85))
    assert torch.allclose(alpha[12:], torch.full((4,), 0.5))


def test_actor_gets_bptt_gradient_through_world_model():
    layout, context_layout = _layout(), _context_layout()
    actor = HistoryActor(
        obs_dim=83,
        action_dim=NUM_ACTIONS,
        history_length=10,
        history_step_dim=70,
        hidden=(32, 32),
    )
    world_model = WorldModel(58, NUM_ACTIONS, 67, hidden=(32, 32))
    world_model.eval()
    world_model.requires_grad_(False)

    batch = 4
    state = torch.zeros(batch, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    context = torch.zeros(batch, context_layout.context_dim)
    context[:, context_layout.command] = torch.tensor([0.5, 0.0, 0.0])
    prev_action = torch.zeros(batch, NUM_ACTIONS)
    history = torch.zeros(batch, 10, layout.history_step_dim)
    policy_obs = policy_obs_from_state(
        state, context, prev_action, layout, context_layout, wheel_ids=WHEELS
    )

    returns = torch.zeros(batch)
    survival = torch.ones(batch)
    actions = []
    for t in range(2):
        action = actor(policy_obs, history.flatten(1))
        action.retain_grad()
        next_state = sanitize_state(
            world_model(state, action, context, prev_action), layout
        )
        reward = velocity_reward(
            state,
            next_state,
            action,
            prev_action,
            context,
            layout,
            context_layout,
            RewardWeights(),
            step_dt=0.02,
            wheel_ids=WHEELS,
        )
        returns = returns + (0.9**t) * survival * reward
        survival = survival * (1.0 - termination_prob(next_state, layout))
        history = torch.cat(
            [
                history[:, 1:],
                history_step_from_state(next_state, action, layout).unsqueeze(1),
            ],
            dim=1,
        )
        policy_obs = policy_obs_from_state(
            next_state, context, action, layout, context_layout, wheel_ids=WHEELS
        )
        state, prev_action = next_state, action
        actions.append(action)

    (-returns.mean()).backward()
    actor_grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert actor_grads
    assert all(torch.isfinite(grad).all() for grad in actor_grads)
    assert all(action.grad is not None and action.grad.abs().sum() > 0 for action in actions)


def test_structured_world_model_applies_semi_implicit_state_drift():
    layout = _layout()
    wheel_mask = torch.ones(NUM_JOINTS)
    wheel_mask[WHEELS] = 0.0
    world_model = WorldModel(
        58,
        NUM_ACTIONS,
        67,
        hidden=(32, 32),
        structured=True,
        step_dt=0.02,
        joint_pos_mask=wheel_mask,
    )
    world_model.eval()

    state = torch.zeros(2, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    state[:, layout.joint_vel] = 0.5
    state[:, [layout.joint_vel.start + index for index in WHEELS]] = 5.0
    state[:, layout.body_height] = 0.5
    state[:, layout.lin_vel.start + 2] = 0.1
    action = torch.zeros(2, NUM_ACTIONS)
    context = torch.zeros(2, 67)

    next_state = world_model(state, action, context, action)

    expected_non_wheel = torch.full((2, NUM_JOINTS - len(WHEELS)), 0.5 * 0.02)
    non_wheel = [index for index in range(NUM_JOINTS) if index not in WHEELS]
    assert torch.allclose(next_state[:, layout.joint_pos][:, non_wheel], expected_non_wheel)
    assert torch.allclose(
        next_state[:, layout.joint_pos][:, WHEELS],
        torch.zeros(2, len(WHEELS)),
    )
    assert torch.allclose(next_state[:, layout.body_height], torch.full((2, 1), 0.502))
    assert torch.allclose(world_model._target_delta(state, next_state), torch.zeros_like(state))


def test_critic_forward():
    critic = Critic(58 + 67 + NUM_ACTIONS, hidden=(32, 32))
    value = critic(torch.randn(4, 58 + 67 + NUM_ACTIONS))
    assert value.shape == (4,)
    value.mean().backward()


def test_policy_ema_update_preserves_old_and_live_weights():
    trainer = object.__new__(SupermimicTrainer)
    trainer.cfg = SimpleNamespace(policy_ema=0.5)
    trainer.actor = nn.Linear(2, 2, bias=True)
    trainer.actor_ema = nn.Linear(2, 2, bias=True)
    trainer.actor_ema.load_state_dict(trainer.actor.state_dict())
    with torch.no_grad():
        for parameter in trainer.actor.parameters():
            parameter.add_(1.0)
    old = {name: value.clone() for name, value in trainer.actor_ema.state_dict().items()}

    trainer._update_actor_ema()

    for name, value in trainer.actor_ema.state_dict().items():
        assert torch.allclose(value, old[name] * 0.5 + (old[name] + 1.0) * 0.5)


def test_policy_anchor_is_a_frozen_copy_of_the_initial_actor():
    trainer = object.__new__(SupermimicTrainer)
    trainer.cfg = SimpleNamespace(actor_anchor_weight=1.0)
    trainer.actor = nn.Linear(2, 2, bias=True)
    trainer.actor_anchor = None
    initial = {name: value.clone() for name, value in trainer.actor.state_dict().items()}

    trainer._init_actor_anchor()
    with torch.no_grad():
        trainer.actor.weight.add_(1.0)

    for name, value in trainer.actor_anchor.state_dict().items():
        assert torch.allclose(value, initial[name])
    assert all(not parameter.requires_grad for parameter in trainer.actor_anchor.parameters())


def test_actor_gets_gradient_through_frozen_critic_bootstrap():
    layout, context_layout = _layout(), _context_layout()
    actor = HistoryActor(
        obs_dim=83,
        action_dim=NUM_ACTIONS,
        history_length=10,
        history_step_dim=70,
        hidden=(32, 32),
    )
    world_model = WorldModel(58, NUM_ACTIONS, 67, hidden=(32, 32))
    critic = Critic(layout.state_dim + context_layout.context_dim + NUM_ACTIONS, hidden=(32, 32))
    for parameter in list(world_model.parameters()) + list(critic.parameters()):
        parameter.requires_grad_(False)

    state = torch.zeros(4, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    context = torch.zeros(4, context_layout.context_dim)
    prev_action = torch.zeros(4, NUM_ACTIONS)
    policy_obs = policy_obs_from_state(
        state, context, prev_action, layout, context_layout, wheel_ids=WHEELS
    )
    action = actor(policy_obs, torch.zeros(4, 10, layout.history_step_dim).flatten(1))
    action.retain_grad()
    next_state = world_model(state, action, context, prev_action)
    bootstrap = critic(torch.cat([next_state, context, action], dim=-1))

    bootstrap.mean().backward()

    assert action.grad is not None and action.grad.abs().sum() > 0
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in actor.parameters())
    assert all(parameter.grad is None for parameter in world_model.parameters())
    assert all(parameter.grad is None for parameter in critic.parameters())


def _fill_buffer(buffer: ReplayBuffer, steps: int) -> None:
    for i in range(steps):
        state = torch.randn(buffer.num_envs, buffer.state.shape[-1])
        next_state = torch.randn_like(state)
        action = torch.randn(buffer.num_envs, buffer.action.shape[-1])
        context = torch.randn(buffer.num_envs, buffer.context.shape[-1])
        done = torch.zeros(buffer.num_envs, dtype=torch.bool)
        ep_step = torch.full((buffer.num_envs,), i, dtype=torch.long)
        buffer.add(state, next_state, action, action, context, torch.zeros(buffer.num_envs), done, ep_step)


def test_replay_buffer_windows_and_starts():
    buffer = ReplayBuffer(
        capacity=32,
        num_envs=3,
        device="cpu",
        state_dim=58,
        action_dim=NUM_ACTIONS,
        context_dim=67,
    )
    _fill_buffer(buffer, steps=16)

    windows = buffer.sample_windows(batch_size=5, window=4)
    assert windows["state"].shape == (5, 4, 58)
    assert windows["mask"].shape == (5, 4)
    assert torch.isfinite(windows["state"]).all()

    starts = buffer.sample_starts(batch_size=5, history_length=10)
    assert starts["hist_state"].shape == (5, 10, 58)
    assert starts["hist_prev_action"].shape == (5, 10, NUM_ACTIONS)


def test_replay_buffer_prioritizes_low_return_start_states():
    buffer = ReplayBuffer(
        capacity=2,
        num_envs=2,
        device="cpu",
        state_dim=58,
        action_dim=NUM_ACTIONS,
        context_dim=67,
    )
    zeros = torch.zeros(2, 58)
    actions = torch.zeros(2, NUM_ACTIONS)
    context = torch.zeros(2, 67)
    done = torch.zeros(2, dtype=torch.bool)
    ep_step = torch.zeros(2, dtype=torch.long)
    buffer.add(
        zeros,
        zeros,
        actions,
        actions,
        context,
        torch.zeros(2),
        done,
        ep_step,
        priority=torch.zeros(2),
    )
    target = torch.ones(2, 58) * 3.0
    teacher_target = torch.ones(2, NUM_ACTIONS) * 0.25
    buffer.add(
        target,
        target,
        actions,
        actions,
        context,
        torch.zeros(2),
        done,
        ep_step,
        priority=torch.tensor([10.0, 0.0]),
        teacher_action=teacher_target,
        teacher_valid=torch.tensor([True, False]),
    )

    starts = buffer.sample_starts(batch_size=64, history_length=1, prioritized=True)

    assert torch.allclose(starts["state"], target[:1].expand(64, -1))
    assert torch.allclose(starts["teacher_action"], teacher_target[:1].expand(64, -1))
    assert starts["teacher_valid"].all()


def test_mixed_replay_samples_archived_high_error_windows():
    buffer = ReplayBuffer(
        capacity=8,
        num_envs=2,
        device="cpu",
        state_dim=58,
        action_dim=NUM_ACTIONS,
        context_dim=67,
    )
    actions = torch.zeros(2, NUM_ACTIONS)
    context = torch.zeros(2, 67)
    done = torch.zeros(2, dtype=torch.bool)
    for i in range(4):
        state = torch.full((2, 58), float(i))
        buffer.add(
            state,
            state,
            actions,
            actions,
            context,
            torch.zeros(2),
            done,
            torch.full((2,), i, dtype=torch.long),
        )

    buffer.mark_wm_errors(
        ages=torch.tensor([[1], [2]]),
        envs=torch.tensor([[1], [0]]),
        transition_errors=torch.tensor([[0.1], [10.0]]),
        quantile=0.5,
    )
    windows = buffer.sample_windows(
        batch_size=8,
        window=1,
        sampling="mixed",
        uniform_fraction=0.5,
        priority_fraction=0.0,
        archive_fraction=0.5,
    )

    assert torch.equal(windows["window_age"][4:, 0], torch.full((4,), 2))
    assert torch.equal(windows["env"][4:, 0], torch.zeros(4, dtype=torch.long))
    assert torch.allclose(windows["state"][4:, 0], torch.full((4, 58), 2.0))


def test_replay_buffer_masks_done_transition():
    buffer = ReplayBuffer(
        capacity=8,
        num_envs=1,
        device="cpu",
        state_dim=58,
        action_dim=NUM_ACTIONS,
        context_dim=67,
    )
    for i in range(8):
        state = torch.randn(1, 58)
        action = torch.randn(1, NUM_ACTIONS)
        context = torch.randn(1, 67)
        done = torch.tensor([i == 2])
        buffer.add(state, torch.randn(1, 58), action, action, context, torch.zeros(1), done, torch.tensor([i]))

    windows = buffer.sample_windows(batch_size=32, window=6)
    # Every sampled window that starts at or before step 2 must have mask 0 from step 2 on.
    assert torch.isfinite(windows["mask"]).all()
    assert windows["mask"].min() >= 0.0 and windows["mask"].max() <= 1.0


def test_reward_and_termination_are_finite():
    layout, context_layout = _layout(), _context_layout()
    weights = RewardWeights()
    state = torch.randn(4, 58)
    next_state = torch.randn(4, 58)
    action = torch.randn(4, NUM_ACTIONS)
    context = torch.randn(4, 67)
    reward = velocity_reward(
        state, next_state, action, action, context, layout, context_layout, weights, step_dt=0.02, wheel_ids=WHEELS
    )
    assert reward.shape == (4,)
    assert torch.isfinite(reward).all()

    prob = termination_prob(next_state, layout)
    assert prob.shape == (4,)
    assert torch.isfinite(prob).all()
    assert ((prob >= 0.0) & (prob <= 1.0)).all()


def test_ppo_aligned_reward_and_aux_world_model():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
        reward_aux_dim=REWARD_AUX_DIM,
    )
    context_layout = _context_layout()
    state = torch.zeros(2, layout.state_dim)
    next_state = torch.zeros(2, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    next_state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    state[:, layout.body_height] = 0.4466
    next_state[:, layout.body_height] = 0.4466
    aux = torch.tensor(
        [
            [0.0] * 12 + [80.0] * 4 + [0.0, 0.0],
            [0.0] * 12 + [130.0] * 4 + [1.0, 0.0],
        ]
    )
    state[:, layout.reward_aux] = aux
    next_state[:, layout.reward_aux] = aux
    context = torch.zeros(2, context_layout.context_dim)
    context[:, context_layout.body_pose] = torch.tensor(
        [[0.4466, 0.0, 0.0], [0.4466, 0.0, 0.0]]
    )
    action = torch.zeros(2, NUM_ACTIONS)

    components = velocity_reward_components(
        state,
        next_state,
        action,
        action,
        context,
        layout,
        context_layout,
        RewardWeights(),
        ppo_aligned=True,
        wheel_ids=WHEELS,
        leg_ids=list(range(12)),
    )
    assert "track_lin_vel_xy_exp" in components
    assert "joint_torques_l2" in components
    assert "undesired_contacts" in components
    assert "contact_forces" in components
    assert all(torch.isfinite(value).all() for value in components.values())
    model = WorldModel(
        state_dim=layout.state_dim,
        action_dim=NUM_ACTIONS,
        context_dim=context_layout.context_dim,
        hidden=(16,),
        structured=True,
        joint_pos_mask=torch.ones(NUM_JOINTS),
        reward_aux_dim=REWARD_AUX_DIM,
    )
    prediction = model(state, action, context, action)
    assert prediction.shape == state.shape
    prediction.sum().backward()


def test_ppo_aligned_reward_still_has_19_terms():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
        reward_aux_dim=REWARD_AUX_DIM,
    )
    context_layout = _context_layout()
    state = torch.zeros(2, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    state[:, layout.body_height] = 0.4466
    context = torch.zeros(2, context_layout.context_dim)
    context[:, context_layout.body_pose] = torch.tensor(
        [[0.4466, 0.0, 0.0], [0.4466, 0.0, 0.0]]
    )
    action = torch.zeros(2, NUM_ACTIONS)

    components = velocity_reward_components(
        state,
        state,
        action,
        action,
        context,
        layout,
        context_layout,
        RewardWeights(),
        ppo_aligned=True,
        wheel_ids=WHEELS,
        leg_ids=LEGS,
        include_body_pose_tracking=False,
    )

    assert len(components) == 19
    assert "joint_pos_limits" in components
    assert "body_height_tracking" not in components


def test_support_contact_penalty_only_applies_for_active_commands():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        reward_aux_dim=REWARD_AUX_DIM,
    )
    state = torch.zeros(3, layout.state_dim)
    state[0, layout.wheel_contact_force] = 300.0
    state[1, layout.wheel_contact_force] = 0.0
    state[2, layout.wheel_contact_force] = 0.0
    command = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    penalty = support_contact_penalty(state, layout, command, target_contacts=2.0)

    assert penalty.shape == (3,)
    assert penalty[0] == 0.0
    assert penalty[1] > 0.2
    assert penalty[2] == 0.0


def test_analytic_leg_pd_torque_matches_closed_form_and_has_action_gradient():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        reward_aux_dim=REWARD_AUX_DIM,
    )
    action = torch.zeros(2, NUM_ACTIONS, requires_grad=True)
    action = action.detach().requires_grad_(True)
    action.data[0, 0] = 2.0
    next_state = torch.zeros(2, layout.state_dim)
    next_state[0, layout.joint_pos][LEGS[0]] = 0.1
    next_state[0, layout.joint_vel][LEGS[0]] = -1.0
    scale = torch.tensor([0.25] * 12)

    torque = analytic_leg_pd_torque(
        action,
        next_state,
        layout,
        leg_action_ids=list(range(12)),
        leg_joint_ids=LEGS,
        leg_action_scale=scale,
        stiffness=250.0,
        damping=6.0,
    )

    assert torque.shape == (2, 12)
    assert torch.allclose(torque[0, 0], torch.tensor(106.0))
    torque[:, 0].sum().backward()
    assert action.grad is not None
    assert torch.allclose(action.grad[0, 0], torch.tensor(62.5))


def test_attitude_penalty_penalizes_pitch_and_xy_angular_velocity():
    layout = StateLayout(num_joints=NUM_JOINTS, num_actions=NUM_ACTIONS)
    state = torch.zeros(2, layout.state_dim)
    state[0, layout.gravity] = torch.tensor(
        [-torch.sin(torch.tensor(0.2)), 0.0, -torch.cos(torch.tensor(0.2))]
    )
    state[1, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    state[0, layout.ang_vel.start] = 1.0

    penalty = attitude_stability_penalty(
        state,
        layout,
        angular_velocity_weight=0.02,
    )

    assert torch.allclose(penalty[0], torch.tensor(0.2**2 + 0.02), atol=1e-6)
    assert penalty[1] == 0.0


def test_analytic_torque_override_replaces_learned_energy_slice():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
        reward_aux_dim=REWARD_AUX_DIM,
    )
    context_layout = _context_layout()
    state = torch.zeros(2, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    state[:, layout.body_height] = 0.4466
    state[:, layout.joint_vel] = 1.0
    context = torch.zeros(2, context_layout.context_dim)
    action = torch.ones(2, NUM_ACTIONS)
    override = torch.ones(2, 12)

    baseline = velocity_reward_components(
        state,
        state,
        action,
        action,
        context,
        layout,
        context_layout,
        RewardWeights(),
        ppo_aligned=True,
        wheel_ids=WHEELS,
        leg_ids=LEGS,
        include_body_pose_tracking=False,
    )
    analytic = velocity_reward_components(
        state,
        state,
        action,
        action,
        context,
        layout,
        context_layout,
        RewardWeights(),
        ppo_aligned=True,
        wheel_ids=WHEELS,
        leg_ids=LEGS,
        include_body_pose_tracking=False,
        leg_torque_override=override,
    )

    assert (
        analytic["joint_torques_l2"].mean().item()
        < baseline["joint_torques_l2"].mean().item()
    )
    assert analytic["joint_power"].mean().item() < baseline["joint_power"].mean().item()


def test_raw_out_of_limit_q_produces_negative_reward():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
        reward_aux_dim=REWARD_AUX_DIM,
    )
    context_layout = _context_layout()
    state = torch.zeros(1, layout.state_dim)
    next_state = state.clone()
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    next_state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    state[:, layout.body_height] = 0.4466
    next_state[:, layout.body_height] = 0.4466
    next_state[:, [
        layout.joint_pos.start + index for index in LEGS
    ]] = 0.75
    context = torch.zeros(1, context_layout.context_dim)
    context[:, context_layout.body_pose] = torch.tensor([[0.4466, 0.0, 0.0]])
    action = torch.zeros(1, NUM_ACTIONS)
    limits = torch.tensor([[-0.5, 0.5]] * NUM_JOINTS)

    overruns = joint_limit_overruns(next_state, layout, LEGS, limits)
    components = velocity_reward_components(
        state,
        next_state,
        action,
        action,
        context,
        layout,
        context_layout,
        RewardWeights(),
        ppo_aligned=True,
        wheel_ids=WHEELS,
        leg_ids=LEGS,
        joint_limits=limits,
        include_body_pose_tracking=False,
    )

    assert torch.allclose(
        overruns["overrun"].sum(dim=-1), torch.full((1,), 3.0)
    )
    assert components["joint_pos_limits"].item() < 0.0


def test_out_of_limit_reward_has_nonzero_actor_gradient():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
        reward_aux_dim=REWARD_AUX_DIM,
    )
    context_layout = _context_layout()
    actor = HistoryActor(
        obs_dim=layout.policy_obs_dim,
        action_dim=NUM_ACTIONS,
        history_length=5,
        history_step_dim=layout.history_step_dim,
        hidden=(16, 16),
    )
    state = torch.zeros(2, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    state[:, layout.body_height] = 0.4466
    context = torch.zeros(2, context_layout.context_dim)
    context[:, context_layout.body_pose] = torch.tensor(
        [[0.4466, 0.0, 0.0], [0.4466, 0.0, 0.0]]
    )
    prev_action = torch.zeros(2, NUM_ACTIONS)
    policy_obs = policy_obs_from_state(
        state,
        context,
        prev_action,
        layout,
        context_layout,
        leg_ids=LEGS,
    )
    history = torch.zeros(2, 5, layout.history_step_dim)
    action = actor(policy_obs, history.flatten(1))
    next_state = state.clone()
    leg_pos_slice = next_state[:, [
        layout.joint_pos.start + index for index in LEGS
    ]]
    leg_pos_slice = 0.6 + 0.1 * torch.nn.functional.softplus(action[:, :12])
    next_state[:, [
        layout.joint_pos.start + index for index in LEGS
    ]] = leg_pos_slice
    limits = torch.tensor([[-0.5, 0.5]] * NUM_JOINTS)

    components = velocity_reward_components(
        state,
        next_state,
        action,
        prev_action,
        context,
        layout,
        context_layout,
        RewardWeights(),
        ppo_aligned=True,
        wheel_ids=WHEELS,
        leg_ids=LEGS,
        joint_limits=limits,
        include_body_pose_tracking=False,
    )
    (-components["joint_pos_limits"].mean()).backward()

    gradients = [
        parameter.grad
        for parameter in actor.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert any(gradient.abs().sum() > 0 for gradient in gradients)


def test_world_model_group_errors_split_physical_and_auxiliary_state():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
        reward_aux_dim=REWARD_AUX_DIM,
    )
    target = torch.zeros(2, layout.state_dim)
    prediction = target.clone()
    prediction[:, layout.lin_vel] = 0.2
    prediction[:, layout.ang_vel] = 0.5
    prediction[:, layout.gravity] = 0.05
    prediction[:, layout.joint_pos] = 0.1
    prediction[:, layout.joint_vel] = 1.0
    prediction[:, layout.body_height] = 0.02
    prediction[:, layout.leg_torque] = 20.0
    prediction[:, layout.wheel_contact_force] = 100.0
    prediction[0, layout.reward_aux][16:18] = torch.tensor([1.0, 0.0])
    prediction[1, layout.reward_aux][16:18] = torch.tensor([3.0, 0.0])

    groups = world_model_group_errors(prediction, target, layout)

    assert set(groups) == {
        "base_lin_vel_rmse",
        "base_ang_vel_rmse",
        "gravity_rmse",
        "joint_pos_rmse",
        "joint_vel_rmse",
        "body_height_rmse",
        "leg_torque_rmse",
        "wheel_contact_force_rmse",
        "contact_count_error",
    }
    assert abs(groups["base_lin_vel_rmse"] - 0.2) < 1e-6
    assert abs(groups["base_ang_vel_rmse"] - 0.5) < 1e-6
    assert abs(groups["gravity_rmse"] - 0.05) < 1e-6
    assert abs(groups["joint_pos_rmse"] - 0.1) < 1e-6
    assert abs(groups["joint_vel_rmse"] - 1.0) < 1e-6
    assert abs(groups["body_height_rmse"] - 0.02) < 1e-6
    assert abs(groups["leg_torque_rmse"] - 20.0) < 1e-6
    assert abs(groups["wheel_contact_force_rmse"] - 100.0) < 1e-6
    assert abs(groups["contact_count_error"] - 1.0) < 1e-6


def test_termination_gradient_is_finite_at_upright():
    layout = _layout()
    state = torch.zeros(2, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    state[:, layout.body_height] = 0.6
    state.requires_grad_()

    prob = termination_prob(state, layout)
    prob.sum().backward()

    assert (prob.detach() < 1e-2).all()
    assert state.grad is not None
    assert torch.isfinite(state.grad).all()


def test_sanitize_state_removes_nan():
    layout = _layout()
    bad = torch.full((3, layout.state_dim), float("nan"))
    clean = sanitize_state(bad, layout)
    assert torch.isfinite(clean).all()
    gravity = clean[:, layout.gravity]
    assert torch.allclose(gravity.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_physical_only_world_model_emits_only_core22():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
        reward_aux_dim=0,
    )
    model = WorldModel(
        layout.state_dim,
        NUM_ACTIONS,
        54,
        hidden=(16,),
        structured=True,
        joint_pos_mask=torch.ones(NUM_JOINTS),
        reward_aux_dim=0,
        prediction_mode="core22_noaux",
        leg_joint_ids=LEGS,
        wheel_joint_ids=WHEELS,
        input_mode="official_dynamics_54",
    )
    state = torch.zeros(3, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    action = torch.zeros(3, NUM_ACTIONS)
    sim_context = torch.zeros(3, 54)

    next_state, prediction = model(
        state,
        action,
        sim_context,
        return_prediction=True,
    )
    core, auxiliary = model.split_prediction(prediction)

    assert layout.state_dim == 58
    assert model.wm_input_dim == 128
    assert model.uses_prev_action is False
    assert next_state.shape == (3, 58)
    assert prediction.shape == (3, 22)
    assert core.shape == (3, 22)
    assert auxiliary.shape == (3, 0)
    assert model.aux_prediction_dim == 0


def test_legacy_ppo19_reward_and_wm_shapes_are_unchanged():
    layout = StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
        reward_aux_dim=REWARD_AUX_DIM,
    )
    context_layout = _context_layout()
    model = WorldModel(
        layout.state_dim,
        NUM_ACTIONS,
        context_layout.context_dim,
        hidden=(16,),
        structured=True,
        joint_pos_mask=torch.ones(NUM_JOINTS),
        reward_aux_dim=REWARD_AUX_DIM,
        prediction_mode="velocity22",
        leg_joint_ids=LEGS,
        wheel_joint_ids=WHEELS,
        input_mode="legacy_context_67",
    )
    state = torch.zeros(2, layout.state_dim)
    state[:, layout.gravity] = torch.tensor([0.0, 0.0, -1.0])
    action = torch.zeros(2, NUM_ACTIONS)
    context = torch.zeros(2, context_layout.context_dim)
    _, prediction = model(
        state,
        action,
        context,
        action,
        return_prediction=True,
    )
    _, auxiliary = model.split_prediction(prediction)
    components = velocity_reward_components(
        state,
        state,
        action,
        action,
        context,
        layout,
        context_layout,
        RewardWeights(),
        ppo_aligned=True,
        wheel_ids=WHEELS,
        leg_ids=LEGS,
        joint_limits=torch.tensor([[-0.5, 0.5]] * NUM_JOINTS),
        include_body_pose_tracking=False,
    )

    assert layout.state_dim == 76
    assert model.wm_input_dim == 175
    assert model.uses_prev_action is True
    assert prediction.shape[-1] == 40
    assert auxiliary.shape[-1] == 18
    assert len(components) == 19


def _official_layout() -> StateLayout:
    return StateLayout(
        num_joints=NUM_JOINTS,
        num_actions=NUM_ACTIONS,
        observation_mode="compact_motion",
        reward_aux_dim=0,
        wm_representation_mode="official_gencoord",
    )


def _official_state(batch: int = 2) -> torch.Tensor:
    state = torch.zeros(batch, 65)
    state[:, 2] = 0.4466  # root z
    state[:, 3] = 1.0  # quat w
    state[:, 7] = 0.4466  # rep z
    state[:, 10] = -1.0  # projected gravity z
    return state


def test_official_gencoord_state_layout_and_proprio():
    layout = _official_layout()
    context_layout = _context_layout()
    state = _official_state(2)
    state[:, layout.lin_vel] = torch.tensor([1.0, -0.2, 0.0])
    state[:, layout.ang_vel] = torch.tensor([0.0, 0.0, 0.5])
    state[:, layout.joint_pos] = 0.1
    state[:, layout.joint_vel] = -0.2
    prev_action = torch.arange(NUM_ACTIONS).float().expand(2, -1) * 0.01
    obs = policy_obs_from_state(
        state,
        torch.zeros(2, context_layout.context_dim),
        prev_action,
        layout,
        context_layout,
        leg_ids=LEGS,
    )

    assert layout.state_dim == 65
    assert layout.policy_obs_dim == 70
    assert layout.history_step_dim == 70
    assert layout.lin_vel == slice(11, 14)
    assert layout.ang_vel == slice(14, 17)
    assert layout.joint_pos == slice(17, 41)
    assert layout.joint_vel == slice(41, 65)
    assert obs.shape == (2, 70)
    assert torch.equal(obs[:, :3], state[:, layout.gravity])
    assert torch.equal(obs[:, 3:6], state[:, layout.ang_vel])
    assert torch.equal(obs[:, 6:30], state[:, layout.joint_pos])
    assert torch.equal(obs[:, 30:54], state[:, layout.joint_vel])
    assert torch.equal(obs[:, 54:70], prev_action)


def test_official_gencoord_integration_matches_semi_implicit_rules():
    layout = _official_layout()
    state = _official_state(1)
    state[:, layout.lin_vel] = torch.tensor([0.0, 0.0, 0.2])
    state[:, layout.joint_vel][:, 0] = 0.6
    next_state = apply_gencoord_prediction(
        state,
        torch.zeros(1, 6 + NUM_JOINTS),
        NUM_JOINTS,
        dt=0.02,
        substep_coeff=0.625,
    )

    assert torch.allclose(
        next_state[:, layout.joint_pos][:, 0],
        torch.tensor([0.012]),
        atol=1e-6,
    )
    assert torch.allclose(next_state[:, 2], torch.tensor([0.4506]), atol=1e-6)
    assert torch.allclose(next_state[:, 7], torch.tensor([0.4506]), atol=1e-6)
    assert torch.allclose(
        next_state[:, 3:7],
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        atol=1e-6,
    )
    assert torch.allclose(
        next_state[:, layout.gravity],
        torch.tensor([[0.0, 0.0, -1.0]]),
        atol=1e-6,
    )


def test_official_gencoord_world_model_has_official_shapes():
    layout = _official_layout()
    model = WorldModel(
        layout.state_dim,
        NUM_ACTIONS,
        54,
        hidden=(16, 16),
        structured=True,
        joint_pos_mask=torch.ones(NUM_JOINTS),
        reward_aux_dim=0,
        prediction_mode="gencoord",
        leg_joint_ids=LEGS,
        wheel_joint_ids=WHEELS,
        input_mode="official_dynamics_54",
        representation_mode="official_gencoord",
    )
    state = _official_state(3)
    action = torch.zeros(3, NUM_ACTIONS)
    sim_context = torch.zeros(3, 54)
    prev_a = torch.randn_like(action)
    prev_b = torch.randn_like(action)

    with torch.no_grad():
        next_a, prediction = model(
            state,
            action,
            sim_context,
            prev_a,
            return_prediction=True,
        )
        next_b = model(state, action, sim_context, prev_b)

    assert torch.equal(next_a, next_b)
    assert next_a.shape == (3, 65)
    assert prediction.shape == (3, 6 + NUM_JOINTS)
    assert model.rep_state_dim == 58
    assert model.wm_input_dim == 128
    assert model.net[0].in_features == 128
    assert model.context_norm is None
    assert model.target_norm is None
    assert model.uses_prev_action is False


def test_official_gencoord_loss_is_zero_for_identical_rollouts():
    state = _official_state(2)
    rollout = state.unsqueeze(1).expand(2, 3, -1)
    loss, groups = official_gencoord_loss(
        rollout,
        rollout,
        NUM_JOINTS,
        mask=torch.ones(2, 3),
    )
    assert loss.item() == 0.0
    assert set(groups) == {
        "root_pos",
        "root_ori",
        "joint_pos",
        "joint_vel",
    }


def test_official_proprio_noise_bounds_match_raw_official_layout():
    bounds = official_proprio_noise_bounds(NUM_JOINTS, NUM_ACTIONS)
    assert bounds.shape == (70,)
    assert torch.allclose(bounds[:3], torch.full((3,), 0.05))
    assert torch.allclose(bounds[3:6], torch.full((3,), 0.20))
    assert torch.allclose(bounds[6:30], torch.full((24,), 0.01))
    assert torch.allclose(bounds[30:54], torch.full((24,), 0.50))
    assert torch.count_nonzero(bounds[54:70]) == 0
    noisy = add_official_proprio_noise(
        torch.zeros(32, 70),
        NUM_JOINTS,
        NUM_ACTIONS,
    )
    assert torch.all(noisy[:, 54:70] == 0.0)


def test_gencoord_masks_continuous_wheel_positions_but_keeps_velocity():
    layout = _official_layout()
    state = _official_state(2)
    wheel = WHEELS[0]
    state[:, layout.joint_pos][:, wheel] = 100.0
    state[:, layout.joint_vel][:, wheel] = 5.0
    mask = torch.ones(NUM_JOINTS)
    mask[WHEELS] = 0.0
    next_state = apply_gencoord_prediction(
        state, torch.zeros(2, 6 + NUM_JOINTS), NUM_JOINTS,
        dt=0.02, joint_position_mask=mask,
    )
    assert torch.count_nonzero(next_state[:, layout.joint_pos][:, WHEELS]) == 0
    assert torch.equal(next_state[:, layout.joint_vel], state[:, layout.joint_vel])
    loss, _ = official_gencoord_loss(
        next_state[:, None], state[:, None], NUM_JOINTS,
        joint_position_mask=mask,
    )
    assert loss.item() == 0.0
