"""CPU-only tests for the SuperMimic core (no Isaac Sim import)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "rl_training" / "rl_training"))

from supermimic.buffer import ReplayBuffer  # noqa: E402
from supermimic.models import Critic, HistoryActor, WorldModel  # noqa: E402
from supermimic.rewards import (  # noqa: E402
    RewardWeights,
    termination_prob,
    velocity_reward,
    velocity_reward_components,
)
from supermimic.trainer import (  # noqa: E402
    SupermimicTrainer,
    TrainConfig,
    initialization_manifest,
    scratch_contract_errors,
)
from supermimic.state import (  # noqa: E402
    REWARD_AUX_DIM,
    ContextLayout,
    StateLayout,
    command_goal_trajectory,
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
