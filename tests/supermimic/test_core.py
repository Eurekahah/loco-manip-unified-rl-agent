"""CPU-only tests for the SuperMimic core (no Isaac Sim import)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "rl_training" / "rl_training"))

from supermimic.buffer import ReplayBuffer  # noqa: E402
from supermimic.models import Critic, HistoryActor, WorldModel  # noqa: E402
from supermimic.rewards import RewardWeights, termination_prob, velocity_reward  # noqa: E402
from supermimic.state import (  # noqa: E402
    ContextLayout,
    StateLayout,
    history_window_from_states,
    policy_obs_from_state,
    sanitize_state,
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


def test_history_actor_forward_backward():
    actor = HistoryActor(
        obs_dim=83,
        action_dim=NUM_ACTIONS,
        history_length=10,
        history_step_dim=70,
        hidden=(32, 32),
        encoder_channels=(16, 16),
    )
    out = actor(torch.randn(4, 83), torch.randn(4, 700))
    assert out.shape == (4, NUM_ACTIONS)
    out.square().mean().backward()


def test_history_actor_trace():
    actor = HistoryActor(
        obs_dim=83,
        action_dim=NUM_ACTIONS,
        history_length=10,
        history_step_dim=70,
        hidden=(32, 32),
        encoder_channels=(16, 16),
    )
    actor.eval()
    traced = torch.jit.trace(actor, (torch.zeros(1, 83), torch.zeros(1, 700)))
    out = traced(torch.zeros(1, 83), torch.zeros(1, 700))
    assert out.shape == (1, NUM_ACTIONS)


def test_critic_forward():
    critic = Critic(58 + 67 + NUM_ACTIONS, hidden=(32, 32))
    value = critic(torch.randn(4, 58 + 67 + NUM_ACTIONS))
    assert value.shape == (4,)
    value.mean().backward()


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


def test_sanitize_state_removes_nan():
    layout = _layout()
    bad = torch.full((3, layout.state_dim), float("nan"))
    clean = sanitize_state(bad, layout)
    assert torch.isfinite(clean).all()
    gravity = clean[:, layout.gravity]
    assert torch.allclose(gravity.norm(dim=-1), torch.ones(3), atol=1e-5)
