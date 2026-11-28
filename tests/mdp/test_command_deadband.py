"""近零命令死区 helper 的纯张量测试（不依赖 Isaac Sim）。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = (
    ROOT
    / "source"
    / "rl_training"
    / "rl_training"
    / "tasks"
    / "manager_based"
    / "locomotion"
    / "velocity"
    / "mdp"
    / "command_utils.py"
)


@pytest.fixture(scope="module")
def command_utils():
    spec = importlib.util.spec_from_file_location("command_utils_test_module", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _State:
    def __init__(self, cmd):
        self.cmd = cmd
        self.standing = torch.zeros(cmd.shape[0], dtype=torch.bool)
        self.heading = torch.ones(cmd.shape[0], dtype=torch.bool)
        self.category = torch.zeros(cmd.shape[0], dtype=torch.long)


def test_deadband_zeroes_near_zero_command(command_utils):
    state = _State(
        torch.tensor(
            [
                [0.01, -0.01, 0.02],  # 近零 -> 置零
                [0.5, 0.0, 0.0],      # 保留
            ]
        )
    )
    ids = torch.arange(2)
    zeroed = command_utils.apply_near_zero_command_deadband(
        state.cmd, state.standing, state.heading, state.category, 7, ids, deadband=0.05
    )
    torch.testing.assert_close(zeroed, torch.tensor([0]))
    assert state.cmd[0].abs().sum() == 0.0
    assert bool(state.standing[0]) and not bool(state.heading[0])
    assert int(state.category[0]) == 7
    assert not bool(state.standing[1])
    assert bool(state.heading[1])


def test_deadband_requires_xy_and_yaw_both_below_threshold(command_utils):
    state = _State(
        torch.tensor(
            [
                [0.01, 0.0, 0.5],  # yaw 不小 -> 保留
                [0.5, 0.0, 0.01],  # xy 不小 -> 保留
            ]
        )
    )
    zeroed = command_utils.apply_near_zero_command_deadband(
        state.cmd,
        state.standing,
        state.heading,
        state.category,
        7,
        torch.arange(2),
        deadband=0.05,
    )
    assert zeroed.numel() == 0
    torch.testing.assert_close(state.cmd, torch.tensor([[0.01, 0.0, 0.5], [0.5, 0.0, 0.01]]))


def test_deadband_disabled_is_bitwise_noop(command_utils):
    cmd = torch.tensor([[0.001, 0.001, 0.001]])
    state = _State(cmd.clone())
    zeroed = command_utils.apply_near_zero_command_deadband(
        state.cmd, state.standing, state.heading, state.category, 7, torch.arange(1), deadband=0.0
    )
    assert zeroed.numel() == 0
    torch.testing.assert_close(state.cmd, cmd)

    zeroed = command_utils.apply_near_zero_command_deadband(
        state.cmd, state.standing, state.heading, state.category, 7, torch.arange(1), deadband=None
    )
    assert zeroed.numel() == 0
    torch.testing.assert_close(state.cmd, cmd)
