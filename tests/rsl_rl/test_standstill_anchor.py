"""AS2W 零命令参考策略锚定损失的纯张量测试（不需要 Isaac Sim）。"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms.ppo_roa import PPORoA


class _TablePolicy(nn.Module):
    """act_inference 返回固定表 + 一个可训练标量，方便核对 MSE / 梯度。"""

    def __init__(self, table):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(()))
        self.register_buffer("table", torch.tensor(table, dtype=torch.float32))
        self.calls = 0

    def act_inference(self, obs):
        self.calls += 1
        return self.table[: obs.batch_size[0]] + self.w


def _obs(anchor):
    n = anchor.shape[0]
    return TensorDict(
        {
            "policy": torch.zeros(n, 3),
            "history": torch.zeros(n, 5),
            "anchor": anchor,
        },
        batch_size=[n],
    )


def _algorithm(policy, reference):
    alg = object.__new__(PPORoA)
    alg.device = torch.device("cpu")
    alg.standstill_anchor_group = "anchor"
    alg.policy = policy
    alg.reference_policy = reference
    return alg


def test_anchor_loss_is_zero_without_zero_command_samples():
    theta = _TablePolicy([[0.0], [0.0]])
    ref = _TablePolicy([[1.0], [1.0]])
    alg = _algorithm(theta, ref)
    loss = alg._standstill_anchor_loss(_obs(torch.zeros(2, 1)))
    assert float(loss) == 0.0
    assert ref.calls == 0


def test_anchor_loss_is_zero_without_anchor_group():
    theta = _TablePolicy([[0.0]])
    ref = _TablePolicy([[1.0]])
    alg = _algorithm(theta, ref)
    obs = TensorDict({"policy": torch.zeros(1, 3), "history": torch.zeros(1, 5)}, batch_size=[1])
    loss = alg._standstill_anchor_loss(obs)
    assert float(loss) == 0.0
    assert ref.calls == 0


def test_anchor_loss_only_uses_masked_rows_and_freezes_reference():
    theta = _TablePolicy([[0.0], [0.0], [0.0], [0.0]])
    ref = _TablePolicy([[1.0], [2.0], [3.0], [4.0]])
    alg = _algorithm(theta, ref)
    obs = _obs(torch.tensor([[1.0], [0.0], [1.0], [0.0]]))
    loss = alg._standstill_anchor_loss(obs)
    # 只对 mask=1 的两行：MSE(0,1)=1 与 MSE(0,3)=9 -> (1+9)/2 = 5
    assert float(loss) == 5.0

    loss.backward()
    assert theta.w.grad is not None
    assert ref.w.grad is None  # 参考策略在 no_grad 下前向，拿不到梯度


def test_anchor_group_can_be_renamed():
    theta = _TablePolicy([[0.0]])
    ref = _TablePolicy([[2.0]])
    alg = _algorithm(theta, ref)
    alg.standstill_anchor_group = "standstill"
    obs = TensorDict(
        {"policy": torch.zeros(1, 3), "history": torch.zeros(1, 5), "standstill": torch.ones(1, 1)},
        batch_size=[1],
    )
    loss = alg._standstill_anchor_loss(obs)
    assert float(loss) == 4.0
