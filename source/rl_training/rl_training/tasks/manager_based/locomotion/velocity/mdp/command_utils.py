"""命令项的纯张量工具（不依赖 Isaac Sim，便于单元测试）。"""

from __future__ import annotations

import torch


def apply_near_zero_command_deadband(
    vel_command_b: torch.Tensor,
    is_standing_env: torch.Tensor,
    is_heading_env: torch.Tensor,
    command_category: torch.Tensor,
    category_zero: int,
    env_ids: torch.Tensor,
    deadband: float,
) -> torch.Tensor:
    """把近零命令整条置零，并返回被置零的 env 索引（无操作时为空）。

    判据：``||cmd_xy|| < deadband`` 且 ``|cmd_z| < deadband``。``deadband <= 0``
    时完全不做修改，保证旧任务（默认 0.0）行为逐位不变。
    """
    if deadband is None or float(deadband) <= 0.0 or env_ids.numel() == 0:
        return env_ids[:0]
    cmd = vel_command_b[env_ids, :3]
    near_zero = (torch.linalg.norm(cmd[:, :2], dim=1) < float(deadband)) & (
        torch.abs(cmd[:, 2]) < float(deadband)
    )
    ids_near = env_ids[near_zero]
    if ids_near.numel() > 0:
        vel_command_b[ids_near, :] = 0.0
        is_standing_env[ids_near] = True
        is_heading_env[ids_near] = False
        command_category[ids_near] = category_zero
    return ids_near
