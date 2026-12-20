"""Standstill reward 的纯张量单元测试（不需要启动 Isaac Sim）。

加载 ``velocity/mdp/rewards.py`` 时用最小 stub 替换 isaaclab 依赖；被测函数只做
张量运算，因此可以完整覆盖 common-mode / L1 死区 / 净位移 / 差动 / 力矩 五项。
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
MDP_DIR = (
    ROOT
    / "source"
    / "rl_training"
    / "rl_training"
    / "tasks"
    / "manager_based"
    / "locomotion"
    / "velocity"
    / "mdp"
)
PKG = "rl_training.tasks.manager_based.locomotion.velocity.mdp"


def _pkg(name: str, path: Path | None = None) -> types.ModuleType:
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        if path is not None:
            mod.__path__ = [str(path)]
        sys.modules[name] = mod
    return mod


def _install_stubs() -> None:
    # 父包链（让 `from .utils import ...` 能解析）
    parts = PKG.split(".")
    for i in range(1, len(parts) + 1):
        _pkg(".".join(parts[:i]), MDP_DIR if i == len(parts) else ROOT)

    utils_mod = types.ModuleType(PKG + ".utils")
    utils_mod.compute_base_height_rel_to_feet = lambda *a, **k: None
    sys.modules[PKG + ".utils"] = utils_mod

    # isaaclab.* 最小 stub
    isaaclab = _pkg("isaaclab")
    isaaclab_utils = _pkg("isaaclab.utils")
    math_mod = types.ModuleType("isaaclab.utils.math")

    def _unused(*a, **k):
        raise AssertionError("math helper should not be called in this test")

    math_mod.quat_apply_inverse = _unused
    math_mod.yaw_quat = _unused
    math_mod.math_utils = math_mod
    sys.modules["isaaclab.utils.math"] = math_mod
    isaaclab_utils.math = math_mod

    assets = types.ModuleType("isaaclab.assets")
    assets.Articulation = type("Articulation", (), {})
    assets.RigidObject = type("RigidObject", (), {})
    sys.modules["isaaclab.assets"] = assets

    class SceneEntityCfg:
        def __init__(self, name="robot", joint_names=None, body_names=None, joint_ids=None, body_ids=None):
            self.name = name
            self.joint_names = joint_names
            self.body_names = body_names
            self.joint_ids = joint_ids
            self.body_ids = body_ids

    managers = types.ModuleType("isaaclab.managers")
    managers.ManagerTermBase = type("ManagerTermBase", (), {})
    managers.RewardTermCfg = type("RewardTermCfg", (), {})
    managers.SceneEntityCfg = SceneEntityCfg
    sys.modules["isaaclab.managers"] = managers

    sensors = types.ModuleType("isaaclab.sensors")
    sensors.ContactSensor = type("ContactSensor", (), {})
    sensors.RayCaster = type("RayCaster", (), {})
    sys.modules["isaaclab.sensors"] = sensors

    isaaclab.assets = assets
    isaaclab.managers = managers
    isaaclab.sensors = sensors


@pytest.fixture(scope="module")
def rewards_module():
    _install_stubs()
    path = MDP_DIR / "rewards.py"
    spec = importlib.util.spec_from_file_location(PKG + ".rewards", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Data:
    def __init__(self, n: int):
        self.joint_vel = torch.zeros(n, 4)
        self.root_lin_vel_b = torch.zeros(n, 3)
        self.body_lin_vel_w = torch.zeros(n, 4, 3)
        self.root_pos_w = torch.zeros(n, 3)
        self.applied_torque = torch.zeros(n, 4)


class _Asset:
    def __init__(self, n: int):
        self.data = _Data(n)
        self.num_instances = n
        self.device = torch.device("cpu")


class _Scene:
    def __init__(self, asset: _Asset):
        self._asset = asset

    def __getitem__(self, key):
        assert key == "robot"
        return self._asset


class _CommandManager:
    def __init__(self, cmd: torch.Tensor):
        self.cmd = cmd

    def get_command(self, name: str) -> torch.Tensor:
        assert name == "base_velocity"
        return self.cmd


class _FakeEnv:
    def __init__(self, cmd: torch.Tensor):
        self.device = torch.device("cpu")
        self.step_dt = 0.02
        self.scene = _Scene(_Asset(cmd.shape[0]))
        self.command_manager = _CommandManager(cmd)
        self.episode_length_buf = torch.ones(cmd.shape[0], dtype=torch.long)


def _env(cmd_xy=(0.0, 0.0), yaw=0.0, n: int = 2) -> _FakeEnv:
    cmd = torch.tensor([[cmd_xy[0], cmd_xy[1], yaw]], dtype=torch.float32).repeat(n, 1)
    return _FakeEnv(cmd)


def _wheel_cfg(module):
    return module.SceneEntityCfg("robot", joint_ids=[0, 1, 2, 3])


def test_wheel_common_vel_penalizes_rolling_not_counter_lock(rewards_module):
    module = rewards_module
    env = _env(n=2)
    env.scene["robot"].data.joint_vel = torch.tensor(
        [
            [0.5, 0.5, 0.5, 0.5],    # 同向滚动 common=0.5
            [0.5, 0.5, -0.5, -0.5],  # 对锁 common=0
        ]
    )
    out = module.stand_still_wheel_common_vel_l2(
        env,
        command_name="base_velocity",
        asset_cfg=_wheel_cfg(module),
        slope_gate_rad=0.0,
        feet_cfg=module.SceneEntityCfg("robot", body_names=".*wheel"),
    )
    torch.testing.assert_close(out, torch.tensor([0.25, 0.0]))


def test_wheel_common_vel_reward_is_zero_for_nonzero_command(rewards_module):
    module = rewards_module
    env = _env(cmd_xy=(0.5, 0.0), n=1)
    env.scene["robot"].data.joint_vel = torch.full((1, 4), 0.6)
    out = module.stand_still_wheel_common_vel_l2(
        env, command_name="base_velocity", asset_cfg=_wheel_cfg(module)
    )
    torch.testing.assert_close(out, torch.zeros(1))


def test_vel_l1_deadband_has_constant_gradient_above_deadband(rewards_module):
    module = rewards_module
    env = _env(n=3)
    env.scene["robot"].data.root_lin_vel_b[:, 0] = torch.tensor([0.005, 0.06, 0.07])
    out = module.stand_still_vel_l1_deadband(
        env, command_name="base_velocity", deadband=0.01, asset_cfg=module.SceneEntityCfg("robot")
    )
    torch.testing.assert_close(out, torch.tensor([0.0, 0.05, 0.06]))
    # 0.05 m/s 处仍是恒定斜率（二次型在这里已经接近 0）：0.06 -> 0.07 每步 +0.01
    assert float(out[2] - out[1]) == pytest.approx(0.01, abs=1e-6)


def test_vel_l1_deadband_is_gated_by_command(rewards_module):
    module = rewards_module
    env = _env(cmd_xy=(0.0, 0.0), yaw=0.5, n=1)
    env.scene["robot"].data.root_lin_vel_b[0, 0] = 0.2
    out = module.stand_still_vel_l1_deadband(
        env, command_name="base_velocity", deadband=0.01, asset_cfg=module.SceneEntityCfg("robot")
    )
    torch.testing.assert_close(out, torch.zeros(1))


def test_displacement_reanchors_on_zero_command_entry(rewards_module):
    module = rewards_module
    env = _env(n=1)
    asset_cfg = module.SceneEntityCfg("robot")

    # 第一次调用：在零命令下锚定在 x=0
    env.scene["robot"].data.root_pos_w[0, 0] = 0.0
    module.stand_still_displacement_l1(env, command_name="base_velocity", asset_cfg=asset_cfg)
    env.episode_length_buf[0] = 10  # 离开 reset 那一帧，避免每个 step 都重锚
    env.scene["robot"].data.root_pos_w[0, 0] = 0.03
    out = module.stand_still_displacement_l1(env, command_name="base_velocity", asset_cfg=asset_cfg)
    torch.testing.assert_close(out, torch.tensor([0.03 - 0.005]))

    # 命令变成非零：不再罚位移，也不重锚
    env.command_manager.cmd[0, 0] = 0.5
    env.scene["robot"].data.root_pos_w[0, 0] = 0.5
    out = module.stand_still_displacement_l1(env, command_name="base_velocity", asset_cfg=asset_cfg)
    torch.testing.assert_close(out, torch.zeros(1))

    # 再次进入零命令：锚点更新到当前位置，位移归零
    env.command_manager.cmd[0, 0] = 0.0
    out = module.stand_still_displacement_l1(env, command_name="base_velocity", asset_cfg=asset_cfg)
    torch.testing.assert_close(out, torch.zeros(1))


def test_wheel_diff_and_torque_are_opt_in_math(rewards_module):
    module = rewards_module
    env = _env(n=2)
    env.scene["robot"].data.joint_vel = torch.tensor(
        [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, -0.5, -0.5]]
    )
    env.scene["robot"].data.applied_torque = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 1.0, -1.0]]
    )
    diff = module.stand_still_wheel_diff_vel_l2(
        env, command_name="base_velocity", asset_cfg=_wheel_cfg(module)
    )
    torch.testing.assert_close(diff, torch.tensor([0.0, 1.0]))
    tau = module.stand_still_wheel_torque_l2(
        env, command_name="base_velocity", asset_cfg=_wheel_cfg(module)
    )
    torch.testing.assert_close(tau, torch.tensor([0.0, 4.0]))


def test_opposite_base_velocity_penalizes_backward_motion(rewards_module):
    module = rewards_module
    env = _env(cmd_xy=(0.5, 0.0), n=2)
    env.scene["robot"].data.root_lin_vel_b[:, 0] = torch.tensor([0.2, -0.2])
    out = module.opposite_base_velocity(
        env,
        command_name="base_velocity",
        asset_cfg=module.SceneEntityCfg("robot"),
    )
    torch.testing.assert_close(out, torch.tensor([0.0, 0.2]))


def test_opposite_wheel_velocity_penalizes_counter_rotation(rewards_module):
    module = rewards_module
    env = _env(cmd_xy=(0.5, 0.0), n=2)
    env.scene["robot"].data.joint_vel = torch.tensor(
        [
            [0.5, 0.5, 0.5, 0.5],
            [0.5, -0.5, 0.5, -0.5],
        ]
    )
    out = module.opposite_wheel_velocity(
        env,
        command_name="base_velocity",
        asset_cfg=_wheel_cfg(module),
    )
    torch.testing.assert_close(out, torch.tensor([0.0, 1.0]))


def test_wheel_spin_excess_penalizes_unexplained_wheel_speed(rewards_module):
    module = rewards_module
    env = _env(cmd_xy=(0.5, 0.0), n=1)
    env.scene["robot"].data.joint_vel = torch.full((1, 4), 10.0)
    env.scene["robot"].data.body_lin_vel_w[:, :, 0] = 0.2
    out = module.wheel_spin_excess(
        env,
        command_name="base_velocity",
        asset_cfg=_wheel_cfg(module),
        feet_cfg=module.SceneEntityCfg("robot", body_ids=[0, 1, 2, 3]),
        wheel_radius=0.1,
        speed_margin=0.1,
        slip_ratio=0.8,
    )
    torch.testing.assert_close(out, torch.tensor([2.0]))


def test_stair_anti_exploit_terms_are_command_gated(rewards_module):
    module = rewards_module
    env = _env(cmd_xy=(0.0, 0.0), n=1)
    env.scene["robot"].data.root_lin_vel_b[0, 0] = -0.5
    env.scene["robot"].data.joint_vel = torch.full((1, 4), -10.0)
    env.scene["robot"].data.body_lin_vel_w[:, :, 0] = 0.0
    base = module.opposite_base_velocity(env, command_name="base_velocity")
    wheel = module.opposite_wheel_velocity(
        env, command_name="base_velocity", asset_cfg=_wheel_cfg(module)
    )
    spin = module.wheel_spin_excess(
        env,
        command_name="base_velocity",
        asset_cfg=_wheel_cfg(module),
        feet_cfg=module.SceneEntityCfg("robot", body_ids=[0, 1, 2, 3]),
        wheel_radius=0.1,
    )
    torch.testing.assert_close(base, torch.zeros(1))
    torch.testing.assert_close(wheel, torch.zeros(1))
    torch.testing.assert_close(spin, torch.zeros(1))


def test_velocity_stall_charges_speed_shortfall(rewards_module):
    module = rewards_module
    env = _env(cmd_xy=(0.8, 0.0), n=3)
    env.scene["robot"].data.root_lin_vel_b[:, 0] = torch.tensor([0.0, 0.2, 0.5])
    out = module.velocity_stall(
        env,
        command_name="base_velocity",
        asset_cfg=module.SceneEntityCfg("robot"),
        fraction=0.5,
    )
    torch.testing.assert_close(out, torch.tensor([0.4, 0.2, 0.0]))


def test_velocity_stall_is_disabled_for_zero_command(rewards_module):
    module = rewards_module
    env = _env(cmd_xy=(0.0, 0.0), n=1)
    env.scene["robot"].data.root_lin_vel_b[0, 0] = -0.5
    out = module.velocity_stall(env, command_name="base_velocity")
    torch.testing.assert_close(out, torch.zeros(1))


def test_capped_air_time_rewards_only_first_contact_and_caps_bonus(rewards_module):
    module = rewards_module
    env = _env(cmd_xy=(0.5, 0.0), n=2)

    class _ContactData:
        last_air_time = torch.tensor([[0.18, 0.20, 0.01, 0.25], [0.30, 0.30, 0.30, 0.30]])

    class _ContactSensor:
        data = _ContactData()

        def compute_first_contact(self, step_dt):
            return torch.tensor(
                [[True, False, True, False], [True, True, True, True]],
                dtype=torch.bool,
            )

    env.scene.sensors = {"contact": _ContactSensor()}
    out = module.feet_air_time_capped(
        env,
        command_name="base_velocity",
        sensor_cfg=module.SceneEntityCfg("contact", body_ids=[0, 1, 2, 3]),
        threshold=0.15,
        max_bonus=0.10,
    )
    torch.testing.assert_close(out, torch.tensor([0.03, 0.40]))


def test_signed_air_time_first_contact(rewards_module):
    module = rewards_module
    env = _env(cmd_xy=(0.5, 0.0), n=6)
    env.scene.sensors = {
        "contact": types.SimpleNamespace(
            data=types.SimpleNamespace(last_air_time=torch.tensor([[0.05], [0.15], [0.25], [0.40], [0.05], [0.40]])),
            compute_first_contact=lambda dt: torch.tensor([[True], [True], [True], [True], [False], [True]]),
        )
    }
    env.command_manager.cmd[-1] = 0
    result = module.feet_air_time_capped(
        env, "base_velocity", module.SceneEntityCfg("contact", body_ids=[0]), 0.15, signed=True
    )
    torch.testing.assert_close(result, torch.tensor([-0.10, 0.0, 0.10, 0.10, 0.0, 0.0]))


def test_single_kernel_planar_error(rewards_module):
    env = _env(cmd_xy=(0.0, 0.0), n=7)
    env.scene["robot"].data.root_lin_vel_b[:, :2] = torch.tensor([
        [0.0, 0.0], [0.1**0.5, 0.0], [-0.3, 0.0], [0.3, 0.0],
        [0.0, -0.3], [0.18, 0.24], [-0.18, -0.24],
    ])
    result = rewards_module.track_lin_vel_xy_single_exp(env, 0.1**0.5, "base_velocity")
    torch.testing.assert_close(result, torch.exp(-torch.tensor([0., 1., 0.9, 0.9, 0.9, 0.9, 0.9])))
    assert 2 * result[0] == 2
