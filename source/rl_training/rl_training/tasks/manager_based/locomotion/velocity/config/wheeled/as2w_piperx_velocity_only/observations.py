"""Shared compact observations for the velocity-only comparison.

Both experiments must consume the same numerical contract:

* current policy state: 49-D, identical to the SuperMimic compact observation;
* velocity goal: 3-D direct ``[vx, vy, wz]``;
* history: 5 x 49, with each frame carrying its own command;
* critic state: base linear velocity plus the 49 current values;
* privileged simulator context: the existing 54-D vector.

The PPO task uses a learned MLP encoder over the flattened history, while the
SuperMimic task flattens the same history directly into its actor MLP. The
observation information and numerical scaling are otherwise shared.
"""

from __future__ import annotations

import torch

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.envs.mdp import observations as base_mdp

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.as2w_piperx_headmount.profile import (
    AS2W_PIPERX_PROFILE,
)


_PROFILE = AS2W_PIPERX_PROFILE
HISTORY_LENGTH = 5


def _leg_joint_state_rel(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the 12 leg joint positions/velocities in profile order.

    Resolving ``SceneEntityCfg`` from inside an observation function is too
    late: the manager only resolves cfg objects attached directly to an
    ``ObsTerm``. Cache the articulation IDs once to keep this shared helper
    fast and unambiguous.
    """
    robot = env.scene["robot"]
    cached = getattr(env, "_velocity_only_leg_state", None)
    if cached is None:
        ids, names = robot.find_joints(
            list(_PROFILE.joint_groups.legs), preserve_order=True
        )
        if tuple(names) != _PROFILE.joint_groups.legs:
            raise RuntimeError(
                "Velocity-only leg observation order mismatch: "
                f"resolved={names}, expected={_PROFILE.joint_groups.legs}"
            )
        ids_t = torch.as_tensor(ids, dtype=torch.long, device=robot.device)
        cached = (ids_t,)
        setattr(env, "_velocity_only_leg_state", cached)
    ids_t = cached[0]
    data = robot.data
    joint_pos = data.joint_pos.index_select(-1, ids_t)
    joint_pos = joint_pos - data.default_joint_pos.index_select(-1, ids_t)
    joint_vel = data.joint_vel.index_select(-1, ids_t)
    return joint_pos, joint_vel


def compact_current_obs(env) -> torch.Tensor:
    """49-D current observation, ordered and scaled like SuperMimic."""
    joint_pos, joint_vel = _leg_joint_state_rel(env)
    return torch.cat(
        [
            base_mdp.base_ang_vel(env) * 0.25,
            base_mdp.projected_gravity(env),
            base_mdp.generated_commands(env, command_name="base_velocity"),
            joint_pos,
            joint_vel * 0.05,
            base_mdp.last_action(env),
        ],
        dim=-1,
    )


def compact_critic_obs(env) -> torch.Tensor:
    """52-D critic-only current state: measured base velocity plus compact obs."""
    return torch.cat([base_mdp.base_lin_vel(env), compact_current_obs(env)], dim=-1)


def compact_history_step(env) -> torch.Tensor:
    """One SuperMimic history frame.

    SuperMimic stores raw angular velocity and joint velocity in history, and
    places the command at the end of the frame. Matching that order is required
    for the PPO history encoder to receive the same information as the direct
    SuperMimic actor.
    """
    joint_pos, joint_vel = _leg_joint_state_rel(env)
    return torch.cat(
        [
            base_mdp.base_ang_vel(env),
            base_mdp.projected_gravity(env),
            joint_pos,
            joint_vel,
            base_mdp.last_action(env),
            base_mdp.generated_commands(env, command_name="base_velocity"),
        ],
        dim=-1,
    )


@configclass
class VelocityOnlyObservationsCfg:
    """Observation groups used by both comparison experiments."""

    @configclass
    class PolicyCompactCfg(ObsGroup):
        compact = ObsTerm(func=compact_current_obs, clip=(-100.0, 100.0))

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class VelocityGoalCfg(ObsGroup):
        command = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            clip=(-100.0, 100.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class HistoryCfg(ObsGroup):
        history = ObsTerm(
            func=compact_history_step,
            history_length=HISTORY_LENGTH,
            flatten_history_dim=True,
            clip=(-100.0, 100.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCompactCfg(ObsGroup):
        compact = ObsTerm(func=compact_critic_obs, clip=(-100.0, 100.0))

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        env_params = ObsTerm(
            func=mdp.privileged_env_params_v4,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "base_body_name": _PROFILE.body_groups.base,
                "gripper_body_name": _PROFILE.body_groups.ee,
                "foot_body_regex": _PROFILE.foot_body_regex,
                "included_actuators": tuple(_PROFILE.included_actuators),
                "wheel_joint_regex": _PROFILE.wheel_joint_regex,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy_compact: PolicyCompactCfg = PolicyCompactCfg()
    velocity_goal: VelocityGoalCfg = VelocityGoalCfg()
    history: HistoryCfg = HistoryCfg()
    critic_compact: CriticCompactCfg = CriticCompactCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


__all__ = [
    "HISTORY_LENGTH",
    "VelocityOnlyObservationsCfg",
    "compact_critic_obs",
    "compact_current_obs",
    "compact_history_step",
]
