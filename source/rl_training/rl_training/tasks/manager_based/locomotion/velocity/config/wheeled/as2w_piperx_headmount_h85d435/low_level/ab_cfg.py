"""Reward and asymmetric critic ablations for hybrid stairs."""
import math
import torch
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from .rough_env_cfg import (
    AS2WPiperXH85D435RoughRetrainHybridStairsEnvCfg, _PROFILE, _configure_play, mdp,
)


def column_mask(generator, device):
    items = list(generator.sub_terrains.items())
    weights = torch.tensor([cfg.proportion for _, cfg in items], dtype=torch.float64)
    boundaries = (weights / weights.sum()).cumsum(0)
    columns = (torch.arange(generator.num_cols, dtype=torch.float64) + 0.001) / generator.num_cols
    keep = torch.tensor([name not in ("pyramid_stairs", "pyramid_stairs_inv") for name, _ in items])
    return keep[torch.searchsorted(boundaries, columns, right=True)].to(device)


def gated_tracking(env, axis, command_name, std, asset_cfg, feet_cfg=None, feet_radius=None):
    terrain = env.scene.terrain
    if not hasattr(env, "_tracking_columns"):
        env._tracking_columns = column_mask(terrain.cfg.terrain_generator, env.device)
    kwargs = {} if feet_cfg is None else dict(feet_cfg=feet_cfg, feet_radius=feet_radius)
    value = getattr(mdp, axis)(env, command_name, std, asset_cfg, **kwargs)
    return value * env._tracking_columns[terrain.terrain_types]


@configclass
class RewardFix(AS2WPiperXH85D435RoughRetrainHybridStairsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        for axis in ("body_height_tracking", "body_pitch_tracking", "body_roll_tracking"):
            term = getattr(self.rewards, axis)
            term.func = gated_tracking
            term.params["axis"] = axis


def extra(env, sensor_cfg):
    z = env.scene["height_scanner"].data.ray_hits_w[..., 2]
    root = env.scene["robot"].data.root_pos_w[:, 2:3]
    valid = torch.isfinite(z)
    ground = z.masked_fill(~valid, 0).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
    ground = torch.where(valid.any(1, keepdim=True), ground, root)
    fz = env.scene[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2].clamp_min(0)
    scan = (z - ground).masked_fill(~valid, 0).clamp(-1, 1)
    return torch.cat((root - ground, (fz > 1).float(), fz / 100, scan), dim=1)


@configclass
class ExtraGroup(ObservationGroupCfg):
    terrain_contact = ObservationTermCfg(
        func=extra, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=_PROFILE.foot_body_regex)}
    )


@configclass
class CriticPriv(RewardFix):
    def __post_init__(self):
        super().__post_init__()
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link",
            offset=RayCasterCfg.OffsetCfg(pos=(0., 0., 20.)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            mesh_prim_paths=[self.scene.terrain.prim_path],
            update_period=self.decimation * self.sim.dt,
        )
        self.observations.critic_extra = ExtraGroup()


@configclass
class CriticPrivPlay(CriticPriv):
    def __post_init__(self):
        super().__post_init__()
        _configure_play(self, (0.4, 0.6))
        self.scene.terrain.terrain_generator.curriculum = True

@configclass
class SingleKernel(RewardFix):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.func = mdp.track_lin_vel_xy_single_exp
        self.rewards.track_lin_vel_xy_exp.params["std"] = math.sqrt(0.1)
        self.rewards.feet_air_time.params["signed"] = True
        self.commands.base_velocity.stair_lin_vel_x_range = None
        self.commands.base_velocity.stair_exclude_near_zero = True


@configclass
class SingleKernel3D(SingleKernel):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.stair_3d_commands = True
        self.curriculum.terrain_levels.params["use_accumulated_translation"] = True
        self.rewards.track_ang_vel_z_exp.weight = 1.0

def terrain_height_scan(env):
    """Critic-only ground height relative to the robot root, in metres."""
    root_z = env.scene["robot"].data.root_pos_w[:, 2:3]
    hit_z = env.scene["height_scanner"].data.ray_hits_w[..., 2]
    return torch.where(torch.isfinite(hit_z), root_z - hit_z, 0.0).clamp(-1.0, 1.0)


@configclass
class CriticScanGroup(ObservationGroupCfg):
    height_scan = ObservationTermCfg(func=terrain_height_scan)


@configclass
class HybridV4Base(SingleKernel3D):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.joint_torques_l2.weight = -2.5e-5


@configclass
class HybridV4Scan(HybridV4Base):
    def __post_init__(self):
        super().__post_init__()
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link",
            offset=RayCasterCfg.OffsetCfg(pos=(0., 0., 20.)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            mesh_prim_paths=[self.scene.terrain.prim_path],
            update_period=self.decimation * self.sim.dt,
        )
        self.observations.critic_scan = CriticScanGroup()


@configclass
class HybridV4ScanPlay(HybridV4Scan):
    def __post_init__(self):
        super().__post_init__()
        _configure_play(self, (0.4, 0.6))
        self.scene.terrain.terrain_generator.curriculum = True
