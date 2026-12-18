# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""H85D435 teleoperation variants of the repository's themed task scenes."""

from __future__ import annotations

from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.highlevel.config.as2w_piperx_headmount_h85d435_teleop.env_cfg import (
    apply_h85d435_scene_teleop_overrides,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.blind_intercept.env_cfg import (
    BlindInterceptTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.door_brace.env_cfg import (
    DoorBraceTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.drawer_ladder.env_cfg import (
    DrawerLadderTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.front_desk_pickup.env_cfg import (
    FrontDeskPickupTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.high_low_serve.env_cfg import (
    HighLowServeTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.home_mission.env_cfg import (
    HomeMissionTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.kitchen_drawer_serve.env_cfg import (
    KitchenDrawerServeTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.low_shelf_place.env_cfg import (
    LowShelfPlaceTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.peek_over.env_cfg import (
    PeekOverTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.rear_pick.env_cfg import (
    RearPickTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.supply_restock.env_cfg import (
    SupplyRestockTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.two_cylinder_place.env_cfg import (
    TwoCylinderPlaceTeleopEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.highlevel.config.ward_delivery.env_cfg import (
    WardDeliveryTeleopEnvCfg,
)


@configclass
class AS2WPiperXH85D435LowShelfTeleopEnvCfg(LowShelfPlaceTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435TwoCylinderTeleopEnvCfg(TwoCylinderPlaceTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435RearPickTeleopEnvCfg(RearPickTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435BlindInterceptTeleopEnvCfg(BlindInterceptTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435PeekOverTeleopEnvCfg(PeekOverTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435DrawerLadderTeleopEnvCfg(DrawerLadderTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435DoorBraceTeleopEnvCfg(DoorBraceTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435HighLowServeTeleopEnvCfg(HighLowServeTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435HomeMissionTeleopEnvCfg(HomeMissionTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435FrontDeskPickupTeleopEnvCfg(FrontDeskPickupTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435WardDeliveryTeleopEnvCfg(WardDeliveryTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435KitchenDrawerServeTeleopEnvCfg(KitchenDrawerServeTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)


@configclass
class AS2WPiperXH85D435SupplyRestockTeleopEnvCfg(SupplyRestockTeleopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_h85d435_scene_teleop_overrides(self)
