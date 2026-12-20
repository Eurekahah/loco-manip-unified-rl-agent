# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
"""AS2W-PiperX teleoperation camera defaults.

The generic fisheye rig in ``scripts/tools/fisheye_teleop.py`` owns the ideal
equidistant projection and panorama stitching.  This module only describes the
AS2W-specific rigid mounting points, because its ``gripper_base`` frame is not
the same as the M20 Piper frame.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.sensors import TiledCameraCfg


AS2W_PIPERX_TASK_IDS = (
    "AS2W-PiperX-Teleop-History-v0",
    "Isaac-AS2W-PiperX-Teleop-History-v0",
    "AS2W-PiperX-HeadMount-Teleop-History-v0",
    "Isaac-AS2W-PiperX-HeadMount-Teleop-History-v0",
    "AS2W-PiperX-HeadMount-H85D435-Teleop-History-v0",
    "Isaac-AS2W-PiperX-HeadMount-H85D435-Teleop-History-v0",
    "AS2W-PiperX-HeadMount-H85D435-Attitude-Teleop-History-v0",
    "Isaac-AS2W-PiperX-HeadMount-H85D435-Attitude-Teleop-History-v0",
    "AS2W-PiperX-HeadMount-H85D435-Stairs-Teleop-History-v0",
    "Isaac-AS2W-PiperX-HeadMount-H85D435-Stairs-Teleop-History-v0",
    "AS2W-PiperX-HeadMount-H85D435-Rough-Teleop-History-v0",
    "Isaac-AS2W-PiperX-HeadMount-H85D435-Rough-Teleop-History-v0",
    "AS2W-PiperX-HeadMount-H85D435-Rough-Hard-Teleop-History-v0",
    "Isaac-AS2W-PiperX-HeadMount-H85D435-Rough-Hard-Teleop-History-v0",
)

AS2W_PIPERX_TASK_PREFIXES = (
    "AS2W-PiperX-",
    "Isaac-AS2W-PiperX-",
)

# First-pass tail/top mount.  It mirrors the M20 placement intent: just behind
# the chassis rear and above the top deck, with enough clearance for a 200 deg
# fisheye pair.  The CLI can override it with ``--fisheye-mount-pos X Y Z``.
AS2W_PIPERX_PANORAMA_MOUNT_POS = (-0.24, 0.0, 0.28)
AS2W_PIPERX_FISHEYE_CAMERA_PREFIX = "AS2W"

AS2W_PIPERX_WRIST_CAMERA_PRIM_PATH = "{ENV_REGEX_NS}/Robot/gripper_base/WristCamera"

# In the AS2W gripper frame: +X left, +Y down, +Z forward.  Place the camera
# above and slightly ahead of the gripper, then orient it forward/down by the
# same physical 30 deg used by the M20 wrist camera.
AS2W_PIPERX_WRIST_CAMERA_POS = (0.0, -0.10, 0.08)
AS2W_PIPERX_WRIST_CAMERA_ROT = (
    0.61338141,
    0.35179367,
    -0.35179367,
    0.61338504,
)

CAMERA_CLIP_RANGE = (0.001, 1.0e9)


def is_as2w_piperx_task(task: str) -> bool:
    """Return whether ``task`` belongs to the AS2W-PiperX teleop task family."""
    return task in AS2W_PIPERX_TASK_IDS or task.startswith(AS2W_PIPERX_TASK_PREFIXES)


def make_as2w_piperx_wrist_camera(
    *,
    width: int = 224,
    height: int = 224,
    update_period: float = 0.1,
    with_depth: bool = True,
) -> TiledCameraCfg:
    """Create the RGB-D wrist camera in the AS2W Piper X gripper frame."""
    return TiledCameraCfg(
        prim_path=AS2W_PIPERX_WRIST_CAMERA_PRIM_PATH,
        update_period=update_period,
        height=height,
        width=width,
        data_types=["rgb", "depth"] if with_depth else ["rgb"],
        debug_vis=False,
        depth_clipping_behavior="zero",
        update_latest_camera_pose=True,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0,
            focus_distance=400.0,
            f_stop=0.0,
            horizontal_aperture=20.955,
            clipping_range=CAMERA_CLIP_RANGE,
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=AS2W_PIPERX_WRIST_CAMERA_POS,
            rot=AS2W_PIPERX_WRIST_CAMERA_ROT,
            convention="world",
        ),
    )
