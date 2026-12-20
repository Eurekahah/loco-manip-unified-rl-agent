# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""VR controller for SE(2) + body pose + arm end-effector control.

Hardware layout
---------------
Left  controller : thumbstick  → chassis SE(2) velocity (vx, vy, wz)
                   hand pose  → body pitch / roll offset from calibration
                   trigger     → body height up / down
Right controller : hand pose  → arm end-effector 6-DOF offset from calibration
                   trigger     → gripper open / close

Button bindings
---------------
Right B  → Start control + calibrate both controllers
Right A  → Optional arm mode callback
Left stick click → Optional gripper hold callback
Right grip triple-click / next press → Optional arm home / cancel callbacks
Left  X  → Reset / fail   (calls "R" callback)
Left  Y  → Reset / success (calls "N" callback)

Output from advance()
---------------------
np.ndarray of shape (13,):
    [vx, vy, wz,                          # indices 0-2  chassis velocity
     arm_dx, arm_dy, arm_dz,              # indices 3-5  arm Cartesian offset (m)
     arm_dr, arm_dp, arm_dy,              # indices 6-8  arm rotation-vector offset (rad)
     delta_h, delta_pitch, delta_roll,    # indices 9-11 body pose offset
     arm_gripper]                         # index   12    binary +/-1 or analog travel [0,1]
"""

from __future__ import annotations

import asyncio
import http.server
import json
import urllib.request
import urllib.error
import os
import socket
import ssl
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R

from isaaclab.devices import DeviceBase, DeviceCfg

from rl_training.devices.vr_signal_shaping import (
    ClutchOffset,
    GripTripleClick,
    SlewRateLimiter,
    shape_stick,
)

# ---------------------------------------------------------------------------
# Lazy import guard – XLeVR may not be installed in all environments
# ---------------------------------------------------------------------------
# try:
from rl_training.xtrainer_utils.XLeVR.xlevr.config import XLeVRConfig
from rl_training.xtrainer_utils.XLeVR.xlevr.inputs.vr_ws_server import VRWebSocketServer

_current_dir = os.path.dirname(os.path.abspath(__file__))
_base_dir    = os.path.dirname(os.path.dirname(_current_dir))
# ⚠️ 这几行原来是**模块级 print**：只要 `import` 这个模块就会往 stdout 写 3 行
# （训练日志里会凭空多出 XLeVR 路径，让人以为是错误）。它们与"VR 能不能连上"无关
# —— 真正建立连接的是 `_run_vr_services()`（在后台线程里跑）。
# 现在改成显式开调试才打：`RL_TRAINING_VR_DEBUG=1`。
_VR_DEBUG = os.environ.get("RL_TRAINING_VR_DEBUG", "0").strip().lower() in {"1", "true", "yes"}
if _VR_DEBUG:
    print(_current_dir)
    print(f"[VR Device] Attempting to import XLeVR from {_base_dir}...")

XLEVR_PATH   = os.path.join(_base_dir,"rl_training", "xtrainer_utils", "XLeVR")
if _VR_DEBUG:
    print(f"[VR Device] XLeVR path set to: {XLEVR_PATH}")
_XLEVR_AVAILABLE = True
# except ImportError:
#     _XLEVR_AVAILABLE = False
#     XLEVR_PATH       = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)  # [w, x, y, z]

def _wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    """Convert [w,x,y,z] → [x,y,z,w] (scipy convention)."""
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)

def _xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    """Convert [x,y,z,w] → [w,x,y,z] (Isaac convention)."""
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)

# 90-degree rotation around X to align VR wrist frame → simulation frame
_R_ALIGN = R.from_euler("x", 90, degrees=True)


# ---------------------------------------------------------------------------
# Main device class
# ---------------------------------------------------------------------------

class VRLocoManipTeleop(DeviceBase):
    r"""VR controller for quadruped robot with arm.

    Outputs a 13-D command:
        ``[vx, vy, wz, arm_dx, arm_dy, arm_dz,
           arm_dr, arm_dp, arm_dy, Δh, Δpitch, Δroll, gripper]``

    See module docstring for full mapping details.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, cfg: VRLocoManipTeleopCfg):
        if not _XLEVR_AVAILABLE:
            raise RuntimeError(
                "XLeVR package not found. Please install it before using VRLocoManipTeleop."
            )

        self._cfg = cfg
        self.analog_gripper = cfg.analog_gripper

        # ---- sensitivity ----
        self.v_x_sensitivity     = cfg.v_x_sensitivity
        self.v_y_sensitivity     = cfg.v_y_sensitivity
        self.omega_z_sensitivity = cfg.omega_z_sensitivity
        self.height_sensitivity  = cfg.height_sensitivity
        self.pitch_sensitivity   = cfg.pitch_sensitivity
        self.roll_sensitivity    = cfg.roll_sensitivity
        self.arm_pos_sensitivity = cfg.arm_pos_sensitivity
        self.arm_rot_sensitivity = cfg.arm_rot_sensitivity
        self.pos_deadzone        = cfg.pos_deadzone
        self.rot_deadzone        = cfg.rot_deadzone
        # 手柄局部轴 -> EE roll/pitch/yaw 通道的固定映射表（由单轴实验确定）
        self.arm_rot_axis_map    = cfg.arm_rot_axis_map
        # sim/房间系位移 -> EE x/y/z 通道的固定映射表
        self.arm_pos_axis_map    = cfg.arm_pos_axis_map

        # ---- 摇杆整形（死区/曲线/斜率限制）----
        self._stick_shaping = cfg.stick_shaping_enabled
        self._stick_deadzone = cfg.stick_deadzone
        self._stick_expo = cfg.stick_expo
        self._yaw_expo = cfg.yaw_expo
        self._stick_timeout = cfg.stick_timeout
        # 摇杆整形后的"目标速度"（vx, vy, wz），由斜率限制器平滑后才写入 _command[0:3]
        self._stick_target = np.zeros(3, dtype=np.float64)
        # 左手（vx, vy）/ 右手（wz）最近一次摇杆数据时间，用于掉线保护
        self._stick_stamp = {"left": time.monotonic(), "right": time.monotonic()}
        self._chassis_slew = SlewRateLimiter(
            max_accel=[cfg.v_x_accel, cfg.v_y_accel, cfg.omega_z_accel],
            max_decel=[cfg.v_x_decel, cfg.v_y_decel, cfg.omega_z_decel],
        )
        # 斜率限制使用的步长：优先用 set_step_dt() 设置的仿真步长，否则用 advance() 间隔的墙钟时间
        self._step_dt: float | None = None
        self._last_advance_time = time.monotonic()

        # ---- 机械臂离合键（默认开）：按住右握持键才跟随，松开冻结 ----
        self._arm_clutch_on = cfg.arm_clutch_enabled
        self._arm_pos_clutch = ClutchOffset(3, limit=cfg.arm_clutch_pos_limit)
        self._arm_rot_clutch = ClutchOffset(3, limit=cfg.arm_clutch_rot_limit)

        # ---- 机体姿态：左握持键离合（默认开）----
        self._body_clutch_on = cfg.body_clutch_enabled
        self._body_clutch = ClutchOffset(3, limit=cfg.body_clutch_limit)

        # 每只手握持键状态（来自 XLeVR goal.metadata["grip_active"]）
        self._grip = {"left": False, "right": False}
        self._home_gesture = GripTripleClick()
        self.arm_home_active = False
        self._focus_until = -float("inf")
        self._focus_pressed_at = None

        # ---- state flags ----
        self._started      = False
        self._reset_state  = False

        # ---- VR origin for incremental mode ----
        self._vr_origin: dict[str, dict] = {
            "left":  {"pos": None, "rot": None},
            "right": {"pos": None, "rot": None},
        }
        self._calibration_triggered = {"left": False, "right": False}

        # ---- latest raw VR pose per hand ----
        #   format: [x,y,z, qw,qx,qy,qz, trigger]  (sim-frame position, isaac quat)
        self._latest_vr_pose: dict[str, np.ndarray | None] = {
            "left":  None,
            "right": None,
        }

        # ---- button edge-detection ----
        self._last_buttons: dict[str, bool] = {
            "right_a": False, "right_b": False,
            "left_x":  False, "left_y":  False,
        }

        # ---- user callbacks (same API as Se2Keyboard) ----
        self._additional_callbacks: dict[str, Callable] = {}

        # ---- command buffer [13] ----
        # 第 9~11 维是"相对标定原点的手柄偏移"，初始全 0。
        # 注意：不再把 default_body_height 写进第 9 维——那是"绝对目标"语义的残留，
        # 在增量/偏移语义下会导致机身高度一步顶到上限。
        self._command = np.zeros(13, dtype=np.float64)
        # 扳机积分出的机身高度偏移（按住 trigger 持续升高），标定/reset 时归零
        self._body_height_offset = 0.0
        # 左手相邻 VR 数据包间隔，用于把扳机"速度"积分成高度偏移
        self._body_dt = 0.0
        self._body_last_packet_time: float | None = None
        # ---- XLeVR setup ----
        self._xlevr_cfg = XLeVRConfig()
        self._xlevr_cfg.enable_vr   = True
        self._xlevr_cfg.enable_https = True
        certfile = os.environ.get("XLEVR_CERTFILE")
        keyfile = os.environ.get("XLEVR_KEYFILE")
        if bool(certfile) != bool(keyfile):
            raise ValueError("Set both XLEVR_CERTFILE and XLEVR_KEYFILE to use a custom certificate")
        self._xlevr_cfg.certfile = certfile or os.path.join(XLEVR_PATH, "cert.pem")
        self._xlevr_cfg.keyfile = keyfile or os.path.join(XLEVR_PATH, "key.pem")
        self._ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self._ssl_context.load_cert_chain(self._xlevr_cfg.certfile, self._xlevr_cfg.keyfile)

        self._command_queue = asyncio.Queue()
        self._vr_server     = VRWebSocketServer(
            command_queue=self._command_queue,
            config=self._xlevr_cfg,
            print_only=False,
        )

        self._vr_server.media_enabled = cfg.vr_display
        self._loop   = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_vr_services, daemon=True)
        self._thread.start()

        time.sleep(1)
        self._display_info()

    # ------------------------------------------------------------------
    # DeviceBase interface
    # ------------------------------------------------------------------

    def __str__(self) -> str:
        msg  = f"VR Controller for SE(2) + Body Pose + Arm: {self.__class__.__name__}\n"
        msg += "\t----------------------------------------------\n"
        msg += "\t[Right B]    → Start control + calibrate\n"
        msg += "\t[Left  X]    → Reset (fail)\n"
        msg += "\t[Left  Y]    → Reset (success / next episode)\n"
        msg += "\t--- Left  controller ---\n"
        msg += "\tThumbstick X → lateral velocity (vy)\n"
        msg += "\tThumbstick Y → forward velocity  (vx)\n"
        msg += "\tThumbstick rotate → yaw (wz)\n"
        msg += "\tTrigger pull/release → body height up/down\n"
        msg += "\tHand pitch Δ → body pitch\n"
        msg += "\tHand roll  Δ → body roll\n"
        msg += "\t--- Right controller ---\n"
        msg += "\t6-DOF pose Δ → arm end-effector Cartesian + rotation delta\n"
        if self.analog_gripper:
            msg += "\tTrigger [0-1] → open at rest, increasing closing force ceiling"
        else:
            msg += "\tTrigger → hold to open, release to close"
        return msg

    def reset(self):
        """Reset all buffers and VR origins."""
        self._command[:] = 0.0
        self._grip = {"left": False, "right": False}
        self._home_gesture.reset()
        self.arm_home_active = False
        self._focus_until = -float("inf")
        self._focus_pressed_at = None
        self._stick_target[:] = 0.0
        self._chassis_slew.reset()
        self._reset_arm_state()
        self._last_advance_time = time.monotonic()
        self._body_height_offset = 0.0
        self._vr_origin = {
            "left":  {"pos": None, "rot": None},
            "right": {"pos": None, "rot": None},
        }
        self._calibration_triggered = {"left": False, "right": False}
        self._body_last_packet_time = None
        self._body_dt = 0.0

    def _reset_arm_state(self) -> None:
        """清空离合/采样状态（reset / 重新标定时调用）。"""
        self._arm_pos_clutch.reset()
        self._arm_rot_clutch.reset()
        self._body_clutch.reset()

    @property
    def right_focus_active(self) -> bool:
        return time.monotonic() < self._focus_until

    def finish_arm_home(self):
        """Re-anchor both hands on their next pose packet, even with grip held."""
        self.arm_home_active = False
        self._home_gesture.reset()
        self._home_gesture.pressed = self._grip["right"]
        self._reset_arm_state()
        self._command[:12] = 0.0
        self._stick_target[:] = 0.0
        self._chassis_slew.reset()
        self._body_height_offset = 0.0
        self._body_last_packet_time = None
        self._body_dt = 0.0
        for hand in ("left", "right"):
            self._vr_origin[hand] = {"pos": None, "rot": None}
            self._calibration_triggered[hand] = True

    def notify_arm_home(self, status: str) -> None:
        if self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._vr_server.send_arm_home_status(status), self._loop)

    def add_callback(self, key: str, func: Callable):
        """Register a zero-argument callable for a named event key.

        Supported keys: ``"S"`` (start control + recalibrate),
        ``"R"`` (reset/fail), ``"N"`` (reset/success), ``"A"`` (arm mode),
        ``"H"`` (gripper hold), ``"HOME"`` (triple grip click), and
        ``"HOME_CANCEL"`` (new grip press during arm return).
        """
        self._additional_callbacks[key] = func

    def advance(self) -> np.ndarray:
        """Poll the VR queue and return the current 13-D command.

        Returns:
            np.ndarray shape (13,):
            ``[vx, vy, wz,
               arm_dx, arm_dy, arm_dz,
               arm_droll, arm_dpitch, arm_dyaw,
                Δh, Δpitch, Δroll,
               gripper]``
        """
        self._poll_queue()
        self._apply_chassis_slew()
        return self._command.copy()

    def set_step_dt(self, dt: float | None) -> None:
        """设置底盘斜率限制使用的步长（秒）。

        传入仿真环境每步时长（如 ``env.step_dt``）可让加速度限制按"仿真时间"生效，
        不受仿真实时因子影响；传 ``None`` 则回退为 ``advance()`` 两次调用的墙钟间隔。
        """
        self._step_dt = None if dt is None else float(dt)

    def _apply_chassis_slew(self) -> None:
        """把摇杆目标速度经斜率限制后写入 command[0:3]（含掉线保护）。"""
        now = time.monotonic()
        wall_dt = min(max(now - self._last_advance_time, 0.0), 0.1)
        self._last_advance_time = now
        if not self._stick_shaping:
            return
        dt = self._step_dt if self._step_dt is not None else wall_dt

        target = self._stick_target.copy()
        # 掉线保护：摇杆数据超时（手柄丢失/断连）就让目标回 0，速度按斜率减到停
        if now - self._stick_stamp["left"] > self._stick_timeout:
            target[0:2] = 0.0
        if now - self._stick_stamp["right"] > self._stick_timeout:
            target[2] = 0.0
        self._command[0:3] = self._chassis_slew.update(target, dt)

    # ------------------------------------------------------------------
    # Additional convenience: structured dict (optional for callers)
    # ------------------------------------------------------------------

    def advance_dict(self) -> dict:
        """Return command as a named dictionary.

        Keys: ``chassis``, ``arm_pos``, ``arm_rot``, ``body_pose``, ``gripper``,
        ``started``, ``reset``.
        """
        cmd = self.advance()
        return {
            "chassis": cmd[0:3],
            "arm_pos": cmd[3:6],
            "arm_rpy": cmd[6:9],
            "body_pose": cmd[9:12],
            "gripper":    float(cmd[12]),
            "started":    self._started,
            "reset":      self._reset_state,
        }

    # ------------------------------------------------------------------
    # Queue polling
    # ------------------------------------------------------------------

    def _poll_queue(self):
        """Drain the async queue, coalescing stale poses, and update ``_command``."""
        goals = []
        while not self._command_queue.empty():
            try:
                goal = self._command_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

            if goal.arm == "headset":
                continue
            goals.append(goal)

        if not goals:
            return

        # 先按到达顺序处理元数据和按钮，保留所有按键边沿；位姿稍后按手合并。
        grip_state = dict(self._grip)
        for goal in goals:
            now = time.time()
            setattr(goal, "_vr_read_wall", now)

            previous_grip = grip_state.get(goal.arm, False)
            if goal.metadata:
                if "grip_active" in goal.metadata:
                    grip_state[goal.arm] = bool(goal.metadata["grip_active"])
                elif goal.metadata.get("source") == "vr_grip_release":
                    grip_state[goal.arm] = False
            setattr(goal, "_vr_grip_state", grip_state.get(goal.arm, False))

            # --- buttons ---
            if goal.metadata and "buttons" in goal.metadata:
                self._check_buttons(goal.metadata["buttons"], goal.metadata.get("hand", goal.arm))
            if goal.arm == "right":
                metadata = goal.metadata or {}
                stamp = float(metadata.get("server_recv_monotonic") or time.monotonic())
                if grip_state.get("right", False):
                    if self._focus_pressed_at is None:
                        self._focus_pressed_at = stamp
                    if stamp - self._focus_pressed_at >= 0.12 or stamp < self._focus_until:
                        self._focus_until = stamp + 1.0
                else:
                    if previous_grip and stamp < self._focus_until:
                        # Preserve the close-up until one second after release.
                        self._focus_until = stamp + 1.0
                    self._focus_pressed_at = None
                if (self.arm_home_active and grip_state.get("right", False)
                        and not previous_grip and "HOME_CANCEL" in self._additional_callbacks):
                    self._additional_callbacks["HOME_CANCEL"]()
                if (self._started and not self.arm_home_active and "HOME" in self._additional_callbacks
                        and goal.target_position is not None):
                    quat = metadata.get("quaternion") or {}
                    if all(k in quat for k in ("x", "y", "z", "w")):
                        if self._home_gesture.update(
                            grip_state.get("right", False), stamp, goal.target_position,
                            [quat[k] for k in ("x", "y", "z", "w")],
                        ):
                            self._additional_callbacks["HOME"]()

        # 同一只手、同一握持状态只保留最后一个位姿；握持状态切换时保留切换前最后一帧，
        # 这样松开 grip 时离合仍能冻结在最后位置。
        batches: dict[str, list[tuple[object, bool]]] = {}
        for goal in goals:
            if goal.target_position is None:
                continue
            hand = goal.arm
            engaged = bool(getattr(goal, "_vr_grip_state", False))
            hand_batches = batches.setdefault(hand, [])
            if hand_batches and hand_batches[-1][1] == engaged:
                hand_batches[-1] = (goal, engaged)
            else:
                hand_batches.append((goal, engaged))

        if self._started:
            for hand in ("left", "right"):
                for goal, engaged in batches.get(hand, []):
                    self._grip[hand] = engaged
                    self._process_goal_pose(goal)

        # grip release 包可能没有 target_position；此时用最后输出冻结，避免下一帧跳到新位姿。
        for hand in ("left", "right"):
            if self._grip[hand] and not grip_state.get(hand, False):
                if hand == "right":
                    self._arm_pos_clutch.release()
                    self._arm_rot_clutch.release()
                else:
                    self._body_clutch.release()

        # 最后状态以队列中最新包为准（包括 target_position=None 的 grip release 包）。
        self._grip = grip_state

    def _process_goal_pose(self, goal) -> None:
        """把单个（已合并到最新的）位姿包写入命令。"""
        hand = goal.arm
        now = float(getattr(goal, "_vr_read_wall", time.time()))

        # 记录左手相邻包间隔，供扳机高度积分使用
        if hand == "left":
            if self._body_last_packet_time is not None:
                self._body_dt = min(
                    max(now - self._body_last_packet_time, 0.0), 0.1
                )
            self._body_last_packet_time = now

        sim_pos, r_sim = self._vr_to_sim_pose(goal)

        # calibration (triggered once on button-B press)
        # 按B键设置当前位姿为 origin，后续计算增量
        if self._calibration_triggered.get(hand, False):
            print(f"[VR Device] Calibrating {hand} controller origin...")
            self._vr_origin[hand]["pos"] = sim_pos.copy()
            self._vr_origin[hand]["rot"] = r_sim
            self._calibration_triggered[hand] = False
            if hand == "right":
                self._arm_pos_clutch.reset()
                self._arm_rot_clutch.reset()
            else:
                self._body_clutch.reset()

        if self._vr_origin[hand]["pos"] is None:
            return

        delta_pos = sim_pos - self._vr_origin[hand]["pos"]
        r_diff = r_sim * self._vr_origin[hand]["rot"].inv()
        # 手柄自身坐标系下的相对旋转：转轴固定在手柄上，不随标定时手势漂移
        # 用四元数旋转向量而不是欧拉角，避免 pitch=±90° 的万向锁。
        r_diff_local = self._vr_origin[hand]["rot"].inv() * r_sim
        delta_rotvec = r_diff.as_rotvec()
        delta_rotvec_local = r_diff_local.as_rotvec()

        trigger = 0.0
        if goal.metadata and "trigger" in goal.metadata:
            trigger = float(goal.metadata["trigger"])

        if hand == "right":
            self._update_arm(delta_pos, delta_rotvec_local, trigger)
            self._update_yaw_from_thumbstick(goal)
        elif hand == "left":
            self._update_body(delta_pos, delta_rotvec, trigger)
            self._update_chassis_from_thumbstick(goal)

    # ------------------------------------------------------------------
    # Command updaters
    # ------------------------------------------------------------------

    def _update_arm(self,
                delta_pos: np.ndarray,
                delta_rotvec_local: np.ndarray,
                trigger: float):
        # ------------------------------------------------------------------
        # 位置增量：sim/房间系位移 -> EE x/y/z 通道
        #
        # delta_pos 是手柄相对标定点的位移（sim 系）。位置不像姿态那样需要
        # “手柄局部系”：上/下/左/右是房间方向，与手柄自身朝向无关，所以只要
        # 一个固定的轴约定映射即可，由 arm_pos_axis_map 决定。
        #
        # 注意：执行端把该增量加到 body 系基准上，因此实际手感是“相对机器人
        # 当前朝向”；若以后想改成“相对房间方向”，需先把增量按机身偏航旋转。
        # ------------------------------------------------------------------
        # 旋转：用手柄局部系的相对旋转向量。旋转向量由四元数直接得到，
        # 不经过欧拉角分解，因此没有 pitch=±90° 的万向锁/跳变。
        raw_pos = np.array([sgn * delta_pos[src] for src, sgn in self.arm_pos_axis_map], dtype=np.float64)
        raw_rot = np.array(
            [sgn * delta_rotvec_local[src] for src, sgn in self.arm_rot_axis_map],
            dtype=np.float64,
        )

        if self._arm_clutch_on:
            # 步骤3：按住右握持键才跟随手柄相对位移，松开冻结；目标被限幅并吸收超出部分
            g = self._grip["right"]
            raw_pos = self._arm_pos_clutch.update(raw_pos, g)
            raw_rot = self._arm_rot_clutch.update(raw_rot, g)

        pos = np.array([self._apply_deadzone(v, self.pos_deadzone) for v in raw_pos])
        rot = np.array([self._apply_deadzone(v, self.rot_deadzone) for v in raw_rot])

        self._command[3:6] = pos * self.arm_pos_sensitivity
        self._command[6:9] = rot * self.arm_rot_sensitivity

        # --- gripper ---
        if getattr(self, "analog_gripper", False):
            self._command[12] = float(np.clip(trigger, 0.0, 1.0))
        else:
            self._command[12] = 1.0 if trigger > 0.5 else -1.0

    def _update_yaw_from_thumbstick(self, goal):
        """Map right thumbstick left/right axis to chassis yaw rate (wz)."""
        if not (goal.metadata and "thumbstick" in goal.metadata):
            return
        stick = goal.metadata["thumbstick"]
        stick_x = -float(stick.get("x", 0.0))
        if not self._stick_shaping:  # 旧行为：纯线性
            self._command[2] = stick_x * self.omega_z_sensitivity
            return
        shaped = shape_stick(np.array([stick_x, 0.0]), self._stick_deadzone, self._yaw_expo)
        self._stick_target[2] = shaped[0] * self.omega_z_sensitivity
        self._stick_stamp["right"] = time.monotonic()

    def _update_body(self, delta_pos: np.ndarray, delta_rotvec: np.ndarray, trigger: float):
        """Write body height / pitch / roll offsets from left controller.

        输出的是"相对标定原点"的纯偏移（不再混入 default_body_height 绝对量），
        由执行端在 absolute_commands 模式下叠加到标定基准上。
        """
        # 旋转向量同样避免欧拉角奇异；小角度下与原来的 pitch/roll 映射一致。
        # 原始三通道：[高度偏移(m), pitch(rad), roll(rad)]（符号沿用旧映射）
        raw = np.array([delta_pos[2], -delta_rotvec[0], delta_rotvec[1]], dtype=np.float64)

        if self._body_clutch_on:
            # 步骤4b：按住左握持键，机体高度/俯仰/横滚才跟手；松开保持
            raw = self._body_clutch.update(raw, self._grip["left"])

        body = np.array([self._apply_deadzone(raw[0], self.pos_deadzone),
                         self._apply_deadzone(raw[1], self.rot_deadzone),
                         self._apply_deadzone(raw[2], self.rot_deadzone)])

        # height: Z 偏移 + 扳机积分（按住持续升高，松手保持，标定/reset 归零）
        if trigger > 0.5:
            self._body_height_offset += self.height_sensitivity * self._body_dt
            self._body_height_offset = float(np.clip(self._body_height_offset, -0.5, 0.5))
        self._command[9] = body[0] * self.height_sensitivity + self._body_height_offset
        self._command[10] = body[1] * self.pitch_sensitivity
        self._command[11] = body[2] * self.roll_sensitivity

    @staticmethod
    def _apply_deadzone(v: float, threshold: float) -> float:
        """小于阈值的偏移直接置 0，抑制 VR 手柄抖动产生的微小漂移。"""
        return 0.0 if abs(v) < threshold else float(v)

    def _update_chassis_from_thumbstick(self, goal):
        """Map left thumbstick axes to (vx, vy, wz)."""
        if not (goal.metadata and "thumbstick" in goal.metadata):
            return
        stick = goal.metadata["thumbstick"]
        # Typical VR thumbstick: x=horizontal, y=vertical (forward)
        stick_x = float(stick.get("x", 0.0))
        stick_y = float(stick.get("y", 0.0))

        if not self._stick_shaping:  # 旧行为：纯线性
            self._command[0] = - stick_y * self.v_x_sensitivity
            self._command[1] = - stick_x * self.v_y_sensitivity
            return
        # 圆形死区 → 曲线 → 模长限幅 ≤ 1；再乘各轴最大速度，之后由 advance() 做斜率限制
        shaped = shape_stick(np.array([stick_x, stick_y]), self._stick_deadzone, self._stick_expo)
        self._stick_target[0] = -shaped[1] * self.v_x_sensitivity
        self._stick_target[1] = -shaped[0] * self.v_y_sensitivity
        self._stick_stamp["left"] = time.monotonic()

    # ------------------------------------------------------------------
    # Coordinate conversion  (identical to XTrainerVR._convert_goal_to_pose)
    # ------------------------------------------------------------------

    def _vr_to_sim_pose(self, goal) -> tuple[np.ndarray, R]:
        """Convert a VR goal to simulation-frame position + Rotation.

        Returns:
            (sim_pos, r_sim)  where sim_pos is shape (3,) and r_sim is a
            scipy Rotation representing the controller orientation in sim
            coordinates.
        """
        raw = goal.target_position
        sim_pos = np.array([raw[0], -raw[2], raw[1]], dtype=np.float64)

        raw_q = np.array([0., 0., 0., 1.], dtype=np.float64)
        if goal.metadata and "quaternion" in goal.metadata:
            q = goal.metadata["quaternion"]
            raw_q = np.array([
                q.get("x", 0.), q.get("y", 0.),
                q.get("z", 0.), q.get("w", 1.),
            ])
        r_vr  = R.from_quat(raw_q)
        r_sim = _R_ALIGN * r_vr * _R_ALIGN.inv()

        return sim_pos, r_sim

    # ------------------------------------------------------------------
    # Button handling
    # ------------------------------------------------------------------

    def _check_buttons(self, buttons_dict: dict, hand: str):
        is_right = "right" in hand.lower()
        is_left  = "left"  in hand.lower()
        for key, pressed in buttons_dict.items():
            k = str(key).lower()
            if is_right:
                if k == "a": self._edge_button("right_a", bool(pressed))
                elif k == "b": self._edge_button("right_b", bool(pressed))
            elif is_left:
                if k == "a": self._edge_button("left_x", bool(pressed))
                elif k == "b": self._edge_button("left_y", bool(pressed))
                elif k == "thumbstick": self._edge_button("left_hold", bool(pressed))

    def _edge_button(self, uid: str, pressed: bool):
        was = self._last_buttons.get(uid, False)
        if pressed and not was:
            parts = uid.split("_")
            self._on_button_press(parts[1], parts[0])
        self._last_buttons[uid] = pressed

    def _on_button_press(self, btn: str, hand: str):
        if self.arm_home_active and btn in ("a", "b", "hold"):
            return
        if btn == "b":
            print("🟢 [VR] Button B → START + Calibrate")
            self._home_gesture.reset()
            self._started           = True
            self._reset_state       = False
            # 重新标定：清空命令缓冲与扳机高度积分，避免旧偏移残留到新标定
            self._command[:]        = 0.0
            self._body_height_offset = 0.0
            self._calibration_triggered["left"]  = True
            self._calibration_triggered["right"] = True
            if "S" in self._additional_callbacks:
                self._additional_callbacks["S"]()

        elif btn == "a" and self._started:
            if "A" in self._additional_callbacks:
                self._additional_callbacks["A"]()

        elif btn == "hold" and self._started:
            if "H" in self._additional_callbacks:
                self._additional_callbacks["H"]()

        elif btn == "x":
            print("🔴 [VR] Button X → RESET (Fail)")
            self._started     = False
            self._reset_state = True
            self.reset()
            if "R" in self._additional_callbacks:
                self._additional_callbacks["R"]()

        elif btn == "y":
            print("🔵 [VR] Button Y → RESET (Success)")
            self._started     = False
            self._reset_state = True
            self.reset()
            if "N" in self._additional_callbacks:
                self._additional_callbacks["N"]()

    # ------------------------------------------------------------------
    # Background services  (identical to XTrainerVR._run_vr_services)
    # ------------------------------------------------------------------

    def _run_vr_services(self):
        asyncio.set_event_loop(self._loop)

        # HTTPS static file server
        # try:
        handler          = _SimpleFileHandler
        handler.web_root = os.path.join(XLEVR_PATH, "web-ui")
        handler.display_config = {
            "enabled": self._cfg.vr_display,
            "focus": self._cfg.vr_wrist_focus == "hold" and self._cfg.arm_clutch_enabled,
            "mirror": self._cfg.vr_panorama_mirror,
            "controlPort": self._xlevr_cfg.websocket_port,
            "transport": self._cfg.vr_transport,
            "layout": self._cfg.vr_layout,
            "overview": self._cfg.vr_overview,
            "manipulation": self._cfg.analog_gripper,
        }
        httpd = http.server.ThreadingHTTPServer(
            (self._xlevr_cfg.host_ip, self._xlevr_cfg.https_port), handler
        )
        print(f"[VR Device] Loading SSL cert from {self._xlevr_cfg.certfile} and key from {self._xlevr_cfg.keyfile}...")
        httpd.socket = self._ssl_context.wrap_socket(httpd.socket, server_side=True)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        print(f"🌐 HTTPS server on port {self._xlevr_cfg.https_port}")
        # except Exception as exc:
        #     print(f"❌ HTTPS server failed: {exc}")

        # WebSocket VR server
        try:
            self._loop.run_until_complete(self._vr_server.start())
            print(f"✅ VR WebSocket on port {self._xlevr_cfg.websocket_port}")
            self._loop.run_forever()
        except Exception as exc:
            print(f"❌ VR loop failed: {exc}")

    def _display_info(self):
        https_port = self._xlevr_cfg.https_port
        ws_port = self._xlevr_cfg.websocket_port
        ips = _list_local_ipv4()
        print("\n" + "=" * 60)
        print("🎧  VRLocoManipTeleop ready!")
        print("  在 Quest 浏览器里打开下面【其中一个】地址（接受一次证书警告）：")
        print("  ── 无线（Quest 与本机须在同一网段，选与 Quest IP 前三段相同的那个）──")
        if ips:
            for ip, is_default in ips:
                tag = "  ← 默认出口网卡" if is_default else ""
                print(f"  👉  https://{ip}:{https_port}{tag}")
        else:
            print(f"  👉  https://localhost:{https_port}   （未探测到局域网 IP）")
        print("  ── USB 线直连（延迟最低最稳，推荐）──")
        print(f"  1) 主机运行: adb reverse tcp:{https_port} tcp:{https_port} && "
              f"adb reverse tcp:{ws_port} tcp:{ws_port}")
        print(f"  2) Quest 打开: 👉  https://localhost:{https_port}")
        print("=" * 60 + "\n")


def _list_local_ipv4() -> list[tuple[str, bool]]:
    """列出本机所有可用 IPv4（排除回环/链路本地）。返回 [(ip, 是否默认出口)]，默认出口排第一。"""
    default_ip = None
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # UDP connect 不发包，只用来取默认路由的本机地址
        default_ip = s.getsockname()[0]
        s.close()
    except Exception:
        pass
    found: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except Exception:
        pass
    if default_ip:
        found.append(default_ip)
    out: list[tuple[str, bool]] = []
    for ip in dict.fromkeys(found):  # 去重保序
        if ip.startswith("127.") or ip.startswith("169.254.") or ip == "0.0.0.0":
            continue
        out.append((ip, ip == default_ip))
    out.sort(key=lambda t: not t[1])
    return out


# ---------------------------------------------------------------------------
# Internal HTTPS file handler
# ---------------------------------------------------------------------------

class _SimpleFileHandler(http.server.SimpleHTTPRequestHandler):
    web_root: str = ""
    display_config = {}

    def _json_response(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _media_proxy(self, endpoint, data=None):
        if not self.display_config.get("enabled"):
            self.send_error(404)
            return
        try:
            request = urllib.request.Request(
                "http://127.0.0.1:8444/" + endpoint, data=data,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=15) as response:
                self._json_response(response.read(), response.status)
        except (OSError, urllib.error.URLError) as error:
            self._json_response(json.dumps({"error": str(error)}).encode(), 503)

    def do_GET(self):
        if self.path == "/vr-display-config":
            self._json_response(json.dumps(self.display_config).encode())
        elif self.path == "/vr-media/config":
            self._media_proxy("config")
        else:
            super().do_GET()

    def do_POST(self):
        if self.path != "/vr-media/offer":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= 128 * 1024:
            self.send_error(400)
            return
        self._media_proxy("offer", self.rfile.read(size))


    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=self.web_root, **kwargs)

    def log_message(self, fmt, *args):  # silence access log
        pass


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class VRLocoManipTeleopCfg(DeviceCfg):
    """Configuration for :class:`VRLocoManipTeleop`.

    All sensitivity values are simple linear scales applied to the raw
    delta before it is written into the command vector.
    """

    analog_gripper: bool = False
    vr_transport: str = "auto"
    vr_display: bool = False
    vr_wrist_focus: str = "off"
    vr_panorama_mirror: bool = False
    vr_layout: dict | None = None
    vr_overview: bool = False

    # -- chassis --
    v_x_sensitivity:     float = 5.0
    """Forward / backward velocity scale (left thumbstick Y)."""
    v_y_sensitivity:     float = 1.0
    """Lateral velocity scale (left thumbstick X)."""
    omega_z_sensitivity: float = 1.0
    """Yaw rate scale (left thumbstick twist / rotation)."""

    # -- 底盘摇杆整形（死区 → 曲线 → 模长限幅 → 斜率限制）--
    stick_shaping_enabled: bool = False
    """False 则回退为旧的纯线性映射（用于 A/B 手感对比）。"""
    stick_deadzone: float = 0.12
    """摇杆圆形死区（0~1）。模长小于此值输出 0，超出部分重标定到 [0,1]，边缘连续。"""
    stick_expo: float = 0.5
    """平移摇杆曲线：0=线性，1=纯立方。越大小推杆越细腻，推满仍是最大速度。"""
    yaw_expo: float = 0.4
    """偏航摇杆曲线，含义同 stick_expo。"""
    v_x_accel: float = 4.0
    """前后速度"加速"斜率上限（m/s²）。"""
    v_x_decel: float = 8.0
    """前后速度"减速/回零"斜率上限（m/s²），比加速大以便能及时停下。"""
    v_y_accel: float = 2.0
    """侧向速度加速斜率上限（m/s²）。"""
    v_y_decel: float = 4.0
    omega_z_accel: float = 4.0
    """偏航角速度加速斜率上限（rad/s²）。"""
    omega_z_decel: float = 8.0
    stick_timeout: float = 0.5
    """摇杆数据超时（s）。超时视为手柄丢失，目标速度回 0。"""

    # -- 机械臂离合键（默认开）--
    arm_clutch_enabled: bool = True
    """True：按住右握持键(grip)才让机械臂跟随手柄，松开冻结，再按从当前位置继续（无需重新标定）。"""
    arm_clutch_pos_limit: float = 0.4
    """离合模式下末端位置偏移上限(m)，逐轴；超出部分被吸收，手一回退立刻反向跟随，没有空行程。"""
    arm_clutch_rot_limit: float = 1.0
    """离合模式下末端姿态偏移上限(rad)，逐轴。"""

    # -- 机体姿态离合键（默认开）--
    body_clutch_enabled: bool = True
    """按住左握持键才让机体高度/俯仰/横滚跟手，避免推摇杆时手腕倾斜串扰机体。"""
    body_clutch_limit: float = 0.5
    """机体离合偏移上限（高度 m / 角度 rad，逐轴同值，最终仍受执行端 clamp）。"""

    # -- body pose --
    default_body_height: float = 0.513
    """Default body height (m) restored on reset / init."""
    height_sensitivity:  float = 0.5
    """Body height delta scale (left controller Z + trigger)."""
    pitch_sensitivity:   float = 0.35
    """Body pitch delta scale (left controller rotation Y)."""
    roll_sensitivity:    float = 0.25
    """Body roll delta scale (left controller rotation X)."""

    # -- arm --
    arm_pos_sensitivity: float = 1.0
    """Arm Cartesian delta scale (right controller position)."""
    arm_rot_sensitivity: float = 1.0
    """Arm rotation delta scale applied to the rotation-vector magnitude."""

    arm_rot_axis_map: tuple = (
        (0, -1.0),  # EE 局部 X（pitch）
        (2, -1.0),  # EE 局部 Y（yaw）
        (1, +1.0),  # EE 局部 Z（roll）
    )
    """手柄局部旋转向量 -> EE roll/pitch/yaw 通道映射，每项 (rotvec下标, 符号)。

    下标对应经过 ``_R_ALIGN`` 转换后的手柄局部旋转向量
    （0=x、1=y、2=z）。该映射恢复自 3089c47。
    ``TeleopLLAction`` 还会执行 ``[-command[6], command[7], command[8]]``，
    因此对已转换的向量 (x, y, z)，末端局部旋转增量为 (x, -z, y)。
    若从 WebXR 原始局部轴计算，先经过绕 X 轴 +90° 的坐标变换，
    整体对应 (x, y, z) -> (x, -y, -z)。
    默认姿态下夹爪局部 +Z 为前向、+X 为横向、+Y 为竖直方向。
    按 B 标定后可分别旋转三根轴验证方向。
    """

    arm_pos_axis_map: tuple = (
        (1, +1.0),  # command[3] = EE x  <- delta_pos.y
        (0, -1.0),  # command[4] = EE y  <- -delta_pos.x
        (2, +1.0),  # command[5] = EE z  <- delta_pos.z
    )
    """sim/房间系位移 -> EE x/y/z 通道映射，每项 (delta_pos下标, 符号)。

    下标：0=sim x，1=sim y，2=sim z。默认值保持当前已验证的手感；
    若某个方向错位或反向，改对应 (下标, 符号) 即可，无需动逻辑。
    """

    # -- deadzone --
    pos_deadzone: float = 0.004
    """手柄位置偏移死区（m），小于该值的偏移视为 0，抑制抖动。"""
    rot_deadzone: float = 0.006
    """手柄旋转偏移死区（rad），小于该值的旋转视为 0，抑制抖动。"""

    # Required by DeviceCfg
    class_type: type[DeviceBase] = VRLocoManipTeleop
