"""Joint-space return and conservative scene clearance checks for H85 VR."""
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from isaaclab.sensors import ContactSensorCfg


def configure_home_safety(cfg):
    cfg.sim.enable_scene_query_support = True
    cfg.scene.vr_arm_home_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/(arm_link[1-6]|gripper_base)",
        history_length=1, update_period=0.0,
    )


class HomePathCheck:
    """Sample the planned joint path with collision-mesh bounding boxes.

    Queries use the current scene and body pose. Moving arm geometry
    is excluded from the static scene queries. The contact watchdog also runs
    during motion, when the base and surrounding objects may move.
    """

    def __init__(self, env, urdf_path):
        from omni.physx import get_physx_scene_query_interface

        self.robot = env.scene["robot"]
        self.finger_ids = self.robot.find_joints(["gripper_joint1", "gripper_joint2"], preserve_order=True)[0]
        self.query = get_physx_scene_query_interface()
        self.chain = []
        urdf_path = Path(urdf_path)
        model = ET.parse(urdf_path).getroot()
        joints = {j.attrib["name"]: j for j in model.findall("joint")}
        names = ["base_to_h85_platform", "base_to_arm"] + [f"arm_joint{i}" for i in range(1, 7)]
        names += ["joint6_to_gripper_base", "gripper_joint1", "gripper_joint2"]
        for name in names:
            joint = joints[name]
            origin = joint.find("origin")
            self.chain.append((
                name, joint.find("parent").attrib["link"], joint.find("child").attrib["link"],
                np.fromstring(origin.attrib["xyz"], sep=" "),
                Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")),
            ))
        links = {link.attrib["name"]: link for link in model.findall("link")}
        self.boxes = {}
        triangle_dtype = np.dtype(
            [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
        )
        for _, _, child, _, _ in self.chain:
            if not (child.startswith("arm_link") or child.startswith("gripper_")):
                continue
            collision = links[child].find("collision")
            if collision is None:
                continue
            # Use the same mirrored finger mesh as configure_h85. Parse the
            # original binary STL for the other link collision bounds.
            mesh = collision.find("geometry/mesh")
            mesh_path = urdf_path.parent / mesh.attrib["filename"]
            if child == "gripper_link2":
                mesh_path = mesh_path.with_name("gripper_link1.STL")
            triangles = np.frombuffer(mesh_path.read_bytes(), dtype=triangle_dtype, offset=84)
            points = triangles["vertices"].reshape(-1, 3).copy()
            if child == "gripper_link2":
                points[:, 1] *= -1
            points *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            origin = collision.find("origin")
            if origin is not None:
                points = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).apply(points)
                points += np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            lo, hi = points.min(axis=0), points.max(axis=0)
            self.boxes[child] = ((lo + hi) / 2, np.maximum((hi - lo) / 2, 0.003))
        if "gripper_base" not in self.boxes or not all(f"gripper_link{i}" in self.boxes for i in (1, 2)):
            raise RuntimeError("Arm Home cannot resolve gripper collision bounds")

    def _poses(self, root_pos, root_rot, angles, fingers):
        transforms = {"base_link": (root_pos, root_rot)}
        for name, parent, child, offset, orientation in self.chain:
            pos, rot = transforms[parent]
            pos = pos + rot.apply(offset)
            rot = rot * orientation
            if name.startswith("arm_joint"):
                rot = rot * Rotation.from_rotvec([0, 0, angles[int(name[-1]) - 1]])
            elif name.startswith("gripper_joint"):
                index = int(name[-1]) - 1
                pos = pos + rot.apply([0, 0, (-1 if index == 0 else 1) * fingers[index]])
            transforms[child] = pos, rot
        return transforms

    def first_obstacle(self, start, goal, grasped):
        from carb import Float3, Float4

        roots = self.robot.data.root_pos_w.cpu().numpy()
        rotations = self.robot.data.root_quat_w.cpu().numpy()
        fingers = self.robot.data.joint_pos[:, self.finger_ids].cpu().numpy()
        start, goal = start.cpu().numpy(), goal.cpu().numpy()
        num_samples = max(2, math.ceil(float(np.max(np.abs(goal - start))) / 0.06) + 1)
        for env_id in range(len(start)):
            prefix = f"/World/envs/env_{env_id}/Robot/"
            object_path = f"/World/envs/env_{env_id}/Object"
            origin_overlaps = set()
            root_rot = Rotation.from_quat(rotations[env_id][[1, 2, 3, 0]])
            for sample, fraction in enumerate(np.linspace(0, 1, num_samples)):
                angles = start[env_id] + fraction * (goal[env_id] - start[env_id])
                poses = self._poses(roots[env_id], root_rot, angles, fingers[env_id])
                overlaps = set()
                for link, (center, half_extent) in self.boxes.items():
                    pos, rot = poses[link]

                    def report(hit):
                        path = str(hit.rigid_body or hit.collision)
                        if path.startswith(prefix):
                            body = path[len(prefix):].split("/")[0]
                            if body.startswith(("arm_", "gripper_")):
                                return True
                            # Link 1 is attached directly to the platform.
                            if link == "arm_link1" and body in ("h85_platform_link", "base_link"):
                                return True
                        if grasped and link.startswith("gripper_") and path.startswith(object_path):
                            return True
                        overlaps.add((link, path))
                        return True

                    self.query.overlap_box(
                        Float3(*half_extent.tolist()), Float3(*(pos + rot.apply(center)).tolist()),
                        Float4(*rot.as_quat().tolist()), report, False,
                    )
                if sample == 0:
                    # Permit retreat from an initial overlap (the boxes are conservative).
                    origin_overlaps = overlaps
                else:
                    new_hits = overlaps - origin_overlaps
                    if new_hits:
                        link, path = sorted(new_hits)[0]
                        return f"{link} / {path.rsplit('/', 1)[-1]}"
                    origin_overlaps.intersection_update(overlaps)
        return None


class ArmHome:
    """Own arm targets until the measured joints settle or a watchdog aborts."""

    def __init__(self, env, term, reference, feedback, device, urdf_path):
        self.env = env
        self.term = term
        self.reference = reference
        self.feedback = feedback
        self.device = device
        self.robot = env.scene["robot"]
        self.ik = term._ee_ik_action_term
        self.joint_ids = self.ik._joint_ids
        self.home = self.robot.data.default_joint_pos[:, self.joint_ids].clone()
        limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
        self.home = torch.clamp(self.home, limits[..., 0] + 0.01, limits[..., 1] - 0.01)
        self.dt = float(env.step_dt)
        self.contacts = env.scene.sensors["vr_arm_home_contacts"]
        self.path = HomePathCheck(env, urdf_path)
        self.reset()

    def reset(self):
        self.requested = False
        self.cancel_requested = False
        self.active = False
        self.term.set_arm_joint_target(None)
        self.device.arm_home_active = False
        self.status = ""
        self.status_until = 0.0
        self.progress = 0.0

    def request(self):
        if not self.active:
            self.requested = True
            self.device.arm_home_active = True

    def request_cancel(self):
        if self.active or self.requested:
            self.cancel_requested = True

    def _notify(self, status, message):
        self.status = message
        self.status_until = time.monotonic() + 3.0
        print(f"[Arm Home] {message}", flush=True)
        self.device.notify_arm_home(status)

    def _start(self):
        self.requested = False
        self.start = self.robot.data.joint_pos[:, self.joint_ids].clone()
        self.trigger = self.feedback.gripper.raw_actions.clone()
        if self.feedback.gripper.held_travel is not None:
            self.trigger = torch.maximum(self.trigger, self.feedback.gripper.held_travel)
        grasped = min(self.feedback.forces) > 0.5 and float(self.trigger[0, 0]) > 0.05
        obstacle = self.path.first_obstacle(self.start, self.home, grasped)
        if obstacle:
            self.device.arm_home_active = False
            print(f"[Arm Home] obstacle={obstacle}", flush=True)
            self._notify("failed", "HOME BLOCKED")
            return
        # Quintic interpolation peaks at 1.875 times average speed.
        distance = float((self.home - self.start).abs().max())
        self.duration = max(1.5, 1.875 * distance / 1.0)
        self.elapsed = self.stable = self.blocked = self.tracking_bad = 0.0
        self.progress = 0.0
        self.body = (self.term.ll_command[:, 10:13] - self.term._default_body_pose).clone()
        if grasped and self.feedback.gripper.held_travel is None:
            self.feedback.gripper.held_travel = self.trigger.clone()
        self.active = True
        self.target = self.start.clone()
        self._notify("started", "ARM RETURNING")
        print(f"[Arm Home] duration={self.duration:.2f}s, target={self.home[0].tolist()}", flush=True)

    def prepare(self, actions):
        if self.cancel_requested:
            self.cancel_requested = False
            self.requested = False
            self._finish(False, "HOME CANCELLED", status="cancelled")
            # The current packet was decoded in the old hand reference. Match
            # the newly cleared device command for this handoff tick.
            actions[:, :12] = 0.0
            return self.reference.convert(actions)
        if self.requested:
            self._start()
        if not self.active:
            return self.reference.convert(actions)
        self.elapsed += self.dt
        phase = min(self.elapsed / self.duration, 1.0)
        self.progress = phase
        blend = phase**3 * (10 + phase * (-15 + 6 * phase))
        self.target = self.start + blend * (self.home - self.start)
        self.term.set_arm_joint_target(self.target)
        actions[:, :3] = 0.0
        actions[:, 9:12] = self.body
        actions[:, 12:13] = self.trigger
        # Feed the locomotion policy the measured EE pose during direct joint control.
        pos, quat = self.ik._compute_frame_pose()
        self.reference.write_pose(actions, pos, quat)
        return actions

    def after_step(self):
        if not self.active:
            return
        measured = self.robot.data.joint_pos[:, self.joint_ids]
        velocity = self.robot.data.joint_vel[:, self.joint_ids]
        tracking = float((measured - self.target).abs().max())
        # Finger contacts with the grasped object are expected; use the residual
        # contact force on each finger to detect collisions with the workcell.
        max_contact = float(torch.linalg.vector_norm(self.contacts.data.net_forces_w, dim=-1).max())
        for sensor in self.feedback.sensors:
            data = sensor.data
            residual = data.net_forces_w
            if data.force_matrix_w is not None:
                residual = residual - data.force_matrix_w.sum(dim=2)
            max_contact = max(max_contact, float(torch.linalg.vector_norm(residual, dim=-1).max()))
        self.blocked = self.blocked + self.dt if max_contact > 15.0 else 0.0
        self.tracking_bad = self.tracking_bad + self.dt if tracking > 0.18 else 0.0
        settled = (self.elapsed >= self.duration and
                   float((measured - self.home).abs().max()) < math.radians(2) and
                   float(velocity.abs().max()) < 0.08)
        self.stable = self.stable + self.dt if settled else 0.0
        if self.blocked >= 0.06:
            self._finish(False, "HOME FAILED: CONTACT")
        elif self.tracking_bad >= 0.25:
            self._finish(False, "HOME FAILED: TRACKING")
        elif self.stable >= 0.2:
            self._finish(True, "HOME DONE")
        elif self.elapsed >= self.duration + 2.0:
            self._finish(False, "HOME FAILED: TIMEOUT")

    def _finish(self, success, label, status=None):
        error = float((self.robot.data.joint_pos[:, self.joint_ids] - self.home).abs().max())
        print(f"[Arm Home] remaining angle to Home={math.degrees(error):.2f}deg", flush=True)
        self.active = False
        self.term.set_arm_joint_target(None)
        self.term.recalibrate()
        self.term.preserve_arm_handoff_position()
        # Keep the held body target when the left hand is re-anchored.
        self.term._default_body_pose[:] = self.term.ll_command[:, 10:13]
        self.reference.reanchor_after_home()
        self.device.finish_arm_home()
        self._notify(status or ("done" if success else "failed"), label)

    def hud_status(self):
        if self.active:
            return f"ARM RETURNING {self.progress * 100:.0f}%"
        if time.monotonic() < self.status_until:
            return self.status
        return None
