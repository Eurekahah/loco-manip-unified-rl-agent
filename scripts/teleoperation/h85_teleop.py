"""H85D435 VR asset adaptation, gripper control, pose references and HUD."""
from dataclasses import fields
from pathlib import Path

import torch
from isaaclab.envs.mdp.actions import BinaryJointPositionAction
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import math as m
from carry_attitude import CarryAttitude

TCP_OFFSET = (0., 0., 0.165)


def configure_h85(cfg, directory):
    """Repair the mirrored finger in a private USD layer and enable contact feedback."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Vt, Gf

    spawn = cfg.scene.robot.spawn
    source = Path(spawn.usd_dir) / (Path(spawn.asset_path).stem + ".usd")
    target = str(Path(directory) / "h85_gripper_fixed.usda")
    stage = Usd.Stage.CreateNew(target)
    stage.GetRootLayer().subLayerPaths = [str(source.resolve())]
    root = stage.GetDefaultPrim()
    if not root:
        root = stage.GetPrimAtPath("/" + source.stem)
    stage.SetDefaultPrim(root)
    left = root.GetChild("gripper_link1")
    right = root.GetChild("gripper_link2")
    for category in ("visuals", "collisions"):
        while True:
            instance = next((p for p in Usd.PrimRange(right.GetChild(category)) if p.IsInstance()), None)
            if instance is None:
                break
            instance.SetInstanceable(False)
        left_mesh = next(p for p in Usd.PrimRange(left.GetChild(category), Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh))
        right_mesh = next(p for p in Usd.PrimRange(right.GetChild(category)) if p.IsA(UsdGeom.Mesh))
        src, dst = UsdGeom.Mesh(left_mesh), UsdGeom.Mesh(right_mesh)
        points = [Gf.Vec3f(p[0], -p[1], p[2]) for p in src.GetPointsAttr().Get()]
        counts = list(src.GetFaceVertexCountsAttr().Get())
        indices = list(src.GetFaceVertexIndicesAttr().Get())
        reversed_indices = []
        cursor = 0
        for count in counts:
            reversed_indices.extend(reversed(indices[cursor:cursor + count]))
            cursor += count
        dst.GetPointsAttr().Set(Vt.Vec3fArray(points))
        dst.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
        dst.GetFaceVertexIndicesAttr().Set(Vt.IntArray(reversed_indices))
        dst.GetNormalsAttr().Block()
        dst.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray(points)))
    # Rubber-like finger surface. Keep the contact coefficient explicit and
    # conservative; the real pad/object combination still needs calibration.
    material = UsdShade.Material.Define(stage, root.GetPath().AppendChild("VRFingerMaterial"))
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(0.9)
    physics.CreateDynamicFrictionAttr(0.8)
    physics.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("average")
    for finger in (left, right):
        # Author the binding on the collision container (including instances).
        container = finger.GetChild("collisions")
        if container.IsInstance():
            container.SetInstanceable(False)
        UsdShade.MaterialBindingAPI.Apply(container).Bind(
            material, UsdShade.Tokens.strongerThanDescendants, "physics")
    stage.GetRootLayer().Save()
    common = {f.name: getattr(spawn, f.name) for f in fields(UsdFileCfg)
              if hasattr(spawn, f.name) and f.name not in ("func", "usd_path")}
    cfg.scene.robot.spawn = UsdFileCfg(usd_path=target, **common)
    for i in (1, 2):
        setattr(cfg.scene, f"gripper_link{i}_contact_forces", ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper_link{i}",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"] if getattr(cfg.scene, "object", None) is not None else [],
            history_length=1, update_period=0.0))
    cfg.actions.gripper_action.class_type = AnalogGripper


class AnalogGripper(BinaryJointPositionAction):
    """Rate-limited closing with a continuous per-finger PhysX force ceiling."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.dt = env.step_dt
        self.force_limit = torch.full_like(self._processed_actions, 2.0)
        self.held_travel = None
        self._sensors = [env.scene.sensors[f"gripper_link{i}_contact_forces"] for i in (1, 2)]
        self._initialized = torch.zeros((self.num_envs, 1), dtype=torch.bool, device=self.device)

    def process_actions(self, actions):
        self._raw_actions[:] = actions
        travel = actions.clamp(0, 1)
        if self.held_travel is not None:
            travel = torch.maximum(travel, self.held_travel)
        opening = travel <= 0.05
        measured = self._asset.data.joint_pos[:, self._joint_ids]
        self._processed_actions[:] = torch.where(self._initialized, self._processed_actions, measured)
        self._initialized[:] = True
        self._processed_actions[:] = torch.where(opening, measured, self._processed_actions)
        requested = torch.where(opening, self._open_command, self._close_command)
        speed = torch.where(opening, 0.10, 0.02 + 0.06 * travel)
        self._processed_actions += (requested - self._processed_actions).clamp(-speed * self.dt, speed * self.dt)
        limit = torch.where(opening, 3.0, 1.0 + 9.0 * travel).expand_as(self.force_limit)
        self.force_limit += (limit - self.force_limit).clamp(-10.0 * self.dt, 10.0 * self.dt)
        # Limit position error to the requested spring force, including at contact.
        max_error = self.force_limit / 286.0
        guarded = measured + (self._processed_actions - measured).clamp(-max_error, max_error)
        # Once a finger touches the object, command a virtual spring displacement.
        # This permits the full force range even for thin objects; PhysX still enforces
        # the physical joint limits and the independent force ceiling.
        contact = []
        for sensor in self._sensors:
            data = sensor.data
            forces = data.force_matrix_w if data.force_matrix_w is not None else data.net_forces_w
            contact.append(torch.linalg.vector_norm(forces, dim=-1).reshape(self.num_envs, -1).sum(dim=1) > 0.5)
        touching = torch.stack(contact, dim=1)
        # Equal signed targets retain a centering spring when both fingers touch.
        # Independent measured-position targets would let a small force imbalance
        # walk the object toward one side until a joint hits its limit.
        sign = torch.sign(self._open_command)
        centered_opening = (measured * sign).mean(dim=1, keepdim=True)
        force_target = sign * (centered_opening - max_error)
        guarded = torch.where(touching, force_target, guarded)
        self._processed_actions[:] = torch.where(opening, self._processed_actions, guarded)
        self._asset.write_joint_effort_limit_to_sim(self.force_limit, joint_ids=self._joint_ids)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.held_travel = None
        self._initialized[env_ids] = False
        self.force_limit[env_ids] = 2.0


class ManipulationReference:
    """Map hand offsets to TCP targets in body, world or stabilized carry coordinates."""

    BODY, WORLD, XYZ, CARRY = range(4)
    LABELS = ("BODY 1x", "WORLD 0.5x", "WORLD XYZ 0.3x", "CARRY 1x")

    def __init__(self, env, term, *, carry_enabled=True, carry_tau=0.35, carry_gain=1.0):
        self.robot = env.scene["robot"]
        self.term = term
        self.tcp = torch.tensor(TCP_OFFSET, device=env.device).expand(env.num_envs, -1)
        self.dt = float(env.step_dt)
        self.carry_enabled = carry_enabled
        self.carry = CarryAttitude(tau=carry_tau, gain=carry_gain)
        self.reset()

    def reset(self):
        self.mode = self.BODY
        self.hold_active = False
        self.return_mode = self.BODY
        self.input_origin = None
        self.anchor = None
        self.carry.reset()

    def _set_mode(self, mode):
        if mode == self.CARRY:
            self.return_mode = self.mode
        self.mode = mode
        self.input_origin = None
        self.carry.reset()

    def sync_hold(self, holding):
        """Enter Carry on the manual gripper-hold edge, restore mode on release."""
        if holding == self.hold_active:
            return
        self.hold_active = holding
        if holding and self.carry_enabled and self.mode != self.CARRY:
            self._set_mode(self.CARRY)
        elif not holding and self.mode == self.CARRY:
            self._set_mode(self.return_mode)

    def cycle(self):
        if self.mode == self.CARRY:
            # Access the precision modes without releasing the grasp.
            self._set_mode(self.WORLD)
        elif self.mode == self.BODY and self.hold_active and self.carry_enabled:
            self._set_mode(self.CARRY)
        else:
            self._set_mode((self.mode + 1) % 3)

    @property
    def world_locked(self):
        return self.mode in (self.WORLD, self.XYZ)

    def convert(self, actions):
        raw = actions[:, 3:9].clone()
        if self.world_locked:
            root, rotation = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        if self.input_origin is None:
            self.input_origin = raw.clone()
            # Re-anchor to the last commanded pose, or the measured pose after reset.
            if self.anchor is None:
                pos = self.term._default_ee_pos_b.clone()
                quat = self.term._default_ee_quat_b.clone()
            else:
                pos = self.term.ll_command[:, 3:6].clone()
                quat = self.term.ll_command[:, 6:10].clone()
            tcp = pos + m.quat_apply(quat, self.tcp)
            if self.world_locked:
                self.world_axes = rotation.clone()
                self.anchor = m.combine_frame_transforms(root, rotation, tcp, quat)
            else:
                self.anchor = (tcp, quat)
        delta = raw - self.input_origin
        pos, quat = self.anchor
        scale = (1.0, 0.5, 0.3, 1.0)[self.mode]
        rotvec = delta[:, 3:] * scale
        rotvec[:, 0] *= -1
        if self.mode == self.XYZ:
            rotvec.zero_()
        angle = torch.linalg.vector_norm(rotvec, dim=-1)
        target_q = m.quat_mul(quat, m.quat_from_angle_axis(angle, rotvec / angle[:, None].clamp_min(1e-8)))
        if self.world_locked:
            # Hand translation axes follow the robot heading at mode entry.
            target_tcp = pos + m.quat_apply(self.world_axes, delta[:, :3] * scale)
            target_tcp, target_q = m.subtract_frame_transforms(root, rotation, target_tcp, target_q)
        else:
            target_tcp = pos + delta[:, :3] * scale
            if self.mode == self.CARRY:
                # Only the IMU-derived projected gravity enters this controller.
                correction = self.carry.update(self.robot.data.projected_gravity_b, self.dt)
                angle = torch.linalg.vector_norm(correction, dim=-1)
                correction_q = m.quat_from_angle_axis(angle, correction / angle[:, None].clamp_min(1e-8))
                displacement = m.quat_apply(correction_q, target_tcp) - target_tcp
                # Bound the positional compensation to 60 mm even at long reach.
                length = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
                target_tcp = target_tcp + displacement * (0.06 / length.clamp_min(1e-8)).clamp(max=1.0)
                target_q = m.quat_mul(correction_q, target_q)
        target_pos = target_tcp - m.quat_apply(target_q, self.tcp)
        return self.write_pose(actions, target_pos, target_q)

    def reanchor_after_home(self):
        self.input_origin = None
        self.anchor = None
        self.carry.reset()

    def write_pose(self, actions, target_pos, target_q):
        actions[:, 3:6] = target_pos - self.term._default_ee_pos_b
        rot = m.quat_box_minus(target_q, self.term._default_ee_quat_b)
        # quat_box_minus is expressed in the parent frame; the action expects a local rotation.
        rot = m.quat_apply_inverse(self.term._default_ee_quat_b, rot)
        rot[:, 0] *= -1
        actions[:, 6:9] = rot
        return actions


class GraspFeedback:
    """Report finger contacts, IK status and optional simulation-only slip diagnostics."""

    def __init__(self, env, *, track_slip=True):
        self.env = env
        self.track_slip = track_slip
        self.robot = env.scene["robot"]
        self.gripper = env.action_manager.get_term("gripper_action")
        self.ee = self.robot.find_bodies("gripper_base")[0][0]
        self.sensors = [env.scene.sensors[f"gripper_link{i}_contact_forces"] for i in (1, 2)]
        self.object = env.scene.rigid_objects.get("object") if track_slip else None
        self.reset()

    def reset(self):
        self.anchor = None
        self.slip = 0.0
        self.forces = [0., 0.]

    def update(self):
        self.forces = []
        for sensor in self.sensors:
            data = sensor.data
            force = data.force_matrix_w if data.force_matrix_w is not None else data.net_forces_w
            self.forces.append(float(torch.linalg.vector_norm(force[0], dim=-1).sum()))
        if self.object is None:
            return
        pos = m.quat_apply_inverse(self.robot.data.body_quat_w[:, self.ee],
                                   self.object.data.root_pos_w - self.robot.data.body_pos_w[:, self.ee])
        if self.gripper.held_travel is None and float(self.gripper.raw_actions[0, 0]) <= 0.05:
            self.anchor = None
            self.slip = 0.0
        elif min(self.forces) > 0.5 and self.anchor is None:
            self.anchor = pos.clone()
        if self.anchor is not None:
            self.slip = float(torch.linalg.vector_norm(pos[0] - self.anchor[0])) * 1000

    def toggle_hold(self):
        if self.gripper.held_travel is not None:
            self.gripper.held_travel = None
        else:
            travel = self.gripper.raw_actions.clamp(0, 1)
            if min(self.forces) > 0.5 and float(travel[0, 0]) > 0.05:
                self.gripper.held_travel = travel.clone()

    def arm_status(self, term):
        ik = term._ee_ik_action_term
        ids = ik._joint_ids
        joints = self.robot.data.joint_pos[:, ids]
        limits = self.robot.data.joint_pos_limits[:, ids]
        margin = float(torch.minimum(joints - limits[..., 0], limits[..., 1] - joints).min())
        jacobian = ik._compute_frame_jacobian()
        # Normalize rotation rows by a representative arm length to compare
        # rotational and translational mobility in compatible units.
        jacobian = jacobian.clone()
        jacobian[:, 3:, :] *= 0.3
        sigma = float(torch.linalg.svdvals(jacobian).amin())
        pos, quat = ik._compute_frame_pose()
        position_error = float(torch.linalg.vector_norm(pos - term.ll_command[:, 3:6], dim=-1).max())
        rotation_error = float(torch.linalg.vector_norm(m.quat_box_minus(quat, term.ll_command[:, 6:10]), dim=-1).max())
        unclipped = term._default_ee_pos_b + term.raw_actions[:, 3:6]
        reach_limited = bool(((unclipped - term.ll_command[:, 3:6]).abs() > 0.005).any())
        if reach_limited:
            label = "REACH LIMIT"
        elif position_error > 0.08 or rotation_error > 0.35:
            label = "IK ERROR"
        elif margin < 0.10:
            label = "JOINT LIMIT"
        elif sigma < 0.025:
            label = "SINGULARITY"
        else:
            label = "ARM OK"
        return f"{label}  {position_error * 1000:.0f}mm/{rotation_error * 57.3:.0f}deg", label == "ARM OK"

    def overlay(self, snapshot, mode, term=None, home=None, carry_correction=None):
        if snapshot is None:
            return None
        import cv2
        frames, images = snapshot
        wrist = images[2].copy()
        w, h = wrist.shape[1], wrist.shape[0]
        camera = self.env.scene.sensors.get("arm_camera")
        if camera is not None:
            data = camera.data
            q = self.robot.data.body_quat_w[:, self.ee]
            center = self.robot.data.body_pos_w[:, self.ee] + m.quat_apply(
                q, torch.tensor([TCP_OFFSET], device=q.device).expand(q.shape[0], -1))
            local = m.quat_apply_inverse(data.quat_w_ros, center - data.pos_w)
            if float(local[0, 2]) > 0.01:
                pixel = data.intrinsic_matrices[0] @ local[0]
                x, y = (pixel[:2] / pixel[2]).round().int().tolist()
                if 0 <= x < w and 0 <= y < h:
                    cv2.drawMarker(wrist, (x, y), (70, 255, 140), cv2.MARKER_CROSS, 18, 2)
        scale = w / 336
        opening_mm = float(self.robot.data.joint_pos[0, self.gripper._joint_ids].abs().sum()) * 1000
        mode_label = ManipulationReference.LABELS[mode]
        if mode == ManipulationReference.CARRY and carry_correction is not None:
            correction_deg = float(torch.linalg.vector_norm(carry_correction[0])) * 57.3
            mode_label += f"  COMP {correction_deg:.1f}deg"
        lines = [
            mode_label,
            f"L {self.forces[0]:.1f}N  R {self.forces[1]:.1f}N  {opening_mm:.0f}mm",
            f"Cap {float(self.gripper.force_limit[0,0]):.1f}N"
            + (f"  Slip {self.slip:.0f}mm" if self.track_slip else "")
            + (" H" if self.gripper.held_travel is not None else ""),
        ]
        arm_ok = True
        if term is not None:
            status, arm_ok = self.arm_status(term)
            home_status = home.hud_status() if home is not None else None
            lines.append(home_status or status)
            if home_status:
                arm_ok = not home_status.startswith(("HOME BLOCKED", "HOME FAILED"))
        cv2.rectangle(wrist, (0, 0), (w, int((5 + 20 * len(lines)) * scale)), (15, 15, 15), -1)
        for i, line in enumerate(lines):
            color = (235, 235, 235)
            if i == 1 and min(self.forces) > 0.5:
                color = (70, 255, 140)
            elif (i == 2 and self.track_slip and self.slip > 5) or (i == 3 and not arm_ok):
                color = (255, 95, 60)
            cv2.putText(wrist, line, (4, int((17 + i * 20) * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.47 * scale, color, max(1, round(scale)), cv2.LINE_AA)
        return frames, (*images[:2], wrist, *images[3:])
