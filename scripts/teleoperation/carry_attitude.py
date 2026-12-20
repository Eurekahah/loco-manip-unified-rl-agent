"""Yaw-independent attitude compensation using the IMU gravity estimate.

The filter only consumes projected gravity in base coordinates. It returns
a rotation vector from a smoothly tilted, yaw-following reference frame
to the actual body frame. No simulator state or global position is needed.
"""
from __future__ import annotations

import math

import torch


class CarryAttitude:
    def __init__(
        self,
        *,
        tau: float = 0.35,
        max_angle_deg: float = 10.0,
        max_rate: float = 2.0,
        gain: float = 1.0,
        activation_deg: float = 0.5,
        full_deg: float = 1.5,
    ):
        if (
            not all(math.isfinite(v) for v in (tau, max_angle_deg, max_rate, gain, activation_deg, full_deg))
            or tau <= 0
            or not 0 < max_angle_deg < 45
            or max_rate <= 0
            or not 0 <= gain <= 1
            or not 0 <= activation_deg < full_deg
        ):
            raise ValueError("invalid carry attitude limits")
        self.tau = tau
        self.max_angle = math.radians(max_angle_deg)
        self.max_rate = max_rate
        self.gain = gain
        self.activation = math.radians(activation_deg)
        self.full = math.radians(full_deg)
        self.reset()

    def reset(self):
        self.reference = None
        self.correction = None
        self.valid = None

    @staticmethod
    def _tilt_quaternion(tilt):
        """Roll/pitch -> wxyz quaternion with yaw set to zero."""
        roll, pitch = (tilt * 0.5).unbind(-1)
        cr, sr = roll.cos(), roll.sin()
        cp, sp = pitch.cos(), pitch.sin()
        return torch.stack((cp * cr, cp * sr, sp * cr, -sp * sr), dim=-1)

    @staticmethod
    def _relative_rotvec(actual, reference):
        # conjugate(actual) * reference. Both use the same (arbitrary) yaw.
        a, av = actual[..., :1], -actual[..., 1:]
        b, bv = reference[..., :1], reference[..., 1:]
        real = a * b - (av * bv).sum(dim=-1, keepdim=True)
        imag = a * bv + b * av + torch.cross(av, bv, dim=-1)
        sign = torch.where(real < 0, -1.0, 1.0)
        real, imag = real * sign, imag * sign
        norm = torch.linalg.vector_norm(imag, dim=-1, keepdim=True)
        angle = 2.0 * torch.atan2(norm, real)
        return imag * (angle / norm.clamp_min(1e-8))

    @staticmethod
    def _limit_norm(value, limit):
        norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
        return value * (limit / norm.clamp_min(1e-8)).clamp(max=1.0)

    def update(self, projected_gravity: torch.Tensor, dt: float) -> torch.Tensor:
        """Advance in control/sensor time, returning bounded body correction."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("carry control dt must be positive")
        norm = torch.linalg.vector_norm(projected_gravity, dim=-1, keepdim=True)
        gravity = projected_gravity / norm.clamp_min(1e-8)
        valid = (torch.isfinite(gravity).all(dim=-1, keepdim=True)
                 & (norm > 0.5) & (norm < 1.5) & (gravity[..., 2:3] < -0.5))
        # For R = Rz(yaw) Ry(pitch) Rx(roll), gravity in body is
        # [sin(pitch), -sin(roll)cos(pitch), -cos(roll)cos(pitch)].
        gravity = torch.where(valid, gravity, torch.tensor(
            [0.0, 0.0, -1.0], dtype=gravity.dtype, device=gravity.device))
        roll = torch.atan2(-gravity[..., 1], -gravity[..., 2])
        pitch = torch.asin(gravity[..., 0].clamp(-1.0, 1.0))
        tilt = torch.stack((roll, pitch), dim=-1)
        if self.reference is None:
            self.reference = tilt.clone()
            self.correction = torch.zeros_like(gravity)
            self.valid = valid
        alpha = -math.expm1(-dt / self.tau)
        # Re-anchor after an invalid estimate instead of pursuing a stale pose.
        self.reference = torch.where(
            valid, torch.where(self.valid, self.reference + alpha * (tilt - self.reference), tilt),
            self.reference,
        )
        desired = self._relative_rotvec(
            self._tilt_quaternion(tilt), self._tilt_quaternion(self.reference))
        # The locomotion policy and arm servo already handle small attitude
        # fluctuations. Avoid injecting corrections for sub-degree jitter;
        # smoothly engage full compensation as the disturbance grows.
        magnitude = torch.linalg.vector_norm(desired, dim=-1, keepdim=True)
        weight = ((magnitude - self.activation) / (self.full - self.activation)).clamp(0.0, 1.0)
        weight = weight.square() * (3.0 - 2.0 * weight)
        desired = self._limit_norm(desired * (self.gain * weight), self.max_angle)
        desired = torch.where(valid, desired, torch.zeros_like(desired))
        self.correction = self._limit_norm(
            self.correction + self._limit_norm(desired - self.correction, self.max_rate * dt),
            self.max_angle,
        )
        self.valid = valid
        return self.correction
